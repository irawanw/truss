// See globals.cuh: a Q4_K / Q5_K global table -> the engine's Q8Matrix storage, in one pass on the device.
#include "model/dense_hybrid/globals.cuh"

#include "core/cuda_check.h"
#include "engine/util.h"
#include "formats/gguf.h"

#include <sys/mman.h>
#include <cstring>
#include <vector>
#include "kernels/dense/q8_gemm.cuh"

namespace truss::dense_hybrid {
namespace {

__device__ __forceinline__ float h16(const uint8_t * b) { return __half2float(__ushort_as_half(*(const uint16_t *) b)); }

// The K-quant sub-block scale and min, six bits each packed into 12 bytes (ggml's get_scale_min_k4).
__device__ __forceinline__ void scale_min(const uint8_t * sc, int j, float & s, float & m)
{
    unsigned ds, ms;
    if (j < 4) {
        ds = sc[j] & 63;
        ms = sc[j + 4] & 63;
    } else {
        ds = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        ms = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    s = (float) ds, m = (float) ms;
}

// One value of a 256-weight Q4_K block (144 B: d, dmin, scales[12], qs[128]): 64-weight chunks, each with two
// sub-block scales over the low and the high nibbles of 32 bytes.
__device__ __forceinline__ float q4k_val(const uint8_t * b, int v)
{
    const float d = h16(b), mn = h16(b + 2);
    const int chunk = v / 64, hi = (v % 64) / 32, l = v % 32;
    float s, m;
    scale_min(b + 4, 2 * chunk + hi, s, m);
    const int code = (b[16 + 32 * chunk + l] >> (4 * hi)) & 0xF;
    return d * s * (float) code - mn * m;
}

// Q5_K (176 B: d, dmin, scales[12], qh[32], qs[128]): the same plus a fifth bit per value in qh.
__device__ __forceinline__ float q5k_val(const uint8_t * b, int v)
{
    const float d = h16(b), mn = h16(b + 2);
    const int j = v / 32, l = v % 32;
    float s, m;
    scale_min(b + 4, j, s, m);
    const int code = ((b[48 + 32 * (j / 2) + l] >> (4 * (j & 1))) & 0xF) + ((b[16 + l] >> j) & 1) * 16;
    return d * s * (float) code - mn * m;
}

// Q6_K (210 B: d, ql[128], qh[64], scales[16] int8): six bits per value, minus 32, scaled per 16 weights.
__device__ __forceinline__ float q6k_val(const uint8_t * b, int v)
{
    const float d = h16(b + 208);   // block_q6_K: ql, qh, scales, then d (the scale is the LAST field)
    const int blk = v / 128;
    const int r = v % 128, seg = r / 32, l = r % 32, is = l / 16 + 2 * seg;
    const uint8_t * ql = b + blk * 64 + ((seg & 1) ? 32 : 0);
    const uint8_t * qh = b + 128 + blk * 32;
    const uint8_t * sc = b + 192 + blk * 8;
    const int q = ((seg >= 2) ? (ql[l] >> 4) : (ql[l] & 0xF)) + (((qh[l] >> (2 * seg)) & 3) << 4);
    return d * (float) (int8_t) sc[is] * (float) (q - 32);
}

// One warp per 256-weight block: eight values per lane, so a 32-weight Q8 group is four adjacent lanes.
__global__ void qk_to_q8_kernel(const uint8_t * __restrict__ b, long nblk, int bs, int kind, int8_t * __restrict__ q,
                                half * __restrict__ d)
{
    const long blk = (long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (blk >= nblk) return;
    const int lane = threadIdx.x & 31;
    const uint8_t * p = b + blk * (long) bs;
    float w[8], mx = 0.f;
    for (int k = 0; k < 8; ++k) {
        if (kind == 2) w[k] = q6k_val(p, lane * 8 + k);
        else w[k] = kind == 1 ? q5k_val(p, lane * 8 + k) : q4k_val(p, lane * 8 + k);
        mx = fmaxf(mx, fabsf(w[k]));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const half dh = __float2half_rn(mx / 127.f);
    const float ds = __half2float(dh), inv = ds > 0.f ? 1.f / ds : 0.f;
    int8_t c[8];
    for (int k = 0; k < 8; ++k) {
        const float v = w[k] * inv;
        const int r = (int) (v >= 0.f ? floorf(v + 0.5f) : ceilf(v - 0.5f));   // ggml's to_int8
        c[k] = (int8_t) (r > 127 ? 127 : (r < -127 ? -127 : r));
    }
    uint2 packed;
    __builtin_memcpy(&packed, c, 8);
    reinterpret_cast<uint2 *>(q)[blk * 32 + lane] = packed;
    if ((lane & 3) == 0) d[blk * 8 + (lane >> 2)] = dh;
}

}  // namespace

void Q8Table::clear()
{
    if (q) cudaFree((void *) q);
    if (d) cudaFree((void *) d);
    *this = Q8Table{};
}

Q8Table build_q8_table(const gguf::Tensor * t, cudaStream_t s)
{
    const gguf::TypeInfo * ti = gguf::type_info(t->type);
    const bool q4 = t->type == gguf::Type::Q4_K, q5 = t->type == gguf::Type::Q5_K, q6 = t->type == gguf::Type::Q6_K;
    if (!ti || (!q4 && !q5 && !q6) || ti->block != 256)
        throw std::runtime_error(std::string("dense_hybrid: ") + t->name + " is " +
                                 (ti ? ti->name : "an unknown quant") +
                                 "; a K-quant table here must be Q4_K, Q5_K or Q6_K (the other kinds go through "
                                 "blocks::Linear - docs/reference/model-dense-hybrid.md)");
    if (t->shape.size() != 2) throw std::runtime_error("dense_hybrid: " + t->name + " is not a matrix");
    const int in = (int) t->shape[0], out = (int)(t->elements() / t->shape[0]);
    const size_t n = (size_t) in * out, nblk = n / 256;
    if (in % 64 || n % 256 || t->bytes != nblk * (size_t) ti->bytes)
        throw std::runtime_error("dense_hybrid: " + t->name + " has a shape or size this decoder cannot read");

    uint8_t * src = engine::dmalloc<uint8_t>(t->bytes, false);
    TRUSS_CUDA(cudaMemcpyAsync(src, t->data, t->bytes, cudaMemcpyHostToDevice, s));
    int8_t * q = engine::dmalloc<int8_t>(n, false);
    half * d = engine::dmalloc<half>(n / 32, false);
    qk_to_q8_kernel<<<(unsigned) ((nblk + 7) / 8), 256, 0, s>>>(src, (long) nblk, ti->bytes, q6 ? 2 : (q5 ? 1 : 0),
                                                                 q, d);
    TRUSS_CUDA(cudaGetLastError());
    TRUSS_CUDA(cudaStreamSynchronize(s));
    cudaFree(src);
    const std::string msg = std::string("dense_hybrid: ") + t->name + " (" + ti->name + ") decoded to Q8 on the device";
    engine::load_mark(msg.c_str());
    return Q8Table{ q, d, in, out };
}

Q8HostTensor::~Q8HostTensor()
{
    if (buf_) munmap(buf_, bytes_);
}

void Q8HostTensor::build(const gguf::Tensor * src)
{
    if (src->type == gguf::Type::Q4_K || src->type == gguf::Type::Q5_K || src->type == gguf::Type::Q6_K) {
        if (src->shape.size() != 2) throw std::runtime_error("dense_hybrid: " + src->name + " is not a matrix");
        const int in = (int) src->shape[0], out = (int) (src->elements() / src->shape[0]);
        const size_t n = (size_t) in * out;
        if (in % 64 || n % 256)
            throw std::runtime_error("dense_hybrid: " + src->name + " has a shape this K-quant decode cannot read");
        Q8Table t = build_q8_table(src, 0);
        bytes_ = n / 32 * 34;   // sizeof(dense::BlockQ8_0): an fp16 scale and 32 int8 codes
        buf_ = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (buf_ == MAP_FAILED) throw std::runtime_error("dense_hybrid: cannot map the Q8 staging buffer for " + src->name);
        std::vector<int8_t> q(n);
        std::vector<half> dh(n / 32);
        TRUSS_CUDA(cudaMemcpy(q.data(), t.q, n, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(dh.data(), t.d, (n / 32) * sizeof(half), cudaMemcpyDeviceToHost));
        char * dst = (char *) buf_;
        for (size_t g = 0; g < n / 32; ++g, dst += 34) {
            *(half *) dst = dh[g];
            std::memcpy(dst + 2, q.data() + g * 32, 32);
        }
        t.clear();
        t_.name = src->name;
        t_.type = gguf::Type::Q8_0;
        t_.shape = src->shape;
        t_.shard = src->shard;
        t_.file_offset = src->file_offset;
        t_.bytes = bytes_;
        t_.data = (const std::byte *) buf_;
        t_.trellis = nullptr;
        return;
    }
    if (src->type != gguf::Type::F32 && src->type != gguf::Type::F16)
        throw std::runtime_error(std::string("dense_hybrid: ") + src->name + " is " +
                                 (gguf::type_info(src->type) ? gguf::type_info(src->type)->name : "an unknown type") +
                                 "; a layer matrix is either a trellis group, Q8_0, a K-quant, or fp32/fp16 "
                                 "(docs/reference/model-dense-hybrid.md)");
    if (src->shape.size() != 2) throw std::runtime_error("dense_hybrid: " + src->name + " is not a matrix");
    const int in = (int) src->shape[0], out = (int) (src->elements() / src->shape[0]);
    const size_t n = (size_t) in * out;
    if (in % 32 || n % 32)
        throw std::runtime_error("dense_hybrid: " + src->name + " has a width this requantization cannot split "
                                 "into 32-weight blocks");
    bytes_ = n / 32 * 34;   // sizeof(dense::BlockQ8_0): an fp16 scale and 32 int8 codes
    buf_ = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf_ == MAP_FAILED) throw std::runtime_error("dense_hybrid: cannot map the Q8 staging buffer for " + src->name);
    char * dst = (char *) buf_;
    const float * f32 = src->type == gguf::Type::F32 ? (const float *) src->data : nullptr;
    const half * f16 = src->type == gguf::Type::F16 ? (const half *) src->data : nullptr;
    for (size_t g = 0; g < n / 32; ++g, dst += 34) {
        float w[32], mx = 0.f;
        for (int j = 0; j < 32; ++j) {
            w[j] = f32 ? f32[g * 32 + j] : __half2float(f16[g * 32 + j]);
            mx = fmaxf(mx, fabsf(w[j]));
        }
        const half dh = __float2half_rn(mx / 127.f);
        const float ds = __half2float(dh), inv = ds > 0.f ? 1.f / ds : 0.f;
        *(half *) dst = dh;
        for (int j = 0; j < 32; ++j) {
            const float v = w[j] * inv;
            const int r = (int) (v >= 0.f ? floorf(v + 0.5f) : ceilf(v - 0.5f));   // ggml's to_int8
            dst[2 + j] = (char) (r > 127 ? 127 : (r < -127 ? -127 : r));
        }
    }
    t_.name = src->name;
    t_.type = gguf::Type::Q8_0;
    t_.shape = src->shape;
    t_.shard = src->shard;
    t_.file_offset = src->file_offset;
    t_.bytes = bytes_;
    t_.data = (const std::byte *) buf_;
    t_.trellis = nullptr;
}

}  // namespace truss::dense_hybrid
