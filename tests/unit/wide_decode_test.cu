// Integer trellis rates K5..K8 (Mul1Wide, PAW X3.1 K6 / K8 packs) against exllamav3 v1.5.1's own decode.
// Fixtures (tests/data/wide, README there): random packed tiles and exllamav3's ext.reconstruct of them. Each decoder
// must give the same fp16 values bit for bit:
//   ref::trellis_dequant (the bitstream definition, formats/trellis_k.h)
//   the GPU codec, loaded the way moe_window / moe_prefill load it (codec_ldg at lane * LANE_WORDS); k4_a runs
//   Mul1<4> as the control of the fixture recipe and of this harness
// usage: wide_decode_test [fixture dir] (default tests/data/wide, run from the repo root)
#include "core/cuda_check.h"
#include "formats/trellis_k.h"
#include "kernels/reference/ref.cuh"
#include "kernels/trellis/codec_mul1.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace truss;

namespace {

template <class T> std::vector<T> load(const std::string & path, size_t n)
{
    std::vector<T> v(n);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char *>(v.data()), (std::streamsize) (n * sizeof(T))))
        throw std::runtime_error("cannot read " + path);
    return v;
}

constexpr int IN = 128, OUT = 640;   // 8 k-tiles x 40 n-tiles

// one warp per tile; fragment value m of lane -> (n, k) as in frac_decode_test
template <class Codec>
__global__ void codec_kernel(const uint32_t * tiles, int in, int out, float * W)
{
    const int tile = blockIdx.x, lane = threadIdx.x, kt = tile / (out / 16), nt = tile % (out / 16);
    const Codec codec(lane);
    using Word = typename Codec::Word;
    const Word w = codec.loads(lane)
        ? codec_ldg<Codec>(tiles + (size_t) tile * Codec::TILE_WORDS + lane * Codec::LANE_WORDS) : Word{};
    FragB f0, f1;
    codec.tile(w, 0, f0, f1);
    const half2 v[4] = { f0[0], f0[1], f1[0], f1[1] };
    for (int m = 0; m < 8; ++m) {
        const float x = (m & 1) ? __high2float(v[m / 2]) : __low2float(v[m / 2]);
        const int n = lane / 4 + ((m & 4) ? 8 : 0), k = 2 * (lane % 4) + (m & 1) + ((m & 2) ? 8 : 0);
        W[(size_t) (nt * 16 + n) * in + kt * 16 + k] = x;
    }
}

void launch(int K, const uint32_t * t, float * w)
{
    const unsigned n = IN / 16 * (OUT / 16);
    switch (K) {
        case 4: codec_kernel<Mul1<4>><<<n, 32>>>(t, IN, OUT, w); break;
        case 5: codec_kernel<Mul1Wide<5>><<<n, 32>>>(t, IN, OUT, w); break;
        case 6: codec_kernel<Mul1Wide<6>><<<n, 32>>>(t, IN, OUT, w); break;
        case 7: codec_kernel<Mul1Wide<7>><<<n, 32>>>(t, IN, OUT, w); break;
        case 8: codec_kernel<Mul1Wide<8>><<<n, 32>>>(t, IN, OUT, w); break;
    }
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace

int main(int argc, char ** argv)
{
    const std::string dir = argc > 1 ? argv[1] : "tests/data/wide";
    int fails = 0;
    const std::vector<std::string> cases = { "k4_a", "k5_a", "k5_b", "k6_a", "k6_b", "k7_a", "k7_b", "k8_a", "k8_b" };
    for (const std::string & c : cases) {
        const int K = c[1] - '0';
        const std::string base = dir + "/" + c;
        const size_t words = (size_t) IN / 16 * OUT / 16 * formats::k_tile_u16(K);
        const auto tiles = load<uint16_t>(base + ".trellis.u16", words);
        const auto recon = load<uint16_t>(base + ".recon.f16", (size_t) IN * OUT);   // [in][out] fp16 bits

        uint16_t * d_t;
        float * d_w;
        TRUSS_CUDA(cudaMalloc(&d_t, words * 2));
        TRUSS_CUDA(cudaMalloc(&d_w, sizeof(float) * IN * OUT));
        TRUSS_CUDA(cudaMemcpy(d_t, tiles.data(), words * 2, cudaMemcpyHostToDevice));
        auto check = [&](const char * what) {
            std::vector<float> w((size_t) IN * OUT);
            TRUSS_CUDA(cudaDeviceSynchronize());
            TRUSS_CUDA(cudaMemcpy(w.data(), d_w, w.size() * 4, cudaMemcpyDeviceToHost));
            long bad = 0;
            for (int o = 0; o < OUT; ++o)
                for (int i = 0; i < IN; ++i)
                    bad += w[(size_t) o * IN + i] != __half2float(__ushort_as_half(recon[(size_t) i * OUT + o]));
            std::printf("%-5s %-22s vs exllamav3 reconstruct: %ld of %d differ  %s\n", c.c_str(), what, bad, IN * OUT,
                        bad ? "FAIL" : "ok");
            fails += bad != 0;
            TRUSS_CUDA(cudaMemset(d_w, 0xff, sizeof(float) * IN * OUT));
        };
        ref::trellis_dequant(d_t, K, IN, OUT, d_w, nullptr);
        check("ref::trellis_dequant");
        launch(K, (const uint32_t *) d_t, d_w);
        check(K == 4 ? "Mul1<4> (control)" : "Mul1Wide (GPU codec)");
        cudaFree(d_t);
        cudaFree(d_w);
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
