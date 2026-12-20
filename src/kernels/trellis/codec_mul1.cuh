// Trellis codec "mul1" (PAW X3 / exllamav3 EXL3 tiles, integer rates K = 1, 2, 3, 4; half-integer rates
// K = KA + 0.5 in Mul1Frac, exllamav3 v1.5.1 "frac" tiles; integer rates K = 5..8 in Mul1Wide, formats/trellis_k.h).
//
// Tile: 16x16 weights, 256 16-bit trellis states shifted K bits per weight, stored as 8*K uint32. Weight value =
// mul1 codebook of its state: bytesum(state * 0x83DCD12D) mapped to fp16 by one hfma2.
// Decode primitives are from llama-paw paw-x3.cu, a port of exllamav3 (MIT).
//
// Codec interface (a new codec is a new header with the same shape; kernels take the codec as a template):
//   template <int K> struct Codec {
//       static constexpr const char * NAME;
//       static constexpr int TILE_WORDS;     // uint32 words per tile
//       static constexpr int VEC_WORDS;      // words one warp-wide load covers: lane l loads word l if l < VEC_WORDS
//       static constexpr int TILES_PER_VEC;  // tiles in one such load
//       using Word;                          // what one lane loads: uint32_t, or uint2 (Mul1Wide, 2 words a lane)
//       static constexpr int LANE_WORDS;     // uint32 words in a Word: lane l loads words l * LANE_WORDS ...
//       __device__ explicit Codec(int lane); // per-lane constants, built once per kernel
//       __device__ bool loads(int lane) const;
//       // decode tile `sub` of the load whose word this lane holds in `w`; warp-synchronous (all 32 lanes)
//       __device__ void tile(Word w, int sub, FragB & f0, FragB & f1) const;
//       // the same tile as raw codes r with weight = r * RAW_SCALE + RAW_BIAS (before tile's fp16 rounding): a GEMV
//       // sums r * x in fp32 and applies the two constants once per output (dense/gemv_window.cu)
//       static constexpr float RAW_SCALE, RAW_BIAS;
//       __device__ void tile_raw(Word w, int sub, FragB & f0, FragB & f1) const;
//   };
// Kernels load a lane's Word with codec_ldcs / codec_ldg (below) at base + lane * LANE_WORDS; for the uint32_t
// codecs that is the plain one-word load, so their code is unchanged.
#pragma once
#include "mma.cuh"

namespace truss {
namespace mul1_detail {

__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift)
{
    const uint64_t merged = ((uint64_t) a << 32) | (uint64_t) b;
    return (uint32_t) (merged >> shift);
}
#define TRUSS_FSHF_IMM(dst, lo, hi, imm) asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define TRUSS_BFE16_IMM(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

// two states -> two weights
__device__ __forceinline__ half2 codebook2(uint32_t x0, uint32_t x1)
{
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    const uint32_t acc = 0x6400u;
    const uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
    const uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
    const half2 k_inv = __half2half2(__ushort_as_half(0x1eee));   //  1/147.7
    const half2 k_bias = __half2half2(__ushort_as_half(0xc931));  // -10.39
    const half2 h = __halves2half2(__ushort_as_half((uint16_t) sum0), __ushort_as_half((uint16_t) sum1));
    return __hfma2(h, k_inv, k_bias);
}

__device__ __forceinline__ void codebook8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
                                          uint32_t w5, uint32_t w6, uint32_t w7, FragB & f0, FragB & f1)
{
    f0[0] = codebook2(w0, w1);
    f0[1] = codebook2(w2, w3);
    f1[0] = codebook2(w4, w5);
    f1[1] = codebook2(w6, w7);
}

// The fp16 constants of codebook2 (0x1eee, 0xc931) as exact floats, and the raw codes they apply to: 1024 + bytesum,
// an integer fp16 holds exactly (0x6400 + bytesum is its bit pattern).
constexpr float RAW_SCALE = 887.f / 131072.f, RAW_BIAS = -10.3828125f;

// the 16 bits of c that start `sh` bits above its lowest bit. Shift up, shift down: the first shift may issue on the
// multiply-add pipe, a mask would share the integer pipe with the byte sums.
template <int SH> __device__ __forceinline__ uint32_t window16(uint32_t c)
{
    if constexpr (SH == 16) return c >> 16;
    else {
        uint32_t up;
        asm("shl.b32 %0, %1, %2;" : "=r"(up) : "r"(c), "n"(16 - SH));
        return up >> 16;
    }
}

__device__ __forceinline__ half2 raw2(uint32_t x0, uint32_t x1)
{
    const uint32_t s1 = __dp4a(x1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t s = __dp4a(x0 * 0x83DCD12Du, 0x01010101u, (s1 << 16) + 0x6400u);   // bytesum <= 1020: no carry
    return *reinterpret_cast<const half2 *>(&s);
}

// four states of one 32-bit chunk: window m starts SHm bits above the chunk's lowest bit
template <int SH0, int SH1, int SH2, int SH3> __device__ __forceinline__ void raw4(uint32_t c, FragB & f)
{
    f[0] = raw2(window16<SH0>(c), window16<SH1>(c));
    f[1] = raw2(window16<SH2>(c), window16<SH3>(c));
}

__device__ __forceinline__ void states8_k4(uint32_t a, uint32_t b, FragB & f0, FragB & f1)
{
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    TRUSS_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    TRUSS_BFE16_IMM(w6, b, 4);
    TRUSS_BFE16_IMM(w5, b, 8);
    TRUSS_BFE16_IMM(w4, b, 12);
    TRUSS_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    TRUSS_BFE16_IMM(w1, s, 4);
    TRUSS_BFE16_IMM(w0, s, 8);
    codebook8(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

__device__ __forceinline__ void states8_k1(uint32_t a, uint32_t b, int t_offset, FragB & f0, FragB & f1)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    b = fshift(b, a, (~t_offset) & 24);
    w7 = b & 0xffff;
    TRUSS_BFE16_IMM(w6, b, 1);
    TRUSS_BFE16_IMM(w5, b, 2);
    TRUSS_BFE16_IMM(w4, b, 3);
    TRUSS_BFE16_IMM(w3, b, 4);
    TRUSS_BFE16_IMM(w2, b, 5);
    TRUSS_BFE16_IMM(w1, b, 6);
    TRUSS_BFE16_IMM(w0, b, 7);
    codebook8(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

__device__ __forceinline__ void states8_k2(uint32_t a, uint32_t b, int t_offset, FragB & f0, FragB & f1)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    b = fshift(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffff;
    TRUSS_BFE16_IMM(w6, b, 2);
    TRUSS_BFE16_IMM(w5, b, 4);
    TRUSS_BFE16_IMM(w4, b, 6);
    TRUSS_BFE16_IMM(w3, b, 8);
    TRUSS_BFE16_IMM(w2, b, 10);
    TRUSS_BFE16_IMM(w1, b, 12);
    TRUSS_BFE16_IMM(w0, b, 14);
    codebook8(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

__device__ __forceinline__ void states8_k3(uint32_t a, uint32_t b, int s2, FragB & f0, FragB & f1)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = fshift(b, a, s2);
    w6 = w7 >> 3;
    w5 = w6 >> 3;
    w4 = w5 >> 3;
    w3 = fshift(b, a, s2 + 12);
    w2 = w3 >> 3;
    w1 = w2 >> 3;
    w0 = w1 >> 3;
    codebook8(w0 & 0xffff, w1 & 0xffff, w2 & 0xffff, w3 & 0xffff, w4 & 0xffff, w5 & 0xffff, w6 & 0xffff, w7 & 0xffff,
              f0, f1);
}

#undef TRUSS_FSHF_IMM
#undef TRUSS_BFE16_IMM

}  // namespace mul1_detail

template <int K>
struct Mul1 {
    static_assert(K >= 1 && K <= 4, "mul1: integer rates 1..4 (5..8: Mul1Wide; fractional: Mul1Frac)");
    static constexpr const char * NAME = "mul1";
    using Word = uint32_t;
    static constexpr int LANE_WORDS = 1;
    static constexpr int TILE_WORDS = 8 * K;
    static constexpr int TILES_PER_VEC = K == 1 ? 4 : K == 2 ? 2 : 1;
    static constexpr int VEC_WORDS = TILE_WORDS * TILES_PER_VEC;

    int lane, src_a = 0, src_b = 0, s2 = 0;

    __device__ explicit Mul1(int lane_) : lane(lane_)
    {
        if constexpr (K == 1) {
            src_b = lane >> 2;
            src_a = (src_b + 7) & 7;
        }
        if constexpr (K == 2) {
            const int i1 = lane >> 1;
            src_b = i1;
            src_a = (i1 + 15) & 15;
        }
        if constexpr (K == 3) {
            const int t_offset = lane << 3;
            const int b1 = (t_offset + 257) * 3;
            const int b2 = b1 + 21;
            const int i0 = (b1 - 16) / 32;
            const int i2 = (b2 - 1) / 32;
            s2 = (i2 + 1) * 32 - b2;
            src_a = i0 % 24;
            src_b = i2 % 24;
        }
    }

    __device__ bool loads(int l) const { return l < VEC_WORDS; }

    __device__ __forceinline__ void tile(uint32_t w, int sub, FragB & f0, FragB & f1) const
    {
        if constexpr (K == 4) {
            const uint32_t a = __shfl_sync(0xffffffffu, w, (lane + 31) & 31);
            mul1_detail::states8_k4(a, w, f0, f1);
        } else if constexpr (K == 1) {
            const int base = sub << 3;
            const uint32_t b = __shfl_sync(0xffffffffu, w, base + src_b);
            const uint32_t a = __shfl_sync(0xffffffffu, w, base + src_a);
            mul1_detail::states8_k1(a, b, lane << 3, f0, f1);
        } else if constexpr (K == 2) {
            const int base = sub << 4;
            const uint32_t b = __shfl_sync(0xffffffffu, w, base + src_b);
            const uint32_t a = __shfl_sync(0xffffffffu, w, base + src_a);
            mul1_detail::states8_k2(a, b, lane << 3, f0, f1);
        } else {
            const uint32_t a = __shfl_sync(0xffffffffu, w, src_a);
            const uint32_t b = __shfl_sync(0xffffffffu, w, src_b);
            mul1_detail::states8_k3(a, b, s2, f0, f1);
        }
    }

    static constexpr float RAW_SCALE = mul1_detail::RAW_SCALE, RAW_BIAS = mul1_detail::RAW_BIAS;

    __device__ __forceinline__ void tile_raw(uint32_t w, int sub, FragB & f0, FragB & f1) const
    {
        if constexpr (K == 4) {
            const uint32_t a = __shfl_sync(0xffffffffu, w, (lane + 31) & 31);
            mul1_detail::raw4<12, 8, 4, 0>(mul1_detail::fshift(w, a, 16), f0);
            mul1_detail::raw4<12, 8, 4, 0>(w, f1);
        } else if constexpr (K == 3) {
            const uint32_t a = __shfl_sync(0xffffffffu, w, src_a), b = __shfl_sync(0xffffffffu, w, src_b);
            mul1_detail::raw4<9, 6, 3, 0>(mul1_detail::fshift(b, a, s2 + 12), f0);
            mul1_detail::raw4<9, 6, 3, 0>(mul1_detail::fshift(b, a, s2), f1);
        } else {
            const int base = sub << (K == 1 ? 3 : 4);
            const uint32_t b = __shfl_sync(0xffffffffu, w, base + src_b), a = __shfl_sync(0xffffffffu, w, base + src_a);
            const int t = ~(lane << 3);
            const uint32_t c = mul1_detail::fshift(b, a, K == 1 ? t & 24 : (t & 8) << 1);
            mul1_detail::raw4<7 * K, 6 * K, 5 * K, 4 * K>(c, f0);
            mul1_detail::raw4<3 * K, 2 * K, K, 0>(c, f1);
        }
    }
};

// Half-integer rate K = KA + 0.5 (exllamav3 v1.5.1 frac, MASK 0xAAAA; TRACKER #118): a tile is a ring of
// 128 * (2 KA + 1) bits = 8 KA + 4 uint32, weight j's window ends at S(j) = (2 KA + 1)(j >> 1) + KA + (j & 1)(KA + 1)
// (formats/trellis_k.h). A lane's 8 windows (j = 8 lane + m) form two groups of four; a group spans
// 3 KA + 18 <= 32 bits, so one funnel shift of two ring words holds it: 4 shuffles per tile.
template <int KA>
struct Mul1Frac {
    static_assert(KA >= 1 && KA <= 4, "mul1 frac: KA 1..4");
    static constexpr const char * NAME = "mul1-frac";
    using Word = uint32_t;
    static constexpr int LANE_WORDS = 1;
    static constexpr int TILE_WORDS = 8 * KA + 4;
    static constexpr int TILES_PER_VEC = 1;
    static constexpr int VEC_WORDS = TILE_WORDS;
    static constexpr int P = 2 * KA + 1;                  // bits per pair of weights
    // window m of a group ends this many bits after the group's first bit (16 = the first window's end)
    static constexpr int D1 = 16 + KA + 1, D2 = 16 + P, D3 = 16 + P + KA + 1;

    int lane, wa[2] = {}, wb[2] = {}, sh[2] = {};

    __device__ explicit Mul1Frac(int lane_) : lane(lane_)
    {
        constexpr int R = 32 * TILE_WORDS;
        for (int g = 0; g < 2; ++g) {
            const int end0 = P * (4 * lane + 2 * g) + KA;    // window 8 lane + 4 g
            const int lo = ((end0 - 16) % R + R) % R;         // ring bit of the group's first (MSB) bit
            wa[g] = lo >> 5;
            wb[g] = (wa[g] + 1) % TILE_WORDS;
            sh[g] = 32 - (lo & 31);                           // chunk = 32 ring bits from lo, MSB first
        }
    }

    __device__ bool loads(int l) const { return l < VEC_WORDS; }

    __device__ __forceinline__ void tile(uint32_t w, int, FragB & f0, FragB & f1) const
    {
        uint32_t s[8];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t a = __shfl_sync(0xffffffffu, w, wa[g]);
            const uint32_t b = __shfl_sync(0xffffffffu, w, wb[g]);
            const uint32_t c = mul1_detail::fshift(b, a, sh[g]);
            s[4 * g + 0] = c >> 16;
            s[4 * g + 1] = (c >> (32 - D1)) & 0xffff;
            s[4 * g + 2] = (c >> (32 - D2)) & 0xffff;
            s[4 * g + 3] = (c >> (32 - D3)) & 0xffff;
        }
        mul1_detail::codebook8(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], f0, f1);
    }

    static constexpr float RAW_SCALE = mul1_detail::RAW_SCALE, RAW_BIAS = mul1_detail::RAW_BIAS;

    __device__ __forceinline__ void tile_raw(uint32_t w, int, FragB & f0, FragB & f1) const
    {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t a = __shfl_sync(0xffffffffu, w, wa[g]), b = __shfl_sync(0xffffffffu, w, wb[g]);
            mul1_detail::raw4<16, 32 - D1, 32 - D2, 32 - D3>(mul1_detail::fshift(b, a, sh[g]), g ? f1 : f0);
        }
    }
};

// Integer rates K = 5..8 (PAW X3.1 K6 / K8 packs, 12-09): a tile is 8 K = 40..64 uint32 words, more than one word a
// lane, so lane l loads the pair (2 l, 2 l + 1) as a uint2 (lanes >= 4 K load nothing). Ring bits are numbered as in
// Mul1Frac (word p >> 5, MSB first); weight j = 8 lane + m has the 16-bit window ending at ring bit (j + 1) K. A
// lane's 8 windows span 7 K + 16 <= 72 bits from S = (8 lane + 1) K - 16, so the four words from S's word hold
// them: three pair shuffles (6 shfl) per tile, then one funnel shift per weight.
template <int K>
struct Mul1Wide {
    static_assert(K >= 5 && K <= 8, "mul1 wide: integer rates 5..8");
    static constexpr const char * NAME = "mul1-wide";
    static constexpr int TILE_WORDS = 8 * K;
    static constexpr int TILES_PER_VEC = 1;
    static constexpr int VEC_WORDS = TILE_WORDS;
    using Word = uint2;
    static constexpr int LANE_WORDS = 2;

    int lane, p0 = 0, p1 = 0, p2 = 0, o = 0;
    bool odd = false;

    __device__ explicit Mul1Wide(int lane_) : lane(lane_)
    {
        constexpr int R = 32 * TILE_WORDS, HP = TILE_WORDS / 2;
        const int S = (((8 * lane + 1) * K - 16) % R + R) % R;   // ring bit of window 0's first (MSB) bit
        const int i0 = S >> 5;
        o = S & 31;
        odd = i0 & 1;
        p0 = i0 >> 1;
        p1 = (p0 + 1) % HP;
        p2 = (p0 + 2) % HP;
    }

    __device__ bool loads(int l) const { return l < TILE_WORDS / 2; }

    __device__ __forceinline__ void states(uint2 w, uint32_t (&s)[8]) const
    {
        const uint32_t x0 = __shfl_sync(0xffffffffu, w.x, p0), y0 = __shfl_sync(0xffffffffu, w.y, p0);
        const uint32_t x1 = __shfl_sync(0xffffffffu, w.x, p1), y1 = __shfl_sync(0xffffffffu, w.y, p1);
        const uint32_t x2 = __shfl_sync(0xffffffffu, w.x, p2);
        // words i0 .. i0 + 3 of the ring, as u3 (most significant, word i0) .. u0
        const uint32_t u3 = odd ? y0 : x0, u2 = odd ? x1 : y0, u1 = odd ? y1 : x1, u0 = odd ? x2 : y1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int sh = 128 - (o + 16 + m * K);   // LSB of the window in the 128-bit u3:u2:u1:u0
            const int q = sh >> 5;
            const uint32_t lo = q == 0 ? u0 : q == 1 ? u1 : q == 2 ? u2 : u3;
            const uint32_t hi = q == 0 ? u1 : q == 1 ? u2 : q == 2 ? u3 : 0u;
            s[m] = mul1_detail::fshift(lo, hi, sh & 31) & 0xffff;
        }
    }

    __device__ __forceinline__ void tile(uint2 w, int, FragB & f0, FragB & f1) const
    {
        uint32_t s[8];
        states(w, s);
        mul1_detail::codebook8(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], f0, f1);
    }

    static constexpr float RAW_SCALE = mul1_detail::RAW_SCALE, RAW_BIAS = mul1_detail::RAW_BIAS;

    __device__ __forceinline__ void tile_raw(uint2 w, int, FragB & f0, FragB & f1) const
    {
        uint32_t s[8];
        states(w, s);
        f0[0] = mul1_detail::raw2(s[0], s[1]), f0[1] = mul1_detail::raw2(s[2], s[3]);
        f1[0] = mul1_detail::raw2(s[4], s[5]), f1[1] = mul1_detail::raw2(s[6], s[7]);
    }
};

// A lane's Word at p (streaming / read-only cache loads).
template <class Codec>
__device__ __forceinline__ typename Codec::Word codec_ldcs(const uint32_t * p)
{
    return __ldcs(reinterpret_cast<const typename Codec::Word *>(p));
}
template <class Codec>
__device__ __forceinline__ typename Codec::Word codec_ldg(const uint32_t * p)
{
    return __ldg(reinterpret_cast<const typename Codec::Word *>(p));
}

}  // namespace truss
