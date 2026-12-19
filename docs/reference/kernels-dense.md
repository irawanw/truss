# Dense projections: kernels/dense/q8_gemm.cuh, q8_gemm.cu (prompt GEMMs, repack, quantize, rows), q8_gemv.cu (decode GEMVs)

All non-expert matrices of Flash-Next are Q8_0 (llama.cpp: blocks of 32 int8 with one fp16 scale), ~3.3 GiB: the
hyper-connection projections (10240→320, 320→10240, 10240→4), GDN qkv/z/alpha/beta/out, DSA q/k/v/idx/out, the
shared expert, PLE key/value, token_embd and the output head. The router (2560→512) and the shared-expert gate
(2560→1) are F32 and run as cuBLAS SGEMM in `blocks::Linear::lin32`, not here.

## Storage: `dense::Q8Matrix`

```
struct Q8Matrix { const int8_t * q;   // [out][in]      row o = output o, contiguous inputs
                  const half * d;     // [out][in / 32] one fp16 scale per 32-block
                  int in, out; };
```

GGUF stores Q8_0 as interleaved 34-byte blocks (fp16 d + 32 int8), which cannot be read with 16-byte vector loads.
`q8_repack` splits them once at load time into the aligned `q`/`d` arrays above. A contiguous run of rows is itself a
`Q8Matrix` (`blocks::Head::logits` tiles the 248320-row output matrix this way).

## Functions

| function | contract | numerics | speed (GPU 2) |
|---|---|---|---|
| `q8_repack(blocks, in, out, q, d, stream)` | GGUF Q8_0 blocks (device) → `Q8Matrix` storage; `in % 64 == 0` | exact | load time only |
| `q8_quantize_act(x, rows, in, xq, xd, stream)` (fp32 or **fp16** x overloads) | x [rows][in] → xq int8 [rows][in], xd fp16 [rows][in/32] | llama's Q8_1: d = amax/127, q = round(x/d) | 0.02–0.6 ms per matmul at 8K rows |
| `q8_gemm(W, xq, xd, rows, y, stream)` | y fp32 [rows][out] = W·x; any rows/out, `in % 64 == 0` | **exactly llama-paw's** (int32 block dot, fp32 fold `acc += c·d_w·d_x`), = `ref::linear(LLAMA)` to 3e-7 | 65–94 TOPS at 8K rows (TRACKER #43) |
| `q8_gemv(W, xq, xd, rows ≤ GEMV_ROWS = 8, y, stream)` | same as q8_gemm for decode rows | same, only fp32 summation order differs (= q8_gemm to 1.8e-7) | 720–780 GB/s on the big shapes; hc down 7.0 µs, hc up 6.4 µs at 1 row (was ~10.6 / ~15, TRACKER #83) |
| `q8_gemv_multi(W[], y[], n ≤ MULTI_MAX = 8, xq, xd, rows, stream)` | several matrices with the same `in` on the same activations, one launch | each matrix bit-identical to its own `q8_gemv` (mapping from `in` only) | 4 rows: hc down+inject 7.8 µs (2 launches 12.5), GDN inputs 58 µs (73), DSA inputs 51 µs (67), shared gate+up 6.7 µs (11.2) (`gemv_multi_test`) |
| `f32_gemv_multi(W[], out[], y[], n, in, x, rows, stream)` | the same for fp32 weights | each bit-identical to `f32_gemv` | router + hint router + shared gate 17.8 µs (3 launches 45.2) |
| `f32_gemv(W, in, out, x, rows, y, stream)` | fp32 W [out][in] · x for decode-sized rows (router, shared-expert gate) | `f32_gemv_multi` with one matrix: 1 or 2 warps per output (from `in`), fixed reduction order: row-invariant, unlike cuBLAS SGEMM, whose algorithm depends on the row count (it flipped near-tied experts: 1-token steps vs 4-token windows differed by 3% rel in logits, TRACKER #60) | `blocks::Linear::lin32` uses it for ≤ 32 rows, cuBLAS above |
| `q8_gemm_a16(W, x_half, rows, y, w16, cublas, stream)` | fp16 activations: dequantize W to `w16` (scratch, in·out halfs) then `cublasGemmEx` fp16 in / fp32 accumulate | one fp16 rounding of each weight (≤ 2^-12 rel); no activation quantization | 47–71 TFLOPS (TRACKER #44) |
| `q8_gemm_a16_grouped(W, G, x_half, rows, y, w16, cublas, stream)` | block-diagonal q8_gemm_a16: W [G R][K] = G blocks; row t group g: x[t][g K, (g+1) K) -> y[t][g R, (g+1) R); one dequant + `cublasGemmStridedBatchedEx` (batch = group, strides R K / K / R) | as q8_gemm_a16 | G x fewer FLOPs than the stacked dense product (DeepSeek wo_a, #194: prefill dense GEMMs 25 -> 11.6 ms/layer at 2,048 rows) |
| `q8_gemv_grouped_a16(W, G, x_half, rows, y, stream)` | the same block-diagonal product for decode rows (rows <= `GEMV_ROWS`) on the tensor-core gemv: the G blocks are G matrices of one `gemv_mma_a16` launch, `MultiQ8::xoff[i]` / `xstride` / `ystride[i]` give block g its input slice x[t][g K ..) and output y[t][g R ..); no dequantized copy. R % 16 == 0 (a 16-row tile stays in one block), G <= `MULTI_MAX`, TRUSS_GEMV_MMA on | int8 x fp16 exact in the mma, fp32 accumulation; rel. error vs fp64 1e-7 (the dequant path: 2e-4, it rounds each weight to fp16) | DS41 wo_a (8 x 1024 x 4096) at 4 rows: 49 us vs 216 us (10-22, `q8_grouped_gemv_test`) |
| `q8_gather(W, ids, n, q, d, stream)` | rows `ids` of W copied in Q8Matrix layout (q int8 [n][in], d fp16 [n][in/32]) into a new matrix: the MTP draft head over `Options::draft_vocab` (40,525 of 248,320 rows, 16% of the head's bytes) | exact | load time only |
| `q8_rows(W, ids, n, out, stream)` | out fp32 [n][in] = rows `ids` of W (token embedding) | exact | — |

## Which one runs (`blocks::Linear::lin`)

- `Activations::Q8_1` (default): `q8_quantize_act` (from the fp16 GEMM input), then `q8_gemv` if rows ≤ 8, else
  `q8_gemm`. Full-model KL to llama-paw's logits 0.0131 = llama's own run-to-run floor (TRACKER #53).
- `Activations::FP16`: `q8_gemm_a16`. Closer to exact math per matmul (~0.5% less error, TRACKER #33) but +3%
  perplexity on chat-format text vs Q8_1 (TRACKER #53), and slow for decode (it dequantizes the whole matrix per
  call). Used by the tests that compare against the fp32 reference.

## Kernel design (`q8_gemm`)

Block tile 128 outputs × 128 token rows, k chunks of 64 (two Q8 blocks) double-buffered with cp.async; 8 warps as
2 (outputs) × 4 (tokens), warp tile 64 × 32 = 4 × 4 `mma.m16n8k32.s8` (weights as A). One mma k-step is exactly one
Q8 block, so each int32 result is scaled once per block: `acc += float(c) · d_w · d_x`. Shared row stride `SK = 80`
bytes makes the fragment loads conflict-free. The per-block fold (~12 ALU ops per mma) is what limits it; tried and
rejected: magic-number int→float, 2 blocks/SM (spills), 64×128 tiles (all slower, TRACKER #43).

`q8_gemv` = `q8_gemv_multi` with one matrix (TRACKER #83). Per output: two 16-byte loads of weights and 8 `dp4a` per
activation row per 32-block. The mapping depends on `in` only (never the row count or the launch's other matrices):
- short rows (`in/32 < 32` blocks): LPO = 4, 8 or 16 lanes per output, several outputs per warp; lane l takes blocks
  l, l + LPO, ... (hc up, 320 inputs: was 22 of 32 lanes idle);
- long rows: WPO = 2 (≥ 128 blocks) or 4 (≥ 256) warps per output, warp w takes blocks lane + 32w, step 32·WPO,
  partials reduced in shared memory in warp order (hc down, 10240 → 324: was 324 warps on 82 SMs);
- otherwise one warp per output, lane l takes blocks l, l + 32, ...
Shuffle reduction inside the lane group. `ROWS` is a template parameter (1..8). Outputs of all matrices of a launch are
numbered through prefix sums (a short linear search per warp). `f32_gemv_multi`: lane l reads float4 l, l + 32, ...
(+ 32·32·w with 2 warps per output when `in` ≥ 2048), rows in groups of 8.

## Invariants

- `in % 64 == 0` for repack/gemm/a16 (all Flash-Next shapes satisfy it; 320 = 5·64), `in % 32 == 0` for gemv.
- Outputs are written, never accumulated: callers need no zeroing.
- **Row invariance:** `q8_gemm` and `q8_gemv` give each row a result independent of the other rows; the `_multi`
  forms also give each matrix a result independent of the matrices fused with it (`gemv_multi_test`). cuBLAS
  (`q8_gemm_a16`) does not: it picks algorithms by row count (2.5e-6 rel between row counts, `q8_gemm_test` prefix
  line, TRACKER #51).

## Tested by

`tests/unit/q8_gemm_test` on the 8 Flash-Next dense shapes, random weights: q8_gemm vs `ref::linear(LLAMA)` (gate
1e-5), a16 vs `ref::linear(FP32)` on fp16-exact inputs (gate 3e-4), gemv vs q8_gemm at 1/4/8 rows (gate 1e-6),
a16 prefix variance printed; timing for all paths.

## Change it

A faster dense path (e.g. a Q8 GEMM with fp16 activations on int8 tensor cores, or FP8): keep `Q8Matrix` and the
function contract, add the new function here, route to it in `blocks::Linear::lin`, and gate it in `q8_gemm_test` against
the matching `ref::linear` numerics.

## Int8 prompt GEMM with outlier channels: `int8_gemm.cuh`, `int8_gemm.cu`

For prompt rows on cards with int8 tensor cores. Ported from tqLLM `src/core/int8_gemm.*` (Apache-2.0; its NOTICE asks
ports to keep the credit in the file header). Both operands are int8 with one scale per row; cuBLASLt multiplies.

| function | contract |
|---|---|
| `Int8Gemm::matmul(w8, rows, k, x8, tok, y, ldo, s)` | unscaled int32 products; `k` and `ldo` multiples of 4. The first call of a shape times cuBLASLt's candidates (it synchronizes) and keeps the fastest |
| `int8_colmax` | accumulates each input channel's largest magnitude |
| `int8_outliers` | the `max_k` largest channels, ascending, and `keep` (0 for those, 1 for the rest) |
| `int8_quant_rows`, `int8_quant_rows_mul` | fp16 rows to int8 rows and scales; `_mul` multiplies the columns first (by `keep`) |
| `int8_gather` | copies the chosen channels out of the input or the weights |
| `int8_scale` | int32 to fp32 in place, optionally adding the `INT8_OUTLIERS` (32) channels' fp32 products |

A few activation channels are much larger than the rest and would set every row's step. They leave the int8 input and are
multiplied in floating point (LLM.int8(), Dettmers et al. 2022). Caller: `blocks::Linear::lin_trellis8`. Quality and
speed: model-muse-glimmer.md.
