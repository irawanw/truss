# Small ops: kernels/hc/, kernels/ffn/, kernels/ple/, kernels/sampling/

Memory-bound elementwise and per-row kernels around the GEMMs. Together ~12% of prefill time (nsys, TRACKER #51).
Rules they all follow: fp32 math, fixed reduction order (block or warp trees, no float atomics), one stream,
`THREADS = 256`; row reductions use one block per row (`hc`, `ple`) or one warp per row (`gdn`, `dsa`).

---

## `src/kernels/hc/hc_prefill.{cuh,cu}` — hyper-connections

The residual is 4 streams, `res [T][4][2560]` fp32. A block reads a mix of the streams and writes back gated.

```
hc mix:     xn[c] = RMSNorm(res[c]) ⊙ γ[c]                  (per stream c, γ [4][2560]; the converter folded 1 + w)
            gate  = W_up · silu(W_down · xn / 4)               (low rank 320; the two GEMMs run in Forward)
            mixed = (1/4) Σ_c xn[c] ⊙ sigmoid(gate[c])
            inject = W_inject · xn                             ([T][4]; skipped for the head mix)
hc combine: res[c] += out ⊙ 2 sigmoid(inject[c] / 4)
```

| function | contract |
|---|---|
| `expand(emb [T][d], T, hc, d, res)` | every stream = the embedding (start of the residual) |
| `norm(res, gamma, T, hc, d, eps, xn16, rstd)` | xn16 fp16 [T][hc][d] (GEMM input), rstd [T][hc] (for collapse) |
| `silu(lo, n, 1/hc, lo16)` | lo16 = silu(lo / hc) in fp16 |
| `collapse(res, rstd, gamma, gate, T, hc, d, mixed, mixed16)` | recomputes xn from res·rstd·γ in fp32; mixed16 nullable |
| `combine(res, out, inject, T, hc, d)` | in place |

## `src/kernels/hc/hc_sinkhorn.{cuh,cu}` — DeepSeek-V4 hyper-connections (mHC)

**What.** The residual is hc = 4 copies of d. Per sub-block: `sk_mix` (one fp32 projection fn [24][4d] of the flat
stream × rsqrt(mean² + norm_eps) → pre = sigmoid + hc_eps, post = 2 sigmoid, comb = row softmax + hc_eps, column
normalized, then `iters - 1` rounds of row / column normalization; scale [3], base [24]), `sk_collapse`
(y = Σ_c pre[c] res[c], fp32 + optional fp16), `sk_post` (res'[j] = post[j] x + Σ_i comb[i][j] res[i], in place
allowed), `sk_expand` (embedding into all copies, one-hot pre on copy 0). The pre a mix produces feeds the NEXT
sub-block's collapse. coef layout per token `[pre 4][post 4][comb 4×4]` (row = source copy).
**Shape / split.** hc == 4, d % 1024 == 0. `sk_mix` = partial kernel over (4d / 1024 chunks, T) blocks of 256 threads
(one float4 per thread; 25 sums incl. the sum of squares, warp xor + warps in order) into a workspace; `SkDims::res_ld` / `coef_ld` = row strides (deepseek41 keeps the coef in each residual row's tail; `ds41_ops_test` strided case is bit-identical)
(`sk_mix_ws_bytes(T)`), then one thread per token sums chunks in order and runs the Sinkhorn. Deterministic.
**Tested.** `ds41_ops_test` vs an fp64 transcription of `dsref` `hc_split_sinkhorn` / `hc_pre` / `hc_post` (rel ≤ 1e-7,
TRACKER #176). **Change it.** Prefill could run the projection as a GEMM; the elementwise parts are memory-bound.

## `src/kernels/ffn/ffn_ops.{cuh,cu}` — router and shared-expert elementwise

| function | contract |
|---|---|
| `route(logits [T][E], T, E, k, ids [T][k], wts [T][k])` | softmax, top-k (ties: lower id), weights renormalized over the k with sum clamped ≥ 2^-14; ids in descending probability (the reference's `partial_sort`); one warp per token, E ≤ 1024 (16 or 32 per lane) |
| `route_biased(logits, bias, T, E, k, score, renorm, eps, scale, ids, wts)` (`route_sigmoid.cu`) | s = score(logit): `Score::Sigmoid` (LFM2, DeepSeek-V3) or `Score::SqrtSoftplus` (DeepSeek-V4: sqrt(torch softplus, threshold 20)); top-k of s + bias choose (ties: lower id), chosen s weigh, / (sum + eps) when renorm, × scale; one warp per token, E % 32 == 0, E ≤ 1024. `route_sigmoid` = Sigmoid with eps 1e-6 (bit-identical to before, lfm_small_ops_test). DeepSeek: eps 1e-20, scale 1.5 (`ds41_ops_test`, #176) |
| `swiglu(g, u, n, mid16, stream, limit = 0)` | silu(g)·u → fp16 (down projection input); limit > 0 clamps gate ≤ limit, up to ±limit first |
| `scaled_add(routed, scale, y, T, d, out)` | out = scale·routed (+ y): ungated shared expert, routed scale |
| `shared_add(routed, y, gate [T], T, d, out)` | out = routed + y·sigmoid(gate) |
| `count(ids, n, counts)` | counts[ids[i]] += 1 (float atomics; `Pipeline::profile_routes`) |

The router logits are fp32 (cuBLAS SGEMM, `blocks::Linear::lin32`): top-10 of 512 has near-ties, and rounding the router
would flip them.

## `src/kernels/ple/ple_prefill.{cuh,cu}` — per-layer n-gram embedding block (layer 1)

```
key   = RMSNorm_c(W_key · emb) ⊙ γ_k,  query = RMSNorm_c(res) ⊙ γ_q            (per stream c)
s_c   = key_c · query_c / √2560 ;  gate_c = sigmoid(sign(s_c) √max(|s_c|, 1e-6))
gated_c = value ⊙ gate_c            (value = W_value · emb, shared by the streams)
normed  = RMSNorm_c(gated) ⊙ γ_conv
conv    = silu(Σ_k w[c][k] · normed[t − (K−1−k)·dil])      K = 4, dilation = n-gram size 3
res   += gated + conv
```

| function | contract |
|---|---|
| `gate(key, res, norm_key, norm_query, T, hc, d, eps, gate [T][hc])` | the three sums (Σk², Σr², Σ k γ_k r γ_q) in one block reduction |
| `apply(value, gate, norm_conv, conv_w fp16 [hc·d][K], hist, T, hc, d, K, dil, eps, normed, res)` | `hist` [(K−1)·dil][hc·d] carries the previous normed rows (zeros at start), updated; `normed` is scratch |

The hashing of token n-grams to table rows and the gather from the 48 GiB table run on the host
(`model/qwen4exp/ple.cc`, model-qwen4exp.md).

## `src/kernels/sampling/argmax.{cuh,cu}`

`sampling::argmax(x, n, out, stream)`: one 1024-thread block, ties → lowest index. Used by `truss_eval_argmax` so
greedy decoding copies 4 bytes instead of 1 MB of logits per token.

`sampling::argmax_prob(x, n, map, out, prob, stream)`: the same over a subset of logits, plus the maximum's softmax
probability: `out = map ? map[argmax] : argmax`, `prob = exp(x_max - logsumexp(x))`. The MTP draft head scores the
`draft_vocab` rows and stops drafting once `prob < Options::draft_min_p`.


## `src/kernels/sampling/sample.{cuh,cu}`

`sampling::sample(x [rows][n], n, rows, params, counter, out [rows], stream)`: one 1024-thread block per row. y = x /
temperature; the cut is a logit threshold (kept: y >= cut): min_p from the maximum, top-k and top-p by 40-step
bisection on the value (block reductions in a fixed order), so tokens tied at the cut are all kept; then Gumbel-max
over the kept tokens (argmax y − log(−log u), u from a splitmix64 hash of (seed, counter + row, token)): an exact draw
of the truncated softmax, deterministic for the same (seed, counter). Used by `truss_eval_sample` and
`truss_spec_step_sampled` (one launch for a whole verify window). Tested by `sample_test` (empirical frequencies vs
the exact truncated distribution within sampling noise, no draw outside the kept set, determinism; vocab 64-512 and
248,077).

## `src/kernels/sampling/penalty.{cuh,cu}`

`sampling::penalize(x [rows][n], n, rows, hist [rows][h], h, params, cnt, stream)`: repetition / frequency / presence
penalties in place, before `sample` (llama.cpp's order and formulas, as Strata's sampler: for a token seen c > 0
times in the row's history, x = x > 0 ? x / repeat : x · repeat, then x −= c · frequency + presence). Two launches of
one 256-thread block per row: count the history into `cnt` (device scratch [rows][n] ints, zero on entry) with
atomics, then the one thread whose `atomicExch` takes a token's count back to zero applies that token's penalty, so
each token is penalized once and `cnt` is zero again on return; O(h) per row, no sort. History ids < 0 or ≥ n are
skipped (rows are padded with −1). `penalty_rows(history, nh, feed, nfeed, rows, w, out)` (host, inline) builds the
verify rows' histories: row t = the last w of (history, feed[0..t]) — Strata's per-row rule, so draft tokens of
earlier rows count. Used by `truss_eval_sample` / `truss_spec_step_sampled` when a penalty is set (`truss_c.cu`
`penalize_rows`; the model keeps `cnt` [drafts + 1][n_vocab] = 4 MB at 3 drafts, allocated before the expert budget).
Tested by `sample_test` (bit-exact vs a host reference incl. −1 / out-of-range ids, `cnt` zero afterwards; vocab 512
and 248,077, h up to 4,096) and `penalty_rows_test` (host). Plan step A6 (`docs/PLAN-20261003-x31-tg140-pp4000.md`).
## Tested by

No unit test per small op: each is checked inside the layer chain. `qwen4exp_parity` checks the reference blocks
they implement against llama-paw; `qwen4exp_forward short/long` checks the engine chain (these kernels + the fast
GEMMs) against the fp32 reference chain at every layer (2.6–3.4e-4 at 12 tokens). A bug here shows up there as a
jump at the layer or block that uses the op.

---

## `src/kernels/spec/rollback.{cuh,cu}` — verify-window rollback

`tail_rows(old [H][w], H, rows [n][w], n, w, out)`: out = the last H rows of concat(old, rows). Carried row histories
(GDN conv rows, PLE conv history) after accepting n of a window's rows, from the pre-window snapshot and the saved
window rows (`Stage::accept` -> `blocks::Ple::accept`). `out` must not alias the inputs.

## `src/kernels/mtp/mtp_ops.{cuh,cu}` — MTP block input

`join(emb [T][d], enorm [d], hn16 [T][hc][d], T, hc, d, eps, out16 [T][hc][2d])`: per stream `[RMSNorm(emb)·enorm |
hn]`, the eh_proj input (llama-paw `graph_mtp`: `concat(e_norm repeated over streams, h_norm)`). `hn16` is the previous
hidden state normed per stream and scaled by hnorm (`hc::norm`). One block per token.

## Logit softcap: `kernels/head/softcap.cuh`, `softcap.cu`

`head::softcap(x, n, mult, cap, stream)`: `x = cap * tanh(x * mult / cap)` in place over a logit buffer (Muse Glimmer:
mult 0.19611613, cap 20).

- `ffn::relu_squared` (`kernels/ffn/ffn_ops.cuh`): y = (c tanh(max(x, 0) / c))^2, fp16 out.
- `norm::layer` (`kernels/norm/rms_norm.cuh`): LayerNorm of rows with weight and bias.
