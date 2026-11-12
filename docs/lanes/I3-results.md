# I3 - cross-slot batched decode passes (measured)

Run 2026-11-12 23:27, bench status **OK**. Stage I3, docs/LANES-EXECUTOR.md.
One decode pass carries one row of each of S sequence slots (Pipeline::xrows, Options::xslot / TRUSS_XSLOT,
default off, golden unchanged). Greedy argmax, no drafts, no MTP, 8 DIFFERENT real prompts (E2/W1 stage-1 ids,
1024 ids each, 64 steps, n_ctx 196608, chunk 8192, served split 24 on GPU 2, TRUSS_SLOTS=8).
Every number below is with TRUSS_PROFILE_SECTIONS=1 (same caveat as I2).

xslot: 8874 of 24576 experts resident, ring 4.29 GB, 8 slots x 24576 positions

## Pass cost and throughput

| S | arm | ms/pass mean | median | min | max | tok/s aggregate | tok/s per slot |
|---|---|---|---|---|---|---|---|
| 1 | xrows | 20.311 | 19.890 | 18.045 | 25.510 | 49.2 | 49.2 |
| 1 | solo | 20.300 | 19.950 | 18.094 | 25.206 | 49.3 | 49.3 |
| 2 | xrows | 25.283 | 24.346 | 21.853 | 33.291 | 79.1 | 39.6 |
| 2 | solo | 40.518 | 39.673 | 37.323 | 49.102 | 49.4 | 49.4 |
| 4 | xrows | 37.944 | 36.547 | 32.760 | 59.515 | 105.4 | 26.4 |
| 4 | solo | 84.494 | 83.551 | 79.387 | 102.781 | 47.3 | 47.3 |
| 8 | xrows | 60.319 | 57.955 | 52.761 | 109.810 | 132.6 | 16.6 |
| 8 | solo | 172.077 | 171.024 | 165.483 | 212.858 | 46.5 | 46.5 |

`arm=solo` is the baseline: S separate one-row passes (what the server does today); its ms/pass column is
the whole S-pass group, `tok/s per slot` = aggregate / S. `arm=xrows` is ONE pass carrying the S rows.

- S=1: one cross-slot pass 20.311 ms vs 1 solo passes 20.300 ms -> **1.00x** wall, aggregate 49.2 vs 49.3 tok/s (per slot 49.2 vs 49.3).
- S=2: one cross-slot pass 25.283 ms vs 2 solo passes 40.518 ms -> **1.60x** wall, aggregate 79.1 vs 49.4 tok/s (per slot 39.6 vs 49.4).
- S=4: one cross-slot pass 37.944 ms vs 4 solo passes 84.494 ms -> **2.23x** wall, aggregate 105.4 vs 47.3 tok/s (per slot 26.4 vs 47.3).
- S=8: one cross-slot pass 60.319 ms vs 8 solo passes 172.077 ms -> **2.85x** wall, aggregate 132.6 vs 46.5 tok/s (per slot 16.6 vs 46.5).

## Correctness gate (row r's token == that slot decoding alone)

| S | rows checked | mismatches | verdict |
|---|---|---|---|
| 1 | 64 | 0 | OK |
| 2 | 128 | 1 | FIRST |
| | | | first mismatch row=1 step=15 batched=17 alone=19 |
| 4 | 256 | 1 | FIRST |
| | | | first mismatch row=1 step=15 batched=23 alone=19 |
| 8 | 512 | 29 | FIRST |
| | | | first mismatch row=3 step=35 batched=1819 alone=318 |

## Section split the bench printed (ms per pass, summed over both stages)

| S | arm | ple_attn_mix | mixer | hc_mix | moe_total | shared | combine | router | wait_plan | wait_copies | expert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solo | 3.167 | 9.331 | 2.542 | 31.954 | 0.424 | 8.872 | 2.037 | 1.607 | 1.884 | 4.674 |
| 1 | xrows | 7.621 | 17.046 | 4.500 | 60.543 | 0.713 | 12.973 | 3.849 | 3.053 | 3.602 | 8.834 |
| 2 | solo | 3.190 | 9.362 | 2.560 | 32.849 | 0.434 | 7.177 | 2.055 | 1.570 | 2.020 | 4.695 |
| 2 | xrows | 9.277 | 27.972 | 7.302 | 98.434 | 1.301 | 25.833 | 5.814 | 5.014 | 7.708 | 13.852 |
| 4 | solo | 3.172 | 9.412 | 2.596 | 33.450 | 0.453 | 7.759 | 2.099 | 1.666 | 2.523 | 4.706 |
| 4 | xrows | 16.169 | 51.220 | 12.914 | 193.003 | 2.430 | 46.280 | 9.822 | 8.553 | 19.039 | 24.205 |
| 8 | solo | 3.194 | 9.441 | 2.609 | 33.267 | 0.458 | 7.309 | 2.134 | 1.750 | 2.595 | 4.722 |
| 8 | xrows | 30.837 | 97.633 | 23.981 | 379.210 | 4.643 | 93.710 | 17.725 | 15.572 | 39.488 | 44.926 |

## GPU 1 (stage 0, x16, layers 0-23) - per pass, from the phase ranges of sect.csv.d0

| S | arm | passes | ple_attn_mix | mixer | hc_mix | moe_total | shared | combine | route_publish | wait_plan | wait_copies | window | cpu_join | helper_join | tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | xrows | 65 | 0.804 | 2.578 | 0.742 | 4.416 | 0.054 | 0.525 | 0.853 | 0.734 | 0.807 | 1.962 | 0.504 | 0.044 | 0.089 |
| 1 | solo | 65 | 0.804 | 2.577 | 0.743 | 4.449 | 0.052 | 0.506 | 0.853 | 0.746 | 0.831 | 1.962 | 0.483 | 0.043 | 0.088 |
| 2 | xrows | 65 | 0.810 | 3.091 | 0.747 | 5.538 | 0.064 | 0.865 | 0.883 | 0.880 | 1.432 | 2.272 | 0.861 | 0.046 | 0.091 |
| 2 | solo | 129 | 0.810 | 2.597 | 0.749 | 4.333 | 0.051 | 0.466 | 0.861 | 0.688 | 0.750 | 1.978 | 0.439 | 0.043 | 0.088 |
| 4 | xrows | 65 | 0.828 | 4.138 | 0.756 | 8.283 | 0.083 | 1.872 | 0.991 | 1.277 | 2.719 | 3.201 | 1.897 | 0.049 | 0.096 |
| 4 | solo | 257 | 0.812 | 2.605 | 0.751 | 4.365 | 0.051 | 0.487 | 0.863 | 0.729 | 0.732 | 1.986 | 0.460 | 0.043 | 0.088 |
| 8 | xrows | 65 | 0.853 | 6.232 | 0.770 | 13.641 | 0.107 | 2.984 | 1.192 | 1.703 | 5.676 | 4.952 | 3.032 | 0.062 | 0.109 |
| 8 | solo | 512 | 0.817 | 2.615 | 0.754 | 4.364 | 0.051 | 0.478 | 0.866 | 0.738 | 0.705 | 1.998 | 0.452 | 0.043 | 0.088 |

## GPU 2 (stage 1, x8, rest + head) - per pass, from the phase ranges of sect.csv.d1

| S | arm | passes | ple_attn_mix | mixer | hc_mix | moe_total | shared | combine | route_publish | wait_plan | wait_copies | window | cpu_join | helper_join | tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | xrows | 65 | 1.037 | 2.700 | 0.798 | 4.438 | 0.095 | 0.760 | 0.929 | 0.659 | 0.774 | 1.976 | 0.693 | 0.106 | 0.150 |
| 1 | solo | 65 | 1.039 | 2.700 | 0.799 | 4.422 | 0.096 | 0.767 | 0.928 | 0.644 | 0.775 | 1.974 | 0.701 | 0.106 | 0.152 |
| 2 | xrows | 65 | 1.152 | 3.299 | 0.840 | 6.253 | 0.125 | 0.978 | 1.015 | 0.887 | 1.822 | 2.395 | 0.948 | 0.120 | 0.165 |
| 2 | solo | 129 | 1.050 | 2.735 | 0.815 | 4.552 | 0.102 | 0.803 | 0.945 | 0.647 | 0.853 | 2.000 | 0.735 | 0.112 | 0.159 |
| 4 | xrows | 65 | 1.352 | 4.476 | 0.907 | 11.562 | 0.136 | 1.699 | 1.223 | 1.089 | 5.851 | 3.248 | 1.627 | 0.150 | 0.196 |
| 4 | solo | 257 | 1.087 | 2.793 | 0.853 | 5.181 | 0.118 | 0.896 | 0.992 | 0.710 | 1.355 | 2.004 | 0.849 | 0.119 | 0.164 |
| 8 | xrows | 65 | 1.658 | 6.736 | 0.917 | 21.556 | 0.147 | 2.334 | 1.533 | 1.621 | 13.221 | 5.027 | 2.288 | 0.148 | 0.196 |
| 8 | solo | 512 | 1.113 | 2.829 | 0.869 | 5.473 | 0.125 | 0.939 | 1.031 | 0.794 | 1.504 | 2.015 | 0.886 | 0.126 | 0.177 |

## Phase marks (lines of sect.csv.d0 / .d1 when the bench marked each phase)

| phase | S | d0 | d1 |
|---|---|---|---|
| reference-solo | 1 | 1 | 1 |
| xrows-warm | 1 | 1537 | 1537 |
| xrows-timed | 1 | 1729 | 1729 |
| xrows-end | 1 | 3265 | 3265 |
| solo-warm | 1 | 3265 | 3265 |
| solo-timed | 1 | 3457 | 3457 |
| solo-end | 1 | 4993 | 4993 |
| reference-solo | 2 | 4993 | 4993 |
| xrows-warm | 2 | 8065 | 8065 |
| xrows-timed | 2 | 8257 | 8257 |
| xrows-end | 2 | 9793 | 9793 |
| solo-warm | 2 | 9793 | 9793 |
| solo-timed | 2 | 10177 | 10177 |
| solo-end | 2 | 13249 | 13249 |
| reference-solo | 4 | 13249 | 13249 |
| xrows-warm | 4 | 19393 | 19393 |
| xrows-timed | 4 | 19585 | 19585 |
| xrows-end | 4 | 21121 | 21121 |
| solo-warm | 4 | 21121 | 21121 |
| solo-timed | 4 | 21889 | 21889 |
| solo-end | 4 | 28033 | 28033 |
| reference-solo | 8 | 28033 | 28033 |
| xrows-warm | 8 | 40321 | 40321 |
| xrows-timed | 8 | 40513 | 40513 |
| xrows-end | 8 | 42049 | 42049 |
| solo-warm | 8 | 42049 | 42049 |
| solo-timed | 8 | 43585 | 43585 |
| solo-end | 8 | 55873 | 55873 |

## How to read the mixer section

A cross-slot pass batches everything state-free (the q8 quant, the dense projections through `lin_multi`, the
MoE, the HC mix/combine, the GDN output norm, the PLE gate, embed and the head) and runs EVERY state-touching
kernel once per row - DSA rope/prepare_qkv/prepare_index/select/attention, GDN conv + delta-rule, PLE gather +
hist - against that row's own slot and position (the existing kernels at T=1, so each row is bit-identical to
the solo pass on its slot). The mixer section at S=8 therefore carries 8x the LAUNCHES of a solo pass: read it
as a pessimistic bound on the mixer, not as the batched mixer's cost. Batching those kernels per row (grid.z=T
with a per-row state offset, plus coalesced per-slot state allocs) is the follow-up this measurement prices.

