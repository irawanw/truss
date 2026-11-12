# I4 - cross-slot batched decode passes (measured)

Run 2026-11-13 00:39, bench status **OK**. Stage I4, docs/LANES-EXECUTOR.md.
One decode pass carries one row of each of S sequence slots (Pipeline::xrows, Options::xslot / TRUSS_XSLOT,
default off, golden unchanged). Greedy argmax, no drafts, no MTP, 8 DIFFERENT real prompts (E2/W1 stage-1 ids,
1024 ids each, 64 steps, n_ctx 196608, chunk 8192, served split 24 on GPU 2, TRUSS_SLOTS=8).
Every number below is with TRUSS_PROFILE_SECTIONS=1 (same caveat as I2).

xslot: 8874 of 24576 experts resident, ring 4.29 GB, 8 slots x 24576 positions

## Pass cost and throughput

| S | arm | ms/pass mean | median | min | max | tok/s aggregate | tok/s per slot |
|---|---|---|---|---|---|---|---|
| 1 | xrows | 20.301 | 19.845 | 18.295 | 25.514 | 49.3 | 49.3 |
| 1 | solo | 20.220 | 19.762 | 18.024 | 24.879 | 49.5 | 49.5 |
| 2 | xrows | 25.288 | 24.367 | 21.484 | 33.017 | 79.1 | 39.5 |
| 2 | solo | 40.575 | 39.870 | 37.318 | 49.001 | 49.3 | 49.3 |
| 4 | xrows | 37.752 | 36.139 | 32.644 | 58.875 | 106.0 | 26.5 |
| 4 | solo | 84.595 | 83.633 | 79.562 | 101.149 | 47.3 | 47.3 |
| 8 | xrows | 60.774 | 58.390 | 53.315 | 115.132 | 131.6 | 16.5 |
| 8 | solo | 171.886 | 170.818 | 164.787 | 211.591 | 46.5 | 46.5 |

`arm=solo` is the baseline: S separate one-row passes (what the server does today); its ms/pass column is
the whole S-pass group, `tok/s per slot` = aggregate / S. `arm=xrows` is ONE pass carrying the S rows.

- S=1: one cross-slot pass 20.301 ms vs 1 solo passes 20.220 ms -> **1.00x** wall, aggregate 49.3 vs 49.5 tok/s (per slot 49.3 vs 49.5).
- S=2: one cross-slot pass 25.288 ms vs 2 solo passes 40.575 ms -> **1.60x** wall, aggregate 79.1 vs 49.3 tok/s (per slot 39.5 vs 49.3).
- S=4: one cross-slot pass 37.752 ms vs 4 solo passes 84.595 ms -> **2.24x** wall, aggregate 106.0 vs 47.3 tok/s (per slot 26.5 vs 47.3).
- S=8: one cross-slot pass 60.774 ms vs 8 solo passes 171.886 ms -> **2.83x** wall, aggregate 131.6 vs 46.5 tok/s (per slot 16.5 vs 46.5).

## Correctness gate (row r's token == that slot decoding alone)

| S | rows checked | mismatches | verdict |
|---|---|---|---|
| 1 | 64 | 0 | OK |
| 2 | 128 | 0 | OK |
| 4 | 256 | 1 | FIRST |
| | | | first mismatch row=1 step=15 batched=17 alone=19 |
| 8 | 512 | 39 | FIRST |
| | | | first mismatch row=3 step=35 batched=318 alone=1819 |

## I4 teacher gate - BOTH arms fed the solo arm's token every step, so a mismatch cannot cascade

| S | rows | mismatches | solo margin < 0.05 | solo margin > 0.5 (BUG) | host argmax agrees | max solo margin of a mismatch | max logit diff, all rows | max logit diff, mismatches | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 0 | 0 | 0 | 0 | 0.0000 | 3.55 | 0 | EXACT (every row = that slot alone, fed the same tokens) |
| 2 | 128 | 1 | 1 | 0 | 0 | 0.0385 | 3.06 | 0.244 | REDUCTION ORDER (every mismatch has solo margin < 0.05) |
| 4 | 256 | 1 | 0 | 0 | 0 | 0.0534 | 4.07 | 0.237 | MIXED (mismatches between margin 0.05 and 0.5) |
| 8 | 512 | 2 | 1 | 0 | 0 | 0.0762 | 4.84 | 1.2 | MIXED (mismatches between margin 0.05 and 0.5) |

Per row and step (both argmax ids, the solo top1-top2 margin and the max |logit diff|): `xslot-gate.csv` next to sect.csv in the raw directory.

- S=2: first mismatch row=1 step=15 batched=23 alone=17 solo margin=0.0385, max |logit diff|=0.244.
- S=4: first mismatch row=1 step=26 batched=24 alone=23 solo margin=0.0534, max |logit diff|=0.237.
- S=8: first mismatch row=7 step=53 batched=27771 alone=8380 solo margin=0.0762, max |logit diff|=1.2.

## I4 layer bisect - max |solo - batched| of each row's residual after each layer

xslot: S=2 dump steps 14..15 (first mismatch step=15), 48 layers, raw to /tmp/lanes/i4/dump

S=2, step 14 (the teacher-fed replay; the step before the first mismatch is the control):

**first layer over 1e-2: layer 21, row 0, max |diff| 0.011**.

| layer | max abs diff | worst row |
|---|---|---|
| 0 | 4.9e-06 | 0 |
| 1 | 4.25e-06 | 0 |
| 2 | 2.11e-05 | 0 |
| 3 | 2.12e-05 | 0 |
| 4 | 2.25e-05 | 0 |
| 5 | 3.18e-05 | 0 |
| 6 | 2.87e-05 | 0 |
| 7 | 6.17e-05 | 0 |
| 8 | 6.08e-05 | 0 |
| 9 | 5.56e-05 | 0 |
| 10 | 5.49e-05 | 0 |
| 11 | 5.77e-05 | 0 |
| 12 | 0.000542 | 1 |
| 13 | 0.00054 | 1 |
| 14 | 0.000554 | 1 |
| 15 | 0.000557 | 1 |
| 16 | 0.000736 | 1 |
| 17 | 0.00443 | 0 |
| 18 | 0.00461 | 0 |
| 19 | 0.0032 | 0 |
| 20 | 0.00719 | 0 |
| 21 | 0.011 | 0 |
| 22 | 0.0148 | 0 |
| 23 | 0.0173 | 0 |
| 24 | 0.0153 | 0 |
| 25 | 0.0162 | 0 |
| 26 | 0.0193 | 0 |
| 27 | 0.0191 | 0 |
| 28 | 0.0198 | 0 |
| 29 | 0.0252 | 0 |
| 30 | 0.0373 | 1 |
| 31 | 0.0514 | 1 |
| 32 | 0.067 | 1 |
| 33 | 0.0738 | 1 |
| 34 | 0.0808 | 1 |
| 35 | 0.0833 | 1 |
| 36 | 0.232 | 0 |
| 37 | 0.232 | 0 |
| 38 | 0.232 | 0 |
| 39 | 0.205 | 0 |
| 40 | 0.271 | 0 |
| 41 | 0.272 | 0 |
| 42 | 0.228 | 0 |
| 43 | 0.229 | 0 |
| 44 | 0.313 | 1 |
| 45 | 0.314 | 1 |
| 46 | 0.945 | 0 |
| 47 | 0.982 | 0 |

S=2, step 15 (the teacher-fed replay; the step before the first mismatch is the control):

**first layer over 1e-2: layer 29, row 0, max |diff| 0.0105**.

| layer | max abs diff | worst row |
|---|---|---|
| 0 | 1.83e-07 | 0 |
| 1 | 1.03e-05 | 0 |
| 2 | 1.26e-05 | 0 |
| 3 | 1.95e-05 | 0 |
| 4 | 1.85e-05 | 0 |
| 5 | 3.77e-05 | 0 |
| 6 | 3.97e-05 | 0 |
| 7 | 8.71e-05 | 0 |
| 8 | 8.38e-05 | 0 |
| 9 | 8.74e-05 | 0 |
| 10 | 8.7e-05 | 0 |
| 11 | 9.7e-05 | 0 |
| 12 | 9.69e-05 | 0 |
| 13 | 0.000177 | 1 |
| 14 | 0.000245 | 1 |
| 15 | 0.000245 | 1 |
| 16 | 0.000286 | 1 |
| 17 | 0.000364 | 1 |
| 18 | 0.000352 | 1 |
| 19 | 0.000391 | 1 |
| 20 | 0.000964 | 0 |
| 21 | 0.000932 | 0 |
| 22 | 0.0032 | 0 |
| 23 | 0.0032 | 0 |
| 24 | 0.00753 | 0 |
| 25 | 0.00683 | 0 |
| 26 | 0.00664 | 0 |
| 27 | 0.00663 | 0 |
| 28 | 0.00629 | 0 |
| 29 | 0.0105 | 0 |
| 30 | 0.0182 | 1 |
| 31 | 0.0326 | 1 |
| 32 | 0.0417 | 0 |
| 33 | 0.0483 | 0 |
| 34 | 0.052 | 0 |
| 35 | 0.0745 | 0 |
| 36 | 0.118 | 0 |
| 37 | 0.116 | 0 |
| 38 | 0.116 | 0 |
| 39 | 0.142 | 0 |
| 40 | 0.147 | 0 |
| 41 | 0.182 | 0 |
| 42 | 0.227 | 0 |
| 43 | 0.228 | 0 |
| 44 | 0.343 | 0 |
| 45 | 0.369 | 0 |
| 46 | 0.579 | 0 |
| 47 | 0.594 | 0 |

S=4, step 25 (the teacher-fed replay; the step before the first mismatch is the control):

**first layer over 1e-2: layer 24, row 3, max |diff| 0.0108**.

| layer | max abs diff | worst row |
|---|---|---|
| 0 | 7.21e-06 | 2 |
| 1 | 1.55e-05 | 3 |
| 2 | 2.15e-05 | 0 |
| 3 | 0.000112 | 3 |
| 4 | 0.000174 | 3 |
| 5 | 0.000502 | 3 |
| 6 | 0.000502 | 3 |
| 7 | 0.000478 | 3 |
| 8 | 0.000437 | 3 |
| 9 | 0.000413 | 3 |
| 10 | 0.000408 | 3 |
| 11 | 0.000424 | 3 |
| 12 | 0.00044 | 3 |
| 13 | 0.000548 | 3 |
| 14 | 0.000569 | 3 |
| 15 | 0.000893 | 3 |
| 16 | 0.00114 | 3 |
| 17 | 0.0013 | 3 |
| 18 | 0.00147 | 3 |
| 19 | 0.00214 | 2 |
| 20 | 0.00292 | 2 |
| 21 | 0.00304 | 2 |
| 22 | 0.00399 | 2 |
| 23 | 0.00533 | 2 |
| 24 | 0.0108 | 3 |
| 25 | 0.0118 | 3 |
| 26 | 0.0144 | 3 |
| 27 | 0.014 | 3 |
| 28 | 0.0179 | 2 |
| 29 | 0.0234 | 3 |
| 30 | 0.0397 | 2 |
| 31 | 0.0567 | 2 |
| 32 | 0.0757 | 2 |
| 33 | 0.0879 | 2 |
| 34 | 0.086 | 2 |
| 35 | 0.0917 | 2 |
| 36 | 0.2 | 2 |
| 37 | 0.199 | 2 |
| 38 | 0.199 | 2 |
| 39 | 0.263 | 2 |
| 40 | 0.298 | 2 |
| 41 | 0.285 | 2 |
| 42 | 0.296 | 2 |
| 43 | 0.282 | 2 |
| 44 | 0.612 | 2 |
| 45 | 0.781 | 2 |
| 46 | 0.918 | 2 |
| 47 | 0.943 | 2 |

S=4, step 26 (the teacher-fed replay; the step before the first mismatch is the control):

**first layer over 1e-2: layer 23, row 2, max |diff| 0.0179**.

| layer | max abs diff | worst row |
|---|---|---|
| 0 | 4.45e-06 | 3 |
| 1 | 1.04e-05 | 3 |
| 2 | 2.51e-05 | 3 |
| 3 | 0.000142 | 3 |
| 4 | 0.000159 | 3 |
| 5 | 0.000427 | 3 |
| 6 | 0.000434 | 3 |
| 7 | 0.000416 | 3 |
| 8 | 0.000426 | 3 |
| 9 | 0.000451 | 3 |
| 10 | 0.000429 | 3 |
| 11 | 0.000844 | 3 |
| 12 | 0.000776 | 3 |
| 13 | 0.000843 | 3 |
| 14 | 0.000843 | 3 |
| 15 | 0.00111 | 3 |
| 16 | 0.00146 | 3 |
| 17 | 0.00136 | 3 |
| 18 | 0.0015 | 3 |
| 19 | 0.00264 | 2 |
| 20 | 0.00396 | 2 |
| 21 | 0.0039 | 2 |
| 22 | 0.00554 | 2 |
| 23 | 0.0179 | 2 |
| 24 | 0.0185 | 2 |
| 25 | 0.0176 | 2 |
| 26 | 0.017 | 2 |
| 27 | 0.0212 | 2 |
| 28 | 0.0243 | 2 |
| 29 | 0.0371 | 2 |
| 30 | 0.055 | 2 |
| 31 | 0.0643 | 2 |
| 32 | 0.0777 | 2 |
| 33 | 0.0859 | 2 |
| 34 | 0.0906 | 3 |
| 35 | 0.139 | 2 |
| 36 | 0.632 | 2 |
| 37 | 0.67 | 2 |
| 38 | 0.669 | 2 |
| 39 | 0.963 | 2 |
| 40 | 1.01 | 2 |
| 41 | 1.05 | 2 |
| 42 | 0.892 | 2 |
| 43 | 0.928 | 2 |
| 44 | 0.859 | 2 |
| 45 | 0.854 | 3 |
| 46 | 0.914 | 2 |
| 47 | 0.98 | 3 |

S=8, step 52 (the teacher-fed replay; the step before the first mismatch is the control):

**first layer over 1e-2: layer 22, row 5, max |diff| 0.0111**.

| layer | max abs diff | worst row |
|---|---|---|
| 0 | 1.89e-05 | 6 |
| 1 | 1.92e-05 | 6 |
| 2 | 4.48e-05 | 5 |
| 3 | 0.000119 | 2 |
| 4 | 0.000437 | 4 |
| 5 | 0.000605 | 4 |
| 6 | 0.000676 | 4 |
| 7 | 0.000661 | 4 |
| 8 | 0.00066 | 4 |
| 9 | 0.000662 | 4 |
| 10 | 0.000666 | 4 |
| 11 | 0.000616 | 4 |
| 12 | 0.000677 | 4 |
| 13 | 0.000846 | 4 |
| 14 | 0.00129 | 4 |
| 15 | 0.00218 | 4 |
| 16 | 0.00276 | 4 |
| 17 | 0.00286 | 4 |
| 18 | 0.00587 | 1 |
| 19 | 0.00567 | 1 |
| 20 | 0.0055 | 5 |
| 21 | 0.00531 | 1 |
| 22 | 0.0111 | 5 |
| 23 | 0.0115 | 5 |
| 24 | 0.0124 | 5 |
| 25 | 0.0134 | 5 |
| 26 | 0.014 | 4 |
| 27 | 0.0199 | 4 |
| 28 | 0.0236 | 4 |
| 29 | 0.0236 | 4 |
| 30 | 0.0259 | 5 |
| 31 | 0.0327 | 4 |
| 32 | 0.0407 | 4 |
| 33 | 0.044 | 4 |
| 34 | 0.0537 | 4 |
| 35 | 0.0995 | 4 |
| 36 | 0.319 | 4 |
| 37 | 0.327 | 4 |
| 38 | 0.342 | 4 |
| 39 | 0.426 | 4 |
| 40 | 0.461 | 4 |
| 41 | 0.537 | 4 |
| 42 | 0.505 | 4 |
| 43 | 0.476 | 4 |
| 44 | 1.1 | 4 |
| 45 | 1.44 | 4 |
| 46 | 1.54 | 4 |
| 47 | 1.53 | 4 |

S=8, step 53 (the teacher-fed replay; the step before the first mismatch is the control):

**first layer over 1e-2: layer 19, row 2, max |diff| 0.0191**.

| layer | max abs diff | worst row |
|---|---|---|
| 0 | 1.35e-05 | 0 |
| 1 | 3.75e-05 | 0 |
| 2 | 5.99e-05 | 2 |
| 3 | 0.00442 | 7 |
| 4 | 0.00575 | 7 |
| 5 | 0.00468 | 7 |
| 6 | 0.0066 | 7 |
| 7 | 0.00691 | 7 |
| 8 | 0.00656 | 7 |
| 9 | 0.00637 | 7 |
| 10 | 0.00623 | 7 |
| 11 | 0.00632 | 7 |
| 12 | 0.00635 | 2 |
| 13 | 0.00626 | 7 |
| 14 | 0.00624 | 2 |
| 15 | 0.00606 | 7 |
| 16 | 0.00642 | 2 |
| 17 | 0.00612 | 2 |
| 18 | 0.00911 | 2 |
| 19 | 0.0191 | 2 |
| 20 | 0.0164 | 2 |
| 21 | 0.019 | 2 |
| 22 | 0.0183 | 2 |
| 23 | 0.017 | 2 |
| 24 | 0.0179 | 2 |
| 25 | 0.0163 | 2 |
| 26 | 0.0162 | 2 |
| 27 | 0.0172 | 2 |
| 28 | 0.0172 | 7 |
| 29 | 0.0194 | 2 |
| 30 | 0.0321 | 0 |
| 31 | 0.0348 | 7 |
| 32 | 0.0457 | 4 |
| 33 | 0.0527 | 1 |
| 34 | 0.0555 | 4 |
| 35 | 0.0743 | 1 |
| 36 | 0.194 | 1 |
| 37 | 0.189 | 1 |
| 38 | 0.189 | 1 |
| 39 | 0.184 | 1 |
| 40 | 0.194 | 1 |
| 41 | 0.203 | 1 |
| 42 | 0.212 | 1 |
| 43 | 0.206 | 1 |
| 44 | 0.259 | 4 |
| 45 | 0.713 | 2 |
| 46 | 0.805 | 2 |
| 47 | 0.8 | 2 |


## Section split the bench printed (ms per pass, summed over both stages)

| S | arm | ple_attn_mix | mixer | hc_mix | moe_total | shared | combine | router | wait_plan | wait_copies | expert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solo | 3.160 | 9.323 | 2.551 | 32.101 | 0.422 | 8.361 | 2.028 | 1.551 | 1.929 | 4.688 |
| 1 | xrows | 7.281 | 16.344 | 4.509 | 60.337 | 0.711 | 12.548 | 3.847 | 3.020 | 3.613 | 8.850 |
| 2 | solo | 3.175 | 9.344 | 2.564 | 32.741 | 0.435 | 7.195 | 2.058 | 1.610 | 2.007 | 4.714 |
| 2 | xrows | 9.228 | 27.943 | 7.324 | 97.805 | 1.295 | 26.242 | 5.814 | 4.986 | 7.676 | 13.880 |
| 4 | solo | 3.186 | 9.402 | 2.600 | 33.010 | 0.450 | 7.110 | 2.103 | 1.698 | 2.438 | 4.718 |
| 4 | xrows | 16.092 | 51.142 | 12.933 | 193.265 | 2.422 | 45.058 | 9.822 | 8.797 | 18.711 | 24.285 |
| 8 | solo | 3.214 | 9.431 | 2.615 | 32.780 | 0.454 | 8.198 | 2.132 | 1.689 | 2.619 | 4.732 |
| 8 | xrows | 30.389 | 97.518 | 24.014 | 378.102 | 4.628 | 96.062 | 17.732 | 15.287 | 39.553 | 45.003 |

## GPU 1 (stage 0, x16, layers 0-23) - per pass, from the phase ranges of sect.csv.d0

| S | arm | passes | ple_attn_mix | mixer | hc_mix | moe_total | shared | combine | route_publish | wait_plan | wait_copies | window | cpu_join | helper_join | tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | xrows | 65 | 0.807 | 2.574 | 0.746 | 4.408 | 0.053 | 0.529 | 0.855 | 0.720 | 0.806 | 1.970 | 0.504 | 0.044 | 0.089 |
| 1 | solo | 65 | 0.808 | 2.572 | 0.746 | 4.424 | 0.051 | 0.495 | 0.853 | 0.724 | 0.822 | 1.969 | 0.469 | 0.043 | 0.088 |
| 2 | xrows | 65 | 0.817 | 3.084 | 0.750 | 5.491 | 0.063 | 0.899 | 0.881 | 0.930 | 1.325 | 2.284 | 0.891 | 0.047 | 0.090 |
| 2 | solo | 129 | 0.814 | 2.592 | 0.753 | 4.370 | 0.050 | 0.475 | 0.861 | 0.708 | 0.757 | 1.988 | 0.446 | 0.044 | 0.088 |
| 4 | xrows | 65 | 0.834 | 4.129 | 0.757 | 8.325 | 0.081 | 1.743 | 0.986 | 1.282 | 2.746 | 3.220 | 1.763 | 0.050 | 0.097 |
| 4 | solo | 257 | 0.818 | 2.602 | 0.756 | 4.373 | 0.051 | 0.503 | 0.864 | 0.727 | 0.730 | 1.996 | 0.477 | 0.043 | 0.088 |
| 8 | xrows | 65 | 0.858 | 6.208 | 0.769 | 13.534 | 0.106 | 3.205 | 1.195 | 1.612 | 5.644 | 4.964 | 3.255 | 0.059 | 0.108 |
| 8 | solo | 512 | 0.820 | 2.611 | 0.758 | 4.353 | 0.049 | 0.484 | 0.867 | 0.683 | 0.742 | 2.007 | 0.454 | 0.043 | 0.088 |

## GPU 2 (stage 1, x8, rest + head) - per pass, from the phase ranges of sect.csv.d1

| S | arm | passes | ple_attn_mix | mixer | hc_mix | moe_total | shared | combine | route_publish | wait_plan | wait_copies | window | cpu_join | helper_join | tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | xrows | 65 | 1.040 | 2.695 | 0.801 | 4.427 | 0.095 | 0.765 | 0.927 | 0.647 | 0.771 | 1.981 | 0.699 | 0.105 | 0.151 |
| 1 | solo | 65 | 1.036 | 2.695 | 0.802 | 4.401 | 0.094 | 0.767 | 0.920 | 0.610 | 0.793 | 1.978 | 0.699 | 0.106 | 0.150 |
| 2 | xrows | 65 | 1.155 | 3.297 | 0.841 | 6.255 | 0.123 | 0.979 | 1.021 | 0.862 | 1.847 | 2.394 | 0.950 | 0.118 | 0.161 |
| 2 | solo | 129 | 1.053 | 2.728 | 0.815 | 4.573 | 0.103 | 0.785 | 0.947 | 0.665 | 0.844 | 2.007 | 0.734 | 0.106 | 0.150 |
| 4 | xrows | 65 | 1.356 | 4.465 | 0.908 | 11.610 | 0.134 | 1.579 | 1.227 | 1.206 | 5.765 | 3.263 | 1.509 | 0.147 | 0.194 |
| 4 | solo | 257 | 1.096 | 2.789 | 0.852 | 5.148 | 0.116 | 0.897 | 0.995 | 0.743 | 1.284 | 2.007 | 0.841 | 0.120 | 0.169 |
| 8 | xrows | 65 | 1.706 | 6.744 | 0.921 | 21.668 | 0.147 | 2.534 | 1.527 | 1.586 | 13.365 | 5.034 | 2.488 | 0.147 | 0.197 |
| 8 | solo | 512 | 1.118 | 2.826 | 0.871 | 5.456 | 0.124 | 0.932 | 1.029 | 0.800 | 1.481 | 2.019 | 0.880 | 0.124 | 0.176 |

## Phase marks (lines of sect.csv.d0 / .d1 when the bench marked each phase)

| phase | S | d0 | d1 |
|---|---|---|---|
| reference-solo | 1 | 1 | 1 |
| xrows-warm | 1 | 1537 | 1537 |
| xrows-timed | 1 | 1729 | 1729 |
| xrows-end | 1 | 3265 | 3265 |
| teacher-gate | 1 | 3265 | 3265 |
| teacher-end | 1 | 4801 | 4801 |
| solo-warm | 1 | 4801 | 4801 |
| solo-timed | 1 | 4993 | 4993 |
| solo-end | 1 | 6529 | 6529 |
| reference-solo | 2 | 6529 | 6529 |
| xrows-warm | 2 | 9601 | 9601 |
| xrows-timed | 2 | 9793 | 9793 |
| xrows-end | 2 | 11329 | 11329 |
| teacher-gate | 2 | 11329 | 11329 |
| teacher-end | 2 | 12865 | 12865 |
| dump-replay | 2 | 12865 | 12865 |
| dump-end | 2 | 14017 | 14017 |
| solo-warm | 2 | 14017 | 14017 |
| solo-timed | 2 | 14401 | 14401 |
| solo-end | 2 | 17473 | 17473 |
| reference-solo | 4 | 17473 | 17473 |
| xrows-warm | 4 | 23617 | 23617 |
| xrows-timed | 4 | 23809 | 23809 |
| xrows-end | 4 | 25345 | 25345 |
| teacher-gate | 4 | 25345 | 25345 |
| teacher-end | 4 | 26881 | 26881 |
| dump-replay | 4 | 26881 | 26881 |
| dump-end | 4 | 30121 | 30121 |
| solo-warm | 4 | 30121 | 30121 |
| solo-timed | 4 | 30889 | 30889 |
| solo-end | 4 | 37033 | 37033 |
| reference-solo | 8 | 37033 | 37033 |
| xrows-warm | 8 | 49321 | 49321 |
| xrows-timed | 8 | 49513 | 49513 |
| xrows-end | 8 | 51049 | 51049 |
| teacher-gate | 8 | 51049 | 51049 |
| teacher-end | 8 | 52585 | 52585 |
| dump-replay | 8 | 52585 | 52585 |
| dump-end | 8 | 64249 | 64249 |
| solo-warm | 8 | 64249 | 64249 |
| solo-timed | 8 | 65785 | 65785 |
| solo-end | 8 | 78073 | 78073 |

## How to read the mixer section

A cross-slot pass batches everything state-free (the q8 quant, the dense projections through `lin_multi`, the
MoE, the HC mix/combine, the GDN output norm, the PLE gate, embed and the head) and runs EVERY state-touching
kernel once per row - DSA rope/prepare_qkv/prepare_index/select/attention, GDN conv + delta-rule, PLE gather +
hist - against that row's own slot and position (the existing kernels at T=1, so each row is bit-identical to
the solo pass on its slot). The mixer section at S=8 therefore carries 8x the LAUNCHES of a solo pass: read it
as a pessimistic bound on the mixer, not as the batched mixer's cost. Batching those kernels per row (grid.z=T
with a per-row state offset, plus coalesced per-slot state allocs) is the follow-up this measurement prices.

