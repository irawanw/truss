Integer K5..K8 decode fixtures (Mul1Wide, 12-09, PAW X3.1 K6/K8 packs). Random packed tiles (any bit pattern is a
valid trellis), seed 20261209: `k<K>_<a|b>.trellis.u16` = [8][40][16*K] uint16 (128 in x 640 out, k-slice major),
`k<K>_<a|b>.recon.f16` = exllamav3 v1.5.1 `ext.reconstruct(w, packed, K, mcg=False, mul1=True)` of it ([128][640]
fp16, input-major). `k4_a` is the same recipe at K4, a control for the harness (Mul1<4>).
