#!/usr/bin/env python3
"""A Basalt expert profile (data/profiles/*.prof) -> the usage file ExpertStore::load_usage reads (float32 [layer][expert]).

The profile ranks the experts of each MoE layer, hottest first; Basalt gives layer l a share of the card in proportion to
its weight (kLayerSlotWeights, src/models/mistral5). usage = weight / (rank + 1/2) orders all experts by that rule. A
profile layer past the model's MoE layers is the MTP block's: dropped, the engine ranks a drafter's experts first.
usage: basalt_profile.py PROFILE.prof CONFIG.json OUT.f32
"""
import json
import re
import sys

import numpy as np

# NemoChonk Nano, the 28 MoE layers (Basalt, MIT; THIRD_PARTY_NOTICES.md)
WEIGHTS = [1.412, 1.412, 1.412, 1.265, 1.353, 1.294, 1.0, 0.971, 1.088, 0.824, 0.882, 0.824, 0.912, 0.853, 1.0, 0.735, 0.971,
           0.794, 1.059, 1.0, 0.941, 0.735, 0.794, 0.794, 0.824, 0.824, 0.971, 1.059]


def main():
    prof, config, out = sys.argv[1:]
    b = open(prof, "rb").read()
    _, layers, experts, _, n = np.frombuffer(b, "<u4", 5)
    pairs = np.frombuffer(b, "<u2", 2 * n, 20).reshape(-1, 2)
    c = json.load(open(config))
    blocks = re.findall(r"[M*][-E]?", c.get("text_config", c)["hybrid_layer_pattern"])   # mixer, then its FFN if any
    moe = [l for l, b in enumerate(blocks) if b[1:] == "E"]
    if len(moe) != len(WEIGHTS) or layers < len(moe):
        raise SystemExit(f"{len(moe)} MoE layers, {len(WEIGHTS)} weights, {layers} profile layers")
    usage = np.zeros((len(blocks), experts), "<f4")
    for i, l in enumerate(moe):
        ranked = pairs[pairs[:, 0] == i, 1]
        if len(ranked) != experts:
            raise SystemExit(f"profile layer {i}: {len(ranked)} of {experts} experts")
        usage[l, ranked] = WEIGHTS[i] / (np.arange(experts) + 0.5)
    usage.tofile(out)
    print(f"{out}: {usage.shape}, MoE layers {moe[0]}..{moe[-1]}")


if __name__ == "__main__":
    main()
