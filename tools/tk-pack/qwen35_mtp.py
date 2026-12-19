#!/usr/bin/env python3
"""Qwen3.8-27B MTP head (the 15 `mtp.*` tensors of shard 18) -> a small TRUSS drafter GGUF.

The target (PAW-27B-X3.1) was converted without the MTP head; the upstream bf16 shard still has it. TRUSS shares the
target's token embedding and output head, so only shard 18 is needed. Matrices -> Q8_0, norms -> F32 (the same
convention as the DFlash2 drafter: weights Q8 at load). The file is opened by dense_hybrid as its own drafter file;
names are the upstream ones, so the binder is a straight read.

usage: PYTHONPATH=~/llama-paw/gguf-py ~/src/venvs/exl3new/bin/python qwen35_mtp.py \
           --src ~/models/qwen38-27b-mtp --out ~/models/qwen38-27b-mtp/mtp_q8.gguf
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import gguf

ARCH = "paw-dense"   # the family that owns the binding; the file itself carries tensors only

# (gguf name, upstream name, kind[: q8 | f32]) - the 15 mtp tensors
PLAN = [
    ("mtp.fc.weight", "mtp.fc.weight", "q8"),
    ("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight", "f32"),
    ("mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", "f32"),
    ("mtp.norm.weight", "mtp.norm.weight", "f32"),
    ("mtp.layers.0.input_layernorm.weight", "mtp.layers.0.input_layernorm.weight", "f32"),
    ("mtp.layers.0.post_attention_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight", "f32"),
    ("mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.q_proj.weight", "q8"),
    ("mtp.layers.0.self_attn.k_proj.weight", "mtp.layers.0.self_attn.k_proj.weight", "q8"),
    ("mtp.layers.0.self_attn.v_proj.weight", "mtp.layers.0.self_attn.v_proj.weight", "q8"),
    ("mtp.layers.0.self_attn.o_proj.weight", "mtp.layers.0.self_attn.o_proj.weight", "q8"),
    ("mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight", "f32"),
    ("mtp.layers.0.self_attn.k_norm.weight", "mtp.layers.0.self_attn.k_norm.weight", "f32"),
    ("mtp.layers.0.mlp.gate_proj.weight", "mtp.layers.0.mlp.gate_proj.weight", "q8"),
    ("mtp.layers.0.mlp.up_proj.weight", "mtp.layers.0.mlp.up_proj.weight", "q8"),
    ("mtp.layers.0.mlp.down_proj.weight", "mtp.layers.0.mlp.down_proj.weight", "q8"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--q-layout", choices=["as-is", "split-to-head"], default="as-is",
                    help="HF q_proj rows: as-is (per head) or [all q | all gate] reordered to per head")
    a = ap.parse_args()
    wmap = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))["weight_map"]
    shards = sorted({wmap[hf] for _, hf, _ in PLAN})
    from safetensors import safe_open
    handles = {s: safe_open(os.path.join(a.src, s), framework="pt", device="cpu") for s in shards}

    def get(name):
        t = handles[wmap[name]].get_tensor(name)
        if t.dtype != torch.bfloat16:
            raise SystemExit(f"{name}: unexpected dtype {t.dtype}")
        return t.float().numpy()

    w = gguf.GGUFWriter(a.out + ".tmp", ARCH)
    w.add_uint32(f"{ARCH}.mtp.layer_count", 1)
    t0, total, n = time.time(), 0, 0
    for name, hf, how in PLAN:
        x = np.ascontiguousarray(get(hf))
        if how == "f32":   # HF RMSNorm weights are zero-centred; the TRUSS/llama-paw converters add 1 (qwen.py:304)
            x = x + np.float32(1.0)
        if how == "q8" and name.endswith("self_attn.q_proj.weight") and a.q_layout == "split-to-head":
            out_rows, in_cols = x.shape
            H, D = 24, 256   # heads, head_dim of Qwen3.8-27B (validated against the shape below)
            assert out_rows == 2 * H * D, (out_rows, H, D)
            y = np.empty_like(x)
            for h in range(H):
                y[h * 2 * D : h * 2 * D + D] = x[h * D : h * D + D]
                y[h * 2 * D + D : h * 2 * D + 2 * D] = x[H * D + h * D : H * D + h * D + D]
            x = y
        if how == "f32":
            w.add_tensor(name, x, raw_shape=x.shape, raw_dtype=gguf.GGMLQuantizationType.F32)
            total += x.nbytes
        else:
            if x.ndim != 2 or x.shape[-1] % 32:
                raise SystemExit(f"{name}: bad shape {x.shape}")
            q = gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0)
            # raw_shape is the QUANTIZED byte shape: gguf-py converts it back to [out, in]
            w.add_tensor(name, q, raw_shape=(x.shape[0], x.shape[1] // 32 * 34),
                         raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            total += q.nbytes
        n += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 1e6:.1f} MB, {n} tensors, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
