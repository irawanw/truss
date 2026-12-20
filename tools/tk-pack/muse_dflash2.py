#!/usr/bin/env python3
"""Muse-Glimmer-1.5-30B-assistant (DFlash2 drafter, BF16 safetensors) -> one TRUSS GGUF, architecture "dflash".

Matrices and the two selector tables -> Q8_0, norms and convolution base kernels -> F32. Names and shapes:
docs/reference/model-dflash2.md. The target's embedding and head are shared, so neither is in the file.
usage: muse_dflash2.py --drafter DIR --out FILE.gguf
"""
import argparse
import json
import os
import struct

import numpy as np

from exl3_gguf import ALIGN, F32, Q8_0, Safetensors, gs, kv, q8_0

TOP = {"fc.weight": "fc.weight", "hidden_norm.weight": "enc.output_norm.weight", "norm.weight": "output_norm.weight",
       "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
       "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
       "candidate_selector.successor_codebook": "selector_successor.weight"}
LAYER = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
         "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
         "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
         "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
         "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
         "mlp.down_proj.weight": "ffn_down.weight", "attention_conv.base_kernel": "attn_conv_base",
         "attention_conv.kernel_projection.weight": "attn_conv_proj.weight", "mlp_conv.base_kernel": "ffn_conv_base",
         "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight"}


def ints(key, v):
    return gs(key) + struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)


def flag(key, v):
    return gs(key) + struct.pack("<IB", 7, int(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Muse-Glimmer-1.5-30B-assistant")
    ap.add_argument("--global-window", type=int, default=16384, help="window of full_attention layers beside sliding ones")
    a = ap.parse_args()
    c = json.load(open(os.path.join(a.drafter, "config.json")))
    d, src = c["dflash_config"], Safetensors(a.drafter)
    names = dict(TOP)
    for l in range(c["num_hidden_layers"]):
        names.update({f"layers.{l}.{k}": f"blk.{l}.{v}" for k, v in LAYER.items()})
    if set(names) != set(src.at):
        raise SystemExit(f"tensor names differ: {sorted(set(names) ^ set(src.at))[:6]}")

    A = "dflash."
    num = [("general.architecture", "dflash"), ("general.name", a.name),
           (A + "block_count", c["num_hidden_layers"]), (A + "embedding_length", c["hidden_size"]),
           (A + "feed_forward_length", c["intermediate_size"]), (A + "context_length", c["max_position_embeddings"]),
           (A + "vocab_size", c["vocab_size"]), (A + "attention.head_count", c["num_attention_heads"]),
           (A + "attention.head_count_kv", c["num_key_value_heads"]), (A + "attention.key_length", c["head_dim"]),
           (A + "attention.layer_norm_rms_epsilon", float(c["rms_norm_eps"])),
           (A + "attention.sliding_window", c["sliding_window"]),
           (A + "rope.freq_base", float(c["rope_parameters"]["rope_theta"])), (A + "block_size", d["block_size"]),
           (A + "conv_kernel_size", d["conv_kernel_size"]), (A + "conv_group_size", d["conv_group_size"]),
           (A + "selector_rank", d["selector_rank"]), (A + "selector_top_k", d["selector_top_k"]),
           ("tokenizer.ggml.mask_token_id", d["mask_token_id"])]
    # the checkpoint names the layers whose output is read; the key counts layer inputs
    meta = [kv(k, v) for k, v in num] + [ints(A + "target_layers", [l + 1 for l in d["target_layer_ids"]]),
                                         flag(A + "attention.causal", c["is_causal"])]
    wide = [l for l, t in enumerate(c.get("layer_types", [])) if t == "full_attention"]
    if wide and len(wide) < c["num_hidden_layers"]:   # mixed windows
        meta += [ints(A + "global_layers", wide), kv(A + "global_window", a.global_window)]
    if c.get("no_rope_layers"):
        meta.append(ints(A + "no_rope_layers", c["no_rope_layers"]))
    out = []
    for s, t in names.items():
        shape = src.at[s][1]
        q8 = len(shape) == 2
        n = int(np.prod(shape))
        out.append((t, Q8_0 if q8 else F32, shape[::-1], n // 32 * 34 if q8 else 4 * n, s))
    head, off = b"GGUF" + struct.pack("<IQQ", 3, len(out), len(meta)) + b"".join(meta), 0
    for t, ty, shape, n, _ in out:
        head += gs(t) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", ty, off)
        off += -(-n // ALIGN) * ALIGN
    with open(a.out + ".tmp", "wb") as f:
        pad = lambda: f.write(b"\0" * (-f.tell() % ALIGN))
        f.write(head), pad()
        for t, ty, shape, n, s in out:
            at, rows = f.tell(), src.at[s][1][0]
            for r in range(0, rows, 4096):
                x = src.f32(s, r, min(r + 4096, rows))
                f.write((q8_0(x) if ty == Q8_0 else x.astype("<f4")).tobytes())
            if f.tell() - at != n:
                raise SystemExit(f"{t}: wrote {f.tell() - at} bytes, declared {n}")
            pad()
        f.flush(), os.fsync(f.fileno())
        size = f.tell()
    os.replace(a.out + ".tmp", a.out)
    print(f"{a.out}: {len(out)} tensors, {size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
