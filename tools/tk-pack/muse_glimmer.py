#!/usr/bin/env python3
"""Muse Glimmer 1.5 (text) -> one TRUSS GGUF, architecture "muse-glimmer".

  --exl3 DIR   an exllamav3 pack (mul1 codes): every layer matrix is copied bit for bit as a trellis group
               (<name>.m3_trellis / .m3_suh / .m3_svh / .m3_meta)
  --bf16 DIR   the original checkpoint: the embedding and the output head (-> Q8_0) and every norm (-> F32)

The checkpoint's layer norms are centred (y = (1 + w) x / rms): the 1 is folded in here. The final norm is not. The
embedding norm has no weight: a vector of ones, so the engine runs it like the others.
usage: muse_glimmer.py --exl3 DIR --bf16 DIR --out FILE.gguf
"""
import argparse
import json
import os

import numpy as np

from exl3_gguf import F16, F32, I16, I32, Q8_0, Safetensors, q8_0, rate_code, write_gguf

MATS = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.gate_proj": "attn_gate", "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
NORMS = {"input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm",
         "pre_feedforward_layernorm": "ffn_norm", "post_feedforward_layernorm": "post_ffw_norm"}
LM = "model.language_model."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exl3", required=True)
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.bf16, "config.json")))["text_config"]
    n_layer, d = cfg["num_hidden_layers"], cfg["hidden_size"]
    local = [t == "sliding_attention" for t in cfg["layer_types"]]
    for l, (is_local, theta) in enumerate(zip(local, cfg["layer_rope_theta"])):
        if theta != (cfg["rope_parameters"]["rope_theta"] if is_local else 0):
            raise SystemExit(f"layer {l}: rope theta {theta} does not follow the layer type")
    ex, bf = Safetensors(a.exl3), Safetensors(a.bf16)

    tensors = []   # (name, type, ggml shape, bytes, writer -> iterator of buffers)
    add = lambda name, ty, shape, n, gen: tensors.append((name, ty, shape, n, gen))

    def table(name, src):
        shape, _ = bf.raw(src, "BF16")
        step = 4096

        def gen():
            for r in range(0, shape[0], step):
                yield q8_0(bf.f32(src, r, min(r + step, shape[0])))
        add(name, Q8_0, [shape[1], shape[0]], shape[0] * shape[1] // 32 * 34, gen)

    def vec(name, get):
        add(name, F32, [d], 4 * d, lambda: [get().astype("<f4")])

    table("token_embd.weight", LM + "embed_tokens.weight")
    table("output.weight", "lm_head.weight")
    vec("token_embd_norm.weight", lambda: np.ones(d))
    vec("output_norm.weight", lambda: bf.f32(LM + "norm.weight"))
    body = weights = 0
    for l in range(n_layer):
        s, b = f"{LM}layers.{l}.", f"blk.{l}."
        for src, dst in NORMS.items():
            vec(b + dst + ".weight", lambda k=s + src + ".weight": 1 + bf.f32(k))
        for src, dst in MATS.items():
            k = s + src
            if k + ".mul1" not in ex.at:
                raise SystemExit(f"{k}: not a mul1 trellis matrix")
            (ti, to, words), tr = ex.raw(k + ".trellis", "I16")
            (n_in,), su = ex.raw(k + ".suh", "F16")
            (n_out,), sv = ex.raw(k + ".svh", "F16")
            rows, cols = bf.raw(k + ".weight")[0]
            if (n_in, n_out, ti * 16, to * 16) != (cols, rows, cols, rows):
                raise SystemExit(f"{k}: pack is {n_out}x{n_in}, checkpoint {rows}x{cols}")
            kc = rate_code(words)
            add(b + dst + ".m3_trellis", I16, [words, ti * to], tr.nbytes, lambda x=tr: [x])
            add(b + dst + ".m3_suh", F16, [n_in], su.nbytes, lambda x=su: [x])
            add(b + dst + ".m3_svh", F16, [n_out], sv.nbytes, lambda x=sv: [x])
            add(b + dst + ".m3_meta", I32, [2, 1], 8, lambda c=kc: [np.array([c, 0], "<i4")])
            body += tr.nbytes + su.nbytes + sv.nbytes
            weights += rows * cols

    A = "muse-glimmer."
    meta = [("general.architecture", "muse-glimmer"), ("general.name", "Muse-Glimmer-1.5-30B"),
            (A + "block_count", n_layer), (A + "embedding_length", d),
            (A + "feed_forward_length", cfg["intermediate_size"]), (A + "context_length", cfg["max_position_embeddings"]),
            (A + "attention.head_count", cfg["num_attention_heads"]),
            (A + "attention.head_count_kv", cfg["num_key_value_heads"]), (A + "attention.key_length", cfg["head_dim"]),
            (A + "attention.sliding_window", cfg["sliding_window"]), (A + "attention.sliding_window_pattern", local),
            (A + "attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"]),
            (A + "attention.post_norm_rms_epsilon", cfg["post_norm_eps"]),
            (A + "attention.qk_scale", cfg["qk_scale_factor"]),
            (A + "rope.freq_base", float(cfg["rope_parameters"]["rope_theta"])),
            (A + "logit_scale", cfg["output_multiplier"]),
            (A + "final_logit_softcapping", cfg["final_logit_softcapping"])]
    size = write_gguf(a.out, meta, tensors)
    print(f"{a.out}: {len(tensors)} tensors, {size / 1e9:.2f} GB; layer matrices {body / 1e9:.2f} GB = "
          f"{body * 8 / weights:.3f} bpw")


if __name__ == "__main__":
    main()
