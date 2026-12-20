#!/usr/bin/env python3
"""NemoChonk Nano (text trunk + MTP block) -> one TRUSS GGUF, architecture "nemochonk".

  --exl3 DIR    an exllamav3 pack (mul1 codes): every trellis matrix is copied bit for bit; a layer's routed experts are
                joined into one table per matrix (ffn_up_exps = w1, ffn_down_exps = w2)
  --embed FILE  the original embedding, raw BF16 [vocab][d] (-> Q8_0)

Folded in here, so the engine reads plain factors: the wide residual's read = sigmoid(read_logit), keep =
1 - max_forget sigmoid(-retention_logit), write = 2 sigmoid(write_logit); the delta-product decay A = -exp(A_log).
usage: nemochonk.py --exl3 DIR --embed FILE --out FILE.gguf
"""
import argparse
import json
import os

import numpy as np

from exl3_gguf import F16, F32, I16, I32, Q8_0, Safetensors, q8_0, rate_code, write_gguf

LM = "model.language_model."
sigmoid = lambda x: 1 / (1 + np.exp(-x.astype(np.float64)))


class Pack:
    def __init__(self, exl3, cfg):
        self.ex, self.cfg, self.tensors, self.used = Safetensors(exl3), cfg, [], set()

    def add(self, name, ty, shape, n, gen):
        self.tensors.append((name, ty, shape, n, gen))

    def raw(self, key, dtype=None):
        self.used.add(key)
        return self.ex.raw(key, dtype)

    def get(self, key):
        """a BF16 / F16 / F32 tensor as float32"""
        shape, b = self.raw(key)
        ty = self.ex.at[key][0]
        if ty == "BF16":
            x = (b.view("<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            x = b.view({"F16": "<f2", "F32": "<f4"}[ty]).astype(np.float32)
        return x.reshape(shape)

    def f32(self, name, x):
        x = np.ascontiguousarray(x, "<f4")
        self.add(name, F32, list(x.shape[::-1]), x.nbytes, lambda: [x])

    def copy(self, name, key):
        self.f32(name, self.get(key))

    def trellis(self, name, keys, n_in, n_out):
        """one table of len(keys) matrices n_out x n_in, in key order"""
        parts, meta, off = [], [], 0
        for k in keys:
            (), _ = self.raw(k + ".mul1", "I32")
            (ti, to, words), tr = self.raw(k + ".trellis", "I16")
            su, sv = self.raw(k + ".suh", "F16"), self.raw(k + ".svh", "F16")
            if (ti * 16, to * 16, su[0], sv[0]) != (n_in, n_out, [n_in], [n_out]):
                raise SystemExit(f"{k}: {ti * 16} -> {to * 16}, expected {n_in} -> {n_out}")
            parts.append((tr, su[1], sv[1]))
            meta.append((rate_code(words), off))
            off += tr.nbytes // 2
        n, m = len(keys), np.array(meta, "<i4")
        rates = {k for k, _ in meta}
        shape = [off] if len(rates) > 1 or n > 1 else [off * 256 // (n_in * n_out), n_in * n_out // 256]
        dim = lambda w: [w, n] if n > 1 else [w]
        self.add(name + ".m3_trellis", I16, shape, 2 * off, lambda: (p[0] for p in parts))
        self.add(name + ".m3_suh", F16, dim(n_in), 2 * n_in * n, lambda: (p[1] for p in parts))
        self.add(name + ".m3_svh", F16, dim(n_out), 2 * n_out * n, lambda: (p[2] for p in parts))
        self.add(name + ".m3_meta", I32, [2, n], 8 * n, lambda: [m])

    def residual(self, name, key):
        read, keep, write = (self.get(f"{key}.{k}_logit") for k in ("reader.read", "writer.retention", "writer.write"))
        self.f32(name, np.stack([sigmoid(read), 1 - self.cfg["wide_residual_max_forget"] * sigmoid(-keep), 2 * sigmoid(write)]))

    def gdp(self, b, m):
        c, d = self.cfg, self.cfg["hidden_size"]
        h, r = c["gdp_n_qk_heads"], c["gdp_num_householder"]
        q, v = h * c["gdp_qk_head_dim"], h * c["gdp_v_head_dim"]
        for dst, src, i, o in (("q", "q_proj", d, q), ("k", "k_proj", d, q * r), ("v", "v_proj", d, v * r),
                               ("gate", "o_gate_proj", d, v), ("out", "o_proj", v, d)):
            self.trellis(f"{b}gdp_{dst}", [m + src], i, o)
        conv = self.get(m + "conv1d.weight")
        self.f32(b + "gdp_conv.weight", conv.reshape(q + q * r + v * r, c["gdp_conv_kernel_size"]))
        self.f32(b + "gdp_ab.weight", np.concatenate([self.get(m + "decay_proj.weight"), self.get(m + "beta_proj.weight")]))
        self.f32(b + "gdp_a", -np.exp(self.get(m + "A_log").astype(np.float64)))
        self.copy(b + "gdp_dt_bias", m + "dt_bias")
        self.copy(b + "gdp_norm.weight", m + "o_norm.weight")

    def dsa(self, b, m):
        c, d = self.cfg, self.cfg["hidden_size"]
        q, kv = c["num_attention_heads"] * c["head_dim"], c["num_key_value_heads"] * c["head_dim"]
        for dst, src, i, o in (("q", "q_proj", d, q), ("k", "k_proj", d, kv), ("v", "v_proj", d, kv), ("output", "o_proj", q, d)):
            self.trellis(f"{b}attn_{dst}", [m + src], i, o)
        for dst, src in (("q", "wq_b"), ("k", "wk"), ("w", "weights_proj")):
            self.copy(f"{b}indexer_{dst}.weight", f"{m}indexer_{src}.weight")
        for dst, src in (("q_norm", "q_input_norm"), ("k_norm", "k_norm")):
            for part in ("weight", "bias"):
                self.copy(f"{b}indexer_{dst}.{part}", f"{m}indexer_{src}.{part}")

    def moe(self, b, f):
        c, d = self.cfg, self.cfg["hidden_size"]
        lat, ff, n = c["moe_expert_latent_dim"], c["moe_expert_hidden_dim"], c["moe_num_experts"]
        self.copy(b + "ffn_gate_inp.weight", f + "gate.weight")
        self.copy(b + "exp_probs_b.bias", f + "router_biases")
        self.copy(b + "moe_norm.weight", f + "shortcut_moe_pre_norm.weight")
        self.copy(b + "ffn_latent_norm.weight", f + "routed_expert_norm.weight")
        self.trellis(b + "ffn_latent_down", [f + "routed_expert_down_proj"], d, lat)
        self.trellis(b + "ffn_latent_up", [f + "routed_expert_up_proj"], lat, d)
        self.trellis(b + "ffn_up_shexp", [f + "shared_w1"], d, ff)
        self.trellis(b + "ffn_down_shexp", [f + "shared_w2"], ff, d)
        self.trellis(b + "ffn_up_exps", [f"{f}experts.{e}.w1" for e in range(n)], lat, ff)
        self.trellis(b + "ffn_down_exps", [f"{f}experts.{e}.w2" for e in range(n)], ff, lat)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exl3", required=True)
    ap.add_argument("--embed", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = json.load(open(os.path.join(a.exl3, "config.json")))["text_config"]
    d, vocab, pattern = c["hidden_size"], c["vocab_size"], c["hybrid_layer_pattern"]
    want = {"ffn_type": "squared_relu", "moe_router_bias_space": "score", "moe_shortcut_pos1": True, "tie_word_embeddings": False,
            "moe_num_shared_experts": 1, "moe_expert_latent_rms_norm": True, "gdp_decay_lower_bound": None}
    for k, v in want.items():
        if c.get(k, v) != v:
            raise SystemExit(f"config {k} = {c[k]}, this converter handles {v}")
    p = Pack(a.exl3, c)
    emb = np.memmap(a.embed, "<u2", "r").reshape(vocab, d)
    rows = 4096
    p.add("token_embd.weight", Q8_0, [d, vocab], vocab * d // 32 * 34,
          lambda: (q8_0((emb[i:i + rows].astype(np.uint32) << 16).view(np.float32)) for i in range(0, vocab, rows)))
    p.trellis("output", ["lm_head"], d, vocab)
    p.copy("output_norm.weight", LM + "norm.weight")
    p.f32("output_res.weight", sigmoid(p.get(LM + "wide_residual_readout.read_logit")))
    blocks = []
    for ch in pattern:   # a mixer opens a block, an FFN joins the block before it
        blocks.append(ch) if ch in "M*" else blocks.__setitem__(-1, blocks[-1] + ch)
    for l, kind in enumerate(blocks):
        s, b = f"{LM}layers.{l}.", f"blk.{l}."
        p.copy(b + "attn_norm.weight", s + "attention_norm.weight")
        p.residual(b + "attn_res.weight", s + "attention_connection")
        (p.gdp if kind[0] == "M" else p.dsa)(b, s + "mixer.")
        if len(kind) == 1:
            continue
        p.copy(b + "ffn_norm.weight", s + "ffn_norm.weight")
        p.residual(b + "ffn_res.weight", s + "ffn_connection")
        if kind[1] == "-":
            p.trellis(b + "ffn_up", [s + "ffn.w1"], d, c["intermediate_size"])
            p.trellis(b + "ffn_down", [s + "ffn.w2"], c["intermediate_size"], d)
        else:
            p.f32(b + "moe_res.weight", sigmoid(p.get(s + "ffn.shortcut_moe_reader.read_logit")))
            p.moe(b, s + "ffn.")
    n_mtp = c.get("mtp_num_hidden_layers", 0)
    if n_mtp == 1:
        s = "mtp.layers.0."
        p.trellis("mtp.eh_proj", ["mtp.fc"], 2 * d, d)
        for dst, src in (("enorm", "pre_fc_norm_embedding"), ("hnorm", "pre_fc_norm_hidden"), ("output_norm", "norm"),
                         ("attn_norm", "layers.0.attention_norm"), ("ffn_norm", "layers.0.ffn_norm")):
            p.copy(f"mtp.{dst}.weight", f"mtp.{src}.weight")
        p.dsa("mtp.", s + "mixer.")
        p.moe("mtp.", s + "ffn.")
    left = [k for k in p.ex.at if k not in p.used and not k.startswith(("model.vision_tower.", "model.multi_modal_projector."))
            and k not in (LM + "embed_tokens.trellis", LM + "embed_tokens.signs", LM + "embed_tokens.weight")]
    if left:
        raise SystemExit(f"{len(left)} pack tensors not converted, e.g. {left[:8]}")

    A = "nemochonk."
    ints = {"block_count": len(blocks), "embedding_length": d, "context_length": c["max_position_embeddings"],
            "feed_forward_length": c["intermediate_size"], "residual_streams": c["wide_residual_num_streams"],
            "attention.head_count": c["num_attention_heads"], "attention.head_count_kv": c["num_key_value_heads"],
            "attention.key_length": c["head_dim"], "attention.indexer.head_count": c["dsa_n_heads"],
            "attention.indexer.key_length": c["dsa_head_dim"], "attention.indexer.top_k": c["dsa_topk"],
            "gdp.head_count": c["gdp_n_qk_heads"], "gdp.key_length": c["gdp_qk_head_dim"],
            "gdp.value_length": c["gdp_v_head_dim"], "gdp.conv_kernel": c["gdp_conv_kernel_size"],
            "gdp.householder": c["gdp_num_householder"], "expert_count": c["moe_num_experts"],
            "expert_used_count": c["moe_num_experts_per_tok"], "expert_feed_forward_length": c["moe_expert_hidden_dim"],
            "expert_latent_length": c["moe_expert_latent_dim"], "nextn_predict_layers": n_mtp, "nextn_depth": c.get("mtp_depth", 0)}
    floats = {"attention.layer_norm_rms_epsilon": c["rms_norm_eps"], "attention.indexer.norm_epsilon": c["dsa_norm_eps"],
              "expert_weights_scale": c["moe_routed_scale"], "activation_clamp": c["squared_relu_tanh_clamp_scale"]}
    meta = [("general.architecture", "nemochonk"), ("general.name", "NemoChonk-Nano-95B-A7B"), (A + "layer_pattern", " ".join(blocks))]
    meta += [(A + k, int(v)) for k, v in ints.items()] + [(A + k, float(v)) for k, v in floats.items()]
    size = write_gguf(a.out, meta, p.tensors)
    print(f"{a.out}: {len(p.tensors)} tensors, {size / 1e9:.2f} GB, {len(blocks)} blocks")


if __name__ == "__main__":
    main()
