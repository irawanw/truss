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
import glob
import json
import os
import struct

import numpy as np

ALIGN = 32
F32, F16, Q8_0, I16, I32 = 0, 1, 8, 25, 26
MATS = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.gate_proj": "attn_gate", "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
NORMS = {"input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm",
         "pre_feedforward_layernorm": "ffn_norm", "post_feedforward_layernorm": "post_ffw_norm"}
LM = "model.language_model."


class Safetensors:
    """name -> (dtype, shape, bytes) over every *.safetensors of a folder, memory-mapped"""

    def __init__(self, folder):
        self.at = {}
        files = sorted(glob.glob(os.path.join(folder, "*.safetensors")))
        if not files:
            raise SystemExit(f"{folder}: no safetensors")
        for p in files:
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                head = json.loads(f.read(n))
            mm = np.memmap(p, np.uint8, "r")
            for k, v in head.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.at[k] = (v["dtype"], v["shape"], mm, 8 + n + a, 8 + n + b)

    def raw(self, name, dtype=None):
        d, shape, mm, a, b = self.at[name]
        if dtype and d != dtype:
            raise SystemExit(f"{name}: {d}, expected {dtype}")
        return shape, mm[a:b]

    def f32(self, name, r0=0, r1=None):
        """rows [r0, r1) of a BF16 tensor as float32"""
        shape, raw = self.raw(name, "BF16")
        w = int(np.prod(shape[1:]))
        u = raw.view("<u2")[r0 * w:(shape[0] if r1 is None else r1) * w]
        return (u.astype(np.uint32) << 16).view(np.float32)


def q8_0(x):
    """ggml Q8_0 blocks (fp16 scale, 32 int8) of x [n * 32], rounding half away from zero as ggml's roundf"""
    b = x.reshape(-1, 32)
    d = np.abs(b).max(1) / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0).astype(np.float32)
    v = b * inv[:, None]
    q = np.trunc(v + np.copysign(np.float32(0.5), v)).astype(np.int8)
    out = np.empty((b.shape[0], 34), np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out


def gs(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv(key, v):
    if isinstance(v, str):
        t, d = 8, gs(v)
    elif isinstance(v, float):
        t, d = 6, struct.pack("<f", v)
    elif isinstance(v, int):
        t, d = 4, struct.pack("<I", v)
    else:   # list of bool
        t, d = 9, struct.pack("<IQ", 7, len(v)) + bytes(bytearray(int(x) for x in v))
    return gs(key) + struct.pack("<I", t) + d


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
            kc = words // 16 if words % 16 == 0 else (words - 8) // 16 * 10 + 5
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
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(kv(k, v) for k, v in meta)
    off = 0
    for name, ty, shape, n, _ in tensors:
        head += gs(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        head += struct.pack("<IQ", ty, off)
        off += -(-n // ALIGN) * ALIGN
    with open(a.out + ".tmp", "wb") as f:
        pad = lambda: f.write(b"\0" * (-f.tell() % ALIGN))
        f.write(head)
        pad()
        for name, _, _, n, gen in tensors:
            start = f.tell()
            for buf in gen():
                f.write(memoryview(np.ascontiguousarray(buf)).cast("B"))
            if f.tell() - start != n:
                raise SystemExit(f"{name}: wrote {f.tell() - start} bytes, declared {n}")
            pad()
        size = f.tell()
        f.flush()
        os.fsync(f.fileno())
    os.replace(a.out + ".tmp", a.out)
    print(f"{a.out}: {len(tensors)} tensors, {size / 1e9:.2f} GB; layer matrices {body / 1e9:.2f} GB = "
          f"{body * 8 / weights:.3f} bpw")


if __name__ == "__main__":
    main()
