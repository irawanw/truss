#!/usr/bin/env python3
"""Qwen4-35B-A3B DFlash2 block drafter -> TRUSS GGUF (`general.architecture = dflash2`).

The RadixArk BF16 checkpoint (model.safetensors + config.json: 5 layers, hidden 2048, 16/2 heads,
block 8, selector rank 256 top-16, target layers [19, 23, 27, 31, 35]) becomes the file
refs/truss-e18-dflash2/src/weights.cc binds, with the tensor names and metadata keys of
hints/E-dflash2.md section 2:

  - matrices (fc, q/k/v/output, gate/up/down, both conv projections, selector_hidden, and the two
    selector codebooks) -> Q8_0 (d = amax/127 fp16 + 32 int8 per block, gguf-py's Q8_0 is
    bit-exact with ggml-quants.c, the engine's BlockQ8_0), quantized in torch [out, in] order so
    the blob's blocks run along `in` - what the engine's q8_repack reads (row-major [out][in/32]);
  - norms and the two conv base kernels -> F32, stored as-is (the base kernels keep basalt's
    torch order; E4's conv kernel indexes them base[side*tap*channel + ...] as dflash2.cpp does).

The GGUFWriter reverses every recorded shape at serialization, so passing the torch-order arrays
stores the binding's ggml-order dims ([in, out], e.g. fc 10240,2048) with torch-order bytes - the
convention the target pack and ds41_dense.py use. The engine derives in = shape[0] and indexes
the bytes in torch order.

The token list (the target's 248,320 padded entries - the codebooks are rows by id, and
config.cc sizes n_vocab from it) and mask_token_id are copied from the target pack's GGUF.

Run (CPU only, no GPU):
  PYTHONPATH=/home/green-gpu/llama-paw/gguf-py python3 -I qwen4_dflash2.py \
      --drafter /home/green-gpu/models/drafters/Qwen4-35B-A3B-Dflash2 \
      --tokens /home/green-gpu/ML_projects/qwen4/20261204_x31/data/pack/paw-base.gguf \
      --out /home/green-gpu/ML_projects/qwen4/20261207_selfopt/data/dflash2/qwen4-dflash2-q8.gguf

Check: build/tk-pack-inspect <out> list  (81 tensors, the shapes above).
"""
import argparse
import json
import os
import struct
import sys

sys.path.insert(0, "/home/green-gpu/llama-paw/gguf-py")  # the gguf package lives in the llama.cpp fork
import numpy as np

import gguf
from gguf.gguf_reader import GGUFReader

ARCH = "dflash2"
N_LAYER = 5
Q8_SUFFIXES = ("fc.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
               "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "attn_conv_proj.weight",
               "ffn_conv_proj.weight", "selector_hidden.weight", "selector_predecessor.weight",
               "selector_successor.weight")


def die(msg):
    raise SystemExit(f"qwen4_dflash2: {msg}")


def safetensors(path):
    """-> {name: (dtype, shape, raw bytes)}"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        base = 8 + n
        out = {}
        for name, t in hdr.items():
            lo, hi = t["data_offsets"]
            f.seek(base + lo)
            out[name] = (t["dtype"], tuple(t["shape"]), f.read(hi - lo))
    return out


def bf16_to_f32(raw, shape):
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape).copy()


def plan_tensors(st):
    """(gguf name, safetensors name, quant) for all 81 tensors, in weights.cc's order."""
    plan = [("fc.weight", "fc.weight", True),
            ("enc.output_norm.weight", "hidden_norm.weight", False),
            ("output_norm.weight", "norm.weight", False),
            ("selector_hidden.weight", "candidate_selector.hidden_projection.weight", True),
            ("selector_predecessor.weight", "candidate_selector.predecessor_codebook", True),
            ("selector_successor.weight", "candidate_selector.successor_codebook", True)]
    for i in range(N_LAYER):
        s, d = f"layers.{i}.", f"blk.{i}."
        plan += [(d + "attn_norm.weight", s + "input_layernorm.weight", False),
                 (d + "attn_q_norm.weight", s + "self_attn.q_norm.weight", False),
                 (d + "attn_k_norm.weight", s + "self_attn.k_norm.weight", False),
                 (d + "ffn_norm.weight", s + "post_attention_layernorm.weight", False),
                 (d + "attn_conv_base.weight", s + "attention_conv.base_kernel", False),
                 (d + "ffn_conv_base.weight", s + "mlp_conv.base_kernel", False),
                 (d + "attn_q.weight", s + "self_attn.q_proj.weight", True),
                 (d + "attn_k.weight", s + "self_attn.k_proj.weight", True),
                 (d + "attn_v.weight", s + "self_attn.v_proj.weight", True),
                 (d + "attn_output.weight", s + "self_attn.o_proj.weight", True),
                 (d + "ffn_gate.weight", s + "mlp.gate_proj.weight", True),
                 (d + "ffn_up.weight", s + "mlp.up_proj.weight", True),
                 (d + "ffn_down.weight", s + "mlp.down_proj.weight", True),
                 (d + "attn_conv_proj.weight", s + "attention_conv.kernel_projection.weight", True),
                 (d + "ffn_conv_proj.weight", s + "mlp_conv.kernel_projection.weight", True)]
    missing = set(st) - {h for _, h, _ in plan}
    if missing:
        die(f"checkpoint has tensors the plan does not use: {sorted(missing)[:5]}")
    if len(plan) != 81:
        die(f"plan has {len(plan)} tensors, expected 81")
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True, help="dir with model.safetensors + config.json")
    ap.add_argument("--tokens", required=True, help="the target pack's GGUF (source of the token list)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.drafter, "config.json")))
    dc = cfg.get("dflash_config", {})
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        die("config.json is not a DFlash2DraftModel")
    if not cfg.get("is_causal"):
        die("this converter is for the causal drafter")
    if dc.get("block_size") != 8 or dc.get("conv_kernel_size") != 2 or dc.get("conv_group_size") != 16:
        die(f"unexpected block/conv settings: {dc.get('block_size')}, {dc.get('conv_kernel_size')}, {dc.get('conv_group_size')}")
    if dc.get("selector_rank") != 256 or dc.get("selector_top_k") != 16:
        die("unexpected selector settings")
    if dc.get("target_layer_ids") != [19, 23, 27, 31, 35]:
        die(f"unexpected target layers: {dc.get('target_layer_ids')}")
    mask_id = int(dc["mask_token_id"])

    st = safetensors(os.path.join(a.drafter, "model.safetensors"))
    if len(st) != 81:
        die(f"checkpoint has {len(st)} tensors, expected 81")
    for name, (dt, shape, _) in st.items():
        if dt != "BF16":
            die(f"{name} is {dt}, expected BF16")

    # shapes the binding expects (weights.cc), checked here so a bad checkpoint fails at conversion
    d, ff, r, hd, kv = 2048, 6144, 256, 128, 256
    want = {"fc.weight": (d * N_LAYER, d), "enc.output_norm.weight": (d,), "output_norm.weight": (d,),
            "selector_hidden.weight": (d, r), "selector_predecessor.weight": (r, 248320),
            "selector_successor.weight": (r, 248320)}
    for i in range(N_LAYER):
        p = f"blk.{i}."
        want.update({p + "attn_norm.weight": (d,), p + "attn_q_norm.weight": (hd,), p + "attn_k_norm.weight": (hd,),
                     p + "ffn_norm.weight": (d,), p + "attn_conv_base.weight": (d, 2, 2),
                     p + "ffn_conv_base.weight": (d, 2, 2), p + "attn_q.weight": (d, 2048),
                     p + "attn_k.weight": (d, kv), p + "attn_v.weight": (d, kv),
                     p + "attn_output.weight": (2048, d), p + "ffn_gate.weight": (d, ff),
                     p + "ffn_up.weight": (d, ff), p + "ffn_down.weight": (ff, d),
                     p + "attn_conv_proj.weight": (d, 512), p + "ffn_conv_proj.weight": (d, 512)})
    plan = plan_tensors(st)
    for gname, hname, q8 in plan:
        dt, shape, _ = st[hname]
        got = tuple(reversed(shape)) if q8 or len(shape) > 1 else shape
        if got != want[gname]:
            die(f"{hname}: torch shape {shape} -> stored {got}, binding wants {want[gname]}")

    toks = GGUFReader(a.tokens).fields["tokenizer.ggml.tokens"].contents()
    if len(toks) != 248320:
        die(f"target token list has {len(toks)} entries, expected 248320")
    if mask_id >= len(toks):
        die(f"mask_token_id {mask_id} past the token list")

    w = gguf.GGUFWriter(a.out + ".tmp", ARCH)
    k = lambda s: f"{ARCH}.{s}"  # noqa: E731
    for s, v in (("block_count", N_LAYER), ("embedding_length", d), ("feed_forward_length", ff),
                 ("context_length", cfg.get("max_position_embeddings", 0)),
                 ("attention.head_count", cfg["num_attention_heads"]), ("attention.head_count_kv", cfg["num_key_value_heads"]),
                 ("attention.key_length", cfg["head_dim"]), ("attention.value_length", cfg["head_dim"]),
                 ("rope.dimension_count", cfg["head_dim"]), ("attention.sliding_window", cfg["sliding_window"]),
                 ("block_size", dc["block_size"]), ("conv_kernel_size", dc["conv_kernel_size"]),
                 ("conv_group_size", dc["conv_group_size"]), ("selector_rank", dc["selector_rank"]),
                 ("selector_top_k", dc["selector_top_k"])):
        w.add_uint32(k(s), int(v))
    for s, v in (("attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"]), ("rope.freq_base", cfg["rope_theta"])):
        w.add_float32(k(s), float(v))
    w.add_bool(k("attention.causal"), True)
    w.add_array(k("target_layers"), [int(x) for x in dc["target_layer_ids"]])
    w.add_token_list(toks)
    w.add_key_value("tokenizer.ggml.mask_token_id", mask_id, gguf.GGUFValueType.INT64)

    n_q8 = 0
    for gname, hname, q8 in plan:
        _, shape, raw = st[hname]
        x = bf16_to_f32(raw, shape)
        if q8:
            # torch [out, in]: the blob's blocks run along `in` (the last axis), row-major [out][in/32]
            blob = gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(gname, blob, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            n_q8 += 1
        else:
            w.add_tensor(gname, x, raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 1e9:.2f} GB, {len(plan)} tensors ({n_q8} Q8_0, {len(plan) - n_q8} F32), "
          f"token list {len(toks)}, mask {mask_id}")


if __name__ == "__main__":
    main()
