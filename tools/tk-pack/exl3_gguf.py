"""Shared parts of the EXL3 -> TRUSS GGUF converters: a safetensors reader, Q8_0, trellis groups, the GGUF writer."""
import glob
import json
import os
import struct

import numpy as np

ALIGN = 32
F32, F16, Q8_0, I16, I32 = 0, 1, 8, 25, 26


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


def rate_code(words):
    """16-bit words of a 16x16 tile -> the rate code in m3_meta (3, or 35 for K3.5)"""
    return words // 16 if words % 16 == 0 else (words - 8) // 16 * 10 + 5


def write_gguf(out, meta, tensors):
    """meta [(key, value)], tensors [(name, type, ggml shape, bytes, writer -> iterator of buffers)]; returns the size"""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(kv(k, v) for k, v in meta)
    off = 0
    for name, ty, shape, n, _ in tensors:
        head += gs(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        head += struct.pack("<IQ", ty, off)
        off += -(-n // ALIGN) * ALIGN
    with open(out + ".tmp", "wb") as f:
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
    os.replace(out + ".tmp", out)
    return size
