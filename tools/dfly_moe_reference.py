#!/usr/bin/env python3
"""Reference forward for one DFly2-B6 MoE draft layer, to check the engine.

    python3 tools/dfly_moe_reference.py <dfly.safetensors> <selftest.bin>

`selftest.bin` is the engine's dump (3072 input floats, then 3072 output
floats, written by /tmp/hy4-dfly-moe-selftest). The engine quantizes the dense
and expert matrices to Q8 (34-byte blocks of 32 values, fp16 scale); this
script quantizes the same way so the two are comparable.
"""
import json
import struct
import sys

import numpy as np

HIDDEN = 3072
FF = 1536
LATENT = 1536
USED = 3
SCALE = 3.998


def load(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        base = 8 + n
        data = f.read()
    out = {}
    for name, meta in header.items():
        begin, end = meta["data_offsets"]
        raw = data[begin:end]
        if meta["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        elif meta["dtype"] == "BF16":
            arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(
                np.float32)
        else:
            raise SystemExit("unsupported dtype " + meta["dtype"])
        out[name] = arr.reshape(meta["shape"])
    return out


def q8(w):
    """Quantize like DflyQ8Block: fp16 scale = amax/127, int8 values."""
    flat = w.reshape(-1).astype(np.float32)
    if flat.size % 32:
        raise SystemExit("not a multiple of 32")
    blocks = flat.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    scale = (amax / 127.0).astype(np.float16).astype(np.float32)
    inv = np.where(scale > 0, 1.0 / np.maximum(scale, 1e-30), 0.0)
    q = np.rint(blocks * inv[:, None]).astype(np.int8).astype(np.float32)
    return (q * scale[:, None]).reshape(w.shape).astype(np.float32)


def rms(x, weight, eps=1e-5):
    return (x / np.sqrt((x * x).mean() + eps)) * weight


def main():
    model = load(sys.argv[1])
    with open(sys.argv[2], "rb") as f:
        raw = np.frombuffer(f.read(), dtype="<f4")
    x, engine = raw[:HIDDEN].copy(), raw[HIDDEN:].copy()

    p = "model.dfly_layers.0.mlp."
    router = model[p + "gate.weight"].astype(np.float32)
    bias = model[p + "expert_bias"].astype(np.float32)
    gate_up = q8(model[p + "experts.gate_up_proj"].astype(np.float32))
    down = q8(model[p + "experts.down_proj"].astype(np.float32))
    routed_down = q8(model[p + "routed_expert_down_proj.weight"].astype(np.float32))
    routed_up = q8(model[p + "routed_expert_up_proj.weight"].astype(np.float32))
    shared_gate = q8(model[p + "shared_experts.gate_proj.weight"].astype(np.float32))
    shared_up = q8(model[p + "shared_experts.up_proj.weight"].astype(np.float32))
    shared_down = q8(model[p + "shared_experts.down_proj.weight"].astype(np.float32))
    combine = model["model.dfly_layers.0.mlp.combine_output_norm.weight"].astype(
        np.float32)

    logits = router @ x
    prob = 1.0 / (1.0 + np.exp(-logits))
    choice = prob + bias
    idx = np.argsort(-choice)[:USED]
    w = prob[idx]
    w = w / max(w.sum(), 6.103515625e-5) * SCALE

    routed = routed_down @ x
    acc = np.zeros(LATENT, dtype=np.float32)
    for e, weight in zip(idx, w):
        gu = gate_up[e]
        g = gu[:FF] @ routed
        u = gu[FF:2 * FF] @ routed
        y = (g / (1.0 + np.exp(-g))) * u
        acc += weight * (down[e] @ y)
    out = routed_up @ acc
    sg = shared_gate @ x
    su = shared_up @ x
    out = out + shared_down @ ((sg / (1.0 + np.exp(-sg))) * su)
    out = rms(out, combine)

    diff = out - engine
    print("engine%s out[0..3]=%s" % (tuple(), np.round(engine[:4], 4)))
    print("ref                out[0..3]=%s" % (np.round(out[:4], 4),))
    print("max |diff| = %.6g   rms(diff) = %.6g   rms(engine) = %.6g   rel = %.3g"
          % (np.abs(diff).max(), np.sqrt((diff * diff).mean()),
             np.sqrt((engine * engine).mean()),
             np.sqrt((diff * diff).mean()) / np.sqrt((engine * engine).mean())))
    print("router top3 = %s weights = %s" % (idx.tolist(), np.round(w, 4).tolist()))


if __name__ == "__main__":
    main()
