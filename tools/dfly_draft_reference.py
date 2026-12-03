#!/usr/bin/env python3
"""Reference forward for one DFly2 draft block, to check the engine.

    python3 tools/dfly_draft_reference.py <dfly.safetensors> <dump_dir>

The engine writes, under /tmp with /tmp/hy4-dfly-dump present:
  dfly.meta      int32[6]: anchor token, anchor rope position, key stride,
                 block size, layer count, unused
  dfly.spec_h    float32[3072]   target hidden at the anchor
  dfly.keys      float16[stride][576]  context rows then the block's own rows
  dfly.x0        float32[3072]   final-normalized hidden before the head
  dfly.h1        float32[3072]   hidden after the correction, before the head
  dfly.logits1   float32[vocab/2]  this rank's half of the head

The comparison that matters is dfly.h1 (the correction's output) and dfly.x0
(the trunk's output); the head is a plain matmul.
"""
import json
import struct
import sys

import numpy as np

HID = 3072
HEADS = 32
NOPE, ROT, V = 192, 64, 256
KV = 512
LATENT = KV + ROT
Q_LORA = 1024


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
        else:
            arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(
                np.float32)
        out[name] = arr.reshape(meta["shape"])
    return out


def q8(w):
    flat = w.reshape(-1).astype(np.float32)
    blocks = flat.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    scale = (amax / 127.0).astype(np.float16).astype(np.float32)
    inv = np.where(scale > 0, 1.0 / np.maximum(scale, 1e-30), 0.0)
    q = np.rint(blocks * inv[:, None]).astype(np.int8).astype(np.float32)
    return (q * scale[:, None]).reshape(w.shape).astype(np.float32)


def rms(x, w, eps=1e-5):
    return (x / np.sqrt((x * x).mean() + eps)) * w


def rope(x, pos, theta=1e7):
    """Split-layout RoPE on the last ROT dims of each head row."""
    out = x.copy()
    for i in range(ROT // 2):
        freq = 1.0 / (theta ** (2 * i / ROT))
        ang = pos * freq
        c, s = np.cos(ang), np.sin(ang)
        a, b = out[..., i].copy(), out[..., i + ROT // 2].copy()
        out[..., i] = a * c - b * s
        out[..., i + ROT // 2] = a * s + b * c
    return out


def moe(m, x, router, bias, gate_up, down, routed_down, routed_up, shared,
        combine, scale=3.998, used=3):
    logits = router @ x
    prob = 1.0 / (1.0 + np.exp(-logits))
    choice = prob + bias
    idx = np.argsort(-choice)[:used]
    w = prob[idx]
    w = w / max(w.sum(), 6.103515625e-5) * scale
    routed = routed_down @ x
    acc = np.zeros(routed.shape, dtype=np.float32)
    for e, we in zip(idx, w):
        gu = gate_up[e]
        g = gu[:gu.shape[0] // 2] @ routed
        u = gu[gu.shape[0] // 2:] @ routed
        acc += we * (down[e] @ ((g / (1.0 + np.exp(-g))) * u))
    y = routed_up @ acc
    sg, su = shared[0] @ x, shared[1] @ x
    y = y + shared[2] @ ((sg / (1.0 + np.exp(-sg))) * su)
    return rms(y, combine)


def main():
    model = load(sys.argv[1])
    d = sys.argv[2]
    meta = np.fromfile(d + "/dfly.meta", dtype="<i4")
    anchor, pos, stride, block, layers, _ = [int(v) for v in meta]
    spec_h = np.fromfile(d + "/dfly.spec_h", dtype="<f4")
    keys = np.fromfile(d + "/dfly.keys", dtype="<f2").astype(np.float32).reshape(
        stride, LATENT)
    x0 = np.fromfile(d + "/dfly.x0", dtype="<f4")
    h1 = np.fromfile(d + "/dfly.h1", dtype="<f4")
    prev = np.fromfile(d + "/dfly.prev1", dtype="<f4")
    cat = np.fromfile(d + "/dfly.cat1", dtype="<f4")
    layer3 = np.fromfile(d + "/dfly.layer3", dtype="<f4").reshape(block, HID)
    logits = np.fromfile(d + "/dfly.logits1", dtype="<f4")

    p = "model.dfly_layers."
    final_norm = model[p + "final_norm.weight"]
    hs = rms(layer3[1], final_norm)          # block row 1, before the correction

    def rel(a, b):
        num = np.sqrt(((a - b) ** 2).mean())
        den = np.sqrt((b * b).mean())
        return num / max(den, 1e-9)

    # 1) the correction's dense inputs
    cat_ref = np.concatenate([rms(hs, model[p + "hidden_correction.hidden_norm.weight"]),
                              rms(prev, model[p + "hidden_correction.embed_norm.weight"])])
    print("[corr] cat1  rel err vs engine: %.3e" % rel(cat_ref, cat))

    # 2) the SwiGLU delta alone
    gate_w = q8(model[p + "hidden_correction.gate_proj.weight"])
    up_w = q8(model[p + "hidden_correction.up_proj.weight"])
    down_w = q8(model[p + "hidden_correction.down_proj.weight"])
    g = cat @ gate_w.T
    u = cat @ up_w.T
    delta = down_w @ ((g / (1.0 + np.exp(-g))) * u)
    dense_only = hs + delta
    print("[corr] h1 vs hs+dense:  rel err %.3e" % rel(h1, dense_only))

    # 3) the attentive read, swept over the open conventions
    q_in = q8(model[p + "hidden_correction.attention.q_in.weight"])
    q_norm = model[p + "hidden_correction.attention.q_a_layernorm.weight"]
    q_b = q8(model[p + "hidden_correction.attention.q_b_proj.weight"])
    kv_b = model[p + "hidden_correction.attention.kv_b_proj.weight"]
    o_w = q8(model[p + "hidden_correction.attention.o_proj.weight"])
    layer_sinks = model[p + "0.self_attn.learnable_sink_param"]
    kv_in = q8(model[p + "hidden_correction.attention.kv_in.weight"])
    block_sink = model[p + "hidden_correction.attention.block_sink"]
    block_gate = model[p + "hidden_correction.attention.block_gate.weight"]
    block_gate_bias = model[p + "hidden_correction.attention.block_gate_bias"]
    block_rel = model[p + "hidden_correction.attention.block_rel_bias"]
    wk = np.zeros((HEADS, KV, NOPE), dtype=np.float32)
    wv = np.zeros((HEADS, V, KV), dtype=np.float32)
    for h in range(HEADS):
        for r in range(NOPE):
            wk[h, :, r] = kv_b[h * (NOPE + V) + r]
        wv[h] = kv_b[h * (NOPE + V) + NOPE: (h + 1) * (NOPE + V)]

    q = q_b @ rms(q_in @ cat, q_norm)
    q = q.reshape(HEADS, NOPE + ROT)
    q_nope, q_pe0 = q[:, :NOPE], q[:, NOPE:]
    kva = kv_in @ cat
    kva = np.concatenate([rms(kva[:KV], model[p + "hidden_correction.attention.kv_a_layernorm.weight"]),
                          kva[KV:]])

    def read(use_sink, q_pos, gate_pos, blk_pos, bias_idx):
        qp = rope(q_pe0, q_pos)
        q_abs = np.einsum("hr,hmr->hm", q_nope, wk)
        score = q_abs @ keys[:, :KV].T + qp @ keys[:, KV:].T
        score = score / np.sqrt(256.0)
        if use_sink:
            score = np.concatenate([score, layer_sinks[:, None]], axis=1)
        score -= score.max(axis=1, keepdims=True)
        w = np.exp(score)
        w /= w.sum(axis=1, keepdims=True)
        att = w[:, :stride] @ keys[:, :KV]
        bk = rope(kva.reshape(1, -1), blk_pos).reshape(-1)
        bs = q_abs @ bk[:KV][:, None] + qp @ bk[KV:][:, None]
        bs = bs / np.sqrt(256.0) + block_rel[:, bias_idx:bias_idx + 1]
        bs = np.concatenate([bs, block_sink[:, None]], axis=1)
        bs -= bs.max(axis=1, keepdims=True)
        bw = np.exp(bs)
        bw /= bw.sum(axis=1, keepdims=True)
        batt = bw[:, :1] @ bk[None, :KV]
        batt = batt * np.tanh(block_gate @ cat + block_gate_bias[:, gate_pos])[:, None]
        r = np.einsum("hm,hdm->hd", att + batt, wv)
        return o_w @ r.reshape(-1)

    best = None
    for use_sink in (False, True):
        for q_pos in (pos, pos + 1):
            for blk_pos in (pos, pos + 1):
                for bias_idx in (0, 1):
                    c = read(use_sink, q_pos, 0, blk_pos, bias_idx)
                    err = rel(dense_only + c, h1)
                    tag = "sink=%d qpos=%d blkpos=%d bias=%d" % (
                        use_sink, q_pos, blk_pos, bias_idx)
                    if best is None or err < best[0]:
                        best = (err, tag)
                    print("[sweep] %-44s rel err %.3e" % (tag, err))
    print("[sweep] best: %s -> %.3e" % (best[1], best[0]))

    # 4) the head, on this rank's half of the vocabulary
    head = model.get(p + "lm_head.weight")
    if head is not None:
        n = logits.shape[0]
        half = head[:n] @ h1
        print("[head] top1 ref=%d engine=%d agree=%s" %
              (int(np.argmax(half)), int(np.argmax(logits)),
               int(np.argmax(half)) == int(np.argmax(logits))))
    else:
        print("[head] shared with the target; skipped")


if __name__ == "__main__":
    main()
