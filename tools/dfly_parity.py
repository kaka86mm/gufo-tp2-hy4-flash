#!/usr/bin/env python3
"""End-to-end reference parity for the DFly2-B6 attentive correction.

    python3 tools/dfly_parity.py \
        --dfly /mnt/data4t/hy4/dfly2_b6.safetensors \
        --gguf /mnt/data4t/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf \
        --records /tmp/dfly-records

Each record directory is written by the engine's /tmp/hy4-dfly-dump path:
dfly.meta (int32: anchor, pos, key_stride, block, layers, count),
dfly.corr_in (block x 2*hidden [norm(h_j); norm(e_{j-1})]),
dfly.xn (block x hidden, final norm), dfly.keys (stride x 576 f16: the
context rows then the draft block), dfly.h{k} (engine's corrected hidden)
and dfly.tokens (engine's draft tokens).

The script recomputes the correction with the published AngelSpec 0.2.0
formula and compares (a) the corrected hidden and (b) the top-1 token from the
target Q8_K head.  This is the numerical oracle, not a training path.
"""
import argparse
import json
import os
import sys

import numpy as np


def rms(x, w, eps=1e-5):
    return (x / np.sqrt((x * x).mean() + eps)) * w


def rope(x, pos, theta=1e7):
    """Split-layout RoPE over the last 64 dims, one row."""
    out = x.copy()
    for i in range(32):
        freq = 1.0 / (theta ** (2 * i / 64))
        ang = pos * freq
        c, s = np.cos(ang), np.sin(ang)
        a, b = out[..., i].copy(), out[..., i + 32].copy()
        out[..., i] = a * c - b * s
        out[..., i + 32] = a * s + b * c
    return out


def q8(w):
    """The engine's UploadDfly quantization: per-32 float scale, half stored."""
    flat = w.reshape(-1).astype(np.float32)
    blocks = flat.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    scale = (amax / 127.0).astype(np.float16).astype(np.float32)
    inv = np.where(scale > 0, 1.0 / np.maximum(scale, 1e-30), 0.0)
    q = np.rint(blocks * inv[:, None]).astype(np.int8).astype(np.float32)
    return (q * scale[:, None]).reshape(w.shape).astype(np.float32)


def load_dfly(path):
    import torch
    from safetensors import safe_open
    keys = [
        "hidden_correction.gate_proj.weight",
        "hidden_correction.up_proj.weight",
        "hidden_correction.down_proj.weight",
        "hidden_correction.attention.q_in.weight",
        "hidden_correction.attention.q_a_layernorm.weight",
        "hidden_correction.attention.q_b_proj.weight",
        "hidden_correction.attention.kv_in.weight",
        "hidden_correction.attention.kv_a_layernorm.weight",
        "hidden_correction.attention.kv_b_proj.weight",
        "hidden_correction.attention.o_proj.weight",
        "hidden_correction.attention.block_gate.weight",
        "hidden_correction.attention.block_gate_bias",
        "hidden_correction.attention.block_rel_bias",
        "hidden_correction.attention.block_sink",
        "2.self_attn.learnable_sink_param",
    ]
    out = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in keys:
            out[k] = f.get_tensor("model.dfly_layers." + k).float().numpy()
    return out


def load_head(path):
    import gguf
    reader = gguf.GGUFReader(path)
    tensor = next(t for t in reader.tensors if t.name == "output.weight")
    raw = np.asarray(tensor.data).reshape(-1)
    weights = gguf.quants.dequantize(raw, tensor.tensor_type)
    return weights.reshape(tensor.shape[1], tensor.shape[0]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dfly", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--old-block", action="store_true",
                    help="use the pre-fix block rows 1..k instead of 0..k-1")
    args = ap.parse_args()

    old_block = args.old_block
    model = load_dfly(args.dfly)
    q = lambda k: q8(model[k])
    q_in, q_b, kv_in, kv_b = (q("hidden_correction.attention.q_in.weight"),
                              q("hidden_correction.attention.q_b_proj.weight"),
                              q("hidden_correction.attention.kv_in.weight"),
                              q("hidden_correction.attention.kv_b_proj.weight"))
    o_proj = q("hidden_correction.attention.o_proj.weight")
    gate_w, up_w, down_w = (q("hidden_correction.gate_proj.weight"),
                            q("hidden_correction.up_proj.weight"),
                            q("hidden_correction.down_proj.weight"))
    q_norm = model["hidden_correction.attention.q_a_layernorm.weight"]
    kv_norm = model["hidden_correction.attention.kv_a_layernorm.weight"]
    block_gate = model["hidden_correction.attention.block_gate.weight"]
    block_bias = model["hidden_correction.attention.block_gate_bias"]
    block_rel = model["hidden_correction.attention.block_rel_bias"]
    block_sink = model["hidden_correction.attention.block_sink"]
    sink = model["2.self_attn.learnable_sink_param"]
    head = load_head(args.gguf)

    heads, nope, rot, kv_lora, latent = 32, 192, 64, 512, 576
    wk = np.empty((heads, kv_lora, nope), dtype=np.float32)
    wv = np.empty((heads, 256, kv_lora), dtype=np.float32)
    for h in range(heads):
        for r in range(nope):
            wk[h, :, r] = kv_b[h * (nope + 256) + r]
        wv[h] = kv_b[h * (nope + 256) + nope: (h + 1) * (nope + 256)]

    dirs = sorted(d for d in os.listdir(args.records)
                  if os.path.isdir(os.path.join(args.records, d)))
    if args.limit:
        dirs = dirs[:args.limit]
    total = match = 0
    h_err = []
    rows = []
    for name in dirs:
        d = os.path.join(args.records, name)
        meta = np.fromfile(os.path.join(d, "dfly.meta"), dtype="<i4")
        anchor, pos0, stride, block, layers, count = [int(v) for v in meta]
        cat = np.fromfile(os.path.join(d, "dfly.corr_in"), dtype="<f4").reshape(
            block, -1)
        xn = np.fromfile(os.path.join(d, "dfly.xn"), dtype="<f4").reshape(
            block, -1)
        keys = np.fromfile(os.path.join(d, "dfly.keys"), dtype="<f2").astype(
            np.float32).reshape(stride, latent)
        n_sel = stride - block
        ctx_keys = keys[:n_sel]
        rec = {"record": name, "slots": []}
        for k in range(1, min(count, block - 1) + 1):
            hp = os.path.join(d, "dfly.h%d" % k)
            if not os.path.exists(hp):
                continue
            h_eng = np.fromfile(hp, dtype="<f4")
            cat_k = cat[k]
            # query
            qa = q_in @ cat_k
            qa = rms(qa, q_norm)
            qq = (q_b @ qa).reshape(heads, nope + rot)
            q_nope, q_pe = qq[:, :nope], rope(qq[:, nope:], pos0 + k)
            q_abs = np.einsum("hr,hmr->hm", q_nope, wk)
            qfull = np.concatenate([q_abs, q_pe], axis=1)
            # context read (all selected cells are live)
            score = (qfull @ ctx_keys.T) / np.sqrt(256.0) + sink[:, None]
            score -= score.max(axis=1, keepdims=True)
            prob = np.exp(score)
            prob /= prob.sum(axis=1, keepdims=True)
            att = prob @ ctx_keys[:, :kv_lora]
            # gated block read: keys from block rows 0..k-1
            bscore = np.empty((heads, k), dtype=np.float32)
            bval = np.zeros((heads, kv_lora), dtype=np.float32)
            for j in range(k):
                row = min(j + 1, block - 1) if old_block else j
                kvj = kv_in @ cat[row]
                kvj = np.concatenate([rms(kvj[:kv_lora], kv_norm), kvj[kv_lora:]])
                kvj[kv_lora:] = rope(kvj[kv_lora:], pos0 + j)
                bscore[:, j] = (qfull @ kvj) / np.sqrt(256.0) + block_rel[:, k - 1 - j]
            bscore = np.concatenate([bscore, block_sink[:, None]], axis=1)
            bscore -= bscore.max(axis=1, keepdims=True)
            bw = np.exp(bscore)
            bw /= bw.sum(axis=1, keepdims=True)
            bval = np.zeros((heads, kv_lora), dtype=np.float32)
            for j in range(k):
                row = min(j + 1, block - 1) if old_block else j
                kvj = kv_in @ cat[row]
                kvj = np.concatenate([rms(kvj[:kv_lora], kv_norm), kvj[kv_lora:]])
                kvj[kv_lora:] = rope(kvj[kv_lora:], pos0 + j)
                bval += bw[:, j, None] * kvj[:kv_lora]
            gate = np.tanh(block_gate @ cat_k + block_bias[:, k - 1])
            att += gate[:, None] * bval
            attv = np.einsum("hdm,hm->hd", wv, att)
            y = o_proj @ attv.reshape(-1)
            g = gate_w @ cat_k
            u = up_w @ cat_k
            delta = down_w @ ((g / (1.0 + np.exp(-g))) * u)
            h_ref = xn[k] + delta + y
            err = float(np.sqrt(((h_ref - h_eng) ** 2).mean()) /
                        max(np.sqrt((h_eng ** 2).mean()), 1e-9))
            h_err.append(err)
            top_eng = int(np.argmax(head @ h_eng))
            top_ref = int(np.argmax(head @ h_ref))
            total += 1
            match += int(top_eng == top_ref)
            rec["slots"].append({"slot": k, "h_rel": err,
                                 "top_engine": top_eng, "top_ref": top_ref,
                                 "top_match": top_eng == top_ref})
        rows.append(rec)
    report = {"records": len(rows), "slots": total,
              "top1_matches": match,
              "top1_pct": 100.0 * match / max(total, 1),
              "h_rel_median": float(np.median(h_err)) if h_err else None,
              "h_rel_max": float(np.max(h_err)) if h_err else None,
              "detail": rows}
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
