#!/usr/bin/env python3
"""Reference ViT for hy4-flash mmproj sidecar, checked against hy4_vision_check.

Mirrors src/models/hy4_flash/vision_encoder.hip stage for stage:
  patchify -> bf16, patch GEMM (f32 accum) -> +patch bias +bilinear pos
  27 x [LN1 -> qkv -> full softmax attention -> out -> resid] + [LN2 -> ffn -> resid]
  2x2 merge RMSNorm -> mm.0 (GELU erf) -> mm.2 -> append v.image_newline rows
Every buffer boundary that the GPU rounds to bf16 is rounded here too.
"""

import sys

import gguf
import numpy as np
import torch

HIDDEN = 1152
HEADS = 16
HEAD_DIM = 72
FFN = 4304
LAYERS = 27
PATCH = 16
PATCH_DIM = 3 * PATCH * PATCH
POS_SIDE = 128
MERGE = 2
MERGE_HIDDEN = HIDDEN * MERGE * MERGE
EPS = np.float32(1e-5)


def bf16(x):
    """Round a float32 tensor to bfloat16 precision (round-to-nearest-even)."""
    a = np.ascontiguousarray(x.numpy(), dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    rounded = (u + 0x7FFF + lsb) & 0xFFFF0000
    return torch.from_numpy(rounded.astype(np.uint32).view(np.float32))


class Sidecar:
    def __init__(self, path):
        reader = gguf.GGUFReader(path)
        self.t = {t.name: t for t in reader.tensors}
        self.mean = list(reader.fields["clip.vision.image_mean"].contents())
        self.std = list(reader.fields["clip.vision.image_std"].contents())
        self.eps = float(reader.fields["clip.vision.attention.layer_norm_epsilon"].contents())

    def f32(self, name):
        return torch.from_numpy(np.ascontiguousarray(self.t[name].data, dtype=np.float32))

    def bf16f(self, name):
        """F32 tensor on disk that the loader rounds to bf16 on upload."""
        return bf16(self.f32(name))

    def bf16(self, name):
        t = self.t[name]
        raw = np.ascontiguousarray(t.data).view(np.uint16)
        vals = (raw.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.ascontiguousarray(vals, dtype=np.float32))


def layernorm(x, w, b, eps=EPS):
    """x: [n, HIDDEN] float32 -> bf16 output (weight/bias stay f32)."""
    mean = x.mean(dim=1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
    scale = torch.rsqrt(var + torch.tensor(float(eps)))
    return bf16((x - mean) * scale * w + b)


def gelu_tanh(x):
    """ActivateHy4(approximate=true): 0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))."""
    k = torch.tensor(0.7978845608028654)
    return 0.5 * x * (1.0 + torch.tanh(k * (x + 0.044715 * x * x * x)))


def gelu_erf(x):
    """ActivateHy4(approximate=false), used by mm.0."""
    return 0.5 * x * (1.0 + torch.erf(x * torch.tensor(0.7071067811865475)))


def synthetic_image(w, h):
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    px = np.empty((h, w, 3), dtype=np.uint8)
    px[..., 0] = (xs * 7 + ys * 3) & 255
    px[..., 1] = (ys * 11 + xs * 5) & 255
    px[..., 2] = ((xs ^ ys) * 13 + 42) & 255
    return px


def patchify(px, pw, mean, std):
    h, w, _ = px.shape
    grid = px.astype(np.float32) / 255.0
    # -> [ph, pw, 3, 16, 16] with element order c*256 + ky*16 + kx
    g = grid.reshape(h // PATCH, PATCH, w // PATCH, PATCH, 3)
    g = g.transpose(0, 2, 4, 1, 3)  # ph, pw, c, ky, kx
    norm = (g - np.array(mean, dtype=np.float32).reshape(1, 1, 3, 1, 1)) / \
        np.array(std, dtype=np.float32).reshape(1, 1, 3, 1, 1)
    flat = norm.reshape(-1, PATCH_DIM)
    return bf16(torch.from_numpy(np.ascontiguousarray(flat)))


def interpolate_pos(positions, ph, pw):
    """PatchPositionHy4: bilinear from the 128x128 position grid."""
    sx = (pw + 0.1) / POS_SIDE
    sy = (ph + 0.1) / POS_SIDE
    out = np.zeros((ph * pw, HIDDEN), dtype=np.float32)
    lim = POS_SIDE - 1
    for py in range(ph):
        for px_ in range(pw):
            fy = (py + 0.5) / sy - 0.5
            fx = (px_ + 0.5) / sx - 0.5
            iy0 = int(np.floor(fy))
            ix0 = int(np.floor(fx))
            y0 = min(max(iy0, 0), lim)
            y1 = min(max(iy0 + 1, 0), lim)
            x0 = min(max(ix0, 0), lim)
            x1 = min(max(ix0 + 1, 0), lim)
            wy1 = min(max(fy - y0, 0.0), 1.0)
            wy0 = 1.0 - wy1
            wx1 = min(max(fx - x0, 0.0), 1.0)
            wx0 = 1.0 - wx1
            i = py * pw + px_
            out[i] = (wy0 * wx0 * positions[y0 * POS_SIDE + x0] +
                      wy0 * wx1 * positions[y0 * POS_SIDE + x1] +
                      wy1 * wx0 * positions[y1 * POS_SIDE + x0] +
                      wy1 * wx1 * positions[y1 * POS_SIDE + x1])
    return torch.from_numpy(out)


def encode(sc, px):
    h, w, _ = px.shape
    pw, ph = w // PATCH, h // PATCH
    count = pw * ph
    ow, oh = pw // MERGE, ph // MERGE
    merged = ow * oh

    patches = patchify(px, pw, sc.mean, sc.std)  # [count, 768] bf16
    w_patch = sc.bf16f("v.patch_embd.weight").reshape(HIDDEN, PATCH_DIM)
    hidden = patches @ w_patch.t()  # f32
    pos = interpolate_pos(sc.f32("v.position_embd.weight").numpy(), ph, pw)
    hidden = hidden + sc.f32("v.patch_embd.bias") + pos

    scale = torch.tensor(1.0 / np.sqrt(np.float32(HEAD_DIM)))
    for layer in range(LAYERS):
        p = f"v.blk.{layer}."
        ln1 = layernorm(hidden, sc.f32(p + "ln1.weight"), sc.f32(p + "ln1.bias"), sc.eps)
        qkv_w = torch.cat([sc.bf16(p + n + ".weight") for n in ("attn_q", "attn_k", "attn_v")])
        qkv_b = torch.cat([sc.f32(p + n + ".bias") for n in ("attn_q", "attn_k", "attn_v")])
        proj = ln1 @ qkv_w.t() + qkv_b  # f32
        qkv = bf16(proj).reshape(count, 3, HEADS, HEAD_DIM)  # [n, 3, heads, hd]
        q = qkv[:, 0].permute(1, 0, 2)
        k = qkv[:, 1].permute(1, 0, 2)
        v = qkv[:, 2].permute(1, 0, 2)
        scores = torch.softmax((q @ k.transpose(1, 2)) * scale, dim=-1)
        attn = bf16((scores @ v).permute(1, 0, 2).reshape(count, HIDDEN))
        out_w = sc.bf16(p + "attn_out.weight")
        hidden = hidden + (attn @ out_w.t()) + sc.f32(p + "attn_out.bias")

        ln2 = layernorm(hidden, sc.f32(p + "ln2.weight"), sc.f32(p + "ln2.bias"), sc.eps)
        up_w = sc.bf16(p + "ffn_up.weight")
        act = bf16(gelu_tanh(ln2 @ up_w.t() + sc.f32(p + "ffn_up.bias")))
        down_w = sc.bf16(p + "ffn_down.weight")
        hidden = hidden + (act @ down_w.t()) + sc.f32(p + "ffn_down.bias")

    # 2x2 merge RMSNorm (no mean subtraction) -> [merged, 4608]
    rms = torch.rsqrt((hidden ** 2).mean(dim=1, keepdim=True) + torch.tensor(sc.eps))
    normed = bf16(hidden * rms * sc.f32("mm.pre_norm.weight"))
    merge_buf = torch.zeros(merged, MERGE_HIDDEN)
    normed = normed.reshape(ph, pw, HIDDEN)
    for py in range(ph):
        for px_ in range(pw):
            my, mx = py // MERGE, px_ // MERGE
            ky, kx = py % MERGE, px_ % MERGE
            base = (ky * MERGE + kx) * HIDDEN
            merge_buf[my * ow + mx, base:base + HIDDEN] = normed[py, px_]

    mm0 = sc.f32("mm.0.weight").reshape(MERGE_HIDDEN, HIDDEN, MERGE, MERGE)
    mm0_w = bf16(mm0.permute(0, 2, 3, 1).reshape(MERGE_HIDDEN, MERGE_HIDDEN))
    mid = bf16(gelu_erf(merge_buf @ mm0_w.t() + sc.f32("mm.0.bias")))
    mm2_w = sc.bf16f("mm.2.weight").reshape(3072, MERGE_HIDDEN)
    proj = mid @ mm2_w.t() + sc.f32("mm.2.bias")  # [merged, 3072] f32

    newline = sc.f32("v.image_newline")
    out = proj.new_empty(oh * (ow + 1), 3072)
    for y in range(oh):
        for x in range(ow + 1):
            row = y * (ow + 1) + x
            out[row] = newline if x == ow else proj[y * ow + x]
    return out


def main():
    mmproj = sys.argv[1]
    gpu_path = sys.argv[2]
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 160
    h = int(sys.argv[4]) if len(sys.argv) > 4 else 128

    sc = Sidecar(mmproj)
    ref = encode(sc, synthetic_image(w, h)).numpy()
    got = np.fromfile(gpu_path, dtype=np.float32)
    if got.size != ref.size:
        print(f"FAIL size mismatch: gpu={got.size} ref={ref.size}")
        return 1
    got = got.reshape(ref.shape)

    pw, ph = w // PATCH, h // PATCH
    ow, oh = pw // MERGE, ph // MERGE
    content = [(y * (ow + 1) + x) for y in range(oh) for x in range(ow)]
    newlines = [(y * (ow + 1) + ow) for y in range(oh)]

    def stats(rows):
        a = got[rows].reshape(-1)
        b = ref[rows].reshape(-1)
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        return cos, float(np.abs(a - b).max()), float(np.abs(a - b).mean())

    c_all, d_all, m_all = stats(list(range(ref.shape[0])))
    c_con, d_con, m_con = stats(content)
    c_nl, d_nl, m_nl = stats(newlines)
    exact_nl = float(np.abs(got[newlines] - ref[newlines]).max())

    print(f"rows={ref.shape[0]} width={ref.shape[1]}")
    print(f"all      cos={c_all:.7f} max={d_all:.6f} mean={m_all:.6f}")
    print(f"content  cos={c_con:.7f} max={d_con:.6f} mean={m_con:.6f}")
    print(f"newline  cos={c_nl:.7f} max={d_nl:.6f} mean={m_nl:.6f} (exact={exact_nl:.2e})")
    print(f"ref_norm={np.linalg.norm(ref):.4f} gpu_norm={np.linalg.norm(got):.4f}")

    ok = (np.isfinite(ref).all() and np.isfinite(got).all() and
          c_all > 0.9995 and exact_nl < 1e-6)
    print("GATE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
