#!/usr/bin/env python3
"""Convert a published DFly2.1 (`Hy4.1-flash`) drafter to the engine layout.

    python3 tools/convert_dfly2_1.py <in_shard_or_model_dir> <out.safetensors>
        [--config <config.json>]

The engine reads `model.dfly_layers.<i>.*`,
`model.dfly_layers.logit_correction.*` (or the legacy
`hidden_correction.*`), `model.dfly_layers.confidence_head.*`,
`model.dfly_layers.mtp_fusion.*` and `model.dfly_layers.final_norm.weight`,
plus the geometry tensors `block_size`, `target_layers`,
`sample_from_anchor` and `attn_causal` that say how many layers there are, how
wide a block is, which target layer each draft layer reads, whether draft step
k starts at anchor slot k - 1, and whether the intra-block draft attention is
causal.

The input may be a single safetensors file, a standalone drafter repo (tensors
stored under `model.layers.*`, `model.logit_correction.*`, ...), or a model
directory whose `model.safetensors.index.json` (or `.safetensors` shards)
carries `model.dfly_layers.*`. Everything is written as BF16; F32/F16 tensors
are rounded to nearest-even BF16, the only dtype the loader keeps exactly.
"""
import argparse
import array
import json
import os
import struct
import sys

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised when numpy is absent
    np = None


DEFAULT_BLOCK_SIZE = 8
DEFAULT_TARGET_LAYERS = [25, 29, 33, 37, 41]


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        return header, 8 + n


def bf16_bits(value):
    """Round a Python float to BF16 bits (nearest-even)."""
    (u,) = struct.unpack("<I", struct.pack("<f", float(value)))
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_scalar(value):
    return struct.pack("<H", bf16_bits(value))


def f32_bytes_to_bf16(data):
    if not data:
        return b""
    if np is not None:
        u = np.frombuffer(data, dtype="<u4").astype(np.uint64)
        is_nan = (u & np.uint64(0x7FFFFFFF)) > np.uint64(0x7F800000)
        lsb = (u >> np.uint64(16)) & np.uint64(1)
        rounded = (
            (u + np.uint64(0x7FFF) + lsb) >> np.uint64(16)
        ) & np.uint64(0xFFFF)
        nan_bits = (
            (u >> np.uint64(16)) | np.uint64(0x0040)
        ) & np.uint64(0xFFFF)
        return np.where(is_nan, nan_bits, rounded).astype("<u2").tobytes()
    u32 = array.array("I")
    u32.frombytes(data)
    if sys.byteorder != "little":
        u32.byteswap()
    out = array.array("H", [0]) * len(u32)
    for i, u in enumerate(u32):
        if (u & 0x7FFFFFFF) > 0x7F800000:
            out[i] = ((u >> 16) | 0x0040) & 0xFFFF
        else:
            lsb = (u >> 16) & 1
            out[i] = ((u + 0x7FFF + lsb) >> 16) & 0xFFFF
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def f16_bytes_to_bf16(data):
    if not data:
        return b""
    if np is not None:
        h = np.frombuffer(data, dtype="<u2").astype(np.uint32)
        sign = (h >> np.uint32(15)) & np.uint32(1)
        exp = (h >> np.uint32(10)) & np.uint32(0x1F)
        mant = h & np.uint32(0x3FF)
        out = np.zeros(h.shape, dtype=np.uint32)
        normal = (exp >= 1) & (exp <= 30)
        out[normal] = (
            (sign[normal] << np.uint32(15))
            | ((exp[normal] + np.uint32(127 - 15)) << np.uint32(7))
            | (mant[normal] << np.uint32(3))
        )
        inf = (exp == 31) & (mant == 0)
        out[inf] = (sign[inf] << np.uint32(15)) | np.uint32(0x7F80)
        nan = (exp == 31) & (mant != 0)
        out[nan] = (
            (sign[nan] << np.uint32(15))
            | np.uint32(0x7FC0)
            | (mant[nan] << np.uint32(3))
        )
        zero = (exp == 0) & (mant == 0)
        out[zero] = sign[zero] << np.uint32(15)
        sub = (exp == 0) & (mant != 0)
        if np.any(sub):
            sub_mant = mant[sub].copy()
            e = np.full(sub_mant.shape, -14, dtype=np.int32)
            for _ in range(10):
                need = (sub_mant & np.uint32(0x400)) == 0
                sub_mant = np.where(need, sub_mant << np.uint32(1), sub_mant)
                e = np.where(need, e - 1, e)
            sub_mant &= np.uint32(0x3FF)
            out[sub] = (
                (sign[sub] << np.uint32(15))
                | ((e + 127).astype(np.uint32) << np.uint32(7))
                | (sub_mant << np.uint32(3))
            )
        return out.astype("<u2").tobytes()
    h = array.array("H")
    h.frombytes(data)
    if sys.byteorder != "little":
        h.byteswap()
    out = array.array("H", [0]) * len(h)
    for i, hv in enumerate(h):
        sign = (hv >> 15) & 1
        exp = (hv >> 10) & 0x1F
        mant = hv & 0x3FF
        if exp == 0:
            if mant == 0:
                out[i] = sign << 15
            else:
                e = -14
                while (mant & 0x400) == 0:
                    mant <<= 1
                    e -= 1
                mant &= 0x3FF
                out[i] = (sign << 15) | ((e + 127) << 7) | (mant << 3)
        elif exp == 31:
            if mant == 0:
                out[i] = (sign << 15) | 0x7F80
            else:
                out[i] = (sign << 15) | 0x7FC0 | (mant << 3)
        else:
            out[i] = (sign << 15) | ((exp - 15 + 127) << 7) | (mant << 3)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def convert_payload(dtype, data):
    if dtype == "BF16":
        return data
    if dtype == "F32":
        return f32_bytes_to_bf16(data)
    if dtype == "F16":
        return f16_bytes_to_bf16(data)
    raise SystemExit("unsupported dtype: " + dtype)


def numel(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def load_config(path, has_lc):
    cfg = {}
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    block_size = cfg.get("dfly_block_size", DEFAULT_BLOCK_SIZE)
    if isinstance(block_size, (list, tuple)):
        block_size = block_size[0]
    block_size = int(block_size)
    target_layers = cfg.get(
        "dfly_target_kv_layers", cfg.get("dfly_target_layers", None)
    )
    if target_layers is None:
        target_layers = list(DEFAULT_TARGET_LAYERS)
    target_layers = [int(t) for t in target_layers]
    sample = cfg.get("dfly_sample_from_anchor", None)
    if sample is None:
        sample = 1 if has_lc else 0
    elif isinstance(sample, (list, tuple)):
        sample = sample[0]
    sample = 1 if float(sample) != 0.0 else 0
    attn_causal = cfg.get("dfly_attn_causal", None)
    if attn_causal is None:
        attn_causal = 1 if has_lc else 0
    elif isinstance(attn_causal, (list, tuple)):
        attn_causal = attn_causal[0]
    attn_causal = 1 if float(attn_causal) != 0.0 else 0
    return block_size, target_layers, sample, attn_causal


def collect_shards(input_path):
    """Return (config_path, [(path, header, base_offset), ...])."""
    config_path = None
    shards = []
    if os.path.isdir(input_path):
        config_path = os.path.join(input_path, "config.json")
        files = []
        index_path = os.path.join(input_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    index = json.load(f)
                wm = index.get("weight_map", {})
                seen = set()
                for shard in wm.values():
                    if shard not in seen:
                        seen.add(shard)
                        files.append(os.path.join(input_path, shard))
            except (OSError, ValueError):
                files = []
        if not files:
            preferred = ["model.safetensors", "dfly2_1.safetensors"]
            for name in preferred:
                p = os.path.join(input_path, name)
                if os.path.exists(p):
                    files.append(p)
                    break
        # Also pick up a standalone drafter file next to model shards.
        for name in sorted(os.listdir(input_path)):
            if name.endswith(".safetensors"):
                p = os.path.join(input_path, name)
                if p not in files:
                    files.append(p)
        if not files:
            raise SystemExit("no safetensors files in " + input_path)
    else:
        config_path = os.path.join(os.path.dirname(input_path), "config.json")
        files = [input_path]

    for path in files:
        if not os.path.exists(path):
            continue
        header, base = read_header(path)
        shards.append((path, header, base))
    if not shards:
        raise SystemExit("no readable safetensors shards for " + input_path)
    return config_path, shards


def map_source_name(name, dfly_mode):
    if dfly_mode:
        if name.startswith("model.dfly_layers."):
            return name
        return None
    if name.startswith("model.dfly_layers."):
        return name
    if name.startswith("model.layers."):
        return "model.dfly_layers." + name[len("model.layers."):]
    if name == "model.norm.weight":
        return "model.dfly_layers.final_norm.weight"
    if name.startswith("model.hidden_correction."):
        return "model.dfly_layers." + name[len("model."):]
    if name.startswith("model.logit_correction."):
        return "model.dfly_layers." + name[len("model."):]
    if name.startswith("model.mtp_fusion."):
        return "model.dfly_layers." + name[len("model."):]
    if name.startswith("model.confidence_head."):
        return "model.dfly_layers." + name[len("model."):]
    return None


GEOMETRY_SUFFIXES = (
    "block_size",
    "target_layers",
    "sample_from_anchor",
    "attn_causal",
)


def convert(input_path, out_path, config_arg):
    config_path, shards = collect_shards(input_path)
    if config_arg:
        config_path = config_arg

    has_dfly = any(
        name.startswith("model.dfly_layers.")
        for _, header, _ in shards
        for name in header
    )
    dfly_mode = has_dfly
    if not dfly_mode:
        has_standalone = any(
            name.startswith("model.layers.")
            for _, header, _ in shards
            for name in header
        )
        if not has_standalone:
            raise SystemExit("no model.dfly_layers.* or model.layers.* tensors")

    # Collect the drafter tensors, first occurrence wins.
    selected = {}
    for path, header, base in shards:
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            new = map_source_name(name, dfly_mode)
            if new is None:
                continue
            if new.startswith("model.dfly_layers."):
                suffix = new[len("model.dfly_layers."):]
                if suffix in GEOMETRY_SUFFIXES:
                    continue
            if new in selected:
                continue
            selected[new] = (path, base, meta)

    has_lc = "model.dfly_layers.logit_correction.out_proj.weight" in selected
    block_size, target_layers, sample, attn_causal = load_config(
        config_path, has_lc
    )

    entries = []
    for new, (path, base, meta) in selected.items():
        dtype = meta["dtype"]
        shape = [int(d) for d in meta["shape"]]
        begin, end = meta["data_offsets"]
        begin, end = int(begin), int(end)
        expected = numel(shape) * (4 if dtype == "F32" else 2)
        if end - begin != expected:
            raise SystemExit("bad extent for " + new)
        entries.append(
            {
                "name": new,
                "dtype": dtype,
                "shape": shape,
                "src": (path, base + begin, base + end),
            }
        )

    extra = {
        "model.dfly_layers.block_size": bf16_scalar(block_size),
        "model.dfly_layers.target_layers": b"".join(
            bf16_scalar(t) for t in target_layers
        ),
        "model.dfly_layers.sample_from_anchor": bf16_scalar(sample),
        "model.dfly_layers.attn_causal": bf16_scalar(attn_causal),
    }
    for name, payload in extra.items():
        entries.append(
            {
                "name": name,
                "dtype": "BF16",
                "shape": [len(payload) // 2],
                "payload": payload,
            }
        )

    entries.sort(key=lambda e: e["name"])
    offset = 0
    out_header = {}
    for e in entries:
        if "payload" in e:
            size = len(e["payload"])
        else:
            path, begin, end = e["src"]
            if e["dtype"] == "BF16":
                size = end - begin
            elif e["dtype"] == "F32":
                size = numel(e["shape"]) * 2
            elif e["dtype"] == "F16":
                size = numel(e["shape"]) * 2
            else:
                raise SystemExit("unsupported dtype for " + e["name"] + ": " + e["dtype"])
        e["out_offsets"] = [offset, offset + size]
        offset += size
        out_header[e["name"]] = {
            "dtype": "BF16",
            "shape": e["shape"],
            "data_offsets": e["out_offsets"],
        }

    blob = json.dumps(out_header, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)

    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(blob)))
            fout.write(blob)
            for e in entries:
                if "payload" in e:
                    fout.write(e["payload"])
                    continue
                path, begin, end = e["src"]
                if e["dtype"] == "BF16":
                    with open(path, "rb") as fin:
                        fin.seek(begin)
                        remaining = end - begin
                        while remaining > 0:
                            chunk = fin.read(min(remaining, 8 << 20))
                            if not chunk:
                                raise SystemExit(
                                    "truncated source for " + e["name"]
                                )
                            fout.write(chunk)
                            remaining -= len(chunk)
                else:
                    with open(path, "rb") as fin:
                        fin.seek(begin)
                        data = fin.read(end - begin)
                    if len(data) != end - begin:
                        raise SystemExit("truncated source for " + e["name"])
                    fout.write(convert_payload(e["dtype"], data))
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    print(
        "wrote %s: %d tensors, %.2f GB (block %d, targets %s, "
        "sample_from_anchor %d, attn_causal %d)"
        % (
            out_path,
            len(entries),
            offset / 1e9,
            block_size,
            target_layers,
            sample,
            attn_causal,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert a DFly2.1 (Hy4.1-flash) drafter to engine layout."
    )
    parser.add_argument("input", help="safetensors file or model directory")
    parser.add_argument("output", help="output safetensors path")
    parser.add_argument("--config", default=None, help="config.json path")
    args = parser.parse_args(argv)
    convert(args.input, args.output, args.config)


if __name__ == "__main__":
    main()
