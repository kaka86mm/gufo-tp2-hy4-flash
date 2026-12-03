#!/usr/bin/env python3
"""Convert a published DFly2-B6 drafter to the engine's dfly layout.

    python3 tools/convert_dfly2_b6.py <in.safetensors> <out.safetensors>

The engine reads `model.dfly_layers.<i>.*`, `model.dfly_layers.hidden_correction.*`,
`model.dfly_layers.mtp_fusion.*` and `model.dfly_layers.final_norm.weight`, plus the
geometry tensors `block_size` and `target_layers` that say how many layers there
are, how wide a block is and which target layer each draft layer reads.

The published checkpoint (AngelSlim/Hy4-flash-DFly2-B6) stores the same weights as
`model.layers.<i>.*`, `model.hidden_correction.*`, `model.mtp_fusion.*` and
`model.norm.weight`. Everything is carried over unchanged; only names change, and
the two geometry tensors are added. F32 tensors (the attentive-correction biases)
become BF16, the only dtype the loader reads.
"""
import json
import struct
import sys

BLOCK_SIZE = 6
TARGET_LAYERS = [33, 37, 41]


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        return header, 8 + n


def bf16(value):
    (bits,) = struct.unpack("<I", struct.pack("<f", float(value)))
    return struct.pack("<H", (bits >> 16) & 0xFFFF or 1)


def convert(src, dst):
    header, base = read_header(src)
    header.pop("__metadata__", None)
    out = {}
    for name, meta in header.items():
        if name.startswith("model.layers."):
            new = "model.dfly_layers." + name[len("model.layers."):]
        elif name == "model.norm.weight":
            new = "model.dfly_layers.final_norm.weight"
        elif name.startswith("model.hidden_correction."):
            new = "model.dfly_layers." + name[len("model."):]
        elif name.startswith("model.mtp_fusion."):
            new = "model.dfly_layers." + name[len("model."):]
        else:
            raise SystemExit("unmapped tensor: " + name)
        out[new] = meta

    # Geometry the loader reads instead of assuming.
    extra = {
        "model.dfly_layers.block_size": bf16(BLOCK_SIZE),
        "model.dfly_layers.target_layers": b"".join(bf16(t) for t in TARGET_LAYERS),
    }
    for name, payload in extra.items():
        out[name] = {"dtype": "BF16", "shape": [len(payload) // 2],
                     "data_offsets": [0, len(payload)]}

    # Lay the payload out in header order and rewrite each offset.
    entries = sorted(out.items())
    offset = 0
    for name, meta in entries:
        size = meta["data_offsets"][1] - meta["data_offsets"][0]
        meta["src"] = meta["data_offsets"]
        meta["data_offsets"] = [offset, offset + size]
        offset += size

    new_header = {name: {"dtype": meta["dtype"], "shape": meta["shape"],
                         "data_offsets": meta["data_offsets"]}
                  for name, meta in entries}
    blob = json.dumps(new_header, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)

    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(struct.pack("<Q", len(blob)))
        fout.write(blob)
        for name, meta in entries:
            payload = extra.get(name)
            if payload is None:
                begin, end = meta["src"]
                fin.seek(base + begin)
                payload = fin.read(end - begin)
            fout.write(payload)
    print("wrote %s: %d tensors, %.2f GB" % (dst, len(entries), offset / 1e9))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    convert(sys.argv[1], sys.argv[2])
