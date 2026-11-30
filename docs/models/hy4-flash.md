# Hy4-Flash

Hy4-Flash (`hy_v4_flash`) is Tencent's sparse mixture-of-experts model: 42 trunk
layers plus one MTP layer, latent attention, 512 experts of which 16 run per
token, and a lookup-table side channel ("Engram") on four layers. It reads text
and images and writes text, with a native context of 1,048,576 tokens.

This is a port, not a release. The Q4_K_M GGUF is 156.78 GiB, so one host's
128 GB is not enough: Gufo runs it split across **two** Strix Halo machines with
tensor parallelism (TP2). Everything below was measured on two Ryzen AI Max+ 395
machines (`gfx1151`, ROCm 7.2.4, USB4 RDMA over Thunderbolt) on 2026-11-30,
build `b17-fe993e31`.

中文说明见 [internal/models/hy4-flash/README.zh.md](../internal/models/hy4-flash/README.zh.md).

## Files

| File | Size | Needed for |
| --- | --- | --- |
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | 92.0 GB | Trunk, MTP head |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | 63.4 GB | Engram tables |
| `dfly2.safetensors` | 1.7 GB | Speculative drafter |
| `mmproj-Hy4-flash-bf16.gguf` | 1.0 GB | Images |

There is no `gufo model install` entry for it; put the files on each host's
second NVMe and pass the paths.

The GGUF carries no license field. The weights are Tencent's; check the model
release before you redistribute them. The code here is MIT.

## Run

Each host runs one rank. Rank 1 reaches rank 0's control port over the wired
LAN; the collectives go over USB4 RDMA. `start-pair.sh` starts rank 0, waits for
it to listen, then starts rank 1.

```sh
# rank 0
HY4_CONTEXT=524288 HY4_SESSIONS=6 ./hy4-tp2.sh start 0
# rank 1
HY4_CONTEXT=524288 HY4_SESSIONS=6 ./hy4-tp2.sh start 1
```

For a single rank, the script expands to:

```sh
HY4_MTP=1 HY4_DFLY_MODEL=/mnt/data4t/hy4/dfly2.safetensors \
HY4_SPEC_K=6 HY4_BATCH_SPEC_K=7 HY4_CHUNK_TOKENS=4096 \
gufo serve llm --host 0.0.0.0 --port 8080 \
  --model /mnt/data4t/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj /mnt/data4t/hy4/mmproj-Hy4-flash-bf16.gguf \
  --tp-world-size 2 --tp-rank 0 --tp-bootstrap-host 192.168.110.243 \
  --tp-bootstrap-port 18515 --tp-control-port 18516 --tp-control-token tp2m \
  --tp-rdma-device usb4_rdma0 --cache-ram-bytes off \
  --cache-disk /mnt/data4t/hy4-cache/hy4-cache-l5-r0 \
  --cache-disk-bytes 68719476736 \
  --sessions 6 --context 524288 --speculative mtp
```

Six sessions of 512K is what the pair's 40 GB state pool holds; 12 x 256K uses
the same memory and measures only 9% more total throughput. Each rank keeps
52.7 GiB of weights plus a 512 MiB locked Engram cache and reads the Engram
table from disk, for about 67.9 GiB of device memory in use.

## Speed

One stream, 512 greedy tokens, `temperature 0`:

| Workload | Speed |
| --- | --- |
| Decode, 1 stream | 40.6-42.7 tokens/s, typically 42 |
| Decode, 6 streams | 135.8-137.3 tokens/s in total (about 23 each) |
| Prefill, 32K cold | 1016-1024 tokens/s |
| Prefill, 128K cold | 779-982 tokens/s (139-175 s, three runs) |
| Prefill, 510K cold | 840-850 tokens/s (600-607 s, two runs) |

A 510K-token prompt takes about ten minutes cold; repeating it restores in
11-29 s when the disk cache holds the checkpoint. Restore time follows how deep
the published checkpoint reaches: a 128K prompt restored its full 136,450
tokens in 1.3-1.7 s, and one run that reached only 114,688 took 29 s and
prefilled the rest. [BENCHMARKS.md](../internal/models/hy4-flash/BENCHMARKS.md)
has the long-context and image tables, and the conditions behind each row.

Speculative decoding is a trade we measured both ways: one stream goes from 19.7
to 42 tokens/s, but six concurrent sessions are faster without it (153 against
136 tokens/s in total). `HY4_SPEC_K=0` for a throughput server.

## Images

Gufo finds the sidecar next to the model or takes `--mmproj PATH`. PNG, JPEG,
WebP, BMP and GIF (first frame) are accepted, up to eight images per request;
`detail: low` bounds the longest side to 512 pixels. An image costs one token
per 32 x 32 pixels, so `--vision-max-pixels` is a token budget: the sidecar's
4,194,304 pixels are 4,160 tokens, and we raise it to 16,777,216 (16,512) so a
4K picture keeps its detail. Past 2048 x 2048 the tower interpolates its
128 x 128 position grid, so positions get smoother than what it was trained on.

## Tests

```sh
ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor"
```

Twelve CPU tests (seven for this model). Against a running pair, the online
checks and the measurements live in
[hy4flash-tp2-Gufo-ops](http://192.168.110.228:3030/go/gitea/matri/hy4flash-tp2-Gufo-ops):
49 API checks including 19 image ones, a ViT parity check (cosine 0.9999856,
newline rows exact), and seven scenarios driven by real `pi` and `codex` agent
loops. [QUALITY.md](../internal/models/hy4-flash/QUALITY.md) says what those
cover and what we have not measured.

## Limits

Only the Q4_K_M GGUF, only a two-host pair, only `gfx1151`. Aggregate decode
saturates around 125-150 tokens/s. The small per-layer projections are
launch-bound and a fused kernel is the fix we have not written. The TP link
negotiates 10 Gbps and is 40-60% busy during prefill. The porting log in
[hy4-flash/PORTING.md](hy4-flash/PORTING.md) has the geometry and the memory
budget; [EXPERIMENTS.md](../internal/models/hy4-flash/EXPERIMENTS.md) records
the optimisations that did not pay.
