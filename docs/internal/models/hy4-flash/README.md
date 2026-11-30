# Hy4-Flash implementation notes

What the public page leaves out: the geometry we parse, how the weight bytes are
split across the two ranks, what the cache and the TP protocol actually do, and
where each piece of the model lives in the tree.

## Geometry

Read from the GGUF by `Config::FromGguf` and validated against fixed shapes:

| Field | Value |
| --- | --- |
| `block_count` | 43 (42 trunk + 1 MTP layer) |
| `hidden_size` / `vocab_size` | 3072 / 120832 |
| Native context | 1,048,576 |
| MLA | q_lora 1024, kv_lora 512, key 256, value 256, rope 64 |
| Attention heads | 32 on sparse layers, 64 on sliding layers |
| Layer types | 12 sparse + 30 sliding, interleaved by `sliding_window_pattern` |
| Routed experts | 512, top 16, `expert_ff` 1536, latent 1536, 1 shared |
| iHC (hyper-connections) | 4 streams, eps 1e-6, magnitude 2.0 |
| Indexer | top_k 2048, 16 heads x 128, kpool 4 |
| Engram | layers 1, 11, 21, 31; 3-gram x 8 heads x 96 dims = 16 columns |
| Engram table | 660,006,416 rows x 96 B, FP8 E4M3 |

Long-context prefill varies by up to 26% between runs on the same build
(138.9-175.2 s for 128K), and the difference tracks the page cache available to
that table's random reads, not the tokens. [BENCHMARKS.md](BENCHMARKS.md) lists
each measured point.

The loader hard-checks the 42+1 split, the MLA geometry, the indexer kpool and
the Engram bucket ranges; a GGUF that disagrees fails at bind time rather than
producing nonsense.

## Where the bytes go

`hy4_inspect --model <gguf> --rank 0 --world 2` prints the split for Q4_K_M:

| | |
| --- | --- |
| Full model | 156.78 GiB |
| Replicated (attention, embeddings, head, norms) | 7.67452 GiB |
| Experts, full / this rank | 90.0967 / 45.0483 GiB |
| Engram table, full / this rank | 59.0092 / 29.5046 GiB |
| This rank, including its Engram rows | 82.2274 GiB |

The Engram table is memory-mapped from its own GGUF shard, not resident. Each
token touches 64 rows (4 layers x 16) of 96 bytes, so the working set is small
but random: the 512 MiB locked cache holds the hot rows, and misses cost a
`pread` per window rather than per row.

Experts are split by `expert_ff` (768 of 1536 columns per rank), Engram rows by
global row range (330,003,208 per rank). Both splits are deterministic from the
rank, which is what lets the two hosts agree on shapes without negotiation.

## Cache identity

A checkpoint is keyed by the prompt tokens plus, when the prompt has images,
each image's prefix identity: a digest over the image's grid and its resized
pixels, seeded with the preprocessing version and the encoder identity. That
seed matters, because the decoder rebuilds those identities on rank 1; without
them rank 1 looked the restore up under the whole-context identity and restored
a different checkpoint, which the call digest then caught as a 500.

The pieces are in `src/models/hy4_flash/`: `config.cpp` (GGUF to geometry),
`weights.cpp` (tensor binding), `engine.cpp` (the passes), `runner.cpp` (the
serving boundary), `engram*.cpp` (the table and its NVMe path),
`cache_adapter.cpp` (what a checkpoint contains), `vision_encoder.hip`
(SigLIP + adapter), `vision_prompt.cpp` (image prompt and M-RoPE layout),
`chat_template.cpp` and `tool_calls.cpp` (the harness surface).

## The two-host protocol

Rank 0 owns the scheduler and the HTTP server; rank 1 is a worker. Every call
that changes model state is sent to rank 1 as an instruction before rank 0 makes
it, and both ranks record a digest of the calls they made for that request. A
digest mismatch returns 500 instead of silently serving mixed output.

The collectives are separate: attention output, MoE latent, Engram projection
and logits are exchanged over the RDMA device named by `--tp-rdma-device`. The
control channel is TCP on `--tp-control-port`; bootstrap goes through
`--tp-bootstrap-port`. Rank 1 needs a host route to the bootstrap address, which
the launcher installs when its Wi-Fi would otherwise take that traffic.

Two rules we learned the hard way, both recorded in
[EXPERIMENTS.md](EXPERIMENTS.md): the exchange plan must be a function of data
both ranks share, and a request must not inherit the previous request's pending
speculative token.

## Documents

- [BENCHMARKS.md](BENCHMARKS.md): measured throughput, latency and context.
- [QUALITY.md](QUALITY.md): what was and was not evaluated.
- [EXPERIMENTS.md](EXPERIMENTS.md): attempts, including the ones that did not pay.
- [MIXED-BATCH.md](MIXED-BATCH.md): the pass that carries a prefill slice and
  decode rows — what landed, what is left, how to accept it.

## Speculative decoding

`--speculative mtp` plus the DFly2 drafter at `HY4_DFLY_MODEL`. The drafter
proposes up to `HY4_SPEC_K` tokens (6 by default, capped at 8, adaptive: it
stops early when its own confidence is low), then one batched trunk pass checks
them all and keeps the matching prefix. A batch of sessions uses
`HY4_BATCH_SPEC_K` (7) instead, because the two cases want different widths.

Greedy output is identical with and without drafts; [QUALITY.md](QUALITY.md)
has the check.

## Vision

`--mmproj` takes the bf16 sidecar. The tower is 27 SigLIP blocks at hidden 1152,
16 heads, patch 16, an 128 x 128 position grid, a 2x2 merge with an RMSNorm-MLP
adapter to 3072, and one learned newline row appended per image row. It costs
971 MB of device memory per rank and encodes on both ranks, since both need the
embeddings.

Images enter as ordinary prompt rows with 3D M-RoPE positions, interleaved
`[12, 10, 10]`, and the text after an image continues from
`max(height, width)` of that image. The Engram history masks image rows with -1
so the n-gram side channel never looks them up.

`--vision-max-pixels` is the token budget (one token per 32 x 32 pixels). The
sidecar declares 4,194,304; the deployment raises it to 16,777,216.
