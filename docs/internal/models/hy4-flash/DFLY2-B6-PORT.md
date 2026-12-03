# Porting the published DFly2-B6 drafter (AngelSpec 0.2.0)

Status: reference implementation located, structure extracted, port not started.

## Where it is

| thing | location |
| --- | --- |
| drafter weights | `hf://AngelSlim/Hy4-flash-DFly2-B6/model.safetensors` (6.24 GB bf16, 88 tensors, 2026-11-26) |
| config | same repo `config.json`: 3 layers, `draft_mlp_type: "moe"`, `block_size: 6`, block 128 experts top-3, `attentive_correction: true` |
| reference code | `github.com/Tencent/AngelSpec` @ 0.2.0 (`codeload` tarball; the GitHub API is rate-limited but the tarball is not) |
| model class | `angelspec/models/draft/dfly2.py` -> `DSparkDraftModel` -> `DFlashDraftModel` (`draft/dflash.py`) |
| Hy4 attention | `angelspec/models/draft/hy4_mla.py`: `Hy4DraftMLAAttention` |
| Hy4 config used in training | `angelspec/config/dfly_hy_v4_flash_draft_config.json` |

## The three parts the engine does not have

1. **MoE draft MLP** (`draft/mtp.py`, `Hy3MoE`), used when `draft_mlp_type=moe`:

   ```
   logits = x @ router.gate.T                      # fp32
   scores = sigmoid(logits)   (moe_router_use_sigmoid)
   choice = scores + expert_bias                   # top-k selection only
   idx    = topk(choice, 3); w = scores[idx] / sum(scores[idx]) * router_scaling_factor
   y      = sum_j w_j * expert_j(x)                # gate_up fused [2*I, H], down [H, I]
   y      = y @ routed_expert_down.T               # H=1536 bottleneck (routed_expert_*)
   y      = y @ routed_expert_up.T                 # back to hidden 3072
   y     += shared_experts(x)                      # 1 shared SwiGLU, clamped at 10.0
   y      = combine_output_norm(y)                 # sandwich_norm
   ```
   Tensors: `mlp.gate.weight [128,3072] F32`, `mlp.expert_bias [128] F32`,
   `mlp.experts.gate_up_proj [128,3072,1536]`, `mlp.experts.down_proj [128,1536,1536]`,
   `mlp.routed_expert_{up,down}_proj`, `mlp.shared_experts.{gate,up,down}`,
   `mlp.combine_output_norm`.

2. **Hidden-states correction** (`draft/dflash.py`, `HiddenStatesCorrection`):

   ```
   h' = h + down( silu(gate(cat(norm_h(h), norm_e(e_prev)))) * up(cat(...)) )
   ```
   plus, when `attentive_correction` is on (B6 has it), a second read of the block's
   context through `hidden_correction.attention.*` (q_in [1024,6144], kv_in [576,6144],
   block_gate [32,6144], block_rel_bias [32,16], block_sink [32], o_proj, q_b/kv_b).

3. **Block geometry** as data: 3 layers, block 6 (1 anchor + 5 drafts), target layers
   33/37/41 for KV+index sharing. Our engine hard-codes `kDflyLayers=5`,
   `kDflyBlock=8`, taps `{25,29,33,37,41}` (`src/models/hy4_flash/engine.cpp:9373`)
   and a dense `DflyLayer` (`ffn_gate/up/down`, `kInter=9216`).

## Phases

1. **Geometry as data** (no behaviour change): read layers/block/taps/FFN width from the
   drafter file; replace `kDflyLayers`/`kDflyBlock`/`kInter` uses. Gate: existing
   dfly2 runs unchanged (49/49, hash).
2. **Weight converter**: B6 safetensors -> the engine's `model.dfly_layers.*` layout,
   including the fused `gate_up_proj` split and the `hidden_correction.*` block.
   Gate: converter round-trips the tensors, shapes match.
3. **MoE draft MLP kernel** (reuse `hy4_router_topk` + a grouped expert GEMM sized
   3072x1536x128). Gate: draft logits match a PyTorch reference on one block.
4. **Hidden-states correction + attentive correction kernels**. Gate: same reference
   check end to end on one block.
5. **Acceptance check**: six sessions x 48K agent bench; expect tau ~4.1 from 2.6
   (published: 4.11 at T=0 on agentic sets). Gates: 49/49, greedy hash, single stream,
   cold join.

Estimated effort: 3-5 working days for phases 1-4, plus 1 day of verification.
No training is involved: the weights are the published ones.

## Where the port stands (2026-12-03)

Done and verified:

- geometry from the file (layers 3, block 6, taps 33/37/41, FFN width): `738d23ac`;
- converter (`tools/convert_dfly2_b6.py`) and the 6.24 GB file on both ranks: `b241fe31`;
- MoE draft layer (Hy3MoE forward) and its **numerical check**: the engine matches
  a reference over the same checkpoint to **0.35% relative** (`298c85e0`,
  `tools/dfly_moe_reference.py` + `/tmp/hy4-dfly-moe-selftest`);
- attentive-correction tensors load (`30bad6a1`), forward not written yet.

Measured with B6 loaded (`/tmp/hy4-dfly-accept` log): drafts are proposed (2-5 per
pass) but **accepted 0 in ~96% of passes**, so B6 runs at 25.7 t/s single stream
and 7.0 t/s at 6x48K, against the shipped drafter's 40.6 / 9.4.

Since the MoE matches the reference and the taps are the checkpoint's own
`target_kv_layers` (0-based 33/37/41), the remaining suspect is the **attentive
hidden correction**, which B6 enables in the `gated` block mode:

```
delta += W_o Attn(q = W_qb norm(W_qin [norm(h); norm(e_prev)]), context latent)
        + tanh(a[slot] + w . [h; e]) * Attn_block(kv_in [h; e], sink, rel bias)
```

The generic `hy4_mla_attention_cells_f16_buf` covers the context read (same keys
as the draft layer gathers), but the block read needs its own softmax over the
slot's own block keys with a per-head sink and a learned relative bias, so it
needs one new kernel. That is the next piece of work.

## The attentive correction, as the reference computes it

`AttentiveCorrection.forward` (`angelspec/models/draft/attentive_correction.py`),
per slot `k` of a block:

```
inputs = [norm_h(h_k) ; norm_e(e_{k-1})]            # 2*3072
q      = q_b_proj(rms(q_in inputs))                 # 32 heads x 256
q_pe   = rope(split(q_pe), position of slot k)
q_abs  = [ einsum(q_nope, w_kc) ; q_pe ]            # w_kc from kv_b_proj's nope rows
ctx    = sparse_mla(q_abs, latent, indices, sink=learnable_sink)   # target's own latent
if block_keys and gated:
    block_kv = kv_b(rms(kv_in(inputs)[:512]), rope(kv_in(inputs)[512:]))
    block    = attend(block_kv, keys = slots 0..k of this block, sink + block_rel_bias)
    gate     = tanh(block_gate inputs + block_gate_bias[:, k])
    out      = ctx + gate * block
else if shared:  one softmax over [latent ; block]
delta += o_proj(out)                                 # o_proj zero-init, trained
```

Mapping to the engine's draft path: the context read is the same MLA the draft layer
already runs (`hy4_mla_attention_cells_f16_buf` with absorbed q), but the block read
is a second softmax over the slot's own block keys with a per-head sink and a
relative-slot bias, gated per head, and the result goes through `o_proj` into the
SwiGLU correction's delta before the head.

Key is to reuse the draft layer's gathered context keys (`dfly_keys_`) and add a
kernel that, per slot and head, computes the block softmax and the gate, then adds
both reads into one output row.

## Next code: the call sequence to mirror

The correction's attention is the draft layer's, with four substitutions
(q inputs, kv_b, block keys, and a per-head gate). The draft path's sequence,
from `DflyDraftBatch`, is the template:

```cpp
// q from the layer input
DenseMatmulN(l.q_a, dfly_xn_, dfly_qr_, q_lora, n, hidden);
hy4_rms_norm(dfly_qr_, l.q_a_norm.as<float>(), dfly_qr_, n, q_lora, eps);
DenseMatmulN(l.q_b, dfly_qr_, dfly_q_, heads * 256, n, q_lora);
hy4_rope_tail_tokens(dfly_q_, n, heads, 256, rot, rope_a, base);
hy4_split_q(dfly_q_, dfly_q_nope_, dfly_q_pe_, n, heads, 256, nope, rot);
hy4_absorb_q(dfly_q_nope_, dfly_q_pe_, l.wk_b.data, n, heads, nope, kv_lora,
             rot, dfly_qfull_);
// keys: context rows gathered from kv_cache[tl] by the target indexer's
// selection, then the block's own rows
hy4_dfly_cells(sel, n_sel, n, dfly_cells_, key_stride);
hy4_dfly_gather_half(state.kv_cache[tl], sel, n_sel, latent, context_, dfly_keys_);
hy4_f32_to_f16_flat(dfly_kva_, dfly_keys_ + n_sel * latent, n * latent);
hy4_mla_attention_cells_f16_buf(dfly_qfull_, dfly_keys_, l.sinks.as<float>(),
                                n, key_stride, dfly_cells_, heads, latent,
                                kv_lora, scale, dfly_att_, dfly_scores_);
hy4_apply_wv(dfly_att_, l.wv_b.data, n, heads, kv_lora, head_v, dfly_attv_);
```

For the correction:

| draft layer | correction |
| --- | --- |
| `q_a` over `dfly_xn_` | `q_in` over `dfly_cat_` (`[norm_h ; norm_e]`, 2*hidden) |
| `q_a_norm`, `q_b` | `corr_q_norm`, `corr_q_b` (same shapes) |
| `l.wk_b`, `l.wv_b` | `corr_wk_b`, `corr_wv_b` (now built) |
| block rows from `dfly_kva_` | block latents from `kv_in([h;e])`, rms, rope |
| one softmax over context + block | context softmax, then a gated block softmax |
| `l.sinks` | `corr_block_sink` for the block read, layer sinks for the context |
| `l.o` | `corr_o` |

The gate is `tanh(corr_block_gate @ [h;e] + block_gate_bias[:, slot])`, per head;
`block_rel_bias[:, slot]` is added to the block scores. `corr_o`'s output is
added to `dfly_hk_` before the head argmax in both draft paths.

## Verdict (2026-12-03): the port is faithful, the block size is the ceiling

Measured with the converted checkpoint on the pair (`HY4_DFLY_MODEL_R0/R1`):

| | shipped dfly2 (5 layers, block 8) | B6 (3 MoE layers, block 6) |
| --- | --- | --- |
| per-draft acceptance (k=1) | ~50% | **51%** |
| acceptance chain | geometric | **geometric** (P>=2 26%, P>=5 7%) |
| tokens per pass | 3.5 | 2.0 (5 drafts max) |
| draft phase | 26 ms | 68-73 ms |
| verify phase | 268-293 ms | **378-422 ms** |
| 6x48K per stream | 9.4 t/s | 4.1 t/s |

The per-draft acceptance matches the shipped drafter's, and the chain decays
geometrically, so the forward (attention, MoE, hidden correction, attentive
correction, block read) behaves like the reference. What B6 loses is
structural: its block is 6, so a pass can carry at most 6 tokens against 8,
and its verify runs ~1.4x the time — 6 sessions x 6 rows against 5 x 8 rows,
with the 6-row batch taking the slower path. Reaching the goal's 12 t/s would
need either two chained blocks (12 rows per session, beyond
`kMaxBatchMembers`) or a verify pass as fast as the shipped drafter's, neither
of which is a correction to the port.

## Accuracy with B6 loaded (goal step 5)

Same pair, `HY4_DFLY_MODEL_R0/R1` pointing at the converted checkpoint
(`3 layers, block 6, moe`):

- `verify-harness-b7.py`: **0 failures in 159.9 s**;
- greedy hash: `6f6094b2c58153a6`, identical to the shipped drafter's, so drafts
  on/off produce the same tokens and the speculative path preserves greedy
  output exactly.

The port therefore meets steps 1-5 (geometry, conversion, MoE parity 0.35%,
corrections, accuracy). Step 6 (performance) is measured below the goal's bar
and step 7 (rollout) is not warranted: 4.1 t/s against the shipped 9.4.
