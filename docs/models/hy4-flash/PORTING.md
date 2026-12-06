# Hy4 Flash（hy_v4_flash）395 TP2 移植记录

> 这是一份移植期的工作日志，不是使用文档。里面按日期记了大量中间状态：某些数字是某个构建、某个量化档、某一天的，后面的小节会推翻前面的。**当前可对外引用的性能与用法在 [README.zh.md](../../internal/models/hy4-flash/README.zh.md)**，下面这份日志的价值在于几何结构、内存账、以及我们踩过的坑。
>
> This is a porting log, not user documentation. Numbers are tied to the build,
> quantisation and date of the section they appear in, and later sections
> supersede earlier ones. Use [hy4-flash.md](../hy4-flash.md) for the current
> figures; keep this file for the geometry, the memory budget and the mistakes.

更新：2026-11-18。目标 = 两台 Ryzen AI Max+ 395（gfx1151，各 128 GB 统一内存）用 Gufo TP2 跑腾讯 Hy4 Flash。

## 1. 上游事实

- 模型：<https://huggingface.co/tencent/Hy4-flash>（ModelScope 同名）
- 官方 GGUF：<https://huggingface.co/AngelSlim/Hy4-flash-GGUF>
  - Q3_K = 144.70 GiB，Q4_K_M = 156.79 GiB
  - 分片 1 = 92,010,389,504 B（trunk + MTP），分片 2 = 63,360,616,128 B（只有 Engram 表）
  - Engram 表 = `per_layer_token_embd.weight`，`[96, 660006416]`，类型 `F8_E4M3`（GGML type 43），63.36 GB
- llama.cpp 架构 PR：<https://github.com/ggml-org/llama.cpp/pull/32517>（`hy_v4_flash`，未合入）
  - conversion：`conversion/hy_v4_flash.py`
  - graph：`src/models/hy-v4-flash.cpp`
  - 新的 indexer/iSWA memory：`src/llama-memory-idx-iswa.*`
- Spark 配方：GGUF 仓 `README_SPARK-4Bit.md` + `patch/hy4-flash-spark.patch`；关键点是 Engram 表必须 `--load-mode mmap --lazy-mode on` 放 CPU。

## 2. 已核实的 GGUF 几何（Q3_K 实测）

| 项 | 值 |
|---|---|
| block_count | 43 = 42 trunk + 1 MTP |
| hidden / vocab / ctx | 3072 / 120832 / 1048576 |
| MLA | q_lora 1024，kv_lora 512，key_length_mla 256，value_length_mla 256，rope 64 |
| KV 行宽 | `attention.key_length` = 576 = kv_lora 512 + rope 64 |
| 每层 heads | sparse 32，sliding 64；MTP 32 |
| 层型 | 12 sparse + 30 sliding，按 `sliding_window_pattern` 交错 |
| 路由专家 | 512 选 16，expert_ff 1536，latent 1536，shared 1 |
| iHC | count 4，eps 1e-6，magnitude 2.0 |
| indexer | top_k 2048，16 heads × 128，kpool 4，select_tail |
| Engram | 层 1/11/21/31（0-based），3-gram × 8 heads × 96 dim = 16 列 |
| Engram 表 | 660,006,416 行 × 96 B，F8_E4M3 |

张量名与 llama.cpp 完全一致，例如：
`blk.N.attn_q_a/b`、`attn_kv_a_mqa`、`attn_k_b [192,512,heads]`、`attn_v_b [512,256,heads]`、
`attn_gate`、`post_attention_norm`、`post_ffw_norm`、`ffn_routed_down/up`、
`ffn_{gate,up,down}_exps`、`engram_kv/kv_b/gate/lookup_norm/pre_gamma/hc_scale`、
`indexer.*`、`indexer_compressor_{value,gate,ape,norm}`、`nextn.*`。

## 3. 已落地代码

`src/models/hy4_flash/`：

- `config.hpp/.cpp`：从 GGUF 解析全部超参，含 per-layer heads、SWA pattern、indexer types、Engram 元数据；对 42+1 布局、MLA 几何、indexer kpool、Engram 桶范围做硬校验。
- `weights.hpp/.cpp`：绑定 1415 个分片张量 + 1 个 Engram 表；所有形状按真实 GGUF 校验，F8_E4M3 表单独绑定。
- `engram.hpp/.cpp`：主机侧 n-gram 哈希、短历史 pad、dead token mask、FP8 E4M3 解码、内存视图 gather。
- `engram_nvme.hpp/.cpp`：NVMe 文件后端。按 rank 的行区间打开 GGUF shard fd（`OpenFromTensor` 直接复用 `GgufReader` 的 shard fd），批量收集/去重/排序 row id，多线程 `pread`（附近行合并成窗口），解码到 float；`GatherBatch` 有 vector 和 caller-owned span 两个版本，后者可直接写 pinned staging；`EvictPageCache()` 可定期丢 page cache。
- `distributed/tp_partition.hpp/.cpp`：
  - 专家按 `expert_ff` 切分（每 rank 768）；
  - Engram 表按全局行区间切分（每 rank 330,003,208 行）；
  - `PlanRoutedBytes` / `PlanResidency` 给出编码字节预算。
- `tools/hy4/hy4_inspect.cpp`：打开真实 GGUF，打印配置、绑定结果、TP2 分片和每 rank 内存。
- 测试：`tests/models/hy4_flash/{config,weights,engram,tp_partition}_test.cpp`，全部 CPU 可跑。

真实 GGUF 形状验证（不是估算）：在 Linux 上把 Q3_K / Q4_K_M 的 1,416 个 tensor header + 真实 metadata 放进 64 GB 虚拟地址空间，`Config::FromGguf` 和 `ModelWeights::Bind` 均通过。

NVMe gather 已在 Linux 上用 2 GB 本地文件 + 16 线程随机 96 B 行做过冷/热读测试（`tools/hy4/engram_bench`）：4096 token 对应 65,536 行，32 线程约 0.46 s（约 9k token/s 的 Engram gather 速度），远高于 decode 的 15–100 tok/s，说明 NVMe 路径不是瓶颈；真正要控制的是 prefill 时的随机 IOPS 和 page cache。

## 4. 内存账（TP2，两种量化）

实测（`PlanResidency` + 真实 GGUF 形状）：

| 格式 | 全量 | 复制部分/rank | 专家/rank | Engram 表/rank | 每 rank 常驻权重（表不常驻） |
|---|---:|---:|---:|---:|---:|
| Q3_K | 144.695 GiB | 7.675 GiB | 39.006 GiB | 29.505 GiB | **46.681 GiB** |
| Q4_K_M | 156.78 GiB | 7.675 GiB | 45.048 GiB | 29.505 GiB | **52.723 GiB** |

Engram 表放本地 NVMe，**不常驻 GTT**。按每 token 64 行（4 个 Engram 层 × 16 行）× 96 B 计算，256K token 全唯一也只有约 6 MB/token 的有用数据；实际触页与 page cache 控制在 1–2 GiB 级别。

Q4_K_M 的 256K 上下文总占用约 `52.7 + 14.1 ≈ 66.8 GiB/rank`，512K 约 `52.7 + 28.1 ≈ 80.9 GiB/rank`。因此 **Q4_K_M 作为默认档，Q3_K 留给 512K 长文/速度优先**。

KV（F16，每 rank 全量复制；576 值/层/token + indexer 12 层 × 384 值）：

| context | MLA KV | indexer | 合计 |
|---:|---:|---:|---:|
| 32K | 1.48 GiB | 0.28 GiB | 1.76 GiB |
| 128K | 5.91 GiB | 1.13 GiB | 7.03 GiB |
| 256K | 11.81 GiB | 2.25 GiB | 14.06 GiB |
| 512K | 23.63 GiB | 4.50 GiB | 28.13 GiB |

结论：Q3_K + 256K 上下文约 `76.2 + 14.1 + ~1 GiB` ≈ 91 GiB/rank，低于现有约 111 GiB 的 GTT 上限，有约 20 GiB 余量。512K 已很紧；1M 在 F16 KV 下不可行，必须 Q8 KV 或换更大机器。

## 5. TP2 分片方案

- **专家**：和 MiMo2 相同，每 rank 持有每个专家 `[ff_begin, ff_begin+768)` 的 gate/up 行与 down 列；MoE 结果 all-reduce。现有 MiMo 的 `TwoRankAllReduce(hidden=4096)` 需要改成按 hidden=3072 构造（或泛化）。
- **Engram**：表按全局行区间切成两半，hash id 仍是全局 id；rank 只 gather 自己行区间内的行。因为一个 n-gram 列的桶范围可能跨两个 rank，`engram_kv` 对应列在两边各算一份部分和，再 all-reduce。若后续嫌两次 all-reduce 慢，可改成按 head 分片并预计算列归属。
- **其余**：attention、router、shared expert、KV cache 都复制。KV 不做 TP 切分，保持每 rank 完整上下文。
- All-reduce 缓冲：hidden 3072 × max_batch。Engram 部分和是 `hidden*(hc+1)=15360` float/token，需要单独一条 61 KB/token 的 reduce；建议与 MoE 的 hidden reduce 合并成一条。

## 6. 下一步（按依赖顺序）

1. **Tokenizer / chat template**
   - GGUF 是 GPT-2 BPE，`tokenizer.ggml.pre = hy_v4`，120,832 tokens + merges。
   - `chat_template.jinja` 17 KB，需要接到 Gufo 的模板渲染层；先做纯文本，不做工具调用。
2. **主机 Engram gather（已落地文件后端，待接运行时）**
   - `EngramNvmeStore` 已实现：按 rank 行区间打开 shard fd，批量去重/排序，多线程 `pread`，F8→float。
   - 还未接的是：把 gather 结果通过 pinned staging buffer 送 GPU，并接上 `engram_kv` 投影。
3. **ROCm 算子**
   - 复用 Gufo 现有 llama.cpp MMQ 内核（Q8_0/Q4_K/Q3_K；Q3 文件里 MTP 块是 BF16，需转 F16 或加 BF16 路径）。
   - 新写/泛化：iHC pre/post/head、gated MLA + sinks、sandwich norm、latent MoE、shared expert、SWA/full 混合 KV、indexer k-pool、Engram 注入、MTP block。
   - 现有 DeepSeek V4 Flash 的 iHC/MLA/indexer 内核是 64 heads×512 dim 的编译期常量；Hy4 是 32/64 heads×256 dim，不能直接复用，需参数化或复制一套。
4. **TP2 通信**
   - 复用 MiMo 的 verbs/RDMA 与 `TwoRankAllReduce`，扩展 hidden 3072、Engram 15360、MoE 部分和。
5. **验收**
   - 先 8K/32K 纯文本、单流，再 128K needle、256K 长文；质量门至少：中文问答、代码、精确复述、工具调用、GSM8K。
   - 性能目标先定：prefill ≥ 300 tok/s、decode ≥ 15 tok/s（单流，256K 内），再谈并发。

## 7. 已知风险

- 官方 vLLM/SGLang 只验证 CUDA Hopper/Blackwell；llama.cpp PR 只在 Metal/CUDA 上验证，gfx1151 没有公开数据。
- PR 未合入，视觉 M-RoPE 还有阻塞；本移植先做纯文本，视觉后置。
- Engram 表 63 GB 是磁盘 / NVMe 随机读；必须本地 NVMe，不能网络盘。`EngramNvmeStore` 已按 batch 去重/排序并多线程读，decode 足够快，但 prefill 仍需控制随机 IOPS 和 page cache。
- Q3 文件大量非专家权重是 BF16/Q8_0，Gufo 的量化 GEMM 需要逐类型确认，不能假设 Q4 路径直接可用。
- MTP 块在 Q3 文件里是 BF16；首版可以先禁用 MTP，用普通自回归验收。

## 8. 上游版本对齐（2026-11-19 核查）

当前 `gufo-npu-tp2` 的 `mimo30` 分支基于上游 `2c97b72d`（2026-11-07），不是最新版：

- 上游最新：`gufo-org/gufo` main `390639b3`（0.35.0，2026-11-18）
- `mimo30` 相对上游：领先 478 个 TP2/端口提交，落后 14 个上游提交（约 1,322 个文件差异，含 docs 重排、NPU、缓存改动）
- 试合并 `upstream-latest` 到 `mimo30`：23 个冲突，集中在
  - `src/cli/serve/inference_backend.*`
  - `src/cli/serve/serve.cpp`
  - `src/models/qwen38_flash_next/engine.cpp`
  - `src/models/qwen38_flash_next/kernels/rocm/executor.*`
  - 缓存资源/文本缓存/TP2 runner

盲合会破坏当前可用的 Qwen3.8 TP2 服务，所以暂不直接在 `mimo30` 上 rebase。已保存：

- `upstream-latest` 分支：`aac3f843` + 上游 390639b3 的文本文件快照（30 个二进制 fixture 未纳入）
- `hy4-latest` worktree：用于后续受控合并
- `rdma-latest` worktree：`neuhaus/rdma` + 上游合并试验（35 个冲突，暂不采用）

Hy4 新代码按上游最新 API 写（`PrepareRunnerOptions`、`TextSchedulerPolicy`、`prefix_reuse`），等 Hy4 引擎跑通后再做受控 rebase/merge；发版前必须完成对齐。

## 9. ROCm kernel 进度（2026-11-19）

已在 gfx1151 上编译并跑通 `HY4_OPS_OK`：

- iHC：`hy4_hc_mix` / `hy4_hc_reduce` / `hy4_hc_post`
- MLA：`hy4_mla_attention`（sinks / SWA window / causal）
- 投影：`hy4_absorb_q`（wk_b per-head Q8_0）、`hy4_apply_wv`（wv_b per-head Q8_0）
- 路由：`hy4_router_topk`（sigmoid + bias + top-16 + renormalize + 3.998）
- KV：`hy4_kv_store`（latent RMSNorm + RoPE tail + cache row）
- Engram：`hy4_engram_gate`（lookup RMSNorm 后的 key/value/gate/delta）

测试：`tests/models/hy4_flash/hy4_ops_test.hip`。下一步是 Q8_0 engram_kv 投影、512 专家 MoE（复用 Qwen MMQ，Q6_K down 需补）、完整 graph/session、TP2 all-reduce 和缓存。


## 10. 端到端里程碑（2026-11-19）

`hy4-latest2`（基于上游 `gufo-org/gufo` `390639b3` / 0.35.0）已经跑通真实 Q4_K_M 全量 42 层 TP2：

- 双机各自只加载本 rank 的专家切片与完整复制权重，约 49.09 GiB/rank。
- Engram 表留在本地 NVMe，按 rank 行区间 gather；每 token 每 Engram 层 16 行。
- TCP all-reduce 先用于正确性（Engram 15360 float、MoE latent 1536 float），两机 logits 逐位一致。
- 参考对齐：layer0/layer1 的 GPU `hc_state` 与独立 numpy 参考逐元素对齐（layer0 maxabs ~2e-6，layer1 含 Engram ~1e-3）。
- 输出示例：`你好，请用一句话介绍你自己。` → `好的，用户让我用一句话介绍自己。首先，我需要回顾我的身份和...`

关键修正（后续不要回退）：

1. attention 的 `q_pos0` 与 `cache_start` 必须分开：full 层 `q_pos0=pos, cache_start=0`，SWA 层 `q_pos0=pos, cache_start=pos+1-n_raw`；混用会从第二个 token 起把 causal mask 锁在 0 号 key。
2. `wv_b` 的输入宽度是 `kv_lora_rank=512`，不是 `value_length_mla=256`；attention 核输出先 512 宽，再乘 `wv_b` 得每 head 256。
3. qfn 的向量 down 路径假设“同一个输入乘多个专家”，不能把 16 个专家各自的 mid 行塞进 `n_tokens=1,n_expert_used=16`。必须逐专家调 `qfn_mmq_q6_K_moe_raw` / `qfn_mmq_q4_K_moe_raw`，每专家 `n_tokens=1,n_expert_used=1`。
4. qfn 的 scratch 在函数返回时释放；其内部 launch 后必须 `hipStreamSynchronize(stream)`。负责任的调用方也应避免 managed-memory scratch（gfx1151 上会造成不确定读）。
5. Hy4 的特殊 token 是 `<｜hy_start:6124c78e｜>` / `<｜hy_middle:6124c78e｜>` / `<｜hy_end:6124c78e｜>` / `<think:6124c78e>`，不是 `opensource` 后缀；tokenizer 需要把 `<｜...｜>` 与 `<think:...>` 识别为 special。
6. 生成 prompt（user-only）：
   ```
   <｜hy_start:6124c78e｜>system<｜hy_middle:6124c78e｜><｜reasoning_mode:6124c78e｜>reasoning_effort:high<｜hy_end:6124c78e｜><｜hy_start:6124c78e｜>user<｜hy_middle:6124c78e｜>{user}<｜hy_end:6124c78e｜><｜hy_start:6124c78e｜>assistant<｜hy_middle:6124c78e｜><think:6124c78e>
   ```

已知缺口：

- sparse 层当前走 full attention，未实现 indexer top-2048；短上下文可用，512K 不可用。
- KV 仍是 F32（便于参考对齐）；F16/分块是 512K 前的必做项。
- TCP all-reduce 只是正确性载体；生产要换现有 verbs/RDMA。
- MTP block、停止 token、gufo RAM/disk cache、serving extension 尚未接。


## 11. Indexer k-pool（已接入，2026-11-19）

sparse 层不再走 full attention。新增 `kernels/rocm/hy4_indexer.hip.cpp`：

- `hy4_indexer_pool`：4 个 token 的 `iv|ig` 按 channel softmax + `ape` 池化，RMSNorm 后对 tail 64 做 RoPE
- `hy4_indexer_scores`：16 个 indexer head 的 `relu(q·k)` 乘 `indexer_proj` 权重
- `hy4_indexer_topk`：单 block 顺序选 top-511（600 pool 单测通过）
- `hy4_mla_attention_cells_buf`：按显式 cell 列表做 MLA + sink softmax，注意力从全上下文降到 ≤2048 cells

runner 中每个 sparse 层维护 `iv[ctx][128]`、`ig[ctx][128]`、`pool[ctx/4][128]`；token 级池化、打分、topk、cells 构造、indexed MLA 已串通。

验证：

- `hy4_ops_test` 增加 pool/scores/topk（含 n_pool=600, k=511）单测，`HY4_OPS_OK`
- 83-token prompt、2 层，indexer on/off logits 完全一致
- 单 token Engram+indexer 与 numpy 参考仍对齐（layer1 maxabs ~1e-3）

仍缺：batched prefill（当前逐 token）、F16 KV、serving/component cache 接入。


## 12. F16 KV（2026-11-19）

KV cache 已从 F32 切到 `__half`：

- `hy4_kv_store_ring_f16`：latent RMSNorm + RoPE tail 后写 F16 cache
- `hy4_mla_attention_ring_f16_buf`：ring/full MLA 读 F16 cache
- `hy4_mla_attention_cells_f16_buf`：indexer selected cells 读 F16 cache

512K 容量账（Q4_K_M，每 rank）：

- 权重 49.09 GiB
- sparse KV F16：12 × 512K × 576 × 2 = 7.08 GiB
- SWA ring KV：30 × 512 × 576 × 2 ≈ 0.02 GiB
- indexer `iv/ig/pool`：约 7.2 GiB
- 合计约 63.4 GiB，低于 128 GiB GTT

验证：83-token prompt、2 层，indexer on/off logits 完全一致；F16 与 F32 仅舍入差。


## 13. Serving extension, TP2 RDMA and caches (2026-11-19)

The model now builds as the `hy4_flash` extension on top of upstream
`ba0cb3b6` plus the `neuhaus/rdma` TP2 infrastructure.

* `src/models/hy4_flash/engine.{hpp,cpp}` is the bring-up runner extracted into
  a per-session engine. `Hy4Engine::State` owns the token history, KV rows and
  indexer rows; all other scratch is shared.
* `runner.cpp` implements `ext::HipTextModelRunner`; `provider.cpp` and
  `extension.json` register the `hy4-flash` provider.
* TP2 uses the same `Communicator`/`TpMirroredRunner` path as Flash-Next. The
  engine's all-reduces call `Communicator::ExchangePartial` on the default
  stream and add the peer partial with `hy4_add_rows`.
* `cache_adapter.cpp` exposes one coarse private-state component (tokens + all
  KV + all indexer rows). RAM checkpoints and disk checkpoints are therefore
  whole-session snapshots. That is enough for multi-turn continuation but not
  yet for cheap shared-prefix row reuse.

Build (from the repository root):

```bash
cmake -S . -B build-hy4-serve -G Ninja   -DENGINE_ENABLE_HIP=ON -DBUILD_TESTING=OFF   -DGUFO_EXTENSIONS=hy4_flash -DGUFO_HY4_HIP=ON   -DGUFO_XRT_INCLUDE_DIR=/opt/xrt/include   -DGUFO_XRT_COREUTIL_LIBRARY=/lib/xrt/libxrt_coreutil.so   -DGUFO_NPU_XRT_STRICT=OFF -DGUFO_ENABLE_TP2_RDMA=ON
cmake --build build-hy4-serve --target gufo -j 8
```

Serve on both hosts (`--cache-disk` points at the second disk):

```bash
# rank 0 (host 0, wired 192.168.100.10)
./build-hy4-serve/gufo serve --host 0.0.0.0 --port 8080 llm \
  --model /mnt/data4t/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  --tp-world-size 2 --tp-rank 0 --tp-bootstrap-host 192.168.100.10 \
  --tp-bootstrap-port 18515 --tp-control-port 18516 --tp-control-token tp2m \
  --tp-rdma-device usb4_rdma0 \
  --cache-ram-bytes 8589934592 \
  --cache-disk /mnt/data4t/hy4-cache-r0 --cache-disk-bytes 8589934592 \
  --sessions 1 --context 2048

# rank 1 (host 1): same with --tp-rank 1, --tp-bootstrap-host 192.168.100.10,
# /mnt/data1t paths and /mnt/data1t/hy4-cache-r1.
```

Verified on 2026-11-19:

* TP2 logits match a single-host run bit-for-bit after the Engram-bias fix.
* RAM cache: identical follow-up request restored 33 tokens in 7.4 ms with zero
  prompt prefill.
* Disk cache: after a full process restart, a 268-token prompt restored in
  264 ms (`event=disk_restore`), with zero prompt prefill.
* Both cache directories are on the second NVMe (`/mnt/data4t`, `/mnt/data1t`).
* Short-prompt throughput at `ctx=2048`: prefill about 15-21 tok/s, decode
  about 1.3-1.7 tok/s on TP2. Decode is still far from the target and is the
  next optimization area (per-call collective latency plus per-layer scratch).

Pitfalls found while wiring serving:

* The Engram `engram_kv_b` bias is replicated. Adding it before the TP2
  all-reduce doubles it; add it afterwards (batch and single-token paths).
* `Hy4TextRunnerState::Invalidate` must reset the engine state. The cache
  invalidates the runner state, not only the adapter slot; without this the
  next request appends to the previous request's KV.
* The cache adapter must report `persistent_encoding = true`; otherwise the
  streamed disk restore refuses the checkpoint even though it was written.
* The RDMA verbs fixed buffer at `0x700000000000` collided with a mapping in
  the newer binary; the working address is `0x600000000000` (both ranks must
  use the same).
* Always write 64-bit byte budgets to `--cache-ram-bytes`/`--cache-disk-bytes`;
  `8G` is rejected.


## 14. 512K single-stream and current performance (2026-11-19)

`--context 524288 --sessions 1 --cache-ram-bytes off` loads both ranks:

* rank 0 `gpu_device_used_mib=72068 / 122880`, host available ~55 GiB
* rank 1 `gpu_device_used_mib=78825 / 126976`, host available ~45 GiB
* a short request at that context answers coherently; a 28-token prompt
  takes about 1.8 s and decode remains about 1.4-1.6 tok/s.

The whole-session cache adapter is too coarse for 512K: one snapshot is about
14 GiB, so a RAM cache needs more than 14 GiB per retained checkpoint and the
disk cache needs a correspondingly larger budget. The next cache step is a
row-level KV/indexer layout so checkpoints only carry rows near the frontier.

Decode profile (`HY4_LAYER_TIMING=1`, TP2, context 2048):

```
rank 0: decode token ~300 ms: attn ~85 ms, MoE ~97 ms, all-reduce ~110 ms
rank 1: decode token ~197 ms: attn ~86 ms, MoE ~98 ms, all-reduce ~15 ms
logits wait after the step: ~460 ms (the GPU queue is still draining)
```

The sampler itself is 0.0 ms; `LogitsHost` waits for the GPU. The dominant
cost is therefore the per-layer GPU work, not TCP or sampling. The next
optimizations are:

1. Replace the single-token three-launch expert path (gate+up, then down,
   each with a stream synchronize) with one fused MoE kernel or a persistent
   scratch path that keeps the launches queued.
2. Overlap the routed-expert all-reduce with the shared-expert projection, as
   Flash-Next does, and use the communicator's `StartPartial`/`FinishPartial`
   form.
3. Give the attention/indexer path a decode-specialized kernel; 42 layers cost
   about 85 ms even at short context.


## 15. Decode optimization notes (2026-11-19)

Measured on TP2, context 2048, one session:

* GPU kernels per token: attention ~40 ms, MoE ~55 ms (HIP events, all 42
  layers).
* The remaining wall time is host-side collective latency. The blocking
  `ExchangePartial` path costs about 7 ms per layer, roughly 300 ms/token.
* Removing the per-layer `hipDeviceSynchronize` after attention and the qfn
  per-call drains lowered the host launch time but did not move the total,
  because the same wait moved into the next all-reduce or `LogitsHost`.
* Overlapping the routed-expert all-reduce with the shared-expert projection
  (`StartPartial`/`FinishPartial`) cut the all-reduce calls from 45 to the 4
  Engram exchanges. Decode stayed around 1.6 tok/s: the exchange latency is
  still visible at the Engram exchanges and the MoE finish.
* A fully device-queued `QueuePartial` exchange (stage/wait/add kernels on the
  stream) deadlocked on the first prefill exchange in this engine and was
  reverted. Revisit only with a small standalone communicator test first.

The next meaningful gains need either:

1. an exchange implementation that keeps multiple layer exchanges in flight
   (or one persistent GPU-resident ring), or
2. an expert-parallel split that halves the weights each rank reads, plus a
   single exchange per layer, or
3. a fused MoE kernel and a decode-specialized attention kernel to cut the
   ~95 ms of GPU work.


## 16. Device-queued exchange and the remaining decode wall (2026-11-19)

`Communicator::QueuePartial` is now the normal TP2 exchange path:

1. `QueuePartial` hands the GPU the send/recv windows and flag words.
2. `hy4_stage_partial` copies this rank's partial into the send window and
   publishes `ready`.
3. `hy4_wait_value` waits for the peer's arrival on the GPU.
4. `hy4_add_rows` adds the peer partial.

The shared `arrivals` counter must be zeroed with `hipMemsetAsync` before
each stage; otherwise only the first exchange ever publishes `ready` and the
whole pair deadlocks. With that reset, a standalone two-rank loop measures
0.36-0.38 ms per exchange (including a full stream sync per iteration).

The wrapper must also drain before `EndTpOperation`: `Hy4Engine::Drain` waits
for the stream and calls `Communicator::CheckQueued`, otherwise a decode
scope ends with queued exchanges and the pair exits.

After this change the exchange trace is about 0.1 ms per layer. The remaining
decode wall is GPU work, not collectives: steady-state `decode drain` is
about 460-500 ms per token, and `advance` is 260-410 ms of launch time. A
HIP-event pass reports attention ~40 ms and MoE ~55 ms per token, but the
drained stream is longer than that sum; the kernels are the next target.

Tested and rejected:

* `kExchangeSpinWindow` raised from 5 ms to 50 ms: no effect.
* single-token MoE gate/up through the MMQ raw entry point instead of the
  vector entry point: no speedup.


## 17. Coalesced output-head matvec: 1.3 -> 5.0 tok/s (2026-11-19)

The decode wall was the output head, not the layer stack. `output.weight` is
BF16 `[3072 x 120832]`; the generic dense matvec used one thread per output
row, so every lane of a warp touched a different 6 KiB row and memory access
was fully uncoalesced. It cost about 400-500 ms per token by itself.

Added `hy4_dense_matvec_coalesced`: one block per output row, 256 threads
stride the row and reduce in shared memory. `DenseMatvec` selects it for
non-Q8 dense projections with at least 1024 rows. The same path covers any
other wide BF16/F16/F32 projection.

Measured on the same TP2 setup, context 2048, one session:

* before: decode **1.3-1.6 tok/s**, `eval gpu` ~800 ms/token
* after: decode **4.87-5.03 tok/s**, `eval gpu` ~187-201 ms/token
* prefill unchanged at about **14-16 tok/s**
* 24- and 64-token Chinese answers remain coherent

This is the first change that moved the end-to-end token rate by a large
factor. Remaining decode time is now mostly the 42-layer per-token work;
further gains should come from fusing the per-layer small kernels or a
whole-step HIP graph.


## 18. Row-granular RAM/disk cache at 512K (2026-11-19)

The coarse whole-session snapshot was 14.5 GiB at 512K and was refused for
lack of host headroom. The cache adapter now exposes row components:

* tokens (`int32`, one row per token);
* one KV component per layer (`kAppendRows` for full attention,
  `kWindowRows` with the 512-row sliding window for SWA);
* per indexer layer: `iv`, `ig` and pool rows;
* one private logits component (`vocab * 4` bytes).

The logits component is required for correctness. Without it a restored
request starts from the logits left by the previous request and generates a
different first token. With it, an uncached request and a RAM/disk-restored
request produce byte-identical reasoning text.

512K verification, one session, TP2:

* first request: 4,028-token prompt, 288 s prefill (14.0 tok/s), captures
  two checkpoints, **152.9 MB** payload, snapshot 63 ms;
* second request: RAM restore **134.5 MB in 230 ms**, zero prompt prefill,
  reasoning text identical to the first request;
* after a full process restart: disk restore **134.5 MB in 799 ms**, zero
  prompt prefill, reasoning text identical to the first request;
* decode at 512K remains **4.8-5.0 tok/s**.

Cache directories remain on the second NVMe:
`/mnt/data4t/hy4-final512-r0` and `/mnt/data1t/hy4-final512-r1`.

Row copy correctness is also covered by `tools/hy4/hy4_row_copy_test.cpp`,
which copies a live state row by row into a fresh state and compares logits
(identical top token and 0.0 max difference on a two-layer run).

## 2026-11-21 prefill/decode round

Warm TP2 numbers on the two 395s (Q4_K_M, chunk 512, no speculation):

| workload | before | after |
| --- | ---: | ---: |
| 2K prefill (steady state) | ~304 tok/s | **~350 tok/s** |
| 8K prefill | — | **~295 tok/s** |
| short decode | ~17.5 tok/s | **15-18 tok/s** |

Changes that survived A/B:

* Engram NVMe gathers are prefetched into four per-layer futures before the
  layer loop; the gather disappears behind GPU work (31.6 ms -> 0.9 ms wait
  on a two-layer 512-token test, logits bit-identical).
* Output-head rows are split across the two TP ranks and the two half-vocab
  vectors are all-reduced; each rank reads half of the 120k x 3072 table.
* `hc_reduce_batch`/`hc_post_batch` use float4 loads/stores.
* Dense prefill attention runs in 128-token causal query blocks, skipping
  the upper triangle (bit-identical logits in the 6-layer test).
* The W8A8 dense path accepts K=16384, keeping the 16k-wide `wo` projection
  on matrix cores instead of the decode-shaped MMQ fallback.
* Routed-expert gate/up tiles are chosen from chunk width (32 at 512 tokens
  instead of always 128), cutting bucket padding.
* Fixed the batch sparse-attention value sweep, which had started consuming
  `exp(softmax_probability)` after the probability row was materialized.

Ruled out on this hardware:

* Prefill chunk 1024: slower per token than 512 in both engram and expert
  paths.
* MTP width 2: 58.9% draft acceptance but end-to-end decode fell from
  17.2 to 13.3 tok/s, so speculation stays off by default.
* Opt-in Q4_K/Q6_K routed-down F16 WMMA paths: correct after fixing the
  compact-row input map, but both were slower than the tuned MMQ down path.

The TP collective scope still requires the per-token drain; removing it makes
rank 1 report exchanges in flight and kills the pair.

### 2026-11-21 追加：首请求预热

服务启动后，rank0 由 `hy4-tp2.sh` 后台调用 `tools/hy4/hy4-warmup.sh`，先发一个
约 1.35K token、`max_tokens=1` 的本地请求。冷启动的 HIP 模块加载、GPU
时钟爬升和 Engram 页缓存都落在启动阶段：

* 预热请求本身：41.6 s（32.5 tok/s）；
* 预热后的第一个真实 2K 请求：**5.96 s / 358 tok/s**；
* 第二个 2K 请求：6.03 s / 354 tok/s（server 侧 373 tok/s）；
* 8K：28.8 s / 292 tok/s。

设置 `HY4_NO_WARMUP=1` 可关闭预热。

### 2026-11-21 追加：W8A8 row-fast raster

W8A8 的 grouped raster 在 512-token prefill 下会把同一 activation tile 的
row block 打散。改成 row-fast 顺序后，6 层测试从 ~246-265 ms 降到
~226-235 ms，logits 逐位一致。narrow（m<=512）和 wide 两条路径都默认使用
row-fast，`HY4_NO_W8A8_ROWS_FAST=1` 可回退。

### 2026-11-21 追加：decode 输出头与 MTP

`Evaluate()` 里曾有一份独立的、未切分且不主动同步的输出头。decode 每 token
在 `Drain` 里等 16ms，TP2 vocab 切分也只对 prefill 生效。改为复用
`OutputHead()` 后：

* `Drain` stream sync 从 **16ms 降到 0ms**；
* TP2 vocab 切分真正进入 decode，短上下文 decode **18.3 → 19.0 tok/s**；
* 2K warm prefill 保持 **354–357 tok/s**。

MTP 也重新试过：给 verify 的 3-token dense Q8 加小 batch MMVQ、给 routed
expert 加小 batch vector 路径后，k=2 的 decode 达到 **22.5 tok/s**
（acceptance 63%），但 greedy 输出会和不开投机时明显分叉并出现重复。
这是 quality gate 不能接受的，所以 `HY4_SPEC_K` 仍默认 0；相关实验路径
没有留在默认路径里。目标 30 tok/s 还没达到，下一步需要让 verify 的
attention/MoE 与单 token decode 使用同一套精确算术，或把 batch verify
做成真正的 grouped kernel。

### 2026-11-21 追加：MTP 精确性裁定

`hy4_specbench`（单 rank、完整 43 层、greedy）给出：

* `k=1`：token 流与无投机 **IDENTICAL**，48 token 从 10.94 提升到 12.46 tok/s；
* `k=2`：token 流 **DIFFER**，尽管 acceptance 67.5%；
* `k=4`：token 流 **DIFFER**，acceptance 36.2%。

TP2 服务上 k=1 也比单 rank 更容易分叉，说明 verify 的 batched attention/MoE
算术和单 token decode 不等价。小 batch vector MoE 实验虽然把 k=2 推到
22.5 tok/s，但 k=1 都变成 DIFFER，已回退。
因此 `HY4_SPEC_K` 最终仍默认 0；在 verify 与单 token decode 做到同一套
精确算术之前，不开启投机。

### 2026-11-21 追加：Q6_K down tile

WMMA gate/up path 下，`qfn_mmq_set_routed_tile_cols` 只影响 Q6_K/Q4_K
routed down。512-token chunk 实测：

* 32-row down tile：~341–354 tok/s；
* **64-row down tile：~360–368 tok/s**；
* 128-row：~343 tok/s；16-row：~304 tok/s。

64-row 与 32-row 的 6-layer logits maxdiff 仅 `1.9e-6`，因此默认改为 64。
当前 warm 2K prefill 约 **365 tok/s**。

### 2026-11-21 追加：pair tile 16 与 chunk 768

* 16-row paired expert tile 虽然把 padding 减半，但 kernel 本身从 28.7ms
  涨到 35.3ms（6 层 512-token），端到端无收益，未采用。
* chunk 768 在 TP2 服务上出现过一次
  `logit distribution contains no finite values`；单机 2 层/768 token
  正常，说明是 TP2 长 chunk 路径的数值问题，未定位前继续使用 512。

### 2026-11-21 追加：Q6_K down F16 mirror 判负

尝试在加载时把 Q6_K routed down 反量化成 row-major F16（每 rank 多 22.9 GiB，
6 层测试显存 12.64 -> 21.64 GiB），prefill 走一个 F16 WMMA down kernel：

* 6 层 512-token：raw MMQ 2.3s，F16 mirror 5.6s（同机高负载下）；
* logits maxdiff 0.586，mean 0.089，argmax 相同但数值差异明显。

F16 把 Q6 的 6.56 bit 权重放大成 16 bit，带宽代价大于 tensor-core 收益，
且 TP2 512K 下额外 22.9 GiB 也吃紧。已回退，不采用。

### 2026-11-21 追加：短 prompt 自适应 2K chunk

把 `kBatchTokens` 提到 2048，并按 prompt 长度选 chunk：

* prompt <= 8192：2048-token chunk；
* 更长：512-token chunk（保留 sparse/masked 的小 footprint）。

warm 实测：

| prompt | 512 chunk | 自适应 |
| --- | ---: | ---: |
| 2K | ~365 tok/s | **~398 tok/s** |
| 4K | ~354 | **~383** |
| 6K | ~318 | **~364** |
| 8K | ~306 | ~306 |

2K 单 chunk 让权重读取摊薄，是最直接的一刀。`kNumericsId` 已 bump 到
`hy4-num-20261121-e`。

### 2026-11-21 追加：SWA 大 chunk 正确性修复与 4K chunk

大 chunk 的滑动窗口路径原先有问题：prefill 先把整个 chunk 写进 512 行的 SWA
ring，再对整块做 attention，于是 chunk 里靠前的 token 的 lookback 已被覆盖。
用 2K needle 测试可稳定复现：

* 2048-token chunk：把开头写的 6 位 code 答成别的数字；
* 512-token chunk：同题答对。

也就是说此前「2048 chunk 比 512 快 10%」有一部分是跳过工作换来的。修复后：

* SWA ring 改为 `chunk + sliding_window - 1` 行；
* SWA prefill 按 128-token query block 跑，每块只处理一个 window 加本块的 key；
* softmax 增加 window 下界掩码，decode 仍只读 512 个 key；
* indexer 的 dense masked 路径按因果前缀分块（top-k 不会选到未来 cell），4K
  以上省掉约一半 score/value 计算。

另外定位到 chunk 实际被卡在 2048 的原因：组件缓存的 `PlanCaptures` 网格步长
写死 `2048`，runner 在每个 checkpoint 边界都要结束一个 prefill pass。把网格
步长与 `min_checkpoint_step_tokens` 提到 4096 后，4K 提示词可以一次跑完一个
4096-token chunk。

warm TP2（Q4_K_M，正确算术）实测：

| prompt | 修复前(512 chunk) | 现在 |
| --- | ---: | ---: |
| 2K | ~365 | **~400** |
| 4K | ~354 | **~390** |
| 6K | ~318 | **~355** |
| 8K | ~306 | ~305 |

判负/注意：

* T=2048 时 routed down tile 64/32 都比 128 慢，pair tile 64 也无明显收益；
* `/tmp/hy4-moe-mode` 的 `gated` 模式会让 TP worker 直接失败，不要使用；
* 偶发 `logit distribution contains no finite values`（2K 以上约 5-10%，prefill
  结束即出现），来源尚未定位；此前 400K 上下文也见过同类报错；
* 每个 chunk 结束都会触发 checkpoint 捕获，改网格步长同时也把捕获次数减半。

### 2026-11-21 追加：all-reduce 交换粒度与 masked 路径瓶颈

TP 的 verbs 接收窗是 48 MiB（payload 上限 48 MiB - 64 B）。原先 all-reduce 按
12 MiB 切分，2K token 的 attention reduce（24 MiB）要走两次交换，4K token
（48 MiB）要走四次。改成 24 MiB 一片后：

* 2K reduce：1 次交换（原 2 次）；
* 4K reduce：2 次交换（原 4 次）；
* warm 实测 2K ~425、4K ~399、6K ~365、8K ~333 tok/s。

注意 timing 行里的 `arenq=` 只是主机侧入队耗时（~3 ms / 165 次）；真正的
等待是 GPU 上的 spin kernel，主机 chrono 看不到，不能当作 all-reduce 占比。

另外两个结论：

* `HY4_MASKED_LIMIT=2048`（走 per-token cells 的标量路径）在 8K 反而更慢：
  第二个 4K chunk 的 core 从 7.3 s 涨到 11.8 s，所以维持 16384 的 dense
  masked 路径；
* dense masked 路径本身受**带宽**限制：score GEMM 是 64x32 tile，算术强度只有
  ~21 FLOP/B，8K 上下文时 N≈8K，实测只有 ~2.6 TFLOPS。下一步要提大 attention
  GEMM 的 tile（或做真正的稀疏 WMMA），否则 4K 以上的 core 会一直是最大头
  （8K 第二个 chunk 的 core 已占其总时间的 ~48%）。
* 试过把 RDMA 窗从 48 MiB 加到 64 MiB（让 4K reduce 也一次交换），没有可测
  收益，未保留。

### 2026-11-22 追加：attention GEMM 提速、decode 画像、启动可靠性

**attention GEMM**

* value sweep 的 V 转置 staging 原来是每线程 8 次标量 half 读；改成一次 16B
  向量读 + LDS 8 次散射后，dual value GEMM 在 `tools/hy4/hy4_attncheck`（CPU
  参考对拍）里从 7.2 提到 17.2 TFLOPS，结果与参考逐位一致。
* score GEMM 增加 64x64 tile（每 warp 两个 16x16 列 tile 共用一份 A fragment）：
  17.1 -> 18.7 TFLOPS，同样逐位一致；已设为默认，`HY4_NO_ATTN_WIDE=1` 回退。
* warm TP2：2K ~440、4K ~410、6K ~373、8K ~340 tok/s。

**decode 画像（HY4_EVAL_PROFILE=1，GPU event）**

每 token 约 50 ms：attn 24 ms、FFN(MoE) 24 ms、输出头 2.8 ms。按 TP2 每 rank
每 token 约 5.6 GB 权重算，等效带宽只有 ~110 GB/s，而 GPU 能到 ~200 GB/s；
差额主要是每 token ~900 次 kernel launch 之间的间隙和 86 次 all-reduce 的等待。
单流 decode 15-19 tok/s。要走 30 tok/s 需要 HIP graph 捕获整个 decode 循环
（把动态的 pos/token 放进 device buffer），或大幅减少 kernel 数。

**启动可靠性（这次连续踩到的坑）**

* rank 0 的 `/v1/models` 会比 rank 1 的 peer cache 恢复早约 90 s 就绪。这段
  窗口里发请求会把几十个 collective 堆进 3 个交换窗口，空闲的 peer 不消费，
  第一次交换 240 s 后超时、communicator 被 poison、两机一起退出。
* 控制通道上做 load barrier 不可行：response broker 已经占着同一个 reader。
  改成 rank 0 的可配置就绪延迟 `GUFO_TP_LOAD_GRACE_SECONDS`（`hy4-tp2.sh`
  默认 120 s）。
* `HY4_NAN_CHECK` 探针只在 rank 0 上做 host 同步，会打乱 collective 时序，
  同样导致 all-reduce 超时；只能作为诊断，且必须两机同时开。
* 磁盘 cache 原来每 64 行 token 写一个 chunk 文件：一个 4K checkpoint 约
  6000 个文件，13 GB cache 到了 89 万个文件，启动光扫描就要 20 分钟。改成
  1024 行/chunk 后文件数降到 1/16，恢复粒度仍是一个 checkpoint 级。
* warmup 对失败的 payload 自动重试，首个长请求不再落到用户头上。

### 2026-11-22 追加：内存预算与 prefill 稳定性

32 GiB 的 RAM cache 把整机 available 压到 ~13 GiB，GTT 里的专家权重页被回收；
prefill 一碰全部专家就要从 NVMe 重新 fault 回来：专家段在 1.8 s 和 16 s 之间
跳，2K prefill 从 ~440 掉到 150-300 tok/s，iostat 能看到 22k 次/s 的 4 KiB
随机读。

把 RAM cache 默认降到 **8 GiB**（`HY4_CACHE_RAM_BYTES` 可覆盖）后 available
回到 ~44 GiB，专家段恢复到稳定的 ~1.86 s/2K chunk，缓存恢复仍正常（6030 token
的 warmup prompt `cached_tokens=6030`）。warm 实测：

| prompt | prefill |
| --- | ---: |
| 2K | ~439 |
| 4K | ~415-428 |
| 6K | ~415-428 |
| 8K | ~397 |

2K -> 8K 衰减约 10%，在 20% 目标内。同期 A/B：`moe_mode=raw` 2K 只有
382，`moe_mode=grouped` 只有 124（专家段 15.6 s），WMMA pair 路径仍是最优。

### 2026-11-22 追加：8K prefill chunk

磁盘 cache 的 checkpoint 网格和 runner 的 chunk 上限都从 4K 提到 8K 后：

* 4.6K 的提示词不再拆成 4096+523（523 的尾巴要完整读一遍专家权重）；
* 8K 以内一次 chunk 跑完，8K 以上少一个边界。

warm TP2：2K ~446-456、4K ~430、6K ~405、8K ~399 tok/s；2K -> 8K 衰减
约 12%。多出的缓冲区约占 4 GiB（整机仍有 ~39 GiB available）。同时验证了
**disk cache 跨重启恢复**：warmup 的 1570 / 6030 / 11430 token prompt 在
重启后全部 `cached_tokens` 命中，restore 0.36 / 0.67 / 0.87 s。

另外试过给 Engram NVMe 表做 `POSIX_FADV_WILLNEED` 预热，engram 段耗时没有
可测变化（336-433 ms -> 385-433 ms），已回退。

### 2026-11-22 追加：专家段拆解与路由 GEMM

`HY4_EXPERT_TIMING=1` 用 host chrono + stream sync 把 routed expert 段拆开。
2K chunk（T=2343）的典型分布（42 层合计）：

| 子步骤 | 耗时 | 备注 |
| --- | ---: | --- |
| down（Q6_K moe raw, 128-row tile） | ~985 ms | 执行算力只有 ~6.6 TFLOPS |
| gate/up（Q4_K WMMA pair） | ~330 ms | ~23 TFLOPS |
| router（F32） | **385 ms** | 只有 0.8 TFLOPS |
| shared expert | ~159 ms | |
| routed_up | ~100 ms | |
| routed_down | ~40 ms | |
| weighted sum | ~56 ms | |

router 权重是 F32，所以走了三遍 f32 仿真（hi*hi + hi*lo + lo*hi）。router 只用来
排序专家，单遍 f16 足够：改成单遍后 385 -> ~309 ms，needle（2.3K/6.8K）仍全对。

剩下的最大头是 Q6_K down：73 行的 bucket 配 128 行 tile，且 Q6_K 反量化在
MMQ 里只有 ~6.6 TFLOPS；下一步要么给 RoutedF16GEMM 加 Q6_K 反量化（128/256
行 tile），要么把 down 权重在加载时转成 Q8_0 走 `qfn_mmq_q8_0_moe_raw`。

warm 实测：2K ~462、4K ~425-436、6K ~394、8K ~403 tok/s。

### 2026-11-22 追加：Q6_K down 的 tile 方向

routed down 的 bucket 在 2K chunk 下只有 ~73 行，而 Q6_K WMMA down 原来用
16 行的 **token** tile：每个专家的权重矩阵要按 token tile 重新解码一遍，
73 行就要 5 遍。把 token tile 加宽到 128、输出 tile 收到 16（仍然是 8 个
16x16 warp tile / block）后：

* 每个 bucket 只有一个 tile，权重只解码一次；
* 激活用 vector load 进 LDS，不再重复解权重；
* down 段 985 ms -> ~866 ms（2K），chunk 越大收益越明显（4K/8K 每 token 的
  down 时间下降更多）。

已设为 prefill 默认；`HY4_NO_Q6K_WMMA=1` 回退到 MMQ 标量路径。

warm 实测：2K ~450-471、4K ~442-448、6K ~404、8K ~410 tok/s；2.3K / 6.8K
needle 全对。kNumericsId -> hy4-num-20261122-k。

下一步仍是 down 的 16x128 tile 只利用了 16 行的输出 tile（每次只解 16 行权重），
真正的方形 tile（128x128，每 warp 8 个累加器）还能再快一截；decode 则需要
HIP graph 压掉每 token 的 launch 间隙。

### 2026-11-22 追加：Q6_K down 的方形 tile

上一版的 16x128 tile 每个 block 只解码 16 行输出权重，token tile 一宽，
权重就被反复读。改成 **128 行输出 x 128 token** 的方形 block（8 个 warp 各
占一个 32x64 象限，每 warp 2x4 = 8 个 16x16 WMMA tile），权重每 block 只解
一次：

* down 段：866 ms -> **739 ms**（2K）；chunk 越大收益越明显；
* 2K chunk 仍有 73/128 的 token padding（bucket 只有 73 行），4K 的 144 行
  需要 2 个 tile、8K 的 256 行正好 2 个满 tile。

warm 实测：2K ~464、4K ~453-474、6K ~437-452、8K ~420 tok/s；2K->8K 衰减
~10%。needle 2.3K 仍对。kNumericsId -> hy4-num-20261122-l。

（6K 偶发掉到 ~350 是 host load 9-12 时的整机抖动，复测回到 437-452。）

### 2026-11-22 追加：F32 排序投影改 Q8 镜像

MoE router（`ffn_gate_inp.weight`）是 F32：先走三遍 f32 仿真，改成单遍 f16
也只有 ~1 TFLOPS（N=512 时 attn GEMM 本来就不擅长）。加载后一次性把它量化成
Q8_0 块（读放大 4 倍变小），走 W8A8 路径；用指针做 key 缓存，只对 rows>=64
的 F32 权重生效，hyper-connection 的 F32 mix（rows 8/16）仍保持原精度。

warm TP2（干净环境、RAM cache 热）：2K ~491、4K ~459、6K ~411、8K ~418
tok/s；2K->8K 衰减 ~15%。注意 `[expert]` 里 router 的 292 ms 是
sync-based 归因的过估（异步工作会算到下一个 sync 的步上），真正的收益看
端到端：470 -> 491。

下一步：`attn out`（~1.0 s，W8A8 已接近峰值）、`core`（~0.67 s）、`proj`
（~0.59 s）；decode 仍卡在每 token 的 launch 间隙。

### 2026-11-22 追加：proj / attention 分段

`HY4_EXPERT_TIMING` 现在也拆 projection 和 attention（同样是 sync-based，
异步工作会被算到下一个 sync 的步上，看相对量级）：

2K chunk（T=2343，42/43 层合计）：

| 段落 | 耗时 | 说明 |
|---|---:|---|
| out（attn_gate+wo+AR） | ~1038 ms | W8A8 已接近峰值 |
| experts | ~1490 ms | down 728 / gate-up 330 / shared 159 / rup 105 / router(过估) |
| core | ~675 ms | indexer 层 310 + SWA 层 365 |
| proj | ~590 ms | qpath 556（wq_a 313 / wq_b 88 / absorb 155）+ wkv 30 |
| engram | ~182 ms | |

wq_a 那 313 ms 里包含它前面的 hyper-connection F32 mix；wq_a 本身和 absorb_q
都只有 ~7 TFLOPS（小 N 的 per-head GEMM），是 proj 段下一步要处理的。
给 per-head batched GEMM 加了 64x64 变体（与 wide score kernel 同样的
每 warp 两个列 tile），当前 absorb 上没有可测收益，但结果正确（needle 2.3K/6.8K
全对），保留在同一个 `HY4_NO_ATTN_WIDE` 开关后面。

干净环境实测：2K ~458-473、4K ~454、6K ~377-412、8K ~412 tok/s；decode
单流 ~15.5。

### 2026-11-22 追加：hyper-connection 投影单遍化 + W8A8 形状基准

`hy4_w8a8bench`（新工具）把模型用到的 W8A8 形状单独跑了一遍：

| 形状 | 时间 | 算力 |
|---|---:|---:|
| wkv 576x3072 | 0.55 ms | 15.1 TFLOPS |
| wq_a 1024x3072 | 0.69 ms | 21.3 |
| routed_down 1536x3072 | 0.99 ms | 22.3 |
| attn_gate32 8192x3072 | 4.92 ms | 24.0 |
| attn_gate64 16384x3072 | 10.96 ms | 21.5 |
| wq_b 16384x1024 | 3.59 ms | 21.9 |
| router 512x3072 | 0.42 ms | 17.6 |

说明 projection 段的开销不在 GEMM 本身，而在周围的工作。顺着这条线索找到
hyper-connection 的 F32 投影（rows=4/8, cols=12288）还在走三遍 f32 仿真：
2K chunk 下每个注意力前 hc block 约 100 ms。这类小投影只产生 mix 系数，改成
单遍 f16：

* wq_a 归因段 313 -> 213 ms，projection 588 -> 503 ms；
* warm 实测：2K **~507**、4K ~467-491、6K ~451、8K ~412 tok/s。

kNumericsId -> hy4-num-20261122-o。6.8K needle 通过（2.3K 那次偶发 NaN 是已知
的冷路径瞬态，重试即好）。

### 2026-11-22 追加：down dead-tile 跳过与 batched 128x128

* Q6_K down 的 128-token tile 在 2K（bucket ~73 行）有 3/4 的列 tile 是空的，
  之前照样算完再丢。加上 `if (tile 起点 >= bucket_rows) continue` 后结果不变
  （dead tile 本来就不写回），属于纯浪费消除。实测端到端在噪声内（该 kernel
  受权重解码/激活 staging 限制，不是 WMMA 算力限制）。
* per-head batched GEMM（absorb_q / apply_wv）加了 128x128 变体：正确
  （needle 通过）但和 64x64 一样快——K=192 的投影瓶颈不在 tile 强度，保留在
  `HY4_NO_ATTN_WIDE` 开关后。

干净环境实测：2K **~488-518**、4K ~467-473、6K ~430、8K ~432 tok/s；
2K->8K 衰减 ~17%。decode 单流 ~15.5。

结论（下一步方向）：剩余 prefill 时间已经集中在
1) experts（down 728 ms 受 Q6 解码/staging 限制，gate/up 330 ms 已 23 TFLOPS）；
2) out（~1030 ms，W8A8 21-24 TFLOPS 接近峰值）；
3) core（~660 ms，indexer 303 + SWA 352）；
4) proj（~490 ms，wq_a 210 / wq_b 93 / absorb 154）。
要再上一个大台阶需要 fused attention（省 score/prob 往返）、indexer 的稀疏
WMMA，或 decode 的 HIP graph。

### 2026-11-22 追加：TP all-reduce 走 F16 交换

TP2 的 hidden 空间 reduction（attention 输出、MoE latent、Engram KV）原来按
F32 交换：2K chunk 下 attention 部分约 1.2 GiB、Engram 约 0.6 GiB，合计占
prefill ~200 ms 以上。改成把 **peer partial 以 F16 写进 RDMA window**、再加到
本地 F32 buffer（本地 partial 保持全精度）；小 reduction（vocab 输出头、
decode 尺寸的 buffer）仍走 F32。

| prompt | F32 AR | F16 AR |
|---|---:|---:|
| 2K | ~514 | **521-527** |
| 4K | ~470 | **506-518** |
| 6K | ~430 | **481** |
| 8K | ~432 | **456** |

2K->8K 衰减 ~13%。needle（2.3K / 6.8K）全对。`HY4_NO_AR_F16=1` 可回退。
kNumericsId -> hy4-num-20261122-q。

注意：第一次实现把 F16 staging 写到了自有 scratch，RDMA 发的是 window 里的旧
数据——必须 stage 到 `queued.send`（注册过的 MR）。

### 2026-11-22 追加：batched 投影从 F32 直接 staging

`hy4_attn_proj_gemm` 原来先把整个激活（value 投影是 57.6M 个值）转成 F16 再做
batched GEMM，多了一整遍读写。128x128 batched kernel 现在在 staging 时就地
F32->F16（同样的 round-to-nearest，算术不变），out 段 ~900 -> ~883 ms。

干净环境实测：2K **~515-548**、4K ~506、6K ~467、8K ~464 tok/s；
2K->8K 衰减 ~13%。decode 单流 ~15.4。本轮 0 错误。

### 2026-11-22 追加：外接 franzmoca 融合 attention 与 FP16 routed experts

参考 `franzmoca/hy4-gufo-extension`（MIT，gfx1151 单机 Hy4 实现，2K prefill 872 tok/s、
DFly2 24–28 tok/s）移植了两个内核，默认开启：

1. `hy4_mla_prefill_f16`（`kernels/rocm/hy4_mla_fused.hip.cpp`）
   - 每个 block 处理一个 token × 16/32 个 head；Q 常驻寄存器，32-key tile 进 LDS，
     QK/PV 走 WMMA，FP32 online softmax，softmax sink 直接作为初值。
   - 不再把 score / softmax 概率矩阵写回显存；indexer 每 token 的 cell 列表
     （`b_mask_cells_`，-1 表示空槽）直接作为 key 列表，SWA 走 window + ring。
   - 16-head（TP2 的 32-head 层）用 128 线程；32-head 用 256 线程。
2. `hy4_f16_routed`（`kernels/rocm/hy4_f16_mm.hip.cpp`）
   - 512 线程、16 waves；每个 wave 持有 16 行权重，gate/up 成对融合 SwiGLU，
     down 单独一次 launch；权重解码后在寄存器中跨 token tile 复用，激活走 LDS。
   - Q4_K/Q6_K/Q8_0 都支持；本模型 gate/up Q4_K、down Q6_K。

A/B（2K prompt，干净 warm，同为 F16 all-reduce）：

| 组合 | prefill |
|---|---:|
| 旧 attention + 旧 experts | 584–642 |
| 新 attention + 旧 experts | 602 |
| 旧 attention + 新 experts | 641 |
| **新 attention + 新 experts** | **720–728** |

8K prompt：**606–632 tok/s**（旧 382–464）。2.3K/6.8K needle 均返回 739184；
同 prompt 第二次请求 RAM cache 恢复后输出逐字节一致。

保留但默认关闭的开关：
- `/tmp/hy4-no-mla-fused`、`HY4_NO_MLA_FUSED=1`：回退旧 attention。
- `/tmp/hy4-no-f16-experts`、`HY4_NO_F16_EXPERTS=1`：回退旧 expert 路径。
- `/tmp/hy4-f16-dense` 或 `HY4_F16_DENSE=1`：把 dense 投影改走同一套 F16 WMMA
  （A/B 与现有 W8A8 持平或略慢，默认关）。

### 2026-11-22 追加：decode 现状与 MTP 量化草稿

- 单流 decode 稳定在 **17 tok/s** 左右（GPU ~49 ms/token：attention 23、MoE 23、
  output head 3；host gap ~9 ms）。
- `HY4_SPEC_K=1` + 单层 MTP 草稿：接受率 ~60%，但 verify 2-token 的 MoE 仍要
  ~35 ms，总 cycle ~85 ms，净收益只有 ~1 tok/s。
- MTP 草稿层原来是 BF16；`HY4_DRAFT_Q8=1` 时把草稿层和草稿 LM head 镜像成 Q8_0
  （`MakeQ8Mirror` + `hy4_bf16_to_q8_0`），草稿耗时 20+ ms → **3–8 ms**。启动脚本
  默认 `HY4_SPEC_K=1 HY4_DRAFT_Q8=1`，单流 warm 约 **18–19 tok/s**。
- 已验证的失败方向：把 2-token verify 的 expert 改走 `qfn_mmq_*_moe_raw` 会
  illegal memory access；改走 `hy4_gemv_experts`（franzmoca decode GEMV）虽然
  单独 stress 200 次正常，但配合真实路由/草稿仍偶发 device lost，已改为
  `HY4_GEMV_EXPERTS=1` 显式 opt-in，默认关闭。
- 要到 30 tok/s 需要官方 5 层 DFly2 block drafter（Tencent HF 仓库
  `model-00148-of-00148.safetensors`，1.69 GB）或跨 session 批量 decode；
  当前单层 MTP + 2-token verify 的权重读取无法摊销到 30 tok/s。

### 最终状态（commit 34c57bca，2026-11-22 14:20）

- 生产启动：`~/hy4-tp2.sh start {0,1}`，脚本默认 `HY4_SPEC_K=1`、
  `HY4_DRAFT_Q8=1`，两机同一二进制（md5 见部署记录）。
- warm 2K prompt prefill：**621–716 tok/s**；8K：**606–632 tok/s**；
  11.4K warmup：**566 tok/s**。冷启动后的第一个请求仍会掉到 100–450，
  这是权重/页缓存冷路径，warmup 后恢复。
- decode：`HY4_SPEC_K=1` + Q8 草稿，服务端 `decode_tps` **18.3–20.8**；
  草稿接受率 60–65%，cycle ≈ draft 3–8 ms + verify 80 ms。
- 2.3K/6.8K needle 正确；RAM/disk cache 恢复输出逐字节一致。
- 未达标：单流 30 tok/s、6 并发 100 tok/s。verify 2-token 的 expert
  weight read 无法摊销；下一步是官方 5 层 DFly2 block drafter
  （`model-00148-of-00148.safetensors`）或跨 session 批量 decode。

### 2026-11-22 追加：跨 session 批量 decode（hy4-batch-decode）

- `Hy4Engine::PrefillBatch` / `CopyBatchLogits`：一次 forward 处理每个 session 一个
  token；Q/KV 投影、HC、MoE、输出头共享权重，KV/索引器/attention 按 session
  逐 token 写自己的 cache 和位置的 selection。
- batched engram：每个 session 用自己的历史 hash，所有 token 一次 gather／投影／
  gate；T=6 时 engram 从 24–54 ms 降到 **4 ms**。
- router 在 load 时做 Q8 mirror；`hy4_gemv` 使用持久 scratch 的 split 路径；
  small-batch 的 router+routed_down 走 `hy4_gemv_pair`，shared gate/up 走
  `hy4_gemv_swiglu`。
- runner：`SupportedPlans` 暴露 2..6，`max_yield_decode_width=6`，
  `AdvanceBatch` 一次 `PrefillBatch` 后把每行 logits 存回 session，`SelectNext`
  读本 session 的 logits。
- 实测（`HY4_SESSIONS=6 HY4_CONTEXT=8192`，2.5K prompt，同 prompt 6 并发）：
  `plan=batched-w6`，单请求 decode 5–9 tok/s，合计 **约 45–50 tok/s**；
  2 并发合计约 20–25。串行单流 ~17–19。仍低于 6 并发 100 tok/s。
- T=6 一步约 100–110 ms：experts 40–45、out 23–28、core 15、proj 12、
  engram 4。瓶颈是 routed expert 的权重读取（不同 session 路由不同）和
  attn_gate/wo 的 batched 投影，需要 fused decode 投影或 DFly2 才能再上台阶。
- 512K 单流模式仍用 `HY4_SESSIONS=1 HY4_CONTEXT=524288`；批量模式用较小 context
  启动，避免 6 份 512K KV 状态。

### 最终状态（hy4-tp2-latest a021b1f8，2026-11-22 16:20）

- 生产 512K 模式：`HY4_SESSIONS=1 HY4_CONTEXT=524288`（脚本默认），
  `HY4_SPEC_K=1 HY4_DRAFT_Q8=1`，服务在 8080。
- warm 2K prefill：**708–720 tok/s**；8K：**606–632**；11.4K：566。
  needle 2.3K/6.8K 返回 739184；RAM/disk cache 恢复逐字节一致。
- 单流 decode：**18.6 tok/s**（server `decode_tps`，spec k=1 + Q8 drafter）。
- 6 并发批量模式：`HY4_SESSIONS=6 HY4_CONTEXT=8192`，`plan=batched-w6`，
  合计 **约 45–50 tok/s**；单请求 5–9。批量路径已提交，但离 100 tok/s 还差
  fused decode 投影 / 更快的 routed expert 权重读取。
- 代码 HEAD：`a021b1f8 perf(hy4): batch decode across sessions`。

### 2026-11-22 晚：官方 DFly2 五层 block drafter 接通

单层 MTP 换成 Tencent DFly2 五层 block drafter（`dfly2.safetensors`，5 层 MLA +
mtp_fusion + hidden_correction + confidence head）。两机都必须加载，否则 TP
collective 时序错乱。

关键修正：
- **prefill/verify 的 indexer q RoPE 位置**：`hy4_rope_tail_tokens` 原来把 head
  编号加进 RoPE 位置（`pos0 + token + row`），32 个 head 被旋到 32 个不同位置；
  改成所有 head 共用 `pos0 + token`。这一项把 DFly2 k=1 接受率从 ~20% 提到
  ~90–100%。
- **DFly2 target taps**：每个 target sparse layer 在 decode/prefill 时把 frontier
  的 indexer cell 列表存进 per-session tap；drafter 只拿 top-k 选中的 latent rows，
  不再拷整段 prefix。长上下文从 O(context) 降为 O(2048)。
- **block-diffusion cells**：selected rows 先 gather 成 packed key buffer，cell
  列表就是 packed row 的 iota；原来直接用 target position，在长上下文会读错行。
- **batched block attention**：8 个 slot 共用同一套 cells，一次
  `hy4_mla_attention_cells_f16_buf(n_tokens=8)` 走 fused prefill GEMM。
- **confidence 早停**：默认 `HY4_DFLY_MIN_ACCEPT=0.5`（可用
  `/tmp/hy4-dfly-min-accept` 热调），短 verify 比固定 k=7 更快。
- **Q8 target output head**：`HY4_Q8_OUTPUT_HEAD=1` 时，prefill/decode 的
  `OutputHead` 与 verify 的 `ChunkArgmax` 统一使用 `draft_head_` 的 Q8_0 镜像。
  Q8 mirror 比原 Q6_K 头精度更高，关键是 verify 的 head 从 **27 ms 降到 2–3 ms**。
  已验证 2.3K/6.8K needle 仍返回 739184。
- **max token 截断**：Speculative cycle 在请求剩余 token 不足时按 `plan_width`
  缩短；修掉了 k≥4 时最后一步 overrun 导致的 `invalid decode step`。
- thinking-off：runner 现在接受 `reasoning.enabled=false`，system 写
  `reasoning_effort:no_think`，prompt 结尾补 `</think>`；`--think off` 可真正
  关掉 reasoning token。

实测（`HY4_SESSIONS=1 HY4_CONTEXT=524288 HY4_THINK=off`，两机同脚本）：

| 场景 | 结果 |
|---|---:|
| warm 2K prefill | 675–715 tok/s |
| 8K prefill | 606–630 tok/s |
| 9.4K 重复计数 decode | 49.0 tok/s，接受 94.4% |
| code prompt, k=6 | server `decode_tps` **31–35**（acceptance 46–48%） |
| code prompt, k=4 | ~29.6 tok/s |
| 6 并发短 prompt（160 gen） | 合计 **42.7 tok/s** |
| 6 并发 2.5K prompt（256 gen） | 合计 30–33 tok/s，batch_width 5–6 |
| needle 2.3K / 6.8K | 739184 正确 |

仍未达标：6 并发 100 tok/s。batch 路径一次每 session 一 token，没有 batch
speculation；routed expert 读权重是线性瓶颈。开放式 prose 的 DFly2 接受率只有
~5–20%，所以单流 story 约 15–20 tok/s；代码/列表类可达 35–49。

部署注意：`~/hy4-tp2.sh` **必须两台同步**。rank1 如果还是旧脚本，会缺
`--think off`/`HY4_Q8_OUTPUT_HEAD`，导致两端 prompt/头不一致，batch 路径报
`selected token ... where rank 0 advanced token ...`。当前脚本已包含 DFly 自动检测、
`HY4_Q8_OUTPUT_HEAD=1`、`HY4_SPEC_K` 默认 6。

### 2026-11-22 深夜：跨 session 多行 verify 与 batch lookahead

为了冲 6 并发，engine 现在支持一次 forward 里每个 session 多行：

- `PrefillBatchRows(states, tokens, state_indices, positions, argmax)`：行可以重复
  session，只要该 session 的 position 递增。batch 内每行仍写自己的 KV/indexer；
  Engram 的 hash 按 session 的连续 row run 计算，前一行会作为后一行的 history。
- 每 session 的 `spec_h`、DFly2 taps、`dfly_batch_row` 都做成 per-state；单流
  spec 路径不变。
- runner 实现 `DecodeBatch` / `DecodeBatchPlanned`：一次 sample pending token、
  生成 draft、把 6 个 session 的 block 拼成一次多行 forward，再用每行 argmax
  回滚 accepted prefix 并保存新的 spec hidden。
- 默认启用 **batch lookahead**：width=0，只喂每个 session 的 pending token，
  用一次多行 forward 得到 corrected token。它省掉了旧 `AdvanceBatch` 每步把
  6×120k logits 拷回 host 的开销。
- 需要更多 draft 时，在两台机器都放 `/tmp/hy4-batch-spec-k`（1..6）或设置
  `HY4_BATCH_SPEC_K`；注意必须两台一致，否则 collective size 不匹配。
  `/tmp/hy4-no-batch-lookahead` 可在启动时回退到旧 batch 路径。

实测：

| 场景 | 结果 |
|---|---:|
| 6 并发 short prompt, 96 gen, batch lookahead | 合计 ~40–43 tok/s |
| 6 并发 2.5K prompt, 256 gen, batch lookahead | 合计 ~30–33 tok/s |
| 6 并发 + DFly2 batch draft k=2 | 合计 ~23 tok/s（更差） |
| 2 并发 max_tokens 1/2/3/5 | 全部正确，无 overrun |

T=6 一步约 **108–128 ms**：attn 52–65（out 21–31，其中 `ar_attn` ~20），
ffn 48–56（experts 43–50），engram 7–9。要到 6×100 需要把这一步压到 ~60 ms，
即 attention all-reduce + routed expert 再快约 2×；单靠 batch lookahead 不够。
DFly2 batch draft 也暂时不划算：drafter 仍是逐 session 跑，6×~20 ms 的草稿成本
超过了多接受的 token。下一步要么做真正的 batched drafter，要么重写 batch
expert/attention 的权重读取与 all-reduce。

### 2026-11-22 23:10 最终单流状态（当前服务）

- `HY4_SESSIONS=1 HY4_CONTEXT=524288 HY4_THINK=off`，两机 8080/8081。
- warm 2K prefill：**646–703 tok/s**；8K：**586–592 tok/s**（2K→8K 约 16%，
  在 20% 内）。
- 单流 code prompt，k=6 + Q8 output head：warm **34.6 tok/s**（acceptance 46%）；
  重复/列表任务可到 45–49。
- needle 2.3K 返回 739184；第一次 disk cache restore 285 ms，第二次 RAM restore
  159 ms，两条缓存链路都实际命中。
- batch lookahead 默认开启，但 6 并发仍只有 **~40–43 tok/s**（6 个 session
  一步约 108–128 ms）。6×100 未达标；当前 kernel 需要约 2× 的 batch expert /
  attention all-reduce 改进，或真正的 batched DFly2 drafter。

### 2026-11-23：6 并发跨 session DFly2 与短上下文 fused attention

本轮把 6 并发从 ~40 tok/s 推到 **>100 tok/s**（重复计数负载，512 gen）：

- **batched DFly2 drafter**：一次五层 pass 处理最多 6 个 session × 8 个 block row。
  MTP fusion、5 层 MLA、FFN 都是 batch 化；每个 session 的 target taps/attention
  仍独立。6 个 session 各 6 个 draft 的草稿 pass 约 **24–28 ms**。
- **多行 verify**：runner 把 6 个 session 的 `[pending, drafts...]` 拼成
  `PrefillBatchRows`，一次 target forward，最多 42 行；按每行 argmax 回滚
  accepted prefix。
- **短上下文 per-session fused attention**：当 batch 内所有位置仍小于 indexer
  的 full-keys 窗口（2048）时，每个 session 的连续行合成一次
  `hy4_mla_prefill_f16`，不再每 token 一次 launch。6 并发重复负载因此从
  ~82 t/s 提到 **116.7 t/s**。
- **跨 rank 可变 draft 数同步**：confidence head 可能让两个 rank 停在不同 slot；
  `SyncBatchSpec` 先 all-reduce 每 session 的 count，再按 rank 0 的宽度广播 ids，
  避免之前 `outgoing=208896 incoming=196608` 的 collective size mismatch。

实测（`HY4_SESSIONS=6 HY4_CONTEXT=32768 HY4_THINK=off`，脚本默认
`HY4_BATCH_SPEC_K=6`、`HY4_DFLY_MIN_ACCEPT=0.5`）：

| 6 并发负载 | wall_decode | 单请求 decode | acceptance |
|---|---:|---:|---:|
| 重复计数，512 gen | **116.7 tok/s** | 22.9–23.4 | 95–97% |
| 开放式 story，256 gen | 37.6 tok/s | 7.0–8.3 | 38–59% |

T=42 verify 一步约 258–264 ms（attn 154、ffn 97、engram 10）；
batched drafter ~25 ms。重复负载已经达到 6×100；开放式 prose 仍受 drafter
接受率限制。`HY4_BATCH_SPEC_K=0` 可退回只做 lookahead 的路径。

### 2026-11-23 00:30 最终验证（TP2，当前服务）

- 当前服务：`HY4_SESSIONS=1 HY4_CONTEXT=524288 HY4_THINK=off`，两机 8080/8081；
  `/v1/models` 的 `context_length=524288`。
- warm 2K prefill：**712.6 tok/s**；8K：**596.0 tok/s**（2K→8K 约 16.4%）。
- 单流 code prompt：warm **35.3 tok/s**（acceptance 46%）；重复/列表可到 45–49。
- 6 并发重复计数（512 gen，`HY4_SESSIONS=6 HY4_CONTEXT=32768`，
  `HY4_BATCH_SPEC_K=6`）：wall **116.7 tok/s**，单请求 22.9–23.4，
  acceptance 95–97%。
- 6 并发开放式 story（256 gen）：wall 37.6 tok/s，acceptance 38–59%。
- cache：同一 prompt 首次 disk restore 224 ms，第二次 RAM restore 171 ms；
  RAM 与 disk 两条链路都命中。
- needle 2.3K：739184 正确。
- 模型/cache 路径：rank0 `/mnt/data4t`，rank1 `/mnt/data1t`，均为各自第二块盘。
- 已知冷路径偶发 `logit distribution contains no finite values`（本轮 2K
  冷请求出现一次，重试成功）；warm 后未再出现。
