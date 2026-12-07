# Hy4-Flash TP2+SP2+XDNA2 异构架构调优与算子工程全记录（`v0.4.0` · `b64-step15`）

[English](OPTIMIZATION.md) · **简体中文** · [算子优化与内核工程全景指南](OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) · [返回中文首页](../../README.zh-CN.md)

本文档完整沉淀 **`v0.4.0`（`b64-step15-lossless`）**（覆盖 Step 1–Step 15）在双台 **AMD Strix Halo**（`Ryzen AI MAX+ 395`, `gfx1151` GPU + `RyzenAI-npu5` XDNA2 NPU, ROCm 7.2.4, `usb4_rdma0`）上的功耗墙定量分析、TP2+SP2+XDNA2 异构预填流水线、Top-2 DFly2 树投机与 100% 无损并发解码全栈优化。

---

## 1. 硬件功耗墙与物理屋脊线（Roofline）定量复盘

在 `4,096` token 持续冷 Prefill 期间通过 `rocm-smi` 实时采样物理指标，确定了单块耗时的物理下限：

1. **Strix Halo `120 W` APU 封装功耗墙（实测持续 `118.03 W`）**：
   - 短脉冲微基准（`< 50 ms`）下 GPU Boost 至 **`2,900 MHz`**（理论峰值 `52.7 TFLOP/s` FP16 WMMA）。
   - `16K`–`128K` 持续冷 Prefill 期间，Socket 功耗顶满 **`118.03 W`**，硬件 SMU 将持续 `sclk` 钳制在 **`2,181 MHz`**，对应单 rank 可持续 100% Matrix Core 峰值上限为 **`35.73 TFLOP/s`**（RDNA 3.5 上 `v_wmma_i32_16x16x16_iu8` 与 `v_wmma_f32_16x16x16_f16` 同为 32 cycle/指令）。
2. **单块 `T = 4,096` 每 Rank 不可约计算量（合计 `58.1 TFLOP`）**：
   - `attn.proj`（`wq_a`, `wkv_a`, `wq_b`, `absorb_q`, `indexer prep`）：`4.59 TFLOP`
   - `attn.core`（`30` 层 SWA `window=512` + `12` 层 Sparse MLA/Indexer `top_k=2048`）：`7.88 TFLOP`
   - `attn.out`（头分片 `wv_b` + `attn_gate` + 列分片 `wo`）：`16.10 TFLOP`
   - `ffn`（`40` 层 TP2 专家分片 + `router/shared/routed_down/up` + `blk.0` `13,824` 维 Dense FFN）：纯数学 `23.40 TFLOP` + 512 专家稀疏路由 `128/160`-slot WMMA 对齐填充 `~5.6 TFLOP` = **`29.0 TFLOP`**
   - `engram`：`0.50 TFLOP`
   - **100% 理想 Matrix Core 零开销极限（VALU=0 / VMEM=0 / RDMA=0）**：`58.1 / 35.73 = 1,626 ms / 4,096 tok`（`2,519 tok/s`）。
   - **计入 RDNA 3.5 `Q8_0/Q4_K/Q6_K` 在线反量化（约 `63%` 矩阵核有效占空比）与不可重叠 Engram/Indexer/RDMA 尾开销（`~300 ms`）后的现实物理极限**：**`~2,850–2,950 ms / 4,096 tok`（`~1,390–1,435 tok/s`）**。
   - `b56-step7` 实测单块 **`2,858.7–2,980.6 ms`**（`16K` 端到端 `1,385 tok/s`），已触及 `118 W` 物理屋脊线极限的 **~97%**；并在 `128K` 长上下文实现同启动 **`2.03×` 性能翻倍（`218.49 s -> 107.84 s`）**。

---

## 2. Step 7：TP2 序列并行（SP2）流水线与 `-O3 -g0` HIP 编译

### 2.1 编译与块宽调度修复
1. **HIP 内核目标级 `-O3 -g0` 编译**：
   - 在 `src/models/hy4_flash/CMakeLists.txt`、`src/models/hy4_flash/extension.cmake` 与 `src/families/qwen/kernels/CMakeLists.txt` 为 HIP 设备库显式注入 `-O3 -g0 -U_FORTIFY_SOURCE`（不启用 `-ffast-math`），消除 `RelWithDebInfo` 的 `-O2 -g` 调试符号对寄存器重排与循环展开的抑制，同时保持 bit-exact IEEE 舍入契约。
2. **独占长请求全宽 `T = 4,096` 调度（`src/sched/policy.cpp`）**：
   - 修复 `Policy::Next` 在无活跃解码器与短队列等待时仍把预填强切成 `T = 1,024`（导致每 `4,096` token 将 `~45 GiB/rank` 权重重复流式读取 4 次）的问题；保留 `/tmp/hy4-no-step7` 与 `/tmp/hy4-prefill-slice` 实时在线切换开关。

### 2.2 SP2 序列切半与单在途 RDMA 通信隐藏（`src/models/hy4_flash/engine.cpp`）
将每个 `T = 4,096` 块按序列均分给 **Rank 0（`[0..2047]`）** 与 **Rank 1（`[2048..4095]`）**，使全部非头分片算子（iHC 归一化/混合、`wq_a`、`q_a_norm`、`wkv_a`、KV 环存、Indexer K/V/Gate/Proj、Sparse Indexer `select_batch`、MoE Router、`routed_down`、Shared Expert、`routed_up`、Dense FFN）计算量与激活读写严格减半，并在计算窗口下重叠异步 RDMA 传输：

1. **`q_pack` 重叠**：打包本机 `own_qr_f16 + kv_f16 + idx_iv/ig/weights` 异步发送的同时，GPU 并行执行 `wq_b(own) + absorb_q(own)` 与 `indexer_attn_q_b(own) + RopeTailTokens(own)`。
2. **`q_norm` 重叠**：在 `wq_b(peer) + absorb_q(peer)` 与 SWA/MLA Attention 计算窗口内完全隐藏 `own_norm_f16 -> peer_norm_f16`（`12 MiB`）传输。
3. **单遍 `wv_b + attn_gate` + FP16 ReduceScatter + 1-Launch iHC 融合**：
   - 单遍流式执行 `hy4_apply_wv_f16_in_half` 与 `LaunchBatchedQuantGEMMAttnGateFp16InHalf`（避免 `118 W` 功耗墙下重复读取 `1.14 GB` 权重）。
   - `wo(peer)` FP16 分片交换与 `wo(own)` 重叠，收包后单核启动 `hy4_hc_step_fused_f16` 融合 FP16 peer 累加、`attn_post_norm`、iHC 状态更新及下一层 `ffn_norm` FP16 输出。
4. **跨层异步 Engram 提前排空 + 非对称 `GU160/DN128` MoE + `q_lat1` 重叠**：
   - 跨层异步 Engram 启动点前移至上一 Engram 门控结束后（`blk.1` 隐藏于 `blk.0` Dense FFN；MoE `engram_kv(bg_peer)` 隐藏于 `q_moe_in` 通信窗），单块 `engram` 由 `135.4 ms` 降至 **`79.7–84.6 ms`**。
   - MoE 专家采用 **`GU 160`（1024 线程）+ `DN 128`（512 线程双驻留）** 非对称组合，在 `q_lat1` 通信窗口内同时重叠 `routed_up(o_s0)` 与前半块 `hy4_hc_step_fused_f16(o_s0)`，使 `[ar-profile]` 中 `latent wait_ms` 从 `473.9 ms` 降至 **`205.1 ms`（`-56.7%`）**。

### 2.3 分阶段实测耗时对比（`16K` 冷 Prefill `17,904` tok）

| 阶段（折合 `4,096` tok） | 优化前 `OFF`（`4 × T=1024`） | **`b56-step7`（`T=4096`）** | 变化 |
|---|---:|---:|---:|
| `engram` | `222 ms` | **`79.7–84.6 ms`** | **`-62%`** |
| `attn.proj` | `588 ms` | **`326.8–331.8 ms`** | **`-44%`** |
| `attn.core`（SWA + Sparse MLA + Indexer） | `672 ms` | **`582.6–597.1 ms`**（`idx.prep 1.0 ms`） | **`-13%`** |
| `attn.out` | `1,356 ms` | **`725.6–730.4 ms`** | **`-46%`** |
| `ffn`（512 专家 MoE + Shared + Dense） | `2,084 ms` | **`1,214.2–1,229.5 ms`** | **`-42%`** |
| **每 `4,096` tok 合计** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`-40%`** |

---

## 3. Step 6：TP2 分片 DFly2 WMMA 草稿器与融合 `HeadArgmax`

在 Step 6 之前（`b54-step5b`），5 层稠密 DFly2 块扩散草稿器占据大量延迟（未分片每 rank 读 `828.3 MB` 权重 + 标量注意力，`6×48K` 耗时 `28.7–29.2 ms/round`），且输出头需把 `[T, 60416]` FP32 Logits 写回 DRAM 再取极大值：

1. **TP2 半分片 DFly2（`16 heads/rank`, `inter=4608/rank`，额外常驻仅 `~142 MiB/rank`）**：
   - `DflyMlaBlockKernel` / `hy4_dfly_mla_f16` 利用同块 8 个草稿 token 共享 KV 集合的结构，单 WG 并行 `8 tokens × 4 heads = 32` 行 WMMA 计算，直接流式读取 KV cache 与 block KV，彻底省去 `dfly_gather_half` 拷贝。
   - `hy4_dfly_kv_store_f16` 与 `hy4_dfly_slot_prep_batch` 消除逐槽 `hipMemcpy` 与碎片内核启动开销。
2. **零 DRAM Logits 落盘的融合 `hy4_head_argmax`（`1 <= T <= 64`）**：
   - 寄存器完成 `[16, 64]` 输出头 WMMA 后，直接片上 LDS `ds_bpermute` 归约出 Top-1 `(token_id, prob)` 写入 `tp_buf`，每轮校验省去 `23 MB` Logits DRAM 读写（`T=42..48` 从 `1.72 ms` 降至 `1.32 ms`，`T=5..6` 从回退的 `~2.50 ms` 降至 **`1.13 ms`**）。
   - 若请求需要完整 Logits（Strict `json_schema` / 语法约束 / 非贪心采样），自动走完整输出路径保证等价。
3. **Renewal-Reward 投机最优截断**：
   - Trunk 每多验证 1 行草稿会触发 ~16 个 MoE 专家 × 41 层的权重读取（约 `+5.5 ms`）。默认对低置信度尾槽截断（`batch_min_accept=0.15`、单流 `min_accept=0.34`），将 `6×48K` 稳态推进耗时从 `128.94 ms/rnd` 压至 **`102.05 ms/rnd`**。

| `6×48K` 同构建稳态对照（300 tok 回合，`HY4_THINK=off`，100% RAM 命中） | 服务端耗时/轮 | 单路中位 | 6 路聚合 | `turn_p50` |
|---|---:|---:|---:|---:|
| Step 6 关闭（Step 5b 基线，`/tmp/hy4-no-step6`） | `137.92 ms` | `20.6 tok/s` | `117.7 tok/s` | `15.1 s` |
| 仅开新算子（TP2 DFly2 + 融合 `HeadArgmax`，`/tmp/hy4-no-step6-policy`） | `128.94 ms` | `21.9 tok/s` | `126.4 tok/s` | `14.3 s` |
| **`DEFAULT ON`（`b55-step6` / `b56-step7`）** | **`102.05 ms`** | **`28.2 tok/s`** | **`155.0 tok/s`** | **`11.2 s`** |

---

## 4. `gfx1151` ELF 零溢出审计与精度守门记录

所有新增及重构核函数经 `clang-offload-bundler` + `llvm-readelf --notes` 审计，**32 个设备符号全部实现 `vsp = 0, ssp = 0`（零寄存器溢出）**，并通过 `hy4_ops_test`（`HY4_OPS_OK`）：

| 编译单元 | 核函数符号 | `vgpr` | `sgpr` | `lds (B)` | `vsp` | `ssp` | 关键设计 |
|---|---|---:|---:|---:|---:|---:|---|
| `hy4_proj_gemm.hip.cpp.o` | `absorb_q_128x512_kernel<true>` | 174 | 35 | 40960 | **0** | **0** | 单 WG 算完单头 512 列 + 非 fast-math RoPE；`67.1 MB` `b_q_` 仅读 1 次 |
| `hy4_proj_gemm.hip.cpp.o` | `proj_batched_256x256_grid_kernel` | 156–166 | 35–36 | 40960–65536 | **0** | **0** | `256×256` WMMA 批量头投影（用于 `wv_b` 及非 128 对齐回退） |
| `hy4_mla_fused.hip.cpp.o` | `SwaPrefill128Kernel<false\|true>` | 192 | 32 | 59136 | **0** | **0** | `n_tokens >= 512` 启用；1024 线程并发 `16 queries × 8 heads` + 软件预取 |
| `hy4_mla_fused.hip.cpp.o` | `MlaPrefillFastKernel<false\|true>` | 167 | 26 | 10240 | **0** | **0** | `32` waves/WGP 满驻留，寄存器直装稀疏 KV |
| `hy4_dense.hip.cpp.o` | `moe_wsum_16x1536_fast_kernel` | 69–77 | 22 | 0 | **0** | **0** | `uint4` 向量化读写消除 64 位取模 |
| `hy4_dense.hip.cpp.o` | `hc_step_fused_1024_kernel` | 13–19 | 22–52 | 1028–1316 | **0** | **0** | 单核融合 Post-RMSNorm + FP16 Peer RS + iHC 更新 + 下层 `ffn_norm` |
| `hy4_f16_mm.hip.cpp.o` | `routed_f16_160_512_kernel<Q4K,1,1>` | 186 | 38 | 46720 | **0** | **0** | 160-slot 1024 线程融合 `Q4_K` Gate+Up + SwiGLU |
| `hy4_f16_mm.hip.cpp.o` | `head_argmax_quant_wmma_kernel<Q8,1..3>` | 120–248 | 35 | 4608–13824 | **0** | **0** | 片上 LDS `ds_bpermute` 归约，零 Logits DRAM 落盘 |
| `hy4_mla_fused.hip.cpp.o` | `DflyMlaBlockKernel<true\|false>` | 177–178 | 28–38 | 37056 | **0** | **0** | DFly2 块扩散 WMMA 注意力直读 KV |

> **精度边界复盘**：
> 1. 保持 `kEngSliceRows = 384` 与整块 `dense_down`，锁住 1-ULP 舍入一致，保障 4350-token 贪心哈希 **`sha256=6f6094b2c58153a6`** 零偏移。
> 2. 将 `SwaPrefill128/64` 严格限定于 `n_tokens >= 512`，消除 `BMP/GIF`（`T=105`）与无缓存工具调用（`T=265`）边界漂移，使 [`verify-harness.py`](../../benchmarks/verify-harness.py) 稳定通过 **`49/49 PASS`**。

---

## 5. Step 11–12（`b60..b61`）：88 算子 XDNA2 NPU 异构预填突破纯 GPU 功耗墙

在持续冷预填顶满 **`118 W` APU 功耗墙** 的前提下，通过启用 Strix Halo 片上 **50-TOPS XDNA2 NPU**（`RyzenAI-npu5`，`bfpgemm` 块浮点算子）提供与 GPU 时钟钳制正交的额外矩阵算力：

1. **Tier-0 `2.00 GiB` 多算子 NPU 权重池（`src/models/hy4_flash/npu_offload.cpp`）**：
   - 每机一次性常驻 **88 个 `Q8_0` 算子**（42 层 `attn_gate` + 4 层 `engram_kv` `[blk.01, 11, 21, 31]` + 42 层 `wo` = `2,045.25 MiB` <= `2 GiB` 硬件上限）。
   - 采用 WB 缓存 `hipHostMallocCoherent` + 4 线程并行拷贝（`>= 2 MiB`），规避双 IOMMU 页表并发映射硬件异常（`try_zerocopy = false`）并消除 WC 非缓存主机读瓶颈。
2. **SP2 异构协同与输入空间 Engram Reduce-Scatter**：
   - 将 `T >= 1536` SWA 注意力切为两半，使对端 `attn_gate` 在 XDNA2 Slot 1 与 GPU SWA + `wv_b` 完全并行；
   - 对归一化后的 `[T, 1536]` Engram 输入做单次 FP16 Reduce-Scatter（跨机流量从 `251.7 MiB` 压至 **`25.2 MiB`**，压缩 `10×`），再异步将 `[15360, 1536]` `engram_kv` 卸载至 XDNA2；
   - 配合 2-WG/WGP `routed_f16_160_dn_2wg_kernel<Q6K>`（`168 VGPR, 0/0 spill`）与 `<128,128,4,4>` Q8_0 预填核，`16K` 冷预填跃升至 **`1,458.3 tok/s`**（`12.61 s`），`48K` 跃升至 **`1,451.5 tok/s`**（`37.79 s`）。

---

## 6. Step 8–10 & 13（`b57..b62`）：Top-2 树投机与 3-WG/WGP 无损并发解码

1. **3-WG/WGP（`48` waves/WGP）`routed_f16_small512_kernel` 扩展至 `2 <= T <= 64`**：
   - 半精度尾写回共享内存减半至 **`8,512 B`**、开启 `Q6_K` 超块软件预取，寄存器控制在 **`98–124 VGPR`**（`0/0` spill），驻留波数提升 `3×`，单轮 `6×48K`（`T=20..23`）MoE 耗时直降 `-10.7 ms`。
2. **DFly2 层间四合一融合与批量草稿单往返免二次同步**：
   - `hy4_dfly_residual_norm_f16`（`30–32 VGPR, 0/0 spill`）单核融合 10 处跨机归约、残差与下层 FP16 RMSNorm；
   - `fuse_batch_slot` 将每槽位 `hy4_head_argmax` 与置信度打包为单次 USB4 `AllReduce` + 锁页 D2H 拷贝，并通过 `out_tp_synced` 免除冗余 `SyncBatchSpec`；配合抛物线最优点 `HY4_BATCH_SPEC_K=3`，批量草稿耗时从 `18–24 ms` 压至 **`6.6–9.3 ms`**。
3. **SWA/MLA/Indexer 解码零溢出分发与 TP2 Stage 自清零**：
   - 消除 SWA `T=1..23` 旧路径寄存器溢出（`185 VGPR, 0/0 spill`），恢复多会话稀疏 MLA `n_splits=4`，单/多流全面启用 `prune_exact_reg_kernel`（`190 VGPR, 0/0 spill`），并省去每轮约 95 次 `hipMemsetAsync(arrivals, 0, 4)`。
   - **无损解码实测（`Q4_K_M` 权重 100% 未动）**：热 `4K code 64` **`57.3 tok/s`**（`sha256=6f6094b2c58153a6`），热 `1×48K code` **`47.9 tok/s`**（`agent-bench` 中位 **`60.4 tok/s`**），`6×48K conc-256` **`114.3 tok/s`**（`conc-64` **`121.4 tok/s`**，全热 6-Agent **`136.4 tok/s`**，`itl_p95 = 100 ms`）。

---

## 7. Step 14（`b63-step14-lossless`）：专用 `Q4_K` 草稿头、在线自适应 `Spec-K`、多投影融合与秒级缓存恢复

1. **专用 `Q4_K` DFly2 草稿头 + 低寄存器 `head_q4k_gemv_kernel`（`49–76 VGPR, 0/0 spill`）**：
   - 投机解码每个输出 token 均经主干 `TargetHead()`（`Q8_0` `draft_head_` **100% 零改动**）严格校验，启动期在设备侧镜像生成 `dfly_head_q4k_`（每卡仅增 `52.2 MiB`）使草稿头每次访存带宽直降 **`-47%`**（`98.5 MB -> 52.2 MB`），贪心输出分布逐位零偏移（`sha256=6f6094b2c58153a6`）。
   - `head_q4k_gemv_kernel<1..6, kTop2>` 每 Wave32 合并读取 1 行词表（`24–32 waves/CU` 高驻留）并在片上完成 Top-1 / Top-2 + 局部 Softmax 归约，配合全槽位单往返 `fuse_slot` / `fuse_batch_slot`，将 `1×48K code` 推升至 **`48.0 tok/s`**（较同轮 `Q8_0` 头 `+7.1%`）、`1×48K agent-bench` 中位推升至 **`61.3 tok/s`**（`itl_p95 = 89 ms`）。
2. **双机确定性 EMA 在线自适应批量 `Spec-K` 与 `BesideDecodersSlice = 512`**：
   - 单流解码（`PlanDecodeStep`）保留满宽 `width = 6` Top-2 树投机（低接受率散文仍达 `26.7 tok/s`）；多流并发（`PlanDecodeBatch`）按每会话整数接受率 `ema_accept_pm_` 动态选宽：`N <= 2` 取 `width = 4`（`2×48K code` 达 **`54.9 tok/s`**）、`N >= 3` 取 `width = 3`，当 `N >= 3 && max_ema < 140` 自动收敛至 `width = 0`（每 16 轮插入 1 次 `width = 2` 恢复探针），使 `6×48K story` 多流散文吞吐从 `53.2–58.9 tok/s` 跃升至 **`78.9 tok/s`（`+35–48%`，稳态 `83.7 tok/s`）**。
   - 将混合穿插预填切片 `BesideDecodersSlice` 收窄至 **`512`**（`src/sched/policy.cpp`），使 `mixed parallel 4 128 16000` 预填窗口从 `22.0 s` 压至 **`15.8 s`（`-28.2%`, `1,061.8 tok/s`）**，`32K` 预填下短请求到达 `TTFT` 从 `6.24 s` 降至 **`5.23 s`（`-16.2%`）**。
3. **3 合 1 / 2 合 1 投影融合、常驻 `EngramPrefetchPool` 与 `blk.0` W2 重叠**：
   - 按 `DenseMatmulN` 精度分界严格融合 `wq_a + wkv_a_mqa + indexer_attn_k`（`T <= 8` `hy4_gemv_triple`，`17 <= T <= 64` `hy4_f16_dense_triple`，**0-bit-diff**）及 `wq_b + indexer_attn_q_b`（`9 <= T <= 64` 80-WG Split-K=2，`0/0` spill），每步省去 54 次小算子启动。
   - 用常驻 4 线程 `EngramPrefetchPool` 替代逐轮建毁线程，并将 `blk.0` 解码异步 Engram 移至窗口 W2（注意力入队后启动，使 `il = 1` `engram_kv` RDMA 隐藏在 `blk.0` Dense FFN 内）。
4. **`entries.meta` 校验索引 + 16 线程并行恢复与 `SendHello` 精确就绪屏障（`src/cli/serve/tp_peer_store.cpp`, `tp_executor.cpp`）**：
   - 线上 `95,919` 个 `.tps` 分片（`67.11 GB`）恢复耗时从 `23–120 s` 压缩至 **`1,421 ms`**（无索引冷迁移 `4,921 ms`）；并将 Rank 1 的 `bulk_->SendHello` 移至全部资源与 `TpPeerStore` 就绪之后，`GUFO_TP_LOAD_GRACE_SECONDS` 从 `120–300 s` 降至 **`2 s`**，权重加载后总就绪等待耗时从 `143–420 s` 压至 **`5.4 s`（`-96.2%` 至 `-98.7%`）**。

---

## 8. Step 15（`b64-step15-lossless`）：窄 `K` GEMV、批量草稿单核融合、神经-符号 PLD、单遍异构混合预填与多会话缓存隔离

1. **窄 `K` 零空片 GEMV 与宽块 `160-WG` SwiGLU / `96-WG` `routed_down` Split-K=2（`hy4_gemv.hip.cpp`, `hy4_f16_mm.hip.cpp`）**：
   - 将 `split_gemv_kernel` 的 `kSlices` 按 `k <= 256 / 512 / 1024 / >1024` 精确设为 `1 / 2 / 4 / 8`（`0/0` spill，**0-bit-diff**），消除 `T <= 8` 下 40 层 `routed_down`（`k = 1024`）与 `shared_down`（`k = 512`）50–75% 的空转分片。
   - 将 `Small3Sk2Scratch::kMaxBlocks` 扩至 `160u`，单核融合 `blk.0` TP2 `ffn_gate + ffn_up`（`108` 块）并在 `T = 16..64` 为 `routed_down`（`[3072, 1024]`）开启 `96-WG` Split-K=2（`0/0` spill，**0-bit-diff**）。
2. **DFly2 批量单核特征融合（`18 -> 2` 次发射）、锁页异步 H2D 与 Rank-0 神经-符号 PLD（`hy4_layer.hip.cpp`, `engine.cpp`）**：
   - 新增 `hy4_dfly_fuse_prep_batch`（`9 VGPR, 0/0 spill`）与 `hy4_dfly_fuse_gate_batch`（`9 VGPR, 0/0 spill`），将 6 并发 `DflyDraftBatch` 的 18 次逐会话启动压缩为 2 次网格发射，配合锁页异步 H2D 使 `[dfly-batch]` `fuse` 开销直降 **`-87.5%`**（`0.48 ms -> 0.06 ms`）、`[dfly-tree]` `fuse` 降至 **`0.0 ms`**，`6×短码` 吞吐跃升 **`+42.5%`** 达 **`195.1 tok/s`**，热 `4K code` 达 **`60.0 tok/s`**。
   - 在 Rank 0 惰性维护 16K 桶增量 3-gram 索引，经 `k = 1` 既有 `AllReduce` 帧捎带广播神经-符号续写分支（零额外跨机通信），使 `1×48K agent-bench --long` 中位解码升至 **`65.3 tok/s`**（较 `b63` `+6.5%`，较 `b48` **`+84%`**）。
3. **`T = 512..1023` 单遍混合预填-解码 + XDNA2 NPU `512` 行卸载（`engine.cpp`, `npu_offload.cpp`）**：
   - 将 `min_slice_out_rows` 上调至 `1024` 并统一 FP16 `out_half_ok` / `swa_out_half` 契约，消除 `T = 516` 混合块上 3 倍 `wv_b + attn_gate + wo` 权重重读（每块省 `-4.18 GB`）与 84 次冗余 `kArAttnOut` 通信，同时将前 `512` 行预填卸载至 XDNA2 NPU，使 `mixed parallel 4 128 16000` 升至 **`1,109.6 tok/s`**（较 `b62` **`+46.0%`**），持续 35 轮混合解码吞吐提升 **`+14.2%`**。
4. **按 `State` 隔离 `restored_logits`、`ReconcileComponentState` 复位与零同步 `SelectNext`（`engine.cpp`, `cache_adapter.cpp`, `runner.cpp`）**：
   - 按会话只读保存恢复的词表分布（彻底消除 16 线程并发恢复覆盖全局 `logits_` 导致的双机分叉），在槽位复用时清空遗留 `pending_` / `logits_`，在批次草稿命中 EOS 时精确裁剪历史长度，并为 Rank 1 每步 `ChooseGreedy` 提供 `0.000 ms` 零同步返回（每步省去 6 次 `hipDeviceSynchronize() + 483 KB` D2H 拷贝）。
