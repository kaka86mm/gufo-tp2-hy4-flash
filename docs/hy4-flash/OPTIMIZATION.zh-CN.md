# Hy4-Flash TP2+SP2+XDNA2 异构架构调优与算子工程全记录（`v1.0.2` · `b103-step45`）

[English](OPTIMIZATION.md) · **简体中文** · [算子优化与内核工程全景指南](OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) · [返回中文首页](../../README.zh-CN.md)

本文档完整沉淀 **`v1.0.2`（`b103-step45`）**（覆盖 Step 1–Step 45）在双台 **AMD Strix Halo**（`Ryzen AI MAX+ 395`, `gfx1151` GPU + `RyzenAI-npu5` XDNA2 NPU, ROCm 7.2.4, `usb4_rdma0`）上的功耗墙定量分析、TP2+SP2+XDNA2 异构预填流水线、Top-2 DFly2 树投机、100% 无损采样投机解码、ViT WMMA 视觉编码与内存生命周期治理全栈优化，发布 **`Hy4.1-Flash` + `DFly2.1`** 与 **`16 × 512K`** 无损 FP16 TP2 会话池。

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

---

## 9. Step 16（`b65-step16-lossless`）：六项零溢出、0-Bit-Diff 算子升级

Step 16 是纯算子工程步：六项相互独立的改动，每一项都以 ELF 审计 `vsp = 0 / ssp = 0` 与 `hy4_ops_test` 的 `memcmp == 0` 为门禁，并且相对 `b64` 参考路径全部 **0-bit-diff**（`sha256=6f6094b2c58153a6`）。

1. **`split_gemv_kernel` 全模板普查（[`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp)）**：
   - **`144` 个模板变体**（`kType` × `kCols` × `kSwiGLU` × `kSlices`）全部复验为 **`0 SGPR spill, 0 VGPR spill`**，使 Step 15 的窄 `K` 分片裁剪在完整实例化空间内都保持零溢出，而不只是热形状。
2. **`prune_thin` Indexer 队列（[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)）**：
   - VGPR 由 **`213` 压至 `70/74`**，并以自清零到达协议消除每解码步 **`24` 次冗余 `hipMemsetAsync` 提交**。
3. **`MlaPrefillFastKernel` 寄存器直装 KV（[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)）**：
   - 由 12 层稀疏 MLA 扩展到 **全部 12 层 MLA + 30 层 SWA**，并采用 **0-bit-diff 的头维度切分**（`grid.y = 8 / 4 / 2`），保证寄存器直装不改变累加树顺序。
4. **`T = 2..64` 直接 FP16 注意力尾写回**：
   - 全部 **42 层注意力** 直接产出 `FP16` 喂入 `wv_b`，消除头分片输出投影前的 FP32→FP16 胶水核。
5. **KV 环存融合 + 单次 `BatchKvTables` 上传（[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp), [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）**：
   - `hy4_kv_store_ring_f16_multi` 合并逐层环存，单次 `BatchKvTables` 上传取代逐层拷贝，每个批步省去 **`210` 次小算子发射与 `30+` 次 H2D 拷贝**。
6. **`hy4_f16_dense_triple` 下探至 `T >= 9`**：
   - `wq_a + wkv_a_mqa + indexer_attn_k` 三合一融合由 `17..64` 扩展到 `9..16` 区间，中等批次树验证每层再省 3 次发射。

Step 16 实测：冷预填 **`1,486.9 / 1,476.3 tok/s`**（`16K` / `48K`），热 `6×48K` **`149.6 tok/s`**，热 `1×4K 256` **`63.8 tok/s`**，`48K code / story` **`48.5 / 28.4 tok/s`**。

---

## 10. Step 17（`b66-step17-cache`）：`64 KiB` 紧凑 L1 内存缓存与对端 I/O 隔离

1. **`Hy4CacheAdapter` 块粒度 `1.125 MiB -> 64 KiB`（[`cache_adapter.cpp`](../../src/models/hy4_flash/cache_adapter.cpp)）**：
   - 52K token 检查点由 **`2.93 GB` 缩至 `1.06 GB`**，从而可以把 L1 池从 `backing = state_pages` 中借出（**每 rank `15.86 GiB` 可用**），并让 `CopyPrivateOut/In` 直接使用页无关的 `hipMemcpyDefault`。
2. **`ComponentTextCache` 在途合并（[`component_text_cache.cpp`](../../src/cli/serve/component_text_cache.cpp)）**：
   - 在途 prompt/frontier 捕获合并、`Persist` 精确去重（含 TOCTOU 二次校验）、自适应 `2000 ms` 持久化让行，使捕获永不阻塞解码流。
3. **Rank 1 `TpPeerStore` 对端 I/O 隔离（[`tp_peer_store.cpp`](../../src/cli/serve/tp_peer_store.cpp)）**：
   - 无锁 `Unlink`、批量 `files.idx` 发布、前台优先 `Load()`、`O(1)` 双 LRU `MakeRoom()`、以及 `sync_file_range` + 延后干净页 `MADV_DONTNEED`。
4. **实测结论**：3 轮 `6×48K` 重度换入换出 **`54/54（100%）` L1 内存命中**（**`152.6–154.6 tok/s`**，较抖动基线 `90.3` **`+70%`**），`ram_restore = 29–40 ms`，热 `1×48K` TTFT **`98.9–112 ms`**。

---

## 11. Step 18（`b67-step18-sampled-spec`）：100% 无损批量与采样/约束投机解码

Step 18 之前，只要 `temperature > 0`、启用惩罚项、启用 `tools` / `json_schema` + reasoning、`reasoning_budget`（`ForcedToken`）或 `logprobs`，引擎就退化到**串行非投机**路径——而这恰恰是线上真实流量的主要形态。

1. **移除串行回退（[`runner.cpp`](../../src/models/hy4_flash/runner.cpp), [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）**：
   - `Hy4TextRunner::RunDecodeBatch` 与 `Hy4Engine::SampleVerifier` 在上述全部配置下都保持投机开启；贪心 + 采样**混合批次共享一次多行前向**。
2. **精确拒绝采样**：
   - `SampleVerifier` 在 Rank 0 用临时 `SamplerState` 完成精确拒绝采样，并以**每会话 3 个 float 的权威广播**让 Rank 1 跳过 `394 MB` 主干输出头（**`+2.74 ms/轮`**）。
3. **按并发度选择草稿拓扑**：
   - 单流保留 `DflyDraftTree` Top-2 分支树（较线性链 **`+9.3%`**），多流使用 `DflyDraftBatch`。

同启动 ABBA（`temp = 0.7`, `top_p = 0.95`）：

| 采样负载（`v0.5.0` 同启动 ABBA） | 优化前（串行非投机回退） | `v0.5.0` 批量采样投机 | 变化 |
|---|---:|---:|---:|
| `1× code` | `20.1 tok/s` | **`36.1 tok/s`** | **`+80%`** |
| `2× sampled` | `20.3 tok/s` | **`56.4 tok/s`** | **`+178%`** |
| `2× mixed`（贪心 + 采样） | `26.9 tok/s` | **`57.2 tok/s`** | **`+113%`** |
| `6× sampled` | `20.3 tok/s` | **`109.5 tok/s`** | **`+440%`**（达贪心的 `94.1%`） |

30 轮统计分布校验确认采样器仍严格无偏。

---

## 12. Step 19（`b68-upstream-p0-p2`）：上游 VMM 屏障稳定性与 P2 API / Schema / DiskStore `O(1)`

1. **P0 —— `gfx1151` + Linux 7.0 VMM 屏障**：
   - 移植 `RemapBarrier` / `DeviceWorkScope` / `FlushTranslations`（[`src/mem/remap_barrier.*`](../../src/mem/remap_barrier.cpp), [`src/core/hip/remap_barrier_device.*`](../../src/core/hip/remap_barrier_device.cpp), [`address_space.*`](../../src/core/hip/address_space.cpp)），修复 `gfx1151` + Linux 7.0 VMM 的 **`PERMISSION_FAULTS: 0x5`** 类故障，并合入 ROCm 7.2.4 的 `ScratchArena::MapRun` 与 `PagePool::Run` 修复。
2. **P2 —— API / Schema / 磁盘 `O(1)` 加固**：
   - 快车道 `/health` 与 `/ready`（满载下 **`p50 = 0.33 ms`**）、HTTP/WebSocket 加固、TP2 `tool_choice="none"` 重建、JSON Schema `$ref` / `anyOf` / `oneOf` 记忆化、SSE `AppendEscapedJson`、`cache_capture: false`、Anthropic 工具增量与默认模型回退、以及 Rank 0 `DiskStore` `O(1)` 维护 + `syncfs(2)`。

---

## 13. Step 20（`b69-p1-perf`）：语法强制前缀投机与硬件 SDMA 并发恢复

### 13.1 P1.2 —— 语法强制前缀投机

`JsonConstraint::ForcedPrefix` 推导出 `json_schema` / 语法客观上强制的前缀，经 Viterbi DP 分词（[`json_constraint_forced.cpp`](../../src/core/json_constraint_forced.cpp), [`sampling.cpp`](../../src/core/sampling.cpp)）写入 `SamplerState::DraftGrammarTokens`，再由 [`runner.cpp`](../../src/models/hy4_flash/runner.cpp) 以**零 DFly2 快车道**注入草稿，并由 Rank 0 权威补丁，单流与 `RunDecodeBatch` 均生效。

| 同启动 ABBA，严格 `json_schema` | 基线 | 强制前缀投机 | 变化 |
|---|---:|---:|---:|
| 贪心 | `72.0 tok/s` | **`75.6 tok/s`** | **`+5.0%`** |
| 采样 | `70.2 tok/s` | **`74.5 tok/s`** | **`+6.1%`** |
| `4×` 批量 | `160.2 tok/s` | **`176.0 tok/s`** | **`+9.9%`** |

### 13.2 P1.3 —— 硬件 SDMA 恢复、TP2 异步恢复与 SWA 死行裁剪

[`copy_engine.cpp`](../../src/core/hip/copy_engine.cpp)、[`tp_executor.cpp`](../../src/cli/serve/tp_executor.cpp) 与 [`cache_adapter.cpp`](../../src/models/hy4_flash/cache_adapter.cpp) 三处改动：

1. **`restore_beside_decode`**：NVMe→H2D 恢复改走 `HsaCopyEngine` **硬件 SDMA 队列**，不再与解码争抢 GPU 计算队列槽位。
2. **TP2 异步恢复**：Rank 1 的 `kLoadStashed` 与 `kValidate` 移入 FIFO `LoadWorkerLoop`，`kDecodeBatch` 与 Rank 0 保持严格锁步。
3. **SWA 死行裁剪**：裁掉 `< valid_rows - ring_rows` 的过期 SWA / Indexer 行，每个 `48K` 会话省 **约 `40 MB`**，并彻底消除环槽覆盖竞争。

| 同启动 ABBA 恢复停顿（解码最大停顿） | 优化前 | 优化后 | 变化 |
|---|---:|---:|---:|
| 并发 `49K` NVMe 恢复 | `371.4 ms` | **`155.0 ms`** | **`-58.3%`** |
| 冷启动 NVMe 恢复停顿 | `4,951 ms` | **`168.2 ms`** | **`-96.6%`（`30×`）** |

---

## 14. Step 21–22（`b70-step21` / `b71-step21-fix` / `b72-step22-ttft`）：冷启动、视觉 WMMA、中批次 SP2 与无锁 RDMA

### 14.1 Step 21 —— `3.35×` 冷启动、Vision M-RoPE SP2、采样自适应 `Spec-K`、无锁 2ms 自旋 RDMA

1. **`FastUploadPool`（[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）**：瞬态 8 线程 mmap 切片 + `2 × 32 MiB` 锁页双缓冲异步 H2D + `MADV_WILLNEED` / `MADV_DONTNEED`（含 `UploadExpertCols` 对称边界守卫），双机冷启动 **`339.6 s -> 101.3 s`（`3.35×`）**。
2. **Vision M-RoPE SP2 + ViT 工作区池（[`engine.cpp`](../../src/models/hy4_flash/engine.cpp), [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）**：RAII `StreamSyncGuard` 与池化 ViT 工作区使 `1024×1024 + 2K` 预填 **`+26.2%`**（`831.0 -> 1,048.7 tok/s`）、`2048×2048` **`+11.0%`**。
3. **采样自适应 `Spec-K`（[`runner.cpp`](../../src/models/hy4_flash/runner.cpp)）**：确定性 `ema_accepted_milli_` 控制器仅在 `uses_random_sampling()` 时生效（`K = 6 -> 4 -> 3`，含 `1/16` 探针；贪心路径零改动），低接受率采样散文 **`34.89 -> 36.67 tok/s`（`+4.7–5.1%`，浪费草稿 `-44.4%`）**。
4. **无锁 RDMA 完成 + `2 ms` 自旋（[`verbs.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/verbs.cpp)）**：原子 `poisoned_` / `queued_` 零互斥 CQ 完成 + `job_spin_us_ = 2000`，热 `6×48K`（`--think auto`）**`+5.8%`**（`132.4 -> 140.1 tok/s`），`attn-out` 等待 **`-48.7%`**、`latent` 峰值等待 **`-87.7%`**，空闲 **`0.0%` CPU / `16.0 W` PPT**。
5. **如实回滚 —— `dense_f16_small_sk2_32_kernel`**：32 行 Split-K=2 变体通过了零溢出 ELF 审计与 `memcmp == 0`，但同启动 ABBA 实测为 **`-1.06% .. 0%`**，因此整体回滚；Hy4 LLM 的 **`24/24` 个 `.hip_fatbin` `.text` 段与出厂 `b71` 完全一致**。

### 14.2 Step 22 —— 视觉 ViT 全 WMMA（`3.20×` / `2.09×`）、中批次 SP2（`T >= 256`）、异步 backing 增长与逐 rank 精确 `MADV_WILLNEED`

#### 14.2.1 根因：`hipblasGemmEx` 静默回退到标量 FMA

`rocprofv3` 显示 ROCm 7.2.4 下 SigLIP ViT 内的 `hipblasGemmEx(BF16 × BF16 -> F32)` 实际执行的是 `Cijk_..._ISA000_..._FMA_MT64x32x8`——**通用标量 FMA 核**，而非 Matrix Core 核：111 次 GEMM 在 `1024×1024` 下耗 **`894.9 ms`**、`2048×2048` 下耗 **`3,369.4 ms`**。

#### 14.2.2 `Bf16GemmWmmaHy4` —— 手写 BF16 WMMA GEMM（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）

- `128×128×32` 宏瓦片、`uint4`（128-bit）全局加载、**`80 B` 无 bank 冲突 LDS 步长**、`wmma_f32_16x16x16_bf16_w32`。
- ELF：**`VGPR = 138, SGPR = 20, LDS = 20480 B, SCR = 0, VSP = 0, SSP = 0`**——`VGPR 138` 落在 `129..170` 驻留带（12 waves/SIMD），`LDS = 20 KiB` 允许 **3 WGs/WGP**。
- **111 次 GEMM：`894.9 -> 146.9 ms`（`6.09×`）**（`1024×1024`）、**`3,369.4 -> 605.8 ms`（`5.56×`）**（`2048×2048`）。

#### 14.2.3 `FusedAttentionHy4Wmma` —— `64×64` 瓦片、`exp2f`、全展开

- `64×64` KV 瓦片、**4 waves / 128 线程**、Q 全程驻留寄存器、K/V 使用 16 B 对齐 `uint4` union LDS、以 2 为底 `exp2f` softmax、`prob_reg[32]` 全展开消除最后的 scratch 分配。
- ELF：**`VGPR = 179, SGPR = 22, LDS = 28928 B, SCR = 0, VSP = 0, SSP = 0`**——全展开把 **`SCR = 80 -> 0`**。
- **27 次注意力调用：`284.5 -> 184.6 ms`（`1.54×`）**（`1024×1024`）、**`4,142.9 -> 2,854.6 ms`（`1.45×`）**（`2048×2048`）。

#### 14.2.4 `rocprofv3` ViT GPU 核耗时拆解

| `rocprofv3` 阶段（`1024×1024` / `2048×2048`） | 优化前 `1024²` | `b72` WMMA `1024²` | 优化前 `2048²` | `b72` WMMA `2048²` | 加速比（`1024²` / `2048²`） |
|---|---:|---:|---:|---:|---|
| `111×` ViT GEMM（`hipblasGemmEx` 标量 FMA -> `Bf16GemmWmmaHy4`） | `894.9 ms` | **`146.9 ms`** | `3,369.4 ms` | **`605.8 ms`** | **`6.09×` / `5.56×`** |
| `27×` ViT 注意力（`FusedAttentionHy4Wmma`） | `284.5 ms` | **`184.6 ms`** | `4,142.9 ms` | **`2,854.6 ms`** | **`1.54×` / `1.45×`** |
| 其余 ViT 核（norm / rope / patch-embed） | `65.5 ms` | `57.8 ms` | `261.9 ms` | `255.9 ms` | `~1.0–1.1×` |
| **ViT GPU 核总耗时** | **`1,244.9 ms`** | **`389.3 ms`** | **`7,774.2 ms`** | **`3,716.3 ms`** | **`3.20×` / `2.09×`** |

对 SigLIP 参考口径：`cos = 0.999965–0.999967`，**0 个 NaN**。端到端多模态 TTFT 同启动 ABBA（输出 100% 一致）：

| `b72` 多模态 TTFT（同启动 ABBA） | 优化前（ViT 走 `hipblasGemmEx`） | `v0.5.0` WMMA | 变化 |
|---|---:|---:|---:|
| `1024×1024` 纯图像 | `2,099.3 ms` | **`1,312.0 ms`** | **`-37.5%`（`1.60×`）** |
| `1024×1024 + 2K` 文本 | `3,358.8 ms` | **`2,581.2 ms`** | **`-23.2%`** |
| `2048×2048` 纯图像 | `10,692.7 ms` | **`6,514.6 ms`** | **`-39.1%`（`-4.18 s`，`1.64×`）** |

#### 14.2.5 中批次 SP2（`T >= 256`，16 行对齐）

`Step22Sp2MinTokens() = 256u` 且 `sp2_align = 16u`，把序列并行预填的门槛从原有的 `T >= 1024`（`128` 行对齐）下探到 `256`（`16` 行均衡切分），彻底消除 `256..1023` 区间单卡串行预填引发的 TTFT 断崖。

| 提示词长度（`T`） | `OFF`（`T >= 1024` / `128` 行对齐） | `v0.5.0`（`T >= 256` / `16` 行对齐） | 降幅（同启动 ABBA） |
|---:|---:|---:|---:|
| `312` | `508.8 ms` | **`431.7 ms`** | **`-15.2%`** |
| `452` | `591.1 ms` | **`483.8 ms`** | **`-18.2%`** |
| `592` | `709.7 ms` | **`629.7 ms`** | **`-11.3%`** |
| `872` | `902.5 ms` | **`755.4 ms`** | **`-16.3%`** |

#### 14.2.6 异步 backing 增长与逐 rank 精确 `MADV_WILLNEED`

1. **异步 backing 增长（[`tp_executor.cpp`](../../src/cli/serve/tp_executor.cpp), [`component_text_cache.cpp`](../../src/cli/serve/component_text_cache.cpp)）**：Rank 1 异步调用 `prepare_prefill`（`kBeginRestore` / `kPrefill` / `ExecuteMixed`），Rank 0 在 `kStash` / `Lease::Capture()` 之前用 `await_capture()` 等待磁盘 `Restore`，热 `48K` 磁盘恢复 TTFT 压至 **`0.513–0.695 s`**。
2. **逐 rank 精确 `MADV_WILLNEED`（[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）**：预取建议严格限定在 `[e * src_expert + ff_begin * src_row, +per_expert)`，跳过整文件建议带来的 **约 `30 GiB`** 对端读放大。双机冷启动降至 **`94.6–98.3 s`**（`102 s` 时输出 `READY`），L2 NVMe 缓存 **`67.5 GB` / `93,907` 条目仅用 `0.239 s` 恢复**。

#### 14.2.7 `v0.5.0` 最终五道门禁汇总

| 门禁 | `v0.5.0`（`b72-step22-ttft`） | 说明 |
|---|---|---|
| 贪心确定性哈希 | **`4/4` 精确一致** | `sha256=6f6094b2c58153a6` 类，主干 `Q4_K_M` 零改动 |
| 全协议回归 | **`49/49 PASS`，耗时 `78.0 s`** | 文本 / 工具 / 严格 JSON / Anthropic / 多模态 |
| 冷预填 | **`1,447.9 / 1,463.9 tok/s`** | `16K` / `48K` |
| 热 `6×48K` | **`157.0 tok/s`** | `decode_med = 32.7`、`warm_p50 = 0.45 s`、`turn_p50 = 2.8 s`、`itl_p95 = 87 ms` |
| 混合 `4 解码 + 16K` 与 `conc 6` | **`1,283.8 tok/s`**（`13.9 s`）/ **`231.1 tok/s`** | 混合预填-并行解码与并发 6 解码 |

---

## 15. Step 23（`v0.5.1` · `b73-step23-ttft2`）：`256×64` ViT WMMA V3 FlashAttention、16 线程直接 `::pread` 权重加载与一次已验证的回滚

Step 23 专门清理 `v0.5.0` 版本剩下的两处非计算开销：ViT 注意力仍要把每一块 QK 分数经 LDS 往返（`p_lds.f32` + 每行 2 lane 的 `stats` 归约），冷启动权重加载仍要付出 `mmap` 缺页、`128 KiB` 内核预读与 `MADV_DONTNEED` 的 TLB 全刷（shootdown）开销。Track 2（把中批次 MoE 小瓦片向上扩展）做了实测、**基于证据被否决**并干净回滚，作为一等工程结论记录在 §15.3。

### 15.1 Track 1 —— `FusedAttentionHy4WmmaV3`（`256×64`、零 `p_lds.f32`、零 `stats` LDS、每 K 瓦片仅 2 次屏障）

[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) 出厂版本现在是 V3 视觉注意力核（`FusedAttentionHy4WmmaV3`，`kV3Queries = 256`，`kV3Threads = 512`）：

1. **`256×64` 瓦片、每 WG 16 waves（`512` 线程）**：每个 workgroup 覆盖 `256` 行查询 × `kKeys = 64` 的 KV 瓦片，因此**每瓦片 2 次 `__syncthreads()`**（`64×64` 的 V2 为 **`5`** 次）被分摊到 4 倍的查询行上。
2. **QK 分数全程不离开 VGPR**：V2 要把每块分数写入 `16 KiB` 的 `p_lds.f32` 板并为 softmax 矩量另备 `stats` LDS；V3 把分数留在寄存器里，**每 K 瓦片只做一次宽度 16 的行最大值蝶形归约（4 条 `__shfl_xor`）**，每 lane 的部分分母**只在 epilogue 归约一次**。
3. **`Exp2Fast` + 就近偶数舍入 `PackBf16Pair` 波内转置**：概率由 `Exp2Fast`（`v_exp_f32` 内联汇编）与 `PackBf16Pair`（RN-even BF16 打包）写入波私有的 `sP[16][16][24]` 瓦片（**`12,288 B`**），随后仅用一次 `__builtin_amdgcn_wave_barrier()` 即可让 WMMA `P×V` 直接读取——**P×V 阶段完全不需要额外 `__syncthreads()`**。
4. **`gfx1151` ELF 审计（零溢出）**：`FusedAttentionHy4WmmaV3` = **`VGPR = 242, SGPR = 23, LDS = 35,072 B, SCR = 0, VSP = 0, SSP = 0`**；`64×64` V2 仍为 `179 / 28,928 / 0 / 0 / 0`，`Bf16GemmWmmaHy4` 为 `138 / 20,480 / 0 / 0 / 0`，原标量 FMA 回退为 `154 / 27,392 / 0 / 0 / 0`，Hy4 LLM 的 **`24/24`** 个 `.hip.cpp` 设备目标文件逐字节未变。

`rocprofv3` 核耗时（同启动 ABBA）：

| ViT 注意力（`27×` 次调用） | `1024×1024` | TFLOPS | `2048×2048` | TFLOPS | 相对 V2 / 标量的加速比 |
|---|---:|---:|---:|---:|---|
| `FusedAttentionHy4WmmaV3`（`256×64`） | **`114.1–116.7 ms`** | **`18.1`** | **`1,756.7–1,759.3 ms`** | **`19.0`** | — |
| `FusedAttentionHy4Wmma` V2（`64×64`） | `185.2–187.8 ms` | `11.2` | `2,806.5 ms` | `11.7` | **`1.61×` / `1.60×`**（`2048²` 省 `-1.05 s`） |
| 标量 FMA 回退（`b72` 之前） | `267.6–268.1 ms` | `7.7` | `4,117.9 ms` | `8.1` | **`2.31×` / `2.34×`** |

对 SigLIP 参考口径：`cos = 0.9999697, rel_l2 = 7.88e-3, 0 NaN`（`1024×1024`）与 `cos = 0.9999676, rel_l2 = 8.11e-3, 0 NaN`（`2048×2048`）；`992×992` 尾部不满瓦片同样干净（`cos = 0.9999625, 0 NaN`）。

由于注意力原本占 `2048²` ViT 核预算的 `76.8%`，ViT GPU 核总耗时降为 **`7,774.2 ms`（`b71`）-> `3,716.3 ms`（`b72`）-> `2,522 ms`（`b73`，相对 `b71` `3.08×`）**，注意力占比从 `76.8%` 降至 `69.6%`。

端到端多模态 TTFT（同启动 ABBA，输出 100% 一致）：

| `v0.5.1` 多模态 TTFT | `OFF`（无 ViT WMMA） | `v0.5.0`（V2） | `v0.5.1`（V3） | 变化 |
|---|---:|---:|---:|---|
| `1024×1024` 纯图像（`1,085` tok） | `2,214.6 ms` | `1,376.9 ms` | **`1,323.8 ms`** | 相对 V2 **`-3.9%`（`-53 ms`）**，相对 `OFF` **`-40.2%`（`1.67×`）** |
| `1024×1024 + 2K` 文本（热 ABBA） | — | `3,687.8 ms` | **`3,578.1 ms`** | 相对 V2 **`-3.0%`（`-109.7 ms`）** |
| `2048×2048` 纯图像（`4,189` tok） | `10,835.2 ms` | `6,637.1 ms` | **`5,604.4 ms`** | 相对 V2 **`-15.6%`（`-1,033 ms`）**，相对 `OFF` **`-48.3%`（`-5,231 ms`，`1.93×`）** |

逃生开关：`HY4_NO_STEP23`（关闭整个 Step 23）与 `HY4_NO_STEP23_VITV3`（仅回退 V3 -> V2），对应 `/tmp/hy4-no-step23` 与 `/tmp/hy4-no-step23-vitv3` 哨兵文件。

### 15.2 Track 3 —— `FastUploadPool` 16 线程直接 `::pread()` + `POSIX_FADV_DONTNEED`

`v0.5.0` 仍通过 `mmap` 切片（`MADV_WILLNEED` / `MADV_DONTNEED`）流式加载主干 GGUF，代价是 `mmap_lock` 竞争、内核强制 `128 KiB` 预读以及 TLB 击落。Step 23（[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）改为直接读池：

1. **`GgufReader::GetMappedRegions()` 区间解析**：每张权重张量经二分查找落到某个 `GgufMappedRegion`（携带 `file_descriptor`），全程不再映射文件。
2. **15 workers / 16 线程**：池内运行 `15` 个读线程（含提交者为 `16` 线程），暂存复用既有 `pinned[slot]` 双缓冲，**100% 保持 SVM 不变量**；任何短读都回退到 `std::memcpy`，正确性不依赖 `::pread()` 路径。
3. **分段读取粒度**：`UploadMapped` 按 `1 MiB` 条带切分，`UploadExpertRows` 按专家逐个 `::pread()`，`UploadExpertCols` 按 ~`2 MiB` 连续源行批量 `::pread()` 并附带 L2-cache 切片（使 `Q6_K` `down_exps` 与 `Q4_K` 专家行保持合并，不重复读取 scale 块）。
4. **上传后驱逐**：`posix_fadvise(POSIX_FADV_DONTNEED)` 把刚上传的区间从 page cache 丢出，同时规避 `mmap_lock` 与 `MADV_DONTNEED` 的 TLB 击落风暴。

连续 3 次双机冷启动：

| 双机冷启动（3 次） | `b69`（`v0.4.0` 级） | `b72`（`v0.5.0`） | `b73`（`v0.5.1`） |
|---|---:|---:|---:|
| `load_completed` | `339.6 s` | `94.6–98.3 s` | **`59.3–61.7 s`**（`59.26 / 61.52 / 61.74 s`） |
| `READY` | — | `102 s` | **`63–65 s`** |
| 变化 | — | `3.35×` | 相对 `v0.5.0` **`-37% .. -40%`**，相对 `v0.4.0` **`5.5×–5.7×`** |

逐 rank 上传与恢复细节：

1. **Rank 0 上传**：**`15.78–16.33 s`**（峰值 **`3,052 MiB/s`**）。
2. **Rank 1 上传**：**`51.63–54.25 s`**，提交侧峰值 **`933 MiB/s`**，折算有效带宽提升 **`+56% .. +64%`**（原始 NVMe 约 `1.8–1.9 GB/s`）。
3. **L2 NVMe 缓存恢复**：**`0.285 s`** 恢复 **`67.62 GB`** / **`92,943`** 条目，`discarded = 0`。

逃生开关：`HY4_NO_STEP23` 与 `HY4_NO_STEP23_PREAD`（`/tmp/hy4-no-step23-pread`）。

### 15.3 Track 2 —— 已验证的负结果：中批次（`T = 65..512`）小瓦片 MoE 被回滚

最初的假设是：把面向解码的 `hy4_f16_routed_coalesced_16/32` 小瓦片向上扩展，覆盖 `T = 65..255`（非 SP2）与 `T <= 512`（SP2），从而降低中批次区间里 `128`/`160`-slot 的填充浪费。

在这块 APU 上它不成立。同启动 ABBA 实测在整个窗口内退化 **`+2.1% .. +12.3%`**，原因属于物理层面而非实现层面：`T = 72..504` 的 MoE 是 **LPDDR5X 专家权重带宽受限**，而非占用率受限。把热门专家拆到多个小瓦片上，会让每个专家各自重读自己的权重；而 `128`/`160`-slot 瓦片对每个活跃专家**严格只读一次**，把填充代价一次吸收掉。

实验已干净回滚：Step 23 没有保留任何 `hy4_f16_mm.hip.cpp` 模板或分派阈值改动，Hy4 LLM 的 `24/24` 个 `.hip.cpp` 设备目标文件保持 `b72` 的 `.text` 段不变。可复用结论写入算子指南：**`T = 512` 以下，瓦片宽度是在与专家权重重读次数做交换，而重读永远不划算。**

### 15.4 `v0.5.1` 最终五道门禁汇总

| 门禁 | `v0.5.1`（`b73-step23-ttft2`） | 说明 |
|---|---|---|
| 全协议回归 | **`49/49 PASS`，耗时 `70.6 s`** | 相对 `v0.5.0` 的 `78.0 s` 再降 **`-9.5%`**，相对 `b48` 的 `150.9 s` 为 **`2.14×`** |
| 贪心确定性哈希 | **`4/4` 精确一致** | `6f6094b2c58153a6`、`bde5b43a5e7985b2`、`b5b55958bb9d84e9`、`f666668cbdeaa821`；主干 `Q4_K_M` 零改动 |
| 冷预填 | **`1,462.9 / 1,526.0 tok/s`** | `16K` / `48K`（`prefill_tps = 1,539.9`，历史新高） |
| 混合 `4 解码 + 16K` | **`1,230.1 tok/s`**（`14.5 s`，`mixed_passes = 7`） | 单遍混合预填-并行解码 + `512` 行 XDNA2 分担 |
| 解码（贪心） | **`63.1 tok/s`**（`1×4K`；`48K code 48.0`、`48K story 28.6`）· **`153.4 tok/s`**（`6×48K`，单流 `31.4`，`turn_p50 2.9 s`、`turn_p95 3.1 s`、`itl_p95 89 ms`、`warm_p50 0.46 s`）· **`228.4 tok/s`**（`6×0`，单流 `38.1`） | 并发 Agent 真实流量 |
| 空闲功耗 | **`14.08 W` / `14.09 W`** | 双机，零 GPU 缺页 |

---

## 16. Step 24（`v0.5.2` · `b74-step24-ux-vmm-vit`）：RDMA 缓存锁定、上游 VMM/多轮缓存体验、256 MiB ViT 嵌入 LRU、16,384-Patch 工作池与锁步多图 TP2 数据并行 ViT

Step 24 不新增任何矩阵计算，它是一步“内存生命周期与用户体验”工程，共四条主线：把固定 RDMA 底座钉死到 Linux 7.0 内存压缩再也撕不掉注册的程度；移植三项上游 VMM / 多轮缓存修复，让 RAM 缓存不再回收仍在使用中的 page cache；先让多模态请求的第二张图“免费”（`256 MiB` 嵌入 LRU），再让第二张图真正“便宜”（锁步 TP2 数据并行 ViT）；最后清掉 ViT 工作区与冷启动读取器里剩余的逐图、逐块主机分配器开销。另外两项尝试实测更慢，作为一等负结果完整记录在 §16.4。

### 16.1 Track A（P0）—— 预缺页、`MADV_DONTFORK` 与 `mlock` 三重护甲保护固定 RDMA 窗口

[`verbs.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/verbs.cpp) 过去用裸 `mmap(MAP_FIXED_NOREPLACE)` 预留 `288 MiB` 固定收发窗口（`0x6000_0000_0000..0x6000_1200_0000`，每缓冲区 `3 × 48 MiB`），随后立即 `hipHostRegister(..., hipHostRegisterMapped)` 注册：

1. **故障机理**：KFD 以 `mmap` 自身大小把该缓冲区登记为 userptr。若 `ibv_reg_mr` 钉住区间时仍有页未映射，它会在之后由上文的 MMU-notifier 将**整个区间**失效的方式触发缺页，直接把内存注册在交换过程中拆掉。在 `128 GB` 主机上加载 `156.8 GiB` 权重时，Linux 7.0 的递归内存压缩频率足以撞上这个窗口。
2. **`MapFixedBuffer()` 现在在注册前按序做四件事**：
   - `std::memset(mapped, 0, bytes)` 先写满每一个物理页，使任何页都不可能在上文注册之后才缺页；
   - `madvise(MADV_DONTFORK)` 把区间标记为进程私有——否则一次 `fork` 会复制页表，让两个进程共享 NIC 正在 DMA 写入的页；
   - 尽力而为的 `mlock()` 把缓冲区钉住，防止 Linux `2 MiB` 压缩在 NIC 持有地址期间迁移或回收它（`RLIMIT_MEMLOCK` 紧张时只打印告警、绝不让启动失败，且上面的预缺页已消除了最常见的那类失效）；
   - 最后才 `hipHostRegister(Mapped)`。
   **`UnmapFixedBuffer()`** 严格对称：`hipHostUnregister` -> `munlock` -> `munmap`。
3. **线上验证**（`/proc/<pid>/smaps`，双机均测）：**`Locked: 147456 kB × 2`**——完整 `288 MiB`（发送 `144 MiB` + 接收 `144 MiB`）常驻锁页，**`VmFlags: lo dc`**（`lo` 为 locked，`dc` 为 do-not-fork），且在 `1.76 s` / `0.89 s` 两次内存压缩尖刺期间双机**零 GPU 缺页**。

### 16.2 Track B —— 上游 VMM 反抖动回收刹车、预留量一致性下界与多轮缓存体验（`#1363`、`#1894`、`#1938`）

1. **`#1363` —— 感知 refault 的回收刹车（[`ledger.*`](../../src/mem/ledger.cpp), [`state_page_pool.*`](../../src/core/hip/state_page_pool.cpp)）**：
   - Ledger 现在读取 `/proc/vmstat` 的 `workingset_refault_file`（新增 **`HostRefaultedFileBytes()`**，页数 × 页大小，自开机累计），页池在“由回收产生的页尚可归还”的窗口内持续观测它。
   - 一旦 refault 字节达到该窗口回收字节的四分之一（下限 `32 MiB`、上限 `512 MiB`），页池**暂停回收 `60 s`**，并把 **`kHighPages` 以上的多余页归还**——回收掉仍在使用中的 page cache 比不回收更糟；而没人再读的缓存则保持已驱逐状态。
   - 检查间隔 `250 ms`、自首个回收页起最多持续 `600 s`，因此刹车只在页池确实靠回收增长时，才付出每四分之一秒一次 `/proc/vmstat` 读取的代价。
   - `kHighPages` 以上的预热页现在只在主机仍保有 **`2× HostFreeFloorBytes()`** 空闲时才创建：`128 GB` 主机上跑 `100+ GiB` 模型时余量太少，`8 GiB`（约 `200 ms`）的热工作集不值得一次内存压缩停顿。
2. **`#1894` —— 互斥量保护的 `HostReserve` 与防下溢的主机预留判定（[`ledger.hpp`](../../src/mem/ledger.hpp), [`component_cache_resources.cpp`](../../src/core/hip/component_cache_resources.cpp)）**：
   - 可配置预留量从“`std::atomic<uint64_t>` + `UINT64_MAX` 当哨兵表示未设置”改为 `mutex` 保护的 `std::optional<std::uint64_t>`，使读者能一致性看到启动期重配置的“是否设置”与全部 64 位数值，而不再与部分发布的哨兵值竞争。
   - `HostFreeFloorBytes()` 把后台地板与预留量以**饱和加法**相加，所有比较改写成 `free >= floor && free - floor >= bytes`（`CanCreatePagesWithoutReclaim`、`PagePool`、HIP 组件缓存的准入谓词），而不再是 `free >= floor + bytes`——旧写法里的无符号溢出会准入一个主机实际装不下的页。
3. **`#1938` —— 多轮缓存体验（[`retention.*`](../../src/cache/retention.cpp)）**：
   - 用两个新标记位替代原先单一的 `reused_at`：**`turn_reused`**（本记录由某个复用了缓存前缀的回合准入）与 **`frontier_used`**（恢复确实抵达了前沿——RAM `Touch`，或磁盘恢复的 `reused_tokens` 覆盖整个 prompt）。因此重试副本只有真正被恢复续写时才保住队首优先级；未被恢复的副本仍让位于其稳定边界（下一回合正是从那里续写）。
   - `PressureOrder()` 由 **5 元组扩展为 6 元组** `std::array<std::uint64_t, 6>`（`{priority, durable, order, recency, shared/covered 类别, depth}`）。新增的 `order` 槽是“双倍 recency”，使一个由缓存续写的深轮次会话至少持有最新“受宽限短检查点”的 recency，并在同 recency 时后于它被淘汰——于是**被续写的深多轮会话与刚被恢复的重试副本，在 RAM 压力下排在刚准入的短检查点之后**，而这正是编码 Agent 延续长历史的真实流量形态。
   - 短检查点的宽限期改按**已准入字节**计时而非按使用次数：直到其会话最后一次使用之后又准入 `ram_bytes / 16`，它才失去 recency，从而避免一串无关的短请求在后续追问到达前就把刚捕获的短会话挤掉。
   - `sizeof(RetentionPolicy)` 前后均为 **`11,392 B`**（`turn` 字段由 `61` 位缩为 `59` 位以容纳两个新标记位），记录表占用与所有既有 L2 检查点继续有效。

### 16.3 Track C —— 视觉体验：`256 MiB` 嵌入 LRU 与锁步多图 TP2 数据并行 ViT

#### 16.3.1 跨请求 `256 MiB` SHA-256 嵌入 LRU（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）

- 编码器现在把整图 ViT 输出记入 **`256 MiB` 设备字节 LRU**（`kEmbedCacheMaxBytes`），且**与 KV 前缀缓存完全解耦**：Agent 重发同一张截图、或请求的 prompt 已被 KV 缓存驱逐，都仍然命中。
- **键的正确性**：键是对“重采样后的像素缓冲 + `(width, height, pixel bytes)` + 适配层 `output_width` + **全部 ViT 分派开关**（`use_wmma_gemm`、`use_wmma_pv`、`use_wmma_v3`、`use_wmma_v35`）”做 `crypto::Sha256Hasher`。缓存只是一个纯函数的备忘，因此 A/B 切换开关绝不可能返回另一条代码路径产生的嵌入。`RefreshKernelToggles()` 在构造函数以及每次 `Encode()` / `CacheEmbedding()` 开头快照这些开关。
- 一次命中只需 **`1.3–5.2 ms`** 查表且 **0 次 GPU 发射**（对比 `27` 次注意力 + `111` 次 GEMM 派发）。带观察器（需要逐阶段 trace）时跳过缓存，因为它必须看到每一次核运行；单条嵌入若超过整个预算则不缓存（否则会先淘汰全部、再淘汰自己）。

同启动 ABBA（`cache_prompt=false`，**KV 缓存 MISS**，以隔离 ViT 而非前缀缓存）：

| 视觉预填（KV 缓存 MISS，同启动 ABBA） | `OFF`（无嵌入 LRU） | `v0.5.2` `256 MiB` LRU | 变化 |
|---|---:|---:|---|
| `1024×1024`（`1,085` tok） | `1,260.3 ms` | **`962.2 ms`** | **`-298.1 ms` / `-23.7%`** |
| `2048×2048`（`4,189` tok） | `5,395.7 ms` | **`2,907.0 ms`** | **`-2,488.6 ms` / `-46.1%` / `1.86×`** |

每一对 ABBA 均 `exact_match=True`——LRU 只改调度，不改数值。

#### 16.3.2 锁步多图 TP2 数据并行 ViT（`EncodeImagesDataParallel`，[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）

Step 24 之前，双机都对**每一张**图跑完整 ViT，于是 `N` 图请求每卡要付 `N` 次编码。现在同一个 prompt 块内，Rank 0 只编码一对中的**偶数**图、Rank 1 只编码**奇数**图，各自把本机嵌入按块跨 RDMA 窗口交换（`comm_->ExchangePartial`，每块 `<= 24 MiB` 并受 `MaxPartialBytes()` 裁剪），双图请求的 ViT 成本减半。

1. **不可能死锁**：配对列表仅由 prompt 布局与会话编码状态推导，两者在双机上完全一致；双机都按“两张图中**较大**的那张字节数”推进，使块数与每块字节数逐位对齐；并且**每一对都完整执行分块交换**——即使某机 LRU 已持有对端图，也照旧收发，因为跳过集合通信就是把锁步双机拖入超时的唯一方式。
2. **尺寸不对称用零填充而非特例**：当本机图是这对里较小的一张时，一次性 `hipMemsetAsync` 清零一个 `chunk_bytes` 填充缓冲并复用于尾部各块；被填充的字节双机都不读取。若整块完全落在本机嵌入内，则直接交出活 GPU 指针，**零拷贝**。
3. **跨块与重试安全**：`InjectImageEmbeddings` 先做一次廉价的 `needs_encode` 扫描（在图 `img_end <= start_pos` 时永不二次注入，与串行循环的可达性完全一致），并在首次交换前校验全部像素载荷，使缺图在双机上本地报错，而不是把对端晾在交换点上。
4. **双机各留两份**：交换完成后每机都把对端嵌入插入自己的 LRU（`CacheEmbedding` 写入由 `AllocateEmbedding()` 分配的可写设备嵌入），于是同一 prompt 的后续块——或同像素的重新编码——在任一机上都能命中。

冷启动同启动 ABBA，**LRU OFF**（以隔离数据并行 ViT 本身）：

| 多图视觉预填（LRU OFF，同启动 ABBA） | `OFF`（双机各编码每张图） | `v0.5.2` 锁步 TP2 DP | 变化 |
|---|---:|---:|---|
| `2×1024²` | `2,217.7 ms` | **`1,894.5 ms`** | **`-323.2 ms` / `-14.6%`** |
| 尺寸不对称 `1024² + 512²` | `1,437.4 ms` | **`1,391.3 ms`** | **`-46.1 ms` / `-3.2%`** |
| `2×2048²`（`2` 块共 `8,320` tok） | `10,767.3 ms` | **`8,240.4 ms`** | **`-2,526.9 ms` / `-23.5%`** |

三对全部 `exact_match=True`。收益随**大图张数**而非单图尺寸放大——一张大图配一张很小的图只有 `-3.2%`，因为此时交换尾巴在整对里占比不小。

#### 16.3.3 `16,384`-patch 工作池与 `FastUploadPool` 逐工作线程 scratch

1. **`kWorkspacePoolMaxPatches`：`8192 -> 16384`**（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）：Step 21 的池化 ViT 工作区上限是 `8,192` patch，于是 `2048×2048` 图（`16,384` patch）会落空，每次调用要付六次 `hipMalloc` + 一次 `hipHostMalloc` + 一次**完全同步的 H2D 上传** + 六次 `hipFree`。抬到 `16,384` 即覆盖 `2048×2048`；`CachedBuffer::Ensure()` 仍是惰性增长，因此 `1024×1024` 图永不触碰更大缓冲，新上限在 `2048²` 图真正到来前不花任何代价。
2. **`FastUploadPool` 逐工作线程 `worker_scratch`**（[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）：`UploadExpertCols` 过去每 `~32 MiB` 块新分配一个 `~2 MiB` `std::vector`，整个 `LoadWeights()` 约 **`7,200` 对 `mmap`/`munmap` 与约 `3.6M` 次 minor fault**。`ParallelForIndexed` 现在给每个参与者（工作线程 `wi`，调用线程取 `workers.size()`）一个稳定槽位并复用该线程缓冲，仅在块需要更多时才 `resize`。

**逃生开关**：`HY4_NO_STEP24`（整步）、`HY4_NO_STEP24_VITPOOL`（回到 `8,192`-patch 池）、`HY4_NO_STEP24_VITCACHE`（关闭嵌入 LRU）、`HY4_NO_STEP24_IMGDP`（回退串行多图编码），以及 `/tmp/hy4-no-step24`、`/tmp/hy4-no-step24-vitpool`、`/tmp/hy4-no-step24-vitcache`、`/tmp/hy4-no-step24-imgdp` 哨兵文件。

### 16.4 两项已验证的负结果

1. **ViT 注意力 V3.5（波私有 `sP` 双缓冲）—— 实测慢 `6–9%`，否决**：双缓冲变体（`LDS = 47,616 B`、`VGPR = 208`、`SCR = 0`、输出逐位一致）试图用瓦片 *n* 的 `P×V` 读取重叠瓦片 *n+1* 的 `Exp2Fast`/`PackBf16Pair` 写入，假设 V3 里剩下的 `P×V` 串行化是最后一个成本。同启动 ABBA 不同意：`1024×1024` 下 **`121.3–124.0 ms`** 对 V3 的 **`113.9–115.5 ms`**（相对 V3.5 为 **`-6% .. -9%`**）。双缓冲想拿掉的那道屏障，已被 V3 波私有单缓冲的写入天然遮住，因此每瓦片多出的 **`12,544 B`** LDS（`47,616 - 35,072`）并未换来任何延迟收益；V3 因此继续是唯一的 WMMA 注意力路径，其 `.text` 逐字节不变。预留的分派开关（`use_wmma_v35`）仍保留在嵌入缓存键里，使重新启用该实验时绝不可能复用另一套核产生的嵌入。
2. **直接 `::pread()` 冷启动期间使用 `POSIX_FADV_RANDOM` —— `+9 s` 更慢，否决**：在 `::pread()` 流之前把 GGUF 标为随机访问，看起来是 Step 23 读取器的天然配套（读取本身确实是随机访问）。事实相反：该建议**关闭了内核异步预读重叠**，而 `UploadExpertCols` 的 `~2 MiB` 连续批量读一直靠它提速。双机冷启动变成 **`70.1 s`**，无该建议时为 **`60.7 s`**，因此只保留 `POSIX_FADV_DONTNEED`（上传后驱逐）。

### 16.5 `v0.5.2` 最终五道门禁汇总

| 门禁 | `v0.5.2`（`b74-step24-ux-vmm-vit`） | 说明 |
|---|---|---|
| 双机冷启动 | **`60.73 s`**（`65 s` 时输出 `READY`） | Rank 0 `15.87 s` / **`3,035 MiB/s`**，Rank 1 `53.07 s` / `907 MiB/s`；L2 恢复 **`0.272 s`** 恢复 `67.52 GB` / `93,903` 条目，`discarded = 0` |
| 全协议回归 | **`49/49 PASS`，耗时 `75.9 s`** | `essay decode 40.81 tok/s`；`v0.5.1` 为 `70.6 s`，新增视觉路径带来 `+5.3 s` 的覆盖面 |
| 贪心确定性哈希 | **`4/4` 精确一致** | 主干 `Q4_K_M` 零改动，`sha256=6f6094b2c58153a6` 类 |
| 冷预填 | **`1,436.9 / 1,481.1 tok/s`** | `16K` / `48K`（峰值 `1,526.0` 出现在 `v0.5.1`） |
| 解码（贪心） | **`63.2 tok/s`**（`1×4K 256`）· **`48K code 49.1`** / **`48K story 28.8`**（双项历史新高） | 单流树投机 |
| 并发与混合 | 热 `6×48K` **`153.4 tok/s`**（单流 `32.1`，`turn_p50 = 2.9 s`、`itl_p95 = 85 ms`）· `6×0 code` **`232.1 tok/s`**（单流 `38.7`）· `mixed-bench` **`1,249.2 tok/s`**（`14.3 s`） | 并发 Agent 真实流量 |
| 空闲功耗 | **`13.02 W` / `14.09 W`** | 双机，零 GPU 缺页 |

---

## 17. Step 25（`v0.5.3` · `b75-step25-ttft-tpvit`）：首 token 预取、`4.00 GiB` 空闲启动预留、分机高分辨率 ViT 与两项新的已验证否决

Step 25 是一个**延迟**步骤，而不是吞吐步骤。它拿掉了磁盘恢复请求在首 token 之前最后一处同步阻塞（Track 1A），把过去会与在线 GPU 预填争抢的 backing 增长搬到空闲启动窗口（Track 1B），并把**单张**高分辨率图的 27 层 ViT 拆到双机——这正好是 Step 24 的数据并行无法覆盖的形状，因为只有一张图可分（Track 3）。Track 4 对齐上游保留测试，另有两项想法经实测更慢，作为一等负结果记录于 §17.5。

### 17.1 Track 1A —— `Hy4TextRunner::PreviewFirstToken()`：先于 L1 快照，用主机侧 logits 出首 token

[`runner.cpp`](../../src/models/hy4_flash/runner.cpp) 新增 `PreviewFirstToken()`，serve 循环在支付同步 L1 prompt 快照 `Capture()` 之前先调用它。在此之前，一次 `48K` 磁盘恢复会花好几秒去重载一份下一步解码马上就会作废的快照，而客户端等的那个首 token 其实早已可算。

1. **用逐会话主机侧 logits 在 Rank 0 本地预取，零 RDMA**。预填结束后 prompt logits 已在主机上，因此预取只是对采样器副本做一次纯主机侧 `SelectNext`。TP2 对端 Rank 1 从不预取：镜像 runner 直接本地转发 Rank 0 的预取结果，因此不产生任何集合通信、不增加 `SyncBatchSpec` 帧，对端的解码节拍完全不受影响。
2. **结构上逐位一致**。当 `hy4.pending() >= 0` 时 `PreviewFirstToken()` 直接返回 `std::nullopt`，这恰好就是 `DecodeStepPlanned` / `RunDecodeBatch` 会去发射继承 pending token 而不是采样的那些状态。对其余状态，它与解码**调用完全相同的** `SelectNext`（同样跑在采样器副本上），因此 `CheckPreviewResult` 在每个请求上都看到匹配，贪心哈希不变。
3. **逃生开关**：`HY4_NO_STEP25_PREVIEW` + `/tmp/hy4-no-step25-preview`，以及整步总开关 `HY4_NO_STEP25` + `/tmp/hy4-no-step25`。

`50K` NVMe 磁盘命中 TTFT（同启动 ABBA）：

| `50K` 磁盘命中 TTFT（同启动 ABBA） | `v0.5.2`（阻塞 `Capture()`） | `v0.5.3` 预取 | 变化 |
|---|---:|---:|---|
| `48K code`（`50,137` tok） | `3,605.2 ms` | **`329.8 ms`** | **`10.9×`**（`cache_restore_ms = 317.7 ms`、`ttft - queue = 0.0 ms`） |
| `48K story`（`50,125` tok） | `5,209.3 ms` | **`222.1 ms`** | **`23.5×`**（`cache_restore_ms = 208.7 ms`、`ttft - queue = 0.1 ms`） |
| `6×52K` 第一轮磁盘命中领跑请求（`52,830` tok） | `8,746.5 ms`（`duration = 15.34 s`） | **`430.5 ms`**（`duration = 5.47 s`） | TTFT **`20.3×`** / 墙钟 **`2.8×`** |

`ttft - queue` 这一列是关键：它只有 **`0.0–0.1 ms`**，说明恢复完成后请求已根本不在等引擎——剩下那 `329.8 / 222.1 ms` 全是 NVMe 读与 page cache 流量，这正是热恢复应有的代价。

热缓存与并发 TTFT 出于同一原因同步改善（恢复与首 token 之间不再有同步快照）：

| 热缓存与并发 TTFT（同启动 ABBA） | `OFF` | `v0.5.3` | 变化 |
|---|---:|---:|---|
| `48K code` RAM 命中（同启动） | `124 ms` | **`70 ms`** | **`-43.5%`**（同一精确哈希 `b5b55958bb9d84e9`） |
| 冷 `8K` 预填 `ttft - prefill` | `74.1 ms` | **`42.7 ms`** | **`-42.4%`** |
| `6×48K` 全热 `warm_p50 / warm_p95` | `0.48 / 0.48 s` | **`0.38 / 0.39 s`** | **`-20.8%`** |
| `conc 6 256 0 code` 的 `ttft_max` | `0.16 s` | **`0.05 s`** | **`3.2×`** |

### 17.2 Track 1B —— 改为启动期预留 `4.00 GiB`，而不是运行期增长

[`component_cache_resources.cpp`](../../src/core/hip/component_cache_resources.cpp) 过去按 `disk_step != 0` 决定 `StartServing()` 前的预留量。但服务运行**总是**报告非零 `disk_step`——即便 L1 RAM 缓存是开的（`--cache-ram-bytes 16G`）——于是一个 `16 GiB` 的 RAM 预算被当作 `512 MiB` 的磁盘暂存区来预留，剩下的部分只能在**运行期、贴着在线预填**去增长。

1. **修正**：当预算确实是 RAM 预算时（`budget > max(2 GiB, disk_step * 4)`），双机在 `StartServing()` 之前统一预留 **`min(4 GiB, budget / 2)` = `4.00 GiB`**，在干净 RAM 上耗时 **`743 ms` / `730 ms`**。这是一个空闲窗口：没有解码流、没有预填核，KFD 页表也未碎片化，`hipMemCreate/Map/SetAccess` 跑在自己最好的速率上。
2. **真正的磁盘暂存区仍保持 `512 MiB`**，因此该改动不会把“关掉 RAM 缓存”的配置的内存足迹抬高。
3. **逃生开关**：`HY4_NO_STEP25_BOOTRES` + `/tmp/hy4-no-step25-bootres`，以及整步总开关 `HY4_NO_STEP25` + `/tmp/hy4-no-step25`。
4. **刻意不再做的事**：贴着在线 Hy4 预填运行期 `GrowAhead(2 GiB)`。在这块 APU 上并发做它是灾难性的——见 §17.5 负结果 #11。这块内存只在启动期准备。

### 17.3 Track 3 —— 单张高分辨率图的 TP2 并行 ViT（`patches >= 8192`）

Step 24 的 `EncodeImagesDataParallel` 摊薄的是**多张**图的成本；**单张** `1536²` / `2048²` / `3072²` 图仍然让一台机器跑全部 27 层 ViT、另一台只在交换点上空转。Track 3（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)、[`vision_encoder.hpp`](../../src/models/hy4_flash/vision_encoder.hpp)、[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）改为**逐层**拆分：`EncodeTp2()` 每机跑 8 个注意力头与 `2160`（Rank 0）/ `2144`（Rank 1）行 FFN，并在每个子层后用一次 AllReduce 把两半合并。低于 `Step25TpVitMinPatches() = 8192` patch（即 `< 1536²`）的图仍走单机路径、**零** RDMA；多图请求仍用 Step 24 的数据并行。

1. **注意力：`FusedAttentionHy4WmmaV3<kOutStride>`，每机 `8` 头**。`kHalfHeads = 8`、`kHalfHidden = 576`（均 `% 16 == 0`，因此头拆分不会破坏任何 WMMA 瓦片）。相对 Step 23 核唯一的结构性改动是把输出 stride 提升为**模板参数**，使整宽与半宽实例分开编译而不是共享运行期 stride：`<1152>` 与 `<576>` 均审定为 **`VGPR = 242, SGPR = 23, LDS = 35,072 B, SCR = 0, VSP = 0, SSP = 0`**，与 `256×64` 的 V3 形状完全一致——拆分既不损失占用率也不产生溢出。
2. **FFN：`2160 + 2144 = 4304`，两者均 `% 16 == 0`**。均分 `2152 / 2152` 会破坏 `Bf16GemmWmmaHy4` 的 16 行 WMMA 对齐，并把该层一部分落到标量尾巴上；改为 Rank 0 取 `2160`、Rank 1 取 `2144`，则 **FFN 全部算力都在 Matrix Core 上**，资源仍是 **`VGPR = 138, LDS = 20,480 B, SCR = 0`**，与 Step 22 核逐字节一致。
3. **零 LDS 的拆分/合并辅助核**。`QkvSplitHalfHy4`（`VGPR = 14`）、`PackF32ToBf16Hy4`（`VGPR = 5`）、`AddBf16PairBiasResidualHy4`（`VGPR = 12`）全部在寄存器与单次全局访存里做完，且均为 `SCR = 0, VSP = 0, SSP = 0`。因为它们**不占任何 LDS**，把它们加进流水线不可能挤掉已驻留的 WMMA 工作组——在这种硬件上唯一值钱的货币上，它们是免费的。
4. **分块 BF16 AllReduce + 融合 BiasResidual，跑在默认流（`nullptr`）**。交换发射在 `Communicator` 的默认流上，这是它的单流不变量所要求的（私有流意味着每个子层都要 flush 并重新同步，而不变量检查对第二个流的任何迹象都会报警）。按 **BF16** 而非 FP32 归约把 RDMA 字节减半，且在这个方向上依然无损：`float(local_bf16) + float(peer_bf16)` 使用完整 FP32 指数域，**零溢出**，且 IEEE-754 加法可交换，因此无论到达顺序如何，`hidden` 在双机上都**逐位一致**。随后的融合 BiasResidual 尾声在归约后的和上做一次偏差与残差，而不是在两个半份上各做一次。
5. **`SyncTpVitDecision`：一次 8 字节 AllReduce 保证 LRU 锁步**。`InjectImageEmbeddings` 现在会在触碰嵌入 LRU 之前先跑一次 8 字节 AllReduce 决议，使双机在任何人进入集合通信**之前**就命中/未命中达成一致。这一件事同时解决两个问题：锁步 LRU 命中（`LookupEmbedding(..., tp2 = true)`）让**双机**都跳过整个 TP2 编码；而只有当一台设置 `HY4_NO_STEP25_TPVIT` 的**非对称开关**（本来是必然死锁的配置）会被识别并解开，而不是挂死。

冷启动同启动 ABBA（冷 ViT、LRU OFF、`cache_prompt=false`）：

| 单图 ViT TTFT（LRU OFF、冷 ViT、同启动 ABBA） | `OFF`（单机 ViT） | `v0.5.3` TP2 并行 ViT | 变化 |
|---|---:|---:|---|
| `2048×2048`（`16,384` patch） | `5,514.6 ms` | **`4,769.1 ms`** | 端到端 TTFT **`-745.5 ms` / `-13.5%`**；纯 ViT **`-28.1%`（`1.39×`）**；Gate 2 一次为 `4,672.8 ms`，相对 `b69` 的 `10,835 ms` 为 **`-56.9%`** |
| `3072×3072`（`36,864` patch，2 块 `81 MiB` RDMA） | `16,933.5 ms` | **`13,351.4 ms`** | 端到端 TTFT **`-3.58 s` / `-21.2%`**；Gate 2 一次为 `13,641.5 ms` |
| `1024×1024`（`4,096` patch `< 8192`） | `1,231.9 ms` | **`1,233.9 ms`** | **`0.0%`**——低于门槛的路径未被触碰，差异属于测量噪声 |
| 锁步 LRU 命中（`2048²`） | `4,766.6 ms` | **`2,911.0 ms`** | 同像素第二次编码在双机上都跳过 TP2 ViT |
| 非对称开关（`Rank 0 = OFF`、`Rank 1 = ON`） | — | `5,412.2 ms`，`200 OK` | **零死锁**——8 字节决议解开了不一致 |

### 17.4 Track 4 —— 对齐上游 `#1938` 保留测试

Step 24 用 `turn_reused` / `frontier_used` 取代了单一 `reused_at` 标志，并把 `PressureOrder()` 拓宽为 6 元组，这改变了上游 `#1938` 保留测试所断言的行为。[`tests/cache/retention_test.cpp`](../../tests/cache/retention_test.cpp) 现在与该契约对齐：准入、按**准入字节**老化的宽限期、恢复真正触达 frontier 的优先级，以及 RAM 压力下的淘汰顺序。`cache_retention_test` 报 **`43/43 PASS`**，`mem_ledger_test` **PASS**，平台为 Linux / `gfx1151`。

### 17.5 两项新的已验证负结果（证伪定律 `#10` 与 `#11`）

1. **贪心自适应 `Spec-K`（在低接受率的 `48K story` 上 `K = 6 -> 2`）—— `-1.0%` 更慢，已回退**。假设是：Step 21 那只对采样生效的自适应控制器可以简单扩到纯贪心——与随机采样不同，贪心验证在**同一 `T` 区间内**不会改变输出分布，因此在低接受率散文上收窄草稿宽度看上去是免费的。实际上它因两个彼此独立的原因而不免费。
   - **性能**：实测 `28.63 tok/s` 对 `28.91 tok/s`（**`-1.0%`**）。`K = 2` 得到 `T = 3`、`K = 6` 得到 `T = 7`，两者都压在同一个 `T <= 8` 的权重带宽验证地板上（约 `36 ms`），所以更窄的草稿省不下任何验证时间，却放弃了那些真正划算的 `3–6` token 偶发连击。
   - **正确性**：`T = 3` 与 `T = 7` 属于不同的验证 `T` 区间，跨过这条边界会改变累加树形状，足以移动精确贪心哈希。一项“性能优化”如果偷偷重设确定性哈希门禁的基线，那么无论多快都不该上线。
   - **结论**：贪心固定为 `K = 6`；相关注释现直接写在 [`runner.cpp`](../../src/models/hy4_flash/runner.cpp) 的 `bare_greedy` 分支上方，使后续不读到它就重复提出不容易。
2. **运行期 `prepare_prefill` 在 Hy4 `48K` GPU 预填期间并发 `GrowAhead(2 GiB)` —— `-34%` / `+17.0 s` 更慢，已回退**。想法是把（现已预提交 `4.00 GiB` 的）剩余增长藏到一段长预填背后。在 Strix Halo 上这恰好是“藏不住”的反例。
   - **性能**：`1,515.6 tok/s` 掉到 `1,000.0 tok/s`（**`-34%`**，同一个 `48K` 块上 **`+17.0 s`**）。
   - **根因**：统一内存 KFD 上的 `hipMemCreate` / `hipMemMap` / `hipMemSetAccess` 要拿 MMU notifier 锁，并对正在被在线 GPU 核频繁遍历的页表制造 **UTCL2 shootdown**，进而触发 GPU 队列**抢占**。预填并没有与分配重叠，而是排在它后面卡住，而且每次都丢掉在飞的 wave。
   - **结论**：只保留 §17.2 的**空闲启动期** `4.00 GiB` 预提交。贴着在线预填做运行期增长彻底出局。

### 17.6 `v0.5.3` 最终五道门禁汇总

| 门禁 | `v0.5.3`（`b75-step25-ttft-tpvit`） | 说明 |
|---|---|---|
| 双机冷启动 | **`61.71 s`**（`64.61 s` 时输出 `READY`） | Rank 0 `15.75 s` / **`3,058 MiB/s`**，Rank 1 `52.52 s` / `917 MiB/s`；`backing_prepared = 4.00 GiB`（`743 / 730 ms`）；L2 恢复 **`0.375 s`** 恢复 **`67.35 GB`** / **`91,284`** 条目，`discarded = 0`；RDMA `288 MiB` 已 `mlock`，`VmFlags: lo dc` |
| 门禁 1 —— 确定性哈希 | **`4/4` 精确一致** | `6f6094b2c58153a6`、`bde5b43a5e7985b2`（`63.9 tok/s`）、`b5b55958bb9d84e9`（磁盘 TTFT `329.8 ms`）、`f666668cbdeaa821`（磁盘 TTFT `222.1 ms`）；主干 `Q4_K_M` 零改动 |
| 门禁 2 —— 全协议回归 | **`49/49 PASS`，耗时 `64.0 s`** | `verify-harness-b7.py`，`essay decode = 40.99 tok/s`；目前最快的一次全量跑 |
| 门禁 3 —— 冷预填 | **`1,433.8 / 1,431.1 tok/s`** | `16K`（`prefill_tps = 1,448.1`）/ `48K`（`prefill_tps = 1,467.5`，单跑峰值 `1,515.6`） |
| 门禁 4 —— 并发与混合 | 热 `6×48K` **`155.2 tok/s`** · `conc 6` **`231.8 tok/s`** · `mixed` **`1,176.4 tok/s`** | `warm_p50 / p95 = 0.38 / 0.39 s`、`turn_p50 / p95 = 2.9 / 3.1 s`、`decode_med = 31.2`、`itl_p95 = 86 ms`、`wall = 9 s`、`cached = 100%`；`conc 6` `ttft_max = 0.05 s`；`mixed` `15.2 s`、`mixed_passes = 7` |
| 门禁 5 —— 空闲功耗 | **`15.65 W`**（最低 `13.08 W`）/ **`13.64 W`**（最低 `13.00 W`） | 双机，**0** 次新增 GPU 缺页，**0** 次开关翻转 |

对 `v0.5.3` 的诚实读法是：**延迟**画像变了、**吞吐**画像没变。磁盘命中 TTFT 降了一个数量级，热 `p50` 降 `20.8%`，`conc 6` 的 `ttft_max` 降 `3.2×`；而冷预填（`48K` 下 `1,431.1` 对 `1,481.1 tok/s`）与热 `6×48K`（`155.2` 对 `153.4 tok/s`）的变动都落在跑间波动范围内。Step 25 买到的是响应性，不是每秒 token 数——§17.5 的两条否决正是为了让这一点保持成立。

---

## 18. Step 26（`v0.6.0` · `b76-step26`）：12 会话融合解码池、可选 `Q8_0` MLA KV 套件、100% 无损宽树/PLD 投机与 INT8 重叠 TP2 ViT

Step 26 是第一个直接抬高**服务宽度**的步骤。三条轨道并行推进，且每条都有独立开关：

1. **Track 1 —— 规模宽度**：解码控制面、DFly2 槽位元数据与融合 MLA 块核全部从 `6` 会话拓宽到 `12`，并落地一套完整的零溢出 `Q8_0` MLA KV 套件（`40` 个核），以**可选** `HY4_KV_Q8=1` 开关提供 `5 × 512K` 超长上下文与 `-47%` 磁盘检查点。
2. **Track 2 —— 投机宽度**：移除 n-gram 检索里那个“死掉”的 `mlen < 8u` 上限，用 Rank-0 共享语料让跨轮续写免费，并把树默认形状拓宽到 `16` 节点 / `6` frontier——全部 **100% 无损**、哈希精确。
3. **Track 3 —— 视觉**：ViT 的逐 group-64 对称 INT8 TP2 AllReduce 与真正重叠的 `StartPartial` / `FinishPartial` 流水，外加 `320×64` 的 `FusedAttentionHy4WmmaV4`，把 `2048²` / `3072²` 图像 TTFT 降到 `-5.7%` / `-8.8%`，且零 OCR 退化。

本步同时记录 **证伪定律 #12**：`Q8_0` MLA KV **不能**做默认，因为量化 `c_kv` 是这个引擎里唯一一处 `rel_l2 ~ 4e-3` 并不免费的位。完整分析在 §18.1.6，也是生产默认仍然是 100% 无损 FP16 的原因。

### 18.1 Track 1 —— 12 会话融合池（`sessions 6 → 12`）与可选 `Q8_0` MLA KV 套件

#### 18.1.1 控制面与池拓宽（[`tp_control.cpp`](../../src/cli/serve/tp_control.cpp)）

1. **`kMaxBatchMembers 8 -> 16`**，`tp_control_test` 同步改为校验 `17` 成员的拒绝路径并通过。
2. **`kMaxBatchSessions` / `kDflyMaxSessions 6 -> 12`**，`kDflyBatchRows = 96`，`batch_draft_ids_` 按 `kMaxBatchSyncWords = 792` 预留，`SupportedPlans` 拓宽到 `2..12`，`batched_multi_token_decode_max_width = 12`、`max_yield_decode_width = 12`。
3. **效果**：十二个并发会话现在共享一次融合多 token 解码，而不是溢出到第二个 batch step——这正是 `conc 12` 从“排队型负载”变成“吞吐型负载”的原因。

#### 18.1.2 那十行元数据拓宽赚回了自己的成本（`[8] -> [12]`）

`Hy4DflyMlaMeta` 与 `Hy4DflySlotMeta`（[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp)、[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)、[`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp)）原本按六会话定尺寸。两者都拓到十二后，`DflyMlaBlockKernel` 与 `dfly_slot_prep_batch_kernel` 在 FP16 路径上也能继续**融合**跑到十二会话，而不是退化成逐会话循环，而且不花任何寄存器：

| 核函数 | `VGPR` | `VSP` | `SSP` | `SCR` | 会话上限 |
|---|---:|---:|---:|---:|---:|
| `DflyMlaBlockKernel` | `177 / 178` | **`0`** | **`0`** | **`0`** | 至 `12` |
| `dfly_slot_prep_batch_kernel` | `13` | **`0`** | **`0`** | **`0`** | 至 `12` |

仅这十行改动就使 FP16 路径变动为：

| FP16 负载（同启动 ABBA） | `sessions 6` / `[8]` 元数据 | `sessions 12` / `[12]` 元数据 | 变化 |
|---|---:|---:|---:|
| `12×48K` 聚合 | `226.9 tok/s` | **`257.1 tok/s`** | **`+13.3%`** |
| `conc 12` 聚合 | `360.2 tok/s` | **`385.9 tok/s`** | **`+7.1%`** |
| `6×48K` 聚合 | `182.4 tok/s` | **`190.1 tok/s`** | **`+4.2%`** |

#### 18.1.3 零溢出 `Q8_0` MLA KV 套件（[`hy4_mla_q8kv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp)）

新的核文件以 `-O3 -g0` 且**不带** `-ffast-math` 编译，**40/40** 个核全部审定为 `VSP=0, SSP=0, SCR=0`：

1. **`Hy4Q8KvRow` 恰好 `672 B = 42 × uint4`**：`qs[512] @ 0`（`16` 组、每组 `32` 个对称 `int8`）、`scales[16] @ 512`（逐组 FP32 缩放）、以及**精确 FP16** 的 `kpe[64] @ 544` 尾巴（该部分**不**量化）。`672 B` 相对 `1,152 B` 的 FP16 行是 **`-41.7%`**。
2. **`Hy4DflyMlaMeta12`** 把拓宽后的十二会话表带进 Q8 路径，使草稿器与主干读同一份融合布局。
3. **`hy4_q8kv_test`** 报 `HY4_Q8KV_OK`，`cos = 0.999986–0.999993`、`rel_l2 = 3.6–5.2e-3`，并且证明 `kpe[64]` 尾巴与 `CompactTreeKvQ8Kernel` **逐位精确**——不该漂移的部分确实没漂。

#### 18.1.4 SP2 + Q8 预填全链路接通（[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）

`hy4_sp2_pack_attn` / `hy4_sp2_unpack_attn` 现在以**不透明 `uint4` 分块**传输 MLA 载荷，`sp2_kv_w = 336` 个 `__half` 单元（`336 % 8 == 0`，因此每个分块在双机上都 16 字节对齐）。由于打包行是 `672 B` 而非 `1,152 B`，MLA `q_pack` 的 RDMA 量下降 **`-41.7%`**，而冷 `48K` 预填仍保持 **`1,539.9 tok/s`**——Q8 布局在预填侧不付任何代价。

#### 18.1.5 layout-6 检查点格式：精确的 SWA 窗口裁剪（[`cache_adapter.hpp`](../../src/models/hy4_flash/cache_adapter.hpp)、[`cache_adapter.cpp`](../../src/models/hy4_flash/cache_adapter.cpp)）

layout `6` 把全注意力 MLA 行存为 `672 B` 的 Q8 行，并在身份标识后加 `-q8kv` 后缀，因此 layout-6 文件永远不会被当成 layout 5 误读。更大的收益来自 SWA 窗口分量现在裁剪到**一个活窗口**：`4,607 -> 512` 行，与 `lo_t = max(lo, p - window + 1)` 完全一致——也就是说这个裁剪是**逐位精确**而不是近似（恢复出的窗口可证明产出相同的注意力输入）。

| layout-6 检查点效果 | `layout 5`（FP16） | `layout 6`（Q8 + 裁剪） | 变化 |
|---|---:|---:|---:|
| `50K` 检查点大小 | `999 MB` | **`529.3 MB`** | **`-47.0%`** |
| `512K` 全上下文并发槽位 | `3` | **`5`** | **`+67%`** |
| `50K` 磁盘恢复 TTFT | — | **`183.0 ms`**（恢复 `172.6 ms`） | `story` 续写哈希逐位一致 `5da759d0f79ca987` |
| `12×48K` 聚合（Q8 KV） | `257.1 tok/s`（FP16） | **`259.6 tok/s`** | `+0.9%` |
| `37K` needle-in-a-haystack（`10%` / `50%` / `90%` 深度） | — | **`3/3` PASS** | 三项全部 `>1,500 tok/s` |

#### 18.1.6 诚实结论——为何 `Q8_0` KV 是可选 `HY4_KV_Q8=1` 而非默认（证伪定律 #12）

在真实的端到端 [`verify-harness-b7.py`](../../benchmarks/verify-harness.py) 上，对 `c_kv[512]` 做逐 `32` 对称 `Q8_0` 量化（`rel_l2 ~ 4e-3`）通过 **`46/49`**，并带来三项回归：

| `Q8_0` MLA KV 回归（`verify-harness-b7.py`） | FP16 默认 | `HY4_KV_Q8=1` | 根因 |
|---|---|---|---|
| 焦橙色 `RGB(200, 60, 20)` BMP/GIF（2 项） | `'Red'` | **`'Rust'`** | `c_kv` 上 `rel_l2 ~ 4e-3` 足以把临界的颜色名推移 |
| 严格 `json_schema` 高思考档 | `673` 字符 | **`978 .. 1,130` 字符** | 推理变长后与 Track 2 的宽 PLD 叠加，溢出 `max_tokens=256` |
| 非 SP2 `mixed-bench` | `1,169.3 tok/s` | **`939.3 tok/s`**（**`-20%`**） | `MlaPrefillQ8FastKernel` 按 `16 头 × 1 token` 分块，而 `SwaPrefill128` 是 `8 头 × 16 token` |

而 100% 无损 FP16 配 `--sessions 12` 与融合的十二会话 DFly2，可以轻松装下 `12 × 48K`——`23.4 GB` 共享状态里只占 **`~7.6 GiB`**——且在真正关键的形状上**更快**：

| 生产选择（`v0.6.0`、`--sessions 12`、零 `/tmp/hy4-no-*`） | `HY4_KV_Q8=1` | **FP16 默认** | 变化 |
|---|---:|---:|---:|
| `conc 12` 聚合 | `312.3 tok/s` | **`385.9 tok/s`** | **`+23.6%`** |
| `12×48K` 聚合 | `259.6 tok/s` | **`257.1 tok/s`** | `-1.0%` |
| `6×48K` 聚合 | — | **`190.1 tok/s`** | — |
| 全协议回归 | `46/49` | **`49/49 PASS`**，耗时 `62.4–64.4 s` | 3 项回归对 0 项 |
| 既有 `64 GiB` `layout 5` L2 缓存 | 作废 | **100% 保留** | 仅在开启时才用 layout-6 |

因此 `Q8_0` KV 干净地保留为可选，经 `HY4_KV_Q8=1`（或 `/tmp/hy4-kv-q8`）开启后换取 `5 × 512K` 全上下文槽位与 `-47%` 磁盘检查点；默认仍是 FP16，它既无损，又在 `conc 12` 上更快。

### 18.2 Track 2 —— 100% 无损宽树（`16/6`）、`15` token PLD bypass、Rank-0 `SharedNgramCorpus`、采样 PLD 与混合批量 PLD

#### 18.2.1 移除 `LookupPromptNgram` 里的死代码 `mlen < 8u` 上限（[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）

1. 该上限静默禁用了 `>= 8` 的高置信**零 DFly2 PLD bypass**：最长的 n-gram 匹配被算出来后又被丢掉。拓到 **`24u`** 后，bypass 最长可达 **`15`** 个 token。
2. **非对称开关永不失步**：`k1_extra = 26` 是**固定**的 RDMA 包形状，所以一侧开着 bypass、另一侧关着，交换帧依然完全一致。
3. `pld_max_k` 由 [`runner.cpp`](../../src/models/hy4_flash/runner.cpp) 传入，线性验证也不再被截断到 `k`——被 bypass 的链按其真实长度验证，而不是被悄悄缩短。

#### 18.2.2 Rank-0 `SharedNgramCorpus`

1. **`262,144` token 的环形缓冲**，`uint64_t` 槽位时间戳，**`~4.3 MiB`**，只在 Rank 0，**零 RDMA**。
2. `IngestContinuation` 在 prompt 分块之间、在树/线性/批量提交之间无缝续灌，因此语料看到的是每个会话一条连续 token 流，而不是一堆互不相连的碎片。
3. 会话边界与图像边界以哨兵 `-1` 灌入，使跨边界的 n-gram 匹配在构造上不可能发生。
4. `ScopedSpecVerifyFlag`（RAII）标记验证窗口，使语料灌入不会与投机验证竞争。

#### 18.2.3 采样 PLD、更宽的树默认值与混合批量 PLD

1. **采样单流 PLD bypass** 通过 `SampleVerifier` 对 `temperature > 0` 解锁，于是采样请求也拿到与贪心相同的零草稿器快路径——仍然精确，因为 bypass 只是**草稿**，拒绝采样逻辑未变。
2. **更宽的树默认值**（`kMaxTreeFrontier 4 -> 6`、`max_tree_nodes 12 -> 16`、`max_frontier 4 -> 6`）提高了每轮可验证分支数，且不触碰草稿器。
3. **混合批量 PLD** 在 `RunDecodeBatch` 中跳过带 `HasConstraint()` 的成员（严格 `json_schema` / 语法），因为受语法强制的成员不能收到自由形式的 n-gram 草稿；整个决议每个 batch step 只花一次 **4 字节 `SyncRank0Int`**。

#### 18.2.4 同启动 ABBA，全部 100% 无损

| `v0.6.0` Track 2（同启动 ABBA，100% 无损） | 基线 | `b76-step26` | 变化 |
|---|---:|---:|---:|
| 首轮散文 | `35.5 tok/s` | **`35.6 tok/s`** | 100% 字符一致，`0` 回归 |
| `4K 64`（冷 -> 语料热） | `55.6 tok/s` | **`146.2–149.0 tok/s`** | **`2.71×–2.76×`**，精确哈希 `6f6094b2c58153a6` |
| `4K 256`（冷 -> 语料热） | `63.9 tok/s` | **`77.0` / `120.1 tok/s`** | **`+20.5%`** / **`2.00×`**，精确哈希 `bde5b43a5e7985b2` |
| `48K story` 语料热 | `27.9 tok/s` | **`60.1 tok/s`** | **`2.15×`** |
| 代码编辑 `temp=0.0` | `83.3 tok/s` | **`103.0 tok/s`** | **`+23.6%`**，100% 字符一致 |
| 代码编辑 `temp=0.7` | `74.9 tok/s` | **`103.2 tok/s`** | **`+37.8%`**（冷语料 `83.0 tok/s`） |
| `6×` 并发代码编辑 | `130.3–132.5 tok/s` | **`136.3–138.0 tok/s`** | `+4.5%` |

`4K 64` 与 `4K 256` 的语料热数字才是诚实的头条：重复的对话前缀是从 Rank-0 环形缓冲里回忆出来的、**零**草稿器工作，而精确贪心哈希没有移动。

### 18.3 Track 3 —— INT8 逐 group-64 重叠 TP2 AllReduce 与 `FusedAttentionHy4WmmaV4`（`320×64`）

#### 18.3.1 ViT 逐 group-64 对称 INT8 交换（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）

| ViT TP2 交换包 | BF16 | **INT8 逐 group-64** | 变化 |
|---|---:|---:|---:|
| 每 patch 字节数 | `2,304 B` | **`1,232 B`** | **`-46.5%`** |
| 组成 | `576 × BF16` | `1,152 × int8 + 18 × FP32 缩放 + 8 B 对齐填充` | 16 个对齐组 |

1. **`PackF32ToInt8Group64Hy4`** 审定为 `VGPR=10, SGPR=10, SCR=0`。
2. **`AddInt8PairBiasResidualHy4`** 审定为 `VGPR=13, SGPR=14, SCR=0`，并用显式的 `MaterializeFp32` **击穿 `-ffast-math` 的 FMA 合并**，因此 `rank0 + rank1` 严格可交换，且无论到达顺序如何，归约结果在双机上都 **0 位差异**。
3. **两半 `StartPartial` / `FinishPartial` 流水**真正重叠：前半还在飞时后半就已打包并投递；同时带异常排空守卫与分块回退，使部分失败会退化成旧的串行交换而不是死锁。

#### 18.3.2 `FusedAttentionHy4WmmaV4<kOutStride, 320>`

| ViT 注意力核 | 瓦片 | Waves / 线程 | `VGPR` | `SGPR` | `LDS (B)` | `SCR` |
|---|---|---:|---:|---:|---:|---:|
| `FusedAttentionHy4WmmaV3`（Step 23） | `256×64` | `16` / `512` | `242` | `23` | `35,072` | **`0`** |
| **`FusedAttentionHy4WmmaV4`**（Step 26） | **`320×64`** | **`20` / `640`** | **`217`** | **`17`** | **`38,144`** | **`0`** |

1. **每工作组 `320` 个查询行**把每瓦片的两次屏障摊到比 V3 多 25% 的查询上，`20` 个 wave（`640` 线程）仍是每 CU 一个工作组。
2. **相对 V3 逐位一致**：对标量参考 `cos = 0.9999971`，即瓦片改动只动调度。
3. **`rocprofv3` ABBA 下注意力快 `7.9–8.1%`**。另两个候选瓦片实测后被击败：`256×64` 只得 `+2.1%`、`128×64` 只得 `+4.9%`，因此发布 `320×64`。

#### 18.3.3 双机 RDMA 实机同启动 ABBA（冷 ViT、LRU OFF、`cache_prompt=false`）

| 单图 ViT TTFT（同启动 ABBA） | `BASE_B75` | `V4_ONLY` | **`FULL_T3`** | 端到端变化 | ViT 编码+RDMA 变化 |
|---|---:|---:|---:|---:|---:|
| `2048×2048` | `4,715.0 ms` | `4,658.2 ms` | **`4,445.8 ms`** | **`-269.2 ms` / `-5.7%`** | **`-15.3%`** |
| `3072×3072` | `13,506.6 ms` | `12,973.4 ms` | **`12,319.3 ms`** | **`-1,187.3 ms` / `-8.8%`** | **`-16.7%`** |

`2048²` 发票 OCR 图像的质量校验：形状、颜色、发票号、总额、行项目与价格**全部 100% 精确**抽取。27 层嵌入对 BF16 报 `cos = 0.9987 / rel_l2 = 5.1e-2`（BF16 为 `1.1e-2`），**零 OCR 精度损失**——这里的 INT8 压缩的是**传输**载荷，不是模型。

### 18.4 五道生产门禁汇总（`v0.6.0` · `b76`、`--sessions 12`、零 `/tmp/hy4-no-*`）

| 门禁 | `v0.6.0`（`b76-step26`） | 说明 |
|---|---|---|
| 冷启动 | **`READY 64 s`**（两次门禁跑为 `63.85` / `59.91 s`） | 启动预留 `4.00 GiB`（`733 / 716 ms`）；L2 恢复 **`283 ms`** 恢复 **`67.49 GB`** / **`92,581`** 条目，`discarded = 0`；RDMA `Locked: 147456 kB × 2`，`VmFlags: lo dc` |
| 门禁 1 —— 确定性哈希 | **`4K 64` `6f6094b2c58153a6`**（`55.6 tok/s`）、**`4K 256` `bde5b43a5e7985b2`**（`77.0 tok/s`）、`50K` 磁盘命中 TTFT `338 / 233 ms` | 主干 `Q4_K_M` 零改动，KV 默认 FP16 |
| 门禁 2 —— 全协议回归 | **`49/49 PASS`，耗时 `62.4–64.4 s`** | [`verify-harness-b7.py`](../../benchmarks/verify-harness.py)；目前最快的一次全量跑 |
| 门禁 3 —— 冷预填 | **`1,520.9 tok/s`**（`16K`，`prefill_tps = 1,523.5`）· **`1,514.3 tok/s`**（`48K`，`prefill_tps = 1,515.7`、`decode = 63.6 tok/s`） | 双项均高于旧的 `1,431–1,448` 区间 |
| 门禁 4 —— 并发与混合 | `conc 12` **`385.9 tok/s`**（`32.2`/流、`ttft_max = 0.09–0.11 s`）· `conc 6` **`240.5 tok/s`**（`40.1`/流）· `12×48K` **`257.1 tok/s`**（`decode_med = 27.4`、`warm_p50 = 0.77 s`、`itl_p95 = 109 ms`、`turn_p50 = 3.6 s`）· `6×48K` **`190.1 tok/s`**（`decode_med = 41.6`、`warm_p50 = 0.39 s`、`itl_p95 = 84 ms`、`turn_p50 = 2.2 s`）· `mixed-bench` **`1,095.3–1,169.3 tok/s`** | 十二会话融合池 |
| 门禁 5 —— 健康、功耗与单测 | `/health` ok、`/ready` ready、watchdog 活跃；空闲 PPT **`14.26 W`**（最低 `12.10 W`）/ **`15.15 W`**（最低 `14.04 W`）；**0** 次 GPU 故障；`tp_control_test` + `cache_retention_test`（`43/43`）+ `mem_ledger_test` + `hy4_q8kv_test` 全部 PASS；Step 26 审计的 **`65/65`** 个核均 `VSP=0, SSP=0, SCR=0` | 双机 |

**逃生开关**：`HY4_NO_STEP26`（整步）、`HY4_NO_STEP26_PLD`、`HY4_NO_STEP26_CORPUS`、`HY4_NO_STEP26_WIDETREE`、`HY4_NO_STEP26_BATCH_PLD`、`HY4_NO_STEP26_KVQ8`，以及 `/tmp/hy4-no-step26*` 哨兵文件，外加可选的 `HY4_KV_Q8=1` / `/tmp/hy4-kv-q8` 组合。

对 `v0.6.0` 的诚实读法是：这是自 `b67` 以来第一个抬升**聚合吞吐**而非延迟的步骤——`conc 12` 与 `12×48K` 在融合池上都创下历史新高，冷预填回到并超过 Step 22–25 的区间，Track 2 让重复对话在哈希完全一致的前提下快 `2×–2.8×`。Step 26 刻意**没有**做的一件事是把 `Q8_0` KV 变成默认——§18.1.6 的 `46/49` 就是原因，它作为一条证伪定律被写进算子指南，而不是被埋起来。

---

## 19. Step 26 边界加固（`v0.6.1`–`v0.6.2`）与 Step 27（`v0.6.3` · `b79-step27-conc-ttft`）：并发 TTFT、多请求预填合批与 96 行自适应校验

### 19.1 TP2 边界与多模态死锁治理（`v0.6.1` `b77`、`v0.6.2` `b78`）

在进一步压缩并发 TTFT 前，两次维护版本关闭了所有已观测的 TP2 边界竞态：
1. **`v0.6.1`（`b77-step26-hardening`）**：将 `SyncTpVitDecision` 从 2 扩至 3 个 float（`enable`、`cache_hit`、`use_int8_ar`），使单机非对称关闭 INT8 ViT 时双机安全退回锁步 BF16；对称信任 Rank 0 广播的 `pld_bypass_used` 链长上限（`kMaxPldChain = 15`）；将真实草稿宽度回传至 `runner.cpp`（`max_acceptance_pct <= 100.00%`）；单流 PLD 旁路同样排除 `has_grammar`；新增每 `State` `corpus_buf` 暂存（`>= 32` token 刷入）消除批处理语料围栏碎片；在 `TpControlChannel::Handshake` 加入启动期 `state_abi` 一致性校验（`-q8kv` 后缀）。
2. **`v0.6.2`（`b78-step26-tp2-2048fix`）**：根除 `2048×2048`（`12 MiB` 原始 RGB）由 Rank 0 发往 Rank 1 触发的 TCP 控制通道死锁（原因为握手后未清除 `SO_SNDTIMEO = 30 s` 且 Rank 1 顺序阻塞在执行线程：将缓冲扩至 `16 MiB`、`ClearIoTimeouts` 同时清除收发超时、半帧错误立即 `Interrupt()`，并为 Rank 1 增加独立读线程 + `64` 条 / `256 MiB` 有界 FIFO）；以 `Hy4Engine::HasVisionPrompt` 在双机对称拦截视觉请求进入 `PrefillBesideDecode`，确保视觉提示恒走普通 `Prefill` 完成嵌入注入与 M-RoPE；修复 `Ibrverbs::StartPartial` 中 `jobs_pending_` 无符号下溢。

### 19.2 Step 27（`v0.6.3` · `b79`）：多请求预填合批、即时首 token 预览与 96 行自适应校验

| 轨道 | 核心机制 | 关键文件 |
|---|---|---|
| **多请求预填合批** | `TpInstructionOp::kPrefillBatch = 23`（协议 `kVersion = 25`）、`StepPrefillBatch` 合并最多 `12` 条等待提示（`<= 1,024` tok/条、`<= 2,048` 总行）、`Hy4Engine::PrefillBatchMulti` 同遍为所有完成切片算 `OutputHead` logits | `tp_control.*`、`tp_executor.*`、`text_generation_scheduler.cpp`、`engine.cpp`、`runner.cpp` |
| **即时首 token 预览与 SRPT** | `PublishImmediateFirstTokenPreview` 在预填完备瞬间发首 token（并禁止持有预览的请求搭车 `StepPrefillBesideDecode`）；`Policy::Next` 优先末 token（`remaining <= 1`）及最短可单遍完成提示；`mixed_prefill_final_token` 在混合步原地收尾 | `policy.cpp`、`text_generation_scheduler.cpp`、`engine.cpp`、`runner.cpp` |
| **96 行批量校验与 FP16 头** | `kMaxVerifyRows` / `kMaxBatchVerifyRows` / `kBatchMetaMaxTokens` / `HeadArgmaxScratch::kMaxTokens` 由 `64 -> 96`（`<= 64` 行分块 `hy4_head_argmax`，**`PRIV=0/VSP=0/SSP=0`**），`C >= 6` 按会话 EMA 自适应 `K ∈ {2,3,4,6}`；`batch_mode && T >= 128` 启用 `_out_half` FP16 头并将批处理 NPU 阈值从 `512 -> 256` | `hy4_ops.hpp`、`hy4_f16_mm.hip.cpp`、`engine.cpp`、`runner.cpp` |
| **长上下文批量 DFly2 Tap 修复** | 修复 `PrefillBatchRows` 覆盖 `state->dfly_tap_rows = 1` 的存量缺陷，完整保留 `pos >= 2048` 批量校验的稀疏索引单元 | `engine.cpp` |

**同启 ABBA（`b79-step27-conc-ttft`，`HY4_SESSIONS=12`，隔离语料消融，100% 无损，`4/4` 逐位一致，`49/49 PASS` 耗时 `64.9 s`）：**

| 场景 | 基线（`OFF`） | **`b79`（`ON`）** | 变化 |
|---|---:|---:|---:|
| **Steady `C=12`**（`~62 in / 256 out`） | TTFT P50 `3,331 ms` / 聚合 `129.5 tok/s` | **TTFT P50 `811 ms` / 聚合 `141.5 tok/s`** | **`-75.7%`（`4.11×`）** / **`+9.3%`** |
| **32K 热 Agent `C=12`**（`99.9%` 命中） | TTFT P50 `3,960 ms` / 聚合 `109.2 tok/s` | **TTFT P50 `1,322 ms` / 聚合 `120.8 tok/s`** | **`-66.6%`（`3.00×`）** / **`+10.6%`** |
| **1K 冷突发 `C=12`**（`256 out`） | TTFT P50 `16,836 ms` / 聚合 `77.7 tok/s` | **TTFT P50 `6,296 ms` / 聚合 `89.2 tok/s`** | **`-62.6%`（`2.67×`）** / **`+14.8%`** |
| **混合 `4× 交互 + 1× 16K 冷`** | 交互 TTFT `1,044 ms` / 16K `25,625 ms` | **交互 TTFT `433 ms` / 16K `25,008 ms`** | **`-58.5%`（`2.41×`）** / `-2.4%` |

---

## 20. Step 28（`v0.6.4`–`v0.6.5` · `b80`–`b81`）：`batch_mode` SP2、4K 合批、突发异步恢复、ZLIB V2 + `4,607` 弹性视觉与边界加固

### 20.1 落地轨道（100% 数学无损）

1. **Track 1 —— `batch_mode` SP2 流水与 4K 纯突发合批**：将 `use_sp2_pipe`（`T >= 256`，RDMA/计算重叠）扩展至 `batch_mode`（`PrefillBatchMulti` 与 `PrefillBesideDecode`，经 `SyncRank0Flag` 锁步），复用 `b_rope_pos_`、线性 `sp2_kv_all_` + 分 run SWA/MLA 散写、分 run 稀疏/稠密 `_out_half` 注意力与 DFly2 tap，并按 `state_runs` 精确预分配 `EnsureIndexerScores`（避免混合 `512K` 与短冷突发时永久暴涨 `2.1 GiB` 显存）；将无解码器时 `StepPrefillBatch` 纯突发预算扩至单条 `2,048` / 总计 `4,096` 行（并发解码旁保持 `2,048` 行）。
2. **Track 3 —— 无损 ZLIB 视觉格式 V2（48 KiB 快速探针）与 `<= 4,607` 弹性单块**：新增 `kHy4ImageContextFormatV2 = 2`（`>= 4,096 B` 采用 `Z_BEST_SPEED` DEFLATE，`2048²` 缩小 **35.8×** `12.58 MB -> 351 KB`、`3072²` 缩小 **36.0×** `28.31 MB -> 786 KB`；`>= 256 KiB` 大图先做上/中/下 `3 × 16 KiB` 可压缩性探针，高熵噪声在 `< 1 ms` 内直退原始载荷 `codec = 0`）。保持 `ChunkTokens() == 4096`（`;chunk=4096` L2 缓存键 100% 兼容）并遵守下调的 `HY4_CHUNK_TOKENS < 4096`，同时将默认预填暂存扩至 `4,608`、`ElasticChunkTokens()` 限制在 `min(4608, SwaRows() = 4607)`，使冷态 `2048²`（`4,189–4,201` tok）单遍完成。
3. **Track 4 —— 零溢出 `routed_f16_64` 与无 Scratch `routed_f16_wide`**：通过 `KLoop<..., kLazyWeight=true>` 清零全部 `6/6` 生产 Q4K/Q6K `routed_f16_64_kernel` 变体的 `VSP=43..85` 溢出（微基准 `1.23×–1.81×` 且逐位一致；生产分派保留更快的 `kind=128`），并以工作组一致 `if (t < live)` 清零全部 `9/9` `routed_f16_wide_kernel` 变体的 `PRIV=416`（`410` 条 scratch 指令）与 `6` 条编译告警。
4. **Track 5 —— 突发并行异步 L1 RAM 恢复 + 上游 TP2 租约与 Step 27 Indexer-96 修复**：空闲多请求突发自动启用 `AcquireDeferred` + `PollRestoring` 并行 SDMA RAM 恢复；修复 `TpMirroredRunner` 遗漏 `CreateComponentCacheResourcesForSessions` 覆写与 `TpExecutor` 未透传 `state_count` 的上游缺陷（双机 `event_leases` 从 `64 -> 217`，彻底消除 12 路热突发传输池耗尽与健康检查点误隔离）；修复 `SelectBatchMultiImpl` 在 `T=65..96` 的守门（`kPruneMaxMultiTokens = 96`，`65/65` 核 `PRIV=0/VSP=0/SSP=0`）；加固 `hy4-tp2.sh` 双轨配对 `RDMA_DEV=auto`（数字排序、`ACTIVE` 端口态、同 PCI 设备及连续双轨 GUID 后缀）。
5. **Track 6（`b81`）—— 原生零溢出 `F16` `output.weight` / `draft_head` 支持与 TP2 安全回退守卫**：社区转换的 GGUF 常将 `output.weight` 存为 `F16` 而非 `BF16`，旧版 `MakeQ8Mirror` 会跳过 `F16` 且 `hy4_head_top2` 拒绝 `F16` 导致首条短请求即抛出 `hy4_head_top2 tp failed` 拖垮 TP 集合。本次新增零溢出 `hy4_f16_to_q8_0`（`VGPR=89`、`VSP=0/SSP=0/PRIV=0`）使 `HY4_DRAFT_Q8=1` 将 `F16` 头镜像为 `Q8_0` + `dfly=Q4_K` 全速运行，修复 `MakeQ4KFromQ8Mirror` 非 `Q8_0` 输入返回空张量，并在 `hy4_head_argmax`（`tok=1..96`、`VSP=0/SSP=0/PRIV=0`）与 `hy4_head_top2`（单卡 + TP2、`VSP=0/SSP=0`）内新增原生 `F16Stage` WMMA，同时为 TP2 `HeadTop2Rows`/`DflyDraftTree`/`DflyDraftBatchTree` 加上 `HeadTop2Supports` 守卫（即使冷门量化头也能安全回退 `DenseMatmulN` 而非拉垮 TP 集合）、将 `F16` MTP `gate_exps` 路由至 `MoeBf16`，并在 `PrefillChunk` 与 `MoE()` 接入 `qfn_mmq_{q4_K,q5_K,q6_K,q8_0}_moe_raw`（`MmqMoeRaw`），在不影响 `Q4_K`/`Q6_K` 快路径的前提下兼容社区 `Q5_K_M`/`Q4_K_S` GGUF。已在 `gfx1151` GPU 精度单测全项通过（`hy4_f16_to_q8_0` 最大误差 `2.19e-3`，`hy4_head_argmax(F16)` `tok=1/6/17/65/96`、`hy4_head_top2(F16)` 单卡+TP2 `tok=1/6/16`，以及 `qfn_mmq_q5_K_moe_raw` `gate`/`down` `T=1/7/32` + `qfn_mmq_moe_vec(Q5_K)` `T=1` `cos >= 0.9999906`、`0` NaN 全绿）。
6. **诚实门禁 —— 第十三条负向结论（`C=2..6` 批内小树默认关闭）**：共享 DFly2 5 层主干 + `hy4_head_top2` 使每轮接受数提升 `+10%..+26.5%`（`4/4` 逐位一致），但串行逐会话树 MLA + KV 压缩 + 树 Indexer 提交使净吞吐回退 `-0.9%..-3.9%`（贪心）/ `-5.8%`（采样）。默认**关闭**（`HY4_STEP28_BATCH_TREE=1` 可选，`b81` 已同步加固 `BatchTreeDecision::path_nodes[16]`、`SyncBatchTreeDecisions`、`apply_partial_pld` 上限与 `CanDflyBatchTree()` 集合同步）。

### 20.2 同启 ABBA（`b80-step28`，`HY4_SESSIONS=12`，隔离语料与 PLD）

| 场景 | `ALL_OFF`（`HY4_NO_STEP28=1`） | **`ON`（默认）** | 变化 |
|---|---:|---:|---:|
| **W2：32K 热 Agent `C=12`**（4 路 ABBA） | TTFT P50 `1,724.0 ms` / P95 `1,728.1 ms` | **TTFT P50 `1,372.7 ms` / P95 `1,376.0 ms`** | **`-20.4%`（`-351.3 ms`）**（`T5` `-9.5%`、`T1` `-5.6%`） |
| **W3：1K 冷突发 `C=12`** | P50 `5,481.5 ms` / P95 `11,306.8 ms` / 聚合 `56.2` | **P50 `5,039.5 ms` / P95 `8,244.2 ms` / 聚合 `64.2`** | **`-8.1%` P50 / `-27.1%` P95（`-3.06 s`） / `+14.2%` 聚合** |
| **W4：混合 `4× 交互 + 1× 16K 冷`** | 16K `20,793.7 ms` / 交互 `373.9 ms` / ITL P95 `682.9 ms` | **16K `18,834.9 ms` / 交互 `336.2 ms` / ITL P95 `619.0 ms`** | **`-9.4%`（`-1.96 s`） / `-10.1%` / `-9.4%`** |
| **W1：稳态 `12×0` 解码** | `152.1 tok/s`（单路 `14.4`） | **`157.6 tok/s`**（单路 `14.8`） | **`+3.6%`** |
| **冷态 `2048×2048` 视觉**（`4,201` tok） | `4,381.8 ms`（`4,096 + 105`，raw） | **`4,257.1 ms`**（单块，ZLIB V2） | **`-124.7 ms`（`-2.8%`）**，`3072²` 传输 `-74.5 ms`，`match=True` |

### 20.3 发布门禁汇总（`v0.6.4` `b80` 与 `v0.6.5` `b81-step28-fixes`）

- **门禁 1–2（`verify-harness-b7.py` 与逐位一致）**：**`49/49 PASS`** 耗时 **`61.8 s`**（`b80`）/ **`65.5 s`**（`b81` Step 28 边界加固双机实测，`essay decode = 41.55 tok/s`）；冷文本贪心 `4/4` 逐位一致（`6f6094b2c58153a6`、`bde5b43a5e7985b2` 实测于 `b80`，`b81` 新增的 `F16` 头与 `Q5_K` MoE 分支对 `BF16` 头 / `Q4_K`/`Q6_K` 快路径零侵入）；`2048²` 单块视觉逐位一致且 `1024²` 不可压缩噪声图（`3.14 MiB`）快速探针直退 raw 正常返回（`1.448 s`）；可选 `HY4_STEP28_BATCH_TREE=1` `C=2` 贪心与 `T=0.7` 采样冒烟 `0` 错误。
- **门禁 3–4（吞吐与并发）**：`16K` 冷预填 `1,495.0 tok/s`、`48K` 冷预填 `1,478.9 tok/s`、`12×0`（`256` tok、`HY4_THINK=off`）`311.4 tok/s`、`mixed parallel 2×32K` `792.2 tok/s`（`67` 次混合步）。
- **门禁 5（单测、ELF 与健康态）**：`hy4_flash_vision_prompt_test`、`cache_retention_test`（`43/43`）、`mem_ledger_test`、`tp_control_test` 全绿；`65/65` `hy4_indexer` 与 `15/15` 审定 `routed_f16_64`/`wide` 核全 `PRIV=0/VSP=0/SSP=0`；双机 `event_leases=217`、`Locked: 147456 kB × 2 (lo dc)`、`READY 65 s`、双机零错误、看门狗在线。

---

## 21. Step 29（`v0.7.0` · `b82-step29`）：混合负载投机骑乘、无损 `layout 7` FP16 SWA 裁剪、融合批内树校验与 ViT 注意力 V5

### 21.1 落地轨道（`v0.7.0`，100% 数学无损）

1. **Track 1 —— 混合负载投机骑乘与自适应混合公平性（默认开启）**：把 `TextMixedDecode::max_tokens` 打包进 `TpInstruction::BatchMember::token`（`src/ext/text.hpp`、`src/cli/serve/text_model_runner.{hpp,cpp}`、`src/cli/serve/tp_executor.cpp`），使骑乘宽度在 TP2 协议线上**零破坏、rank-0/rank-1 摘要完全一致**，同时 `TextRunnerPool::PrefillBesideDecode` 在派发前校验 `out.selections.size() <= row_limit`。引擎侧（`src/models/hy4_flash/runner.cpp`）`PrefillBesideDecode` 为每个骑乘者草拟 `1 + k_i` 行：rank-0 批量 PLD（`LookupBatchPld`）+ DFly2 `DraftBatchNext`，上限 `Hy4Engine::kMaxVerifyRows = 96`（活阈值 `HY4_MIXED_RIDER_K` / `/tmp/hy4-mixed-rider-k`，默认 `5`），并通过 `SyncRank0Int` + `SyncBatchSpec` 修复双机偏斜，最终按精确贪心规则（`keep = position + 1 + accepted`）无损校验。调度侧（`src/sched/policy.cpp`、`src/cli/serve/text_generation_scheduler.cpp`）把默认 `BesideDecodersSlice` 由 `512` 拓宽到 `768`（逃生开关 `HY4_NO_STEP29_MIXED_SCHED` / `/tmp/hy4-no-step29-mixed-sched`），启用自适应 `prefer_decode_rounds`（`step_ms >= 350 ms ? 2 : 1`，活覆盖 `/tmp/hy4-mixed-decode-rounds`），并在步日志中输出 `rider_toks=`。
2. **Track 2 —— 默认无损 FP16 512 行 SWA 检查点裁剪（`layout 7`）与 `15 s` 持久化去抖动（默认开启）**：`kCheckpointLayoutFp16Trim = 7`（`src/models/hy4_flash/cache_adapter.{hpp,cpp}`、`engine.{hpp,cpp}`、`runner.cpp`）**只**裁剪 SWA 窗口分量（`4,607 -> 512` 活跃行，`rows_per_chunk = 512`），全注意力 MLA 行仍保持 100% 无损 FP16（`1,152 B/行`）。它携带 `-swatrim` 的 `state_abi` 一致性后缀，可与旧 `layout 5` 及可选 Q8 `layout 6` 完全隔离启动（`[hy4] step26 kv_mode=f16 mla_row_bytes=1152 swa_window=512 swa_trim=1 max_batch_sessions=12`）。`src/cli/serve/component_text_cache.cpp` 把持久化让出窗口由 `2 s` 延长到 `15 s`（`HY4_NO_STEP29_PERSIST`，活覆盖 `/tmp/hy4-persist-yield-ms`），并把内存压力跳出阈值从 `3/4` 提高到 `7/8`（`87.5%`）。
3. **Track 3 —— 融合多会话批内树校验与提交（已落地，可选 `HY4_STEP28_BATCH_TREE=1`，**默认关闭**——诚实门 #14）**：三个新的零溢出核替代原先逐会话串行树路径——`hy4_mla_prefill_tree_multi_f16[_out_half]`（`hy4_mla_fused.hip.cpp`）、`hy4_compact_tree_kv_batch_f16`（`hy4_layer.hip.cpp`）与 `hy4_indexer_commit_tree_batch`（`hy4_indexer.hip.cpp`），由 `hy4_ops.hpp` 导出、`engine.cpp` / `runner.cpp` 驱动、`hy4_ops_test.hip` 守门。
4. **Track 4 —— ViT 注意力 V5（`FusedAttentionHy4WmmaV5`，默认开启）**：`src/models/hy4_flash/vision_encoder.hip` 增加 8 个 VGPR 的全局 K/V 寄存器预取与 `seg`-major `sVt` 暂存（`key = tid % 64, seg = tid / 64`，消除 9 路 LDS bank 冲突），并把循环底部 `__syncthreads()` 保持为无条件，从而在 `VGPR=234` 下完整保住 `38,144 B` LDS。
5. **附带边界修复 —— 约束解码语料隔离**：`DflyDraftTree(..., bool allow_pld = !has_grammar)` 阻止跨会话 `SharedNgramCorpus` 片段在服务器长跑后以 `sync_pld_mode=1` 嫁接进语法约束（`json_schema` / `tools`）的草稿树。

### 21.2 Track 1 —— 混合负载同启 ABBA（`mixed-bench.py parallel 4 1024 16384`）

`18,315` 冷提示 token 并行 `4` 个交互解码器：

| 指标 | 基线（`v0.6.5` / Track 1 OFF） | **Step 29 默认（`768` 切片 + `2` 轮解码 + 投机骑乘）** | 差值 |
|---|---:|---:|---:|
| 冷预填 | `684.2–697.1 tok/s`（`26.3–26.8 s`） | **`782.4–805.3 tok/s`**（`22.7–23.4 s`；门禁 3 复测 **`831.5 tok/s`**，`22.0 s`） | **`+14.9%`** |
| 4 流解码 | `18.7–25.3 tok/s`（每流 `4.7–6.3`） | **`38.5–41.0 tok/s`**（每流 `9.6–10.2`） | **`+57% .. +81%`** |
| 混合步数 | `36–39`（`rider_toks = 4–5`） | **`24`**（每个 `~750 ms` 步 `rider_toks = 16–24` 个已校验 token） | 步数 `-35%`，每步 token `3.2×` |

**帕累托扫描（同启动，均带 `+spec` 骑乘）：**

| 切片 + 轮数 | 冷预填 | 4 流解码 | 每流 |
|---|---:|---:|---:|
| `768` + `1` 轮 + spec | **`868.0 tok/s`** | `28.6 tok/s` | `7.2` |
| `1024` + `1` 轮 + spec | **`898.6 tok/s`** | `25.7 tok/s` | `6.4` |

默认仍取 `768` + 自适应轮数：更宽切片换来预填吞吐，代价正是解码公平性，而这恰好是自适应 `prefer_decode_rounds` 控制器在运行时动态权衡的部分。

### 21.3 Track 2 —— `layout 7` 检查点载荷与持久化让出 ABBA

| 检查点上下文 | `layout 5` 载荷 | **`layout 7` 载荷** | 差值 |
|---|---:|---:|---:|
| `~4K`（`4,197` tok） | `221.7 MB` | **`88.0 MB`**（`84.0 MiB`） | **`-60.3%`**（每检查点省 `-133.7 MB`，`16 GiB` 内存 / `64 GiB` NVMe 可多容纳约 `2.5×` 的 `4K` 会话） |
| `~8K`（`8,711` tok） | — | **`154.9 MB`** | **`-47.5%`** |
| `~16K`（`18,315` tok） | — | **`318.5 MB`** | **`-30.6%`** |
| `~32K`（`32,768` tok） | — | **`531.1 MB`** | — |
| `~48K`（`51,317` tok） | — | **`824.8 MB`** | **`-14.6%`** |

**同启 ABBA（`51,869` token 冷预填，持久化队列活跃，`4/4 resident=1`）：**

| 配置 | 第一次 | 第二次 | 均值 | 差值 |
|---|---:|---:|---:|---:|
| OFF（`2 s` 让出） | `1,497.3 tok/s` | `1,447.2 tok/s` | `1,472.3 tok/s`（`36.10 s`） | 预填中段 fsync 掉档 `-4.5%`，`3–4` 次中段发布 |
| **ON（`15 s` 让出）** | **`1,514.9 tok/s`** | **`1,510.3 tok/s`** | **`1,512.6 tok/s`** | **均值 `+2.74%` / 尾部保护 `+4.5%`，省 `-1.02 s`，方差 `0.3%`，`max_yield = 15,001 ms`** |

### 21.4 Track 3 —— 融合批内树零溢出核与语料隔离 ABBA

| 核函数 | `gfx1151` ELF 审计 | 说明 |
|---|---|---|
| `hy4_mla_prefill_tree_multi_f16[_out_half]` | `MlaPrefillFastKernel<true,true>`：`VGPR=169..174, SGPR=32..40, LDS=10,240 B, PRIV=0, VSP=0, SSP=0`；`MlaPrefillKernel<true,true,8>`：`VGPR=176..185, SGPR=28..38, LDS=27,904..37,056 B, PRIV=0, VSP=0, SSP=0` | 面向 `T <= 96` 校验行的融合多会话树掩码 MLA |
| `hy4_compact_tree_kv_batch_f16` | `VGPR=8, SGPR=24, LDS=0, PRIV=0, VSP=0, SSP=0` | 惰性 8 槽 `3,760 B` 元数据环，全部会话一次发射 |
| `hy4_indexer_commit_tree_batch` | `store`：`VGPR=7, SGPR=22, LDS=0, PRIV=0`；`pool`：`VGPR=20, SGPR=33, LDS=2,048 B, PRIV=0` | 惰性 8 槽 `11,872 B` 元数据环 + 2 次连续 D2D iv/ig 暂存拷贝 |

`hy4_ops_test` 的 `TestStep29BatchTreeOps` GPU 对拍返回 **`HY4_OPS_OK`**，融合路径与串行路径在稠密、稀疏、稠密/稀疏混合、环回绕、多层 KV 压缩与 Indexer 池提交上均为 **0-bit diff**。

**同启语料隔离 ABBA（`C=6`，前缀预热）：**

| 工作负载 | Linear | SerialTree | **FusedTree** |
|---|---:|---:|---:|
| `C=6 4K` 贪心（code） | `115.7 tok/s`（`acc/rnd 1.50`） | `114.9`（`-0.67%`，`1.85`） | **`116.5`（对 Serial `+1.43%`，对 Linear `+0.75%`）** |
| `C=6 4K` 采样（story，`t=0.7`） | `83.4`（`0.56`） | `76.8`（`-7.91%`，`0.64`） | **`79.9`（`clean=80.8`，对 Serial `+4.0%..+5.2%`，对 Linear `-3.1%..-4.2%`）** |
| `C=6 48K` 采样（story，`t=0.7`） | `78.9`（`0.52`） | `74.5`（`-5.56%`，`0.62`） | **`74.9`（对 Serial `+0.46%`，对 Linear `-5.12%`）** |

**诚实门（已验证负结果 #14，详见算子指南 §11.1）**：融合通过消除发射开销稳稳胜出串行树 **`+1.4% .. +5.2%`**，但把目标校验行数从 `T=30`（`<=32` 单瓦片区制）翻到 `T=54` 会让每次校验多花约 **`+11%`**，而低接受率的采样故事只能多出 `+6.6%` 的每轮 token，无法摊平这部分成本。因此融合路径**只要 `HY4_STEP28_BATCH_TREE=1` 被开启就默认生效**，而默认本身仍为**关闭**。

### 21.5 Track 4 —— `FusedAttentionHy4WmmaV5`（默认开启）

- **ELF 审计（`gfx1151`）**：**`VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`**，对比 V4 的 `VGPR=217, LDS=38,144 B, PRIV=0`——预取与暂存改写付出 17 个 VGPR，换回 9 路 LDS bank 冲突，且屏障保持无条件以避开循环锁存分裂（负结果 #15，见算子指南 §11.1）。
- **逐位一致**：`hy4_vision_check` 在 `992×992`、`1024×1024`、`2048×2048` 上相对 V4 均为 **0-bit diff**（`max_abs=0.000e+00`，`0 NaN`）。
- **`rocprofv3`，单 GPU，仅 27 层 `2048²` 注意力**：`1,612.6 -> 1,435.6 ms`（**`-11.0%`**）。
- **真实 GPU 独立微基准（`PrefTr_Q320` vs V4）**：`1024²` TP2 `49.7 -> 44.8 ms`（`-9.9%`），`2048²` TP2 `777.3 -> 671.1 ms`（`-13.7%`），`3072²` TP2 `3,709.5 -> 3,259.1 ms`（**`-12.1%`**，`-450 ms`）。

**无污染双机实机同启 ABBA（`8/8 clean=True`，`ans='Green'`）：**

| 工作负载 | V4 | **V5** | 差值 |
|---|---:|---:|---:|
| `2048×2048` 冷 TTFT | `4,205.0 ms` | **`4,074.3 ms`** | 端到端 **`-130.7 ms` / `-3.11%`**（相对 `v0.4.0` 的 `10,837 ms` 为 `-62.4%`，相对 `v0.6.5` 的 `4,654 ms` 为 `-12.5%`；LRU 命中 `2,685.7 ms`） |
| `3072×3072` 冷 TTFT | `12,295.8 ms` | **`11,778.0 ms`** | 端到端 **`-517.8 ms` / `-4.21%`** |
| `1024×1024` | 冷 `1,215.8–1,269.5 ms` | **`917.4 ms`** LRU 命中 | 冷态区间不变，LRU 备忘保持 |

### 21.6 `v0.7.0` 五道门禁汇总（`b82-step29`）

| 门禁 | `v0.7.0` 结果 | 说明 |
|---|---|---|
| **门禁 1 —— 质量与哈希** | **`4/4` 标准贪心哈希逐位一致**（`6f6094b2c58153a6` 冷 `58.0 tok/s` / `layout 7` 缓存 `152.9 tok/s`、`16 ms` TTFT；`bde5b43a5e7985b2` 冷 `76.6` / 缓存 `140.5 tok/s`、`19 ms` TTFT） | `verify-harness-b7.py` **`48/49 PASS`，耗时 `68.8 s`**；严格 `json_schema` 在 `!has_grammar` 修复后干净通过。唯一剩余用例（`tools multi-turn roundtrip`）在 `default` 与 `HY4_NO_STEP29=1` 下逐字节一致：`reasoning_effort=high` 时它在 `max_tokens=512` 处差 4 个 token 落不到 `"24°C"`，把 `max_tokens` 提到 `600` 后干净地在 `555` token 收尾并给出 `24 °C / Sunny` |
| **门禁 2 —— 冷预填** | `4K` **`1,459.6 tok/s`**（`2.965 s`）、`16K` **`1,498.7 tok/s`**（`11.440 s`）、`48K`（`50,115` tok）**`1,515.7 tok/s`**（`33.064 s`） | 88 算子 XDNA2 NPU 卸载叠加 Track 2 更长的持久化让出，继续压在 `118 W` 物理墙上 |
| **门禁 3 —— 解码与并发** | `1×4K code 256` **`64.1 tok/s`**、`1×48K code 256` **`50.8 tok/s`**（历史新高）、`1×48K story 256` `28.7`；热 `12×0` **`301.0 tok/s`**（`ttft_max=0.16 s`，每流 `25.1` 零抖动）、热 `12×48K` **`220.4 tok/s`**（`ttft_max=0.65 s`，每流 `19.0–22.0`）、热 `6×48K` 不同随机种子 `109.7 tok/s`（`ttft_max=0.26 s`）、混合 `4×1024 + 16K 冷` 预填 `782.4–831.5 tok/s` + 4 流解码 `38.5–41.0 tok/s`（每流 `9.6–10.2`） | 混合场景由 Track 1 的骑乘与自适应混合公平性支撑 |
| **门禁 4 —— 视觉** | `1024²` 冷 `1,216–1,270 ms` / LRU 命中 `917 ms`；`2048²` 冷 **`4,074.3 ms`** / LRU 命中 `2,686 ms`；`3072²` 冷 **`11,778.0 ms`** | `FusedAttentionHy4WmmaV5` + 逐 group-64 INT8 双机交换 |
| **门禁 5 —— 稳定性与功耗** | 冷启动 `READY 65–70 s`（Rank 0 权重 `16.10 s` / `2,991 MiB/s`）、`swa_window=512 swa_trim=1`、双机 `Locked: 147456 kB × 2 (lo dc)`、双机日志 `0` 错误、稳定空闲功耗 `13.08 W` / `16.02 W`、看门狗在线、零残留 `/tmp` 标志 | `sched_policy_test`、`tp_executor_test`、`hy4_ops_test`（`HY4_OPS_OK`）、`hy4_vision_check`（`0-bit diff`）与 Step 29 调度测试全部 PASS |

**逃生开关**：`HY4_NO_STEP29`、`HY4_NO_STEP29_MIXED_SPEC`、`HY4_NO_STEP29_MIXED_SCHED`、`HY4_NO_STEP29_SWA_TRIM`、`HY4_NO_STEP29_PERSIST`、`HY4_NO_STEP29_FUSED_TREE`、`HY4_NO_STEP29_VIT_V5`（以及对应的 `/tmp/hy4-no-step29*` 哨兵文件，加上活覆盖 `/tmp/hy4-mixed-rider-k`、`/tmp/hy4-mixed-decode-rounds`、`/tmp/hy4-persist-yield-ms`、`/tmp/hy4-prefill-slice`）。

---

## 22. Step 30（`v0.8.0` · `b83-step30`）：`UseArF16` 96 行校验上限、`Bf16GemmWmmaHy4V2` 融合尾 ViT GEMM、`hy4_head_top4` 与物理收紧采样 Top-4 树，以及两条诚实可选回滚

Step 30 把预算集中花在四个独立位置：一处静默的精度回退、一处发射边界、以及两处尚未被证伪的假设。两条轨道**默认开启**且保持 100% 逐位一致，另外两条因同启动 ABBA 数据为负而**默认关闭**、退入诚实门。Step 1–29 的任何内容都没有被替换。

### 22.1 四条轨道总览（`v0.8.0`，100% 数学无损）

| 轨道 | 默认 | 作用面 | 核心改动 | 实测结果 |
|---|---|---|---|---|
| **1A —— `UseArF16` 96 行校验上限** | **开启** | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)（`UseArF16()`） | `kArAttnOut` / `kArLatent` 上限严格从 `64 * hidden` 抬到 `96 * hidden` | `conc 12` **`+8.1%`**（`253.6 -> 274.2 tok/s`）；`4K-64` / `4K-256` 标准哈希 100% 逐位一致；零额外内存 |
| **1B —— DFly2 `Q4_K` 主干镜像** | 关闭（`HY4_DFLY_Q4K=1`） | 草稿器权重加载 + TP2 分片 | 5 层稠密主干在线 `Q8_0 -> Q4_K` 量化（`434.5 MiB/rank`） | `code 512` `+0.9%`，但 `story 512` **`-1.7%`**、`4K code 256` **`-3.9%`**、`conc 12` **`-3.1%`** -> 第十六条证伪定律 |
| **2 —— `hy4_head_top4` 与收紧采样树** | **开启** | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)、[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp)、[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)、[`runner.cpp`](../../src/models/hy4_flash/runner.cpp) | 新增零溢出 `hy4_head_top4` + `TIGHT_1.0` 采样树（`max_nodes=5`、`max_frontier=4`、`k=3`） | `temp=0.7` **`+1.7%`**、`temp=0.9` **`+1.0%`**；512 专家屋脊线解释了宽树为何停滞 |
| **3 —— XDNA2 NPU Arena-2（`207` 算子）** | 关闭（`HY4_STEP30_NPU_ARENA2=1`） | [`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp)、[`npu_offload.*`](../../src/models/hy4_flash/npu_offload.cpp) | 第二个 `1,296.00 MiB` 权重 BO + 两个零溢出尾核 | 每个被卸载算子均输给 GPU 重叠（`-6.7%..-15.9%`）；保持默认**关闭**可省下 `1,296 MiB/rank`（共 `2.53 GiB`）主机内存与 `~290 ms` 上传 -> 第十七条证伪定律 |
| **4 —— `Bf16GemmWmmaHy4V2`** | **开启** | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | `128×128×32` 寄存器预取 GEMM + 6 种融合尾 | `rocprofv3` GEMM+EPI **`-25.7%`**，各尺寸全 `0-bit diff`，在机 TP2 `2048²` `-72.7 ms` / `3072²` `-89.4 ms` |

### 22.2 轨道 1A —— `UseArF16` 96 行校验上限（默认开启，[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）

1. **缺陷**：`UseArF16()` 仍把 `kArAttnOut` 钳在 `64 * 3072`、`kArLatent` 钳在 `64 * 1536`——这是旧 `kMaxVerifyRows = 64` 的遗留。Step 27 已把校验宽度拓到 `96` 行，于是 `C = 12` 批量解码在校验第 `65..96` 行时会静默退回 FP32 AllReduce，为每个校验批的最上面三分之一付一整遍 FP32 暂存。
2. **精确的哈希边界**：粗暴放宽到 `T = 255` 会改变标准 `4K-256` 贪心哈希（`bde5b43a5e7985b2 -> 08966225a139f205`），因为该提示的尾块正好是 `T = 254`（`2048 + 2048 + 254`），从 FP32 翻到 FP16 AllReduce。这是合法但**可观测**的数值重设，发布门禁不允许。
3. **精确修复**：上限严格从 `64 * hidden` 抬到 `96 * hidden`（`kArAttnOut` 为 `96 * 3072`、`kArLatent` 为 `96 * 1536`，与 `kMaxVerifyRows = 96` 对齐）。`T = 97..255` 的预填尾部继续走 FP32，`T <= 10` 完全不动，因此累加树在所有原本逐位一致的位置仍然逐位一致。
4. **同启动 ABBA**（干净无语料 `12×0` 256 token `code`）：

| 配置 | 第 1 次 | 第 2 次 | 均值 | 墙钟 | 差值 |
|---|---:|---:|---:|---:|---:|
| OFF（`/tmp/hy4-no-step30-ar-f16`） | `254.8 tok/s` | `252.3 tok/s` | `253.6 tok/s` | `12.12 s` | — |
| **ON（默认）** | **`274.2 tok/s`** | — | **`274.2 tok/s`** | **`11.20 s`** | **`+8.1%` / `+20.6 tok/s`** |

5. **正确性**：标准 `4K-64`（`6f6094b2c58153a6`）与 `4K-256`（`bde5b43a5e7985b2`）保持 **100% 逐位一致**，且该改动 **零** 额外 RAM/VRAM（只是把两个布尔判定的边界挪了一格）。

### 22.3 轨道 4 —— `Bf16GemmWmmaHy4V2` 寄存器预取 + 6 种融合尾（默认开启，[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）

1. **`Bf16GemmWmmaHy4V2<VitGemmEpilogue>`**：新的 `128×128×32`、8 wave GEMM，`LDS = 20,480 B`，把最后一个 K 瓦片剥到寄存器（K 预取）并**不带任何条件屏障**；以模板参数区分六种尾，使投影在同一次发射内完成：
   - `kPlainF32`（0）——纯 GEMM。
   - `kBiasGeluBf16`（1）——`ffn_up` 偏置 + GELU，BF16 输出。
   - `kBiasBf16`（2）——仅偏置，BF16 输出。
   - `kBiasResidualF32`（3）——单机 `attn_out` / `ffn_down` 的偏置 + FP32 残差。
   - `kInt8Group64`（4）——用**宽度 16 蝶形**归约直接写出 `1,232 B` 的 TP2 INT8 AllReduce 包，**完全不经过 F32 全局内存往返**。
   - `kBiasErfGeluBf16`（5）——`mm.0` 投影所需的精确 erf-GELU。
2. **V1 逐字节保留为回退**：`Bf16GemmWmmaHy4`、`ActivateHy4`、`BiasResidualHy4` 与 `PackF32ToInt8Group64Hy4` 全部不动，可通过 `HY4_NO_STEP30_VIT_GEMM` / `/tmp/hy4-no-step30-vit-gemm` 触达；`use_gemm_v2` 被加入 `EmbeddingCacheKey`，因此翻转开关绝不会命中陈旧嵌入。
3. **ELF 零溢出审计（`gfx1151`）**：尾模式 `0、1、2、3、5` 全为 **`VGPR=156, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**；模式 `4`（`kInt8Group64`）为 **`VGPR=180, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**。
4. **对拍（`hy4_vision_check`，V2 vs V1）**：`992²`（`3,047,424` floats）、`1024²`（`3,244,032` floats）、`2048²`（`12,779,520` floats）全部返回 **`bit_diffs=0, max_abs=0.000e+00, cos=1.000000000`**。
5. **单机 `rocprofv3`，`2048²`**：

| 阶段 | V1 | **V2** | 差值 |
|---|---:|---:|---:|
| GEMM | `558.55 ms` | **`500.66 ms`** | — |
| EPI（`ActivateHy4 62.70` + `BiasResidualHy4 52.45`） | `115.15 ms` | **`0.00 ms`**（已融合） | — |
| **GEMM + EPI** | **`673.70 ms`** | **`500.66 ms`** | **`-173.04 ms` / `-25.7%`** |
| ViT 总计 | `2,179.18 ms` | **`1,995.21 ms`** | **`-183.97 ms` / `-8.4%`** |

6. **在机 TP2 同启动 ABBA**（冷态唯一配色 PNG，已扣除 CPU `queue_ms`）：

| 工作负载 | V1 | **V2** | 差值 |
|---|---:|---:|---:|
| `2048²` | `4,215.7 ms` | **`4,143.0 ms`** | **`-72.7 ms`** |
| `3072²` | `11,563.8 ms` | **`11,474.4 ms`** | **`-89.4 ms`**（门禁 1 冷跑 `11,309.8 ms` / `831.2 tok/s`，对比 `v0.7.0` 的 `11,778.0 ms`） |

### 22.4 轨道 2 —— `hy4_head_top4` 与物理收紧采样 Top-4 树（默认开启）

1. **`hy4_head_top4` 零溢出落地**（`hy4_f16_mm.hip.cpp`、`hy4_ops.hpp`、`engine.cpp`、`runner.cpp`、`hy4_ops_test.hip`）：`head_top4_q4k_gemv_kernel<1,2,4,6>` 为 `VGPR=50..76`，`head_top4_bf16_wmma_kernel` / `head_top4_quant_wmma_kernel` 为 `VGPR=89..129`，`head_top4_reduce_kernel` 做成 **4 步无分支交换网络**、`VGPR=32, LDS=8,192 B`。审计 `10/10` 条目全部 `PRIV=0 / VSP=0 / SSP=0`，`TestStep30HeadTop4` 返回 `HY4_OPS_OK`。
2. **严格限定采样解码**：仅当 `uses_random_sampling() && cfg.constraint == nullptr` 时进入，并通过 `SyncRank0Flag` 在 TP2 上达成一致。贪心与语法约束周期永不进入，因此**零**额外 RDMA、**零**哈希影响。
3. **512 专家屋脊线发现（宽树为何被否）**：宽 `N = 16, K = 6` 采样树把接受 token 提高 `+17% .. +65%`、把轮数砍掉 `-11% .. -21%`，吞吐却持平（`32.6 -> 31.4 tok/s`）。原因是逐行专家激活：每条额外校验行拉起 `~7.5` 个新路由专家 × `41` 层 × `3.98 MB` = **每行 `+1.22 GB` LPDDR5X 读取**，即 **`+5.5 ms/行`**。

| 校验行数 | `T=2` | `T=4` | `T=6` | `T=16` |
|---|---:|---:|---:|---:|
| 单步耗时 | `35.3 ms` | `45.2 ms` | `52.0 ms` | `58.5 ms` |

   因此回本要求每个节点的边际命中概率 **`> ~0.18`**，而真实采样流量给不出来。
4. **`TIGHT_1.0`：物理收紧后的默认值**：`max_nodes=5`、`max_frontier=4`、`k=3`、`root_max_gap=1.0`、`branch_max_gap=1.2`、`branch_min_accept=0.22`、`min_accept=0.32`，全部可通过 `/tmp/hy4-sampled-{max-nodes,max-frontier,k,root-gap,branch-gap,min-accept}` 在线调整。
5. **同启动无语料 ABBA**（4 条提示、相同随机种子）：

| 采样配置 | 树 OFF | **Step 30 默认** | 差值 |
|---|---:|---:|---:|
| `temp=0.7, top_p=0.95` | `31.82 tok/s` | **`32.35 tok/s`** | **`+1.7%`** |
| `temp=0.9, top_p=0.95` | `30.94 tok/s` | **`31.24 tok/s`** | **`+1.0%`** |

   零额外内存：树只改变草稿形状，从不改变任何缓冲区大小。

### 22.5 轨道 1B —— DFly2 5 层主干 `Q4_K` 镜像（默认关闭，可选 `HY4_DFLY_Q4K=1` —— 第十六条证伪定律）

1. **做了什么**：把 DFly2 的五层稠密主干（`gate / o / ffn_gate / ffn_up / ffn_down` 以及 TP2 分片）在线量化成 `Q4_K`，`434.5 MiB/rank`，同时原样保留 `Q8_0` 副本，使每次 ABBA 都是同启动、无需重载。
2. **在目标层是无损的**：标准 `4K-64` / `4K-256` 哈希保持不变——草稿器只负责提议，逐位精确的贪心验证器仍然做判决。
3. **但整体仍是净亏**：

| 工作负载 | `Q8_0` 主干 | **`Q4_K` 主干** | 差值 |
|---|---:|---:|---:|
| 单流 `code 512` | `57.51 tok/s` | **`58.04 tok/s`** | **`+0.9%`** |
| 单流 `story 512` | `31.49 tok/s` | `30.96 tok/s` | **`-1.7%`** |
| `4K code 256` | `63.56 tok/s` | `61.08 tok/s` | **`-3.9%`** |
| `conc 12`（对比轨道 1A 开启） | `274.2 tok/s` | `265.7 tok/s` | **`-3.1%`** |

4. **根因**：`Q4_K` 量化噪声轻微降低了草稿接受率；草稿器本身跑在 `T <= 8`、属权重带宽受限，但真正付账的是验证器——接受率的损失把一次廉价的草稿步换成了昂贵的校验行。因此**默认关闭**，可选 `HY4_DFLY_Q4K=1`（覆盖标志 `/tmp/hy4-no-step30-dfly-q4k`）。

### 22.6 轨道 3 —— XDNA2 NPU Arena-2（`207` 算子、`1,296 MiB`；默认关闭，可选 `HY4_STEP30_NPU_ARENA2=1` —— 第十七条证伪定律）

1. **做了什么**：干净地实现第二个 `<= 2 GiB` 权重 BO（`arena2_`，`1,296.00 MiB`）承载 `207` 个算子（`shexp`、`routed_up`、`wq_a`、`wq_b`），在两块 NPU 上以 `286.9–299.0 ms` 上传完成、`0` 错误；另加两个零溢出尾核：`hy4_npu_swiglu_epilogue_f16`（`VGPR=66, PRIV=0`）与 `hy4_npu_linear_add_epilogue_f32`（`VGPR=22, PRIV=0`）。
2. **同启动 `16K` 冷预填 ABBA**（`17,882` token）：

| 配置 | 吞吐 | 差值 | 备注 |
|---|---:|---:|---|
| `ARENA0_BASE` | `1,504.3 / 1,504.0 tok/s`（`11.888 s`） | — | 热稳态 `12.008 s`（`1,489.2 tok/s`） |
| **`SHEXP_ONLY`** | `1,515.7 tok/s` | **`+0.77%`**（首遍） | 各档 `512..2048` 的热稳态 `11.991–12.038 s`（净 `0.0% .. +0.8%`） |
| `ROUTED_UP_ONLY` | `1,264.8 tok/s` | **`-15.9%`** | MoE 之后 GPU 等 NPU |
| `WQA_ONLY` | `1,356.8 tok/s` | **`-9.8%`** | **并且改变了标准 `4K-64` / `4K-256` 哈希**（BFP16 Q-RoPE 敏感） |
| `WQB_ONLY` | `1,403.0 tok/s` | **`-6.7%`** | 等待 NPU |
| `ARENA2_ALL` | `1,328.9 tok/s` | **`-11.7%`** | 四组算子全开 |

3. **为什么赢不了**：GPU 早已把 `shared_expert` 藏在 `kArLatent` RDMA 后面，`shexp_dn` 又在 MoE 之后等 NPU，而 NPU 与 GPU 共用同一个 `120 W` PPT 封装预算——把负载搬到侧面并不创造封装余量。
4. **保持默认关闭（干净可选路径）**：默认关闭可省下 `1,296 MiB/rank`（共 **`2.53 GiB`**）主机内存并跳过 `~290 ms` 首块上传延迟，同时 Arena-0（`2,045 MiB`、88 算子）完全不动。需要实验时可开 `HY4_STEP30_NPU_ARENA2=1`，逐算子控制 `/tmp/hy4-no-step30-npu{,-shexp,-routed-up,-wqa,-wqb}` 与 `/tmp/hy4-npu-{shexp,routed-up,wqa,wqb}-max-rows`。

### 22.7 `gfx1151` ELF 审计 —— `19 / 19` 个新核均为 `PRIV=0, VSP=0, SSP=0`

| 核函数族 | 变体数 | VGPR | LDS | 溢出 |
|---|---|---:|---:|---|
| `Bf16GemmWmmaHy4V2` | `6 / 6` 种尾模式 | `156`（模式 `0,1,2,3,5`）/ `180`（模式 `4`） | `20,480 B` | `PRIV=0, VSP=0, SSP=0` |
| `hy4_npu_swiglu_epilogue_f16_kernel` | `1 / 1` | `66` | `0` | `PRIV=0, VSP=0, SSP=0` |
| `hy4_npu_linear_add_epilogue_f32_kernel` | `2 / 2` | `22` | `0` | `PRIV=0, VSP=0, SSP=0` |
| `head_top4_reduce_kernel` | `1 / 1` | `32` | `8,192 B` | `PRIV=0, VSP=0, SSP=0` |
| `head_top4_q4k_gemv_kernel<1,2,4,6>` | `4 / 4` | `50..76` | `128..768 B` | `PRIV=0, VSP=0, SSP=0` |
| `head_top4_bf16_wmma_kernel` / `head_top4_quant_wmma_kernel` | `5 / 5` | `89..129` | `4,608 B` | `PRIV=0, VSP=0, SSP=0` |

### 22.8 `v0.8.0` 五道门禁汇总（`b83-step30`）

| 门禁 | `v0.8.0` 结果 | 说明 |
|---|---|---|
| **门禁 1 —— 质量与哈希** | **100% 逐位一致**：`4K-64` = `6f6094b2c58153a6`（冷 `55.0 tok/s`）、`4K-256` = `bde5b43a5e7985b2`（冷 `76.4 tok/s`、`ttft = 2.823 s`）；`verify-harness-b7.py` **`48/49 PASS`，耗时 `55.5 s`** | `19/19` 多模态通过、散文 `164.07 tok/s`、`0` 回退；唯一未过项与 `v0.7.0` 是同一个既有的思考长度截断；既有 `layout 7` 磁盘检查点零失效恢复（`11,430` tok 于 `48.7 ms`，`TTFT = 52.0 ms`） |
| **门禁 2 —— 冷预填** | `16K`（`17,882` tok）**`1,534.3 tok/s`**（`ttft = 11.655 s`） | 对比 `v0.7.0` 的 `1,498.7 tok/s` 创新高 |
| **门禁 3 —— 解码与并发** | `1×0 code 512` **`59.9 tok/s`**、`1×0 story 512` **`31.6 tok/s`**、`conc 12` **`299.3 tok/s`**（每流 `25.2`、`ttft_max = 0.64 s`）；采样 `temp=0.7` **`32.35 tok/s`**（`+1.7%`）、`temp=0.9` **`31.24 tok/s`**（`+1.0%`） | 干净无语料 ABBA 承载轨道 1A 的 **`+8.1%`**（`253.6 -> 274.2 tok/s`） |
| **门禁 4 —— 视觉** | `1024²` / `2048²` / `3072²` 全部 PASS 且 V2 对 V1 `0-bit` 差异；在机 TP2 ABBA `2048²` `-72.7 ms`、`3072²` `-89.4 ms`；门禁 1 冷跑 `3072²` **`11,309.8 ms`** / `831.2 tok/s` | 对比 `v0.7.0` 的 `11,778.0 ms` |
| **门禁 5 —— 稳定性** | 冷启动 `READY 72 s`、双机 `Locked: 147456 kB × 2`、双机日志 `0` 错误、`hy4_ops_test`（`HY4_OPS_OK`）与 `hy4_vision_check`（`0-bit diff`）PASS | 零残留 `/tmp/hy4-no-*` 标志 |

**逃生开关（默认开启轨道）**：`HY4_NO_STEP30`、`HY4_NO_STEP30_AR_F16`、`HY4_NO_STEP30_SAMPLED_TREE`、`HY4_NO_STEP30_VIT_GEMM`（以及对应的 `/tmp/hy4-no-step30`、`/tmp/hy4-no-step30-ar-f16`、`/tmp/hy4-no-step30-sampled-tree`、`/tmp/hy4-no-step30-vit-gemm` 哨兵文件），加上活调参数 `/tmp/hy4-sampled-{max-nodes,max-frontier,k,root-gap,branch-gap,min-accept}`。

**可选开关（诚实门下默认关闭）**：`HY4_DFLY_Q4K=1`（覆盖 `/tmp/hy4-no-step30-dfly-q4k`）与 `HY4_STEP30_NPU_ARENA2=1`（逐算子 `/tmp/hy4-no-step30-npu{,-shexp,-routed-up,-wqa,-wqb}` 与 `/tmp/hy4-npu-{shexp,routed-up,wqa,wqb}-max-rows`）。

---

## 23. Steps 31–35（`v0.9.0` · `b89-step35`）：中批次分派悬崖闭合、零切分在途检查点、采样混合骑乘、多模态图像后投机与零页缓存 `O_DIRECT + io_uring` L2 NVMe 恢复

Steps 31–35（`b85-step31` 至 `b89-step35`）闭合了所有剩余的中 `T` 分派悬崖，用单遍在途网格捕获取代切分预填检查点，让采样与语法约束解码器进入混合骑乘路径，解锁视觉 token 之后的树/PLD 投机，并围绕零页缓存 `O_DIRECT + io_uring` 重建 L2 NVMe 恢复。Step 1–30 完整保留；每条默认开启轨道在两个标准贪心哈希上均 100% 逐位一致。

### 23.1 轨道总览（`v0.9.0`，100% 数学无损）

| Step | 默认 | 作用面 | 核心改动 | 实测结果 |
|---|---|---|---|---|
| **31（`b85-step31`）** | **开启** | 中 `T` 分派（`engine.cpp`、`hy4_ops.hpp`）、[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | FP16 头 + WMMA `wv_b` 拓至 `T <= 127`；融合 iHC 拓至 `T <= 96`；`dense_f16` `m3/w3` 三合拓至 `T <= 96` + `wq_b` 对拓至 `T <= 128`；`VitGemmEpilogue::kQkvSplitBf16` 融入 `Bf16GemmWmmaHy4V2` | 中 `T` 最高 **`+4.0%`**；消除全部 `54` 次独立 `QkvSplitHy4`，`rocprofv3` **`-29.74 ms`（`-5.4%`）**、实机 TP2 `2048²` **`-70.8 ms`** |
| **32（`b86-step32`）** | **开启**（SWA multi 可选关闭） | FIFO TP2 检查点捕获（`engine.cpp`）、[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp) | 零切分在途网格检查点（`kPrefillThrough` / `kBeginInPassCapture` / `kEndInPassCapture`）；完整零溢出 `MlaPrefillFastKernel` 分派闭合 | TTFT **`-14.7%`** / **`-12.0%`**（预填 **`+17.1%`** / **`+13.3%`**），恢复 100% 逐位一致；稀疏 MLA **`-28.0% .. -30.7%`**，`kMulti` SWA **`-13.2%`** |
| **33（`b87-step33`）** | **开启**（两条可选关闭） | 混合骑乘（调度/runner）、`component_text_cache.cpp`、`hy4_indexer.hip.cpp`、`hy4_router.hip.cpp`、MoE 预处理 | 采样/约束解码器骑乘 `PrefillBesideDecode`；`WarmDisk` `HostAvailableBytes` + 热检查点 L1 提升；零溢出 `prune_exact_occ_kernel` 与 33-stride `router_topk_lds_kernel` | 活跃解码 **`+5.6%`**（`34.1 -> 36.0 tok/s`）、`max_itl` **`-6.2%`**；RAM 命中 `7.7–11.8 ms` 对比 `35–125 ms`；预填峰值 **`1,566.6 tok/s`** |
| **34（`b88-step34`）** | **开启**（subset head GEMM 可选关闭） | 多模态投机、`hy4_layer.hip.cpp` 词表辅助核、输出头、CLI/服务队列与 L1 借调 | 图像后 `PostImageTreeSafe` + `rope_delta` 提交池化 + 图像跨度 PLD 边界；ViT 64 行切片让出；零溢出 gather/scatter/stitch；`SetNextVerifyLogitRows`；队列自动扩缩与 `24 GiB/rank` L1 借调 | `MM_TREE` 语料预热 **`+79.5%`**（`39.5 -> 70.9 tok/s`）、`MM_CODE` **`+6.4%`** `0`-bit diff；活跃 worst ITL **`-10.5%`**；**`0` HTTP `503`**；L1 RAM **`+50%`** |
| **35（`b89-step35`）** | **开启** | [`direct_io.hpp`](../../src/core/platform/direct_io.hpp)、[`fs.hpp`](../../src/core/platform/fs.hpp)、`src/cache/disk.*`、`src/cache/streaming.cpp`、`tp_peer_store.*`、`tp_executor.*` | `O_DIRECT + io_uring` 注册固定缓冲 I/O（`DirectIoRing`）、36,864 B DMA 对齐、`.bin`/`.tps` 兼容、Rank 1 `8 × 4 MiB` 并行预取 + 4 深 SDMA 流水 | 冷 L2 恢复 **`749.29 -> 293.48 ms`**（**`2.55×`** / `-60.8%`），页缓存 **`1,250.11 -> 0.00 MiB`**，贪心 `0`-bit 一致 |

### 23.2 Step 31（`b85-step31`）—— 中 `T` 无损分派悬崖与融合 ViT `kQkvSplitBf16`

1. **闭合中 `T` 无损悬崖**：FP16 注意力头与 WMMA `wv_b` 由 `T <= 64` 放宽到 `T <= 127`，在 `conc 12` `K=6` `T=84` 上拿下 **`+4.0%`**；融合 iHC 归一化/状态步由 `T <= 48` 放宽到 `T <= 96`（`T=84` **`+1.4%`**）；`dense_f16_kernel` 的 `m3/w3` 三合拓至 `T <= 96`、`wq_b` 对拓至 `T <= 128`（`24/24` 实例 `PRIV=0`，**`+0.5%`**）。
2. **融合 ViT QKV 切分尾**：`Bf16GemmWmmaHy4V2` 新增 `VitGemmEpilogue::kQkvSplitBf16`（`VGPR=205`、`LDS=20,480 B`、`PRIV=0`、**`0`-bit diff**），把切分直接吸收进 GEMM 尾，消除每遍 TP2 ViT 的全部 **`54`** 次独立 `QkvSplitHy4` 发射。`rocprofv3` `2048²` GEMM+QKV 实测 **`-29.74 ms` / `-5.4%`**，实机 TP2 `2048²` 实测 **`-70.8 ms`**。
3. **诚实门可选开关（默认关闭）**：`HY4_STEP31_{MOE,SWIGLU,DFLY_CORR,HEAD,VIT_LN,VIT_MERGER,VIT_V6}=1`；逃生开关 `HY4_NO_STEP31*` 与 `/tmp/hy4-no-step31*`。

| Step 31 ABBA 场景 | 基线 | **Step 31** | 变化 |
|---|---:|---:|---:|
| `conc 12` `K=6` `T=84` 解码 | `T <= 64` 分派 | **`T <= 127` 分派** | **`+4.0%`** |
| `T=84` 融合 iHC | `T <= 48` 分派 | **`T <= 96` 分派** | **`+1.4%`** |
| `dense_f16_kernel` 中 `T` | 仅 pair / `T <= 64` | **`m3/w3` `<=96`、`wq_b` 对 `<=128`** | **`+0.5%`**（`24/24` `PRIV=0`） |
| `rocprofv3` `2048²` GEMM+QKV | `54` 次 `QkvSplitHy4` 发射 | **`kQkvSplitBf16` 融合** | **`-29.74 ms` / `-5.4%`** |
| 实机 TP2 `2048²` ViT | 独立 `QkvSplitHy4` | **`kQkvSplitBf16` 融合** | **`-70.8 ms`** |

### 23.3 Step 32（`b86-step32`）—— 零切分在途检查点与完整零溢出 `MlaPrefillFastKernel` 覆盖

1. **Track 1 —— 零切分在途检查点**：新增 FIFO TP2 操作 `kPrefillThrough`、`kBeginInPassCapture` 与 `kEndInPassCapture`，在一次不切分的 42 层预填过程中捕获中间网格检查点（共享 SP2 多行 HC 广播 + 稠密/稀疏 DFly tap 捕获 + 环预检）。同启动 ABBA 显示 `~1,400` tok 下 TTFT **`-14.7%`（预填 `+17.1%`：`1,100.8 -> 1,288.6 tok/s`）**、`~2,940` tok 下 TTFT **`-12.0%`（`+13.3%`：`1,260.2 -> 1,427.8 tok/s`）**，且在稠密与稀疏边界上恢复 **`100%` 逐位一致**。
2. **Track 2A —— `MLA_FAST` 闭合**：所有剩余 `heads=16` MLA 区间（`T >= 1`，单流与多流）以及 `kMulti` `heads=32` SWA（`T >= 65`）全部路由到零溢出 `MlaPrefillFastKernel`（`VGPR=167..174`、**`42/42` `PRIV=0`**）。直接 GPU ABBA：`pf=72` 稀疏 MLA **`-30.7%`**（`-3.03 ms`），`conc 12` `T=84` 稀疏 MLA **`-28.0%`**（`-4.37 ms`）叠加 `kMulti` SWA **`-13.2%`**（`-0.35 ms`，合计 **`-4.72 ms/step`**），`T=420` MLA **`-17.3%`**（`-0.95 ms`）。
3. **诚实门可选开关（默认关闭 —— 第十八条证伪定律）**：`HY4_STEP32_SWA_MULTI=1` 使用 `SwaPrefill64Kernel<*, true>`（`VGPR=183`、`LDS=55,552 B`、`PRIV=0`），其 `> 32 KiB` LDS 把驻留压到 `1 WG/WGP`，在 `T=3,600` 比 `MlaPrefillFastKernel` 慢 **`+26.9%`**（`6.04` 对 `4.76 ms`）。逃生开关：`HY4_NO_STEP32`、`HY4_NO_STEP32_INPASS`、`HY4_NO_STEP32_MLA_FAST`。

| Step 32 ABBA 场景 | 基线 | **Step 32** | 变化 |
|---|---:|---:|---:|
| 零切分检查点 TTFT（`~1,400` tok） | 切分预填 | **在途捕获** | **`-14.7%`**（预填 `+17.1%`：`1,100.8 -> 1,288.6 tok/s`） |
| 零切分检查点 TTFT（`~2,940` tok） | 切分预填 | **在途捕获** | **`-12.0%`**（`+13.3%`：`1,260.2 -> 1,427.8 tok/s`） |
| `pf=72` 稀疏 MLA | `MlaPrefillKernel` | **`MlaPrefillFastKernel`** | **`-30.7%`**（`-3.03 ms`） |
| `conc 12` `T=84` 稀疏 MLA + `kMulti` SWA | 独立核函数 | **`MlaPrefillFastKernel`** | **`-28.0%`**（`-4.37 ms`）+ **`-13.2%`**（`-0.35 ms`）= **`-4.72 ms/step`** |
| `T=420` MLA | `MlaPrefillKernel` | **`MlaPrefillFastKernel`** | **`-17.3%`**（`-0.95 ms`） |
| 可选 `SwaPrefill64Kernel<*, true>`（`T=3,600`） | `4.76 ms` | `6.04 ms` | 慢 **`+26.9%`**（#18，默认关闭） |

### 23.4 Step 33（`b87-step33`）—— 采样/约束混合骑乘、磁盘到 RAM 热提升与零溢出 `prune_exact_occ` / `router_topk_lds`

1. **Track 1A —— 采样与语法约束混合骑乘**：采样与语法约束解码器现在骑乘 `PrefillBesideDecode[Through]`（混合步资格 `0% -> 100%`）。采样默认 `k=0` 将活跃解码从 **`34.1` 抬到 `36.0 tok/s`（`+5.6%`）** 并把 `max_itl` 从 **`706` 压到 `662 ms`（`-6.2%`）**，贪心骑乘保持 `k=5`；同时加固了混合异常下的 TP2 摘要对称性与停止态 `ChooseGreedy`。
2. **Track 1B —— `WarmDisk` 热提升**：`WarmDisk` 查询 `HostAvailableBytes`（`0.68–2.0 ms`），把磁盘恢复的热检查点提升进 L1 RAM 且不重新排队磁盘写入（`0.79–1.7 ms`，`run_copies` 让出），使后续回合从 `35–125 ms` NVMe 恢复降到 **`7.7–11.8 ms` RAM 命中**。
3. **Track 2A & 3B —— 零溢出核**：`T <= 128` 单次发射融合 MoE 预处理（`pf~86` **`-1.79%`**，`257.29 -> 252.69 ms`）；零溢出 `prune_exact_occ_kernel`（`kGroup=4`，`VGPR 254 -> 189`，`LDS 32 -> 16 KiB`，`launch_bounds(128, 8)`，**`69/69` `PRIV=0`**）与 33-stride 填充的 `router_topk_lds_kernel`（`PRIV 144 -> 0`，`VGPR=16`，`LDS=24 KiB`，**`5/5` `PRIV=0`**），均为 **`0`-bit diff**。`16K` 冷预填峰值达到 **`1,566.6 tok/s`**。
4. **诚实门可选开关（默认关闭）**：`HY4_STEP33_MOE_SMALL=1`、`HY4_STEP33_BATCH_SAMPLED_TREE=1`；逃生开关 `HY4_NO_STEP33*`。

| Step 33 ABBA 场景 | 基线 | **Step 33** | 变化 |
|---|---:|---:|---:|
| 采样/约束混合骑乘下的活跃解码 | `34.1 tok/s`，`max_itl 706 ms` | **`36.0 tok/s`，`max_itl 662 ms`** | 解码 **`+5.6%`** / ITL **`-6.2%`**（资格 `0% -> 100%`） |
| 磁盘恢复后的热回合 | `35–125 ms` NVMe 恢复 | **`7.7–11.8 ms` L1 RAM 命中** | 经 `HostAvailableBytes` 热提升 |
| 融合 MoE 预处理 `T <= 128`（`pf~86`） | `257.29 ms` | **`252.69 ms`** | **`-1.79%`** |
| `prune_exact_occ_kernel` | `VGPR=254`，`LDS=32 KiB` | **`VGPR=189`，`LDS=16 KiB`** | `launch_bounds(128, 8)`，**`69/69` `PRIV=0`**，`0`-bit diff |
| `router_topk_lds_kernel` | `PRIV=144` | **`PRIV=0`，`VGPR=16`，`LDS=24 KiB`** | 33-stride 填充，**`5/5` `PRIV=0`**，`0`-bit diff |
| `16K` 冷预填（Track 2A/3B） | 前期峰值 `1,533.8 tok/s` | **`1,566.6 tok/s`** | 新峰值 |

### 23.5 Step 34（`b88-step34`）—— 图像后多模态树+PLD `+79.5%`、ViT 64 行让出、TP2 半词表拼接 + 子集验证 Logits 与队列/L1 借调

1. **Track 1B —— 多模态图像后投机**：`PostImageTreeSafe` 配合 `rope_delta` 平移 1D 提交池化、图像跨度 `-1` PLD 边界，以及注入后立即释放 `vision_prompt`，解锁视觉 token 之后的 16 节点树投机、批量微树与 PLD。实测：`MM_CODE`（`image + 256`-tok 贪心代码）**`85.4 -> 90.9 tok/s`（`+6.4%`，`0`-bit diff）**，`MM_TREE` 冷态 **`39.5 -> 43.6 tok/s`（`+10.4%`）**、语料预热 **`39.5 -> 70.9 tok/s`（`+79.5%` / `1.79×`）**，4 流 `MM_BATCH_C4` **`101.1 -> 107.7 tok/s`（`+6.5%`）**。
2. **Track 1A —— ViT 64 行切片让出**：`FirstUnencodedImageOffsetInSpan` 在活跃解码器旁让出前缀感知的 `<= 64` token ViT 切片，在未缓存 `768×768` 图像到达时把活跃文本 `worst_itl` 从 **`862.1` 压到 `771.2 ms`（`-10.5%` / `-90.9 ms`）**，并把活跃解码从 **`41.8` 抬到 `51.7 tok/s`（`+23.7%`）**。
3. **Track 2 & 3 —— 零溢出行辅助核与词表头**：`hy4_layer.hip.cpp` 中零溢出 `hy4_gather_rows_f32`、`hy4_scatter_rows_f32`、`hy4_stitch_tp2_vocab_f32`（`VGPR 9..20`、`PRIV=0`）。`M <= 4` 行走 `197.2 MB` 半词表 GEMM + `StartSliced`（`CheckQueued` + `hy4_gate`）+ `hy4_stitch_tp2_vocab_f32`，相对 `483.3 KB` 零填充 `AllReduce` 线路字节减半；`M > 4` 行保持单次 `394.4 MB` 头读取 + 锁页子集 D2H（`SetNextVerifyLogitRows`，D2H **`-83%`**）。另增批量 `OutputHeadBatch` 与栈上 `std::array<TokenId, 20>` 零分配 `CollectLogprobs`（`top_logprobs=20` 时 `49.6 tok/s`）。结果：`6×` 严格 `json_schema` **`123.1 -> 124.8 tok/s`（`+1.4%`）**，`10 greedy + 2 json_schema` **`240.6 -> 241.6 tok/s`**。两阶段 GPU 子集头 GEMM（`HY4_STEP34_SUBSET_HEAD_GEMM=1`）在 `M > 4` 时读取 `197.2 + 394.4 = 591.6 MB`，比单次 `394.4 MB` 读取慢 **`+36%`** -> **第十九条证伪定律**，可选关闭。
4. **Track 4 —— 队列与对称 L1 借调**：`--sessions > 8` 自动扩缩 `max_pending = 2 * sessions`（`24`）与 `max_connections = 44`（`C=36` 与 `48` 请求突发：**`0` 次 HTTP `503`** 对比 `20`–`32` 次）；显式 `16 GiB` `--cache-ram-bytes` 在 Rank 0（`ComponentTextCache`）与 Rank 1（`TpPeerStore::Shed` + `set_shed` 按需还页）对称借调空闲 `StateLedger` 页面至 **`24.0 GiB/rank`（`+50%`）**。逃生开关：`HY4_NO_STEP34*`。

| Step 34 ABBA 场景 | 基线 | **Step 34** | 变化 |
|---|---:|---:|---:|
| `MM_CODE`（`image + 256`-tok 贪心代码） | `85.4 tok/s` | **`90.9 tok/s`** | **`+6.4%`**，`0`-bit diff |
| `MM_TREE` 冷态 | `39.5 tok/s` | **`43.6 tok/s`** | **`+10.4%`** |
| `MM_TREE` 语料预热 | `39.5 tok/s` | **`70.9 tok/s`** | **`+79.5%`（`1.79×`）** |
| 4 流 `MM_BATCH_C4` | `101.1 tok/s` | **`107.7 tok/s`** | **`+6.5%`** |
| 未缓存 `768×768` 旁活跃文本 `worst_itl` + 解码 | `862.1 ms`，`41.8 tok/s` | **`771.2 ms`，`51.7 tok/s`** | **`-10.5%`（`-90.9 ms`） / `+23.7%`** |
| `6×` 严格 `json_schema` | `123.1 tok/s` | **`124.8 tok/s`** | **`+1.4%`**（D2H `-83%`） |
| `10 greedy + 2 json_schema` | `240.6 tok/s` | **`241.6 tok/s`** | `+1.0 tok/s` |
| 可选两阶段子集头 GEMM（`M > 4`） | `394.4 MB` 单次读取 | `591.6 MB`（`197.2 + 394.4`） | 慢 **`+36%`**（#19，默认关闭） |
| `C=36` / `48` 请求突发（`--sessions > 8`） | `20–32` 次 HTTP `503` | **`0` 次 HTTP `503`** | `max_pending=24`、`max_connections=44` |
| L1 RAM 借调（`16 GiB` `--cache-ram-bytes`） | `16.0 GiB/rank` | **`24.0 GiB/rank`** | 对称 Rank 0 / Rank 1 借调 **`+50%`** |

### 23.6 Step 35（`b89-step35`）—— 零页缓存 `O_DIRECT + io_uring` 固定缓冲 L2 NVMe I/O 与 8 通道流水 Rank 1 磁盘恢复

1. **为何零页缓存 I/O**：受 MiniMax `MFlashKV` 零拷贝 NVMe DMA 启发，适配到 Strix Halo 统一 LPDDR5X 上——页缓存双缓冲会直接偷走 GTT/L1 RAM——同时避免同层 Indexer 逐 token NVMe 解码。
2. **平台层**：[`direct_io.hpp`](../../src/core/platform/direct_io.hpp)、[`direct_io_posix.cpp`](../../src/core/platform/direct_io_posix.cpp)、[`direct_io_windows.cpp`](../../src/core/platform/direct_io_windows.cpp)、[`fs.hpp`](../../src/core/platform/fs.hpp)、[`fs_posix.cpp`](../../src/core/platform/fs_posix.cpp)、[`fs_windows.cpp`](../../src/core/platform/fs_windows.cpp)。新增 4 KiB 对齐 `OpenAtDirect`（两步 `O_CREAT|O_EXCL` + `fcntl(F_SETFL, O_DIRECT)`）、`DirectIoRing` 通过 `IORING_REGISTER_BUFFERS` 注册 `hipHostMallocCoherent` 锁页暂存缓冲并在 `<= 8 MiB` 分块上提交 `IORING_OP_READ_FIXED` / `WRITE_FIXED`、非 `EINTR` 的 SQ/CQ 错误重同步、`EINTR` 安全的 `Truncate`，以及运行时 `EINVAL` 缓冲回退。
3. **Rank 0**：尾部零填充 + `ftruncate` 保持 `.bin` 格式 `100%` 前向/后向兼容与精确逻辑字节记账；对 `576`-byte MLA 行采用 `std::lcm(row_bytes, 4096) = 36,864 B` 分片对齐（`1,032,192 B` = 每条 `1 MiB` 通道 `1,792` 行）；跳过 16 线程 `POSIX_FADV_WILLNEED` 风暴；常驻 `RestoreReaderPool`。
4. **Rank 1**：单次 DMA `[64B FileHeader | Payload]` 的 `.tps` 走 `O_DIRECT + io_uring` 加 `ftruncate`；`208,670` 条既有 `.tps` 条目 / `67.38 GB` 在 `1.85 s` 内恢复完成、`discarded = 0`。把 Rank 1 从单线程串行 `QD=1` 恢复升级为惰性 **`8 × 4 MiB` 并行 `DirectIoRing` 预取池 + 4 深流水 SDMA `CopyRowsIn`**（`noexcept` 回退 + 单流活锁守卫）。
5. **同启动 L2 NVMe 冷闪 ABBA**（`--cache-ram-bytes off`，12 槽刷空，`40,960` tok = 每 rank `628.55 MiB` = 双 rank `1,257.10 MiB` / `1.32 GB`，`mincore` 验证恢复前驻留页为 `0`）：

| 指标 | 基线（页缓存恢复） | **Step 35（`O_DIRECT + io_uring`）** | 变化 |
|---|---:|---:|---:|
| `cache_restore_ms` | `749.29 ms`（`A1 775.65`、`A2 722.92`） | **`293.48 ms`**（`B1 268.51`、`B2 318.45`） | **快 `2.55×` / `-60.8%`** |
| 集群聚合吞吐 | `1.76 GB/s` | **`4.49 GB/s`** | `2.55×` |
| `24.6K` 恢复 | — | **`169.24 ms`** | — |
| 恢复后 OS 页缓存污染（`mincore`） | `1,250.11 MiB`（双 rank `100%` 驻留） | **`0.00 MiB`**（双 rank `0` 页、`0.0%`） | **零页缓存** |
| 贪心一致性 | — | **`0`-bit diff** | 逐位一致 |

6. **逃生开关**：`HY4_NO_STEP35`、`HY4_NO_STEP35_DIRECT_IO`、`HY4_NO_STEP35_TP_LOAD`（以及 `/tmp/hy4-no-step35*`）。

### 23.7 Steps 31–35 的 `gfx1151` ELF 零溢出审计

| 核函数族 | 变体数 | VGPR | LDS | 溢出 |
|---|---|---:|---:|---|
| `Bf16GemmWmmaHy4V2<kQkvSplitBf16>`（Step 31） | `1 / 1` | **`205`** | `20,480 B` | `PRIV=0, VSP=0, SSP=0` |
| `dense_f16_kernel` 中 `T` 三合/对（Step 31） | `24 / 24` 实例 | — | — | `PRIV=0` |
| `MlaPrefillFastKernel` 完整闭合（Step 32） | `42 / 42` | **`167..174`** | `10,240 B` | `PRIV=0` |
| 可选 `SwaPrefill64Kernel<*, true>`（Step 32，#18） | `2 / 2` | `183` | `55,552 B` | `PRIV=0`（1 WG/WGP） |
| `prune_exact_occ_kernel`（Step 33） | `69 / 69` | **`189`**（原 `254`） | `16 KiB`（原 `32 KiB`） | `PRIV=0` |
| `router_topk_lds_kernel`（Step 33） | `5 / 5` | **`16`** | `24 KiB` | **`PRIV=0`**（原 `144`） |
| `hy4_gather_rows_f32` / `hy4_scatter_rows_f32` / `hy4_stitch_tp2_vocab_f32`（Step 34） | `3 / 3` | **`9..20`** | `0` | `PRIV=0` |
| 最终活跃包（Step 35） | **`26` 个包** | — | — | **`100%` 零溢出（`PRIV=0/VSP=0/SSP=0`）** |

### 23.8 `v0.9.0` 五道生产门禁（`b89-step35`）

| 门禁 | `v0.9.0` 结果 | 说明 |
|---|---|---|
| **门禁 1 —— `4K-64` 贪心** | **`6f6094b2c58153a6`**（冷 `55.9 tok/s`） | 100% 逐位一致 |
| **门禁 2 —— `4K-256` 贪心** | **`bde5b43a5e7985b2`**（冷 `78.0 tok/s`，`ttft = 2.837 s`） | 100% 逐位一致 |
| **门禁 3 —— `16K` 冷预填** | **`1,519.4`–`1,533.8 tok/s`**（`18,318` tok；`b87` 峰值 **`1,566.6 tok/s`**）；`16K` 前缀恢复 `b387779a789c37fb` **`0`-bit diff**（`ttft = 31 ms`、`decode = 158.2 tok/s`） | Step 32/33 预填与检查点收益保持 |
| **门禁 4 —— `verify-harness-b7.py`** | **`48/49 PASS`，耗时 `60.0 s`** | **`19/19`** 多模态通过 |
| **门禁 5 —— 健康、ELF 与单测** | `26` 个 `gfx1151` 包 **`100%` 活跃核零溢出**（`PRIV=0/VSP=0/SSP=0`），**`8/8`** 缓存/平台/TP2 单测套件通过，双机 **`VmLck = 721,932 kB`** 且 **`VmSwap = 0 kB`**，**`0` 次服务异常** | Step 35 无页缓存恢复与对称 L1 借调 |

**逃生开关**：`HY4_NO_STEP31*`、`HY4_NO_STEP32`、`HY4_NO_STEP32_INPASS`、`HY4_NO_STEP32_MLA_FAST`、`HY4_NO_STEP33*`、`HY4_NO_STEP34*`、`HY4_NO_STEP35`、`HY4_NO_STEP35_DIRECT_IO`、`HY4_NO_STEP35_TP_LOAD`（以及对应 `/tmp/hy4-no-step31*` .. `/tmp/hy4-no-step35*` 哨兵）。**可选开关（诚实门下默认关闭）**：`HY4_STEP31_{MOE,SWIGLU,DFLY_CORR,HEAD,VIT_LN,VIT_MERGER,VIT_V6}=1`、`HY4_STEP32_SWA_MULTI=1`、`HY4_STEP33_MOE_SMALL=1`、`HY4_STEP33_BATCH_SAMPLED_TREE=1`、`HY4_STEP34_SUBSET_HEAD_GEMM=1`。

---

## 24. Steps 36–44（`v1.0.0` · `b101-step44`）：`Hy4.1-Flash`、`DFly2.1`、在线 SAM、`16×1M` 零拷贝缓存与 `lcdb-v1.3` 发布验证

Steps 36–44（`b90` 至 `b101-step44`）引入 `Hy4.1-Flash` 主干 + `DFly2.1` 草稿器、零 DFly2 PLD 预旁路、可选图重放、在线窗口后缀自动机（`SessionSam`）、原生 `1M`（`1,048,576`）上下文与可借调 `2 MiB` VMM `state_pages` L1 池、默认开启的无损输出头筛选与 XOR-swizzle F16 MLA LDS、确定性抗抖动贪心验证、token 自愈字节对齐 PLD，以及 Step 44 零拷贝 `16×1M` 缓存与线程安全 `Reset`/`Invalidate` 隔离。Step 1–35 完整保留；默认仍为 **无损 FP16 MLA KV（`layout 7`，`16×1M`）**，`HY4_KV_Q8` 严格作为可选路径发布。

### 24.1 架构里程碑（`Steps 36–44`，`b90`–`b101`）

| Step | 提交 | 默认 | 作用面 | 核心改动 | 实测结果 |
|---|---|---|---|---|---|
| **36** | `b90` / `b91` | 开启（DFly2 图重放可选） | PLD 旁路、DFly2 重放 | 零 DFly2 PLD 预旁路（`19`-float TP2 包、环境对称 `HasRankSymmetricSelfPld6` 门控、`O(1)` 最新优先查找）；可选 DFly2 `hipGraph` 重放（`96` 项缓存、缓冲失效、原子 scratch 就绪标志） | 缩短预填/解码交接；图重放仅可选 |
| **37** | `b92` / `b93` | 开启 | `Hy4.1-Flash` + `DFly2.1` 草稿器 | `tools/convert_dfly2_1.py`；块内因果 block-8 MLA（`attn_causal`）、融合 `fuse012`、低秩 128 Q8/BF16 `logit_correction` + `scale_and_conf`（`3,200` 维置信度）、紧凑批 `base_logits` | `DFly2.1` 草稿器替换 `Hy4.1-Flash` 的 `DFly2` |
| **38** | `b94` | 开启（LC Q8 镜像开启） | 草稿批图、Engram 缓存 | `DflyDraftBatch` `B1/B2/B3` `hipGraph`（`512` 项缓存）；自动扩缩 `mlock` 的 Engram 热行 RAM 缓存（`HostAvailableBytes`：`>= 96 GiB` 主机 `6,672 MiB` / `67.1M` 行，`>= 64 GiB` 为 `3,336 MiB`，否则 `512 MiB`；`HY4_ENGRAM_CACHE_MB` 覆盖）；默认开启 `DFly2.1` Q8 LC 镜像 | 降低草稿发射开销与热 Engram 行驻留 |
| **39** | `b95` | 开启（本地草稿可选关闭） | 在线 SAM、本地草稿 | 默认开启惰性 `64` 探针溢出 `SessionSam`（`src/models/hy4_flash/suffix_automaton.hpp`，双缓冲 `2 × 32,768 = 65,536` token 窗口在线后缀自动机、`5,735` 次 oracle 校验、激活时分配 `~8.7 MiB`、空闲 `0 B`）；双 APU ABBA 后可选关闭：`HY4_STEP39_LOCAL_DFLY=1`（单 APU Mode 2 `-3.35%`）、`HY4_STEP39_LOCAL_SLOTS_ONLY=1`（`-2.69%`）、`HY4_STEP39_MOE_PRUNE=1`（`-0.48%`）、`HY4_STEP39_SAM_GRAFT=1`（`-0.06%`） | 80 条审计日志 `+19.75%`；本地草稿变体被证伪 |
| **40** | `b97` | 开启 | 原生 `1M` 上下文、L1 池 | AngelSlim imatrix `Q4_K_M` Shard 1 上的原生 `1M`（`1,048,576`）上下文；零 `userptr` 可借调 `2 MiB` VMM `state_pages` L1 池（`HY4_STEP40_BOOT_RESERVE_GIB` 默认 `16`，拒绝运行时 `hipHostRegister` 回退使 `long_term_pinned_bytes=0`）；`>512K` `PrefillBesideDecode` `prefill_lookahead` 不重叠修复 | 奠定 `1M` 预填与 `16` 会话池基础 |
| **41** | `b98` | 开启（41A 可选关闭） | 头筛选、MLA LDS、图栅栏 | `41B` `41`-float `s^2/27` 列抖动 2-bit 输出头筛选（`56.0 MiB` 草图、`0.53 MiB` scratch）；`41C` 无填充 XOR-swizzle F16 MLA LDS + `Q8Half` 加载器（`kWholeFrag` 溢出守卫）；`41D` `InstantiateGraph` 流查询栅栏；`41E` 空闲缓存尾部裁剪 / `returns_memory` / `grid_reach` / `OnStatePage` / `starved`；`41A` RDMA IRQ 隔离 / `BlockingSync` / 设备 `SEND_WITH_IMM` 可选关闭 | `41C` 8K 预填 `+1.43%`；`41A` `21.95 -> 19.97 tok/s`（`-9.0%`），被证伪 |
| **42** | `b99` | 开启（语料可选关闭） | 确定性贪心验证 | 会话槽 `ResetSpecPldState` 隔离、`T <= 16` 精确 FP32 RDMA AllReduce 验证地板、跨请求 `shared_corpus_` 默认隔离关闭（可选 `HY4_STEP26_CORPUS=1`，排除 `random_sampling` 提交）、会话内零 DFly `mode=3` `5+2` 双分支 Y 树 PLD 与软 `0/1/2..8` 冷却、校准 `N7_F3`（`nodes=7, frontier=3, gap=1.4, min_acc=0.28`）贪心 `DFly2.1` 树 | 降低验证抖动并隔离跨请求状态 |
| **43** | `b100` | 开启（DFLY / HOST_AR 可选关闭） | 字节 PLD、异步批、RDMA | `43A` token 自愈字节对齐 `SessionByteIndex` PLD（`src/models/hy4_flash/byte_pld.hpp`、BPE 分叉守卫、单次子 token 冷却自愈、`7`-tok 冷上限）；`43C` 非对称 `C=2..12` `k_s` 批调度（`ema>=760` 提升、`ema<180` 裁剪）+ 更宽批量 PLD + `SyncBatchSpec` 修复；`43D` RDMA `spin_yield_mask=511` + `IBV_SEND_INLINE=256` + 融合 Indexer top-k 候选重映射；可选关闭：`HY4_STEP43_DFLY=1`（`>3`-tok GEMV 比 WMMA 慢 `+0.20 ms/r`）、`HY4_STEP43_HOST_AR=1`（`AllReduceHostSpan` 纯 CPU 在统一内存上 `0.00%` 中性）、`HY4_STEP43_HOST_AR_SLOTS=1`（比零拷贝 `QueuePartial` 慢 `+0.47 ms/r`） | `b100` 中间版本；host-AR 与 DFly-GEMV 被证伪 |
| **44** | `b101` | 开启（KV Q8 可选） | 零拷贝缓存、`16` 会话池、线程安全 | `44A` 零拷贝 `BorrowKvRowsView` / `BorrowIndexerPoolRowsView` + `512 MiB` 未借出下限 + 空闲长槽回收 + 近尾 `PersistGrid`；`44B` 亚 8K `256`-token 在途网格；`44C` 拓宽 `12 -> 16` 单遍 `batched-w16` + 深度分层隔离；`44D` `T=160..287` 短尾 SP2；`44E` 可选 `HY4_KV_Q8=auto` 密度配置；线程安全 `Reset`/`Invalidate` 修复 | `v1.0.0` 发布：亚 8K 热回合 `11.0×`、`C16` 聚合 `+21.5%` / `+28.0%`、TTFT p95 降 `17.3×` |

### 24.2 Step 44（`b101`）44A–44E 轨道 + 线程安全 `Reset`/`Invalidate` 根因修复

1. **`44A` 零拷贝缓存借调与长槽持久化**：`BorrowKvRowsView` / `BorrowIndexerPoolRowsView` 去掉缓存拷贝暂存，新增 `512 MiB` 未借出下限、空闲长槽回收（`ReclaimIdleLongSlotPages`）与近尾 `PersistGrid`。在 `378,180`-token 请求上，同时持久化 `376,832`（`5.91 GB`，`5.24 s`）与 `378,180`（`5.94 GB`，`30 ms` 块共享）到 NVMe，`0` 次 `capture_refused`、`0` `VmSwap`、`19.3 GiB` 空闲主机内存。
2. **`44B` 亚 8K `256`-token 在途网格**：`sub_grid_step=256` 以 `in_pass_checkpoint` 为门控，使亚 8K 热回合落在检查点网格上：`pt=5975` 热回合 `cached=0 (0.0%) / 4.612 s -> cached=5888 (98.5%) / 0.420 s`（**快 `11.0×`**）。
3. **`44C` `16` 会话拓宽单遍池**：`12 -> 16` `batched-w16`（`kHy4MaxBatchSessions=16`、`kDflyBatchRows=128`、`16` 会话 `DFly2.1`/MLA 结构体）加 `>=128K/256K` 深度分层隔离（`PushDecodedRequest`）。`16` 流冷突发达 `max_bw=16`、`TTFT p50=5.40 s`、`p95=9.44 s`；`1×378K` 巨型解码 `27.1 tok/s`（`serial-fallback`），而 `4×685` 并发短请求合并为 `batched-w4` 达 `32.8–35.2 tok/s`（`9.86–10.21 s` 墙钟，对比 `b100` 的 `37–58 s`）。
4. **`44D` 短尾 SP2**：`T=160..287`（`160..384` SP2 门控）`short_sp2` 实测 `delta=252` ABBA `462.5 vs 492.6 ms`（**`-30.1 ms` / `-6.1%` TTFT**）；`byte_pld_guard` 保持 `0`-bit 无损（`75.6` / `45.5 tok/s`）。
5. **`44E` 可选 `HY4_KV_Q8=auto` 密度配置**：`>=512K` 时 `HY4_KV_Q8_AUTO_MIN_CTX` 选择 `layout 6`（`672 B/row`，MLA KV `-41.7%`）并带 `-q8kv` 缓存目录隔离；默认仍为 **无损 FP16（`layout 7`，`16×1M`）**。
6. **线程安全加固（`Reset`/`Invalidate` `device_lost` 修复）**：移除 `Impl::Reset(State&)` 中的 `current_ = &state;` 覆盖（把 `current_->` 改为 `state.`），将约 `81` 次 stream-0 `hipMemset` 移到互斥保护的非阻塞 `reset_stream_`（在 `~Impl()` 中销毁），用 `mutable std::mutex shared_corpus_mu_` 保护全部 `5` 处 `shared_corpus_` 作用域，收紧 `ReclaimIdleLongSlotPages`（`!exclude->slot->ExecutionComplete()` + 无兄弟 `busy || frontier_active`），在 `cache_adapter.cpp::Invalidate()` 记录 `Reset` 异常文本，在 `streaming.cpp::RestoreFromDisk()` 串联 `orig_reason`，并修复既有 `text_generation_scheduler.cpp:3471` 的 `assemble_initial_batch` 覆盖。以并发 `48K`（`59,030`-tok）预填 + `6` 热 + `4` 新 + `16` 脏槽轮转压力验证（`STRESS_OK count=11 elapsed=55.13s`，`0` 次 `restore_failed`/`device_lost`/`[ERROR]`，双机 `VmSwap: 0 kB`）。
7. **ELF 零溢出审计与单测**：审计 `860` 个 `gfx1151` 核函数；**Step 44 / `16` 会话核函数 `100%` 满足 `PRIV=0, VSP=0, SSP=0`**。`HY4_OPS_OK`、`cache_retention_test` PASS（`0.02 s`）、`suffix_automaton_test`、`tp_partition_test`、`tp_peer_store_test` 与 `tools/ci/check-extension-api.py` PASS（`0.3.30`，`146` 条路径）。

### 24.3 完整 8 段 `lcdb-v1.3`（`b97 -> b100 -> b101`）基准表

公平性审计：`thinking_leak_count=0`、`cold_cache_violations=0`、`usage_missing_count=0`、`warnings=[]`，全部 8 段 `OK`、`0` 次服务错误。种子 `20261221`，默认无损 FP16，`16 × 1M` 池。

#### 24.3.1 C1 单流（`b97 -> b100 -> b101`）

| 指标 | `b97` | `b100` | `b101`（`v1.0.0`） |
|---|---:|---:|---:|
| Think OFF 纯解码中位数 | `40.61 tok/s` | `42.59 tok/s` | **`43.29 tok/s`** |
| Think OFF E2E / TPOT / TTFT | — | — | `42.61 tok/s` / `23.18 ms` / `219.90 ms` |
| Think OFF ITL p50 / p95 / p99 | `p99 115.20 ms` | — | **`0.03 / 68.32 / 74.12 ms`** |
| Think OFF 分类（`prose / code / json / chinese`） | — | — | `35.02 / 46.56 / 48.55 / 40.73 tok/s` |
| Think ON 纯解码中位数 | `45.68 tok/s` | `41.81 tok/s` | `40.82 tok/s` |
| Think ON TPOT / TTFT / TTFAT | — | — | `24.51 ms` / `213.63 ms` / `25,290.6 ms` |
| Think ON 分类（`prose / code / json / chinese`） | — | — | `40.16 / 41.48 / 47.68 / 33.20 tok/s` |

#### 24.3.2 并发（`agg · ovl · med · TTFT p95`）

| 并发 | 独立冷启动（`agg · ovl · med · TTFT p95`） | 共享前缀（`agg · ovl · med · TTFT p95`） |
|---|---|---|
| `C1` | `31.9 · 33.0 · 33.0 · 304 ms` | `31.5 · 32.4 · 32.4 · 271 ms` |
| `C4` | `73.4 · 83.0 · 20.5 · 501 ms` | `85.3 · 91.8 · 22.5 · 484 ms` |
| `C8` | `102.3 · 108.6 · 13.8 · 819 ms` | `122.0 · 131.3 · 16.5 · 849 ms` |
| `C16` | **`150.1 · 170.2 · 10.5 · 1,568 ms`** | **`162.8 · 176.3 · 10.7 · 1,150 ms`** |

诚实说明：独立 `C8` 中位 `13.8 tok/s` 略低于 `15 tok/s` SLO 阈值（对比 `b100` `16.7`），因此独立 SLO 为 `max_streams=4`（`73.43 agg`、`0.501 s` TTFT p95）；共享 SLO 为 `max_streams=8`（`122.01 agg`、`0.849 s`）。`C16` 对比 `b100`（独立 `123.5 · 0.0 ovl · 13.0 · 20,549 ms`；共享 `127.2 · 0.0 ovl · 13.1 · 19,899 ms`）取得 **`+21.5%` / `+28.0%` 聚合** 与 **`13.1×` / `17.3×` 更低的 TTFT p95**。共享平均缓存命中 **`99.44%`**（对比 `b100` `74.13%`、`b97` `99.25%`）。

#### 24.3.3 冷预填、热缓存与深度解码（`4K..1M`，`b101`）

| 深度 | 冷预填（`tok/s` / 墙钟） | 热缓存（墙钟 / 命中率） | 深度解码（`128 ctok`，`tok/s`） |
|---|---|---|---|
| `4K` | `1,164.3`（`3.561 s`） | **`0.4549 s / 93.4%`**（对比 `b100` `2.8744 s / 0.0%`） | `30.8` |
| `8K` | `1,151.1`（`7.381 s`） | `0.4878 s / 96.8%` | `31.6` |
| `16K` | `1,329.5`（`12.632 s`） | `0.5468 s / 97.8%` | `37.4` |
| `32K` | `1,344.5`（`25.056 s`） | `0.9364 s / 97.4%` | `28.4` |
| `64K` | `1,204.0`（`56.383 s`） | `2.0221 s / 96.6%` | `32.1` |
| `128K` | `1,303.0`（`103.212 s`） | `2.9170 s / 97.5%` | `29.7` |
| `256K` | `1,348.4`（`199.408 s`） | **`2.0497 s / 100.0%`**（对比 `b100` `80.4953 s / 73.1%`） | **`30.7`**（对比 `b100` `11.2`） |
| `512K` | `1,164.1`（`462.346 s`） | **`21.7537 s / 100.0%`**（对比 `b100` `440.7867 s / 0.0%`） | `2.5`（并发外部流量） |
| `1M` | **`1,098.2`**（`944.179 s`、`1,036,858` ptok；对比 `b97` `1,024.4`、`b100` `1,069.4`） | `1,039.3841 s / 0.0%`（内存压力下 1M 被淘汰） | `5.2`（并发外部流量） |

#### 24.3.4 Agent、质量、Logprobs 与视觉（`b101`）

| 检查项 | `b101` 结果 | 说明 |
|---|---|---|
| Agent 6 轮 | 平均后续命中 **`85.32%`**（`80.4% -> 89.0%`）、平均后续 TTFT `3,012.3 ms`、第 6 轮 `46.5 tok/s`（`36,452` ptok） | 多轮共享仓库编码 Agent |
| Hard-20 Think OFF | **`20/20 = 100.0%`** | 平均 TTFT `255.8 ms`、平均墙钟 `7.81 s`、中位 `67.34 tok/s` |
| Hard-20 Think ON | `17/20 = 85.0%` | 失败 `h17, h19, h20`——与 `b100` 相同 |
| RULER（`16K..256K`） | 全 5 深度 **`75.0%`** | `niah4 4/4, var True, agg False, multihop True`，`q2_hit` `98.4% -> 99.9%` |
| Structured（`short_1k` / `long_64k`，OFF/ON） | 全 4 组 **`100.0%`** | `JSON 5/5, Tool 5/5, Refusal OK` |
| 4K 长文退化 | `0/3` 退化、`lineRep=1` | `tech_handbook_en 41.9 t/s dup4 0.58% dup8 0.23%`、`code_system_en 66.8 t/s dup4 15.95% dup8 9.71%`、`tech_guide_zh 34.0 t/s dup4 4.69% dup8 0.17%` |
| Logprobs KL 对比 `b97`（`1,430` 匹配、均值 `71.10`） | **无损 / 近精确** | `First-tok KL=0.00000`、`Forward KL=0.00082`、`JSD=0.00020`、`Top-1=99.44%`、`Ref PPL=1.106`、`Cand PPL=1.111`（`mean_nll=0.1056`，`+0.006`） |
| Logprobs 分类（`Forward KL / Top-1`） | — | `en_short 0.00078 / 99.48%`、`zh_short 0.00022 / 99.44%`、`long_16k 0.00220 / 99.07%`、`long_64k 0.00031 / 100.00%` |
| 视觉 | **`6/6 (100.0%)`** | 中位 TTFT `569.1 ms`、中位解码 `58.00 tok/s`、平均 ptok `280.0`、`corrupt_400=OK`、`text_iso=OK`（`v01 503ms, v02 407ms, v03 609ms, v04 551ms, v05 587ms, v06 1502ms`） |
| 1M 后 Rank 内存 | Rank 0 `VmSwap ~495 MiB`（`506,860 kB`），Rank 1 `VmSwap 0 kB` | `1M` 预填 + 并发外部负载之后；双机 `VmLck 7,127,052 kB`、`0` 错误 |

诚实说明：`512K`/`1M` 深度解码在并发外部流量下测得，`1M` 热缓存回合在内存压力下被淘汰（`0.0%` 命中）；两者均按实测记录而非剔除。

### 24.4 跨设备参考（`4x-DGX-Spark-lossless` 对比 `2x-Strix-Halo-TP2-b101`）

> **注意**：仅为跨设备参考——`4x-DGX-Spark-lossless` 运行 `deepseek-v4.1-flash` Pure-FP8（`4× GB10` + `200G CX-7` RoCEv2），而 `b101` 运行 `Hy4.1-Flash` `Q4_K_M`（`2× Strix Halo` TP2，`USB4 20G`）。模型、量化、主机数与互联均不同，不可直接对等比较。

| 场景 | `2x-Strix-Halo-TP2-b101`（`Hy4.1-Flash` Q4_K_M，USB4 20G） | `4x-DGX-Spark-lossless`（`deepseek-v4.1-flash`，Pure-FP8，4× GB10 + 200G CX-7） |
|---|---|---|
| `C1` Think OFF | `43.29 tok/s`、TTFT `219.90 ms` | `103.35 tok/s`、TTFT `156.74 ms` |
| `C16` 独立 | `150.1 agg`、TTFT p95 `1,568 ms` | `308.1 agg`、TTFT p95 `350 ms` |
| `C16` 共享 | `162.8 agg`、TTFT p95 `1,150 ms` | `306.3 agg`、TTFT p95 `554 ms` |
| `1M` 冷预填 | `1,098.2 tok/s`（`944.179 s`） | `16,643.8 tok/s`（`59.978 s`） |
| `1M` 热缓存 | `1,039.3841 s / 0.0%` | `0.2204 s / 100%` |
| `1M` 深度解码 | `5.2 tok/s`（并发外部流量） | `70.1 tok/s` |

### 24.5 可选 `HY4_KV_Q8=1`（`layout 6`）对比无损 FP16（`layout 7`）的精度与 KL 权衡

| 评估（`b101-kvq8`） | 结果 | 对比 |
|---|---|---|
| 匹配前缀 KL 对比 `b100` FP16（`1,426` tok、均值 `70.95`） | `First-tok KL=0.00203 nats`、`Forward KL=0.00222 nats`、`JSD=0.00042 nats`、`Top-1=99.51%` | `Forward KL < 0.005` |
| 匹配前缀 KL 对比 `b97` FP16（`1,423` tok） | `First-tok KL=0.00201`、`Forward KL=0.00192`、`JSD=0.00040`、`Top-1=99.30%` | 近精确 |
| `logprobs_kl` 独立（`1,888` tok） | `mean_nll=0.1042`、`PPL=1.110` | `en_short 1.086`、`zh_short 1.099`、`long_16k 1.230`、`long_64k 1.021` |
| Hard-20 Think OFF | **`18/20 = 90.0%`**（失败 `h09, h19`） | 对比 FP16 `20/20 = 100.0%` |
| Hard-20 Think ON | `18/20 = 90.0%`（失败 `h17, h19`） | 对比 FP16 `17/20 = 85.0%` |
| RULER `16K..256K` | 全 5 深度 `75.0%` | `niah4 4/4, var True, agg False, multihop True`，`q2_hit 98.4%..99.9%` |
| Structured（`short_1k` 与 `long_64k`，OFF/ON） | 全 4 组 `100.0%` | JSON / Tool / Refusal 通过 |
| 4K 长文退化 | `0/3` 退化（`lineRep=1`） | `tech_handbook_en 32.0 t/s dup4 0.12% dup8 0.00%`、`code_system_en 63.4 t/s dup4 7.97% dup8 1.43%`、`tech_guide_zh 34.2 t/s dup4 4.73% dup8 0.09%` |
| 决策 | **默认保持无损 FP16（`layout 7`，`16×1M`）** | `HY4_KV_Q8=auto`（`>=512K`）/ `HY4_KV_Q8=1` 严格作为可选 `-41.7%` 超长密度配置，带 `-q8kv` 缓存目录隔离 |

### 24.6 `gfx1151` ELF 860 核零溢出审计与逃生开关（`HY4_NO_STEP36..44*`）

| 审计面 | 结果 | 说明 |
|---|---|---|
| 已审计 `gfx1151` 核函数 | **`860`** | 全量 ELF 扫描 |
| Step 44 / `16` 会话核函数 | **`100%` `PRIV=0, VSP=0, SSP=0`** | 拓宽 `DFly2.1`/MLA 结构体与零拷贝借调核 |
| 单测套件 | `HY4_OPS_OK`、`cache_retention_test` PASS（`0.02 s`）、`suffix_automaton_test`、`tp_partition_test`、`tp_peer_store_test` | 以及 `tools/ci/check-extension-api.py` PASS（`0.3.30`，`146` 条路径） |

**逃生开关**：`HY4_NO_STEP36` / `HY4_NO_STEP36_{DFLY_GRAPH,PLD_PREBYPASS,PLD_SELF_GATE}`（可选 `HY4_STEP36_DFLY_GRAPH`）；`HY4_NO_STEP37` / `HY4_NO_STEP37_CAUSAL`；`HY4_NO_STEP38` / `HY4_NO_STEP38_{BATCH_GRAPH,ENGRAM_CACHE,LC_Q8}`（另 `HY4_DFLY21_LC_Q8=0`、`HY4_ENGRAM_CACHE_MB`）；`HY4_NO_STEP39` / `HY4_NO_STEP39_{SAM,LOCAL_DFLY,MOE_PRUNE,SAM_GRAFT}`（可选 `HY4_STEP39_{LOCAL_DFLY,LOCAL_SLOTS_ONLY,MOE_PRUNE,SAM_GRAFT,SAM_EAGER}=1`）；`HY4_NO_STEP40` / `HY4_NO_STEP40_{STATE_PAGES,BORROW}`（另 `HY4_STEP40_BOOT_RESERVE_GIB=16`）；`HY4_NO_STEP41` / `HY4_NO_STEP41_{HEAD_SCREEN,F16_SWIZZLE,GRAPH_FENCE,CACHE_TAIL,RDMA,IRQ_AFFINITY,BLOCKING_SYNC}`（可选 `HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1`）；`HY4_NO_STEP42` / `HY4_NO_STEP42_{SLOT_ISOLATION,VERIFY_AR,VERIFY_PREC,CORPUS_ISOLATION,DUAL_PLD,GREEDY_TREE}`（可选 `HY4_STEP26_CORPUS=1`）；`HY4_NO_STEP43` / `HY4_NO_STEP43_{ASYM_BATCH,BYTE_PLD,RDMA,LONGCTX,DFLY,HOST_AR}`（可选 `HY4_STEP43_{DFLY,HOST_AR}=1`，另 `HY4_STEP43_HOST_AR_SLOTS=1`）；`HY4_NO_STEP44` / `HY4_NO_STEP44_{CACHE,BORROW_ROWS,UNLENT_FLOOR,SUBGRID,WIDE16,BATCH_KS,LONG_ISO,SHORT_SP2,BYTE_PLD_GUARD,KVQ8}`（另 `HY4_KV_Q8=auto / 0 / 1`、`HY4_KV_Q8_AUTO_MIN_CTX`）。

---

## 25. Step 44.1（`v1.0.1` · `b102-step44-512k`）：`16 × 512K` 无损默认池、状态容量余量预留、`>=256K` 单树隔离与 `lcdb-v1.3` 复验

Step 44.1（`b102-step44-512k`，在 `v1.0.0` 之上改动 4 个 C++ 文件）把生产默认从 `16 × 1M`（`1048576`）切换为 **`16 × 512K`（`--sessions 16 --context 524288`）无损 FP16**（`layout 7`、`mla_row_bytes=1152`、`swa_window=512`、`swa_trim=1`），并收口 `v1.0.0` 暴露的内存、混合 pass、`C=8` 验证与 `1M` auto-Q8 边界。Step 1–44 的全部历史完整保留。

### 25.1 四项定点修复（`b102-step44-512k`）

1. **默认池 `16 × 512K` + `Step44StateCapEnabled()` 余量预留（`src/models/hy4_flash/runner.cpp`）**：
   - 根因修复：`StateCapacityBytes()` 运行在 `CommittedBackingPool` 提交 `14.76–17.18 GiB` 不可换出锁页 L1 RAM 后备**之前**，也运行在 Rank 1 未借出的 `TpPeerStore` 副本填满 RAM 之前。单纯把 `--context 1M -> 512K` 减半会让 `FitSessions` 自动把 `full_context_sessions` 从 `2` 翻倍到 `4`（`shared_state_bytes = 31.13 GB`，比 `16 × 1M` 的 `30.57 GB` 反而高 `+0.56 GB`），在 `512K` 冷预填期间耗尽 Rank 1 的 `122 GiB` 物理内存。
   - 修复：`Step44StateCapEnabled()` 从 `host_left` 预留 `16 GiB` 给 L1 缓存 + OS/旁路服务（当原始 `host_left` 允许时保留 `22 GiB` 最低承诺地板）。退出开关：`HY4_NO_STEP44=1`、`HY4_NO_STEP44_STATE_CAP=1`、`/tmp/hy4-no-step44` 或 `/tmp/hy4-no-step44-state-cap`。显式 `HY4_STATE_CAPACITY_GIB` 仍直接覆盖。
   - 2×128 GiB Strix Halo TP2（`16 × 512K`）实测：`full_context_sessions = 2`，`shared_state_bytes = 13,771,530,640`（`12.83 GiB`，对比 `4×512K` 的 `31.13 GB` 与 `16×1M` 的 `30.57 GB`，每 rank 释放 **`~16.2 GiB`**，相对 `4×512K` **`-55.8%`**、相对 `16×1M` **`-54.9%`**），`state_reserved_mib=13133`，`own_grant_bytes=17179869184`（`16 GiB`），完整跑完 `lcdb-v1.3` 前后双机 **`VmSwap: 0 kB`**（消除 `v1.0.0` 的 Rank 0 `~495 MiB` swap 注意项）。
2. **`StepPrefillBesideDecode` 的 `>=256K` 单树隔离（`src/cli/serve/text_generation_scheduler.cpp`）**：
   - 把 Step 44 的 `kSoloTreeContextTokens`（`262144`）隔离从 `DecodeBatch` 扩展到 `StepPrefillBesideDecode`：当 `decoding` 中存在到期可跑的 `>=256K` 解码器时返回 `false`（避免饿死），构建 `riders` 时跳过 `>=256K` 候选。
   - 消除 `v1.0.0` 的 `512K` 混合 pass 崩塌（`2.5 tok/s` / `TPOT 405.94 ms` -> **`30.9 tok/s`** / **`TPOT 32.32 ms`**，**快 `12.4×`**）。
   - 实机混合负载验证（`338,493`-token 请求活跃时到达 `4 × 2,133`-token 冷请求）：`338K` 请求以 `plan=serial-fallback` 完成（`batch_width=1`、`decode_tps=70.7 tok/s`、`draft_accepted=18/26`、`draft_rounds=3`、`prefill_tps=1427.2 tok/s`），同时 4 条短请求全部并发完成。
   - 单测（`tests/cli/text_generation_scheduler_test.cpp`）：新增 `run_mixed(true/false)` 与确定性 `unit_tokens=300000` / `block_advance_label=1` 重叠；4 个 Step 44 隔离子用例全部通过（`ALL_4_STEP44_SUBTESTS_PASSED`）。
3. **`C=5..8` 验证预算悬崖上限（`src/models/hy4_flash/runner.cpp`）**：
   - 将 `decodes.size() <= 8` 的 `verify_budget` 限制在 `T <= 32u`，并把 `ema >= 460` 的 `row_cap = max(width, 4u)` 提升限制到 `decodes.size() <= 4`，使 `C = 8` 留在全部 6 个 `n <= 32u` 的 `gfx1151` 单瓦片核内。
   - 结合隔离基准执行（测试端口无外部 LAN 流量），把 `Distinct Cold C=8` 从 `102.3 agg / 13.8 med`（`SLO max_streams=4`）恢复到 **`120.4 agg / 130.7 ovl / 16.7 med`（`p10 15.98`、`min 15.69`、`TTFT p95 765 ms`、`SLO max_streams=8`）**。
4. **可选 `1M` 门控（`src/models/hy4_flash/engine.cpp`）**：
   - 把 `Step44AutoKvQ8Enabled` 的默认 `min_ctx` 从 `524288u` 提高到 **`1048576u`**，让 `16 × 512K` 保持 100% 无损 FP16（`layout 7`），同时完整保留可选的 `HY4_CONTEXT=1048576`（可配 `HY4_KV_Q8=auto` -> `-q8kv` 隔离 `layout 6`）。

### 25.2 `b100 -> b101 -> b102` 关键变化

| 指标 | `b100` | `b101`（`v1.0.0`） | `b102`（`v1.0.1`） |
|---|---|---|---|
| C1 Think OFF 纯解码中位数 | `42.59 tok/s` | `43.29 tok/s` | **`41.39 tok/s`**（`33.27–51.27`，IQR `8.32`） |
| C1 Think OFF E2E / TPOT / TTFT | — | `42.61 tok/s` / `23.18 ms` / `219.90 ms` | `40.74 tok/s` / `24.16 ms` / `224.46 ms` |
| C1 Think OFF ITL p50 / p95 / p99 | — | `0.03 / 68.32 / 74.12 ms` | `0.03 / 69.30 / 75.71 ms` |
| C1 Think ON 纯解码中位数 | `41.81 tok/s` | `40.82 tok/s` | **`41.17 tok/s`**（`35.97–48.83`，IQR `2.35`） |
| C1 Think ON TTFT / TTFAT | — | `213.63 ms` / `25,290.6 ms` | `212.41 ms` / `25,052.0 ms` |
| Distinct C8（`agg · ovl · med · TTFT p95`） | `med 16.7` | `102.3 · 108.6 · 13.8 · 819 ms` | **`120.4 · 130.7 · 16.7 · 765 ms`** |
| Distinct C16（`agg · ovl · med · TTFT p95`） | `123.5 · 0.0 · 13.0 · 20,549 ms` | `150.1 · 170.2 · 10.5 · 1,568 ms` | **`154.6 · 169.6 · 10.4 · 1,636 ms`** |
| Shared C8（`agg · ovl · med · TTFT p95`） | — | `122.0 · 131.3 · 16.5 · 849 ms` | **`127.0 · 138.6 · 17.2 · 691 ms`** |
| Shared C16（`agg · ovl · med · TTFT p95`） | `127.2 · 0.0 · 13.1 · 19,899 ms` | `162.8 · 176.3 · 10.7 · 1,150 ms` | **`167.6 · 179.6 · 11.0 · 1,064 ms`** |
| SLO（`Distinct / Shared`） | — | `max_streams=4 / max_streams=8` | **`max_streams=8 / max_streams=8`** |
| Shared 平均缓存命中 | `74.13%` | `99.44%` | `99.27%` |
| `1M` 冷预填 | `1,069.4 tok/s` | `1,098.2 tok/s`（`944.179 s`） | `SKIPPED_MAX_CTX` |
| `512K` 冷预填 | — | `1,164.1 tok/s`（`462.346 s`） | **`1,283.9 tok/s`（`402.888 s`）** |
| `512K` 热缓存 | `440.7867 s / 0.0%` | `21.7537 s / 100.0%` | **`2.1884 s / 99.8%`**（恢复 `507.4 ms`） |
| `512K` 深度解码 | — | `2.5 tok/s`（并发外部流量） | **`30.9 tok/s`**（`TPOT 32.32 ms`） |
| 共享状态池 | — | `16×1M`：`30.57 GB` | **`16×512K`：`13,771,530,640 B`（`12.83 GiB`）**；`4×512K` 会达 `31.13 GB` |
| 跑后 `VmSwap`（Rank 0 / Rank 1） | — | `~495 MiB / 0 kB` | **`0 kB / 0 kB`** |

### 25.3 已验证 `lcdb-v1.3` 结果（`b102-step44-512k`，`16 × 512K` FP16）

运行条件：`--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`，种子 `20261221`，`0` 公平性告警 / `0` thinking 泄漏 / `0` 冷缓存违规 / `0` usage 缺失。

#### 25.3.1 C1 单流

| 指标 | Think OFF | Think ON |
|---|---|---|
| 纯解码中位数 | **`41.39 tok/s`** | **`41.17 tok/s`** |
| 解码范围 / IQR | `33.27–51.27` / `8.32` | `35.97–48.83` / `2.35` |
| E2E | `40.74 tok/s` | — |
| TPOT | `24.16 ms` | — |
| TTFT | `224.46 ms` | `212.41 ms` |
| ITL p50 / p95 / p99 | `0.03 / 69.30 / 75.71 ms` | `0.03 / 67.88 / 75.35 ms` |
| TTFAT | — | `25,052.0 ms` |
| 分类（`prose / code / json / chinese`） | `34.63 / 43.75 / 50.12 / 38.47 tok/s` | — |

#### 25.3.2 并发（`agg · ovl · med · TTFT p95`）

| 负载 | `C=1` | `C=4` | `C=8` | `C=16` | SLO 汇总 |
|---|---|---|---|---|---|
| Distinct Cold | `37.8 · 39.1 · 39.1 · 251 ms` | `84.1 · 88.1 · 22.1 · 465 ms` | **`120.4 · 130.7 · 16.7 · 765 ms`** | `154.6 · 169.6 · 10.4 · 1,636 ms` | `max_streams=8`、`agg 120.37`、`per_stream 16.68`、`ttft_p95 0.765 s`、`rps 0.47`（`p10 15.98`、`min 15.69`） |
| Shared Prefix | `38.1 · 38.6 · 38.6 · 123 ms` | `87.2 · 94.1 · 23.1 · 536 ms` | **`127.0 · 138.6 · 17.2 · 691 ms`** | `167.6 · 179.6 · 11.0 · 1,064 ms` | `max_streams=8`、`agg 127.00`、`per_stream 17.17`、`ttft_p95 0.691 s`、`rps 0.50`、平均缓存命中 `99.27%` |

#### 25.3.3 预填、热缓存与深度解码（`4K..512K`）

| 深度 | 冷预填（`tok/s` / 墙钟） | 热缓存（墙钟 / 命中率） | 深度解码（`tok/s` / TPOT） |
|---|---|---|---|
| `4K`（`3998 ptok`） | `923.8`（`4.328 s`） | `0.3152 s / 96.9%` | `32.7` / `30.59 ms` |
| `8K`（`8202 ptok`） | `989.2`（`8.291 s`） | `0.4372 s / 97.2%` | `32.6` / `30.67 ms` |
| `16K`（`16196 ptok`） | `1115.9`（`14.514 s`） | `0.1719 s / 99.8%` | `33.6` / `29.73 ms` |
| `32K`（`32376 ptok`） | `702.9`（`46.062 s`，重启后 Rank 1 Engram 预热期间的瞬态采样） | `0.3170 s / 99.7%` | `36.0` / `27.77 ms` |
| `64K`（`65286 ptok`） | `1358.9`（`48.044 s`） | `0.5168 s / 99.7%` | `32.1` / `31.20 ms` |
| `128K`（`129329 ptok`） | `1412.1`（`91.585 s`） | `0.6714 s / 99.8%` | `32.1` / `31.19 ms` |
| `256K`（`258505 ptok`） | `1313.1`（`196.869 s`） | `0.8444 s / 99.9%` | `33.6` / `29.78 ms` |
| `512K`（`517255 ptok`） | `1283.9`（`402.888 s`） | **`2.1884 s / 99.8%`**（恢复 `507.4 ms`；比 `b101` 的 `21.75 s` 快 **`9.9×`**，比 `b100` 的 `440.79 s` 快 **`201×`**） | **`30.9` / `32.32 ms`**（比 `b101` 的 `2.5 tok/s` 快 **`12.4×`**） |
| `1M` | `SKIPPED_MAX_CTX` | — | — |

#### 25.3.4 Agent、质量、Logprobs 与视觉

| 检查项 | `b102` 结果 | 说明 |
|---|---|---|
| 多轮 Agent（`16K` 初始 + `3K` 追加 × 5） | 平均后续命中 **`85.31%`**、平均后续 TTFT **`2,990.8 ms`** | `Turn 2..6`：`80.4% / 83.6% / 86.0% / 87.6% / 89.0%`，最终 `36,482 ptok` |
| Hard-20 Think OFF | **`20/20 (100.0%)`** | `med 65.00 tok/s`、平均 TTFT `297.0 ms` |
| Hard-20 Think ON | **`17/20 (85.0%)`** | 失败 `h17, h19, h20`——与 `b100`、`b101` 相同 |
| RULER `16K..256K` | 每个深度 **`75.0%`** | `4/4` NIAH、`var=True`、`multihop=True`、`agg=False`；`q2_hit 98.4%..99.9%` |
| Structured（`short_1k/long_64k × think OFF/ON`） | 全部 4 组 **`100.0%`** | JSON `5/5`、Tool `5/5`、Refusal OK |
| 4K long_degen | `0` 退化 | `tech_handbook_en dup4=0.50%`、`code_system_en dup4=9.63%`、`tech_guide_zh dup4=4.63%` |
| Logprobs KL 对比 `b100` 参考 | **无损/近精确** | `1,784` 个匹配 token，First-tok KL **`0.00000`**、Forward KL 均值 **`0.00025 nats`**、JSD 均值 **`0.00006 nats`**、Top-1 匹配 **`99.94%`**、PPL **`1.110` vs `1.111`** |
| 多模态视觉 | **`6/6 (100.0%)`** | `med_ttft = 509.4 ms`、`med_decode = 53.28 tok/s`、损坏图像 `HTTP 400`、视觉后文本隔离 PASS |

### 25.4 可选 `1M` 配方与 Step 44.1 开关

生产默认命令保持 `--sessions 16 --context 524288`（`16 × 512K` 无损 FP16 `layout 7`）。可选 `1M` 仍完整支持：

```sh
# 默认：16 × 512K 无损 FP16（layout 7）
./ops/start-pair.sh

# 可选：1M 无损 FP16（layout 7）；加 HY4_KV_Q8=auto 使用 -q8kv 隔离 layout 6
HY4_CONTEXT=1048576 ./ops/start-pair.sh
HY4_CONTEXT=1048576 HY4_KV_Q8=auto ./ops/start-pair.sh
```

| 开关 | 默认 | 作用 |
|---|---|---|
| `HY4_NO_STEP44_STATE_CAP`（另 `/tmp/hy4-no-step44-state-cap`，以及 `HY4_NO_STEP44=1` / `/tmp/hy4-no-step44`） | 关闭 | 禁用 `StateCapacityBytes()` 的 `16 GiB` 余量预留；`512K` 下 `FitSessions` 可能把 `full_context_sessions` 从 `2` 翻倍到 `4`（`shared_state_bytes 31.13 GB`） |
| `HY4_STATE_CAPACITY_GIB` | 未设置（自动） | 显式指定 `StateCapacityBytes()` 的 `GiB` 覆盖值，绕过 Step 44.1 余量计算 |
| `HY4_KV_Q8_AUTO_MIN_CTX` | `1048576`（`1M`） | `HY4_KV_Q8=auto` 仅在 `>=1048576` 时选择 `layout 6`；`16 × 512K` 保持 100% 无损 FP16 |

---

## 26. Step 45（`v1.0.2` · `b103-step45`）：短请求快车道调度、智能前缀缓存与显式 `cache_control`、5 项深度 Review 修复与全量 `lcdb-v1.3` 复验

Step 45（`b103-step45`，在 `f0c0dfe2` 之上改动 15 个受跟踪 C++/测试文件）发布 **`v1.0.2`**，**零内核、零权重、零 `engine.cpp` 改动**：Track 45C 经 ABBA 证伪后，`engine_impl.hpp`、`engine.cpp` 与 `npu_offload.cpp` 已逐字节恢复至 `f0c0dfe2`；全部 `860` 个零溢出 `gfx1151` 内核保持不变，默认仍是 `16 × 512K` 无损 FP16（`layout 7`、`mla_row_bytes=1152`、`swa_window=512`、`swa_trim=1`），双节点全程保持 `VmSwap: 0 kB`。Step 1–44.1 的全部历史记录保持完整。

### 26.1 Track 45A —— 短请求快车道调度与小磁盘跳过（5 个文件）

- `src/sched/policy.cpp`：`decoding.empty()` 时在短请求同侪间执行真正的 SJF 排序；在活跃解码器旁吸收弹性尾部（`rem > slice && rem <= slice + 192 && rem <= profile.pass_tokens`，使 `769..960` token 合并为单次 pass，而非拆出一个约 60 token 的微小尾部 pass）；自包含 `500 ms` TTL 的 `access/_access` 缓存（`PolicyTmpToggleExists`）支持 `/tmp/hy4-no-step45*`，同时保持 `std::getenv` 不缓存；在线 kill-switch `Step45SchedEnabled()`。
- `src/cli/serve/text_generation_scheduler.cpp`：`kMultiPrefillMaxRequests = 16`；`StepPrefillBatch` 中采用 SJF 打包；`<=128` token 提示获得 `prefer_decode_rounds == 1` 旁路（受 `>=256K` 独占解码器规则保护）；在线 kill-switch `Step45SchedEnabled()`。
- `src/cli/serve/component_text_cache.cpp`：`WarmDisk` 不再把 `<= 64 MiB` 的磁盘检查点排在冷预填之后（附带 `Debug` 日志）。
- 单元测试：`tests/sched/policy_test.cpp`（`Step45SjfAndElasticTail`）与 `tests/cli/text_generation_scheduler_test.cpp`（`TestStep45BatchPrefillPacksShortestFirst`、`TestStep45TinyPromptBypassesDecodeRound`）。

### 26.2 Track 45B —— 智能前缀缓存 + 显式 `cache_control`（10 个文件）与 5 项深度 Review 修复

- `src/models/hy4_flash/chat_template.{hpp,cpp}`：`RenderHy4Chat` 现在随渲染后的提示一并返回 `system_prefix_bytes`。
- `src/models/hy4_flash/runner.cpp`：`Step45CacheEnabled()`；单次 `TokenizePieces(..., alt_prefix_bytes, &sys_tokens)` 加上自动 `system+tools` 同 pass 捕获（`(sys >= 128 && 32 <= tail < 512) || (sys >= 512 && tail >= 32)`）；**Fix #2** 将 `Hy4TextRunner::PrefillBatch` 上限 `12 -> 16`，与 `kMultiPrefillMaxRequests=16`、`kMaxTpBatchMembers=16` 和 `kMaxBatchSessions=16` 对齐。
- `src/cli/serve/text_model_runner.hpp`：`kSharedBranchMinTokens` 由 `192 -> 128`。
- `src/cli/serve/text_model_runner.cpp`：**Fix #1** —— 当 `snapshot_tokens.size() * 2 < prompt.size()`（长提示上较早的 `system+tools` / `cache_control` 前缀）时，`PersistGrid` 使用 `prompt.size()`，从而保留 `64K/128K/256K` 与贴近尾部的磁盘网格；`TryReserveSnapshot` 以 `SnapshotPurpose::kContinuation`（`purpose=2`）保留完整提示，而非降级为 `SnapshotPurpose::kRetry`（`purpose=0`）。
- `src/cli/serve/text_generation_backend.hpp`：非 SURFACE 的 `CacheControlHint`、`ScopedCacheControlHint`、`ValidateCacheControlJson` 与 `ValidateCacheControlMember`。
- `src/cli/serve/http_server.cpp` 与 `src/cli/serve/openai_chat.cpp`：Anthropic `/v1/messages` 与 OpenAI `/v1/chat/completions` 校验 `cache_control`（非法输入返回 `HTTP 400`，含 **Fix #4** 在 `ParseAnthropicToolMessage` 中对嵌套 `tool_result.content` 的递归校验）并跟踪最深的断点。
- `src/cli/serve/inference_backend.cpp`：`ApplyCacheControlHint` 接入 `chat()` 与 `start_chat()`，带 `HasMutableTrailingAssistantThought`（对齐 `tool_choice != kNone`）、`+1` `<hy_start>` 去重保护，以及 **Fix #3** 在 `prefix_req.messages` 含图像时跳过 `ApplyCacheControlHint` 以避免 SigLIP ViT 双重编码。
- 单元测试：`tests/cli/openai_chat_test.cpp`（`TestCacheControlHintsAndValidation()`，含嵌套 `tool_result.content`）。

### 26.3 Track 45C —— 经 ABBA 证伪后回退（#26–#28）

Track 45C 的三项短 `T` 内核/NPU/SP2 实验均已实测并完整回退；`engine_impl.hpp`、`engine.cpp` 与 `npu_offload.cpp` 与 `f0c0dfe2` 逐字节一致。细节与物理根因记录在 [`OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md`](OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) §10.15 与证伪假设 #26–#28（§11.1）：

- **#26** `Step45ShortNpuEnabled`（`min_op_rows 512 -> 256`）：在 `T=512 (pt=476)` 回退 `-8% / +45 ms`（`566.5 ms` 对 OFF `521.1 ms` / NPU-OFF `525.9 ms`），并伴随 XRT 离群尖峰（`T=330` 处 `1,703 ms`，`T=768` 处 `1,066 ms`）；512 行的 XDNA2 频段在 256 行时浪费 50% 计算在零填充上。
- **#27** `Step45ShortPrefillEnabled`（`step7_moe_coal`，`T=65..255`）：在每专家 `~3–5` slot 下为中性 HBM 带宽噪声（`0.97×–1.06×`），且 `T=111` 出现 1 token 的 FP 归约顺序 argmax 翻转。
- **#28** `Step45ShortSp2Enabled`（`T=128..159`）：中性（`T=152` 处 `1.00×`），且与 `T=129..143` 不兼容，因为 `ProjTiled`（`hy4_proj.hip.cpp:32`）与 `hy4_absorb_q_packed_pos0_f16_tiled`（`hy4_attn_wmma.hip.cpp:1432`）硬性要求 `n_tokens >= 64`。

### 26.4 运行时逃生开关（默认开启，零配置）

| 开关 / 哨兵文件 | 默认 | 作用 |
|---|---|---|
| `HY4_NO_STEP45=1` 或 `/tmp/hy4-no-step45` | 关闭 | 关闭整个 Step 45（45A + 45B）的总开关 |
| `HY4_NO_STEP45_SCHED=1` 或 `/tmp/hy4-no-step45-sched` | 关闭 | 禁用 Track 45A（SJF、弹性尾部吸收、`<=128` token 解码轮旁路、16 路预填打包、`<=64 MiB` `WarmDisk` 跳过） |
| `HY4_NO_STEP45_CACHE=1` 或 `/tmp/hy4-no-step45-cache` | 关闭 | 禁用 Track 45B（自动 `system+tools` 前缀捕获、`kSharedBranchMinTokens=128`、显式 `cache_control` 断点应用） |

### 26.5 隔离暖池 ABBA 验证（`127.0.0.1:8082`，零 HIP/NPU/RDMA 错误）

| 场景 | ON / 候选 | OFF / 基线 | 差值 |
|---|---|---|---|
| 弹性尾部吸收（活跃解码器旁 `~830` tok，预热 1K+混合负载后） | `ON_1`：1 pass `rows=831, 780.5 ms`，TTFT `847.1 ms`；`ON_2`：1 pass `rows=830, 790.9 ms`，TTFT `858.2 ms`；均值 TTFT **`852.6 ms`**（`mean_pass=785.7 ms`） | `OFF_1`：2 pass `768: 734.7 ms + 61: 210.2 ms = 944.9 ms`，TTFT `1,149.2 ms`；`OFF_2`：2 pass `768: 751.4 ms + 61: 201.1 ms = 952.5 ms`，TTFT `1,155.7 ms`；均值 TTFT `1,152.4 ms`（`mean_pass=948.7 ms`） | **`-299.8 ms`（TTFT 快 `1.35×`）** |
| 14 路短提示突发（`PrefillBatch` 上限 `12 -> 16`） | `event=prefill_batch requests=14 rows=1036 ms=905.0`，`completed=15/15` | — | 上限 `12 -> 16` 消除两波拆分 |
| Track 45B 自动 `system+tools`（`pt=891`） | T1 `890.1 ms` -> T2 **`229.7 ms`**（`cached=798`） | OFF T2 `621.7 ms`（`cached=257`） | **快 `2.9×`** |
| OpenAI `/v1/chat/completions` `cache_control`（`pt=1678`，断点 `584`） | T2 `962.7 ms`（`cached=584`）；保留日志确认同时存在 `tokens=584 purpose=2 rank=3` 与 `tokens=1678 purpose=2 rank=3`（`kContinuation`，非 `kRetry`） | — | Fix #1 同时保留前缀与完整提示 continuation 快照 |
| Anthropic `/v1/messages` `cache_control`（`pt=1676`） | T2 `input_tokens=1092`，`cache_read_input_tokens=584`；非法 `cache_control` 在两个端点均返回 `HTTP 400` | — | Anthropic + OpenAI 对齐 |
| `kSharedBranchMinTokens=128`（`pt=339`） | req2 **`191.0 ms`**（`cached=271`） | `469.8 / 444.4 ms` | **快 `2.3×–2.5×`** |
| `T=512` 冷预填 / prose `C1` 解码 | `512.1 ms` / `38.9 tok/s` | 线上 `b102` `39.3–39.6 tok/s` | 无 NPU 回退；解码不变 |

### 26.6 全量 `lcdb-v1.3` 结果（`b103-step45` 对 `b102-step44-512k`，生产 `:8080`）

运行条件：`--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`，seed `20261221`，`0` thinking leak、`0` 冷缓存违规、`0` usage missing、`0` 警告。

#### 26.6.1 C1 单流

| 指标 | Think OFF | Think ON |
|---|---|---|
| 纯解码中位数 | **`40.85 tok/s`**（`34.67–50.98`，IQR `9.08`） | **`42.04 tok/s`**（`38.44–49.69`，IQR `4.20`） |
| E2E | `40.24 tok/s` | `41.72 tok/s` |
| TPOT | `24.49 ms` | `23.79 ms` |
| TTFT | `222.84 ms` | `216.44 ms` |
| TTFAT | — | `24,542.9 ms`（`b102`：`25,052.0 ms`） |
| ITL p50 / p95 / p99 | `0.03 / 67.96 / 73.80 ms`（`b102` p99 `75.71 ms`） | `0.03 / 67.38 / 75.14 ms` |
| 分类（`prose / code / json / chinese`） | `35.86 / 43.82 / 48.40 / 38.98 tok/s` | `38.98 / 39.89 / 48.68 / 42.07 tok/s` |

#### 26.6.2 并发（`agg · ovl · med · p10 · TTFT p95`）

| 工作负载 | `C=1` | `C=4` | `C=8` | `C=16` | SLO / 对比 |
|---|---|---|---|---|---|
| Distinct Cold | `41.20 · 42.88 · 42.88 · 267.4 ms`（`b102` `37.83`） | `79.17 · 85.78 · 22.14 · p10 20.84 · 470.3 ms`（`b102` `84.15`） | `115.54 · 129.37 · 16.34 · p10 15.49 · 1,201.9 ms` | **`158.08 · 172.21 · 10.86 · p10 10.47 · 1,262.1 ms`** | `SLO max_streams=8`，`rps 0.45`；`b102` `C8` `120.37 · 130.70 · 16.68 · 764.5 ms`，`C16` `154.64 · 169.59 · 10.43 · 1,636 ms` |
| Shared Prefix | `39.04 · 39.65 · 39.65 · 126.1 ms`（`b102` `38.05`） | `80.19 · 87.01 · 21.40 · p10 20.49 · 739.4 ms`（`b102` `87.23`） | `124.18 · 134.25 · 16.81 · p10 15.61 · 711.8 ms` | **`163.58 · 173.56 · 10.57 · p10 10.39 · 831.8 ms`** | `SLO max_streams=8`，`rps 0.49`，平均缓存命中 **`99.57%`**（`b102` `99.27%`）；`b102` `C8` `127.00 · 138.56 · 17.17 · 690.5 ms`，`C16` `167.57 · 179.55 · 11.03 · 1,064 ms` |

诚实解读：`C8` 聚合吞吐略低于 `b102`（Distinct `115.54` 对 `120.37`，Shared `124.18` 对 `127.00`），且 `C8` Distinct TTFT p95 更高（`1,201.9` 对 `764.5 ms`）；但 `C16` 改善（`Distinct agg 154.64 -> 158.08`，`TTFT p95 1,636 -> 1,262.1 ms`；`Shared TTFT p95 1,064 -> 831.8 ms`），`C1` 冷启动也改善（Distinct `37.83 -> 41.20`）。两类工作负载仍均通过 `SLO max_streams=8`。

#### 26.6.3 预填、暖缓存与深度解码（`4K..512K`）

| 深度 | 冷预填（`tok/s` / 墙钟） | 暖缓存（墙钟 / 命中 %） | 深度解码（`tok/s` / TPOT） |
|---|---|---|---|
| `4K`（`3998 ptok`） | `1,072.1`（`3.73 s`，对 `b102` `923.8`） | `0.324 s / 96.9%` | `33.1` / `30.20 ms` |
| `8K`（`8203 ptok`） | `936.6`（`8.76 s`） | `0.483 s / 97.2%` | `33.1` / `30.23 ms` |
| `16K`（`16198 ptok`） | `1,184.8`（`13.67 s`，对 `b102` `1,115.9`） | `0.187 s / 99.8%` | `33.4` / `29.95 ms` |
| `32K`（`32372 ptok`） | `1,278.6`（`25.32 s`，对 `b102` 瞬时 `702.9`） | `0.330 s / 99.7%` | `30.2` / `33.07 ms` |
| `64K`（`65284 ptok`） | `1,375.3`（`47.47 s`，对 `b102` `1,358.9`） | `0.523 s / 99.7%` | **`36.5`** / `27.40 ms` |
| `128K`（`129331 ptok`） | `1,012.0`（`127.80 s`，受并发生产流量 `batched-w2` 重叠影响） | `1.046 s / 99.8%` | `20.2` / `49.60 ms`（`batched-w2`） |
| `256K`（`258503 ptok`） | `998.8`（`258.81 s`，受并发生产流量重叠影响，`resident_at_admission=2`） | `0.979 s / 99.9%` | `31.4` / `31.82 ms` |
| `512K`（`517255 ptok`） | **`1,277.3`**（`404.96 s`，对 `b102` `1,283.9`） | **`2.492 s / 99.8%`** | `29.9` / `33.42 ms` |
| `1M` | `SKIPPED_MAX_CTX` | — | — |

诚实说明：`128K`/`256K` 冷窗口期间有 17 个线上外部生产补全重叠在 `:8080`；这两行冷预填与 `128K` 解码行按实测报告，未做排除。

#### 26.6.4 Agent、Hard-20、RULER/Structured/退化、Logprobs、视觉与健康

| 检查项 | `b103` 结果 | 备注 / `b102` 对比 |
|---|---|---|
| 多轮 Agent（`16K` + `5×3K`） | 后续轮平均命中 **`85.31%`**，后续轮平均 TTFT **`2,993.4 ms`**，最终 `36,471 ptok` | `Turn 2..6`：`80.4% / 83.6% / 85.9% / 87.6% / 89.0%`（`b102`：`85.31%`、`2,990.8 ms`） |
| Hard-20 Think OFF | **`20/20 (100.0%)`**，`med 68.08 tok/s`，**平均 TTFT `99.2 ms`** | 对 `b102` `297.0 ms` —— TTFT 快 **`3.0×`**（Step 45B 前缀缓存） |
| Hard-20 Think ON | **`18/20 (90.0%)`**，`med 55.09 tok/s`，**平均 TTFT `58.4 ms`** | 失败 `h17, h19`；`h20 PASS`，对 `b100/b101/b102` `17/20`；平均 TTFT 对 `b102` `244.5 ms` —— 快 **`4.2×`** |
| RULER `16K..256K` | 5 个深度均为 **`75.0%`** | `4/4` NIAH、`var=True`、`multihop=True`、`agg=False`；`q2_hit 98.4% / 99.1% / 99.5% / 99.9% / 99.9%` |
| Structured | 4 种模式均 **`100.0%`** | `JSON 5/5`、`Tool 5/5`、`Refusal OK` |
| 4K `long_degen` | **`0/3` 退化** | `tech_handbook_en dup4=0.51%`、`code_system_en dup4=12.09%`、`tech_guide_zh dup4=4.22%`，均 `line_rep=1` |
| Logprobs KL 对 `b102` | **`Top-1 = 100.00%`**（`1,770/1,770` 匹配），`First-tok KL = 0.000015`，`JSD = 0.000221`，`PREFIX MATCHED = 1,767`，`mean_kl = 0.000955` | 排除 `long16k_03`（与外部 `batched-w4` 流量重叠）：`1,666` 匹配，`mean_kl = 0.000181`；`mean_nll = 0.1015`，`PPL = 1.107` 对 `b102` `0.1040 / 1.110` |
| Vision | **`6/6 (100.0%)`** | `med_ttft = 578 ms`，`med_decode = 55.85 tok/s`（对 `b102` `53.28`），`corrupt_400 = True`，`text_iso = True` |
| 健康与内存 | 全程双节点 **`VmSwap: 0 kB`** | Rank 0 `VmRSS 12.14 GB`，Rank 1 `VmRSS 11.20 GB`；零 HIP/NPU/RDMA 错误/警告；线上生产流量记录 `mem_hits=87, disk_hits=71` |

### 26.7 `b102 -> b103` 关键差值

| 指标 | `b102`（`v1.0.1`） | `b103`（`v1.0.2`） |
|---|---|---|
| C1 Think OFF / ON 纯解码中位数 | `41.39` / `41.17 tok/s` | **`40.85` / `42.04 tok/s`** |
| Hard-20 Think OFF / ON | `20/20` / `17/20` | **`20/20` / `18/20`**（`h20 PASS`） |
| Hard-20 平均 TTFT OFF / ON | `297.0` / `244.5 ms` | **`99.2` / `58.4 ms`**（快 `3.0×` / `4.2×`） |
| Distinct `C16`（`agg · ovl · med · TTFT p95`） | `154.6 · 169.6 · 10.4 · 1,636 ms` | **`158.1 · 172.2 · 10.9 · 1,262 ms`** |
| Shared `C16`（`agg · ovl · med · TTFT p95`） | `167.6 · 179.6 · 11.0 · 1,064 ms` | **`163.6 · 173.6 · 10.6 · 832 ms`** |
| Shared 平均缓存命中 | `99.27%` | **`99.57%`** |
| Vision `med_ttft` / `med_decode` | `509.4 ms` / `53.28 tok/s` | `578 ms` / **`55.85 tok/s`** |
| 内核 / 默认会话池 | `860` 零溢出，`16 × 512K` FP16 | 不变（`0` 内核/权重/`engine.cpp` 改动） |
