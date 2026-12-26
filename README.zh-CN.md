<p align="center">
  <img src="assets/hy4/hero-banner.svg" alt="gufo-tp2-hy4-flash — 双 Strix Halo 上的 Hy4-Flash TP2+SP2 推理引擎" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases/tag/v1.0.1"><img alt="Version" src="https://img.shields.io/badge/版本-v1.0.1%20%C2%B7%20b102--step44--512k-10b981?style=flat-square&amp;labelColor=0f172a"/></a>
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/gufo-tp2-hy4-flash?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/硬件-2%C3%97%20Ryzen%20AI%20Max%2B%20395%20(256GB)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-7.2.4%20%7C%20gfx1151-fbbf24?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Interconnect" src="https://img.shields.io/badge/互联-USB4%2FTB4%20RDMA-22d3ee?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Context" src="https://img.shields.io/badge/上下文-16%20%C3%97%20512K%20tokens-6366f1?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Verification" src="https://img.shields.io/badge/门禁-lcdb--v1.3%20PASS%20%7C%20bit--exact-34d399?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  基于两台 <b>AMD Strix Halo</b>（Ryzen AI MAX+ 395 · 256 GB 统一内存 · <code>gfx1151</code> GPU + <code>XDNA2</code> 50-TOPS NPU）与 USB4/TB4 RDMA 的 <b>Tencent Hy4.1-Flash + DFly2.1</b>（<code>156.8 GiB Q4_K_M</code>）生产级异构 <b>TP2 + SP2</b> 推理引擎与全栈算子优化仓库。<br/>
  基于 <a href="https://github.com/gufo-org/gufo">Gufo</a>（MIT）打造，原生支持 <code>16 × 512K</code> 融合并发会话池（<code>Hy4.1-Flash + DFly2.1</code>）、88 算子 XDNA2 NPU 预填卸载、原生四挡推理（<code>no_think / low / high / max</code>）、WMMA 加速的 SigLIP 4K 视觉、单图高分辨率 TP2 并行 ViT（INT8 重叠 AllReduce）、零阻塞首 token 预览（`50K` NVMe 恢复 `222–431 ms`）、15-token PLD + 跨会话后缀语料 + 宽树 <b>100% 无损投机解码</b>（含混合负载下在飞行预填旁骑乘的 <b>投机骑乘</b>：预填 `+14.9%` / 4 路交互解码 `+57%..+81%`）、无损 FP16 `layout 7` 检查点（`4K` 缩小 `-60.3%`）与 `FusedAttentionHy4WmmaV5` 视觉注意力（较 `v0.4.0` `-62.4%`）、`96` 行 FP16 AllReduce 校验上限（`conc 12` `+8.1%`）及 `Bf16GemmWmmaHy4V2` 寄存器预取 ViT GEMM + 6 个融合 epilogue（GEMM+EPI `-25.7%`）、可选 <code>Q8_0</code> MLA KV（<code>HY4_KV_Q8=1</code>），以及 <code>64 KiB</code> 块级 L1 内存 + SDMA 恢复的 L2 NVMe 分层前缀缓存 —— <b>v1.0.1（<code>b102-step44-512k</code>）</b>以 <b>Hy4.1-Flash + DFly2.1</b> 运行默认 <code>16 × 512K</code> 无损 FP16 <code>layout 7</code> 会话池（<code>full_context_sessions=2</code>、<code>shared_state_bytes=13,771,530,640</code> / <code>12.83 GiB</code>、双机 <code>VmSwap: 0 kB</code>；<code>1M</code> 仍通过 <code>HY4_CONTEXT=1048576</code> 显式可选）：<code>lcdb-v1.3</code> PASS、<code>C1</code> Think OFF <code>41.39 tok/s</code>、<code>C8</code> <code>120.4 / 127.0 agg</code>（<code>SLO max_streams=8</code>）、<code>C16</code> <code>167.6 agg</code>、<code>512K</code> 热缓存 <code>2.188 s / 99.8%</code>、<code>512K</code> 深度解码 <code>30.9 tok/s</code>（<code>12.4×</code>）、<code>860</code> 个零溢出内核 <code>PRIV=0</code>，以及 <code>KL vs b100 0.00025 nats</code>；同时继承 <b>v1.0.0（<code>b101-step44</code>）</b>的 <code>C=16</code> 单遍 <code>batched-w16</code>、sub-8K <code>256</code>-tok 遍内网格（热轮次提速 <code>11.0×</code>：<code>4.61 s -&gt; 0.42 s</code>）、<code>256K/512K</code> 热缓存 <code>100.0%</code> 命中与 <code>Reset</code>/<code>Invalidate</code> 线程安全修复，以及 <b>v0.9.0（<code>b89-step35</code>）</b>的零页缓存 <code>O_DIRECT + io_uring</code> L2 NVMe 恢复（快 2.55× / -60.8%，页缓存 0.0 MiB）、图文多模态树 + PLD 解码（+79.5%）、活跃解码旁裁 ViT 切片让位（+23.7%）、遍内不切分检查点（+17.1%）与全量零溢出活跃内核。
</p>

---

## 核心特性与工程亮点

- **`Hy4.1-Flash` + `DFly2.1` 默认 `16 × 512K` 无损 FP16、`VmSwap: 0 kB`、`C8 SLO 8/8`、`512K` 热缓存 `2.188 s / 99.8%` 与 `512K` 解码 `30.9 tok/s`（`b102-step44-512k`，`v1.0.1`）**：默认会话池升级为 **`16 × 512K`（`16 × 524,288`）** 无损 FP16 `layout 7`（`full_context_sessions=2`、`shared_state_bytes=13,771,530,640` / `12.83 GiB`，较 `4×512K` 释放 `~16.2 GiB/rank`，较 `16×1M` 的 `30.57 GB` 降 `-54.9%`，**双机 `VmSwap: 0 kB`**），`1M` 通过 `HY4_CONTEXT=1048576` 显式可选（可配 `HY4_KV_Q8=auto`）。实测 `lcdb-v1.3`（`b102-step44-512k`，`--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`，seed `20261221`，`0` fairness warnings）：`C1` Think OFF **`41.39 tok/s`** 中位（`33.27–51.27`，E2E `40.74`、`TPOT 24.16 ms`、`TTFT 224.46 ms`、`ITL p50/p95/p99 0.03 / 69.30 / 75.71 ms`；`prose 34.63`、`code 43.75`、`json 50.12`、`chinese 38.47`）、`C1` Think ON `41.17 tok/s` 中位（`TTFT 212.41 ms`、`ITL p99 75.35 ms`）、Distinct Cold `C1 37.8`、`C4 84.1`（`TTFTp95 465 ms`）、**`C8 120.4 agg · 130.7 ovl · 16.7 med · TTFTp95 765 ms`（`SLO max_streams=8`）**、`C16 154.6 agg · 169.6 ovl · 10.4 med · TTFTp95 1,636 ms`，Shared Prefix `C1 38.1`、`C4 87.2`、**`C8 127.0 agg · 138.6 ovl · 17.2 med · TTFTp95 691 ms`**、**`C16 167.6 agg · 179.6 ovl · 11.0 med · TTFTp95 1,064 ms`**（平均命中 `99.27%`），`512K` 冷预填 **`1,283.9 tok/s`**（`64K..512K` 为 `1,283.9–1,412.1 tok/s`），`512K` 热缓存 **`2.188 s / 99.8%`**（`restore 507.4 ms`，较 `b101` `21.75 s` 快 `9.9×`，较 `b100` `440.79 s` 快 `201×`），`512K` 深度解码 **`30.9 tok/s`**（较 `b101` `2.5 tok/s` 快 `12.4×`），`Agent`（`16K+5×3K`）平均命中 `85.31%` / 平均 TTFT `2,990.8 ms`，`Hard-20` Think OFF **`20/20 (100%)`** / Think ON `17/20 (85%)`，`RULER 16K..256K` `75.0%`（各深度 NIAH `4/4`），`Structured` `100.0%`（全部 4 类），`4K long_degen` `0` 退化，`KL vs b100 = 0.00025 nats`（`First-tok 0.00000`、`Top-1 99.94%`，Lossless/Near-Exact），`Vision 6/6 (100%)`（`med_ttft 509.4 ms`）。Step 44.1 新增 `16 × 512K` 默认池 + `Step44StateCapEnabled()`（`StateCapacityBytes()` 预留 `16 GiB` L1 缓存/Rank 1 余量；保持 `full_context_sessions=2`，双机 `VmSwap: 0 kB`）、`>=256K` 单树隔离扩展至 `StepPrefillBesideDecode`（`512K` 深度解码 `2.5 -> 30.9 tok/s`，`12.4×`；实机 `338K + 4×short` 混合负载保持 `plan=serial-fallback`、`batch_width=1`、`70.7 tok/s`）、`C=5..8` 的 `verify_budget` 限制在 `T <= 32`（`ema >= 460` 行上限提升仅限 `C <= 4`；Distinct Cold `C8` `102.3 -> 120.4 agg`、`16.7 med`、`TTFT p95 765 ms`、`SLO max_streams 4 -> 8`），并将 `Step44AutoKvQ8Enabled` 默认 `min_ctx` 由 `524288 -> 1048576`（`512K` 保持无损 FP16 `layout 7`；可选 `HY4_CONTEXT=1048576` 仍支持 `HY4_KV_Q8=auto` -> `-q8kv`）。诚实说明：`1M` 上下文（`1048576`）现为 `HY4_CONTEXT=1048576` 显式可选（可配 `HY4_KV_Q8=auto`）；`32K` 冷预填有一次重启后瞬时 `702.9 tok/s` 采样（`64K..512K` 为 `1,283.9–1,412.1 tok/s`）；`Hard-20` Think ON 保持 `17/20`，`RULER agg_count` 保持 `False`（与 `b100`/`b101` 相同）。
- **零页缓存 `O_DIRECT + io_uring` L2 NVMe 恢复（`2.55×`、页缓存 `0.0 MiB`）、图文多模态树（`+79.5%`）、遍内检查点（`+17.1%`）与全量零溢出内核（`b85..b89-step35`，`v0.9.0`）**：`DirectIoRing` 用 `IORING_REGISTER_BUFFERS` 将固定 `hipHostMallocCoherent` 暂存区交给 `READ_FIXED`/`WRITE_FIXED`，以两步 `O_CREAT|O_EXCL` + `fcntl(F_SETFL, O_DIRECT)` 的 `OpenAtDirect` 打开文件，带 SQ/CQ 错误重新同步、`EINTR` 安全 `Truncate` 与运行期 `EINVAL` 回退缓冲 I/O；Rank 0 将行与 LBA 按 `lcm(576, 4096) = 36,864 B` 对齐（尾部零填充 + `ftruncate`，`.bin` 向前/向后 `100%` 兼容、零缓存失效，跳过 16 线程 `POSIX_FADV_WILLNEED` 风暴，常驻 `RestoreReaderPool`），Rank 1 以 `O_DIRECT + io_uring` + `ftruncate` 单 DMA 恢复 `[64B Header | Payload]` `.tps`（`208,670` 条 / `67.38 GB` 仅 `1.85 s`，`discarded=0`），并从单线程 `QD=1` 串行恢复升级为 **`8 × 4 MiB` 并行 `DirectIoRing` 预取 + 4 级流水 SDMA `CopyRowsIn`**（`noexcept` 回退 + 单流活锁守卫）。冷闪存同启 ABBA（`--cache-ram-bytes off`，刷出 12 槽，`40,960` tok = 每 rank `628.55 MiB`，恢复前 0 常驻页）将 `cache_restore_ms` **`749.29 -> 293.48 ms`**（**`2.55×` / `-60.8%`**，聚合 `4.49` vs `1.76 GB/s`），恢复后页缓存 **`1,250.11 -> 0.00 MiB`**（两侧均 `0` 页、`0.0%`），贪心逐位一致。Step 34 的图文后 16 节点树 + 图像掩码 PLD + `rope_delta` 提交池（`PostImageTreeSafe`）将 `MM_TREE` 语料预热 **`39.5 -> 70.9 tok/s`**（**`+79.5%`** / `1.79×`），`MM_CODE` `+6.4%`、4 流 `MM_BATCH_C4` `+6.5%`；前缀感知 `<= 64` token ViT 切片在活跃解码旁裁切，使 `worst_itl` **`862.1 -> 771.2 ms`**（`-10.5%`）、活跃文本解码 **`41.8 -> 51.7 tok/s`**（`+23.7%`）；零溢出 `hy4_{gather,scatter}_rows_f32` + `hy4_stitch_tp2_vocab_f32`（`VGPR 9..20`、`PRIV=0`）为 `M <= 4` 增加半词表 `197.2 MB` GEMM、为 `M > 4` 增加固定子集 D2H（`-83%`），`--sessions > 8` 队列自动扩容（`36/36` 与 `48/48` 突发 `0` HTTP `503`），并对等出借 L1 内存至 **`24.0 GiB/rank`（`+50%`）**。Step 32 遍内不切分检查点在 `~1.4K` 将预填提至 **`+17.1%`**（`1,100.8 -> 1,288.6 tok/s`）、在 `~2.94K` 提至 `+13.3%`；Steps 31–33 补齐中 `T` 调度悬崖（`conc 12` `T=84` `+4.0%`）、融合 ViT `kQkvSplitBf16`（实机 `2048²` `-70.8 ms`）、采样/约束混合骑乘（`100%` 混合资格）、磁盘到 RAM 提升（`7.7–11.8 ms`）、L1 出借与零溢出 indexer/router 内核。五道门禁（`b89-step35`）：逐位一致 `6f6094b2c58153a6`（`55.9 tok/s`）与 `bde5b43a5e7985b2`（`78.0 tok/s`，`ttft = 2.837 s`），`16K` 冷预填 **`1,519.4–1,533.8 tok/s`**（`b87` 峰值 `1,566.6`），`16K` 前缀恢复 `b387779a789c37fb` `0` 比特差异、TTFT `31 ms`，**`48/49` 门禁 `60.0 s` 通过**（`19/19` 多模态），`8/8` 单元测试套件通过，`100%` 活跃内核 `PRIV=0/VSP=0/SSP=0`，双机 `VmLck = 721,932 kB` / `VmSwap = 0 kB`，`0` 服务异常。
- **96 行 FP16 AR 校验上限、`Bf16GemmWmmaHy4V2` ViT GEMM + 融合 Epilogue 与物理收紧的采样 Top-4 树（`b83-step30`，`v0.8.0`）**：将 `kArAttnOut` / `kArLatent` 的 FP16 AllReduce 包上限由 `64 -> 96` 行抬高以匹配 `kMaxVerifyRows = 96`，同时保留 `T = 97..255` 的 FP32 预填尾部（因此 `4K-256` 仍逐位一致）：清语料同启 ABBA `conc 12`（`12×0`，`256` tok 代码）**`253.6 -> 274.2 tok/s`**（**`+8.1%`**），实机 Gate 3 `conc 12` 达 **`299.3 tok/s`**（单路 `25.2`，`ttft_max = 0.64 s`）。视觉栈升级为 `Bf16GemmWmmaHy4V2`（寄存器 K 预取 + 尾块剥离，`LDS = 20,480 B`，`VGPR = 156/180`，`PRIV = 0`）并合并 6 个 epilogue（`kBiasGeluBf16`、`kBiasResidualF32`、直接写 `1,232` 字节 TP2 INT8 包的 `kInt8Group64` 宽度 16 蝶形、`kBiasErfGeluBf16`），单卡 `rocprofv3` `2048²` GEMM+EPI **`673.70 -> 500.66 ms`**（**`-25.7%`**）、总体 **`2,179.18 -> 1,995.21 ms`**（**`-8.4%`**）且 `0` 比特差异；实机 TP2 ABBA `2048²` **`-72.7 ms`**（`4,215.7 -> 4,143.0 ms`）、`3072²` **`-89.4 ms`**（`11,563.8 -> 11,474.4 ms`；Gate 1 冷态 `3072²` **`11,309.8 ms`** / `831.2 tok/s`，较 `v0.7.0` 的 `11,778.0 ms` 下降）。新增零溢出 `hy4_head_top4` 头并配套 `TIGHT_1.0` 紧凑采样树（`max_nodes = 5`、`k = 3`、`root_gap = 1.0`、`branch_gap = 1.2`、`min_accept = 0.32`，仅用于 `uses_random_sampling() && !constraint`），使 `temp = 0.7` **`31.82 -> 32.35 tok/s`**（`+1.7%`）、`temp = 0.9` **`30.94 -> 31.24 tok/s`**（`+1.0%`）——每条额外校验行需多读 `+1.22 GB` 的 `512` 专家 MoE 权重（`+5.5 ms`），所以紧凑剪枝优于 `N = 16` 宽树。五道门禁：典范 `4K-64` `6f6094b2c58153a6` 与 `4K-256` `bde5b43a5e7985b2`（`76.4 tok/s`，`ttft = 2.823 s`）逐位一致、**`48/49` 全套门禁 `55.5 s` 内通过**、`16K` 冷预填 **`1,534.3 tok/s`**、`conc 12` **`299.3 tok/s`**、`19/19` 新内核 `PRIV=0`，两个诚实回退（`HY4_DFLY_Q4K=1`、`HY4_STEP30_NPU_ARENA2=1`）均默认 **OFF**。
- **混合负载投机骑乘、无损 `layout 7` 检查点裁剪与 ViT 注意力 V5（`b82-step29`，`v0.7.0`）**：将 `TextMixedDecode::max_tokens` 打包进 `TpInstruction::BatchMember::token`，使每条活跃解码流都能自带 token 预算搭上在飞预填，PLD + DFly2 每骑乘者在 `96` 行校验预算内起草 `1 + k_i` 行（实时上限 `/tmp/hy4-mixed-rider-k`，默认 `5`），`BesideDecodersSlice` 由 `512 -> 768` 扩容，`prefer_decode_rounds` 按混合轮耗时自适应（`step_ms >= 350 ms ? 2 : 1`）——同启 ABBA（`mixed-bench.py parallel 4 1024 16384`）下并发预填 **`684–697 -> 782–805 tok/s`**（**`+14.9%`**）**且** 4 路交互解码 **`18.7–25.3 -> 38.5–41.0 tok/s`**（**`+57%..+81%`**，单路 `9.6–10.2 tok/s`），每轮 `~750 ms` 混合遍校验 `16–24` 个骑乘 token，不再以牺牲一方换另一方。检查点改为无损 FP16 `layout 7`：SWA 窗口分量由 `4,607 -> 512` 行裁剪，而全注意力 MLA 行仍保持 `100%` 无损 FP16（`1,152 B/row`，`-swatrim` `state_abi` 对等后缀），使 `4K` 检查点 **`221.7 -> 88.0 MB`**（**`-60.3%`**）、`8K` `-47.5%`、`16K` `-30.6%`、`48K` `-14.6%`；持久化让出窗口由 `2 s -> 15 s`，使 fsync 不再插入预填（`51.9K` 冷预填 **`1,472.3 -> 1,512.6 tok/s`**）。视觉新增 `FusedAttentionHy4WmmaV5`（8 VGPR 全局 K/V 预取 + `seg` 主序 `sVt` 暂存消除 9 路 LDS 银行冲突，`VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`，对 V4 `0` 比特差异）：`2048×2048` 冷态 TTFT **`4,205.0 -> 4,074.3 ms`**（`-3.11%`，较 `v0.4.0` **`-62.4%`**）、`3072×3072` **`12,295.8 -> 11,778.0 ms`**（`-4.21%`）。五道门禁：`4/4` 贪心哈希逐位一致、**`48/49` 全套门禁在 `68.8 s` 内通过**、`48K` 冷预填 **`1,515.7 tok/s`**、`1×48K code` **`50.8 tok/s`**（历史新高）、冷启动 `READY 65–70 s`、静置空闲 `13.08 W` / `16.02 W`。
- **批处理 SP2 流水线、4K 多请求预填合批、突发并行异步 RAM 恢复与弹性单块 2048² 视觉预填（`b80`–`b81-step28`，`v0.6.4`–`v0.6.5`）**：将 `use_sp2_pipe`（`T >= 256` RDMA/计算重叠）扩展至 `batch_mode`（`PrefillBatchMulti` 与 `PrefillBesideDecode`）并按 `state_runs` 精确 sizing `EnsureIndexerScores`（避免混合 `512K` 与短冷突发时暴涨至 `2.1 GiB` 显存），将纯突发 `StepPrefillBatch` 预算扩至单条 `2,048` / 总计 `4,096` 行；空闲多请求突发自动启用 `AcquireDeferred` + `PollRestoring` 并行 SDMA RAM 恢复，同时修复上游 TP2 `TpMirroredRunner`/`TpExecutor` 遗漏 `CreateComponentCacheResourcesForSessions` 转发的缺陷（双机 `event_leases` 由 `64 -> 217`，彻底消除 12 路热并发传输池耗尽与健康检查点误隔离）以及 Step 27 `hy4_indexer.hip.cpp` 在 `T=65..96` 仍拦截 `n_tokens > 64` 的隐患（`65/65` 内核零 spill）；新增无损 `Z_BEST_SPEED` DEFLATE 视觉传输格式 V2（`2048²`/`3072²` 负载压缩 `35.8×–36.0×` + `48 KiB` 高熵噪声快速探针）与 `<= 4,607` 弹性单块视觉预填（保持 `ChunkTokens()==4096`、下调 `HY4_CHUNK_TOKENS` 上限及 L2 缓存逐位一致）、将 `routed_f16_64` 与 `routed_f16_wide` MoE 内核全部清零 spill/scratch（`PRIV=0/VSP=0/SSP=0`，微基准 `1.23×–1.81×`）、新增零溢出原生 `F16` `output.weight`/`draft_head` 支持（`hy4_f16_to_q8_0` + `hy4_head_argmax`/`hy4_head_top2` 原生 `F16Stage` WMMA + `HeadTop2Supports` 安全回退守卫）与 `Q5_K`/`Q6_K`/`Q8_0` 路由 MoE MMQ 回退（兼容社区 `F16` 输出头的 `Q4_K_M`/`Q4_K_S`/`Q5_K_M` GGUF），并加固双轨配对 `RDMA_DEV=auto`；按 Honesty Gate 将收益为负（`-0.9%..-3.9%`）的 `C=2..6` 批内小树投机默认关闭（`HY4_STEP28_BATCH_TREE=1` 可选，`b81` 已加固 `path_nodes[16]` 同步）。同启 ABBA（`HY4_SESSIONS=12`，100% 无损，`4/4` 文本 + `2048²` 视觉逐位一致，**`49/49` 全套门禁 `61.8–65.5 s` 零失败**）：**32K 热态 Agent `C=12`** TTFT P50/P95 **`1,724 -> 1,373 ms`**（**`-20.4%`**）、**1K 冷突发 `C=12`** TTFT P95 **`11,307 -> 8,244 ms`**（**`-27.1%`**，汇总吞吐 **`+14.2%`**）、**Mixed `4× 交互 + 1× 16K`** 16K TTFT **`20,794 -> 18,835 ms`**（**`-9.4%`**）且交互 ITL P95 **`683 -> 619 ms`**（**`-9.4%`**）、**冷态 `2048²` 视觉** **`4,382 -> 4,257 ms`**（`-125 ms`）、`16K`/`48K` 冷预填 **`1,495 / 1,479 tok/s`**，静置空闲功耗 **`13.01 W` / `15.09 W`**。
- **并发 TTFT 降幅 `-58.5% .. -75.7%`、多请求 Prefill 合批与 96 行自适应批量校验（`b79-step27-conc-ttft`，`v0.6.3`）**：新增 `StepPrefillBatch` / `TpInstructionOp::kPrefillBatch=23`（协议 `kVersion=25`）/ `Hy4Engine::PrefillBatchMulti`，将最多 `12` 条等待中的短中提示词（单条 `<= 1,024`、总计 `<= 2,048` 行）合并为单次 TP2 锁步前向并直接输出各完成项 logits；实现 prefill 完备瞬间直发首 token 预览（`PublishImmediateFirstTokenPreview`）、`Policy` 末 token / 最短优先调度、`PrefillBesideDecode` 末 token 直出（`mixed_prefill_final_token`）；将批量投机校验上限从 `64` 扩至 `96` 行（`head_argmax_*` 全系列 `PRIV=0/VSP=0/SSP=0`）并按会话 EMA 自适应分配草稿宽度（`K ∈ {2,3,4,6}`）；打通 `batch_mode && T >= 128` FP16 Attention Heads 并修复长上下文（`pos >= 2048`）批量校验覆盖 `dfly_tap_rows = 1` 的存量缺陷。同启 ABBA（`HY4_SESSIONS=12`，100% 无损，隔离冷启 `4/4` 比特一致，`verify-harness-b7.py` `49/49 PASS` `64.9 s`）：**Steady `C=12`** TTFT P50 **`3,331 -> 811 ms`**（**`-75.7%` / `4.11×`**，聚合输出 `+9.3%`）、**32K Warm Agent `C=12`** TTFT P50 **`3,960 -> 1,322 ms`**（**`-66.6%` / `3.00×`**，聚合输出 `+10.6%`）、**1K Cold Burst `C=12`** TTFT P50 **`16,836 -> 6,296 ms`**（**`-62.6%` / `2.67×`**，聚合输出 `+14.8%`）、**Mixed `4× 交互 + 1× 16K`** 交互 TTFT **`1,044 -> 433 ms`**（**`-58.5%`**）。
- **12 会话融合并发池（`conc 12` `385.9 tok/s` / `12×48K` `257.1 tok/s`，`+66%`）与 100% 无损的 15-token PLD、跨会话后缀语料、宽树投机（`b76-step26`）**：将 `kMaxBatchMembers`（`8 -> 16`）、`kMaxBatchSessions` / `kDflyMaxSessions`（`6 -> 12`）、`Hy4DflyMlaMeta` / `Hy4DflySlotMeta` 会话表（`8 -> 12`）、`SupportedPlans`（`2..12`）与 `max_yield_decode_width = 12` 全部抬升，使 `hy4_dfly_mla_f16` 与 `hy4_dfly_slot_prep_batch` 在全部 12 会话上融合执行（`VSP=0, SSP=0, SCR=0`）——`conc 12`（`256 0 code`）达 **`385.9 / 384.6 tok/s`**（单路 `32.2 tok/s`，`ttft_max = 0.09–0.11 s`，`3,072` token 仅 `7.93 s`，较 `v0.5.3` 的 `conc 6` 上限 `231.8 tok/s` 提升 **`+66.5%` / `1.66×`**），`conc 6` 达 **`240.5 tok/s`**（`+3.8%`）；热态共享仓 Agent 舰队在 `12×48K` 下达 **`257.1 tok/s`**（`turn_p50 = 3.6 s`、`itl_p95 = 109 ms`、`+65.7%`），`6×48K` 达 **`190.1 tok/s`**（`+22.5%`）。投机在完全无损前提下新增 15-token PLD 旁路链（`k1_extra = 26` 固定 RDMA 包）、Rank-0 `SharedNgramCorpus`（262,144 token 环形语料，`~4.3 MiB`，零 RDMA，`IngestContinuation` 无缝流入）、`16/6` 宽树、经 `SampleVerifier` 解锁的采样单流 PLD，以及 `RunDecodeBatch` 内的 Hybrid Batch PLD：冷态 `4K 256` **`63.9 -> 77.0 tok/s`**（`+20.5%`）、语料预热 **`120.1 tok/s`**（`2.00×`）、`4K 64` 语料预热 **`146.2–149.0 tok/s`**（`2.71×–2.76×`）、代码编辑 `83.3 -> 103.0 tok/s`（贪心，`+23.6`%）/ `74.9 -> 103.2 tok/s`（采样，`+37.8%`），输出逐字符一致且哈希不变。
- **突破单机内存墙，发挥双机满血容量**：Hy4-Flash `Q4_K_M` 权重总计 **`156.79 GiB`**（`92.0 GB` 主干与 MTP 头 + `63.36 GB` `F8_E4M3` Engram 查表），另加 `1.7 GB` DFly2 草稿器、`1.0 GB` SigLIP 视觉编码器及 `~40 GB` 的 `6 × 512K` 状态池。双机互联提供 **`256 GB`** 统一内存，每机保留 **`16 GiB`** L1 RAM 瞬时恢复前缀快照。
- **GPU + XDNA2 NPU 异构冷预填与混合预填卸载（`48K` 冷态 `1,431 tok/s`，混合 `1,176 tok/s`，`b75-step25-ttft-tpvit`）**：在 TP2+SP2 序列并行与全零溢出内核栈（全部 `144` 个 `split_gemv` 变体 `0` SGPR spill、`prune_thin` VGPR `213 -> 70/74`、`MlaPrefillFastKernel` 在全部 `12` MLA + `30` SWA 层寄存器直取）基础上，将 **88 个线性算子（`2.00 GiB` Tier-0 权重池：42 层 `attn_gate` + 4 层 `engram_kv` + 42 层 `wo`）** 卸载至每台主机的 **50-TOPS XDNA2 NPU**（`RyzenAI-npu5`），并新增中等长度 SP2（`T >= 256`，`16` 行均衡切分）、输入空间 Engram Reduce-Scatter（跨机流量压缩 `10×`）与 `T=512..1023` 单遍混合预填 + `512` 行 NPU 卸载，使 `16K` 冷预填达 **`1,433.8 tok/s`**（较 `b48` `1.67×`）、`48K` 达 **`1,431.1 tok/s`**（`1.81×`，历史峰值 `1,526.0 tok/s` 见 `v0.5.1`），4 路并发解码下的混合预填达 **`1,176.4 tok/s`**（较 `b48` **`+55%`**）。
- **视觉 UX：`256 MiB` 跨请求图像嵌入 LRU（`2048²` `-46.1%`）与锁步多图 TP2 数据并行 ViT（`-23.5%`）**：与 KV 前缀缓存解耦的 SHA-256 图像嵌入 LRU（键为 `(width, height, pixel_bytes, output_width, kernel_flags)`）把重复图片变成 `1.3–5.2 ms` 与 **0 次 GPU 发射**——在 KV 前缀缓存 **MISS** 的同批 ABBA 下，`2048×2048` **`5,395.7 -> 2,907.0 ms`**（**`-2,488.6 ms`** / **`-46.1%`** / `1.86×`）、`1024×1024` **`1,260.3 -> 962.2 ms`**（**`-23.7%`**），均 `exact_match=True`。`EncodeImagesDataParallel` 再将一次多图请求分摊到两机（Rank 0 编码偶数图、Rank 1 编码奇数图，零填充分块 `ExchangePartial` + 双 rank LRU 写入），使冷态 `2 × 2048×2048`（`8,320` tok、2 个 chunk）**`10,767.3 -> 8,240.4 ms`**（**`-23.5%`**）、`2 × 1024×1024` **`2,217.7 -> 1,894.5 ms`**（**`-14.6%`**）、非对称 `1024×1024 + 512×512` **`1,437.4 -> 1,391.3 ms`**（`-3.2%`）；`kWorkspacePoolMaxPatches` 由 `8192` 升至 `16384`（覆盖 `2048×2048`），每张 `2048²` 图省去 `6×` `hipMalloc`/`hipFree` + 同步 H2D。Step 25（`b75`）再加入 **单图 TP2 并行 ViT**：单张 / 奇数张大图（`patches >= 8192`）把全部 `27` 层 SigLIP 拆分到双 rank（每 rank `8` 头 `kHalfHidden=576` 的 `FusedAttentionHy4WmmaV3<576>` `SCR=0`、`2160 / 2144` 行 `16` 对齐 FFN 保持 100% WMMA、可交换分块 BF16 AllReduce + 融合 BiasResidual、`8` 字节 `SyncTpVitDecision`），冷态 `2048²` **`5,514.6 -> 4,769.1 ms`**（`-13.5%` 端到端，Gate 2 `4,672.8 ms` 即较 `b69` **`-56.9%`**）、`3072²` **`16,933.5 -> 13,351.4 ms`**（`-21.2%`）。
- **机箱层 P0（`MapFixedBuffer()`）与上游 VMM / 缓存 UX（`#1363` + `#1894` + `#1938`）**：`288 MiB` 固定 RDMA 收发窗口（`0x6000_0000_0000..0x6000_1200_0000`）在 `hipHostRegister(Mapped)` **之前**先用 `memset` 预热、标记 `MADV_DONTFORK` 并尽力 `mlock()`（拆除时 `munlock`）——双机均报告 `Locked: 147456 kB × 2`（`VmFlags: lo dc`），即便遇到 `1.76 s` / `0.89 s` 内存规整抖动也保持 **GPU 页错误 0 次**。上游 `#1363` 让 `PagePool` 监听 `workingset_refault_file`（回收刹车 `60 s`、超过 `kHighPages` 后归还多余页、`kHighPages` 以上预热页需 `2× HostFreeFloorBytes()`，面向 128 GiB 主机）；`#1894` 加入互斥保护的 `HostReserve` 与防空下溢的宿主保留校验；`#1938` 为 `RetentionPolicy` 增加 `turn_reused` / `frontier_used` 与 6 元组 `PressureOrder`，在内存压力下让被恢复的深层多轮会话与刚恢复的重试副本优先于新入队的短检查点（`sizeof(RetentionPolicy)` 仍为 `11,392 B`）。Step 25 将 `tests/cache/retention_test.cpp` 对齐上游 `#1938` 全量覆盖（`cache_retention_test` **`43/43 PASS`** + `mem_ledger_test` **PASS**），并在启动时预提交 **`4.00 GiB`** 的 L1 后备内存（`min(4 GiB, budget / 2)`，双机仅需 `743 / 730 ms`），而不是原先意外的 `512 MiB`；真正的 `--cache-ram-bytes off` 纯磁盘模式仍保留 `512 MiB` 暂存。
- **100% 无损的采样 / 批量 / 语法约束投机解码（`+80% .. +440%`）**：在 `temperature > 0` / `top_p` 采样、带长度惩罚、`tools` / `json_schema` 约束 + 思维链、`reasoning_budget` 与 `logprobs` 等全配置流量下，真批投机解码保持**数学上 100% 无损**——Rank 0 权威 `SampleVerifier`（+ 临时 `SamplerState`）每会话广播 3 个 float，使 Rank 1 彻底跳过 `394 MB` 目标头，消除串行非投机回退。同批 ABBA（`temp=0.7, top_p=0.95`）：`1× code` **`20.1 -> 36.1 tok/s`**（**`+80%`**）、`2× 采样` **`20.3 -> 56.4 tok/s`**（**`+178%`**）、`2× 混合` **`26.9 -> 57.2 tok/s`**（**`+113%`**）、`6× 采样` **`20.3 -> 109.5 tok/s`**（**`+440%`**）；语法强制前缀投机（`JsonConstraint::ForcedPrefix` + Viterbi DP + `DraftGrammarTokens`）在严格 `json_schema` 下再添 **`+5.0%`**（贪心）/ **`+6.1%`**（采样）/ **`+9.9%`**（`4×` 批）；在线 EMA `Spec-K` 与无锁 `2 ms` 自旋 RDMA 使 `6×48K` 共享仓 Agent 聚合达 **`155.2 tok/s`**（较 `b48` **`2.63×`**）；Step 25 另交付 **零阻塞首 token** 发布（`Hy4TextRunner::PreviewFirstToken()` 在同步 L1 `Capture()` 之前直接用每会话 host logits 发出 token #1，零 RDMA，并以 `hy4.pending() < 0` 守门保证与 `DecodeStepPlanned` 逐位一致）。
- **视觉 WMMA V3 + TP2 并行 ViT、`70 ms` 热启动 TTFT 与 `61.7 s` 冷启动**：`1024×1024` / `2048×2048` SigLIP ViT 使用零溢出 `Bf16GemmWmmaHy4`（`128×128×32`、`VGPR=138`、`LDS=20480 B`、`SCR=VSP=SSP=0`）与 `FusedAttentionHy4WmmaV3`（`256×64`、`512` 线程 / 16 wave、QK 常驻 VGPR、`Exp2Fast`、wave 私有 `sP[16][16][24]`、零 `p_lds.f32` / `stats` LDS、每 K-tile 仅 `2` 次同步、`VGPR=242` / `LDS=35,072 B` / `SCR=VSP=SSP=0`），取代 ROCm 7.2.4 下静默回退标量 FMA 的 `hipblasGemmEx`——`2048²` 注意力 **`1,756.7–1,759.3 ms`**（`19.0 TFLOPS`，较 V2 `1.60×`、较标量 `2.34×`），`2048²` ViT 核耗时 **`7,774.2 -> 2,522 ms`**（较 `b71` **`3.08×`**），多模态端到端 TTFT **`2,214.6 -> 1,323.8 ms`**（`-40.2%`）与 **`10,835.2 -> 5,604.4 ms`**（`-48.3%` / `-5,231 ms`，`100%` 输出一致，`cos=0.9999676` / `0` NaN）。中等长度 SP2 消除 `T = 256..1023` 的 TTFT 悬崖（`-11.3% .. -18.2%`）；`64 KiB` 块级 L1 RAM + 可出借 `backing=state_pages`（`15.86 GiB`/rank）+ 硬件 SDMA `restore_beside_decode` 将并发 `49K` NVMe 恢复的解码最大停顿从 **`371.4 -> 155.0 ms`**（`-58.3%`，冷 NVMe `-96.6%` / `30×`）；`16` 线程直取 `::pread` 的 `FastUploadPool`（+ `POSIX_FADV_DONTNEED` 回收）将双机冷启动压至 **`59.3–61.7 s`**（`5.5×–5.7×`，`READY` 于 `63–65 s`），`67.62 GB`（`92,943` 条）L2 缓存恢复仅需 **`0.285 s`**；Step 24 再加入 `16,384` patch 视觉工作区池与每 worker 复用的 `FastUploadPool` 暂存（单次启动减少约 `7,200` 次 `mmap`/`munmap`），冷启动稳定在 **`61.71 s`**（`READY` 于 `64.61 s`，`backing_prepared = 4.00 GiB` 耗时 `743 / 730 ms`，`67.35 GB` / `91,284` 条 L2 恢复 `0.375 s`），`288 MiB` RDMA 已 `mlock`，**GPU 页错误 `0` 次**。Step 25 的 `PreviewFirstToken()` 再把 `50K` NVMe **磁盘命中** TTFT 降至 **`222.1–430.5 ms`**（`10.9×–23.5×`）、RAM 命中 `48K` TTFT `124 -> 70 ms`（`-43.5%`，哈希不变）、`conc 6` `ttft_max` `0.16 -> 0.05 s`（`3.2×`），且全部逐位一致。
- **硬核实测与开箱即用**：仓库内置 [`ops/npu-designs/`](ops/npu-designs/) 预编译 XDNA2 `bfpgemm` 算子与 [`benchmarks/`](benchmarks/) 一键复现套件，通过贪心哈希逐位对齐（`sha256=6f6094b2c58153a6`，`4/4` 哈希逐位一致）、SigLIP ViT 数值对拍（`cos=0.9999625–0.9999697`，`0` 个 NaN）与 **`48/49 PASS`** 全功能回归（`v0.8.0` 仅需 `55.5 s`；`v0.6.x`–`v0.7.0` 为 `49/49`、`62.4–64.4 s`，覆盖 8 图数据并行、`2048²`、`3072²` 与同尺寸防陈旧校验），另有 `tp_control_test`、上游 `#1938` 的 `cache_retention_test` **`43/43 PASS`**、`hy4_ops_test` **`HY4_OPS_OK`**、`hy4_vision_check` `0` 比特差异（`cos=1.000000000`）与 `hy4_q8kv_test` **`HY4_Q8KV_OK`**。

---

## 实测性能总览（`v1.0.1` · `b102-step44-512k`）

<p align="center">
  <img src="assets/hy4/bench-zh.svg" alt="Hy4-Flash TP2+SP2+XDNA2 中英文对照实测性能面板" width="100%"/>
</p>

> [!NOTE]
> **测试平台与统一口径**：两台 AMD Ryzen AI MAX+ 395（每机 `40 CU / gfx1151` + `RyzenAI-npu5` XDNA2 NPU，128 GB 统一内存，Ubuntu + ROCm 7.2.4 + XRT），双机经 2 根 **USB4/TB4 RDMA**（`usb4_rdma0`，4 轨写条带化约 `2.8–3.0 GB/s`）及有线千兆控制面（`0.3 ms` RTT）互联。权重：`Hy4.1-Flash` `Q4_K_M`（**100% 零改动**）+ `DFly2.1` 草稿器，`--sessions 16 --context 524288`（默认 `16 × 512K` 无损 FP16 `layout 7`，`full_context_sessions=2`、`shared_state_bytes=13,771,530,640` / `12.83 GiB`、双机 `VmSwap: 0 kB`；`1M` 通过 `HY4_CONTEXT=1048576` 可选），`HY4_THINK=off`，`--cache-ram-bytes 17179869184`（`16 GiB/rank` L1 RAM 基线，Step 34 对称出借最高至 `24.0 GiB/rank` / `+50%`）+ 每机 `64 GiB` L2 NVMe 缓存（Step 35 零页缓存 `O_DIRECT + io_uring` I/O；纯磁盘 L2 ABBA 使用 `--cache-ram-bytes off`），`HY4_KV_Q8` 未开启（生产默认无损 FP16 `layout 7` KV：`512` 行 SWA 裁剪 + 全注意力 MLA 行 `1,152 B/row`，`-swatrim` `state_abi`），且**不开启任何 `/tmp/hy4-no-*` 开关**，全部耗时均为客户端直连 `http://127.0.0.1:8080/v1` 实测墙钟时间；所有 A/B 对比均为同一次开机内的 ABBA 配对。`v1.0.0` / `v1.0.1` 列中的 `—` 表示该行未在该版本上按完全相同的口径复测（完整 `v1.0.1` `lcdb-v1.3` 与 Step 44.1 快照见 §1b，保留的 `v0.9.0` Steps 31–35 五道门禁快照见 §1c，`v0.8.0` Step 30 快照见 §1d，`v0.7.0` 快照见 §1e）。

### 1. 端到端推理与并发 Agent 实测

| 评测场景 | 负载规格 | 初始版（`b48` / `OFF`） | `v0.4.0`（`b64-step15`） | `v0.5.2`（`b74-step24`） | `v0.5.3`（`b75-step25`） | **`v0.6.0`（`b76-step26`）** | **`v0.7.0`（`b82-step29`）** |**`v0.8.0`（`b83-step30`）**| **`v0.9.0`（`b89-step35`）**| 较 `b48` 倍率（或基线变化） | **`v1.0.0`（`b101-step44`）** | **`v1.0.1`（`b102-step44-512k`）** | 验证 / 复现入口 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:| ---: |---:|---|
| **`16K` 冷 Prefill** | `15,738` tok（`HY4_CACHE_PROMPT=off`） | `859 t/s` | `1,458.3 t/s` | `1,436.9 t/s` | `1,433.8 t/s`（`prefill_tps=1,448.1`） | **`1,520.9 t/s`**（`prefill_tps=1,523.5`） | **`1,498.7 t/s`** |**`1,534.3 t/s`**（`17,882` tok，`11.655 s`）| **`1,533.8 t/s`**（`18,318` tok；`b87` 峰值 `1,566.6`） | **`1.74×`** | **`1,329.5 t/s`**（lcdb-v1.3，`16×1M`） | **`1,115.9 t/s`**（lcdb-v1.3，`16×512K`） | GPU + 88 算子 XDNA2 NPU · `hy4bench.py prefill 16000` |
| **`48K` 冷 Prefill** | `49,115` tok（`HY4_CACHE_PROMPT=off`） | `792 t/s` | `1,451.5 t/s` | `1,481.1 t/s`（峰值 `1,526.0` 见 `v0.5.1`） | `1,431.1 t/s`（`prefill_tps=1,467.5`，单次峰值 `1,515.6`） | **`1,514.3 t/s`**（`prefill_tps=1,515.7`，`decode=63.6 tok/s`） | **`1,515.7 t/s`** |—| — | **`1.91×`** | — | — | 零溢出 `split_gemv` + `prune_thin` · `hy4bench.py prefill 48000` |
| **混合 `4 解码 + 16K`** | `T=516` 单遍 + XDNA2 `512` 行卸载 | `759.8 t/s` | `1,109.6 t/s` (`15.8 s`) | `1,249.2 t/s`（`14.3 s`） | `1,176.4 t/s`（`15.2 s`） | **`1,169.3 t/s`**（多轮 `1,095.3–1,169.3`） | **`782–832 t/s`** 预填 · **`38.5–41.0 t/s`** 4 路解码 |—| — | **`+14.9%` / `+57%..+81%`** | — | — | `mixed-bench.py parallel 4 128 16000`（`mixed_passes=7`） |
| **中等长度冷文本 TTFT** | `T=256..1023`（`312` / `452` / `592` / `872` tok） | — | `508.8` / `591.1` / `709.7` / `902.5 ms` | `431.7` / `483.8` / `629.7` / `755.4 ms` | `431.7` / `483.8` / `629.7` / `755.4 ms` | **`431.7` / `483.8` / `629.7` / `755.4 ms`**（保持不变） | — |—| — | **`-11.3% .. -18.2%`** | — | — | 中等 T SP2（`T >= 256`，`16` 行均衡切分） |
| **`8K` 冷态 TTFT 开销** | `ttft − prefill`（同批 ABBA `OFF/ON/ON/OFF`） | — | — | `74.1 ms` | `42.7 ms` | **`42.7 ms`**（保持不变） | — |—| — | **`-42.4%`** | — | — | `PreviewFirstToken()` 在同步 L1 `Capture()` 之前发布 token #1 |
| **多模态端到端 TTFT（单图）** | `1024×1024`（`1,085` tok）/ `2048×2048`（`4,189` tok） | — | `2,099.3` / `10,692.7 ms` | `962.2` / `2,907.0 ms`（嵌入 LRU 命中） | `962.2` / `2,911.0 ms`（LRU 命中） | **`962.2` / `2,911.0 ms`**（LRU 命中，保持不变） | **`917 ms` / `2,686 ms`** |— / **`4,143.0 ms`**| — | **`-27.2%` / `-50.2%`** | — | — | 对比 LRU-OFF `1,260.3` / `5,395.7 ms` · `256 MiB` SHA-256 图像嵌入 LRU（单次 `1.3–5.2 ms`、`0` 次 GPU 发射） |
| **多图端到端 TTFT** | `2 × 1024×1024` / `2 × 2048×2048`（`8,320` tok、2 chunk）/ 非对称 `1024² + 512²` | — | — | `1,894.5` / `8,240.4` / `1,391.3 ms` | `1,894.5` / `8,240.4` / `1,391.3 ms`（保持不变） | **`1,894.5` / `8,240.4` / `1,391.3 ms`**（保持不变） | — |—| — | **`-14.6%` / `-23.5%` / `-3.2%`** | — | — | 对比 LRU-OFF `2,217.7` / `10,767.3` / `1,437.4 ms` · `EncodeImagesDataParallel` 锁步 TP2 数据并行 ViT |
| **单图高分辨率 TP2 并行 ViT** | `2048×2048`（`16,384` patch）/ `3072×3072`（`36,864`）/ `1024×1024`（`4,096`） | — | `10,835.2 ms`（`2048²`） | `5,514.6` / `16,933.5` / `1,233.9 ms`（冷 ViT，LRU OFF） | `4,769.1` / `13,351.4` / `1,231.9 ms`（Gate 2 `4,672.8` / `13,641.5`） | **`4,445.8` / `12,319.3` / `1,231.9 ms`** | **`4,074.3` / `11,778.0` / `1,216–1,270 ms`** |**`4,143.0` / `11,309.8` / `— ms`**| — | **`-62.4%`** vs `v0.4.0` | — | — | INT8 每 64 组对称分块 + 重叠 TP2 AllReduce（`1,232 B/patch`，`-46.5%`）+ `FusedAttentionHy4WmmaV4<320>`（`SCR=0`，注意力 `7.9–8.1%` 更快）· ViT 编码+RDMA `-15.3%` / `-16.7%` · `2048²` 发票 OCR 100% 精确 |
| **`1×4K` 贪心代码** | `4,350` tok 提示，`256` / `64` tok | `42.0 tok/s` | `60.0 tok/s` | `63.2 tok/s` | `63.9 tok/s` | **`77.0` / `55.6 tok/s`**（冷态）· 语料预热 `120.1` / `146.2–149.0 tok/s` | **`64.1 tok/s`** 冷态 · 恢复命中 `152.9` / `140.5` |**`76.4 tok/s`**（`bde5b43a5e7985b2`，`ttft = 2.823 s`）| **`78.0 tok/s`**（`bde5b43a5e7985b2`，`ttft = 2.837 s`） | **`+53%`** | — | — | 4/4 逐位一致 `bde5b43a5e7985b2` / `6f6094b2c58153a6` / `b5b55958bb9d84e9` / `f666668cbdeaa821` · 15-token PLD + 跨会话语料 |
| **`1×48K` 微基准** | `256` tok 贪心 `code`（`hy4bench`） | `40.8 tok/s` | `48.0 tok/s` | `49.1 tok/s` `code` / `28.8` `story` | `46.8–47.2 tok/s` `code` / `28.4–28.6` `story` | **`46.8–47.2 tok/s` `code` / `28.4–28.6` `story`**（保持不变） | **`50.8` / `28.7 tok/s`** |—| — | **`+25%`** | — | — | `hy4bench.py decode 256 48000 code` · 冷 `48K` 门禁 `decode = 63.6 tok/s` |
| **`50K` NVMe 磁盘命中 TTFT** | `48K code`（50,137 tok）/ `48K story`（50,125 tok）/ `6×52K` 领先项（52,830 tok） | — | `3,605.2` / `5,209.3` / `8,746.5 ms` | `3,605.2` / `5,209.3` / `8,746.5 ms`（同批 OFF） | `329.8` / `222.1` / `430.5 ms` | **`338` / `233 ms`** | — |**`52.0 ms`**（`48.7 ms` 内恢复 `11,430` tok）| — | **`10.7×` / `22.4×`** | — | — | 零 RDMA 直发每会话 host logits token #1 · `cache_restore_ms=317.7 / 208.7` · 可选 `HY4_KV_Q8=1` 50K 恢复 `183 ms`（`172.6 ms`） |
| **热 `48K` 缓存恢复** | L1 RAM 命中 / L2 NVMe 磁盘恢复 | `1.61 s`（热 `p50`） | `1.54–3.96 s`（磁盘，Step 22 前） | RAM `0.10–0.11 s` · 磁盘 `0.513–0.695 s` | RAM `0.070 s` · 磁盘 `0.222–0.330 s` | **RAM `0.070 s` · 磁盘 `0.222–0.330 s`**（保持不变） | — |**`48.7 ms`** 恢复 · `52.0 ms` TTFT| **`293.5 ms`** 冷态 L2 NVMe 恢复（`40,960` tok ABBA）· 页缓存 `0.0 MiB` | **RAM `23×` / 磁盘 `4–6×`** | — | — | `PreviewFirstToken()` 提前于 L1 `Capture()`（RAM `124 -> 70 ms`，`-43.5%`，哈希仍为 `b5b55958bb9d84e9`） |
| **默认无损 FP16 `layout 7` 检查点** | `4K` / `8K` / `16K` / `48K` 检查点尺寸（`-swatrim`） | — | — | — | — | — | **`88.0 MB`** / `154.9` / `318.5` / `824.8 MB` |—（沿用 `layout 7`，`0` 失效）| — | **`-60.3%` / `-47.5%` / `-30.6%` / `-14.6%`** | — | — | SWA 窗口分量 `4,607 -> 512` 行裁剪，全注意力 MLA 行保持 `100%` 无损 FP16（`1,152 B/row`）· 持久化让出 `2 s -> 15 s`（`51.9K` 冷预填 `1,472.3 -> 1,512.6 tok/s`）· `-swatrim` `state_abi` 对等后缀 |
| **采样生产流量**（`temp=0.7, top_p=0.95`） | `1× code` / `2× 采样` / `6× 采样` | — | `20.1` / `20.3` / `20.3 tok/s`（串行回退） | `36.1–36.7` / `56.4` / `109.5 tok/s` | `36.1–36.7` / `56.4` / `109.5 tok/s`（保持不变） | **`36.1–36.7` / `56.4` / `109.5 tok/s`**（保持不变） | — |**`32.35 tok/s`**（`temp=0.7`）/ `—` / `—`| — | **`+80%` / `+178%` / `+440%`** | — | — | Rank-0 `SampleVerifier`（每会话 3 个 float，无损）· 采样单流 PLD 再增 `+37.8%`（`74.9 -> 103.2 tok/s`） |
| **`6×0` 满载吞吐** | `6 × 0` tok 提示，`256` tok 贪心 `code` | — | `195.1 tok/s` | `232.1 tok/s`（单路 `38.7`） | `231.8 tok/s`（单路 `38.6`，`ttft_max=0.05 s`） | **`240.5 tok/s`**（单路 `40.1`，`ttft_max=0.05 s`） | — |—| — | **`+23%`** | — | — | Hybrid Batch PLD + 融合 DFly2 slot 预处理 · `conc 6 256 0 code`（较 `v0.5.3` `+3.8%`） |
| **`12×0` 满载吞吐** | `12 × 0` tok 提示，`256` tok 贪心 `code` | — | — | — | `231.8 tok/s`（`conc 6` 上限） | **`385.9 / 384.6 tok/s`**（单路 `32.2`，`ttft_max=0.09–0.11 s`，`3,072` token 仅 `7.93 s`） | — |**`299.3 tok/s`**（单路 `25.2`，`ttft_max = 0.64 s`）| — | **`1.66×`** | — | — | 12 会话融合池（`SupportedPlans 2..12`，`VSP=0, SSP=0, SCR=0`）· `conc 12 256 0 code` · 较 `v0.5.3` `conc 6` `+66.5%` |
| **`6×48K` 共享仓 Agent** | `turns 48000 3 128 6 --shared` | `58.9 tok/s` | `135.0–136.4 tok/s` | 聚合 `153.4 tok/s` · 单路 `32.1 tok/s` | 聚合 `155.2 tok/s` · 单路 `31.2 tok/s` | **聚合 `190.1 tok/s`** · `decode_med` `41.6 tok/s` | — |—| — | **`3.23×`** | — | — | `warm_p50=0.39 s`、`turn_p50=2.2 s`、`itl_p95=84 ms`、`wall=7 s`、`cached=100%` · 较 `v0.5.3` `+22.5%` |
| **`12×48K` 共享仓 Agent** | `turns 48000 3 96 12 --shared`（热态舰队） | `58.9 tok/s`（`6×48K`） | — | — | `155.2 tok/s`（`6×48K`） | **聚合 `257.1 tok/s`** · `decode_med` `27.3–27.4 tok/s` | **`220.4 tok/s`** 热态（单路 `19.0–22.0`） |—| — | **`3.74×`** | — | — | `warm_p50=0.77 s`、`turn_p50=3.6 s`、`itl_p95=109 ms`、`wall=10 s`、`cached=100%` · 较 `v0.5.3` `+65.7%` / `1.66×` |
| **并发 `49K` NVMe 恢复** | 解码最大停顿（热 / 冷 NVMe） | — | `371.4 ms`（冷 `4,951 ms`，SDMA 前） | `155.0 ms`（`-58.3%`）；冷 `168.2 ms` | `155.0 ms`；冷 `168.2 ms`（保持不变） | **`155.0 ms`；冷 `168.2 ms`**（保持不变） | — |—| — | **`-58.3%` / `-96.6%`（`30×`）** | — | — | SDMA `restore_beside_decode` + 异步 `kLoadStashed`/`kValidate` |
| **双机冷启动** | 权重 + L2 NVMe 恢复 | `143–420 s`（L2 恢复） | `339.6 s`（Step 21 前） | `60.73 s`（`READY` 于 `65 s`） | `61.71 s`（`READY` 于 `64.61 s`） | **`READY 64 s`**（`R0 63.85 s` / `R1 59.91 s`） | **`READY 65–70 s`** |—| — | **`~5×`** | — | — | `backing_prepared = 4.00 GiB`（`733 / 716 ms`）· L2 `92,581` 条 / `67.49 GB` 仅 `283 ms`（`discarded=0`）· `Locked: 147456 kB × 2` |
| **稳定空闲功耗** | 静置 10 分钟后双机空闲 PPT | `~15–16 W` | `15–16 W` | `13.02 W` / `14.09 W` | `15.65 W` / `13.64 W`（最低 `13.08` / `13.00 W`） | **`14.26 W` / `15.15 W`**（最低 `12.10` / `14.04 W`） | **`13.08 W` / `16.02 W`** |—| — | **`-2%`** | — | — | `288 MiB` RDMA 已 `mlock`（`lo dc`），无新增 GPU 页错误，未开启任何 `/tmp/hy4-no-*` 开关 |
| **正确性与精度门禁** | API + 多模态 + 贪心哈希 + ViT | `49/49`（`150.9 s`） | `49/49`（`120.6 s`） | `49/49 PASS`（`75.9 s`） | `49/49 PASS`（`64.0 s`） | **`49/49 PASS`**（`62.4–64.4 s`） | **`48/49 PASS`**（`68.8 s`） |**`48/49 PASS`**（`55.5 s`）· `19/19` `PRIV=0`| **`48/49 PASS`**（`60.0 s`）· `100%` `PRIV=0` | **`-59%`** | **`lcdb-v1.3 PASS`**（`Hard-20 20/20`、`视觉 6/6`、`860` 内核 `PRIV=0`、`KL 0.00082`） | — | `sha256=6f6094b2c58153a6` · ViT `SCR=VSP=SSP=0` · `hy4_q8kv_test` `HY4_Q8KV_OK` · `essay decode=40.99 tok/s` |
| **缓存保留测试套件（`#1938`）** | `cache_retention_test` + `mem_ledger_test`（Linux / `gfx1151`） | — | — | — | `43/43 PASS` + `PASS` | **`43/43 PASS` + `PASS`**，另含 `tp_control_test` 与 `hy4_q8kv_test` | — |—| **`8/8` 单元测试套件 PASS** | **`全量覆盖`** | — | **`lcdb-v1.3 PASS`**（`Hard-20 20/20`、`Think ON 17/20`、`视觉 6/6`、`KL 0.00025`、`VmSwap: 0 kB`） | `turn_reused` / `frontier_used` 与 `PressureOrder` 内存压力排序 · `ctest -R cache_retention` |
| **可选 `Q8_0` MLA KV**（`HY4_KV_Q8=1`，`layout 6`） | KV `672 B/row` + `512` 行 SWA 裁剪，50K 检查点 / `512K` 会话槽 | — | — | — | — | **`529.3 MB`**（`-47.0%`）、**`5 × 512K`** 槽（`+67%`）、50K 恢复 `183 ms`、`12×48K` `259.6 tok/s` | — |—| — | **仅可选** | `HY4_KV_Q8=1`：`KL=0.00222` / `Top-1=99.51%`、`Hard-20 18/20`、`RULER 75%`、`Structured 100%` · 保持可选（`HY4_KV_Q8=auto` `>=512K`） | 默认 `HY4_KV_Q8_AUTO_MIN_CTX=1048576`（仅可选 `1M` 时自动启用） | 生产默认仍为 FP16（`49/49 PASS`，无 L2 失效）；`Q8` 在 `verify-harness-b7.py` 漂移 `3/49`、非 SP2 `mixed-bench` 回退 `-20%` · `3/3` 37K 大海捞针 · `cos = 0.999986–0.999993` |

### 1b. `v1.0.1` `lcdb-v1.3`（`b102-step44-512k`）与 Step 44.1 快照

在 `Hy4.1-Flash` + `DFly2.1` 上默认无损 FP16 `layout 7`、**`16 × 512K`**（`--sessions 16 --context 524288`，`--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`，seed `20261221`，`0` fairness warnings，`full_context_sessions=2`、`shared_state_bytes=13,771,530,640` / `12.83 GiB`，**双机 `VmSwap: 0 kB`**）。`HY4_CONTEXT=1048576` 仍为显式可选 `1M` 覆盖（可配 `HY4_KV_Q8=auto`）。下表 `lcdb-v1.3` 各行均来自同一评测套件（除非另注）；`—` 表示该快照未复测的小节。

| 小节 | 指标 / 负载 | `b97` / 基线 | `b100` | **`v1.0.1`（`b102-step44-512k`）** | 说明 |
|---|---|---:|---:|---:|---|
| `C1` Think OFF | 单流解码 | `40.61 tok/s` | `42.59 tok/s` | **`41.39 tok/s`** 中位（`33.27–51.27`、E2E `40.74`、`TPOT 24.16 ms`、`TTFT 224.46 ms`、`ITL p50/p95/p99 0.03 / 69.30 / 75.71 ms`） | `v1.0.1`：`prose 34.63`、`code 43.75`、`json 50.12`、`chinese 38.47` |
| `C1` Think ON | 单流解码 | `45.68 tok/s` | `41.81 tok/s` | `41.17 tok/s` 中位（`TTFT 212.41 ms`、`ITL p99 75.35 ms`） | 与 `v1.0.0` 基本持平 |
| `Concurrency` Distinct `C16` | 16 路并发独立流 | — | `123.5 agg · 0.0 ovl · 20,549 ms TTFT p95` | **`154.6 agg · 169.6 ovl · 10.4 med · TTFT p95 1,636 ms`** | `v1.0.1`：`C8 120.4 agg · 130.7 ovl · 16.7 med · TTFT p95 765 ms`（`SLO max_streams=8`）；`C1 37.8`、`C4 84.1`（`TTFT p95 465 ms`） |
| `Concurrency` Shared `C16` | 16 路共享前缀并发流 | — | `127.2 agg · 0.0 ovl · 19,899 ms TTFT p95` | **`167.6 agg · 179.6 ovl · 11.0 med · TTFT p95 1,064 ms`** | `v1.0.1`：`C8 127.0 agg · 138.6 ovl · 17.2 med · TTFT p95 691 ms`（`SLO max_streams=8`）、`C1 38.1`、`C4 87.2`、平均命中 `99.27%` |
| `Cold Prefill` 4K..1M | 冷预填（`tok/s`） | — | — | `4K 923.8`、`8K 989.2`、`16K 1,115.9`、`32K 702.9`（重启后瞬时回落；Engram 预热）、`64K 1,358.9`、`128K 1,412.1`、`256K 1,313.1`、**`512K 1,283.9`**；`1M = SKIPPED_MAX_CTX` | `v1.0.1`：`64K..512K` 为 `1,283.9–1,412.1 tok/s`；`1M` 通过 `HY4_CONTEXT=1048576` 可选 |
| `Warm Cache` 4K..1M | 热缓存命中 / 延迟 | — | `4K 2.8744 s / 0.0%`；`256K 80.4953 s / 73.1%`；`512K 440.7867 s / 0.0%` | `4K 0.315 s / 96.9%`、`8K 0.437 s / 97.2%`、`16K 0.172 s / 99.8%`、`32K 0.317 s / 99.7%`、`64K 0.517 s / 99.7%`、`128K 0.671 s / 99.8%`、`256K 0.844 s / 99.9%`、**`512K 2.188 s / 99.8%`**（`restore 507.4 ms`）；`1M = SKIPPED_MAX_CTX` | `v1.0.1`：较 `b101` `21.75 s` 快 `9.9×`，较 `b100` `440.79 s` 快 `201×`；`1M` 热缓存不在默认 `512K` 评测内 |
| `Depth Decode` | 各深度解码 | — | `256K 11.2 tok/s` | `4K 32.7`、`8K 32.6`、`16K 33.6`、`32K 36.0`、`64K 32.1`、`128K 32.1`、`256K 33.6`、**`512K 30.9 tok/s`**；`1M = SKIPPED_MAX_CTX` | `v1.0.1`：解决 `512K` `2.5 -> 30.9 tok/s`（`12.4×`） |
| `Agent 6-turn` | 6 轮共享仓 Agent | — | `avg hit 80.4%` | `avg hit 85.31%`、`avg TTFT 2,990.8 ms` | `v1.0.1`：`16K+5×3K` |
| `Hard-20` | 20 道高难题 | — | — | Think OFF **`20/20 (100%)`**；Think ON **`17/20 (85%)`**（`h17, h19, h20`） | Think ON 与 `b100`/`b101` 相同 |
| `RULER 16K..256K` | 5 个深度 | — | — | `75.0%`（各深度 NIAH `4/4`） | `v1.0.1`：`agg_count` 保持 `False`（与 `b100`/`b101` 相同） |
| `Structured` | JSON / Tool / Refusal / 4K 退化 | — | — | `100.0%` 全部 4 类；`4K long_degen` `0` 退化 | — |
| `Logprobs KL` | `1,430` tok 对比 `b97` | — | — | **`KL vs b100 = 0.00025 nats`**（`First-tok 0.00000`、`Top-1 99.94%`，Lossless/Near-Exact） | `v1.0.1` 参考 `b100` |
| `Vision` | 6 项多模态套件 | — | — | **`6/6 (100%)`**、`med_ttft 509.4 ms` | — |

#### `HY4_KV_Q8` 可选权衡（`layout 6`）

| 配置 | KV 布局 / 大小 | 对比 `b100` 质量 | `Hard-20` | `RULER` | `Structured` | 4K 退化 | 决策 |
|---|---|---:|---:|---:|---:|---:|---|
| `HY4_KV_Q8=1`（可选） | `layout 6`、`672 B/row`、MLA KV `-41.7%` | `KL=0.00222` / `Top-1=99.51%` | OFF `18/20 (90.0%)` / ON `18/20 (90.0%)` | `75.0%` | `100.0%` | `0/3` | 保持**可选**；`HY4_KV_Q8=auto` 在 `>= 1M` 时启用（`HY4_KV_Q8_AUTO_MIN_CTX=1048576`），默认 `512K` 保持无损 FP16 `layout 7`；`ops/hy4-tp2.sh` 自动给缓存目录追加 `-q8kv`，避免 `layout 6`/`layout 7` 共用检查点 |
| 未设 / `0`（默认） | 无损 FP16 `layout 7` | 生产基线 | Think OFF `20/20` | `75.0%` | `100.0%` | `0/3` | `16 × 512K` 生产默认（每 rank `12.83 GiB` 共享状态，双机 `VmSwap: 0 kB`） |

> **参考记录（`4x-DGX-Spark-lossless`）**：4× GB10 Pure-FP8 / 200G CX-7 参考机实测 `C1 103.35 tok/s`、`C16 distinct 308.1 tok/s`（`350 ms`）、`1M` 冷预填 `16,643.8 tok/s`（`59.98 s`）；仅作规模参照，并非同口径 `Q4_K_M` 双 APU 对比。

#### Steps 36–44.1 落地内容（除另注外均默认开启且无损）

- **Step 36（`b90`/`b91`）**：零 DFly2 PLD 预旁路（`19` 个 float 的 TP2 包、环境对称自 PLD 门控、`O(1)` 最新优先查找）+ 可选 DFly2 `hipGraph` 重放（`96` 项缓存、缓冲区失效、原子 ready 标志）。
- **Step 37（`b92`/`b93`）**：`Hy4.1-Flash` + `DFly2.1` 草稿器（`tools/convert_dfly2_1.py`）：因果 block-8 MLA（`attn_causal`）、`fuse012`、低秩 128 Q8/BF16 `logit_correction` + `scale_and_conf`（3200 维）、紧凑批 `base_logits`。
- **Step 38（`b94`）**：`DflyDraftBatch` `B1/B2/B3` `hipGraph`（`512` 项缓存）、自动缩放的 mlocked Engram RAM 缓存（`>= 96 GiB` 主机 `6,672 MiB` / `67.1M` 行，`HY4_ENGRAM_CACHE_MB` 覆盖）、默认开启 DFly2.1 Q8 LC 镜像。
- **Step 39（`b95`）**：默认开启的惰性 64 探针溢出 `SessionSam`（`2 × 32,768 = 65,536` token 双缓冲在线后缀自动机、`5,735` 次 oracle 校验、活跃约 `8.7 MiB` / 空闲 `0 B`、审计日志提速 `+19.75%`）；仅 Rank-0 的 DFly / MoE-prune / SAM-graft 保持可选关闭。
- **Step 40（`b97`）**：原生 `1M`（`1,048,576`）上下文 + 零 `userptr` 可出借 `2 MiB` VMM `state_pages` L1 池（`long_term_pinned_bytes=0`）+ `>512K` `PrefillBesideDecode` lookahead 修复。
- **Step 41（`b98`）**：`2-bit s^2/27` 抖动输出头筛选（`56.0 MiB` sketch）、XOR 交错 F16 MLA LDS（8K 预填 `+1.43%`）、`InstantiateGraph` fence 修复、缓存尾部裁剪 / `returns_memory` / `grid_reach`；Track 41A RDMA IRQ/BlockingSync 经 `-9.0%` 证伪后保持可选关闭。
- **Step 42（`b99`）**：抗抖动 FP32 `T <= 16` 校验 AR 对齐、会话槽隔离、`shared_corpus_` 默认隔离关闭、`mode=3` `5+2` 双分支 Y 树 PLD + 软冷却、标定后的 `N7_F3` 贪心 DFly2.1 树。
- **Step 43（`b100`）**：字节对齐 token 自愈 `SessionByteIndex` PLD（`byte_pld.hpp`）、非对称 `C=2..12` `k_s` 批调度、RDMA `spin=511/inline=256`、融合 Indexer top-k 重映射；`AllReduceHostSpan`（`0.00%` 中性）与 `>3`-tok GEMV 保持可选关闭。
- **Step 44（`b101`）**：零拷贝 `BorrowRowsView` + `512 MiB` 不出借底线 + 空闲长槽回收 + 近尾 `PersistGrid`（`378K` 请求以 `30 ms` 分块共享落盘 `376,832`/`5.91 GB` 与 `378,180`/`5.94 GB`，`0` 次 `capture_refused`）、sub-8K `256`-tok 遍内网格（`pt=5975` 热轮次 `0.0% / 4.612 s -> 98.5% / 0.420 s`，**`11.0×`** 更快）、`C=16` 单遍 `batched-w16`（`16×1M`、`860` 内核 `PRIV=0`）、`>=128K/256K` 深度隔离（`1×378K` + `4×685` 合批 `32.8–35.2 t/s`，`9.86–10.21 s` 对比 `37–58 s`）、`T=160..287` 短尾 SP2（`-30.1 ms` / `-6.1%` TTFT）、可选 `HY4_KV_Q8=auto`（`>=512K`、`-41.7%` MLA KV）与 `-q8kv` 隔离，以及 `Reset`/`Invalidate` 线程安全修复（移除 `current_` 覆盖、`reset_stream_`、`shared_corpus_mu_`、`STRESS_OK 11/11`、`0` 错误）。

- **Step 44.1（`b102-step44-512k`，`v1.0.1`）**：四项定向修复 —— `16 × 512K` 默认池 + `Step44StateCapEnabled()`（`StateCapacityBytes()` 预留 `16 GiB` L1 缓存/Rank 1 余量，保持 `full_context_sessions=2` 而非 `4`，双机 `VmSwap: 0 kB`）、`>=256K` 单树隔离扩展至 `StepPrefillBesideDecode`（`512K` 深度解码 `2.5 -> 30.9 tok/s`，`12.4×`；实机 `338K + 4×short` 混合负载保持 `plan=serial-fallback`、`batch_width=1`、`70.7 tok/s`）、`C=5..8` 的 `verify_budget` 限制在 `T <= 32`（`ema >= 460` 行上限提升仅限 `C <= 4`；Distinct Cold `C8` `102.3 -> 120.4 agg`、`16.7 med`、`TTFT p95 765 ms`、`SLO max_streams 4 -> 8`），以及 `Step44AutoKvQ8Enabled` 默认 `min_ctx` 由 `524288 -> 1048576`（`512K` 保持无损 FP16 `layout 7`；可选 `HY4_CONTEXT=1048576` 仍支持 `HY4_KV_Q8=auto` -> `-q8kv`）。

**回退开关**：`HY4_NO_STEP36`..`HY4_NO_STEP44` 加 `HY4_NO_STEP44_STATE_CAP=1`（及配套 `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` 子开关与 `/tmp/hy4-no-step36`..`/tmp/hy4-no-step44` 哨兵）；`HY4_STATE_CAPACITY_GIB`、`HY4_CONTEXT=1048576` 以及可选实验 `HY4_KV_Q8=auto|1`、`HY4_KV_Q8_AUTO_MIN_CTX=1048576`、`HY4_ENGRAM_CACHE_MB`、`HY4_STEP39_*`、`HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1`、`HY4_STEP43_DFLY=1`、`HY4_STEP43_HOST_AR=1`、`HY4_STEP43_HOST_AR_SLOTS=1`、`HY4_STEP30_NPU_ARENA2=1`、`HY4_DFLY_Q4K=1`、`HY4_STEP28_BATCH_TREE=1` 均需显式开启。

### 1c. `v0.9.0` Steps 31–35 ABBA 与五道门禁快照（`b89-step35`）

以下均为同一次开机内的 ABBA 配对（特性 `OFF -> ON -> ON -> OFF`），二进制为 `v0.9.0`（`b89-step35`），`HY4_SESSIONS=12`，生产无损 FP16 `layout 7`，不开启任何 `/tmp/hy4-no-*` 开关；Step 35 L2 NVMe 配对使用 `--cache-ram-bytes off`（刷出 12 槽，`40,960` tok = 每 rank `628.55 MiB` = 集群 `1.32 GB`，恢复前 `0` 常驻页）。

| 步骤 / 轨道 | 负载 / 命令 | 基线（`OFF`） | **`v0.9.0`（`b89-step35`，`ON`）** | 变化 |
|---|---|---:|---:|---:|
| 35 · `DirectIoRing` `O_DIRECT + io_uring` 与 8 路 Rank 1 恢复 | `40K` 冷态 L2 NVMe 恢复（`40,960` tok，`--cache-ram-bytes off`） | `749.3 ms`（`775.65` / `722.92`）/ 页缓存 `1,250.1 MiB` | **`293.5 ms`**（`268.51` / `318.45`；聚合 `4.49 GB/s` 对比 `1.76 GB/s`）/ **`0.00 MiB`** 页缓存（`0` 页、`0.0%`） | **`2.55×` / `-60.8%`** |
| 34 · 图文后 16 节点树 + 图像掩码 PLD | `MM_TREE` 语料预热解码 | `39.5 t/s` | **`70.9 t/s`**（`MM_CODE 85.4 -> 90.9`、冷态 `39.5 -> 43.6`、`MM_BATCH_C4 101.1 -> 107.7`；`0` 比特差异） | **`+79.5%`** / `1.79×`（冷态 `+10.4%`） |
| 34 · 前缀感知 `<= 64` 行 ViT 切片让位 | 活跃解码旁的活跃文本解码 / `worst_itl` | `41.8 t/s` / `862.1 ms` | **`51.7 t/s`** / **`771.2 ms`** | **`+23.7%` / `-10.5%`** |
| 32 · 遍内不切分前缀检查点 | `~1.4K` / `~2.94K` 冷预填 | `1,100.8` / `1,260.2 t/s` | **`1,288.6` / `1,427.8 t/s`** | **`+17.1%` / `+13.3%`**（`TTFT -14.7% / -12.0%`） |
| 33 · 采样/约束混合骑乘 | 采样 `k=0` 活跃解码 / `max_itl` | `34.1 t/s` / `706 ms` | **`36.0 t/s`** / **`662 ms`**（混合资格 `0% -> 100%`；重复轮 RAM 命中 `7.7–11.8 ms`） | **`+5.6%` / `-6.2%`** |
| 31 · 中 `T` 调度悬崖 + ViT `kQkvSplitBf16` | `conc 12` `T=84` / 实机 TP2 `2048²` | — | **`+4.0%`** / **`-70.8 ms`**（`VGPR=205`、`PRIV=0`；消除 `54` 次 `QkvSplitHy4` 发射） | **`+4.0%` / `-5.4%` GEMM+QKV** |
| 34 · TP2 半词表拼接 + 子集校验 logits + 队列/L1 出借 | `6×` 严格 `json_schema` / `36/36` 与 `48/48` 突发 / L1 容量 | `123.1 t/s` | **`124.8 t/s`**（D2H `-83%`；`10G+2JSON 240.6 -> 241.6`；`0` HTTP `503`；**`24.0 GiB/rank`** L1 出借 `+50%`） | **`+1.4%` / `+50%` L1** |

五道门禁快照（`b89-step35`，`--sessions 12`，`layout 7`，零 `/tmp/hy4-no-*`）：

- **门禁 1 — 确定性对等**：`4K-64` `6f6094b2c58153a6`（`55.9 tok/s`）与 `4K-256` `bde5b43a5e7985b2`（`78.0 tok/s`，`ttft = 2.837 s`）**逐位一致**；`16K` 前缀恢复 `b387779a789c37fb` `0` 比特差异、TTFT `31 ms`。
- **门禁 2 — 回归套件**：`verify-harness-b7.py` **`48/49 PASS`，耗时 `60.0 s`**（`19/19` 多模态通过）。
- **门禁 3 — 冷预填**：`16K` 冷预填 **`1,519.4–1,533.8 tok/s`**（`18,318` tok；`b87` 峰值 `1,566.6 tok/s`）。
- **门禁 4 — 解码与 L2 恢复**：`1×4K` 贪心 **`78.0 tok/s`**（`bde5b43a5e7985b2`）；`40K` 冷态 L2 NVMe 恢复 **`293.5 ms`**（`2.55×`，双机页缓存 `0.0 MiB`）；`16K` 前缀恢复 TTFT `31 ms`。
- **门禁 5 — 内核、套件、内存与稳定性**：**`100%`** 活跃内核零溢出（`PRIV=0 / VSP=0 / SSP=0`），`8/8` 缓存/平台/TP2 单元测试套件通过，双机 `VmLck = 721,932 kB`、`VmSwap = 0 kB`，两侧 Rank 日志 `0` 服务异常。

### 1d. `v0.8.0` Step 30 ABBA 与五道门禁快照（`b83-step30`）

以下均为同一次开机内的 ABBA 配对（特性 `OFF -> ON -> ON -> OFF`），二进制为 `v0.8.0`，`HY4_SESSIONS=12`，生产无损 FP16 `layout 7`，不开启任何 `/tmp/hy4-no-*` 开关；未在 `v0.8.0` 上复测的行不在本表列出。

| 轨道 | 负载 / 命令 | `v0.8.0` 基线（`OFF`） | **`v0.8.0`（`b83-step30`，`ON`）** | 变化 |
|---|---|---:|---:|---:|
| 1A · FP16 AR `96` 行校验上限 | 清语料 `conc 12`（`12×0`，`256` tok 代码） | `253.6 t/s` | **`274.2 t/s`**（实机 Gate 3 `conc 12` `299.3 t/s`，单路 `25.2`，`ttft_max=0.64 s`） | **`+8.1%`** |
| 4 · `Bf16GemmWmmaHy4V2` + 6 个融合 epilogue | 单卡 `rocprofv3` `2048²` GEMM+EPI / 总体 | `673.70` / `2,179.18 ms` | **`500.66` / `1,995.21 ms`**（`0` 比特差异） | **`-25.7%` / `-8.4%`** |
| 4 · `Bf16GemmWmmaHy4V2`（实机 TP2，同启） | `2048²` / `3072²` 冷态 TTFT | `4,215.7` / `11,563.8 ms` | **`4,143.0` / `11,474.4 ms`**（Gate 1 冷态 `3072²` `11,309.8 ms`，`831.2 t/s`） | **`-72.7` / `-89.4 ms`** |
| 2 · `hy4_head_top4` + `TIGHT_1.0` 采样树 | 单流采样解码 | `31.82`（`temp=0.7`）/ `30.94`（`temp=0.9`） | **`32.35` / `31.24 t/s`** | **`+1.7%` / `+1.0%`** |
| 1B · `DFly2 Q4_K` 主干（可选 `HY4_DFLY_Q4K=1`） | `code` / `story` / `4K code` / `conc 12` | Track 1A 默认 | `code +0.9%`、`story -1.7%`、`4K code -3.9%`、`conc 12 -3.1%`，额外 `+434.5 MiB/rank` 显存 | **→ 默认关闭** |
| 3 · XDNA2 NPU Arena-2（可选 `HY4_STEP30_NPU_ARENA2=1`） | `SHEXP_ONLY` 热稳态 / 路由通道 | 仅 Arena-0（`2,045 MiB`，`88` 算子） | `0.0%..+0.8%`，`ROUTED_UP -15.9%`、`WQA -9.8%`、`WQB -6.7%`（`207` 算子、`1,296 MiB`、`+2.53 GiB` 内存） | **→ 默认关闭** |

五道门禁快照（`--sessions 12`，`layout 7`，零 `/tmp/hy4-no-*` 开关）：

- **门禁 1 — 确定性对等**：典范 `4K-64` `6f6094b2c58153a6` 与 `4K-256` `bde5b43a5e7985b2`（`76.4 tok/s`，`ttft = 2.823 s`）**逐位一致**；`hy4_ops_test` `HY4_OPS_OK`；`hy4_vision_check` 在 `992²` / `1024²` / `2048²` 上均 `0` 比特差异、`cos = 1.000000000`；`19/19` 新内核 `PRIV=0 / VSP=0 / SSP=0`。
- **门禁 2 — 回归套件**：`verify-harness-b7.py` **`48/49 PASS`，耗时 `55.5 s`**（`19/19` 多模态通过、`essay decode 164.07 tok/s`、`0` 回归；唯一剩余项与 `v0.7.0` 相同的思考长度截断）。
- **门禁 3 — 冷预填与并发**：`16K` 冷预填（`17,882` tok）**`1,534.3 tok/s`**（`11.655 s`，较 `1,498.7 tok/s` 提升），`conc 12`（`12×0` `256` tok 代码）**`299.3 tok/s`**（单路 `25.2`）。
- **门禁 4 — 单流解码**：`1×0 code 512` **`59.9 tok/s`**，`1×0 story 512` **`31.6 tok/s`**。
- **门禁 5 — 缓存、内存与稳定性**：既有 `layout 7` 磁盘检查点**零失效**复用（`48.7 ms` 内恢复 `11,430` tok，`TTFT = 52.0 ms`），双机均 `Locked: 147456 kB × 2`，两侧 Rank 日志 `0` 错误。

### 1e. `v0.7.0` 混合负载 ABBA 与五道门禁快照（`b82-step29`，保留参考）

以下均为同一次开机内的 ABBA 配对（特性 `OFF -> ON -> ON -> OFF`），二进制为 `v0.7.0`，`HY4_SESSIONS=12`，生产无损 FP16 `layout 7`，不开启任何 `/tmp/hy4-no-*` 开关。

| 轨道 | 负载 / 命令 | `v0.7.0` 基线（`OFF`） | **`v0.7.0`（`b82-step29`，`ON`）** | 变化 |
|---|---|---:|---:|---:|
| 1 · 混合负载骑乘 + 自适应公平 | `mixed-bench.py parallel 4 1024 16384` — 并发预填 | `684–697 t/s` | **`782–805 t/s`**（Gate 3 `831.5 t/s`） | **`+14.9%`** |
| 1 · 混合负载骑乘 + 自适应公平 | 同一混合遍 — 4 路交互解码 | `18.7–25.3 t/s`（单路 `4.7–6.3`） | **`38.5–41.0 t/s`**（单路 `9.6–10.2`） | **`+57%..+81%`** |
| 2 · `layout 7` 无损 SWA 裁剪 | `4K` / `8K` / `16K` / `48K` 检查点尺寸 | `221.7 MB`（`4K`） | **`88.0 MB`**（`4K`）、`154.9`（`8K`）、`318.5`（`16K`）、`824.8 MB`（`48K`） | **`-60.3%`** / `-47.5%` / `-30.6%` / `-14.6%` |
| 2 · `15 s` 持久化去抖 | `51.9K` 冷预填 ABBA | `1,472.3 t/s` | **`1,512.6 t/s`**（`max_yield=15,001 ms`，`0.3%` 方差） | **`-1.02 s`** |
| 4 · `FusedAttentionHy4WmmaV5` | `2048×2048` 冷态 TTFT（`8/8` `clean=True`） | `4,205.0 ms` | **`4,074.3 ms`**（LRU 命中 `2,686 ms`） | **`-130.7 ms` / `-3.11%`** |
| 4 · `FusedAttentionHy4WmmaV5` | `3072×3072` 冷态 TTFT / `1024×1024` 冷态 | `12,295.8 ms` | **`11,778.0 ms`** / `1,216–1,270 ms`（LRU 命中 `917 ms`） | **`-517.8 ms` / `-4.21%`** |
| 3 · 融合批量树校验（可选 `HY4_STEP28_BATCH_TREE=1`） | `C=6 4K` 贪心 vs Step 28 串行 | `115.7 tok/s`（Linear） | **`116.5 tok/s`**（融合树） | **`+0.75%`**（连贯故事 `+1.4%..+5.2%`） |
| 3 · 融合批量树校验（诚实门禁） | `C=6` 采样故事 vs Linear | `83.4` / `78.9 tok/s` | `79.9–80.8` / `74.9 tok/s` | **`-3.1%..-5.1%` → 默认关闭** |

五道门禁快照（`--sessions 12`，`layout 7`，零 `/tmp/hy4-no-*` 开关）：

- **门禁 1 — 确定性对等**：`4/4` 典范贪心哈希 **逐位一致**；`6f6094b2c58153a6` 冷态 `58.0 tok/s` / `layout 7` 缓存命中 `152.9 tok/s`（TTFT `16 ms`），`bde5b43a5e7985b2` 冷态 `76.6 tok/s` / `layout 7` 缓存命中 `140.5 tok/s`（TTFT `19 ms`）。
- **门禁 2 — 回归套件**：`verify-harness-b7.py` **`48/49 PASS`，耗时 `68.8 s`**；严格 `json_schema` 在 `allow_pld = !has_grammar` 修复后完全通过，唯一剩余项 `tools multi-turn roundtrip` 已证明在 `default` 与 `HY4_NO_STEP29=1` 下逐字节一致（其在 `reasoning_effort=high` 下差 4 token 未能压进 `max_tokens=512`，在 `max_tokens=600` 下用 `555` token 干净完成并给出 `24 °C / Sunny`）。
- **门禁 3 — 冷预填**：`4K` `1,459.6 tok/s`、`16K` `1,498.7 tok/s`、`48K`（`50,115` tok）**`1,515.7 tok/s`**。
- **门禁 4 — 解码与并发**：`1×4K code 256` `64.1 tok/s`、`1×48K code 256` **`50.8 tok/s`**（历史新高）、`1×48K story 256` `28.7 tok/s`、热态 `12×0` `301.0 tok/s`（`ttft_max=0.16 s`，单路 `25.1`，零抖动）、热态 `12×48K` `220.4 tok/s`（`ttft_max=0.65 s`，单路 `19.0–22.0`）、混合 `4×1024 + 16K` 预填 `782–832 tok/s` / 4 路解码 `38.5–41.0 tok/s`（单路 `9.6–10.2`）。
- **门禁 5 — 稳定性与功耗**：冷启动 `READY 65–70 s`（Rank 0 权重加载 `16.10 s` / `2,991 MiB/s`），双机均 `Locked: 147456 kB × 2 (lo dc)`，两侧 Rank 日志均 `0` 错误，静置空闲功耗 `13.08 W` / `16.02 W`。

### 2. Step 16–35（`b65..b89`）落地清单（全部 100% 无损 / 逐位一致）

- **`b65` 零溢出内核**：全部 `144` 个 `split_gemv` 变体 `0` SGPR spill；`prune_thin` VGPR `213 -> 70/74`（省 `24` 次 memset）；`MlaPrefillFastKernel` 寄存器直取扩展至全部 `12` MLA + `30` SWA 层（`grid.y = 8/4/2` 头维度切分）；`T=2..64` 注意力输出改 FP16 直馈 `wv_b`；融合 `hy4_kv_store_ring_f16_multi` + 单次 `BatchKvTables` 上传（每步省 `210` 次发射与 `30+` 次 H2D）；`hy4_f16_dense_triple` 下探至 `T >= 9`。
- **`b66` 紧凑缓存**：`64 KiB` L1 RAM 块（原 `1.125 MiB`；`52K` 检查点 `2.93 GB -> 1.06 GB`）、可出借 `backing=state_pages`（`15.86 GiB`/rank 可用）、在途 prompt/frontier 捕获合并、`Persist` 精确去重 + 自适应 `2000 ms` 让出，以及 Rank 1 `TpPeerStore` 无锁 `Unlink` / 批量 `files.idx` / 前台 `Load()` 优先 / `O(1)` 双 LRU / `sync_file_range` + 延迟 `DONTNEED`（高频淘汰下 L1 RAM 命中 `100%`）。
- **`b67` 无损采样投机**：采样 / 惩罚 / 约束 / `reasoning_budget` / `logprobs` 全配置流量真批解码与投机保持 100% 无损（见上表 `+80%..+440%` 各行），30 次试验分布无偏。
- **`b68` 上游 P0/P2**：`RemapBarrier` / `DeviceWorkScope` / `FlushTranslations` 消除 `gfx1151` + Linux 7.0 的 `PERMISSION_FAULTS: 0x5`，`ScratchArena::MapRun` & `PagePool::Run` 修复；快车道 `/health` & `/ready`（负载下 `p50=0.33 ms`）、HTTP/WebSocket 加固、JSON Schema `$ref`/`anyOf`/`oneOf` 记忆化、SSE `AppendEscapedJson`、`cache_capture: false`、Anthropic tool delta 与默认模型回退，以及 Rank 0 `DiskStore` `O(1)` + `syncfs(2)`。
- **`b69` P1 性能**：语法强制前缀投机（贪心 `+5.0%` / 采样 `+6.1%` / `4×` 批 `+9.9%`）、硬件 SDMA `restore_beside_decode`（`HsaCopyEngine`）+ TP2 全异步 `kLoadStashed`/`kValidate` + SWA 死行裁剪（并发 `49K` 恢复停顿 `371.4 -> 155.0 ms`，冷 `4,951 -> 168.2 ms`）。
- **`b70`/`b71` TTFT 与启动**：`3.35×` 快并行冷启动（`FastUploadPool`）、视觉 M-RoPE SP2 预填 + ViT 工作区池（`1024+2K` `+26.2%`）、采样自适应 `Spec-K`（`+4.7–5.1%`，无效草稿 `-44.4%`）、无锁 RDMA 完成 + `2 ms` 自旋（`warm 6×48K` `+5.8%`、`attn-out` 等待 `-48.7%`、`latent` 峰值等待 `-87.7%`、空闲 CPU `0.0%` / 空闲 PPT `15–16 W`），以及生产看门狗 [`ops/hy4-watchdog.sh`](ops/hy4-watchdog.sh)。
- **`b72`**：ViT 全量 WMMA 加速（GEMM `5.56×–6.09×`、注意力 `1.45×–1.54×`）、中等长度 SP2 TTFT、异步 backing 预分配（热 `48K` 磁盘恢复 `0.513–0.695 s`）与分 rank 精确 `MADV_WILLNEED`（冷启动 `94.6–98.3 s`，L2 恢复 `0.239 s`）。
- **`b73`**：`FusedAttentionHy4WmmaV3`（`256×64`、零 `p_lds.f32` / `stats` LDS、每 K-tile 仅 `2` 次同步、`VGPR=242` / `LDS=35,072 B` / `SCR=0`）将 `2048²` 注意力推至 `19.0 TFLOPS`（较 V2 `1.60×`，`1,756.7–1,759.3 ms`），使 `2048²` 视觉 TTFT `6,637.1 -> 5,604.4 ms`（`-15.6%`，较 OFF `-48.3%`）、`1024²` 降至 `1,323.8 ms`；`16` 线程直取 `::pread` 的 `FastUploadPool`（+ `POSIX_FADV_DONTNEED`）将双机冷启动降至 `59.3–61.7 s`，`48K` 冷预填升至 `1,526.0 tok/s`（行峰值 `1,539.9`）；`49/49` 门禁耗时 `70.6 s`。
- **`b73` 诚实回滚**：面向 `T = 65..512` 的中等长度小瓦片（`16`/`32` 槽）MoE 经实测后 **否决**——同批 ABBA 回退 `+2.1%..+12.3%`，因为 `T = 72..504` 的 MoE 受 LPDDR5X 专家权重带宽约束，将热点专家拆到更多瓦片只会重复读权重；已彻底回滚。
- **`b74`（视觉 UX）**：`256 MiB` SHA-256 跨请求图像嵌入 LRU（键为 `(width, height, pixel_bytes, output_width, kernel_flags)`，单次命中 `1.3–5.2 ms`、`0` 次 GPU 发射）使 `2048²` TTFT `5,395.7 -> 2,907.0 ms`（`-46.1%` / `1.86×`）、`1024²` `1,260.3 -> 962.2 ms`（`-23.7%`）；`EncodeImagesDataParallel` 以锁步 TP2 数据并行 ViT（Rank 0 偶数图、Rank 1 奇数图、零填充分块 `ExchangePartial` + 双 rank LRU）将 `2 × 2048×2048` 从 `10,767.3 -> 8,240.4 ms`（`-23.5%`）、`2 × 1024×1024` `2,217.7 -> 1,894.5 ms`（`-14.6%`）、非对称 `1024² + 512²` `1,437.4 -> 1,391.3 ms`（`-3.2%`）；`kWorkspacePoolMaxPatches` `8192 -> 16384` 每张 `2048²` 图省去 `6×` `hipMalloc`/`hipFree` + 同步 H2D，`FastUploadPool` 每 worker 复用暂存省去约 `7,200` 次每 chunk `2 MiB` `mmap`/`munmap`。
- **`b74` 机箱层、上游 VMM 与缓存 UX**：`MapFixedBuffer()` 在 `hipHostRegister(Mapped)` 前对 `288 MiB` 固定 RDMA 窗口执行 `memset` 预热、`MADV_DONTFORK` 与尽力 `mlock()`（`Locked: 147456 kB × 2`、`VmFlags: lo dc`，在 `1.76 s` / `0.89 s` 内存规整抖动下 GPU 页错误仍为 `0`，稳定空闲功耗 `13.02 W` / `14.09 W`）；上游 `#1363` `PagePool` `workingset_refault_file` 回收刹车、`#1894` 互斥保护且防下溢的 `HostReserve`、`#1938` `RetentionPolicy` 的 `turn_reused` / `frontier_used` 与 6 元组 `PressureOrder`（`sizeof` 仍为 `11,392 B`）。
- **`b74` 诚实回滚**：ViT V3.5（`2× sP` 双缓冲、LDS `47,616 B`、`SCR=0`）实测 `121.3–124.0 ms`，慢于 V3 的 `113.9–115.5 ms`（`6–9%`），予以否决，V3 内核保持逐字节不变；冷启动 `::pread()` 期间启用 `POSIX_FADV_RANDOM` 会关闭异步内核预读重叠，使冷启动回退 `+9 s`（`70.1 s` 对比 `60.7 s`），同样否决。
- **`b75` 当前 HEAD（TTFT + TP2 ViT）**：`Hy4TextRunner::PreviewFirstToken()` 在同步 L1 `Capture()` **之前**直接用 Rank 0 每会话 host logits 发出 token #1（零 RDMA，`hy4.pending() < 0` 守门保证与 `DecodeStepPlanned` / `RunDecodeBatch` 逐位一致），使 `50K` NVMe 磁盘命中 TTFT `3,605.2 -> 329.8 ms`（`10.9×`，`48K code`）、`5,209.3 -> 222.1 ms`（`23.5×`，`48K story`）、`6×52K` 领先项 `8,746.5 -> 430.5 ms`（TTFT `20.3×` / 墙钟 `2.8×`），并带来 RAM 命中 `48K` `124 -> 70 ms`（`-43.5%`，哈希不变）、冷 `8K` `ttft − prefill` `74.1 -> 42.7 ms`（`-42.4%`）、`6×48K` `warm_p50/p95` `0.48/0.48 -> 0.38/0.39 s`（`-20.8%`）与 `conc 6` `ttft_max` `0.16 -> 0.05 s`（`3.2×`）。单张大图现在走 **TP2 并行 ViT**（`patches >= 8192` 时全部 `27` 层 SigLIP 拆分到双 rank、每 rank `8` 头 `FusedAttentionHy4WmmaV3<576>`、`2160 / 2144` 行 `16` 对齐 FFN 保持 100% WMMA、可交换分块 BF16 AllReduce + 融合 BiasResidual、`8` 字节 `SyncTpVitDecision`），冷态 `2048²` `5,514.6 -> 4,769.1 ms`（`-13.5%`，Gate 2 `4,672.8 ms` 即较 `b69` `-56.9%`）、`3072²` `16,933.5 -> 13,351.4 ms`（`-21.2%`），阈值以下零损耗（`1024²` `1,233.9 -> 1,231.9 ms`），锁步 LRU 命中 `2048²` 降至 `2,911.0 ms`，非对称切换（`Rank 0 = OFF / Rank 1 = ON`）`200 OK` 且 `0` 死锁。
- **`b75` 启动与上游测试对齐**：`src/core/hip/component_cache_resources.cpp` 现在为 `--cache-ram-bytes 16G` 预提交 `min(4 GiB, budget / 2)` 的 L1 后备内存（双机 `4.00 GiB`，在 `StartServing()` 前仅 `743 / 730 ms`），而不是原来意外只有 `512 MiB`；真正 `--cache-ram-bytes off` 的纯磁盘模式仍保留 `512 MiB` 暂存。`tests/cache/retention_test.cpp` 对齐上游 `#1938` 全量覆盖（`cache_retention_test` **`43/43 PASS`** + `mem_ledger_test` **PASS**，Linux / `gfx1151`）。
- **`b75` 诚实回滚**：贪心自适应 `Spec-K`（低接受率 `48K story` 上 `K = 6 -> 2`）实测 **`-1.0%`** 变慢（`28.63` 对比 `28.91 tok/s`，因为 `T = 3` 与 `T = 7` 共享同一 `T <= 8` 权重带宽验证地板），且使贪心哈希跨过 verify T-regime 边界，已回滚；运行时 `prepare_prefill` 在 Hy4 `48K` GPU 预填期间并发 `GrowAhead(2 GiB)` 实测 **`-34%` / `+17.0 s`** 变慢（`1,515.6 -> 1,000.0 tok/s`，源于 Strix Halo KFD/VMM UTCL2 shootdown 与队列抢占），同样回滚，仅保留启动期 `4.00 GiB` 预提交。

- **`b76` 当前 HEAD（12 会话融合池、无损 PLD/语料/宽树、ViT INT8 AllReduce、可选 `Q8_0` KV）**：`sessions 6 -> 12`（`kMaxBatchMembers 8 -> 16`、`kMaxBatchSessions` / `kDflyMaxSessions 6 -> 12`、`Hy4DflyMlaMeta` / `Hy4DflySlotMeta 8 -> 12`、`SupportedPlans 2..12`、`max_yield_decode_width = 12`）使 `hy4_dfly_mla_f16` 与 `hy4_dfly_slot_prep_batch` 在全部 12 会话上融合执行（`VSP=0, SSP=0, SCR=0`），`conc 12` 提升至 **`385.9 / 384.6 tok/s`**（单路 `32.2`，`ttft_max=0.09–0.11 s`，**`+66.5%`**），热态共享仓舰队 `12×48K` 达 **`257.1 tok/s`**（`turn_p50=3.6 s`、`itl_p95=109 ms`、`+65.7%`）、`6×48K` 达 **`190.1 tok/s`**（`+22.5%`），`conc 6` 为 `240.5 tok/s`（`+3.8%`）。投机在完全无损前提下新增 15-token PLD 旁路链（`mlen < 8 -> 24`、`k1_extra = 26` 固定 RDMA 包）、经 `SampleVerifier` 的采样单流 PLD、Rank-0 `SharedNgramCorpus`（262,144 token 环形语料、`~4.3 MiB`、零 RDMA、`IngestContinuation` 流入）、`16/6` 宽树，以及 `RunDecodeBatch` 内的 Hybrid Batch PLD（`HasConstraint()` 守门 + 单次 4 字节 `SyncRank0Int`）：冷态 `4K 256` `63.9 -> 77.0 tok/s`（`+20.5%`）、语料预热 `120.1 tok/s`（`2.00×`）、`4K 64` 语料预热 `146.2–149.0 tok/s`（`2.71×–2.76×`）、代码编辑贪心 `83.3 -> 103.0 tok/s`（`+23.6%`）/ 采样 `74.9 -> 103.2 tok/s`（`+37.8%`），输出逐字符一致。视觉改为 `EncodeTp2` 中的 INT8 每 64 组对称分块交换（`1,232 B/patch`，较 BF16 `2,304 B` 省 `-46.5%`，`MaterializeFp32` 保证双 rank 逐位一致），以 2 段 `StartPartial`/`FinishPartial` 重叠流水在末段传输下预取下一层 LN1+QKV，并新增 `FusedAttentionHy4WmmaV4<320>`（`20` wave / `640` 线程，`VGPR=217, SGPR=17, LDS=38,144 B, SCR=0`，`cos=0.9999971`，注意力快 `7.9–8.1%`），使冷态 `2048²` `4,715.0 -> 4,445.8 ms`（端到端 `-5.7%`、编码+RDMA `-15.3%`、较 `v0.4.0` 累计 `-59.0%`）、`3072²` `13,506.6 -> 12,319.3 ms`（`-8.8%`、编码+RDMA `-16.7%`），真实 `2048²` 发票 OCR 100% 精确；另有 40 核零溢出 `hy4_mla_q8kv.hip.cpp` 套件（`Hy4Q8KvRow = 672 B`，`-41.7%`，`hy4_q8kv_test` `HY4_Q8KV_OK`，`cos=0.999986–0.999993`，`40/40` `SCR=0`）与 `512` 行逐位一致 SWA 裁剪，把 50K 检查点再降 `-47.0%`（`999 -> 529.3 MB`）、`512K` 会话槽 `3 -> 5`，50K 恢复 `183 ms`。
- **`b76` 诚实的可选门禁（`HY4_KV_Q8=1`，`layout 6`）**：`c_kv` 上每 32 组对称 `Q8_0` 量化使 `verify-harness-b7.py` 漂移 `3/49`（BMP/GIF 焦橙色 `RGB(200,60,20)` 由 `'Red'` 变为 `'Rust'`；严格 `json_schema` 推理长度 `673 -> 978..1,130` 字符），并在非 SP2 `mixed-bench` 回退 `-20%`（`939` 对比 `1,169 tok/s`），因此生产默认保持 `FP16`（`layout 5`，`49/49 PASS`，零 `64 GiB` L2 失效），`HY4_KV_Q8=1` 仅供超长 `5×512K` 与紧凑磁盘部署选用。

- **`b77`–`b81`（`v0.6.1`–`v0.6.5`，TP2 加固 → 并发 TTFT → 批处理 SP2）**：`b77` 新增 `state_abi` 启动对等握手、3 float `SyncTpVitDecision` 锁步 `use_int8_ar` 投票、非对称 PLD 校验安全、真实草稿接受率遥测（`193.3% -> 100.00%` 上限）与缓冲批内语料；`b78` 修复真实 `2048×2048` Rank 0 -> Rank 1 TCP 死锁（`16 MiB` 套接字缓冲、握手后清除两侧 `SO_RCVTIMEO`/`SO_SNDTIMEO`、半帧失败立即 `Interrupt()`、Rank 1 专用有界读线程）、为 `PrefillBesideDecode` 加视觉提示守卫并修复 `jobs_pending_` 下溢；`b79` 将最多 `12` 条等待提示词合入单次 TP2 `kPrefillBatch`（协议 `kVersion=25`）、预填完备即发首 token、批量校验扩至 `96` 行 + 每会话 EMA 草稿宽度，并修复长上下文 `dfly_tap_rows` 被覆盖的存量缺陷；`b80`–`b81` 把 `use_sp2_pipe` 扩展至 `batch_mode`、纯突发 `StepPrefillBatch` 扩至单条 `2,048` / 总计 `4,096` 行、自动启用并行异步 L1 恢复（`event_leases 64 -> 217`），并交付无损 ZLIB 视觉传输 V2（`35.8×`）+ `<= 4,607` 弹性单块 `2048²` 预填、零溢出 `routed_f16_64` / 无 scratch `routed_f16_wide` MoE、原生 `F16` 头与 `Q5_K`/`Q6_K`/`Q8_0` MoE 回退、双轨配对 `RDMA_DEV=auto`，同时将 Step 28 批内小树默认关闭。
- **`b82` 当前 HEAD（`v0.7.0`）—— 混合负载骑乘、`layout 7`、ViT V5**：`TextMixedDecode::max_tokens` 现在搭 `TpInstruction::BatchMember::token` 随行进控，活跃解码流不再因在飞预填而空转（PLD + DFly2 每骑乘者在 `96` 行校验预算内起草 `1 + k_i` 行，实时上限 `/tmp/hy4-mixed-rider-k` 默认 `5`，`BesideDecodersSlice 512 -> 768`，`prefer_decode_rounds` 自适应），同启 ABBA 下并发预填 **`+14.9%`**（`684–697 -> 782–805 tok/s`）**且** 4 路交互解码 **`+57%..+81%`**（`18.7–25.3 -> 38.5–41.0 tok/s`，单路 `9.6–10.2`），每轮 `~750 ms` 混合遍校验 `16–24` 个骑乘 token。检查点改为无损 FP16 `layout 7`（SWA 行 `4,607 -> 512` 裁剪、全注意力 MLA 行 `100%` FP16 `1,152 B/row`、`-swatrim` `state_abi`）：`4K` **`221.7 -> 88.0 MB`**（`-60.3%`）、`8K` `-47.5%`、`16K` `-30.6%`、`48K` `-14.6%`，并将持久化让出窗口 `2 s -> 15 s`，使 `51.9K` 冷预填 `1,472.3 -> 1,512.6 tok/s`。`FusedAttentionHy4WmmaV5`（8 VGPR 全局 K/V 预取、`seg` 主序 `sVt`、`VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`，对 V4 `0` 比特差异）将 `2048²` 冷态 TTFT 从 `4,205.0 -> 4,074.3 ms`、`3072²` 从 `12,295.8 -> 11,778.0 ms`；融合多会话批量树内核仍为可选（`HY4_STEP28_BATCH_TREE=1`，**默认关闭**），因 `T=30 -> 54` 校验行翻倍在 `C=6` 采样故事上仍落后 Linear `-3.1%..-5.1%`；`allow_pld = !has_grammar` 则阻止 `SharedNgramCorpus` token 拼接到语法约束草稿树。
- **`b83`（`v0.8.0`）—— FP16 AR `96` 行上限、ViT GEMM V2 + 融合 epilogue、采样 Top-4 树**：`kArAttnOut` / `kArLatent` 的 FP16 AllReduce 包上限由 `64 -> 96` 行以匹配 `kMaxVerifyRows = 96`，同时保留 `T = 97..255` 的 FP32 预填尾部（`4K-256` 仍逐位一致），使清语料 ABBA `conc 12` **`253.6 -> 274.2 tok/s`**（**`+8.1%`**）、实机 Gate 3 `conc 12` **`299.3 tok/s`**（单路 `25.2`，`ttft_max=0.64 s`）。`Bf16GemmWmmaHy4V2` 加入寄存器 K 预取与尾块剥离（`LDS=20,480 B`、`VGPR=156/180`、`PRIV=0`），并将 6 个 epilogue 融合进 GEMM（`kBiasGeluBf16`、`kBiasResidualF32`、以宽度 16 蝶形直接写 `1,232` 字节 TP2 INT8 包的 `kInt8Group64`、`kBiasErfGeluBf16`），`rocprofv3` `2048²` GEMM+EPI **`673.70 -> 500.66 ms`**（**`-25.7%`**）、总体 **`2,179.18 -> 1,995.21 ms`**（**`-8.4%`**）且 `0` 比特差异；实机 TP2 `2048²` **`-72.7 ms`**、`3072²` **`-89.4 ms`**（Gate 1 冷态 `3072²` **`11,309.8 ms`** / `831.2 tok/s`）。新增零溢出 `hy4_head_top4` 与 `TIGHT_1.0` 采样树（`max_nodes=5`、`k=3`、`root_gap=1.0`、`branch_gap=1.2`、`min_accept=0.32`，仅用于 `uses_random_sampling() && !constraint`），令 `temp=0.7` **`31.82 -> 32.35 tok/s`**（`+1.7%`）、`temp=0.9` **`30.94 -> 31.24 tok/s`**（`+1.0%`）。两个诚实回退均默认 **OFF**：`HY4_DFLY_Q4K=1`（`code +0.9%`，但 `story -1.7%`、`4K code -3.9%`、`conc 12 -3.1%`，额外 `+434.5 MiB/rank`）与 `HY4_STEP30_NPU_ARENA2=1`（`SHEXP_ONLY` `0.0%..+0.8%`，而 `ROUTED_UP -15.9%`、`WQA -9.8%`、`WQB -6.7%`；关闭可省 `2.53 GiB` 内存与 `~290 ms` 上传，保留 Arena-0 `2,045 MiB` / `88` 算子）。

- **`b85`（Step 31）—— 中 `T` 无损调度悬崖与融合 ViT `kQkvSplitBf16`**：FP16 注意力头 + WMMA `wv_b` 覆盖 `T <= 127`（`conc 12` `T=84` **`+4.0%`**）、融合 iHC `T <= 96`（`+1.4%`）、`dense_f16_kernel` `m3/w3` 三元组 `T <= 96`（`24/24` `PRIV=0`）；`Bf16GemmWmmaHy4V2<kQkvSplitBf16>`（`VGPR=205`、`PRIV=0`、`0` 比特差异）消除 `54` 次 `QkvSplitHy4` 发射（实机 TP2 `2048²` **`-70.8 ms`**，`rocprofv3` GEMM+QKV `-5.4%`）。
- **`b86`（Step 32）—— 零切分遍内检查点与全零溢出 `MlaPrefillFastKernel`**：`kPrefillThrough` / `kBeginInPassCapture` / `kEndInPassCapture` 不切分遍内前缀捕获在 `~1.4K` 降低 TTFT **`-14.7%`**（预填 `+17.1%`：`1,100.8 -> 1,288.6 tok/s`）、在 `~2.94K` 降低 TTFT **`-12.0%`**（`+13.3%`：`1,260.2 -> 1,427.8 tok/s`）；`MlaPrefillFastKernel` 补齐 `heads=16` MLA 与 `kMulti` `heads=32` SWA（`T >= 65`）调度空洞（`42/42` `PRIV=0`，`pf=72` 稀疏 MLA **`-30.7%`**，`conc 12` `T=84` MLA **`-28.0%`** / 每步 `-4.72 ms`）。
- **`b87`（Step 33）—— 采样/约束混合骑乘、磁盘到 RAM 提升与零溢出 indexer/router**：采样与约束解码流可乘 `PrefillBesideDecode[Through]`（混合资格 `0% -> 100%`；采样 `k=0` 活跃解码 **`34.1 -> 36.0 tok/s`** `+5.6%`，`max_itl` **`706 -> 662 ms`** `-6.2%`），热磁盘检查点提升至 L1 RAM（`0.79–1.7 ms`，重复轮 `35–125 ms -> 7.7–11.8 ms`），`T <= 128` 融合 MoE 预处理（`-1.79%`），零溢出 `prune_exact_occ_kernel`（`VGPR 254 -> 189`、`LDS 32 -> 16 KiB`、`69/69` `PRIV=0`）与 33 步长 `router_topk_lds_kernel`（`PRIV 144 -> 0`、`5/5` `PRIV=0`）；`16K` 冷预填峰值 **`1,566.6 tok/s`**。
- **`b88`（Step 34）—— 图文后多模态树 + PLD、ViT 64 行让位、TP2 半词表拼接与队列/L1 出借**：`PostImageTreeSafe`（16 节点树 + 图像掩码 PLD + `rope_delta` 提交池）将 `MM_CODE` **`85.4 -> 90.9 tok/s`**（`+6.4%`、`0` 比特差异）、`MM_TREE` 冷态 **`39.5 -> 43.6 tok/s`**（`+10.4%`）/ 语料预热 **`39.5 -> 70.9 tok/s`**（**`+79.5%`** / `1.79×`）、`MM_BATCH_C4` **`101.1 -> 107.7 tok/s`**（`+6.5%`）；前缀感知 `<= 64` token ViT 切片让位（`FirstUnencodedImageOffsetInSpan`）将 `worst_itl` **`862.1 -> 771.2 ms`**（`-10.5%`）、活跃文本解码 **`41.8 -> 51.7 tok/s`**（`+23.7%`）；零溢出 `hy4_{gather,scatter}_rows_f32` 与 `hy4_stitch_tp2_vocab_f32`（`VGPR 9..20`、`PRIV=0`）实现 `M <= 4` 半词表 `197.2 MB` GEMM + `StartSliced` 拼接与 `M > 4` 单 `394.4 MB` 头 + 固定子集 D2H（`-83%`，`6×` 严格 `json_schema` **`123.1 -> 124.8 tok/s`**，`10G+2JSON 240.6 -> 241.6`）、`OutputHeadBatch`、栈零分配 `CollectLogprobs`（`top_logprobs=20` `49.6 tok/s`）、`--sessions > 8` 队列自动扩容（`max_pending=24`、`max_connections=44`，`36/36` 与 `48/48` 突发 `0` HTTP `503`）以及对等 L1 出借至 **`24.0 GiB/rank`（`+50%`）**（`TpPeerStore::Shed` + `set_shed`）。
- **`b89` 当前 HEAD（`v0.9.0`，Step 35）—— 零页缓存 `O_DIRECT + io_uring` L2 NVMe 与 8 路流水 Rank 1 恢复**：`DirectIoRing`（`IORING_REGISTER_BUFFERS` 将 `READ_FIXED`/`WRITE_FIXED` 指向 `hipHostMallocCoherent` 固定暂存，两步 `O_CREAT|O_EXCL` + `fcntl(F_SETFL, O_DIRECT)` `OpenAtDirect`，SQ/CQ 错误重新同步，`EINTR` 安全 `Truncate`，运行期 `EINVAL` 回退）；Rank 0 尾部零填充 + `ftruncate`（`.bin` `100%` 兼容、零缓存失效），`lcm(576, 4096) = 36,864 B` 行+LBA 对齐（每条 `1 MiB` 通道 `1,032,192 B`），跳过 16 线程 `POSIX_FADV_WILLNEED` 风暴，常驻 `RestoreReaderPool`；Rank 1 单 DMA `[64B Header | Payload]` `.tps` `O_DIRECT + io_uring` + `ftruncate`（`208,670` 条 / `67.38 GB` 仅 `1.85 s`，`discarded=0`），升级为 `8 × 4 MiB` 并行 `DirectIoRing` 预取 + 4 级流水 SDMA `CopyRowsIn`（`noexcept` 回退 + 单流活锁守卫）。冷闪存 ABBA（`--cache-ram-bytes off`，12 槽，`40,960` tok，`0` 常驻页）：`cache_restore_ms` **`749.29 -> 293.48 ms`**（`2.55×`，`-60.8%`，`4.49` 对比 `1.76 GB/s`），页缓存 **`1,250.11 -> 0.00 MiB`**，`0` 比特差异。

### 3. `118 W` 功耗墙 Roofline 与 GPU + XDNA2 NPU 异构单块（`4,096` tok）演进拆解

每处理一个 `4,096`-token 块，单 rank 不可约计算量约 **`58.1 TFLOP`**（`4.59` proj + `7.88` attn + `16.10` out + `29.0` 512 专家 MoE/Dense + `0.50` Engram）。受制于 `118.03 W` 功耗墙下的 `2,181 MHz` 持续频率（`35.73 TFLOP/s` FP16 峰值）与在线反量化 + RDMA/Engram 尾开销，**纯 GPU 现实物理地板约为 `~2,850–2,950 ms/chunk`**；`b56-step7` 先将纯 GPU 单块耗时直降 **40%**（触及纯 GPU 屋脊线 `~97%`），随后 **`v0.4.0`（`b64-step15`）** 通过正交 **50-TOPS XDNA2 NPU 88 算子（`2.00 GiB` Tier-0 权重池）** 异构卸载进一步突破纯 GPU 功耗墙至 **`~2,750–2,810 ms/chunk`（冷态 `1,458.3 tok/s`，混合 `1,109.6 tok/s`）**；**`v0.6.0`（`b76-step26`）** 保持同一 `88` 算子拆分，并在 12 会话融合池、全零溢出（`144` 个 `split_gemv` 变体 `SGPR = 0`）、中等长度 SP2、`320×64` ViT WMMA V4 与 INT8 重叠 AllReduce 上的 `576` 头 TP2 ViT 加持下将持续吞吐推至 **`1,520.9 tok/s`（`16K`）/ `1,514.3 tok/s`（`48K`，历史峰值 `1,526.0 tok/s` 见 `v0.5.1`）**；**`v0.7.0`（`b82-step29`）** 在无损 `layout 7` 检查点（`4K` `-60.3%`）与 `15 s` 持久化让出加持下稳住 `16K` 冷预填 **`1,498.7 tok/s`** / `48K` **`1,515.7 tok/s`**，**`v0.8.0`（`b83-step30`）** 保持完全相同的 `88` 算子 Arena-0 拆分，以 `96` 行 FP16 AR 校验上限（`conc 12` `+8.1%`）与寄存器预取 ViT GEMM V2 + 6 个融合 epilogue（GEMM+EPI `-25.7%`）将 `16K` 冷预填推至 **`1,534.3 tok/s`**，并在实机 `conc 12` 下稳住 **`299.3 tok/s`**（单路 `25.2 tok/s`，`ttft_max=0.64 s`），而 **`v0.9.0`（`b89-step35`）** 保持完全相同的 `88` 算子 Arena-0 拆分，以零溢出中 `T`/indexer/router/ViT 内核、遍内不切分检查点与零页缓存 `O_DIRECT + io_uring` L2 NVMe I/O 稳住 `16K` 冷预填 **`1,533.8 tok/s`**（`b87` 峰值 `1,566.6 tok/s`）并将 `1×4K` 贪心解码推至 **`78.0 tok/s`**：

| 计算阶段（折合 `4,096` tok） | 优化前 `OFF`（`4 × T=1024`） | `b56-step7` 纯 GPU（`T=4096`） | **`v0.4.0` GPU + XDNA2 NPU** | 核心优化手段 |
|---|---:|---:|---:|---|
| `engram` | `222 ms` | `79.7–84.6 ms` | **`~52–60 ms`** | 输入空间 FP16 RS（RDMA 流量降 `10×`）+ 4 层 `engram_kv` 异步 NPU 卸载 |
| `attn.proj` | `588 ms` | `326.8–331.8 ms` | **`326–331 ms`** | SP2 减半 + `absorb_q_128x512` 单 WG 融合 + `-O3 -g0` |
| `attn.core` | `672 ms` | `582.6–597.1 ms` | **`580–595 ms`** | `idx.prep 29ms -> 1.0ms`、2-Half `SwaPrefill128`、32-wave `MlaPrefillFast` |
| `attn.out` | `1,356 ms` | `725.6–730.4 ms` | **`~615–640 ms`** | 84 算子 XDNA2 `attn_gate + wo` 卸载 + 单遍 `wv_b` + 单核 `hc_step_fused` |
| `ffn`（MoE + Dense） | `2,084 ms` | `1,214.2–1,229.5 ms` | **`~1,175–1,200 ms`** | 非对称 `GU160` + 2-WG/WGP `DN160`（`168 VGPR`）+ `<128,128>` GEMM + `q_lat1` 重叠 |
| **每 `4,096` tok 合计** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`~2,750–2,810 ms`** | **突破纯 GPU `118 W` 物理极限（冷预填 `1,458 tok/s` · 混合 `1,110 tok/s`）** |

> [!TIP]
> **在线自适应投机策略与算子工程深度文档**：`v0.6.0` 在单流下自动启用 Top-2 DFly2 树投机（`Q4_K` 草稿头）与挂在同一次 `k = 1` AllReduce 上的 15-token Rank-0 PLD 旁路、`262,144` token 跨会话 `SharedNgramCorpus` 与语法强制前缀草稿；`N >= 2` 多流并发下再叠加 Hybrid Batch PLD，并通过双机确定性整数 EMA 自动调节 `Spec-K`（`4 -> 3 -> 2 -> 0` + `1/16` 恢复探针，对 `uses_random_sampling()` 运行在线 EMA 控制器），且 Rank 0 对每个采样 token 权威验证，使投机保持 100% 无损（`conc 12` **`385.9 tok/s`**、`conc 6` **`240.5 tok/s`**、`6× 采样` **`109.5 tok/s`**、`12×48K` 共享仓 Agent **`257.1 tok/s`** 且 `turn_p50=3.6 s`、`itl_p95=109 ms`）。`PreviewFirstToken()` 另在同步 L1 `Capture()` 之前从 Rank 0 host logits 发布 token #1，使 `50K` NVMe 磁盘命中 TTFT 稳定在 `222–338 ms`（`10.7×–22.4×`）且不牺牲任何一致性。仍支持 `/tmp/hy4-spec-k` 与 `/tmp/hy4-batch-spec-k` 热覆盖。`v0.7.0` 将同一无损承诺延伸至混合负载：活跃解码流以投机骑乘方式搭在在飞预填上（每轮 `~750 ms` 混合遍校验 `16–24` token，`/tmp/hy4-mixed-rider-k` 默认 `5`，`/tmp/hy4-mixed-decode-rounds` 自适应），同时 `layout 7` 将 SWA 检查点行 `4,607 -> 512` 裁剪、`/tmp/hy4-persist-yield-ms` 将持久化让出固定为 `15,000 ms`。`v0.8.0` 再增 `96` 行 FP16 AR 校验上限（`/tmp/hy4-no-step30-ar-f16`，默认开启，`conc 12` `+8.1%`）、`Bf16GemmWmmaHy4V2` ViT GEMM 与融合 epilogue（`/tmp/hy4-no-step30-vit-gemm`）以及 `hy4_head_top4` `TIGHT_1.0` 采样 Top-4 树（`/tmp/hy4-no-step30-sampled-tree`，实时形态旋钮 `/tmp/hy4-sampled-{max-nodes,max-frontier,k,root-gap,branch-gap,min-accept}`）；`HY4_DFLY_Q4K=1` 与 `HY4_STEP30_NPU_ARENA2=1` 因实测净负收益而保持可选。`v0.9.0` 新增零页缓存 `O_DIRECT + io_uring` L2 NVMe 路径（`HY4_NO_STEP35=1` 关闭）、`8 × 4 MiB` 流水 Rank 1 恢复、遍内检查点、图文多模态树（`PostImageTreeSafe`）、ViT 切片让位、半词表 TP2 拼接与对称 `24.0 GiB/rank` L1 出借，均可通过 `HY4_NO_STEP31`..`HY4_NO_STEP35` 及配套 `HY4_NO_STEP3x_*` / `/tmp/hy4-no-step3x-*` 开关逐项回退。`v1.0.0` 新增 `Hy4.1-Flash` + `DFly2.1`、`16 × 1M` 无损 FP16、`C=16` 单遍 `batched-w16`、sub-8K `256`-tok 遍内网格（热轮次 `11.0×`）、近尾 `PersistGrid`、可选 `HY4_KV_Q8=auto`（`-q8kv` 缓存隔离）与线程安全 `Reset`/`Invalidate`，均可通过 `HY4_NO_STEP36`..`HY4_NO_STEP44` 及配套 `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` / `/tmp/hy4-no-step3x-*` 开关逐项回退。`v1.0.1` 将 `16 × 512K` 设为默认无损 FP16 `layout 7` 会话池（`full_context_sessions=2`、`shared_state_bytes=13,771,530,640` / `12.83 GiB`、双机 `VmSwap: 0 kB`），`1M` 通过 `HY4_CONTEXT=1048576` 显式可选，将 `>=256K` 单树隔离扩展至 `StepPrefillBesideDecode`（`512K` 深度解码 `30.9 tok/s`），把 `C=5..8` 的 `verify_budget` 限制在 `T <= 32`（`C8 SLO max_streams=8`），将 `HY4_KV_Q8` 自动 `min_ctx` 抬至 `1048576`，并新增 `HY4_NO_STEP44_STATE_CAP=1` / `HY4_STATE_CAPACITY_GIB`。完整架构演进与算子内核剖析见 [OPTIMIZATION.zh-CN.md](docs/hy4-flash/OPTIMIZATION.zh-CN.md) 与 **[算子优化思路与内核工程全景指南](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)**。

---

## 系统架构与流水线细节

<p align="center">
  <img src="assets/hy4/architecture.svg" alt="双 Strix Halo Hy4-Flash TP2+SP2 系统架构图" width="100%"/>
</p>

### SP2 + XDNA2 NPU 异构计算与无锁 RDMA 通信重叠流水线（每层 `T = 4,096`，中等长度 `T >= 256`）

```mermaid
sequenceDiagram
    autonumber
    participant NPU0 as "Rank 0 XDNA2 NPU (88算子)"
    participant R0 as "Rank 0 GPU [0..2047]"
    participant RDMA as "USB4 RDMA (usb4_rdma0)"
    participant R1 as "Rank 1 GPU [2048..4095]"
    participant NPU1 as "Rank 1 XDNA2 NPU (88算子)"

    Note over R0,R1: SP2 序列切半使全部非头分片算子计算减半（`T >= 256` 采用 16 行均衡切分）；零互斥锁 CQ 完成 + 2ms 自旋轮询；输入空间 Engram FP16 RS 压缩 10x RDMA + 异步 NPU engram_kv
    R0->>R1: 异步发送 q_pack（own_qr_f16 + kv_f16 + idx weights）
    activate RDMA
    Note over R0,R1: GPU 并行计算 wq_b(own) + absorb_q(own) + idx_q_b(own)
    deactivate RDMA

    R0->>R1: 异步发送 q_norm（12 MiB）
    activate RDMA
    Note over R0,R1: GPU 并行计算 wq_b(peer) + absorb_q(peer) + 2-Half SWA / Sparse MLA Core
    deactivate RDMA

    R0->>NPU0: 卸载 attn_gate 与 wo 瓦片（WB Coherent 4线程搬运）
    R1->>NPU1: 与 GPU wv_b 并行异步执行 XDNA2 bfpgemm
    R0-->>R1: wo(peer) FP16 分片交换隐藏在 wo(own) 计算窗口内
    Note over R0,R1: 单核 hy4_hc_step_fused_f16 -> 非对称 GU160 / 2-WG DN160 MoE + q_lat1 重叠
    Note over R0,R1: 采样/约束流量：Rank 0 SampleVerifier 每会话广播 3 个 float（无损），语法强制前缀草稿复用同一次 k = 1 AllReduce
```

<details>
<summary><b>展开查看：零寄存器溢出 <code>gfx1151</code> ELF 审计（全量活跃核 <code>vsp=0, ssp=0</code>）与模型全能力</b></summary>

1. **零溢出 ELF 审计**：对完整链接产物中全部 25 个编译单元的 `gfx1151` 活跃设备核（预填/解码稠密投影、`GU160`/`DN160-2WG`/`small512` 3-WG/WGP MoE、SWA/MLA/寄存器 Indexer、`Q4_K` 草稿头、`9 VGPR` 批量 DFly2 融合与 XDNA2 桥接核）执行 `.hip_fatbin` + `llvm-readelf --notes` 静态审计，**全部保持 `vsp = 0, ssp = 0`** 并通过 `hy4_ops_test`（`HY4_OPS_OK`）。Step 16–26 将同一审计扩展至全部 `144` 个 `split_gemv` 变体（**`0` SGPR spill**）、`prune_thin`（**`VGPR 213 -> 70/74`**），以及 ViT 的 `Bf16GemmWmmaHy4`（`128×128×32`、`VGPR=138`、`LDS=20480 B`）与 `64×64` `exp2f` `FusedAttentionHy4Wmma`（`VGPR=179`、`LDS=28928 B`），再加上 Step-23 的 `256×64` `FusedAttentionHy4WmmaV3`（`VGPR=242`、`SGPR=23`、`LDS=35,072 B`、**`SCR=VSP=SSP=0`**）与 Step-25 的 TP2 ViT 变体 `FusedAttentionHy4WmmaV3<576>`（`VGPR=242`、`LDS=35,072 B`、**`SCR=0, VSP=0, SSP=0`**）及其 `16` 对齐 `Bf16GemmWmmaHy4` FFN 拆分（`SCR=0`）、Step-26 的 `FusedAttentionHy4WmmaV4<320>`（`VGPR=217`、`SGPR=17`、`LDS=38,144 B`、**`SCR=VSP=SSP=0`**）与 40 核 `hy4_mla_q8kv` 套件（`40/40` **`SCR=0`**），共 `65/65` 个 Step 26 核通过审计（全部 `24/24` Hy4 LLM `.hip.cpp` 内核未被改动）；Step 30 又复核了 `Bf16GemmWmmaHy4V2` ViT GEMM（`LDS=20,480 B`、**`VGPR=156/180`**、**`PRIV=0`**）、6 个融合 epilogue 与新增 `hy4_head_top4` 头，均为 **`PRIV=0 / VSP=0 / SSP=0`**（`19/19` 个内核）。完整算子源码速查表见 [OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md#11-核心算子源码全景速查表) 与 [OPTIMIZATION.zh-CN.md](docs/hy4-flash/OPTIMIZATION.zh-CN.md#4-gfx1151-elf-零溢出审计与精度守门记录)。
2. **原生 4 挡推理控制（GGUF `chat_template` 实证）**：Hy4-Flash 原生模板严格支持 `['max', 'high', 'low', 'no_think']` 四挡（默认 `'high'`；模板无原生 `'medium'`，会自动映射至 `'high'`）。兼容 OpenAI `reasoning_effort`（`none/low/high/max`）与 `thinking: {type: enabled|disabled}`，严格拆分 `reasoning_content` 与 `content`。
3. **多协议与全功能接口**：支持 `/v1/chat/completions`、`/v1/responses`、`/v1/completions`、`/v1/messages`、并行 Tool Calling、Strict `json_schema` 约束解码（保留批投机路径，并经语法强制前缀草稿提速 `+5.0%–9.9%`），以及最多单次 8 张图片输入（WMMA 加速的 SigLIP ViT，`--vision-max-pixels 16777216` 支持 4K 分辨率）。

</details>

---

## 快速上手（部署与复现）

### 1. 硬件、系统与 USB4 RDMA 先决条件

1. **双机硬件与双链路互联**：
   - **2× AMD Ryzen AI MAX+ 395**（`gfx1151`，每机 128 GB 统一内存；BIOS 设为 UMA Auto / Linux TTM GTT 放开 `~120+ GiB` GPU 可用内存）。
   - **2 根 40 Gbps USB4/TB4 线缆**（每根协商至 `20.0 Gb/s × 2` lanes 跑满 4 轨写条带化）+ **有线千兆以太网**控制口（`eno1`，`0.3 ms` RTT；切勿走 Wi-Fi）。
   - Ubuntu 24.04（`kernel 6.14+` / `7.0+`）+ **ROCm 7.2+**。

2. **USB4/TB4 RDMA 写条带化驱动栈（`usb4_rdma0`）** — 完整自动化部署见前置仓 **[kaka86mm/gufo-tp2-tb4-rdma](https://github.com/kaka86mm/gufo-tp2-tb4-rdma)**：
   - 必须从 [`neuhaus/donnerkeule`](https://github.com/neuhaus/donnerkeule) `main` 分支（上游 `hellas-ai` 缺乏 `native_write_striping`）拉取源码，并**在每台主机上用各自的内核头文件独立编译** `thunderbolt_ibverbs`。
   - **禁用并拉黑 `thunderbolt_net`**（防止它抢占 USB4 DMA ring），并在两机创建哑网卡 `tbv0` 作为 RoCE GID 载体（如 Rank 0 `10.77.0.1/24`、Rank 1 `10.77.0.2/24`）。
   - 使用以下关键参数加载 `thunderbolt_ibverbs`：
     ```text
     profile=linux_perf bind_services=1 allocate_rings=1 start_rings=1 negotiate_native=1
     enable_tunnels=1 tbnet=prefer_rdma lanes=2 register_verbs=1 roce_netdev=tbv0
     native_write_striping=1 zcopy_min_bytes=0
     ```
     > `zcopy_min_bytes=0` 让 Gufo 启用 pinned host 交换窗口（日志显示 `[tp] rdma exchange windows: host (USB4 write-striping eligible)`），经 4 条 USB4 通道实现 `~2.8–3.0 GB/s` 写入带宽。若 `cat /sys/bus/thunderbolt/devices/*-*/rx_speed` 显示链路卡死或降速，请**物理拔插 USB4 线缆**（软重启不会重置雷电 PHY）。
   - 在两机确认：`ibv_devinfo -d usb4_rdma0` 返回 `state: PORT_ACTIVE (4)` 且 `active_mtu: 4096`。

3. **系统权限、`memlock` 与免密 SSH（两机均需配置）**：
   - 将运行用户加入 `render` 和 `video` 组以读写 `/dev/kfd`、`/dev/dri/renderD*`；在 `/etc/security/limits.conf` 放开锁定内存限制（用于 `512 MiB` `mlock` Engram 缓存及数 GB pinned RDMA 窗口）：
     ```text
     * soft memlock unlimited
     * hard memlock unlimited
     ```
     新开 SSH 会话确认 `ulimit -l` 输出 `unlimited`。
   - 配好 Rank 0 到 Rank 1 的免密 SSH，供 [`ops/check-prereqs.sh`](ops/check-prereqs.sh) 与 [`ops/start-pair.sh`](ops/start-pair.sh) 联动调用。

### 2. 模型文件下载与每机内存账

在两台主机高速 NVMe 上放置完全一致的模型权重（例如双机均放在 `/data/hy4/`）。其中 `dfly2.safetensors` 对应 [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) 仓库中的 **`model-00148-of-00148.safetensors`**（`1,691,383,434` 字节，`sha256: 9e65e4e7...`）：

```bash
# 在 Rank 0 与 Rank 1 上分别执行（示例目录 /data/hy4）：
hf download AngelSlim/Hy4-flash-GGUF \
  Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  Hy4-flash-Q4_K_M-00002-of-00002.gguf \
  --local-dir /data/hy4/Q4_K_M

hf download AngelSlim/Hy4-flash-GGUF \
  mmproj-Hy4-flash-bf16.gguf \
  --local-dir /data/hy4

hf download tencent/Hy4-flash \
  model-00148-of-00148.safetensors \
  --local-dir /data/hy4
mv /data/hy4/model-00148-of-00148.safetensors /data/hy4/dfly2.safetensors
```

| 文件 | 大小 | 作用 | 下载源 |
|---|---:|---|---|
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | `92.0 GB` | 主干权重 + MTP 头 | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | `63.4 GB` | `F8_E4M3` Engram 查表（NVMe mmap） | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `mmproj-Hy4-flash-bf16.gguf` | `1.0 GB` | SigLIP ViT + 2×2 Merge 视觉模型 | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `dfly2.safetensors` | `1.7 GB` | 5 层块扩散草稿模型（原名 `model-00148-of-00148.safetensors`） | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) |

**每台主机占用明细（`16 × 512K` 会话池）**：
- **显存（GTT）**：`7.67 GiB` 共享权重 + `45.05 GiB` MoE 专家分片 + `0.97 GiB` SigLIP + `0.50 GiB` `mlock` Engram 环缓 + `~0.14 GiB` TP2 DFly2 分片 ≈ **`54 GiB` 静态** + **`12.83 GiB`** 共享状态/KV 池（`shared_state_bytes=13,771,530,640`，`full_context_sessions=2`，较 `4×512K` 释放 `~16.2 GiB/rank`，较 `16×1M` 的 `30.57 GB` 降 `-54.9%`，双机 `VmSwap: 0 kB`），再保留 **`16 GiB`** 给 L1 RAM 前缀快照。
- **NVMe 查表分片**：每台按全局行区间映射 `330,003,208` 行（`29.5 GiB`），通过异步 `pread` 流式读取，不占用常驻内存。

### 3. 编译工具链与双机编译

需准备 Ubuntu 24.04 系统开发包、**ROCm 7.2+**、AMD **`xrt`**（`/opt/xrt`）及通过 `rustup` 安装的 **Rust `1.88.0+`**（`Cargo.toml` 使用 Rust `edition = "2024"`，Ubuntu 默认 `rustc 1.75` 会报版本过低；目录内置 `rust-toolchain.toml` 会由 `rustup` 自动切到 `1.88.0`，或直接使用 `nix develop`）：

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config git \
  libibverbs-dev rdma-core ibverbs-utils \
  libicu-dev libcurl4-openssl-dev libssl-dev \
  libpng-dev libjpeg-dev libwebp-dev libopus-dev zlib1g-dev uuid-dev
# 另需 ROCm 7.2+ 开发包（hip, hipblas, hipblaslt, rocblas, hipcub, rocprim, rocwmma）及 AMD xrt (/opt/xrt)
```

```bash
git clone https://github.com/kaka86mm/gufo-tp2-hy4-flash.git
cd gufo-tp2-hy4-flash

cmake -S . -B build-hy4-serve -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DENGINE_ENABLE_HIP=ON \
  -DBUILD_TESTING=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGUFO_ENABLE_TP2_RDMA=ON \
  -DGUFO_HY4_HIP=ON \
  -DGUFO_EXTENSIONS=hy4_flash \
  -DGUFO_NPU_XRT_STRICT=OFF

cmake --build build-hy4-serve --target gufo -j 8
```

*（注：`CMakeLists.txt` 已支持自动探测 `/opt/xrt` 与 `lib/x86_64-linux-gnu/libxrt_coreutil.so`；若装在其他路径可手动传 `-DGUFO_XRT_INCLUDE_DIR=... -DGUFO_XRT_COREUTIL_LIBRARY=...`。系统环境一致时可在两机分别编译，也可在 Rank 0 编译后直接 `scp build-hy4-serve/gufo` 到 Rank 1，若发行版库 SONAME 如 `libicu` 不同，可通过 `ops/env.sh` 中的 `HY4_LD_LIBRARY_PATH_R1` 指定共享库目录。）*

### 4. 启动前自检与一键拉起 TP2+SP2 集群

> [!IMPORTANT]
> `--cache-disk` 必须是**真实目录**（不能是软链接）。并确保 Rank 0 到 Rank 1 配好免密 SSH 供 [`ops/check-prereqs.sh`](ops/check-prereqs.sh) 与 [`ops/start-pair.sh`](ops/start-pair.sh) 联动执行。

```bash
cp ops/env.example.sh ops/env.sh
# 修改 ops/env.sh 中的有线口 IP、二进制路径、模型与缓存路径（同步到 Rank 1）：
#   HY4_TP_HOST=<rank0有线IP>   HY4_PEER=<rank1有线IP>

./ops/check-prereqs.sh   # 联检双机 RDMA 状态、memlock、有线路由、权重与二进制 SHA-256 一致性
./ops/start-pair.sh      # 看到 "pair up" 后即在 http://127.0.0.1:8080/v1 就绪
```

状态检查与优雅退出（确保触发 L2 磁盘检查点清单落盘）：
```bash
./ops/hy4-tp2.sh status 0
./ops/hy4-tp2.sh stop 0 && ssh "$HY4_PEER" "$PWD/ops/hy4-tp2.sh stop 1"
```

### 5. 功能门禁与一键复现压测

`hy4bench.py` / `mixed-bench.py` / `agent-bench.py` / `baseline.py` 仅依赖 Python 3.10+ 标准库；`verify-harness.py` 第二阶段图像回归依赖 `Pillow`（`pip install Pillow` 或 `sudo apt install python3-pil`）；`check_vit_parity.py` 依赖 `gguf numpy torch`。

```bash
# 1. 49 项 API 与多模态视觉回归门禁（预期：0 failures）
HY4_THINK=off python3 benchmarks/verify-harness.py

# 2. 贪心解码零误差哈希校验（预期：sha256=6f6094b2c58153a6）
HY4_THINK=off HY4_CACHE_PROMPT=off python3 benchmarks/hy4bench.py text 4096 11 64 code

# 3. 16K/48K/128K 冷预填、混合预填穿插解码与 6x48K Coding Agent 压测
HY4_THINK=off python3 benchmarks/mixed-bench.py parallel 4 128 16000
HY4_THINK=off python3 benchmarks/agent-bench.py turns 48000 3 300 6 --shared --long
HY4_THINK=off python3 benchmarks/agent-bench.py turns 128000 1 128 1 --fresh
```

> [!TIP]
> **Clean-Clone 从零编译与双机复现实测（`2026-12-06`）**：直接从 GitHub 干净克隆并完全按本节命令编译（`GCC 13.3.0`、`ROCm 7.2.4 / Clang 22.0.0`、`Rustup 1.88+`、自动识别 `/opt/xrt`、`244/244` Ninja 目标一次通过，二进制 `sha256: c467880d074bb382...`），双机 `./ops/check-prereqs.sh` 一次通过（`PORT_ACTIVE`、`MTU 4096`、`native_write_striping=Y`、`zcopy_min_bytes=0`、`0.118 ms` 有线 RTT），`./ops/start-pair.sh` 顺利输出 `pair up`，并实测复现贪心 `sha256=6f6094b2c58153a6`、`verify-harness.py` **`49/49 PASS`（`124.3 s`）** 与 `16K` 冷预填 `1,337.7 tok/s`。

### 6. 接入 LiteLLM 网关示例

```yaml
model_list:
  - model_name: hy4-flash
    litellm_params:
      model: openai/hy4-flash
      api_base: http://<rank0有线IP>:8080/v1
      api_key: none
      request_timeout: 3600
      stream_timeout: 3600
    model_info:
      max_input_tokens: 524288
      max_output_tokens: 65536
      supports_vision: true
      supports_function_calling: true
      supports_reasoning: true

  - model_name: hy4-flash-max
    litellm_params:
      model: openai/hy4-flash
      api_base: http://<rank0有线IP>:8080/v1
      api_key: none
      reasoning_effort: max
      request_timeout: 3600
      stream_timeout: 3600
```

---

## 运行期免重启开关与仓库结构

<details>
<summary><b>展开查看：<code>/tmp/hy4-*</code> 运行期热开关表与目录说明</b></summary>

服务运行期间无需重启，可直接创建对应开关文件实时切换或采样：

| 开关文件 | 作用 |
|---|---|
| **`/tmp/hy4-no-step44`**（`HY4_NO_STEP44=1`） | 一键关闭 Step 44 全部路径（零拷贝 `BorrowRowsView`、sub-8K `256`-tok 遍内网格、`C=16` 单遍 `batched-w16`、深度隔离、短尾 SP2、`HY4_KV_Q8=auto`、`Reset`/`Invalidate` 线程安全及 Step 44.1 状态容量/树隔离/校验预算修复；子开关 `HY4_NO_STEP44_*` / `/tmp/hy4-no-step44-*`） |
| **`/tmp/hy4-no-step43`**（`HY4_NO_STEP43=1`） | 一键关闭 Step 43 全部路径（字节对齐 token 自愈 `SessionByteIndex` PLD、非对称 `C=2..12` `k_s` 批调度、RDMA `spin=511/inline=256`、融合 Indexer top-k 重映射；子开关 `HY4_NO_STEP43_*`） |
| **`/tmp/hy4-no-step42`**（`HY4_NO_STEP42=1`） | 一键关闭 Step 42 全部路径（抗抖动 FP32 `T <= 16` 校验 AR、会话槽隔离、`shared_corpus_` 默认隔离关闭、`mode=3` `5+2` 双分支 Y 树 PLD + 软冷却、`N7_F3` 贪心 DFly2.1 树；子开关 `HY4_NO_STEP42_*`） |
| **`/tmp/hy4-no-step41`**（`HY4_NO_STEP41=1`） | 一键关闭 Step 41 全部路径（`2-bit s^2/27` 抖动输出头筛选、XOR 交错 F16 MLA LDS、`InstantiateGraph` fence、缓存尾裁剪 / `returns_memory` / `grid_reach`；子开关 `HY4_NO_STEP41_*`）；Track 41A RDMA IRQ/BlockingSync 保持可选关闭（`HY4_STEP41_IRQ_AFFINITY=1`、`HY4_STEP41_BLOCKING_SYNC=1`、`HY4_STEP41_DEVICE_SEND_WINDOWS=1`） |
| **`/tmp/hy4-no-step40`**（`HY4_NO_STEP40=1`） | 一键关闭 Step 40 全部路径（原生 `1M` 上下文、零 `userptr` `2 MiB` VMM `state_pages` L1 池、`>512K` `PrefillBesideDecode` lookahead 修复；子开关 `HY4_NO_STEP40_*`、`HY4_STEP40_BOOT_RESERVE_GIB` 默认 `16`） |
| **`/tmp/hy4-no-step39`**（`HY4_NO_STEP39=1`） | 一键关闭 Step 39 全部路径（默认开启的惰性 64 探针溢出 `SessionSam`、`2 × 32,768` token 双缓冲在线后缀自动机；子开关 `HY4_NO_STEP39_SAM=1`、急切换 `HY4_STEP39_SAM_EAGER=1`）；仅 Rank-0 可选实验 `HY4_STEP39_LOCAL_DFLY=1`、`HY4_STEP39_LOCAL_SLOTS_ONLY=1`、`HY4_STEP39_MOE_PRUNE=1`、`HY4_STEP39_SAM_GRAFT=1` 保持关闭 |
| **`/tmp/hy4-no-step38`**（`HY4_NO_STEP38=1`） | 一键关闭 Step 38 全部路径（`DflyDraftBatch` `B1/B2/B3` `hipGraph`、自动缩放 mlocked Engram RAM 缓存、默认开启 DFly2.1 Q8 LC 镜像；子开关 `HY4_NO_STEP38_ENGRAM_CACHE=1`、`HY4_NO_STEP38_BATCH_GRAPH=1`、`HY4_NO_STEP38_LC_Q8=1` / `HY4_DFLY21_LC_Q8=0`） |
| **`/tmp/hy4-no-step37`**（`HY4_NO_STEP37=1`） | 一键关闭 Step 37 全部路径（`Hy4.1-Flash` + `DFly2.1` 草稿器；`HY4_VARIANT=hy4` 回退到 `Hy4-flash` + `DFly2`；`HY4_NO_STEP37_CAUSAL=1` / `/tmp/hy4-no-step37-causal` 回退因果 block-8 MLA） |
| **`/tmp/hy4-no-step36`**（`HY4_NO_STEP36=1`） | 一键关闭 Step 36 全部路径（零 DFly2 PLD 预旁路 `19` float TP2 包 + 可选 DFly2 `hipGraph` 重放 `96` 项缓存；子开关 `HY4_NO_STEP36_*`） |
| `HY4_ENGRAM_CACHE_MB` | Step 38 Engram 热行 mlocked RAM 缓存大小覆盖（自动：`>= 96 GiB` 主机 `6,672 MiB` / `67.1M` 行，`>= 64 GiB` 为 `3,336 MiB`，其余 `512 MiB`） |
| `HY4_KV_Q8=auto\|1` / `HY4_KV_Q8_AUTO_MIN_CTX=1048576` | 可选 Q8_0 MLA KV（`layout 6`、`672 B/row`、MLA KV `-41.7%`）：`auto` 在上下文 `>= HY4_KV_Q8_AUTO_MIN_CTX`（`1048576`，因此默认 `512K` 保持无损 FP16 `layout 7`，仅可选 `1M` 自动启用 Q8）时启用，`1` 强制启用，未设/`0` 保持无损 FP16 `layout 7`；`ops/hy4-tp2.sh` 自动给缓存目录追加 `-q8kv`，避免两种布局混用 |
| `HY4_VARIANT=hy4.1\|hy4` / `HY4_SESSIONS` / `HY4_CONTEXT` | 默认 `hy4.1` 以 `16 × 512K` 运行 `Hy4.1-Flash + DFly2.1`（`--served-model-name hy4-flash --served-model-name hy4.1-flash`）；`HY4_CONTEXT=1048576` 可显式选择 `1M`（可配 `HY4_KV_Q8=auto`）；旧版 `HY4_VARIANT=hy4` 保持 `Hy4-flash + DFly2` 的 `12 × 512K` |
| `HY4_STATE_CAPACITY_GIB` | 可选 Step 44.1 共享状态容量覆盖（GiB）；默认 `Step44StateCapEnabled()` 在 `StateCapacityBytes()` 中预留 `16 GiB` L1 缓存/Rank 1 余量并保持 `full_context_sessions=2`（`shared_state_bytes=13,771,530,640` / `12.83 GiB`，双机 `VmSwap: 0 kB`） |
| `HY4_NO_STEP44_STATE_CAP=1` | 仅关闭 Step 44.1 `Step44StateCapEnabled()` 在 `StateCapacityBytes()` 中的 `16 GiB` 余量预留（`/tmp/hy4-no-step44-state-cap` 哨兵）；实时 A/B 回退开关 |
| **`/tmp/hy4-no-step35`**（`HY4_NO_STEP35=1`） | 一键关闭 Step 35 全部路径（零页缓存 `O_DIRECT + io_uring` `DirectIoRing` L2 NVMe I/O + 8 路流水 Rank 1 恢复；子开关 `HY4_NO_STEP35_*` / `/tmp/hy4-no-step35-*`） |
| **`/tmp/hy4-no-step34`**（`HY4_NO_STEP34=1`） | 一键关闭 Step 34 全部路径（图文后多模态树 + PLD、ViT `<= 64` 行切片让位、半词表 TP2 拼接 + 子集校验 logits、队列自动扩容与对称 L1 出借；子开关 `HY4_NO_STEP34_*`，如 `HY4_NO_STEP34_L1_LEND=1`） |
| **`/tmp/hy4-no-step33`**（`HY4_NO_STEP33=1`） | 一键关闭 Step 33 全部路径（采样/约束混合骑乘、磁盘到 RAM 提升、融合 MoE 预处理、零溢出 indexer/router 内核；子开关 `HY4_NO_STEP33_*`） |
| **`/tmp/hy4-no-step32`**（`HY4_NO_STEP32=1`） | 一键关闭 Step 32 全部路径（遍内不切分前缀检查点与 `MlaPrefillFastKernel` 空洞补齐；子开关 `HY4_NO_STEP32_*`） |
| **`/tmp/hy4-no-step31`**（`HY4_NO_STEP31=1`） | 一键关闭 Step 31 全部路径（中 `T` 无损调度悬崖与融合 ViT `kQkvSplitBf16`；子开关 `HY4_NO_STEP31_*`） |
| **`/tmp/hy4-no-step30`** | 一键关闭 Step 30 全部路径（FP16 AR `96` 行校验上限 + `Bf16GemmWmmaHy4V2` + 6 个融合 ViT epilogue + `hy4_head_top4` 采样 Top-4 树） |
| `/tmp/hy4-no-step30-ar-f16` | 仅回退 FP16 `96` 行 AllReduce 校验上限（回到 `64` 行，丢失 `conc 12` 的 `+8.1%`） |
| `/tmp/hy4-no-step30-sampled-tree` | 仅回退 `hy4_head_top4` + `TIGHT_1.0` 采样 Top-4 树（回到 `N = 16` 宽 DFly2 树） |
| `/tmp/hy4-no-step30-vit-gemm` | 仅回退 `Bf16GemmWmmaHy4V2` 与 6 个融合 ViT epilogue（GEMM+EPI `-25.7%`） |
| `/tmp/hy4-sampled-max-nodes` / `-max-frontier` / `-k` | 实时调整采样树形态（`max_nodes=5`、`max_frontier`、`k=3`） |
| `/tmp/hy4-sampled-root-gap` / `-branch-gap` / `-min-accept` | 实时调整采样树剪枝阈值（`1.0` / `1.2` / `0.32`） |
| `HY4_DFLY_Q4K=1`（可选，默认关闭） | Step 30 轨道 1B `Q4_K` DFly2 草稿器主干（`code +0.9%`，但 `story -1.7%`、`4K code -3.9%`、`conc 12 -3.1%`，额外 `+434.5 MiB/rank` 显存） |
| `HY4_STEP30_NPU_ARENA2=1`（可选，默认关闭） | Step 30 轨道 3 XDNA2 NPU Arena-2（`207` 算子 / `1,296 MiB`；`SHEXP_ONLY` `0.0%..+0.8%`，而 `ROUTED_UP -15.9%`、`WQA -9.8%`、`WQB -6.7%`；关闭可省 `2.53 GiB` 内存与 `~290 ms` 上传） |
| `/tmp/hy4-no-step29` | 一键关闭 Step 29 全部路径（混合负载投机骑乘 + 自适应公平 + 无损 `layout 7` SWA 检查点裁剪 + `15 s` 持久化让出 + `FusedAttentionHy4WmmaV5`） |
| `/tmp/hy4-no-step29-mixed-spec` | 仅回退在飞预填旁的批量 PLD + DFly2 骑乘起草（解码流重新等待混合遍） |
| `/tmp/hy4-no-step29-mixed-sched` | 仅回退自适应 `prefer_decode_rounds` 公平策略（`step_ms >= 350 ms ? 2 : 1`） |
| `/tmp/hy4-no-step29-swa-trim` | 仅回退无损 `512` 行 SWA 检查点裁剪（恢复 `layout 5` 未裁剪检查点） |
| `/tmp/hy4-no-step29-persist` | 仅回退持久化让出窗口（`15 s -> 2 s`） |
| `/tmp/hy4-no-step29-fused-tree` | 仅回退融合多会话批量树内核（可选 `HY4_STEP28_BATCH_TREE=1` 路径，默认关闭） |
| `/tmp/hy4-no-step29-vit-v5` | 仅将 `FusedAttentionHy4WmmaV5` 回退至 V4 视觉注意力 |
| `/tmp/hy4-mixed-rider-k` | 实时调整混合负载骑乘者草稿上限（默认 `5`） |
| `/tmp/hy4-mixed-decode-rounds` | 实时覆盖 `prefer_decode_rounds`（不写/写 `0` 即自适应） |
| `/tmp/hy4-persist-yield-ms` | 实时覆盖检查点持久化让出窗口（默认 `15,000 ms`） |
| `/tmp/hy4-no-step26` | 一键关闭 Step 26 全部路径（12 会话融合池 + 15-token PLD / 语料 / 宽树 / Hybrid Batch PLD + ViT INT8 AllReduce / WMMA V4 + 可选 Q8 KV） |
| `/tmp/hy4-no-step26-pld` | 仅回退 15-token PLD 旁路链（回到 `8` token 上限） |
| `/tmp/hy4-no-step26-corpus` | 仅关闭 Rank-0 跨会话 `SharedNgramCorpus`（262,144 token 环形语料） |
| `/tmp/hy4-no-step26-widetree` | 仅回退宽树默认值（`max_tree_nodes 16 -> 12`、`max_frontier 6 -> 4`） |
| `/tmp/hy4-no-step26-batch-pld` | 仅关闭 `RunDecodeBatch` 内的 Hybrid Batch PLD |
| `/tmp/hy4-no-step26-vitar` | 仅回退 ViT INT8 每 64 组对称重叠 TP2 AllReduce（回到 BF16 分块） |
| `/tmp/hy4-no-step26-vitv4` | 仅把 `FusedAttentionHy4WmmaV4<320>` 回退至 `256×64` V3 注意力 |
| `/tmp/hy4-no-step26-kvq8` | 等同于不设 `HY4_KV_Q8`：强制无损 FP16（现为 `layout 7`，含 `512` 行 SWA 裁剪）MLA KV 与检查点身份 |
| `/tmp/hy4-no-step25` | 一键关闭 Step 25 全部路径（零阻塞首 token + `4 GiB` 启动预提交 + 单图 TP2 并行 ViT） |
| `/tmp/hy4-no-step25-preview` | 仅回退 `Hy4TextRunner::PreviewFirstToken()`（token #1 重新等待同步 L1 `Capture()`） |
| `/tmp/hy4-no-step25-bootres` | 仅将启动期后备预提交从 `4.00 GiB` 回退到 `512 MiB` |
| `/tmp/hy4-no-step25-tpvit` | 仅关闭单图高分辨率 TP2 并行 ViT（`patches >= 8192` 回到单 rank ViT） |
| `/tmp/hy4-vit-tp-min-patches` | 实时覆盖 TP2 并行 ViT 的 patch 阈值（默认 `8192`） |
| `/tmp/hy4-spec-k` / `/tmp/hy4-batch-spec-k` | 实时调整单流 / 批投机草稿深度（写 `0` 可关闭投机） |
| `/tmp/hy4-no-step24` | 一键关闭 Step 24 全部路径（图像嵌入 LRU + 多图 TP2 数据并行 ViT + 16K 工作区池 + 每 worker 暂存） |
| `/tmp/hy4-no-step24-vitcache` | 仅回退 `256 MiB` 跨请求图像嵌入 LRU |
| `/tmp/hy4-no-step24-imgdp` | 仅回退 `EncodeImagesDataParallel`（锁步多图 TP2 数据并行 ViT） |
| `/tmp/hy4-no-step24-vitpool` | 仅回退 `16,384` patch 视觉工作区池（回到 `8192` patch） |
| `/tmp/hy4-no-step23` | 一键关闭 Step 23 全部路径（ViT WMMA V3 + 16 线程 `::pread` 加载器） |
| `/tmp/hy4-no-step23-vitv3` | 仅把 `FusedAttentionHy4WmmaV3`（`256×64`）回退至 `v0.5.0` 的 `64×64` V2 注意力 |
| `/tmp/hy4-no-step23-pread` | 仅回退 16 线程直取 `::pread` 上传器（回到 `94.6–98.3 s` 启动路径） |
| `/tmp/hy4-no-step22-vit` | 整个 ViT 实时回退至 ROCm `hipblasGemmEx` 标量路径（关闭全部 WMMA）做 A/B |
| `/tmp/hy4-no-step22-vitgemm` | 仅关闭 `Bf16GemmWmmaHy4` GEMM（保留 `64×64` 融合 WMMA 注意力） |
| `/tmp/hy4-no-step22-sp2mid` / `/tmp/hy4-sp2-min-t` | 关闭中等长度 SP2（`T >= 256`）或实时覆盖其最小行阈值 |
| `/tmp/hy4-no-step22-bggrow` | 关闭异步 backing 预分配（回退 `prepare_prefill` 同步路径） |
| `/tmp/hy4-no-step22-fastload` | 关闭 `FastUploadPool` 快并行冷启动（回退 `339.6 s` 路径） |
| `/tmp/hy4-no-step21-rdma` | 回退无锁 RDMA CQ 完成 + `2 ms` 自旋轮询（`verbs.cpp`） |
| `/tmp/hy4-no-step20-sdma` | 关闭与解码并行的硬件 SDMA `restore_beside_decode` |
| `/tmp/hy4-no-step18` | 关闭无损采样/批投机（回退串行非投机路径） |
| `/tmp/hy4-no-step15` / `/tmp/hy4-no-step14` | 同进程实时回退 Step 15（PLD/混合 NPU/窄 K）或 Step 14（`Q4_K` 头/自适应 `Spec-K`）做 A/B 对照 |
| `/tmp/hy4-prefill-slice` | 实时调整预填切片宽度（如 `1024` 对比 `4096`） |
| `/tmp/hy4-no-step7` | 同进程实时回退 Step 7 内核与 `T=1024` 切片做 A/B 对照 |
| `/tmp/hy4-no-step6` / `/tmp/hy4-no-step6-policy` | 实时回退 Step 6 草稿核或置信度截断阈值 |
| `/tmp/hy4-no-mixed` / `/tmp/hy4-mixed-debug` | 关闭或打印混合预填-解码调度明细 |
| `/tmp/hy4-prefill-timing` / `/tmp/hy4-batch-timing` / `/tmp/hy4-ar-profile` | 开启逐块、逐轮或 RDMA 等待耗时剖析 |

```text
.
├── README.md                              # 英文首页、v1.0.1 实测榜单与快速开始
├── README.zh-CN.md                        # 中文首页
├── assets/hy4/                            # SVG 主视觉横幅、性能对比图与架构拓扑图
├── ops/
│   ├── check-prereqs.sh                   # 启动前联检（RDMA、memlock、有线路由、哈希与权重）
│   ├── env.example.sh                     # 集群环境变量模板（复制为 ops/env.sh）
│   ├── hy4-tp2.sh                         # 单节点 start / stop / status 启动器
│   ├── hy4-watchdog.sh                    # 生产看门狗：/ready + Rank-1 有线存活探测，维护暂停
│   ├── start-pair.sh                      # 双机协同拉起脚本
│   └── npu-designs/bfpgemm/               # 预编译 XDNA2 NPU bfpgemm.xclbin 与调度运行时
├── benchmarks/
│   ├── verify-harness.py                  # 49 项接口与视觉回归验证套件
│   ├── hy4bench.py                        # Prefill / Decode / 并发 / Needle / 贪心哈希客户端
│   ├── mixed-bench.py                     # 并发解码穿插长预填混合负载压测套件
│   ├── agent-bench.py                     # 多轮共享前缀 Coding Agent 模拟压测
│   ├── baseline.py                        # 标准化五项对比基线脚手架
│   └── check_vit_parity.py                # SigLIP ViT 数值对齐验证器（numpy/torch）
├── docs/
│   ├── hy4-flash/OPTIMIZATION.md          # Step 1–25 异构架构、TTFT、视觉 UX 与投机解码演进全记录（英文）
│   ├── hy4-flash/OPTIMIZATION.zh-CN.md    # Step 1–25 异构预填、投机解码、视觉 UX 与缓存隔离演进全记录（中文）
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md       # ROCm/HIP + XDNA2 算子工程全景指南（英文）
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md # 算子优化思路与内核工程全景指南（中文）
│   ├── models/hy4-flash.md                # 模型说明与最新 v0.5.3 (b75-step25) 数据页
│   ├── models/hy4-flash/PORTING.md        # 早期模型几何、张量清点与移植日志
│   └── UPSTREAM-GUFO.md                   # 上游 Gufo 原始 README
└── src/models/hy4_flash/                  # Hy4-Flash 模型实现、TP2+SP2+XDNA2 流水线与 ROCm/HIP 核函数
```

</details>

---

## 致谢与许可

- **上游引擎**：基于开源 AMD Strix Halo 推理引擎 **[Gufo](https://github.com/gufo-org/gufo)**（MIT）。
- **RDMA 底座与姊妹仓库**：[`kaka86mm/gufo-tp2-tb4-rdma`](https://github.com/kaka86mm/gufo-tp2-tb4-rdma)、[`kaka86mm/gufo-tp2-mimo26`](https://github.com/kaka86mm/gufo-tp2-mimo26)、[`kaka86mm/gufo-mimo26`](https://github.com/kaka86mm/gufo-mimo26)。
- **模型权重**：腾讯混元 [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) 与量化 GGUF [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF)。

本仓库中的引擎源码、ROCm/HIP 算子、部署与压测脚本遵循 **[MIT License](LICENSE)**；Hy4-Flash 模型权重本身受腾讯原始模型许可约束。
