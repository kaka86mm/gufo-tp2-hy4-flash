<p align="center">
  <img src="assets/hy4/hero-banner.svg" alt="gufo-tp2-hy4-flash — 双 Strix Halo 上的 Hy4-Flash TP2+SP2 推理引擎" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases/tag/v1.0.2"><img alt="Version" src="https://img.shields.io/badge/版本-v1.0.2%20%C2%B7%20b103--step45-10b981?style=flat-square&amp;labelColor=0f172a"/></a>
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/gufo-tp2-hy4-flash?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/硬件-2%C3%97%20Ryzen%20AI%20Max%2B%20395%20(256GB)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-7.2.4%20%7C%20gfx1151-fbbf24?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Interconnect" src="https://img.shields.io/badge/互联-USB4%2FTB4%20RDMA-22d3ee?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Context" src="https://img.shields.io/badge/上下文-16%20%C3%97%20512K%20tokens-6366f1?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Verification" src="https://img.shields.io/badge/门禁-lcdb--v1.3%20PASS%20%7C%20bit--exact-34d399?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
基于两台 <b>AMD Strix Halo</b>（<code>gfx1151</code> GPU + 50-TOPS <code>XDNA2</code> NPU）与 USB4/TB4 RDMA 的 <b>Tencent Hy4.1-Flash + DFly2.1</b> 生产级 <b>TP2 + SP2</b> 异构推理引擎与全栈内核仓库。基于 <a href="https://github.com/gufo-org/gufo">Gufo</a>（MIT），默认以 <code>--served-model-name hy4.1-flash</code> 运行 <code>16 × 512K</code> 无损 FP16 会话池，双机 <code>VmSwap: 0 kB</code>、<code>C8 SLO 8/8</code>、<code>860</code> 个零溢出内核。<b>v1.0.2</b> 新增 Step 45 快车道调度、弹性尾吸收与智能前缀缓存（<code>Hard-20</code> TTFT <code>297 -> 99 ms</code>，<code>3.0×</code>）。
</p>

---

## 核心特性与工程亮点

- **`v1.0.2`（`b103-step45`）调度与智能前缀缓存**：零内核/权重改动；短请求真 SJF + 弹性尾吸收（`769..960` tok 穿插活跃解码流，热态 ABBA `852.6` vs `1,152.4 ms`，TTFT `1.35×` 更快），`system+tools` 自动捕获（`2.9×` 更快），显式 `cache_control` 校验（非法请求 `HTTP 400`），`Hard-20` Think OFF `20/20`（平均 TTFT `99.2 ms`，`3.0×`）/ Think ON `18/20`（`58.4 ms`，`4.2×`），`C8 SLO 8/8`，`Distinct C16 158.1 agg`，`KL 0.00018`（剔除一条外部重叠轨迹），`0 Swap`。
- **`v1.0.1`（`b102-step44-512k`）默认 `16 × 512K` 无损 FP16**：`--served-model-name hy4.1-flash`，`full_context_sessions=2`，共享状态 `12.83 GiB`，`VmSwap: 0 kB`，`C8 SLO 8/8`（`120.4 / 127.0 agg`），`512K` 热缓存 `2.188 s / 99.8%`，深度解码 `30.9 tok/s`，`lcdb-v1.3` PASS。
- **`1M` 显式可选**：Step 44.1 预留 `16 GiB` 余量并钳制为 `max(22 GiB, 2 * session_bytes)`；`HY4_CONTEXT=1048576` 在内存充足主机上支持 `16 × 1M` FP16（`>= 31.92 GiB` 状态上限），紧张主机可配 `HY4_KV_Q8=auto`（`-q8kv`、`layout 6`）/ `HY4_SESSIONS=1` / `HY4_NO_STEP44_STATE_CAP=1`。
- **GPU + XDNA2 NPU + USB4 RDMA 异构**：88 算子 `2.00 GiB` XDNA2 NPU 卸载、TP2+SP2 重叠、输入空间 Engram Reduce-Scatter 与无锁 `usb4_rdma0`；`860` 个零溢出内核（`PRIV=0`）、原生四挡推理与 OpenAI/Anthropic 接口。
- **100% 无损投机与视觉**：15-token PLD、跨会话后缀语料、`DFly2.1` 草稿器与语法强制前缀草稿；`256 MiB` 图像嵌入 LRU、锁步多图 DP ViT 与单图高分辨率 TP2 并行 ViT。
- **零页缓存 L2 NVMe 缓存**：`O_DIRECT + io_uring` 恢复（`2.55×`、页缓存 `0.0 MiB`）、无损 FP16 `layout 7` 检查点（`4K` `-60.3%`）、`16 GiB/rank` L1 RAM 检查点与 `64 GiB/rank` L2 NVMe。
- **双机合起来才装得下**：`156.79 GiB` `Q4_K_M` 权重（`92.0 GB` 主干 + `63.4 GB` Engram）加 `1.7 GB` `DFly2.1`、`1.0 GB` SigLIP 与会话状态；两台 `128 GB` Strix Halo 提供 `256 GB` 统一内存。

**版本历史（`v0.4.0..v1.0.2`）**：完整发布说明见 [CHANGELOG.md](CHANGELOG.md)，屋脊线与消融细节见 [docs/hy4-flash/OPTIMIZATION.zh-CN.md](docs/hy4-flash/OPTIMIZATION.zh-CN.md)。

| 版本 | 构建 | 亮点 |
|---|---|---|
| **`v1.0.2`** | `b103-step45` | 快车道调度 + 弹性尾吸收（TTFT `1.35×`）、智能前缀缓存（`system+tools` 自动捕获 `2.9×`）、`cache_control` 校验、`Hard-20` OFF `20/20`（平均 TTFT `99.2 ms`，`3.0×`）/ ON `18/20`（`58.4 ms`，`4.2×`）、`C8 SLO 8/8`、`0 Swap`；Track 45C 已回退。 |
| `v1.0.1` | `b102-step44-512k` | 默认 `16 × 512K` 无损 FP16、`VmSwap: 0 kB`、`C8 SLO 8/8`、`512K` 热缓存 `2.188 s`、深度解码 `30.9 tok/s`；可选 `1M` 与 Step 44.1 余量预留。 |
| `v1.0.0` | `b101-step44` | `Hy4.1-Flash + DFly2.1`、`16 × 1M` FP16、`C=16` `batched-w16`、sub-8K `256`-tok 网格（热轮次 `11.0×`）、`860` 零溢出内核、可选 `HY4_KV_Q8=auto`。 |
| `v0.9.0` | `b89-step35` | 零页缓存 `O_DIRECT + io_uring` L2 NVMe 恢复（`2.55×`）、图文多模态树 + PLD（`+79.5%`）、遍内检查点（`+17.1%`）、`100%` 零溢出。 |
| `v0.8.1` | `b84-step30-fixes` | Step 30 边界加固：树 scratch 所有权、采样 root-gap TP2 同步、分支 min-accept 与 Arena-2 默认值。 |
| `v0.8.0` | `b83-step30` | `96` 行 FP16 AR 校验上限（`conc 12` `+8.1%`）、`Bf16GemmWmmaHy4V2` + 6 个融合 epilogue（`-25.7%`）、采样 Top-4 树。 |
| `v0.7.0` | `b82-step29` | 混合负载投机骑乘（预填 `+14.9%` / 4 路解码 `+57%..+81%`）、无损 `layout 7` 检查点裁剪（`-60.3%`）、ViT 注意力 V5。 |
| `v0.6.5` | `b81-step28-fixes` | 批处理 SP2、4K 多请求预填合批、并行异步 RAM 恢复、弹性单块 `2048²` 视觉。 |
| `v0.6.4` | `b80-step28` | `batch_mode` SP2 重叠、纯突发 `2,048` tok/req 预填、ZLIB V2 视觉传输与零溢出路由 MoE。 |
| `v0.6.3` | `b79-step27-conc-ttft` | 并发 TTFT `-58.5%..-75.7%`、多请求预填合批、`96` 行自适应校验。 |
| `v0.6.2` | `b78-step26-tp2-2048fix` | 修复 `2048×2048` Rank 0 到 Rank 1 TCP 死锁与 `jobs_pending_` 下溢。 |
| `v0.6.1` | `b77-step26-hardening` | `state_abi` 握手、锁步 `use_int8_ar` 投票、非对称 PLD 校验安全与真实接受率遥测。 |
| `v0.6.0` | `b76-step26` | 12 会话融合池、15-token PLD、跨会话后缀语料、宽树投机与 ViT INT8 AllReduce。 |
| `v0.5.3` | `b75-step25-ttft-tpvit` | 零阻塞首 token、单图 TP2 并行 ViT、`4 GiB` 启动预提交。 |
| `v0.5.2` | `b74-step24-ux-vmm-vit` | `256 MiB` 嵌入 LRU、锁步多图 TP2 数据并行 ViT、`16,384`-patch 工作区池。 |
| `v0.5.1` | `b73-step23-ttft2` | `256×64` ViT WMMA V3、16 线程直取 `::pread` 加载器、`61.7 s` 冷启动。 |
| `v0.5.0` | `b72-step22-ttft` | ViT 全 WMMA、中等长度 SP2（`T >= 256`）、异步 backing 增长与精确 `MADV_WILLNEED`。 |
| `v0.4.0` | `b64-step15-lossless` | 88 算子 XDNA2 NPU 卸载（`16K` 冷预填 `1,458.3 tok/s`）、混合预填与 `64 KiB` L1 缓存块。 |

---

## 实测性能总览（`v1.0.2` · `b103-step45`）

<p align="center">
  <img src="assets/hy4/bench-zh.svg" alt="Hy4-Flash TP2+SP2+XDNA2 中英文对照实测性能面板" width="100%"/>
</p>

> [!NOTE]
> **测试平台与统一口径**：两台 AMD Ryzen AI MAX+ 395（每机 `40 CU / gfx1151` + `RyzenAI-npu5` XDNA2 NPU，128 GB 统一内存，Ubuntu + ROCm 7.2.4 + XRT），双机经 2 根 **USB4/TB4 RDMA**（`usb4_rdma0`，4 轨写条带化约 `2.8–3.0 GB/s`）及有线千兆控制面（`0.3 ms` RTT）互联。
> 权重：`Hy4.1-Flash` `Q4_K_M`（**100% 零改动**）+ `DFly2.1` 草稿器，`--sessions 16 --context 524288`（默认 `16 × 512K` 无损 FP16 `layout 7`，`full_context_sessions=2`、`shared_state_bytes=13,771,530,640` / `12.83 GiB`、双机 `VmSwap: 0 kB`；`1M` 通过 `HY4_CONTEXT=1048576` 可选），`HY4_THINK=off`，`--cache-ram-bytes 17179869184`（`16 GiB/rank` L1 RAM 基线，Step 34 对称出借最高至 `24.0 GiB/rank` / `+50%`）+ 每机 `64 GiB` L2 NVMe 缓存（Step 35 零页缓存 `O_DIRECT + io_uring` I/O；纯磁盘 L2 ABBA 使用 `--cache-ram-bytes off`）。
> `HY4_KV_Q8` 未开启（生产默认无损 FP16 `layout 7` KV：`512` 行 SWA 裁剪 + 全注意力 MLA 行 `1,152 B/row`，`-swatrim` `state_abi`），且**不开启任何 `/tmp/hy4-no-*` 开关**，全部耗时均为客户端直连 `http://127.0.0.1:8080/v1` 实测墙钟时间；所有 A/B 对比均为同一次开机内的 ABBA 配对。`v1.0.0` / `v1.0.1` 列中的 `—` 表示该行未在该版本上按完全相同的口径复测（完整 `v1.0.2` `lcdb-v1.3` 与 Step 45 快照及 `v1.0.1` 对比见 §1b；更早快照见 [CHANGELOG.md](CHANGELOG.md)）。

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

### 1b. `v1.0.2` `lcdb-v1.3`（`b103-step45`）与 Step 45 快照

在 `Hy4.1-Flash` + `DFly2.1` 上默认无损 FP16 `layout 7`、**`16 × 512K`**（`--sessions 16 --context 524288`，`--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`，seed `20261221`，生产 `:8080`，`0` fairness warnings / leaks / violations，`full_context_sessions=2`、`shared_state_bytes=13,771,530,640` / `12.83 GiB`，**双机 `VmSwap: 0 kB`**）。`HY4_CONTEXT=1048576` 仍为显式可选 `1M` 覆盖（可配 `HY4_KV_Q8=auto`）。下表 `lcdb-v1.3` 各行均来自同一评测套件（除非另注）；`—` 表示该快照未复测的小节。Step 45 无任何内核或权重改动（`860` 个零溢出内核不变），Track 45C 经 ABBA 证伪后已回退。

| 小节 | 指标 / 负载 | `b97` / 基线 | `b100` | `v1.0.1`（`b102-step44-512k`） | **`v1.0.2`（`b103-step45`）** | 说明 |
|---|---|---:|---:|---:|---:|---|
| `C1` Think OFF | 单流解码 | `40.61 tok/s` | `42.59 tok/s` | `41.39 tok/s` 中位（`33.27–51.27`、E2E `40.74`、`TPOT 24.16 ms`、`TTFT 224.46 ms`、`ITL p50/p95/p99 0.03 / 69.30 / 75.71 ms`） | **`40.85 tok/s`** 中位（`34.67–50.98`、E2E `40.24`、`TPOT 24.49 ms`、`TTFT 222.84 ms`、`ITL p50/p95/p99 0.03 / 67.96 / 73.80 ms`） | `v1.0.2`：`prose 35.86`、`code 43.82`、`json 48.40`、`chinese 38.98` |
| `C1` Think ON | 单流解码 | `45.68 tok/s` | `41.81 tok/s` | `41.17 tok/s` 中位（`TTFT 212.41 ms`、`ITL p99 75.35 ms`） | **`42.04 tok/s`** 中位（`TTFT 216.44 ms`、`TTFAT 24,542.9 ms`、`ITL p99 75.14 ms`） | `v1.0.2` 略优于 `v1.0.1` |
| `Concurrency` Distinct `C16` | 16 路并发独立流 | — | `123.5 agg · 0.0 ovl · 20,549 ms TTFT p95` | `154.6 agg · 169.6 ovl · 10.4 med · TTFT p95 1,636 ms` | **`158.08 agg · 172.21 ovl · 10.86 med · TTFT p95 1,262 ms`** | `v1.0.2`：`C8 115.54 agg · 129.37 ovl · 16.34 med`（`p10 15.49`、`SLO max_streams=8`）；`C1 41.20`、`C4 79.17`（`ovl 85.78`） |
| `Concurrency` Shared `C16` | 16 路共享前缀并发流 | — | `127.2 agg · 0.0 ovl · 19,899 ms TTFT p95` | `167.6 agg · 179.6 ovl · 11.0 med · TTFT p95 1,064 ms` | **`163.58 agg · 173.56 ovl · 10.57 med · TTFT p95 832 ms`**（平均命中 `99.57%`） | `v1.0.2`：`C8 124.18 agg · 134.25 ovl · 16.81 med · 712 ms`（`SLO max_streams=8`）、`C1 39.04`、`C4 80.19`（`ovl 87.01`） |
| `Cold Prefill` 4K..1M | 冷预填（`tok/s`） | — | — | `4K 923.8`、`8K 989.2`、`16K 1,115.9`、`32K 702.9`（瞬时回落）、`64K 1,358.9`、`128K 1,412.1`、`256K 1,313.1`、`512K 1,283.9`；`1M = SKIPPED_MAX_CTX` | `4K 1,072.1`、`8K 936.6`、`16K 1,184.8`、**`32K 1,278.6`**、`64K 1,375.3`、`128K 1,012.0`、`256K 998.8`、**`512K 1,277.3`**；`1M = SKIPPED_MAX_CTX` | `v1.0.2` `32K` 修复 `b102` 瞬时 `702.9`；`128K`/`256K` 与外部流量重叠（`batched-w2` / 外部负载） |
| `Warm Cache` 4K..1M | 热缓存命中 / 延迟 | — | `4K 2.8744 s / 0.0%`；`256K 80.4953 s / 73.1%`；`512K 440.7867 s / 0.0%` | `4K 0.315 s / 96.9%`、`8K 0.437 s / 97.2%`、`16K 0.172 s / 99.8%`、`32K 0.317 s / 99.7%`、`64K 0.517 s / 99.7%`、`128K 0.671 s / 99.8%`、`256K 0.844 s / 99.9%`、`512K 2.188 s / 99.8%`；`1M = SKIPPED_MAX_CTX` | `4K 0.324 s / 96.9%`、`8K 0.483 s / 97.2%`、`16K 0.187 s / 99.8%`、`32K 0.330 s / 99.7%`、`64K 0.523 s / 99.7%`、`128K 1.046 s / 99.8%`、`256K 0.979 s / 99.9%`、**`512K 2.492 s / 99.8%`**；`1M = SKIPPED_MAX_CTX` | `v1.0.2` `128K`（`batched-w2`）与 `256K` 热缓存采样与外部流量重叠 |
| `Depth Decode` | 各深度解码 | — | `256K 11.2 tok/s` | `4K 32.7`、`8K 32.6`、`16K 33.6`、`32K 36.0`、`64K 32.1`、`128K 32.1`、`256K 33.6`、`512K 30.9 tok/s`；`1M = SKIPPED_MAX_CTX` | `4K 33.1`、`8K 33.1`、`16K 33.4`、`32K 30.2`、`64K 36.5`、`256K 31.4`、**`512K 29.9 tok/s`**；`1M = SKIPPED_MAX_CTX` | `v1.0.2`：`256K` 在外部流量重叠下测得 |
| `Agent 6-turn` | 6 轮共享仓 Agent | — | `avg hit 80.4%` | `avg hit 85.31%`、`avg TTFT 2,990.8 ms` | `avg hit 85.31%`、`avg TTFT 2,993.4 ms` | `v1.0.2`：`16K+5×3K` |
| `Hard-20` | 20 道高难题 | — | — | Think OFF **`20/20 (100%)`**；Think ON **`17/20 (85%)`**（`h17, h19, h20`） | Think OFF **`20/20 (100%)`**、**平均 TTFT `99.2 ms`**（较 `b102` `297.0 ms` `3.0×` 更快）、中位 `68.08 tok/s`；Think ON **`18/20 (90%)`**（`h17, h19`；`h20 PASS`）、**平均 TTFT `58.4 ms`**（较 `b102` `244.5 ms` `4.2×` 更快）、中位 `55.09 tok/s` | `v1.0.2` 将 `h20` 翻转为 PASS，TTFT 分别缩短 `3.0×` / `4.2×` |
| `RULER 16K..256K` | 5 个深度 | — | — | `75.0%`（各深度 NIAH `4/4`） | `75.0%` 全部 5 个深度（`4/4` NIAH、`q2_hit 98.4%..99.9%`） | `v1.0.2`：`agg_count` 保持 `False`（与 `b100`/`b101`/`b102` 相同） |
| `Structured` | JSON / Tool / Refusal / 4K 退化 | — | — | `100.0%` 全部 4 类；`4K long_degen` `0` 退化 | `100.0%` 全部 4 类；`4K long_degen` **`0/3`** 退化（`line_rep=1`） | — |
| `Logprobs KL` | `1,430` tok 对比 `b97` | — | — | **`KL vs b100 = 0.00025 nats`**（`First-tok 0.00000`、`Top-1 99.94%`） | **`Top-1 100.00%`**、`First-tok KL 0.000015`、`mean_kl 0.000955`（`1,767` 前缀；剔除被外部 `batched-w4` 重叠的 `long16k_03`：`1,666` 匹配 **`0.000181`**）、`mean_nll 0.1015`、`PPL 1.107` | `v1.0.2` 参考 `b102` |
| `Vision` | 6 项多模态套件 | — | — | **`6/6 (100%)`**、`med_ttft 509.4 ms` | **`6/6 (100%)`**、`med_ttft 578 ms`、`med_decode 55.85 tok/s`、`corrupt_400=True`、`text_iso=True` | — |

#### `HY4_KV_Q8` 可选权衡（`layout 6`）

| 配置 | KV 布局 / 大小 | 对比 `b100` 质量 | `Hard-20` | `RULER` | `Structured` | 4K 退化 | 决策 |
|---|---|---:|---:|---:|---:|---:|---|
| `HY4_KV_Q8=1`（可选） | `layout 6`、`672 B/row`、MLA KV `-41.7%` | `KL=0.00222` / `Top-1=99.51%` | OFF `18/20 (90.0%)` / ON `18/20 (90.0%)` | `75.0%` | `100.0%` | `0/3` | 保持**可选**；`HY4_KV_Q8=auto` 在 `>= 1M` 时启用（`HY4_KV_Q8_AUTO_MIN_CTX=1048576`），默认 `512K` 保持无损 FP16 `layout 7`；`ops/hy4-tp2.sh` 自动给缓存目录追加 `-q8kv`，避免 `layout 6`/`layout 7` 共用检查点 |
| 未设 / `0`（默认） | 无损 FP16 `layout 7` | 生产基线 | Think OFF `20/20` | `75.0%` | `100.0%` | `0/3` | `16 × 512K` 生产默认（每 rank `12.83 GiB` 共享状态，双机 `VmSwap: 0 kB`） |

> **参考记录（`4x-DGX-Spark-lossless`）**：4× GB10 Pure-FP8 / 200G CX-7 参考机实测 `C1 103.35 tok/s`、`C16 distinct 308.1 tok/s`（`350 ms`）、`1M` 冷预填 `16,643.8 tok/s`（`59.98 s`）；仅作规模参照，并非同口径 `Q4_K_M` 双 APU 对比。

#### Steps 36–45 落地内容（除另注外均默认开启且无损）

- **Step 36（`b90`/`b91`）**：零 DFly2 PLD 预旁路（`19` 个 float 的 TP2 包、环境对称自 PLD 门控、`O(1)` 最新优先查找）+ 可选 DFly2 `hipGraph` 重放（`96` 项缓存、缓冲区失效、原子 ready 标志）。
- **Step 37（`b92`/`b93`）**：`Hy4.1-Flash` + `DFly2.1` 草稿器（`tools/convert_dfly2_1.py`）：因果 block-8 MLA（`attn_causal`）、`fuse012`、低秩 128 Q8/BF16 `logit_correction` + `scale_and_conf`（3200 维）、紧凑批 `base_logits`。
- **Step 38（`b94`）**：`DflyDraftBatch` `B1/B2/B3` `hipGraph`（`512` 项缓存）、自动缩放的 mlocked Engram RAM 缓存（`>= 96 GiB` 主机 `6,672 MiB` / `67.1M` 行，`HY4_ENGRAM_CACHE_MB` 覆盖）、默认开启 DFly2.1 Q8 LC 镜像。
- **Step 39（`b95`）**：默认开启的惰性 64 探针溢出 `SessionSam`（`2 × 32,768 = 65,536` token 双缓冲在线后缀自动机、`5,735` 次 oracle 校验、活跃约 `8.7 MiB` / 空闲 `0 B`、审计日志提速 `+19.75%`）；仅 Rank-0 的 DFly / MoE-prune / SAM-graft 保持可选关闭。
- **Step 40（`b97`）**：原生 `1M`（`1,048,576`）上下文 + 零 `userptr` 可出借 `2 MiB` VMM `state_pages` L1 池（`long_term_pinned_bytes=0`）+ `>512K` `PrefillBesideDecode` lookahead 修复。
- **Step 41（`b98`）**：`2-bit s^2/27` 抖动输出头筛选（`56.0 MiB` sketch）、XOR 交错 F16 MLA LDS（8K 预填 `+1.43%`）、`InstantiateGraph` fence 修复、缓存尾部裁剪 / `returns_memory` / `grid_reach`；Track 41A RDMA IRQ/BlockingSync 经 `-9.0%` 证伪后保持可选关闭。
- **Step 42（`b99`）**：抗抖动 FP32 `T <= 16` 校验 AR 对齐、会话槽隔离、`shared_corpus_` 默认隔离关闭、`mode=3` `5+2` 双分支 Y 树 PLD + 软冷却、标定后的 `N7_F3` 贪心 DFly2.1 树。
- **Step 43（`b100`）**：字节对齐 token 自愈 `SessionByteIndex` PLD（`byte_pld.hpp`）、非对称 `C=2..12` `k_s` 批调度、RDMA `spin=511/inline=256`、融合 Indexer top-k 重映射；`AllReduceHostSpan`（`0.00%` 中性）与 `>3`-tok GEMV 保持可选关闭。
- **Step 36（`b90`/`b91`）**：零 DFly2 PLD 预旁路（`19` 个 float 的 TP2 包、环境对称自 PLD 门控、`O(1)` 最新优先查找）+ 可选 DFly2 `hipGraph` 重放（`96` 项缓存、缓冲区失效、原子 ready 标志）。
- **Step 37（`b92`/`b93`）**：`Hy4.1-Flash` + `DFly2.1` 草稿器（`tools/convert_dfly2_1.py`）：因果 block-8 MLA（`attn_causal`）、`fuse012`、低秩 128 Q8/BF16 `logit_correction` + `scale_and_conf`（3200 维）、紧凑批 `base_logits`。
- **Step 38（`b94`）**：`DflyDraftBatch` `B1/B2/B3` `hipGraph`（`512` 项缓存）、自动缩放的 mlocked Engram RAM 缓存（`>= 96 GiB` 主机 `6,672 MiB` / `67.1M` 行，`HY4_ENGRAM_CACHE_MB` 覆盖）、默认开启 DFly2.1 Q8 LC 镜像。
- **Step 39（`b95`）**：默认开启的惰性 64 探针溢出 `SessionSam`（`2 × 32,768 = 65,536` token 双缓冲在线后缀自动机、`5,735` 次 oracle 校验、活跃约 `8.7 MiB` / 空闲 `0 B`、审计日志提速 `+19.75%`）；仅 Rank-0 的 DFly / MoE-prune / SAM-graft 保持可选关闭。
- **Step 40（`b97`）**：原生 `1M`（`1,048,576`）上下文 + 零 `userptr` 可出借 `2 MiB` VMM `state_pages` L1 池（`long_term_pinned_bytes=0`）+ `>512K` `PrefillBesideDecode` lookahead 修复。
- **Step 41（`b98`）**：`2-bit s^2/27` 抖动输出头筛选（`56.0 MiB` sketch）、XOR 交错 F16 MLA LDS（8K 预填 `+1.43%`）、`InstantiateGraph` fence 修复、缓存尾部裁剪 / `returns_memory` / `grid_reach`；Track 41A RDMA IRQ/BlockingSync 经 `-9.0%` 证伪后保持可选关闭。
- **Step 42（`b99`）**：抗抖动 FP32 `T <= 16` 校验 AR 对齐、会话槽隔离、`shared_corpus_` 默认隔离关闭、`mode=3` `5+2` 双分支 Y 树 PLD + 软冷却、标定后的 `N7_F3` 贪心 DFly2.1 树。
- **Step 43（`b100`）**：字节对齐 token 自愈 `SessionByteIndex` PLD（`byte_pld.hpp`）、非对称 `C=2..12` `k_s` 批调度、RDMA `spin=511/inline=256`、融合 Indexer top-k 重映射；`AllReduceHostSpan`（`0.00%` 中性）与 `>3`-tok GEMV 保持可选关闭。
- **Step 44（`b101`）**：零拷贝 `BorrowRowsView` + `512 MiB` 不出借底线 + 空闲长槽回收 + 近尾 `PersistGrid`（`378K` 请求以 `30 ms` 分块共享落盘 `376,832`/`5.91 GB` 与 `378,180`/`5.94 GB`，`0` 次 `capture_refused`）、`C=16` 单遍 `batched-w16`（`16×1M`、`860` 内核 `PRIV=0`），以及 `Reset`/`Invalidate` 线程安全修复（移除 `current_` 覆盖、`reset_stream_`、`shared_corpus_mu_`、`STRESS_OK 11/11`、`0` 错误）。
- **Step 44（`b101`）续**：sub-8K `256`-tok 遍内网格（`pt=5975` 热轮次 `0.0% / 4.612 s -> 98.5% / 0.420 s`，**`11.0×`** 更快）、`>=128K/256K` 深度隔离（`1×378K` + `4×685` 合批 `32.8–35.2 t/s`，`9.86–10.21 s` 对比 `37–58 s`）、`T=160..287` 短尾 SP2（`-30.1 ms` / `-6.1%` TTFT），以及可选 `HY4_KV_Q8=auto`（`>=512K`、`-41.7%` MLA KV）与 `-q8kv` 隔离。
- **Step 44.1（`b102-step44-512k`，`v1.0.1`）**：`16 × 512K` 默认池 + `Step44StateCapEnabled()`（`StateCapacityBytes()` 预留 `16 GiB` L1 缓存/Rank 1 余量，保持 `full_context_sessions=2` 而非 `4`，双机 `VmSwap: 0 kB`），并将 `>=256K` 单树隔离扩展至 `StepPrefillBesideDecode`（`512K` 深度解码 `2.5 -> 30.9 tok/s`，`12.4×`；实机 `338K + 4×short` 混合负载保持 `plan=serial-fallback`、`batch_width=1`、`70.7 tok/s`）。
- **Step 44.1 续**：`C=5..8` 的 `verify_budget` 限制在 `T <= 32`（`ema >= 460` 行上限提升仅限 `C <= 4`；Distinct Cold `C8` `102.3 -> 120.4 agg`、`16.7 med`、`TTFT p95 765 ms`、`SLO max_streams 4 -> 8`），以及 `Step44AutoKvQ8Enabled` 默认 `min_ctx` 由 `524288 -> 1048576`（`512K` 保持无损 FP16 `layout 7`；可选 `HY4_CONTEXT=1048576` 仍支持 `HY4_KV_Q8=auto` -> `-q8kv`）。
- **Step 45（`b103-step45`，`v1.0.2`，零内核/权重改动）**：45A 快车道调度 + 小磁盘跳过（短请求真 SJF、弹性尾吸收 `769..960` tok -> `852.6` vs `1,152.4 ms`、`kMultiPrefillMaxRequests=16` + `PrefillBatch` 上限 `12 -> 16`、`<=128`-tok 解码轮旁路配 `>=256K` 保护、`WarmDisk` 跳过 `<=64 MiB`）；45B 智能前缀缓存（`system+tools` 自动捕获 `2.9×`、`cache_control` 校验返回 `HTTP 400`、`kSharedBranchMinTokens 192 -> 128`、长前缀 `PersistGrid`/`kContinuation` 修复、ViT 图像前缀跳过）；Track 45C（NPU `min_op_rows=256`、`T=65..255` 合并 MoE、`T=128..159` 短 SP2）经 ABBA 证伪后回退。

**回退开关**：`HY4_NO_STEP36`..`HY4_NO_STEP45` 加 `HY4_NO_STEP44_STATE_CAP=1` 与 `HY4_NO_STEP45_SCHED=1` / `HY4_NO_STEP45_CACHE=1`（及配套 `HY4_NO_STEP3x_*` / `HY4_NO_STEP44_*` / `HY4_NO_STEP45_*` 子开关与 `/tmp/hy4-no-step36`..`/tmp/hy4-no-step45*` 哨兵）；`HY4_STATE_CAPACITY_GIB`、`HY4_CONTEXT=1048576` 以及可选实验 `HY4_KV_Q8=auto|1`、`HY4_KV_Q8_AUTO_MIN_CTX=1048576`、`HY4_ENGRAM_CACHE_MB`、`HY4_STEP39_*`、`HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1`、`HY4_STEP43_DFLY=1`、`HY4_STEP43_HOST_AR=1`、`HY4_STEP43_HOST_AR_SLOTS=1`、`HY4_STEP30_NPU_ARENA2=1`、`HY4_DFLY_Q4K=1`、`HY4_STEP28_BATCH_TREE=1` 均需显式开启。

### 3. `118 W` 功耗墙 Roofline 与 GPU + XDNA2 NPU 异构单块（`4,096` tok）演进拆解

每处理一个 `4,096`-token 块，单 rank 不可约计算量约 **`58.1 TFLOP`**（`4.59` proj + `7.88` attn + `16.10` out + `29.0` 512 专家 MoE/Dense + `0.50` Engram）。受制于 `118.03 W` 功耗墙下的 `2,181 MHz` 持续频率（`35.73 TFLOP/s` FP16 峰值）与在线反量化 + RDMA/Engram 尾开销，**纯 GPU 现实物理地板约为 `~2,850–2,950 ms/chunk`**；`b56-step7` 先将纯 GPU 单块耗时直降 **40%**（触及纯 GPU 屋脊线 `~97%`）。
**`v0.4.0`（`b64-step15`）** 通过正交 **50-TOPS XDNA2 NPU 88 算子（`2.00 GiB` Tier-0 权重池）** 异构卸载进一步突破纯 GPU 功耗墙至 **`~2,750–2,810 ms/chunk`（冷态 `1,458.3 tok/s`，混合 `1,109.6 tok/s`）**；`v0.9.0` 保持同一 `88` 算子 Arena-0 拆分，以零溢出内核、遍内不切分检查点与零页缓存 `O_DIRECT + io_uring` L2 NVMe I/O 稳住 `16K` 冷预填 **`1,533.8 tok/s`**（`b87` 峰值 `1,566.6 tok/s`）并将 `1×4K` 贪心解码推至 **`78.0 tok/s`**。

| 计算阶段（折合 `4,096` tok） | 优化前 `OFF`（`4 × T=1024`） | `b56-step7` 纯 GPU（`T=4096`） | **`v0.4.0` GPU + XDNA2 NPU** | 核心优化手段 |
|---|---:|---:|---:|---|
| `engram` | `222 ms` | `79.7–84.6 ms` | **`~52–60 ms`** | 输入空间 FP16 RS（RDMA 流量降 `10×`）+ 4 层 `engram_kv` 异步 NPU 卸载 |
| `attn.proj` | `588 ms` | `326.8–331.8 ms` | **`326–331 ms`** | SP2 减半 + `absorb_q_128x512` 单 WG 融合 + `-O3 -g0` |
| `attn.core` | `672 ms` | `582.6–597.1 ms` | **`580–595 ms`** | `idx.prep 29ms -> 1.0ms`、2-Half `SwaPrefill128`、32-wave `MlaPrefillFast` |
| `attn.out` | `1,356 ms` | `725.6–730.4 ms` | **`~615–640 ms`** | 84 算子 XDNA2 `attn_gate + wo` 卸载 + 单遍 `wv_b` + 单核 `hc_step_fused` |
| `ffn`（MoE + Dense） | `2,084 ms` | `1,214.2–1,229.5 ms` | **`~1,175–1,200 ms`** | 非对称 `GU160` + 2-WG/WGP `DN160`（`168 VGPR`）+ `<128,128>` GEMM + `q_lat1` 重叠 |
| **每 `4,096` tok 合计** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`~2,750–2,810 ms`** | **突破纯 GPU `118 W` 物理极限（冷预填 `1,458 tok/s` · 混合 `1,110 tok/s`）** |

> [!TIP]
> **在线自适应投机策略与算子工程深度文档**：单流请求自动启用 Top-2 DFly2 树投机、挂在同一次 `k = 1` AllReduce 上的 15-token Rank-0 PLD 旁路、`262,144` token 跨会话 `SharedNgramCorpus` 与语法强制前缀草稿；`N >= 2` 多流并发再叠加 Hybrid Batch PLD，并按双机确定性整数 EMA 调节 `Spec-K`（`4 -> 3 -> 2 -> 0` + `1/16` 恢复探针，对采样流量运行在线 EMA 控制器）。
> Rank 0 对每个采样 token 权威验证，使投机保持 100% 无损；`PreviewFirstToken()` 在同步 L1 `Capture()` 之前从 Rank 0 host logits 发布 token #1。`v1.0.2` 保持 `16 × 512K` 默认无损 FP16 `layout 7` 会话池（`full_context_sessions=2`、`12.83 GiB`、双机 `VmSwap: 0 kB`），`1M` 通过 `HY4_CONTEXT=1048576` 显式可选（可配 `HY4_KV_Q8=auto`），并新增 Step 45 快车道调度与智能前缀缓存及 `HY4_NO_STEP45` / `HY4_NO_STEP45_SCHED` / `HY4_NO_STEP45_CACHE` 开关。
> 完整架构演进与算子内核剖析见 [OPTIMIZATION.zh-CN.md](docs/hy4-flash/OPTIMIZATION.zh-CN.md) 与 **[算子优化思路与内核工程全景指南](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)**；实时旋钮包括 `/tmp/hy4-spec-k`、`/tmp/hy4-batch-spec-k`、`/tmp/hy4-mixed-rider-k`、`/tmp/hy4-mixed-decode-rounds`、`/tmp/hy4-persist-yield-ms`，以及 `HY4_NO_STEP31`..`HY4_NO_STEP45` 回退开关。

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

1. **零溢出 ELF 审计**：对全部 25 个编译单元的 `gfx1151` 活跃设备核（预填/解码稠密投影、`GU160`/`DN160-2WG`/`small512` 3-WG/WGP MoE、SWA/MLA/寄存器 Indexer、`Q4_K` 草稿头、`9 VGPR` 批量 DFly2 融合与 XDNA2 桥接核）执行 `.hip_fatbin` + `llvm-readelf --notes` 静态审计，全部保持 **`vsp = 0, ssp = 0`** 并通过 `hy4_ops_test`（`HY4_OPS_OK`）。Step 16–30 将同一审计扩展至全部 `144` 个 `split_gemv` 变体（**`0` SGPR spill**）、`prune_thin`（**`VGPR 213 -> 70/74`**）、ViT `Bf16GemmWmmaHy4`/`V2`、`FusedAttentionHy4Wmma` V3/V4/V5、40 核 `hy4_mla_q8kv` 套件（`40/40` **`SCR=0`**）以及融合 epilogue 与 `hy4_top4` 头（**`PRIV=0 / VSP=0 / SSP=0`**）。
   完整算子源码速查表见 [OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md#12-核心算子源码全景速查表) 与 [OPTIMIZATION.zh-CN.md](docs/hy4-flash/OPTIMIZATION.zh-CN.md#4-gfx1151-elf-零溢出审计与精度守门记录)。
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

默认 `hy4.1` 变体由上述脚本以 `--served-model-name hy4.1-flash` 在 `16 × 512K` 下启动；设置 `HY4_CONTEXT=1048576` 可显式选择 `1M`（详见下方运行期开关表）。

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
  - model_name: hy4.1-flash
    litellm_params:
      model: openai/hy4.1-flash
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

  - model_name: hy4.1-flash-max
    litellm_params:
      model: openai/hy4.1-flash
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
| **`/tmp/hy4-no-step45`**（`HY4_NO_STEP45=1`） | 一键关闭 Step 45 全部路径（45A 快车道调度 + 弹性尾吸收 + 小磁盘跳过，45B 智能前缀缓存 + `cache_control` 校验；子开关 `HY4_NO_STEP45_SCHED=1` / `/tmp/hy4-no-step45-sched` 与 `HY4_NO_STEP45_CACHE=1` / `/tmp/hy4-no-step45-cache`） |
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
| `HY4_VARIANT=hy4.1\|hy4` / `HY4_SESSIONS` / `HY4_CONTEXT` | 默认 `hy4.1` 以 `16 × 512K` 运行 `Hy4.1-Flash + DFly2.1`（`--served-model-name hy4.1-flash`）。`1M` 为显式可选：Step 44.1 预留 `16 GiB` 余量并钳制为 `max(22 GiB, 2 * session_bytes)`，因此 `HY4_CONTEXT=1048576` 在内存充足主机上支持 `16 × 1M` FP16（`>= 31.92 GiB` 状态上限）；紧张主机可配 `HY4_KV_Q8=auto`（`-q8kv`、`layout 6`）/ `HY4_SESSIONS=1` / `HY4_NO_STEP44_STATE_CAP=1`。旧版 `HY4_VARIANT=hy4` 保持 `Hy4-flash + DFly2` 的 `12 × 512K` |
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
├── README.md                              # 英文首页、v1.0.2 实测榜单与快速开始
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
│   ├── models/hy4-flash.md                # 模型说明与 v1.0.1 实测摘要页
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
