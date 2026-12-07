<p align="center">
  <img src="assets/hy4/hero-banner.svg" alt="gufo-tp2-hy4-flash — 双 Strix Halo 上的 Hy4-Flash TP2+SP2 推理引擎" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/gufo-tp2-hy4-flash/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/gufo-tp2-hy4-flash?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/硬件-2%C3%97%20Ryzen%20AI%20Max%2B%20395%20(256GB)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-7.2.4%20%7C%20gfx1151-fbbf24?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Interconnect" src="https://img.shields.io/badge/互联-USB4%2FTB4%20RDMA-22d3ee?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Context" src="https://img.shields.io/badge/上下文-6%20%C3%97%20512K%20tokens-6366f1?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Verification" src="https://img.shields.io/badge/门禁-49%2F49%20PASS%20%7C%20bit--exact-34d399?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  基于两台 <b>AMD Strix Halo</b>（Ryzen AI MAX+ 395 · 256 GB 统一内存 · <code>gfx1151</code> GPU + <code>XDNA2</code> 50-TOPS NPU）与 USB4/TB4 RDMA 的 <b>Tencent Hy4-Flash</b>（<code>156.8 GiB Q4_K_M</code>）生产级异构 <b>TP2 + SP2</b> 推理引擎与全栈算子优化仓库。<br/>
  基于 <a href="https://github.com/gufo-org/gufo">Gufo</a>（MIT）打造，原生支持 <code>6 × 512K</code> 并发会话池、88 算子 XDNA2 NPU 预填卸载、原生四挡推理（<code>no_think / low / high / max</code>）、SigLIP 4K 视觉、Top-2 DFly2 树投机解码与 L1 内存 + L2 NVMe 分层前缀缓存。
</p>

---

## 核心特性与工程亮点

- **突破单机内存墙，发挥双机满血容量**：Hy4-Flash `Q4_K_M` 权重总计 **`156.79 GiB`**（`92.0 GB` 主干与 MTP 头 + `63.36 GB` `F8_E4M3` Engram 查表），另加 `1.7 GB` DFly2 草稿器、`1.0 GB` SigLIP 视觉编码器及 `~40 GB` 的 `6 × 512K` 状态池。双机互联提供 **`256 GB`** 统一内存，每机保留 **`16 GiB`** L1 RAM 瞬时恢复前缀快照。
- **GPU + XDNA2 NPU 异构冷预填与混合预填卸载（冷态 `1,458 tok/s`，混合 `1,110 tok/s`，`b64-step15-lossless`）**：在 TP2+SP2 序列并行与零溢出 WMMA 核基础上，将 **88 个线性算子（`2.00 GiB` Tier-0 权重池：42 层 `attn_gate` + 4 层 `engram_kv` + 42 层 `wo`）** 卸载至每台主机的 **50-TOPS XDNA2 NPU**（`RyzenAI-npu5`），配合输入空间 Engram Reduce-Scatter（跨机流量压缩 `10×`）及 `T=512..1023` 单遍混合预填 + `512` 行 NPU 异构卸载，使 `16K` 冷预填达 **`1,458 tok/s`**、`48K` 达 **`1,452 tok/s`**（`1.83×`），4 路并发解码下的混合预填升至 **`1,109.6 tok/s`**（较 `b62` **`+46%`**）。
- **专用 `Q4_K` 草稿头、神经-符号 PLD、批量草稿融合与无损并发解码**：在主干 `Q4_K_M` 与验证头 `TargetHead()` `Q8_0` **100% 零改动**前提下，启动期镜像专用 `Q4_K` DFly2 草稿头（访存带宽 `-47%`）、消除窄 `K` GEMV 空分片（`0`-bit-diff）、启用 `160-WG` SwiGLU 与 `96-WG` `routed_down` Split-K=2、将 6 会话 `DflyDraftBatch` 特征准备由 18 次发射融合为 2 次（`9 VGPR` 核 + 锁页异步 H2D，`fuse` 停顿 `-87.5%`）、引入 Rank-0 权威神经-符号 PLD 协同与会话级 `restored_logits` 隔离，并将 `67.5 GB` 磁盘缓存恢复压至 **`1.42–2.09s`（加载后 `5.4s` 就绪）**——实现热 `4K code` **`60.0 tok/s`**、`1×48K agent-bench --long` 中位 **`65.3 tok/s`**、`6×短码` **`195.1 tok/s`**（`+42.5%`）、`6×48K code` **`114.3 tok/s`**（全热 6-Agent **`135.0–136.4 tok/s`**）及 `6×48K story` **`78.9 tok/s`**。
- **硬核实测与开箱即用**：仓库内置 [`ops/npu-designs/`](ops/npu-designs/) 预编译 XDNA2 `bfpgemm` 算子与 [`benchmarks/`](benchmarks/) 一键复现套件，通过贪心哈希逐位对齐（`sha256=6f6094b2c58153a6`）、SigLIP ViT 数值对拍（`cos=0.9999856`）与 **`49/49`** 全功能回归（`120.6 s`）。

---

## 实测性能总览（`v0.4.0` · `b64-step15-lossless`）

<p align="center">
  <img src="assets/hy4/bench-zh.svg" alt="Hy4-Flash TP2+SP2+XDNA2 中英文对照实测性能面板" width="100%"/>
</p>

> [!NOTE]
> **测试平台与统一口径**：两台 AMD Ryzen AI MAX+ 395（每机 `40 CU / gfx1151` + `RyzenAI-npu5` XDNA2 NPU，128 GB 统一内存，Ubuntu + ROCm 7.2.4 + XRT），双机经 2 根 **USB4/TB4 RDMA**（`usb4_rdma0`，4 轨写条带化约 `2.8–3.0 GB/s`）及有线千兆控制面（`0.3 ms` RTT）互联。权重：`AngelSlim/Hy4-flash-GGUF` `Q4_K_M`（**100% 零改动**），`--sessions 6 --context 524288`，`HY4_THINK=off`，每机 `16 GiB` L1 RAM + `64 GiB` L2 NVMe 缓存，全部耗时均为客户端直连 `http://127.0.0.1:8080/v1` 实测墙钟时间。

### 1. 端到端推理与并发 Agent 实测

| 评测场景 | 负载规格 | 初始版（`b48` / `OFF`） | `v0.3.0`（`b63-step14`） | **`v0.4.0`（`b64-step15`）** | 较 `b48` 倍率 | 验证 / 复现入口 |
|---|---|---:|---:|---:|---:|---|
| **`16K` 冷 Prefill** | `18,340` tok（`HY4_CACHE_PROMPT=off`） | `859 t/s` | `1,458.3 t/s` | **`1,458.3 t/s`（`12.15–12.61 s`）** | **`1.70×`** | GPU + 88 算子 XDNA2 NPU · `hy4bench.py text 16384` |
| **`48K` 冷 Prefill** | `54,822` tok（`HY4_CACHE_PROMPT=off`） | `792 t/s` | `1,451.5 t/s` | **`1,451.5 t/s`（`36.69–37.79 s`）** | **`1.83×`** | 输入空间 Engram RS（RDMA 流量降 `10×`） |
| **混合 `4 解码 + 16K`** | `T=516` 单遍 + XDNA2 `512` 行卸载 | — | `1,061.8 t/s` (`15.8s`) | **`1,109.6 t/s`（较 `b62` `+46%`）** | **较 `b62` `+46%`** | `mixed-bench.py parallel 4 128 16000` |
| **`1×4K` 贪心代码** | `4,350` tok 提示，`256` / `64` tok | `42.0 tok/s` | `57.3 tok/s` | **`60.0 tok/s`** | **`+43%`** | 逐位一致 `sha256=6f6094b2c58153a6` |
| **`1×48K` 单流 Agent** | 长代码重构（`agent-bench --long`） | `35.4 tok/s` | `61.3 tok/s` | **`65.3 tok/s` 中位（`warm_p50=0.18 s`）** | **`+84%`** | 窄 `K` GEMV + 锁页 H2D + 神经-符号 PLD |
| **`1×48K` 微基准** | `256` tok 贪心 `code`（`hy4bench`） | `40.8 tok/s` | `48.0 tok/s` | **`48.0 tok/s`**（较 `Q8` 头 `+7.1%`） | **`+18%`** | `hy4bench.py decode 256 48000 code` |
| **`6×短码` 满载吞吐** | `6 × 256` tok 贪心 `code`（`ptok=0`） | — | `132.6 tok/s` | **`195.1 tok/s`（`window 7.84 s`）** | **较 `b63` `+42.5%`** | `18->2` 批量草稿融合 + `96-WG` SK=2 |
| **`6×48K` 满载 `code`** | `6 × 256` tok 贪心 `code`（`k=3`） | `58.9 tok/s` | `114.3 tok/s` | **`114.3 tok/s`（单路和达 `126.1`）** | **`1.94×`** | `hy4bench.py conc 6 256 48000 code` |
| **`6×48K` 满载 `story`** | `6 × 256` tok 散文（自适应 `Spec-K`） | — | `78.9 tok/s` | **`78.9 tok/s`（`18.74 s` 窗口）** | **较 `b62` `+41%`** | `State::restored_logits` 隔离 + 窄 `K` GEMV |
| **`6×48K` 共享仓 Agent** | `turns 48000 3 128 6 --shared` | `58.9 tok/s` | `136.4 tok/s` | **`135.0–136.4 tok/s`（`itl_p95=99 ms`）** | **`2.32×`** | `warm_p50=0.56s`, `turn_p50=3.3s`（100% L1 命中） |
| **`67 GB` 磁盘缓存启动** | `82K–96K` 个 `.tps` + `SendHello` | `143–420 s` | `1.42 s` | **`1.42–2.09 s` 恢复（加载后 `5.4 s` 就绪）** | **等待 `-97%`** | `entries.meta` + 16 线程 `OpenAt` |
| **正确性与精度门禁** | API + 多模态 + 贪心哈希 + ViT | — | `49/49` (`121.9s`) | **`49/49 PASS`（`120.6 s`, 较 `b62` `-14%`）** | — | `sha256=6f6094b2c58153a6` · ViT `cos=0.9999856` |

### 2. `118 W` 功耗墙 Roofline 与 GPU + XDNA2 NPU 异构单块（`4,096` tok）演进拆解

每处理一个 `4,096`-token 块，单 rank 不可约计算量约 **`58.1 TFLOP`**（`4.59` proj + `7.88` attn + `16.10` out + `29.0` 512 专家 MoE/Dense + `0.50` Engram）。受制于 `118.03 W` 功耗墙下的 `2,181 MHz` 持续频率（`35.73 TFLOP/s` FP16 峰值）与在线反量化 + RDMA/Engram 尾开销，**纯 GPU 现实物理地板约为 `~2,850–2,950 ms/chunk`**；`b56-step7` 先将纯 GPU 单块耗时直降 **40%**（触及纯 GPU 屋脊线 `~97%`），随后 **`v0.4.0`（`b64-step15`）** 通过正交 **50-TOPS XDNA2 NPU 88 算子（`2.00 GiB` Tier-0 权重池）** 异构卸载进一步突破纯 GPU 功耗墙至 **`~2,750–2,810 ms/chunk`（冷态 `1,458.3 tok/s`，混合 `1,109.6 tok/s`）**：

| 计算阶段（折合 `4,096` tok） | 优化前 `OFF`（`4 × T=1024`） | `b56-step7` 纯 GPU（`T=4096`） | **`v0.4.0` GPU + XDNA2 NPU** | 核心优化手段 |
|---|---:|---:|---:|---|
| `engram` | `222 ms` | `79.7–84.6 ms` | **`~52–60 ms`** | 输入空间 FP16 RS（RDMA 流量降 `10×`）+ 4 层 `engram_kv` 异步 NPU 卸载 |
| `attn.proj` | `588 ms` | `326.8–331.8 ms` | **`326–331 ms`** | SP2 减半 + `absorb_q_128x512` 单 WG 融合 + `-O3 -g0` |
| `attn.core` | `672 ms` | `582.6–597.1 ms` | **`580–595 ms`** | `idx.prep 29ms -> 1.0ms`、2-Half `SwaPrefill128`、32-wave `MlaPrefillFast` |
| `attn.out` | `1,356 ms` | `725.6–730.4 ms` | **`~615–640 ms`** | 84 算子 XDNA2 `attn_gate + wo` 卸载 + 单遍 `wv_b` + 单核 `hc_step_fused` |
| `ffn`（MoE + Dense） | `2,084 ms` | `1,214.2–1,229.5 ms` | **`~1,175–1,200 ms`** | 非对称 `GU160` + 2-WG/WGP `DN160`（`168 VGPR`）+ `<128,128>` GEMM + `q_lat1` 重叠 |
| **每 `4,096` tok 合计** | **`~4,940 ms`** | **`2,980.6–3,028.6 ms`** | **`~2,750–2,810 ms`** | **突破纯 GPU `118 W` 物理极限（冷预填 `1,458 tok/s` · 混合 `1,110 tok/s`）** |

> [!TIP]
> **在线自适应投机策略与算子工程深度文档**：`v0.4.0` 在单流下自动启用 Top-2 DFly2 树投机（`Q4_K` 草稿头）+ Rank-0 神经-符号 PLD（`1×48K` 达 **`65.3 tok/s`**），在 `N >= 2` 多流并发下通过双机确定性整数 EMA 自动调节 `Spec-K`（`4 -> 3 -> 2 -> 0` + `1/16` 恢复探针，无需手工关投机即可同时跑出 `6×短码` **`195.1 tok/s`** 与 `6×48K 散文` **`78.9 tok/s`**；仍支持 `/tmp/hy4-spec-k` 与 `/tmp/hy4-batch-spec-k` 热覆盖）。完整架构演进与算子内核剖析见 [OPTIMIZATION.zh-CN.md](docs/hy4-flash/OPTIMIZATION.zh-CN.md) 与 **[算子优化思路与内核工程全景指南](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md)**。

---

## 系统架构与流水线细节

<p align="center">
  <img src="assets/hy4/architecture.svg" alt="双 Strix Halo Hy4-Flash TP2+SP2 系统架构图" width="100%"/>
</p>

### SP2 + XDNA2 NPU 异构计算与单在途 RDMA 通信重叠流水线（每层 `T = 4,096`）

```mermaid
sequenceDiagram
    autonumber
    participant NPU0 as "Rank 0 XDNA2 NPU (88算子)"
    participant R0 as "Rank 0 GPU [0..2047]"
    participant RDMA as "USB4 RDMA (usb4_rdma0)"
    participant R1 as "Rank 1 GPU [2048..4095]"
    participant NPU1 as "Rank 1 XDNA2 NPU (88算子)"

    Note over R0,R1: SP2 序列切半使全部非头分片算子计算减半；输入空间 Engram FP16 RS 压缩 10x RDMA + 异步 NPU engram_kv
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
```

<details>
<summary><b>展开查看：零寄存器溢出 <code>gfx1151</code> ELF 审计（全量活跃核 <code>vsp=0, ssp=0</code>）与模型全能力</b></summary>

1. **零溢出 ELF 审计**：对完整链接产物中全部 25 个编译单元的 `gfx1151` 活跃设备核（预填/解码稠密投影、`GU160`/`DN160-2WG`/`small512` 3-WG/WGP MoE、SWA/MLA/寄存器 Indexer、`Q4_K` 草稿头、`9 VGPR` 批量 DFly2 融合与 XDNA2 桥接核）执行 `.hip_fatbin` + `llvm-readelf --notes` 静态审计，**全部保持 `vsp = 0, ssp = 0`** 并通过 `hy4_ops_test`（`HY4_OPS_OK`）。完整算子源码速查表见 [OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md](docs/hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md#11-核心算子源码全景速查表) 与 [OPTIMIZATION.zh-CN.md](docs/hy4-flash/OPTIMIZATION.zh-CN.md#4-gfx1151-elf-零溢出审计与精度守门记录)。
2. **原生 4 挡推理控制（GGUF `chat_template` 实证）**：Hy4-Flash 原生模板严格支持 `['max', 'high', 'low', 'no_think']` 四挡（默认 `'high'`；模板无原生 `'medium'`，会自动映射至 `'high'`）。兼容 OpenAI `reasoning_effort`（`none/low/high/max`）与 `thinking: {type: enabled|disabled}`，严格拆分 `reasoning_content` 与 `content`。
3. **多协议与全功能接口**：支持 `/v1/chat/completions`、`/v1/responses`、`/v1/completions`、`/v1/messages`、并行 Tool Calling、Strict `json_schema` 约束解码（保留批投机路径），以及最多单次 8 张图片输入（`--vision-max-pixels 16777216` 支持 4K 分辨率）。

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

在两台主机高速 NVMe 上放置完全一致的模型权重（例如 Rank 0 `/mnt/data4t/hy4/`、Rank 1 `/mnt/data1t/hy4/`）。其中 `dfly2.safetensors` 对应 [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) 仓库中的 **`model-00148-of-00148.safetensors`**（`1,691,383,434` 字节，`sha256: 9e65e4e7...`）：

```bash
# 在 Rank 0（/mnt/data4t/hy4）与 Rank 1（/mnt/data1t/hy4）分别执行：
hf download AngelSlim/Hy4-flash-GGUF \
  Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  Hy4-flash-Q4_K_M-00002-of-00002.gguf \
  --local-dir /mnt/data4t/hy4/Q4_K_M

hf download AngelSlim/Hy4-flash-GGUF \
  mmproj-Hy4-flash-bf16.gguf \
  --local-dir /mnt/data4t/hy4

hf download tencent/Hy4-flash \
  model-00148-of-00148.safetensors \
  --local-dir /mnt/data4t/hy4
mv /mnt/data4t/hy4/model-00148-of-00148.safetensors /mnt/data4t/hy4/dfly2.safetensors
```

| 文件 | 大小 | 作用 | 下载源 |
|---|---:|---|---|
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | `92.0 GB` | 主干权重 + MTP 头 | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | `63.4 GB` | `F8_E4M3` Engram 查表（NVMe mmap） | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `mmproj-Hy4-flash-bf16.gguf` | `1.0 GB` | SigLIP ViT + 2×2 Merge 视觉模型 | [`AngelSlim/Hy4-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) |
| `dfly2.safetensors` | `1.7 GB` | 5 层块扩散草稿模型（原名 `model-00148-of-00148.safetensors`） | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) |

**每台主机占用明细（`6 × 512K` 会话池）**：
- **显存（GTT）**：`7.67 GiB` 共享权重 + `45.05 GiB` MoE 专家分片 + `0.97 GiB` SigLIP + `0.50 GiB` `mlock` Engram 环缓 + `~0.14 GiB` TP2 DFly2 分片 ≈ **`54 GiB` 静态** + **`~20 GiB`** 会话 KV/Indexer 状态池（空闲启动约 `67.9 GiB`），再保留 **`16 GiB`** 给 L1 RAM 前缀快照。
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
| `/tmp/hy4-spec-k` / `/tmp/hy4-batch-spec-k` | 实时调整单流 / 批投机草稿深度（写 `0` 可关闭投机） |
| `/tmp/hy4-no-step15` / `/tmp/hy4-no-step14` | 同进程实时回退 Step 15（PLD/混合 NPU/窄 K）或 Step 14（`Q4_K` 头/自适应 `Spec-K`）做 A/B 对照 |
| `/tmp/hy4-prefill-slice` | 实时调整预填切片宽度（如 `1024` 对比 `4096`） |
| `/tmp/hy4-no-step7` | 同进程实时回退 Step 7 内核与 `T=1024` 切片做 A/B 对照 |
| `/tmp/hy4-no-step6` / `/tmp/hy4-no-step6-policy` | 实时回退 Step 6 草稿核或置信度截断阈值 |
| `/tmp/hy4-no-mixed` / `/tmp/hy4-mixed-debug` | 关闭或打印混合预填-解码调度明细 |
| `/tmp/hy4-prefill-timing` / `/tmp/hy4-batch-timing` / `/tmp/hy4-ar-profile` | 开启逐块、逐轮或 RDMA 等待耗时剖析 |

```text
.
├── README.md                              # 英文首页、v0.4.0 实测榜单与快速开始
├── README.zh-CN.md                        # 中文首页
├── assets/hy4/                            # SVG 主视觉横幅、性能对比图与架构拓扑图
├── ops/
│   ├── check-prereqs.sh                   # 启动前联检（RDMA、memlock、有线路由、哈希与权重）
│   ├── env.example.sh                     # 集群环境变量模板（复制为 ops/env.sh）
│   ├── hy4-tp2.sh                         # 单节点 start / stop / status 启动器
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
│   ├── hy4-flash/OPTIMIZATION.md          # Step 1–15 异构架构与投机解码演进全记录（英文）
│   ├── hy4-flash/OPTIMIZATION.zh-CN.md    # Step 1–15 异构预填、投机解码与缓存隔离演进全记录（中文）
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.md       # ROCm/HIP + XDNA2 算子工程全景指南（英文）
│   ├── hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md # 算子优化思路与内核工程全景指南（中文）
│   ├── models/hy4-flash.md                # 模型说明与最新 v0.4.0 (b64-step15) 数据页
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
