# Hy4-Flash 双机 Strix Halo（`gfx1151` + `XDNA2`）算子优化思路与内核工程全景指南

[English](OPERATOR_OPTIMIZATION_GUIDE.md) · **简体中文** · [工程演进纪要](OPTIMIZATION.zh-CN.md) · [返回首页](../../README.zh-CN.md)

> **适用版本**：`b48 -> b103-step45`（`v0.1.0 -> v1.0.2`，覆盖 Step 1–Step 45）\
> **硬件平台**：2× AMD Ryzen AI MAX+ 395（每机 `gfx1151` RDNA 3.5 40 CU / 20 WGP + `RyzenAI-npu5` XDNA2 50-TOPS NPU + 128 GB LPDDR5X-8000 统一内存，双线 USB4/TB4 RDMA `usb4_rdma0` 互联）\
> **核心约束**：**100% 数学无损**——主干 `156.8 GiB Q4_K_M` GGUF 权重与主干验证头 `TargetHead()`（`Q8_0`）零改动，贪心解码逐位哈希严格锁定 `sha256=6f6094b2c58153a6`，发布默认下全量 API + 4K 多模态回归保持 `48/49`（`19/19` 多模态通过）、零回退。生产默认保持 FP16 MLA KV，并已默认启用无损 `layout 7` FP16 SWA 检查点裁剪（窗口行 `4,607 -> 512`）、含采样/语法约束的混合负载投机骑乘、中 `T` 分派悬崖闭合（`+4.0%`）、`Bf16GemmWmmaHy4V2<kQkvSplitBf16>`（实机 TP2 `2048²` `-70.8 ms`）、零切分在途检查点（TTFT `-14.7%`）、完整 `MlaPrefillFastKernel` 分派闭合（`-28%..-30.7%`）、图像后多模态树+PLD（语料预热 `+79.5%`）、对称 `24 GiB/rank` L1 RAM 借调，以及零页缓存 `O_DIRECT + io_uring` L2 NVMe 恢复（`749.29 -> 293.48 ms`，`2.55×`，页缓存 `0.00 MiB`）；而 `Q8_0` KV（`HY4_KV_Q8=1`）、`C=2..6` 批内小树投机（`HY4_STEP28_BATCH_TREE=1`）与 Step 30–34 的诚实门可选开关——包括 `HY4_DFLY_Q4K=1`、`HY4_STEP30_NPU_ARENA2=1`、`HY4_STEP31_{MOE,SWIGLU,DFLY_CORR,HEAD,VIT_LN,VIT_MERGER,VIT_V6}=1`、`HY4_STEP32_SWA_MULTI=1`、`HY4_STEP33_MOE_SMALL=1`、`HY4_STEP33_BATCH_SAMPLED_TREE=1`、`HY4_STEP34_SUBSET_HEAD_GEMM=1`——严格保持可选（原因见 §11.1 第十二至二十八条证伪定律）。**`v1.0.0`（`b101-step44`）** 新增 `Hy4.1-Flash` + `DFly2.1`、`16 × 1M` 无损 FP16 TP2 会话池与零拷贝缓存借调、亚 8K `256`-token 在途网格（热回合 `11.0×`）、`16` 会话 `batched-w16`（`C16` 聚合 `+21.5%` / `+28.0%`，TTFT p95 降 `17.3×`）、默认开启无损 `s^2/27` 2-bit 输出头筛选 + XOR-swizzle F16 MLA LDS、在线 `SessionSam` 与线程安全 `Reset`/`Invalidate` 隔离；`HY4_KV_Q8=auto`（`>=512K`）与 Step 36–44 可选开关严格保持可选。**`v1.0.1`（`b102-step44-512k`）** 把默认池切换为 `16 × 512K` 无损 FP16（`--sessions 16 --context 524288`），加入 `Step44StateCapEnabled()` 余量预留（`full_context_sessions 2`、`shared_state_bytes 12.83 GiB`、双机 `VmSwap 0 kB`）、`StepPrefillBesideDecode` 的 `>=256K` 单树隔离（`512K` 混合解码 `2.5 -> 30.9 tok/s`，`12.4×`）、`C=5..8` `T <= 32` 验证悬崖上限（`Distinct C8` `120.4 agg / 16.7 med`，SLO `max_streams=8`）与 `1M` auto-Q8 门控（`HY4_KV_Q8_AUTO_MIN_CTX` 默认 `1048576`）；可选 `HY4_CONTEXT=1048576` 仍完整支持。**`v1.0.2`（`b103-step45`）** 交付 Track 45A 快车道调度（空解码时真 SJF、弹性尾吸收、16 路多预填、`<=128`-tok 旁路、`<=64 MiB` `WarmDisk` 跳过）与 Track 45B 智能前缀缓存（`system_prefix_bytes` + 在途 `system+tools` 捕获、`kSharedBranchMinTokens 192 -> 128`、`/v1/messages` 与 `/v1/chat/completions` 显式 `cache_control` 校验及 5 项修复），零 kernel/权重/`engine.cpp` 改动，Track 45C 逐字回滚至 `f0c0dfe2`，双机 `VmSwap 0 kB`。

---

## 目录

1. [第一性原理：Strix Halo 硬件物理边界与模型算力画像](#1-第一性原理strix-halo-硬件物理边界与模型算力画像)
2. [总体设计哲学：按序列/批次规模 `T` 的四级算子分派架构](#2-总体设计哲学按序列批次规模-t-的四级算子分派架构)
3. [编译期与零寄存器溢出（Zero-Spill）工程纪律](#3-编译期与零寄存器溢出zero-spill工程纪律)
4. [稠密与量化线性投影：三级算子体系与横向融合](#4-稠密与量化线性投影三级算子体系与横向融合)
5. [512 专家稀疏 MoE 算子优化（主干 50% 算力与带宽核心）](#5-512-专家稀疏-moe-算子优化主干-50-算力与带宽核心)
6. [混合注意力（30 层 SWA + 12 层 Sparse MLA）与寄存器级 Indexer](#6-混合注意力30-层-swa--12-层-sparse-mla与寄存器级-indexer)
7. [超连接残差流（iHC）、通信 Stage 自清零与胶水核消除](#7-超连接残差流ihc通信-stage-自清零与胶水核消除)
8. [投机解码专属算子栈：DFly2 扩散草稿器与零 DRAM 词表头归约](#8-投机解码专属算子栈dfly2-扩散草稿器与零-dram-词表头归约)
9. [突破 118W GPU 功耗墙：XDNA2 NPU 88 算子异构卸载与桥接核](#9-突破-118w-gpu-功耗墙xdna2-npu-88-算子异构卸载与桥接核)
10. [视觉 ViT WMMA 内核工程：`Bf16GemmWmmaHy4` + `64×64` `exp2f` `FusedAttentionHy4Wmma`](#10-视觉-vit-wmma-内核工程bf16gemmwmmahy4--6464-exp2f-fusedattentionhy4wmma)
11. [反直觉踩坑实录与三层无损精度守门体系](#11-反直觉踩坑实录与三层无损精度守门体系)
12. [核心算子源码全景速查表](#12-核心算子源码全景速查表)

---

## 1. 第一性原理：Strix Halo 硬件物理边界与模型算力画像

一切算子设计的起点都不是“套用通用 CUDA/HIP 模板”，而是把 **芯片微架构物理上限** 与 **Hy4-Flash 模型张量形状** 对齐算清一笔硬账。

### 1.1 `gfx1151`（RDNA 3.5）微架构四条铁律

1. **原生 Wave32 与 20 WGP / 40 CU 拓扑**：
   - 每个 WGP 包含 2 个 CU（共 4 个 SIMD32 单元）。所有 warp 级原语（`__shfl_xor`、`ds_bpermute`、ballot 掩码）均以 **32 线程** 为最小调度粒度，移植任何假设 Wave64 的老 ROCm 核都会直接浪费一半通道或写错归约步长。
2. **VGPR 容量与波驻留阶梯（决定内存延迟隐藏能力）**：
   - RDNA 3.5 每个 SIMD32 拥有 `128 KiB` VGPR 文件（即 `1,024` 个 Wave32 通道寄存器槽 = `32,768` 个 32-bit 标量 VGPR / SIMD），单线程硬件上限为 **`256 VGPR`**，每 SIMD 最大驻留 **16 waves**：
     - `<= 64 VGPR`：16 waves/SIMD（满驻留，适合带宽受限的 GEMV / Norm / 融合胶水核）
     - `65..128 VGPR`：8–16 waves/SIMD（高驻留甜点区，如 `routed_f16_small512_kernel` 压至 `98–124 VGPR` 实现 48 waves/WGP）
     - `129..170 VGPR`：12 waves/SIMD（预填主力 WMMA 核最佳平衡点，如 `<128,128,4,4>` `140–164 VGPR`、`MlaPrefillFastKernel` `167 VGPR`）
     - `171..192 VGPR`：10 waves/SIMD（允许每 512 线程 WG 双驻留：`2 WGs × 16 waves = 32 waves/WGP <= 40 waves/WGP`）
     - `193..256 VGPR`：8 waves/SIMD（单 1024 线程 WG 独占整个 WGP）
     - **`> 256 VGPR`（Scratch Spill）**：触发寄存器溢出至全局显存（LPDDR5X），在带宽本就吃紧的 APU 上会导致 **30%–300% 的断崖式退化**。因此本项目立下铁律：**所有活跃算子必须 `vsp = 0, ssp = 0`**。
3. **LDS（共享内存）容量瓶颈（`64 KiB / WGP`）**：
   - 两个 CU 共享一个 WGP 的 `64 KiB` LDS。若单个 WG 申请 `> 32 KiB` LDS（如 `46.7 KiB`），整个 WGP 同一时刻只能驻留 **1 个 WG**；只有将 LDS 压至 `<= 32 KiB`（2 WGs/WGP）、`<= 21 KiB`（3 WGs/WGP）或 `<= 16 KiB`（4 WGs/WGP），才能让多个 WG 交错掩盖全局访存与屏障停顿。
4. **WMMA 矩阵指令吞吐与在线反量化占空比**：
   - `gfx1151` 上 `v_wmma_f32_16x16x16_f16` 与 `v_wmma_i32_16x16x16_iu8` **同为 32 cycle/指令**（INT8 并无 2 倍硬件指令加速）。
   - GGUF `Q4_K` / `Q6_K` / `Q8_0` 超块在片上必须通过 VALU 位运算 + 缩放因子乘加在线解包为 FP16/INT8 后喂给 WMMA，实测大矩阵有效 Matrix Core 占空比上限约为 **`~63%`**。

### 1.2 `118 W` APU 封装功耗墙与双极限屋脊线（Roofline）

在真实负载下用 `rocm-smi` 测得的物理曲线揭示了 APU 与独显最大的不同：

| 运行状态 | 持续封装功耗 | 实际 GPU `sclk` | 单机 FP16 WMMA 峰值 | 受限物理瓶颈 |
|---|---:|---:|---:|---|
| **解码 / 短脉冲（`< 50 ms`）** | `45–95 W` | **`2,750–2,900 MHz`** | `50.0–52.7 TFLOP/s` | **LPDDR5X 有效带宽（`~212 GB/s`）+ 微核启动/同步开销** |
| **持续长预填（`16K–128K`）** | **`118.03 W`（满墙）** | **`2,181 MHz`（SMU 锁频）** | **`35.73 TFLOP/s`** | **封装总功耗预算下 Matrix Core + VALU 反量化总指令数** |

以单块 `T = 4,096` token 预填为例，单卡（TP2+SP2 后）不可约 WMMA 浮点量为 **`58.1 TFLOP`**（`attn.proj` `4.59` + `attn.core` `7.88` + `attn.out` `16.10` + `512 专家 MoE/Dense FFN` `29.0` + `engram` `0.50`）：
- 100% 理想零开销极限：`58.1 / 35.73 = 1,626 ms`；
- 计入 ~63% 在线反量化矩阵核占空比与不可重叠尾开销后的 **纯 GPU 物理地板**：**`~2,850–2,950 ms/chunk`（`~1,390–1,435 tok/s`）**。
- 这直接决定了我们的两条演进主线：
  1. **GPU 算子内功**：把单块耗时从 `4,940 ms` 压到 **`2,858–2,980 ms`**（触及纯 GPU 物理屋脊线 **97%**），并把解码路径按批次精细化重构；
  2. **跨芯片异构破墙**：唤醒同一颗 SoC 上独立时钟域的 **50-TOPS XDNA2 NPU** 接管 `2.00 GiB`（88 个 `Q8_0` 线性算子），把冷预填进一步推高至 **`1,458.3 tok/s`**、混合预填推高至 **`1,109.6 tok/s`**。

---

## 2. 总体设计哲学：按序列/批次规模 `T` 的四级算子分派架构

Hy4-Flash 线上同时承载 **单流贪心/树投机（`T = 1..12`）**、**6 会话并发投机验证（`T = 6..24..64`）**、**并发解码穿插混合预填（`T = 513..518`）** 与 **独占长上下文冷预填（`T = 1024..4096`）**。单一核函数不可能在跨越 3 个数量级的 `T` 上同时最优，因此引擎建立了严格的 **四级无损算子分派体系**：

```mermaid
flowchart TD
    In["输入张量批次行数 T (Tokens / Verify Rows)"] --> D1{"T <= 8 ?"}
    D1 -->|"是 (单步 / DFly2 N=8 / 6x散文 k=0)"| R1["区间 I: 寄存器驻留 Wave32 SIMT GEMV<br/>hy4_gemv / split_gemv (kSlices=1/2/4/8)<br/>3合1 triple / 2合1 pair / swiglu<br/>FP32 直算 · 27-94 VGPR · 24-32 waves/CU"]
    D1 -->|"否"| D2{"9 <= T <= 64 ?"}
    D2 -->|"是 (单流12节点树验证 / 6x并发投机 T=18..24)"| R2["区间 II: 小批量高驻留 WMMA + Split-K=2<br/>dense_f16_small3 / dense_f16_small_sk2 (96-160 WGs)<br/>MoE: routed_f16_small512 (3 WGs/WGP, 98-124 VGPR)<br/>Attn: kSplitD=8 + prune_exact_reg + head_argmax_wmma"]
    D2 -->|"否"| D3{"512 <= T < 1024 ?"}
    D3 -->|"是 (BesideDecodersSlice=512 混合预填 T=516)"| R3["区间 III: 单遍混合预填 + XDNA2 512行异构分担<br/>NPU: 前512行预填异步跑 kAttnGate (1 band)<br/>GPU: 末尾1..6解码行 WMMA/GEMV + 单遍 wv_b+wo<br/>仅对末尾解码行运行 ChunkArgmax"]
    D3 -->|"否 (T >= 1024 长上下文预填)"| R4["区间 IV: TP2+SP2 序列切半 + 88算子 XDNA2 全卸载<br/>序列均分 Rank0 [0..2047] | Rank1 [2048..4095]<br/>GPU: HalfPrefillGemm<128,128> + GU160/DN160_2WG<br/>Attn: absorb_q_128x512 + SwaPrefill128 + MlaPrefillFast<br/>NPU: 42x attn_gate + 4x engram_kv + 42x wo 并行"]
```

---

## 3. 编译期与零寄存器溢出（Zero-Spill）工程纪律

### 3.1 剥离 `-g` 恢复寄存器重排：`-O3 -g0`（严禁 `-ffast-math`）
- **问题根源**：CMake `RelWithDebInfo` 默认向 `hipcc` 传递 `-O2 -g`。在 AMDGPU LLVM 后端中，`-g` 生成的调试值追踪元数据会阻碍跨内层反量化循环的指令调度、循环展开与寄存器生命周期压缩，导致大量 WMMA 核额外膨胀 `20–40 VGPR` 甚至溢出。
- **解决准则**：在 [`CMakeLists.txt`](../../src/models/hy4_flash/CMakeLists.txt) 与 [`extension.cmake`](../../src/models/hy4_flash/extension.cmake) 中对所有 HIP 设备算子目标显式追加 `-O3 -g0 -U_FORTIFY_SOURCE`，但**绝不开启 `-ffast-math`**（确保 RoPE `sinf/cosf`、Softmax `expf` 与 RMSNorm 平方和严格遵循 IEEE 754 默认舍入，避免长上下文注意力漂移）。

### 3.2 `.hip_fatbin` 静态 ELF 寄存器审计闭环
每次修改核函数后，通过 `llvm-objcopy --dump-section=.hip_fatbin` 提取设备胖二进制，由 `clang-offload-bundler` 解包 `gfx1151` `.hsaco`，再用 `llvm-readelf --notes` 静态检查每个符号的 `.vgpr_count`、`.sgpr_count`、`.group_segment_fixed_size` 及 `.vgpr_spill_count` / `.sgpr_spill_count`，不允许任何活跃路径出现 `vsp > 0` 或 `ssp > 0`。

### 3.3 四种实战压降寄存器与 LDS 技法
1. **选择性标量化与 `106 SGPR` 红线防御**：
   - 将所有线程共享的指针偏移、行步长、量化类型枚举通过 `__builtin_amdgcn_readfirstlane` 提升至 SGPR，省下宝贵的 VGPR；
   - **反面边界**：RDNA 3.5 单 wave 硬件上限约 `106 SGPR`。在 [`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp#L153-L435) 扩展 3 矩阵融合时，若 `kCols = 16` 同时携带第 2、第 3 矩阵的指针与行数参数，SGPR 会突破 `106` 产生 `ssp > 0`。通过编译期谓词 `kMultiMat = !kSwiGLU && (kCols <= 8)` 在 `kCols = 16` 时裁掉多矩阵参数分支，立即实现 `0 SGPR spill`。
2. **砍掉宽瓦片下的冗余软件预取寄存器**：
   - 软件双缓冲预取（`next_reg`）只有在“省下的访存停顿 > 牺牲的驻留波数”时才划算。在 [`routed_f16_160_dn_2wg_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2444)（`Q6_K` `down_exps`）中，保留 `next` 超块预取使寄存器高达 `210 VGPR`（每 WGP 仅能驻留 1 个 512 线程 WG）；移除冗余 `next` 寄存器并改为两轮 80-slot 合并写回后，VGPR 从 `210` 骤降至 **`168 VGPR`（`-42 VGPR`）**，跨过 `<= 192 VGPR` 驻留线达成 **2 WGs/WGP**，硬件多波切换天然隐藏了访存延迟。
3. **Epilogue LDS 半精度原地复用**：
   - 在解码 MoE 主力核 [`routed_f16_small512_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2941) 中，将 `!kPair && kOutHalf` 的 FP32 尾写回缓冲改为 `_Float16` 并与输入缓存复用同一片共享内存，使单 WG LDS 从 `16,960 B` 减半至 **`8,512 B`**（`3 × 8.5 KiB = 25.5 KiB << 64 KiB`），配合 `98–124 VGPR` 一举实现 **3 WGs/WGP（48 waves/WGP）**。
4. **`#pragma clang fp contract(off)` 锁死契约**：
   - 在设备侧在线量化/转换核（如 [`Hy4QuantizeQ8_0ToQ4KKernel`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L910)）显式关闭浮点收缩，确保双机与单测结果逐比特确定一致。

---

## 4. 稠密与量化线性投影：三级算子体系与横向融合

### 4.1 `T = 1..8`：Wave32 寄存器驻留 GEMV、三路融合与窄 `K` 空片消除
位于 [`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp#L153-L845)：
- **核函数结构**：`gemv_kernel<kType, kCols, kSwiGLU, kSlices>` 与 `split_gemv_kernel`。每个 Wave32 沿 `K` 维步进合并读取量化权重块（`Q8_0` / `Q4_K` / `Q6_K`），同时将 `kCols`（`1..8` 个 token）的 FP32 输入激活驻留在寄存器中复用权重，在波内通过 `__shfl_xor` 树形归约，无需 FP16 输入截断也无 WMMA 行填充浪费。
- **三路 / 双路横向矩阵融合（Step 14）**：
  - 解码每层在注意力入口需对同一份归一化激活 `x` 依次计算 `wq_a`（`1536` 行）、`wkv_a_mqa`（`576` 行）与稀疏层 `indexer_attn_k`（`128` 行）。
  - `hy4_gemv_triple` 将三张同量化类型的权重矩阵虚拟拼接为一个逻辑行空间 `[0 .. m0+m1+m2)`：线程块按 `blockIdx.x` 自动路由到对应权重指针与输出缓冲，一次启动、一次读 `x` 全部算完，每解码步直接砍掉 **54 次** 小核发射。
- **窄 `K` 空片消除（Step 15，[`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp#L791-L845)）**：
  - 原实现固定 `kSlices = 8`（每片步长 `256` 元素），导致 `routed_down`（`k = 1024`，后 4 片为空）、`shared_down`（`k = 512`，后 6 片为空）与窄维门控投影空转 50%–75% 的 WG 并争抢原子完成计数器。
  - 改为 `k <= 256 -> 1`、`k <= 512 -> 2`、`k <= 1024 -> 4`、`k > 1024 -> 8` 精确匹配有效切片数。由于非空分片的加数集合与归约次序完全不变，输出 **0-bit-diff**，显著提速单流解码与 `width = 0`（`T = 6`）多流散文推理。

### 4.2 `T = 9..64`：小批量 WMMA 多路融合与 `96–160 WG` Split-K=2
位于 [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L663-L1486)：
- **为什么需要 Split-K=2**：当 `T = 16..24`（如单流 12 节点树验证或 6 会话 `k=3` 并发验证）时，必须切入 `16×16` WMMA 才能获得矩阵吞吐；但输出行数较少的投影（如 `wq_b + idx_q_b` 共 `2560` 行 = `40` 个 64 行块、`routed_down` `3072` 行 = `48` 块）总 WG 数仅 `40–48` 个，在 20 WGP 上每 WGP 仅分到 `2` 个块，尾部 wave 排空严重。
- **工程实现**：
  - `dense_f16_small3_kernel` 支持 `17 <= T <= 64` 的三路横向融合（`hy4_f16_dense_triple`）；
  - `dense_f16_small_sk2_kernel` 将 `K >= 1024` 的矩阵沿内积维一分为二，使 `wq_b + idx_q_b` 发射 **`80` 个 WGs**、40 层 `routed_down` 发射 **`96` 个 WGs**（`Small3Sk2Scratch::kMaxBlocks = 160u`），由每个输出瓦片最后完成的 Split-K 分片通过原子到达标志确定性累加两部分和（零额外归约 kernel 启动，**0-bit-diff**）；
  - 同时将融合 SwiGLU 块上限扩至 `160` 块，使 `blk.0` TP2 Dense FFN（`6912` 行 = `108` 块）在单次 `dense_f16_small_swiglu_kernel` 内直接完成 `gate + up + SwiGLU`。
- **跨区间精度护栏**：`l.indexer_attn_k` 在基准 `DenseMatmulN` 中对 `T <= 16` 走 FP32 输入 GEMV、对 `T >= 17` 走 FP16 输入 WMMA。因此 3 合 1 融合严格在 `T <= 8` 走 `hy4_gemv_triple`、在 `17 <= T <= 64` 走 `hy4_f16_dense_triple`、`9 <= T <= 16` 保持 `pair + gemv`，确保与未融合路径 **100% 逐比特等价**。

### 4.3 `T >= 512`：预填双驻留 `<128,128,4,4>` WMMA
位于 [`prefill_fp16.hip`](../../src/families/qwen/kernels/prefill_fp16.hip#L849-L865)：
- 将 `Q8_0` 预填主核从 `<128,256,4,4>`（`256 VGPR, vsp = 2`, 1 WG/WGP）调整为 `<128,128,4,4>`，使 VGPR 降至 **`140–164`**、LDS 恰好 **`32,768 B`**，彻底消除寄存器溢出并在每个 WGP 上稳定跑满 **2 个并发 WG**。

---

## 5. 512 专家稀疏 MoE 算子优化（主干 50% 算力与带宽核心）

Hy4-Flash 拥有 40 层高稀疏度 MoE（`512` 个路由专家选 `Top-16` + 共享专家，隐层先经 `routed_down` 压缩至 `latent = 1536`，专家 TP2 切分后每卡 `local_ff = 768`，最后经 `routed_up` 投回 `3072`）。

### 5.1 全设备侧零同步路由与分桶
1. **单 Warp Top-16 选路**：[`router_topk_warp512_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp#L39) 每个 Wave32 的 32 个 lane 各持 16 个专家 logit（`32 × 16 = 512`），完全在寄存器与蝶形洗牌指令内完成偏置修正、Top-16 选择与归一化权重计算。
2. **GPU 瓦片任务表构建**：[`f16_routed_tiles_gpu_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2800) 与 [`moe_prep_and_narrow_f16_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2843) 直接在 GPU 上按专家聚合命中的 `(token, slot)` 对、生成固定槽宽的 `moe_tiles_` 调度表并将激活转换为紧凑 FP16，**全程零 Host D2H 同步**（且同一层的 `gate_exps/up_exps` 与 `down_exps` 共享同一次构建的 `moe_tiles_`）。

### 5.2 预填与解码的差异化瓦片几何（Asymmetric MoE Kernels）

| 场景与批次规模 | 激活稀疏特征 | 核心算子（[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)） | 瓦片槽宽 / 线程数 | VGPR / LDS / 驻留 | 解决的核心矛盾 |
|---|---|---|---|---|---|
| **长预填 `T >= 1024`**<br>（SP2 每卡 `T0 = 2048`） | `2048 × 16 = 32,768` 次专家命中，热门专家命中高达 `150–300+` 行 | Gate+Up: `routed_f16_160_512_kernel<Q4K>`<br>Down: `routed_f16_160_dn_2wg_kernel<Q6K>` | **`160` slots**<br>GU: `1024` 线程<br>DN: `512` 线程 | GU: `186 VGPR, 46.7KB` (1 WG/WGP)<br>DN: **`168 VGPR`, 46.7KB (2 WGs/WGP)** | 160 行大槽宽将热门专家权重重复读取次数砍掉 25%+；Down 核压至 168 VGPR 解锁双 WG 隐藏 `Q6_K` 解码延迟 |
| **解码 / 投机验证 `T = 2..64`**<br>（如 `6×48K` `T ≈ 20..23`） | `20 × 16 = 320` 次命中分散在 ~180 个专家上，**单专家仅命中 `1–4` 行**！ | Gate+Up & Down:<br>**`routed_f16_small512_kernel`** | **`16` slots**<br>`512` 线程 | **`98–124 VGPR`**<br>**`8.2–8.5 KiB` LDS**<br>**3 WGs/WGP (48 waves)** | 旧 128-slot 核 97% 槽位是零填充且仅 1 WG/WGP（耗时 `58.9 ms`）；16-slot + 8.5KB LDS + `Q6_K` 预取将驻留翻 **3 倍**，单轮直降 **`-10.7 ms`** |

### 5.3 已验证的负结果（Step 23）：中批次小瓦片 MoE 是带宽受限，而不是占用率受限

`T = 64` 到 `T = 512` 之间有一个很诱人的工作点：大到 `16`-slot 解码瓦片看起来浪费，小到 `160`-slot 预填瓦片看起来过度配置。Step 23（`v0.5.1` · `b73-step23-ttft2`）尝试把 `hy4_f16_routed_coalesced_16/32` 扩展到 `T = 65..255`（非 SP2）与 `T <= 512`（SP2）来填补这段。

1. **尝试了什么**：把中批次 MoE 改走小合并瓦片，依据是 `T = 72..504` 时每个热门专家只有 `1–4` 行命中，`128`-slot 瓦片会有一大半是零填充。
2. **实测结果**：同启动 ABBA 在整个 `T = 65..512` 窗口（含非 SP2 与 SP2 形状）退化 **`+2.1% .. +12.3%`**。
3. **为什么会退化**：这个批次区间下的 MoE 是 **LPDDR5X 专家权重带宽受限**。一个 `128`/`160`-slot 瓦片对每个**活跃**专家的 `gate/up/down` 权重**严格只读一次**，把填充代价在那一次遍历里吸收掉；把同一批热门专家拆到多个小瓦片上，会让每个小瓦片各自重读自己的权重块，浪费的 WMMA 行数下降，但权重总流量按瓦片数成比例上升。
4. **决策**：干净回滚——Step 23 没有保留任何 `hy4_f16_mm.hip.cpp` 模板或分派阈值改动，Hy4 LLM 的 `24/24` 个 `.hip.cpp` 设备目标文件保持 `b72` 的 `.text` 段。
5. **可复用结论**：`T = 512` 以下，瓦片宽度是在与专家权重重读次数做交换，而重读永远不划算；只有当替代方案不会成倍放大权重流量时（例如 `16`-slot 解码瓦片，它赢在解码本身就是按 token 流式读权重），降低填充浪费才有意义。

### 5.4 专家加权归约消除 64 位除法
- [`moe_wsum_16x1536_fast_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L209)（`69–77 VGPR, 0/0 spill`）：针对 Hy4-Flash 固定的 `n_used = 16, latent = 1536` 模板特化，用 `uint4`（每次 4 个 FP16/FP32）向量化流式加载并编译期展开 16 路乘加，彻底消灭通用核中的 64 位整数除法/取模指令。

---

## 6. 混合注意力（30 层 SWA + 12 层 Sparse MLA）与寄存器级 Indexer

Hy4-Flash 采用 30 层滑动窗口注意力（SWA，`window = 512`）与 12 层带稀疏池化选块器的多头潜在注意力（Sparse MLA，`kv_lora = 512, rope = 64, top_k = 2048, kpool = 4`）交替堆叠。

### 6.1 `absorb_q_128x512_kernel`：单次流式读取完成矩阵吸收 + 精确 RoPE
- 位于 [`hy4_proj_gemm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_proj_gemm.hip.cpp#L603)（`174 VGPR, 40 KiB LDS, 0/0 spill`）。
- **优化前痛点**：`wq_b` 产出的 `b_q_` 高达 `67.1 MB`，若拆成 `split_q` -> `rope` -> `absorb_q(wk_b)` 三个核，不仅多两次全局显存读写，分列启动还会重复读取 `b_q_`。
- **融合思路**：单个 1024 线程 WG 一次包揽某一个注意力头在 `128` 个 token 上的 **全部 `512` 维 `kv_lora` 吸收列 + `64` 维非 fast-math RoPE 旋转**，中间转置完全在每个 Wave 独立的私有 LDS 切片内完成（消除尾同步屏障），直接向显存写出紧凑 FP16 吸收查询张量。

### 6.2 SWA 注意力：预填 `SwaPrefill128Kernel` 与解码零溢出 `kSplitD = 8`
- **大块预填（`T >= 512`）**：[`SwaPrefill128Kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L1310)（`192 VGPR, 59,136 B LDS, 0/0 spill`）使用 1024 线程单 WG 并行计算 **`16 queries × 8 GQA heads = 128` 行查询**（共享同一段 `512 + 16` 滑动窗口 KV 环缓冲），通过跨步软件预取（stride prefetch）与消除冗余 `s_barrier` 直接产出 FP16 输出。
- **小批解码（`1 <= T <= 64`）**：在 [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L111) 中将 `use_b3` 门槛下探至 `T >= 1`，废除原 `kSplitD = 4`（`256 VGPR, vsp = 10` 溢出！）旧分支，统一走 **`kSplitD = 8`（`185 VGPR, 0/0 spill`）** 核。

### 6.3 Sparse MLA 与寄存器驻留 Indexer 剪枝
1. **预填满驻留 `MlaPrefillFastKernel`（[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L1096)）**：
   - 传统 FlashAttention/MLA 核把稀疏收集来的 KV tile 先写入 LDS `kt`（占 `18.7 KiB`），既耗 LDS 又要在每次迭代插入两次全 WG `s_barrier`。
   - `MlaPrefillFastKernel` 改为 **寄存器直装稀疏 KV + 下一轮索引地址提前预取**，并将归约缓冲缩小为 **Wave 私有 `ws[kSplitD]`**（消除内循环跨 wave 同步），LDS 压至仅 **`10,240 B`**、VGPR `167`，配合 `__launch_bounds__(256, 4)` 达到 **4 WGs/WGP = 32 waves/WGP** 高并发驻留。
2. **多流并发解码 `use_dec_batch_split8`**：
   - 对 `17 <= T <= 64` 保持 `PickMlaSplits -> n_splits = 4`（启动 `84..192` 个 `183 VGPR` 零溢出 WG 铺满 20 WGP），再由轻量 [`MlaSplitCombineF32`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L877) 按精确 Log-Sum-Exp 合并。
3. **寄存器常驻 Indexer 选块 `prune_exact_reg_kernel<kMulti>`（[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp#L3126)）**：
   - 12 层稀疏层需在数万个历史池块中精确打分选出 `top_k = 2048` 个上下文位置。`prune_exact_reg_kernel`（`190 VGPR, 4,096 B LDS, 0/0 spill`）将 `128` 维查询向量 `iq` 全程锁在寄存器中，并以 `kGroup = 2`（`next_lo`）双缓冲软件预取 FP16 池化键，覆盖单流树验证与多流并发解码。

---

## 7. 超连接残差流（iHC）、通信 Stage 自清零与胶水核消除

在 42 层深度网络中，“小算子胶水层”（Norm、残差、门控、跨机打包清零）的累计延迟和带宽往往超过核心矩阵乘本身：

1. **4 轨超连接一步融合 `hc_step_fused_1024_kernel`（[`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L2612)）**：
   - Hy4-Flash 主干残差流宽度为 `hc_mult × hidden = 4 × 3072 = 12,288` floats/token。每经过一个 Attention 或 MoE 子层，若分步执行 `FP16 peer 求和` -> `post_norm` -> `hc_post_mix` -> `hc_reduce` -> `下一子层输入 rms_norm + FP16 量化`，每层要对 `12,288` 维状态反复读写显存 4–5 次。
   - `hc_step_fused_1024_kernel`（每 token 1 个 1024 线程块，仅 **`13–19 VGPR`、`1.3 KiB` LDS、`0/0` spill**）将上述 **5 个步骤融合在单次核函数生命周期内**，直接吐出下一层可直接喂入 WMMA/NPU 的 FP16 归一化激活。
2. **TP2 RDMA Stage 自清零免 `hipMemsetAsync`（[`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L1931-L2115), [#L2829-L2945](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L2829-L2945)）**：
   - USB4 RDMA 轮询线程通过设备侧打包核（`hy4_stage_partial_f16_kernel`）最后一个完成 WG 写出的 `ready` 序号感知数据就绪。原实现每次交换前需调用 `hipMemsetAsync(arrivals, 0, 4)` 清零计数器（每轮解码高达 ~95 次 HIP 驱动提交）。
   - 优化后：当 `gridDim.x == 1` 时跳过原子计数直接 `__hip_atomic_store(&ready, val, __ATOMIC_RELEASE)`；当 `gridDim.x > 1` 时，由原子递增拿到 `gridDim.x - 1` 的**最后一个 WG 先将 `arrivals` 归零，再 `RELEASE` 写出 `ready`**，实现零 `hipMemsetAsync` 循环自清零。

---

## 8. 投机解码专属算子栈：DFly2 扩散草稿器与零 DRAM 词表头归约

投机解码的黄金法则是：**草稿器（Drafter）的一切算子近似与压缩都只影响“猜中率”，只要主干验证头 `TargetHead()` 保持 `Q8_0` 严格校验，最终输出分布就 100% 数学无损**。

### 8.1 词表输出头（`120,832 × 3072`，TP2 每卡 `60,416` 行）双轨算子设计
词表头是单步解码读取字节数最大的单一矩阵：

1. **草稿器专用 `Q4_K` 镜像头 + `head_q4k_gemv_kernel`（Step 14，[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L3644)）**：
   - 启动期由设备核 [`Hy4QuantizeQ8_0ToQ4KKernel`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L910) 在 GPU 上把半词表草稿头镜像量化为 `dfly_head_q4k_`（每槽访存从 `98.5 MB` 砍半至 **`52.2 MB`，`-47%`**）。
   - 针对草稿槽位 `tokens = 1..6` 极瘦形状，摒弃 `240+ VGPR` 的 WMMA，设计 **`head_q4k_gemv_kernel<kCols, kTop2>`**：每 Wave32 合并读取 1 行词表，在寄存器与 `512–4,096 B` 小 LDS 内直接完成 **Top-1 `argmax`（多流批量草稿）或 Top-2 + 局部 Softmax 概率（单流树草稿分支判据）**，仅用 **`49–76 VGPR`（`24–32 waves/CU`）**。
2. **主干验证零 DRAM 落盘 `head_argmax_quant_wmma_kernel`（Step 6，[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L3396)）**：
   - 主干验证 `T = 2..64` 行时坚守 `Q8_0` 精度。每个 WG 用 WMMA 在寄存器中算出 `[16, 64]` 词表分块 logit 后，**不向 DRAM 写出 `[T, 60416]` FP32 Logits（省去每轮 `23 MB` 显存写读）**，直接在片上用 `ds_bpermute` 归约出块内 `(max_val, best_id)`，再由二级微归约核 `head_argmax_reduce_kernel` 产出每行 Top-1（仅在语法约束 `json_schema` 或随机采样 `need_full_logits` 时才走全量写回路径）。

### 8.2 DFly2 5 层块扩散草稿器的算子级瘦身
1. **`DflyMlaBlockKernel`（[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L1829)，`177–178 VGPR, 0/0 spill`）**：利用同一扩散块 8 个草稿位置共享同一组历史稀疏 KV 索引（`dfly_taps`）的结构，单 WG 以 WMMA 并行计算 `8 tokens × 4 heads = 32` 行查询并直接流式解包主干 FP16 KV Cache，省去显式 `dfly_gather_half` 搬运。
2. **`dfly_residual_norm_f16_kernel`（[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L684)，`30–32 VGPR`）**：单核融合 `AllReduceDeferAdd` 跨机求和 + `post_proj_norm` + 残差写回 + 下一层 FP16 RMSNorm，覆盖全部 10 处层间过渡。
3. **跨会话特征准备 `18 -> 2` 核融合 + 锁页单次异步 H2D（Step 15，[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L1001-L1092)）**：
   - [`dfly_fuse_prep_batch_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L1001)（`9 VGPR`）与 [`dfly_fuse_gate_batch_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L1032)（`9 VGPR`）通过设备端 `spec_h` 指针表一次性处理全部 6 个并发会话，配合锁页缓冲 `hipMemcpyAsync` 将 `[dfly-batch]` `fuse` 主机停顿从 `0.48 ms` 压至 **`0.06 ms`（`-87.5%`）**；
   - 结合全槽位单往返 `AllReduce`（将词表 Top-1/Top-2、置信度 `dfly_conf_w_` 以及单流 Rank-0 神经-符号 3-gram PLD 候选树分支打包进同一帧），实现草稿同步零冗余往返。

---

## 9. 突破 118W GPU 功耗墙：XDNA2 NPU 88 算子异构卸载与桥接核

当 GPU 算子在持续预填下触及 `118 W` SMU 锁频屋脊线（`~1,385 tok/s`）后，同一颗 Strix Halo 上的 **50-TOPS XDNA2 NPU（`RyzenAI-npu5`）** 成为唯一无需动主干量化即可突破物理上限的正交算力源。

```mermaid
sequenceDiagram
    autonumber
    participant GPU as "gfx1151 GPU Stream"
    participant Host as "WB Coherent Staging (4-Thread Copy)"
    participant NPU as "XDNA2 NPU (88-Op 2.00 GiB Arena)"

    Note over GPU,NPU: 启动期: hy4_npu_encode_q8_weights_kernel 将 88 个 Q8_0 矩阵 (42x attn_gate + 4x engram_kv + 42x wo) 编码上传至 NPU
    GPU->>Host: hy4_npu_pack_a_f16_kernel 打包输入激活至 WB 锁页内存
    par GPU 并行计算主干注意力 / SWA 下半块 / wv_b / 尾解码行
        Note over GPU: SwaPrefill128 / MlaPrefillFast / wv_b / Decode Tail Rows
    and XDNA2 NPU 异步执行 bfpgemm 块浮点矩阵乘
        Host->>NPU: 4 线程 ParallelMemcpy (>=2 MiB) + 缓存指令事务提交
        NPU-->>Host: 输出 BF16 瓦片结果至 Coherent BO
    end
    Host->>GPU: hy4_npu_attn_gate_epilogue_f16_kernel / hy4_npu_linear_epilogue_f32_kernel 解包融合门控或残差
```

### 9.1 GPU 侧桥接核设计（[`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp)）
- **启动期权重编码**：[`hy4_npu_encode_q8_weights_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp#L54) 在 GPU 上毫秒级将 GGUF `Q8_0` 权重无损转换为 XDNA2 AIE2P `bfpgemm` 所需的块浮点瓦片布局（42 层 `attn_gate` + 4 层 `[15360, 1536]` `engram_kv` + 42 层 `wo` = **`2,045.25 MiB`**，卡在 `2 GiB` 硬件池上限之内，`~430 ms` 完成上传）。
- **运行期超轻解包融合核**：[`hy4_npu_attn_gate_epilogue_f16_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp#L183) 与 [`hy4_npu_linear_epilogue_f32_kernel`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp#L243)（仅 **`8–19 VGPR, 0/0 spill`**）在一次访存内同时完成 NPU BF16 瓦片重排解包 + Sigmoid 门控相乘（或 Bias / FP16 原地残差累加 `hy4_add_f16_inplace_vec8_kernel`）。

### 9.2 三个关键工程细节
1. **双 IOMMU 硬件雷区规避**：在 Strix Halo（Family `1Ah` Model `70h`）上对 XRT NPU BO 直接调用 `hipHostRegisterMapped` 虽能免拷贝跑出 `1,485 tok/s` 峰值，但 `amdgpu` GPUVM 与 `amdxdna` SMMU 并发访问同一物理页会偶发 Data Fabric `MC28` MCE。改用 **Write-Back 缓存 `hipHostMallocCoherent` + 4 线程并行 `memcpy`（`>= 2 MiB`）**，既彻底避开 WC 非缓存内存 CPU 读仅 `2 GB/s` 的陷阱，又实现连续数万轮压测 **100% 零硬件异常**。
2. **输入空间 Engram Reduce-Scatter + NPU 卸载**：利用 TP2 双机 `b_engram_rows_` 列互斥性质，先对 `[T, 1536]` 输入做 FP16 Reduce-Scatter（跨机流量从 `251.7 MiB` 骤降至 **`25.2 MiB`，压缩 `10×`**），再将 `[15360, 1536]` `engram_kv` 丢给 XDNA2 后台异步算完。
3. **混合预填 `T = 516`（`512` 预填 + `4` 解码）异构拼图（Step 15）**：放开 `512` 行单 band NPU 门槛并固定 `min_slice_out_rows = 1024`，让前 `512` 行预填走 XDNA2 NPU、末尾 `4` 行活跃解码走 GPU，同时避免 `wv_b + attn_gate + wo` 被切 3 片重读权重，混合预填吞吐较 `b62` 提升 **`+46.0%`（达 `1,109.6 tok/s`）**。

---

## 10. 视觉 ViT WMMA 内核工程：`Bf16GemmWmmaHy4` + `64×64` `exp2f` `FusedAttentionHy4Wmma`

SigLIP ViT（`mmproj-Hy4-flash-bf16.gguf`，`1.0 GB`）与 LLM 主干跑在同一块 `gfx1151` 上，全程 `BF16`；但它的算子画像与 LLM 完全不同：每张图只有少数几个固定、稠密的 `BF16 × BF16 -> F32` 形状。Step 22（`b72-step22-ttft`）用 [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) 里的两个手写 WMMA 核替掉了库调用；Step 23（`v0.5.1` · `b73-step23-ttft2`）进一步用 §10.5 的 `256×64` V3 设计替掉了注意力核。

### 10.1 根因：`hipblasGemmEx` 静默回退到标量 FMA

1. **现象**：`1024×1024` 输入下 ViT 单独就烧掉 `1,244.9 ms` GPU 核时间；`2048×2048` 下高达 `7,774.2 ms`——远超 FLOP 数对应的 Matrix Core 预算。
2. **`rocprofv3` 定位**：每一处 `hipblasGemmEx(BF16 × BF16 -> F32)` 实际落到 **`Cijk_..._ISA000_..._FMA_MT64x32x8`**，即通用**标量 FMA** 核，没有任何 `v_wmma` 指令。ROCm 7.2.4 在 `gfx1151` 上没有这些形状的调优 `BF16` 解，于是直接调了汇编（`ISA000`）回退实现，而不会报“不支持”。
3. **代价**：`111` 次 GEMM 在 `1024×1024` 下耗 `894.9 ms`、`2048×2048` 下耗 `3,369.4 ms`，远低于可达 Matrix Core 速率。该陷阱对 `hipblasLt` 同样成立：在 APU 上**必须先看 `rocprofv3` 里实际派发的核名，再相信库 GEMM**。

### 10.2 `Bf16GemmWmmaHy4`：`128×128×32` BF16 WMMA GEMM

1. **瓦片几何**：`128×128×32` 宏瓦片（每个 LDS 填充阶段在 `K` 上走 4 个 `16×16×16` WMMA 步），尺寸使单 WG 在 `20 KiB` LDS 预算下保持 **3 WGs/WGP** 驻留。
2. **`80 B` 无 bank 冲突 LDS 步长**：`BF16` 的 A/B 暂存板按 `80 B`（`40` 个半字）步长填充，正好对上 `32` bank × `4 B` 的 LDS 布局，使每 lane 的 `uint4`（`128-bit`，`8` 个半字）读在整个 wave 内不会出现两个 lane 落入同一 bank 组。
3. **`uint4` 全局加载 + `wmma_f32_16x16x16_bf16_w32`**：`128-bit` 合并读喂瓦片，累加保持在 fragment 内 `F32`，因此 ViT 输出分布相对参考 `hipBLAS` 路径不变。
4. **ELF 审计**：**`VGPR = 138, SGPR = 20, LDS = 20480 B, SCR = 0, VSP = 0, SSP = 0`**——`138 VGPR` 位于 `129..170` 带（12 waves/SIMD），`20 KiB` LDS 保持每 WGP `3` 个并发 WG。
5. **结果**：`111` 次 GEMM 在 `1024×1024` 下 **`894.9 -> 146.9 ms`（`6.09×`）**，`2048×2048` 下 **`3,369.4 -> 605.8 ms`（`5.56×`）**。

### 10.3 `FusedAttentionHy4Wmma`：`64×64` 瓦片、Q 驻留寄存器、`exp2f`、全展开

1. **瓦片与波数**：`64×64` KV 瓦片 + **4 waves / 128 线程**，softmax 行归约变成纯波内 `__shfl_xor` 蝶形归约，内循环再无跨波屏障。
2. **Q 全程驻留寄存器**：当前行块的 query 在整个 KV 遍历期间都留在寄存器里，既省掉 LDS 往返，也省掉它的 bank 压力。
3. **K/V 共用 `uint4` union LDS**：K 与 V 共享同一块 16 B 对齐的 union 板，并以 `uint4` 读取，减少一份 LDS 分配并保证 `ds_read_b128` 对齐访问。
4. **以 2 为底 `exp2f` softmax**：把缩放比例折进 `log2(e)` 常数，指数变为单条 `exp2` 指令，而不是 `exp` + 乘法。
5. **`SCR = 80 -> 0`**：概率向量 `prob_reg[32]` 改为**完全展开**，编译器不再把部分索引数组降级到 scratch（此前 `SCR = 80`）。最终 ELF：**`VGPR = 179, SGPR = 22, LDS = 28928 B, SCR = 0, VSP = 0, SSP = 0`**。
6. **结果**：`27` 次注意力调用在 `1024×1024` 下 **`284.5 -> 184.6 ms`（`1.54×`）**，`2048×2048` 下 **`4,142.9 -> 2,854.6 ms`（`1.45×`）**。

### 10.4 端到端效果与门禁

| 阶段 | `1024×1024` | `2048×2048` |
|---|---:|---:|
| ViT GPU 核总耗时（全部核） | **`1,244.9 -> 389.3 ms`（`3.20×`）** | **`7,774.2 -> 3,716.3 ms`（`2.09×`）** |
| 端到端多模态 TTFT（同启动 ABBA，输出 100% 一致） | **`2,099.3 -> 1,312.0 ms`（`-37.5%`）** | **`10,692.7 -> 6,514.6 ms`（`-39.1%`，`-4.18 s`）** |

- **图文混合**：同一 ABBA 轮次中 `1024×1024 + 2K` 文本预填 TTFT **`3,358.8 -> 2,581.2 ms`（`-23.2%`）**。

- **精度门禁**：[`check_vit_parity.py`](../../benchmarks/check_vit_parity.py) 对参考 ViT 给出 `cos = 0.999965–0.999967`，**0 个 NaN**，换行 token 逐位一致。
- **无损契约**：仅 ViT 路径变动，`156.8 GiB` 主干、`TargetHead()` 与贪心哈希（`4/4` 精确）均未动，全协议门禁保持 **`49/49 PASS`**。
- **可复用结论**：在 Strix Halo 上，凡是固定形状 `BF16` GEMM 被库派发到 `..._ISA000_..._FMA_...`，就应改用手写 WMMA 核配无 bank 冲突 LDS 步长；GEMM 上是数量级收益、注意力上仍有 `1.5×`，而审计成本只是一次 `rocprofv3` 采样加一次 ELF 检查。

### 10.5 `FusedAttentionHy4WmmaV3`（Step 23, `v0.5.1`）：`256×64`、分数零 LDS 往返、每 K 瓦片仅两次屏障

V2 相对标量回退已是 `1.54×`，但 `rocprofv3` 仍显示它是 ViT 的耗时主导（占 `2048×2048` ViT 预算的 `76.8%`），因为有三处自己造成开销：每 K 瓦片一次 `16 KiB` `p_lds.f32` 分数往返、为 softmax 矩量单开的 `stats` LDS 板、以及每 K 瓦片 `5` 次 `__syncthreads()`。Step 23（`v0.5.1` · `b73-step23-ttft2`）在 [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) 里把它重写为 `FusedAttentionHy4WmmaV3`（`kV3Queries = 256`、`kV3Threads = 512`）：

1. **`256×64` 瓦片、每 WG 16 waves / `512` 线程**：单个 workgroup 覆盖 `256` 行查询 × `kKeys = 64` 的 KV 瓦片；`16` 个 wave 把每瓦片仅剩的 **2 次** `__syncthreads()`（V2 为 `5` 次）分摊到 4 倍的查询行上，且每 CU 一个 WG 让同一 KV 瓦片为四分之一查询复用，查询侧的全局 K/V 流量减半。
2. **QK 分数全程留在 VGPR**：无 `p_lds.f32`、无 `stats` LDS。行最大值变成每瓦片一次 **宽度 16、共 4 条 `__shfl_xor` 掩码蝶形归约**（V2 每行由 2 个 lane 串行做 32 次 `exp2f` + 32 次 BF16 转换），每 lane 的部分分母**只归约一次**，在 epilogue 里完成。
3. **`Exp2Fast` + `PackBf16Pair` 波内转置**：概率由 `Exp2Fast`（`v_exp_f32` 内联汇编）产生、由 `PackBf16Pair` 按就近偶数舍入打包进波私有 `sP[16][16][24]`（`12,288 B`）瓦片，再由 `P×V` 只凭一次 `__builtin_amdgcn_wave_barrier()` 直接读取——**P×V 阶段零 `__syncthreads()`**。
4. **ELF 审计**：**`VGPR = 242, SGPR = 23, LDS = 35,072 B, SCR = 0, VSP = 0, SSP = 0`**（`242 VGPR` 落在 `193..256` 的每 WGP 单 WG 带，`35,072 B` LDS 也印证了设计上的 `1` WG/CU）。V2 仍为 `179 / 28,928 / 0 / 0 / 0`，`Bf16GemmWmmaHy4` 为 `138 / 20,480 / 0 / 0 / 0`，标量 FMA 回退为 `154 / 27,392 / 0 / 0 / 0`，Hy4 LLM 的 `24/24` 个设备目标文件未动。

| `rocprofv3`，`27×` 次 ViT 注意力 | `1024×1024` | TFLOPS | `2048×2048` | TFLOPS | 相对 V2 | 相对标量 |
|---|---:|---:|---:|---:|---:|---:|
| **`FusedAttentionHy4WmmaV3`**（`256×64`） | **`114.1–116.7 ms`** | **`18.1`** | **`1,756.7–1,759.3 ms`** | **`19.0`** | — | — |
| `FusedAttentionHy4Wmma` V2（`64×64`） | `185.2–187.8 ms` | `11.2` | `2,806.5 ms` | `11.7` | **`1.61×` / `1.60×`**（`-1.05 s`） | — |
| 标量 FMA 回退 | `267.6–268.1 ms` | `7.7` | `4,117.9 ms` | `8.1` | — | **`2.31×` / `2.34×`** |

- **精度**：`cos = 0.9999697, rel_l2 = 7.88e-3, 0 NaN`（`1024×1024`）与 `cos = 0.9999676, rel_l2 = 8.11e-3, 0 NaN`（`2048×2048`）；`992×992` 尾部不满瓦片为 `cos = 0.9999625, 0 NaN`。
- **ViT 核总耗时**：**`7,774.2 -> 3,716.3 -> 2,522 ms`**（`b71 -> b72 -> b73`，整体 **`3.08×`**），注意力占比从 `76.8%` 降至 `69.6%`。
- **端到端 TTFT（同启动 ABBA）**：`1024×1024` 纯图像 **`2,214.6 -> 1,376.9 -> 1,323.8 ms`**（相对 V2 `-3.9%`，相对 `OFF` **`-40.2%` / `1.67×`**）；`1024×1024 + 2K` 文本 **`3,687.8 -> 3,578.1 ms`**（`-3.0%`）；`2048×2048` 纯图像 **`10,835.2 -> 6,637.1 -> 5,604.4 ms`**（相对 V2 `-15.6%`，相对 `OFF` **`-48.3%` / `1.93×`**）。
- **逃生开关**：`HY4_NO_STEP23`（整个步骤）、`HY4_NO_STEP23_VITV3`（仅 V3 -> V2），或 `/tmp/hy4-no-step23*` 哨兵文件。
- **可复用结论**：这次收益来自消除**数据往返**而不是增加 wave 数——把 softmax 分数当作寄存器状态、给每个 wave 一份私有概率瓦片，同时拿掉了 LDS 板和屏障计数，这也是为何 `256` 行瓦片能在发出同样 WMMA 指令的前提下胜过 `64` 行瓦片。

### 10.6 Step 24（`v0.5.2`）—— 视觉**体验**：`256 MiB` 嵌入 LRU、锁步多图 TP2 数据并行与 `16,384`-patch 工作池

Step 23 把 ViT 核做完了；Step 24 让这个核在不需要跑的时候**根本不跑**，在必须跑的时候**每机每图只跑一次**。

1. **跨请求 `256 MiB` 嵌入 LRU**（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）：整图 ViT 输出被记入上限 `kEmbedCacheMaxBytes = 256 MiB` 的设备字节 LRU，且**与 KV 前缀缓存解耦**——Agent 重发同一张截图、或请求的 prompt 已被 KV 驱逐，都仍然命中。一次命中只需 `1.3–5.2 ms` 且 **0 次 GPU 发射**（对比 `27` 次注意力 + `111` 次 GEMM 派发）。
   - 键是对重采样像素缓冲、`(width, height, pixel_bytes)`、适配层 `output_width` 与 **全部四个 ViT 分派开关**（`use_wmma_gemm`、`use_wmma_pv`、`use_wmma_v3`、`use_wmma_v35`）做 `sha256`。因为缓存只是纯函数的备忘，A/B 切换开关绝不可能返回另一条路径产生的嵌入；预留的 V3.5 开关被刻意放进键里，使重新启用该实验时绝不可能复用 V3 的嵌入。
   - 带观察器（需要逐阶段 trace，必须看到每一次核运行）时跳过缓存；单条嵌入若超过整个预算则永不缓存（否则会先淘汰全部、再淘汰自己）。
2. **锁步多图 TP2 数据并行 ViT**（`EncodeImagesDataParallel`，[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）：Step 24 之前双机都对**每一张**图做完整编码，`N` 图请求每卡要付 `N` 次；现在 Rank 0 编码一对中的偶数图、Rank 1 编码奇数图，各自把嵌入按 `<= 24 MiB` 分块跨 RDMA 窗口交换（`comm_->ExchangePartial`）。
   - **从结构上不可能死锁**：配对列表仅由 prompt 布局与会话编码状态推导（双机一致），双机都按“一对里**较大**那张的字节数”推进，使块数逐位对齐，并且每一对都**完整**执行分块交换——即使某机已缓存对端图也照旧收发，因为跳过任何一次集合通信就是把锁步双机拖入超时的唯一方式。
   - **尺寸不对称用填充而非特例**：较小的一方一次性清零一个 `chunk_bytes` 填充缓冲并复用于尾部各块；若整块完全落在本机嵌入内，则直接交出活指针、零拷贝。
   - 交换后双机各把对端嵌入插入自己的 LRU（`AllocateEmbedding()` + `CacheEmbedding()`），于是后续块与同像素重编码都能在任一机上命中。
3. **`kWorkspacePoolMaxPatches`：`8192 -> 16384`**：`2048×2048` 图（`16,384` patch）过去会落空 Step 21 的工作池，每次调用要付六次 `hipMalloc` + 一次 `hipHostMalloc` + 一次**同步** H2D 上传 + 六次 `hipFree`。`CachedBuffer::Ensure()` 仍是惰性增长，因此 `1024×1024` 永不触碰更大缓冲。
4. **`FastUploadPool` 逐工作线程 `worker_scratch`**：`UploadExpertCols` 过去每 `~32 MiB` 块新分配一个 `~2 MiB` 向量——整个 `LoadWeights()` 约 **`7,200` 对 `mmap`/`munmap` 与约 `3.6M` 次 minor fault**。`ParallelForIndexed` 现在给每个参与者（工作线程 `wi`，调用线程取 `workers.size()`）一个稳定槽位并复用该线程缓冲。

| Step 24 视觉（同启动 ABBA） | `OFF` | `v0.5.2` | 变化 |
|---|---:|---:|---|
| `1024×1024` ViT 预填，KV 缓存 MISS（仅嵌入 LRU） | `1,260.3 ms` | **`962.2 ms`** | **`-298.1 ms` / `-23.7%`** |
| `2048×2048` ViT 预填，KV 缓存 MISS（仅嵌入 LRU） | `5,395.7 ms` | **`2,907.0 ms`** | **`-2,488.6 ms` / `-46.1%` / `1.86×`** |
| `2×1024²` 多图，**LRU OFF**（仅数据并行 ViT） | `2,217.7 ms` | **`1,894.5 ms`** | **`-323.2 ms` / `-14.6%`** |
| `1024² + 512²` 尺寸不对称，**LRU OFF** | `1,437.4 ms` | **`1,391.3 ms`** | **`-46.1 ms` / `-3.2%`** |
| `2×2048²`（`2` 块共 `8,320` tok），**LRU OFF** | `10,767.3 ms` | **`8,240.4 ms`** | **`-2,526.9 ms` / `-23.5%`** |

- **精度**：上表每一对 ABBA 均 `exact_match=True`；LRU 与数据并行只改调度，不改数值。
- **逃生开关**：`HY4_NO_STEP24`（整步）、`HY4_NO_STEP24_VITPOOL`、`HY4_NO_STEP24_VITCACHE`、`HY4_NO_STEP24_IMGDP`，或 `/tmp/hy4-no-step24`、`/tmp/hy4-no-step24-vitpool`、`/tmp/hy4-no-step24-vitcache`、`/tmp/hy4-no-step24-imgdp` 哨兵文件。
- **可复用结论**：对固定形状的视觉旁路，最便宜的核就是那个**没有发射**的核。键覆盖全部派发开关的内容寻址备忘严格比核级优化更安全，因为它只会跳过“本来会复现同样字节”的工作；而备忘就位之后，只要交换能证明是锁步的，把剩下的编码拆给双机就是纯收益。

### 10.7 Step 25（`v0.5.3`）—— 单张高分辨率图 TP2 并行 ViT：每机 `8` 头、`2160 + 2144` 的 FFN 拆分与可交换 BF16 AllReduce

Step 22–24 优化的是 ViT **怎么算**，Step 25 换的是**哪台机器算**。Step 24 的数据并行摄薄的是多图成本，却帮不了**单张大图**——而这恰恰是 ViT 主导 TTFT 的请求形状：`2048²` 下单机跑完 27 层，对端一直在交换点等着。`EncodeTp2()`（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)、[`vision_encoder.hpp`](../../src/models/hy4_flash/vision_encoder.hpp)、[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）改为**层内**拆分，且仅对 `Step25TpVitMinPatches() = 8192` patch（`1536²`）及以上的图生效。`1024×1024`（`4,096` patch）仍走单机路径且**零** RDMA；多图请求仍用 Step 24 的数据并行。

1. **注意力拆分：每机 `8` 头，stride 提升为模板参数**。`kHalfHeads = 8`、`kHalfHidden = 576`（均 `% 16 == 0`，因此头边界总是落在 WMMA 瓦片边界上）。核本身唯一的改动是把输出 stride 变成模板参数 `FusedAttentionHy4WmmaV3<kOutStride>`，使 `<1152>`（整宽）与 `<576>`（半宽）作为两个独立实例编译而不是共享运行期 stride：两者均审定为 **`VGPR = 242, SGPR = 23, LDS = 35,072 B, SCR = 0, VSP = 0, SSP = 0`**，与 Step 23 的 `256×64` V3 形状完全一致。因此拆分 **不损失占用率也不产生溢出**——而这正是它值得做的唯一理由，因为一个掉了驻留档位的半宽实例会把分机换来的算力又用延迟还回去。
2. **FFN 拆分：Rank 0 取 `2160`、Rank 1 取 `2144`，合计 `4304`，两者均 `% 16 == 0`**。看上去最自然的均分 `2152 / 2152` 恰是错答案：`2152 % 16 == 8`，会破坏 `Bf16GemmWmmaHy4` 的 16 行 WMMA 对齐，把每层的一部分推到标量尾巴上。两个半份都要向上对齐到 16 的倍数是不可能的（它们必须凑成 `4304`），因此这里用 16 行的不对称换取 **100% 的 Matrix Core 覆盖**：Rank 0 算 `2160`、Rank 1 算 `2144`，两边跑的都是未改动的 Step 22 GEMM（**`VGPR = 138, LDS = 20,480 B, SCR = 0`**）。
3. **零 LDS 的拆分/合并辅助核**。`QkvSplitHalfHy4`（`VGPR = 14`）、`PackF32ToBf16Hy4`（`VGPR = 5`）、`AddBf16PairBiasResidualHy4`（`VGPR = 12`）均为寄存器/全局访存通道，`SCR = 0, VSP = 0, SSP = 0`。**不占 LDS** 是设计约束而不是巧合：ViT 的 V3 注意力核已经以 `LDS = 35,072 B` 跑到 `1` WG/CU，一个哪怕只声明一块 LDS 的辅助核都可能挤掉已驻留的 WMMA 工作组，那代价会比拆分省下来的更多。
4. **分块 BF16 AllReduce + 融合 BiasResidual，发在默认流（`nullptr`）上**。`Communicator` 有单流不变量；私有流意味着每个子层都要 flush 再重新同步，而不变量检查会把第二个流直接当成 bug。BF16 归约之所以可接受（而不仅仅是便宜），靠两个性质：
   - **零溢出**：`float(local_bf16) + float(peer_bf16)` 在 FP32 中求值，完整 FP32 指数域可用，BF16 狭窄的指数域永远不可能让和溢出。
   - **靠可交换性做到逐位一致**：IEEE-754 加法可交换，因此无论哪一半先到，`hidden` 在双机上都逐位一致——这正是拆分核在没有定义归约顺序时想要的可重现性。
   - 融合 BiasResidual 尾声在**归约后的和**上做一次偏差与残差，而不是在两个半份上各做一次（后者会把尾声翻倍，并在每机上重新引入舍入差异）。
5. **`SyncTpVitDecision`：一次 8 字节 AllReduce 保证 LRU 锁步**。`InjectImageEmbeddings` 在任何人触碰嵌入 LRU **之前**先跑一次 8 字节 AllReduce 决议，于是双机在任一方进入集合通信前就已就命中/未命中达成一致。后果：锁步 LRU 命中（`LookupEmbedding(..., tp2 = true)`）让**双机**都跳过整个 TP2 编码；而只有当一台设置 `HY4_NO_STEP25_TPVIT` 的非对称开关会被解开而不是挂死——一台命中、另一台编码，正是按机不对称的派发演变成死锁的经典路径。

| Step 25 单图 ViT（冷 ViT、LRU OFF、`cache_prompt=false`，同启动 ABBA） | `OFF`（单机 ViT） | `v0.5.3` TP2 并行 ViT | 变化 |
|---|---:|---:|---|
| `2048×2048`（`16,384` patch） | `5,514.6 ms` | **`4,769.1 ms`** | 端到端 TTFT **`-745.5 ms` / `-13.5%`**；纯 ViT **`-28.1%`（`1.39×`）** |
| `3072×3072`（`36,864` patch，2 块 `81 MiB` RDMA） | `16,933.5 ms` | **`13,351.4 ms`** | 端到端 TTFT **`-3.58 s` / `-21.2%`** |
| `1024×1024`（`4,096` patch，低于 `8192` 门槛） | `1,231.9 ms` | **`1,233.9 ms`** | **`0.0%`**——门槛以下路径未被触碰，差异属于跑间噪声 |
| 锁步 LRU 命中（`2048²`，同像素第二次编码） | `4,766.6 ms` | **`2,911.0 ms`** | 双机都完全跳过 TP2 ViT |
| 非对称开关（`Rank 0 = OFF`、`Rank 1 = ON`） | — | `5,412.2 ms`，`200 OK` | **零死锁** |

`3072²` 那一行说明交换还不是瓶颈：`36,864` patch 分 **`2`** 块即为 **`81 MiB`** RDMA，整体仍收益 `-21.2%`。`1024²` 那一行是证明门槛存在的对照组：低于 `8192` patch 时新路径从不进入，墙钟不变。

- **正确性**：`hidden` 在双机上逐位一致（BF16 半份做可交换 FP32 归约）；贪心哈希门禁保持 `4/4` 精确，即拆分只改调度、不改数值。
- **逃生开关**：`HY4_NO_STEP25_TPVIT` + `/tmp/hy4-no-step25-tpvit`（单机级关闭）、`HY4_NO_STEP25` + `/tmp/hy4-no-step25`（整步），以及用 `HY4_VIT_TP_MIN_PATCHES` / `/tmp/hy4-vit-tp-min-patches` 移动 `8192`-patch 门槛（用于在 `1024²` 上强制开启做 A/B）。
- **可复用结论**：把核拆到多机只有在**三件事**同时成立时才值得——切点对齐到瓦片，使任何工作都不掉出 Matrix Core；合并在你无法控制的归约顺序下是精确的；并且两机对“是否要进入集合通信”达成一致。`2160/2144` 拆分与 8 字节决议就是这三件事在实践中的样子；而 `2152/2152` 均分会满足第三条却同时失败前两条。

### 10.8 Step 26（`v0.6.0`）—— 十二会话融合核、`40` 核 `Q8_0` MLA KV 套件、INT8 重叠 TP2 ViT AllReduce 与 `FusedAttentionHy4WmmaV4`（`320×64`）

Step 26 同时在两个轴向改变算子**宽度**（会话数与 ViT 流量），并新增一整个核文件。以下每一项都有独立开关。

#### 10.8.1 十二会话融合核：`DflyMlaBlockKernel` 与 `dfly_slot_prep_batch_kernel`

`Hy4DflyMlaMeta` / `Hy4DflySlotMeta`（[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp)、[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)、[`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp)）从 `[8]` 拓到 `[12]`，于是融合 DFly2 块注意力路径把十二个会话保留在一次启动里，而不是退化为逐会话循环。**十行结构体宽度，零寄存器代价**：

| 核函数 | `VGPR` | `VSP` | `SSP` | `SCR` | 会话上限 |
|---|---:|---:|---:|---:|---:|
| `DflyMlaBlockKernel` | `177 / 178` | **`0`** | **`0`** | **`0`** | 至 `12` |
| `dfly_slot_prep_batch_kernel` | `13` | **`0`** | **`0`** | **`0`** | 至 `12` |

FP16 同启动 ABBA：`12×48K` **`226.9 -> 257.1 tok/s`**（`+13.3%`）、`conc 12` **`360.2 -> 385.9 tok/s`**（`+7.1%`）、`6×48K` **`182.4 -> 190.1 tok/s`**（`+4.2%`）。可复用教训：一个有界元数据数组本身就是一次派发决议——当它还是 `[8]` 时，不管池子多宽，这核实质上就是六会话核。

#### 10.8.2 `40` 核 `Q8_0` MLA KV 套件（[`hy4_mla_q8kv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp)）

以 `-O3 -g0` 且**不带** `-ffast-math` 编译；**`40/40`** 个核审定为 `VSP=0, SSP=0, SCR=0`。

1. **`Hy4Q8KvRow` = `672 B` = `42 × uint4`**：`qs[512] @ 0`、`scales[16] @ 512`（逐组 FP32）、精确 FP16 的 `kpe[64] @ 544`。相对 `1,152 B` 的 FP16 行是 **`-41.7%`**，且 `kpe` 尾巴在设计上就是逐位精确（`hy4_q8kv_test` 与 `CompactTreeKvQ8Kernel` 一并证明了这点）。
2. **`Hy4DflyMlaMeta12`** 把十二会话表带进 Q8 路径，使草稿器与主干读同一份布局。
3. **SP2 传输是不透明 `uint4`**：`sp2_kv_w = 336` 个 `__half` 单元，`336 % 8 == 0`，因此 MLA `q_pack` 的 RDMA 量降 **`-41.7%`**，而冷 `48K` 预填仍保持 **`1,539.9 tok/s`**。
4. **layout-6 检查点**加 `-q8kv` 身份后缀，并把 SWA 分量裁剪到一个活窗口（`4,607 -> 512` 行，恰为 `lo_t = max(lo, p - window + 1)`）：`50K` 检查点 `999 -> 529.3 MB`（**`-47.0%`**），`512K` 并发槽位由 `3` 升至 `5`，`50K` 磁盘恢复 TTFT **`183.0 ms`**（恢复 `172.6 ms`，`story` 哈希逐位一致 `5da759d0f79ca987`）。
5. **为何可选**（`HY4_KV_Q8=1`）：真实 harness 上 `46/49`——焦橙色 `RGB(200, 60, 20)` BMP/GIF 从 `'Red'` 翻转成 `'Rust'`，严格 `json_schema` 高思考档推理从 `673` 拉长到 `978..1,130` 字符，非 SP2 `mixed-bench` 掉 `-20%`（`939.3` 对 `1,169.3 tok/s`），根因是 `MlaPrefillQ8FastKernel` 按 `16 头 × 1 token` 分块，而 `SwaPrefill128` 是 `8 头 × 16 token`。详见 §11.1 第十二条。

#### 10.8.3 INT8 逐 group-64 重叠 TP2 ViT AllReduce（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）

| ViT TP2 交换包 | BF16（Step 25） | **INT8 逐 group-64（Step 26）** | 变化 |
|---|---:|---:|---:|
| 每 patch 字节数 | `2,304 B` | **`1,232 B`** | **`-46.5%`** |
| 载荷 | `576 × BF16` | `1,152 × int8 + 18 × FP32 缩放 + 8 B 对齐` | `16` 组、每组 `64` |

1. **`PackF32ToInt8Group64Hy4`**（`VGPR=10, SGPR=10, SCR=0`）与 **`AddInt8PairBiasResidualHy4`**（`VGPR=13, SGPR=14, SCR=0`）。
2. 尾声里的显式 `MaterializeFp32` **击穿 `-ffast-math` 的 FMA 合并**，这正是 `rank0 + rank1` 严格可交换的原因——归约张量在双机上 0 位差异，与到达顺序无关。这与 Step 25 的 BF16 归约是同一个确定性手法，只是搬到整数载荷上。
3. **两半 `StartPartial` / `FinishPartial`**：前半还在飞时后半就已打包投递；带异常排空守卫与分块回退，使部分失败退化为串行交换而不是死锁。
4. **实测**（双机 RDMA 实机、冷 ViT、LRU OFF、`cache_prompt=false`）：`2048²` `4,715.0 -> 4,445.8 ms`（端到端 **`-5.7%`**、ViT 编码+RDMA **`-15.3%`**）、`3072²` `13,506.6 -> 12,319.3 ms`（**`-8.8%`** / **`-16.7%`**）。`2048²` 发票 OCR 校验把形状、颜色、发票号、总额与行项目全部**精确**抽取（27 层嵌入 `cos = 0.9987 / rel_l2 = 5.1e-2`，BF16 为 `1.1e-2`）——这里的 INT8 是传输压缩，不是模型近似。

#### 10.8.4 `FusedAttentionHy4WmmaV4<kOutStride, 320>`

| ViT 注意力核 | 瓦片 | Waves / 线程 | `VGPR` | `SGPR` | `LDS (B)` | `SCR` |
|---|---|---:|---:|---:|---:|---:|
| `FusedAttentionHy4WmmaV3`（Step 23） | `256×64` | `16` / `512` | `242` | `23` | `35,072` | **`0`** |
| **`FusedAttentionHy4WmmaV4`**（Step 26） | **`320×64`** | **`20` / `640`** | **`217`** | **`17`** | **`38,144`** | **`0`** |

1. 每工作组 `320` 个查询行，把每瓦片两次屏障摊到比 V3 多 25% 的查询上；`20` 个 wave（`640` 线程）加上 `LDS = 38,144 B` 仍是每 CU 一个工作组。
2. **相对 V3 逐位一致**：对标量参考 `cos = 0.9999971`。
3. **`rocprofv3` ABBA 下注意力快 `7.9–8.1%`**；另两个邻近瓦片实测后被击败：`256×64` 仅 `+2.1%`、`128×64` 仅 `+4.9%`。
4. 输出 stride 仍是模板参数，所以 Step 25 的半宽 TP2 实例（`<576>`）保持自己单独编译的形状。

**逃生开关**：`HY4_NO_STEP26`（整步）、`HY4_NO_STEP26_KVQ8`、`HY4_NO_STEP26_PLD`、`HY4_NO_STEP26_CORPUS`、`HY4_NO_STEP26_WIDETREE`、`HY4_NO_STEP26_BATCH_PLD`，以及 `/tmp/hy4-no-step26*` 哨兵文件与可选的 `HY4_KV_Q8=1` / `/tmp/hy4-kv-q8` 组合。

### 10.9 Step 27–28（`v0.6.3`–`v0.6.5`，`b79`–`b81`）—— 96 行批量验证/Indexer 扩容、`batch_mode` SP2、零溢出 `routed_f16_64`/`wide`、无损 ZLIB V2 与 `4,607` 弹性视觉

Step 27 与 Step 28 聚焦**多并发 TTFT、突发预填合批与残余内核溢出清零**，全程 100% 数学无损：

#### 10.9.1 96 行批量投机校验与 Indexer 多 token 守门修复（[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)、[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)）
1. **分块 `hy4_head_argmax`（`64 -> 96` 行）**：将 `HeadArgmaxScratch::kMaxTokens`、`kMaxVerifyRows`、`kMaxBatchVerifyRows`、`kBatchMetaMaxTokens` 与 `Hy4IdxMultiMeta::tok_*` 由 `64` 扩至 `96`。为避免抬高 `head_argmax_quant_wmma_kernel` 的 LDS 或 VGPR，按 `<= 64` 行分块执行再做一次尾部全 token 归约，使全部 `head_argmax_*` 核维持 **`PRIV = 0, VSP = 0, SSP = 0`**。
2. **96 行 `SelectBatchMultiImpl` 守门**：Step 28 引入 `kPruneMaxMultiTokens = 96` 与针对 `Hy4IdxMultiMeta` 的编译期 `static_assert`，消除 Step 27 遗留的 `T = 65..96` 拦截隐患，同时审计 `hy4_indexer.hip.cpp` 全部 **`65/65`** 个核均为 **`PRIV = 0, VSP = 0, SSP = 0`**。
3. **`batch_mode` 的 `T >= 128` FP16 头与 SP2 流水**：`PrefillBatchMulti` 与 `PrefillBesideDecode` 启用 `_out_half` FP16 注意力输出（`T >= 128`）、将批处理 NPU 卸载阈值从 `512` 降至 `256`，并将 `use_sp2_pipe`（`T >= 256` 重叠 RDMA AllReduce 与计算）扩入 `batch_mode`：通过线性 `sp2_kv_all_` + 分 run SWA/MLA 散写、按 `state_runs` 精确计算 `EnsureIndexerScores`（避免混合 `512K` 与短冷突发时永久暴涨至 `2.1 GiB` 显存）及末尾 `b_hc_state_` 汇聚实现 100% 等价输出。

#### 10.9.2 零溢出 `routed_f16_64_kernel` 与无 Scratch `routed_f16_wide_kernel`（[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)）
1. **`routed_f16_64_kernel`（`KLoop<..., kLazyWeight=true>`）**：将权重块加载推迟到活跃 K 子瓦片内部，彻底消除全部 **`6/6`** 个生产 `Q4_K`/`Q6_K` 变体上原有的 **`VSP = 43..85`** 溢出（`PRIV = 0, VSP = 0, SSP = 0`），微基准逐位一致且快 **`1.23×–1.81×`**（`-28.7%..-44.8%`）。生产分派继续保留 `kind=128`（`hy4_f16_routed_coalesced`，2 WG/CU），因为 `kind=128` 在 `gfx1151` 上仍更快。
2. **`routed_f16_wide_kernel`（`__builtin_amdgcn_readfirstlane` 一致性守门）**：以严格工作组一致的 `if (t < live)` 守门替代条件分支外提，彻底清零全部 **`9/9`** 个变体的 **`PRIV = 416`**（`410` 条 scratch 指令）与 `6` 条 `-Wpass-failed=transform-warning` 编译诊断（`PRIV = 0, VSP = 0, SSP = 0`，100% 无死锁）。

#### 10.9.3 无损 ZLIB V2 视觉传输（48 KiB 快速探针）与 `<= 4,607` 弹性单块预填（[`vision_prompt.cpp`](../../src/models/hy4_flash/vision_prompt.cpp)、[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)）
1. **格式 V2（`kHy4ImageContextFormatV2 = 2`）**：对 `>= 4,096 B` 的 RGB 载荷采用 `Z_BEST_SPEED` DEFLATE 无损压缩（`2048²` 缩小 **`35.8×`**，`12.58 MB -> 351 KB`；`3072²` 缩小 **`36.0×`**，`28.31 MB -> 786 KB`）；对 `>= 256 KiB` 大图先做上/中/下 `3 × 16 KiB` 快速可压缩性探针，高熵不可压缩噪声在 `< 1 ms` 内跳过全图 DEFLATE 直接回退原始载荷（`codec = 0`）。
2. **弹性单块 `<= 4,607`**：保持 `ChunkTokens() == 4096`（`;chunk=4096` 的 L2 缓存键完全不变）并尊重显式下调的 `HY4_CHUNK_TOKENS < 4096`，同时将默认预填暂存扩至 `4,608`（`ar_chunk_floats_ = 2304 × 3072`）并将 `ElasticChunkTokens()` 限制在 `min(4608, SwaRows() = 4607)`，使冷态 `2048²` 视觉（`4,189–4,201` token）单遍 SP2 完成而非 `4,096 + ~100`（冷 `2048²` 端到端 `-124.7 ms`，`match=True`）。

**逃生开关**：`HY4_NO_STEP27*`（`_TTFT`、`_MULTIPREFILL`、`_BATCH_PREFILL`、`_MIXED_FINAL`、`_VERIFY96`、`_BATCH_HALF`）与 `HY4_NO_STEP28*`（`_BATCH_SP2`、`_ELASTIC_CHUNK`、`_VIS_COMP`、`_ASYNC_RESTORE`）及对应 `/tmp/hy4-no-step27*` / `/tmp/hy4-no-step28*` 哨兵；可选 `HY4_STEP28_BATCH_TREE=1` / `/tmp/hy4-step28-batch-tree`。

### 10.10 Step 29（`v0.7.0`，`b82`）—— `FusedAttentionHy4WmmaV5` 寄存器预取 / `seg`-major 视觉注意力与三个零溢出融合批内树核

Step 29 把内核预算花在两处仍然可见的开销上：ViT 注意力内循环的访存与 LDS bank 冲突，以及 `C=2..6` 多会话批内树校验/提交路径的发射边界。

#### 10.10.1 `FusedAttentionHy4WmmaV5` —— 8 VGPR 全局 K/V 预取、`seg`-major `sVt` 与无条件循环底部屏障（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）
1. **8 VGPR 全局 K/V 寄存器预取**：V5 把下一块 K/V 的全局读取提前搬进寄存器，置于 `P×V` 累加之前，使 MMA 发射流不再在瓦片边界等待全局访存；这部分正是相对 V4 多出的 `17` 个 VGPR。
2. **`seg`-major `sVt` 暂存**：转置 V 瓦片按 `key = tid % 64, seg = tid / 64` 写入，消除旧布局每轮暂存必然产生的 **9 路 LDS bank 冲突**。LDS 仍为 **`38,144 B`**——这是纯地址算术修复，没有多花一块共享内存。
3. **无条件循环底部 `__syncthreads()`**：把屏障改成条件式（`if (next_base < count)`）会切开 LLVM AMDGPU 循环锁存 CFG，立刻产生 **`416–440 B` 寄存器溢出（`VSP=142–143`）**；保持无条件后溢出直接回到 **`0`**（见 §11.1 第十五条证伪定律）。
4. **ELF 审计（`gfx1151`）**：**`VGPR=234, SGPR=17, LDS=38,144 B, PRIV=0, VSP=0, SSP=0`**（V4：`VGPR=217, LDS=38,144 B, PRIV=0`）。
5. **正确性**：`hy4_vision_check` 在 `992×992`、`1024×1024`、`2048×2048` 上相对 V4 均为 **0-bit diff**（`max_abs=0.000e+00`，`0 NaN`）。`rocprofv3` 测得单机 27 层 `2048²` 纯注意力核 `1,612.6 -> 1,435.6 ms`（**`-11.0%`**）；独立 `PrefTr_Q320` 微基准为 `1024²` TP2 `49.7 -> 44.8 ms`（`-9.9%`）、`2048²` TP2 `777.3 -> 671.1 ms`（`-13.7%`）、`3072²` TP2 `3,709.5 -> 3,259.1 ms`（**`-12.1%`**）。

**无污染双机实机同启 ABBA（`8/8 clean=True`、`ans='Green'`、冷 ViT、LRU OFF）：**

| 工作负载 | V4 | **V5** | 差值 |
|---|---:|---:|---:|
| `2048×2048` 冷 TTFT | `4,205.0 ms` | **`4,074.3 ms`** | 端到端 **`-130.7 ms` / `-3.11%`**（相对 `v0.4.0` 为 `-62.4%`，相对 `v0.6.5` 为 `-12.5%`；LRU 命中 `2,685.7 ms`） |
| `3072×3072` 冷 TTFT | `12,295.8 ms` | **`11,778.0 ms`** | 端到端 **`-517.8 ms` / `-4.21%`** |
| `1024×1024` | 冷 `1,215.8–1,269.5 ms` | **`917.4 ms`** LRU 命中 | 冷态区间不变 |

#### 10.10.2 三个零溢出融合批内树核（`HY4_STEP28_BATCH_TREE=1`，默认关闭）
1. **`hy4_mla_prefill_tree_multi_f16[_out_half]`**（[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)）：用一次融合发射取代逐会话串行树掩码 MLA。`MlaPrefillFastKernel<true,true>` 审计为 `VGPR=169..174, SGPR=32..40, LDS=10,240 B, PRIV=0, VSP=0, SSP=0`；稀疏 `MlaPrefillKernel<true,true,8>` 变体为 `VGPR=176..185, SGPR=28..38, LDS=27,904..37,056 B, PRIV=0, VSP=0, SSP=0`。
2. **`hy4_compact_tree_kv_batch_f16`**（[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp)）：以惰性 8 槽 `3,760 B` 元数据环把所有会话的树 KV 压缩合到一次发射，`VGPR=8, SGPR=24, LDS=0, PRIV=0, VSP=0, SSP=0`。
3. **`hy4_indexer_commit_tree_batch`**（[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)）：`store` 为 `VGPR=7, SGPR=22, LDS=0, PRIV=0`，`pool` 为 `VGPR=20, SGPR=33, LDS=2,048 B, PRIV=0`，配合惰性 8 槽 `11,872 B` 元数据环与 2 次连续 D2D `iv`/`ig` 暂存拷贝，取代逐会话指针追踪。
4. **对拍与 ABBA**：`hy4_ops_test` 的 `TestStep29BatchTreeOps` 返回 **`HY4_OPS_OK`**，融合与串行在稠密、稀疏、稠密/稀疏混合、环回绕、多层 KV 压缩与 Indexer 池提交上均为 **0-bit diff**。在前缀预热的 `C=6` 下，融合比串行树快 **`+1.4% .. +5.2%`**（`4K` 贪心 `116.5` 对 `114.9`，`4K` 采样 `79.9`（`clean=80.8`）对 `76.8`，`48K` 采样 `74.9` 对 `74.5`），但在采样故事上仍不如线性批（`4K` `-3.1% .. -4.2%`，`48K` `-5.12%`）；原因是校验行数 `T=30 -> 54` 使每次校验多花约 **`+11%`**（第十四条证伪定律）。因此它**只在可选开关打开时默认生效**，发布默认仍为关闭。

**逃生开关**：`HY4_NO_STEP29`、`HY4_NO_STEP29_MIXED_SPEC`、`HY4_NO_STEP29_MIXED_SCHED`、`HY4_NO_STEP29_SWA_TRIM`、`HY4_NO_STEP29_PERSIST`、`HY4_NO_STEP29_FUSED_TREE`、`HY4_NO_STEP29_VIT_V5`，以及对应的 `/tmp/hy4-no-step29*` 哨兵与活覆盖 `/tmp/hy4-mixed-rider-k`、`/tmp/hy4-mixed-decode-rounds`、`/tmp/hy4-persist-yield-ms`、`/tmp/hy4-prefill-slice`。

### 10.11 Step 30（`v0.8.0`，`b83`）—— `Bf16GemmWmmaHy4V2` 融合尾 ViT GEMM、零溢出 `hy4_head_top4` 与可选 Arena-2 尾核

Step 30 把内核预算花在三处还在白白支付“额外一次发射”的位置：ViT 投影的尾核、采样 Top-4 词表头，以及第二块 XDNA2 权重竞技场。

#### 10.11.1 `Bf16GemmWmmaHy4V2<VitGemmEpilogue>`—— 六种融合尾、宽度 16 的 INT8 蝶形与 `VGPR=156/180`（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)）
1. **形状与预取**：`128×128×32`、8 wave、`LDS = 20,480 B`。最后一个 K 瓦片被剥出，使其取数落到寄存器中、赶在 MMA 发射流之前；整个核**不带任何条件屏障**——在这层循环里任何条件屏障都会切开 AMDGPU 循环锁存并引入溢出（见 §10.10.1 第 3 点）。
2. **一次发射内完成六种尾**，以 `VitGemmEpilogue` 选择：
   - `kPlainF32`（0）：纯 GEMM，F32 输出。
   - `kBiasGeluBf16`（1）：`ffn_up` 偏置 + GELU，BF16 输出。
   - `kBiasBf16`（2）：仅偏置，BF16 输出。
   - `kBiasResidualF32`（3）：单机 `attn_out` / `ffn_down` 的偏置 + FP32 残差。
   - `kInt8Group64`（4）：用**宽度 16 蝶形**归约，**直接**写出 `1,232 B` 的 TP2 INT8 AllReduce 包（逐 group-64 对称，`1,152` int8 + `18` FP32 缩放 + `8` 对齐）——旧路径要把整个瓦片往 F32 全局内存跑个来回，只为再读一次给 `PackF32ToInt8Group64Hy4`。
   - `kBiasErfGeluBf16`（5）：`mm.0` 投影所需的精确 erf-GELU（那里的 GELU tanh 近似并不逐位一致）。
3. **V1 逐字节保留为回退**：`Bf16GemmWmmaHy4`、`ActivateHy4`、`BiasResidualHy4` 与 `PackF32ToInt8Group64Hy4` 全部不动，可通过 `HY4_NO_STEP30_VIT_GEMM` / `/tmp/hy4-no-step30-vit-gemm` 触达；`use_gemm_v2` 被加入 `EmbeddingCacheKey`，因此翻转开关绝不会命中陈旧缓存嵌入。
4. **ELF 审计（`gfx1151`）**：模式 `0、1、2、3、5` 全为 **`VGPR=156, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**；模式 `4`（`kInt8Group64`）为 **`VGPR=180, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**。`1,232 B` 包完全在寄存器里拼成，因此多出的 24 个 VGPR 买回的是被整个删除的全局往返。
5. **正确性**：`hy4_vision_check` 在 `992²`（`3,047,424` floats）、`1024²`（`3,244,032` floats）与 `2048²`（`12,779,520` floats）上相对 V1 均为 **`bit_diffs=0, max_abs=0.000e+00, cos=1.000000000`**。
6. **`rocprofv3`，单 GPU，`2048²`**：V1 `GEMM 558.55 ms + EPI 115.15 ms（ActivateHy4 62.70 + BiasResidualHy4 52.45）= 673.70 ms` -> V2 `GEMM 500.66 ms + EPI 0.00 ms = 500.66 ms`，即 GEMM+EPI **`-173.04 ms` / `-25.7%`**，ViT 总计 `2,179.18 -> 1,995.21 ms`（**`-8.4%`**）。在机 TP2 同启动 ABBA（冷态唯一配色 PNG，已扣除 CPU `queue_ms`）：`2048²` `4,215.7 -> 4,143.0 ms`（**`-72.7 ms`**）、`3072²` `11,563.8 -> 11,474.4 ms`（**`-89.4 ms`**）。

#### 10.11.2 `hy4_head_top4` —— `Q4_K` GEMV + WMMA 双通路与 4 步无分支交换网络归约（[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)、[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp)）
1. **三层通路，全部零溢出**：`head_top4_q4k_gemv_kernel<1,2,4,6>` 为 `VGPR=50..76, LDS=128..768 B`，负责瘦批 `Q4_K` 草稿头带宽；`head_top4_bf16_wmma_kernel` 与 `head_top4_quant_wmma_kernel` 为 `VGPR=89..129, LDS=4,608 B`，覆盖 `T >= 9` 与量化权重区间。审计 `10/10` 条目全部 `PRIV=0 / VSP=0 / SSP=0`。
2. **真正有溢出风险的是归约核**：`head_top4_reduce_kernel` 的初版用了带分支的部分排序，审计结果直接是 **`PRIV=48`**（每 lane 一段私有内存）。改成 **4 步无分支交换网络**后回到 **`VGPR=32, LDS=8,192 B, PRIV=0, VSP=0, SSP=0`**——每次比较-交换都是无条件执行，寄存器分配器无需在分支期间保住一整套发散候选集。
3. **门控**：仅在 `uses_random_sampling() && cfg.constraint == nullptr` 时进入，并通过 `SyncRank0Flag` 在 TP2 上达成一致，因此贪心与语法约束周期永不进入，零额外 RDMA、零哈希影响。`TestStep30HeadTop4` 通过 `HY4_OPS_OK`。
4. **宽树为何快不起来（512 专家屋脊线）**：宽 `N = 16, K = 6` 采样树把接受 token 提高 `+17%..+65%`、轮数砍掉 `-11%..-21%`，吞吐却持平（`32.6 -> 31.4 tok/s`），因为每条额外校验行都会拉起 `~7.5` 个新路由专家 × `41` 层 × `3.98 MB` = **每行 `+1.22 GB` LPDDR5X 读取**，即 **`+5.5 ms/行`**（`T=2: 35.3 ms`、`T=4: 45.2 ms`、`T=6: 52.0 ms`、`T=16: 58.5 ms`）。回本需要的边际命中概率是 **每节点 `> ~0.18`**，真实采样流量达不到；因此 Step 30 改为交付物理收紧后的 `TIGHT_1.0` 树：`max_nodes=5`、`max_frontier=4`、`k=3`、`root_max_gap=1.0`、`branch_max_gap=1.2`、`branch_min_accept=0.22`、`min_accept=0.32`（可通过 `/tmp/hy4-sampled-*` 活调）。同启动无语料 ABBA：`temp=0.7` `31.82 -> 32.35 tok/s`（**`+1.7%`**）、`temp=0.9` `30.94 -> 31.24 tok/s`（**`+1.0%`**），零额外内存。

#### 10.11.3 可选 Arena-2 零溢出尾核（`HY4_STEP30_NPU_ARENA2=1`，默认关闭）（[`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp)、[`npu_offload.*`](../../src/models/hy4_flash/npu_offload.cpp)）
1. **`hy4_npu_swiglu_epilogue_f16_kernel`** 为 **`VGPR=66, LDS=0, PRIV=0, VSP=0, SSP=0`**：对 NPU 返回的堆叠 `shexp`（`gate; up`）两半直接施加 SwiGLU 并输出 FP16 `mid`，不再经过一次全局内存往返。
2. **`hy4_npu_linear_add_epilogue_f32_kernel`**（`2/2` 变体）为 **`VGPR=22, LDS=0, PRIV=0, VSP=0, SSP=0`**：在同一次发射里完成 bfpgemm BF16 瓦片解包与 FP32 残差累加（`out_f32 += val`）。
3. **竞技场装配**：第二个 `<= 2 GiB` 权重 BO（`arena2_`，`1,296.00 MiB`）承载 `207` 个算子（`shexp`、`routed_up`、`wq_a`、`wq_b`），开启 `HY4_STEP30_NPU_ARENA2=1` 时在两块 NPU 上以 `286.9–299.0 ms` 上传完成、`0` 错误，且 Arena-0（`2,045 MiB`、88 算子）完全不动；保持默认**关闭**可省下 `1,296 MiB/rank`（共 `2.53 GiB`）主机内存与 `~290 ms` 首块上传延迟。
4. **诚实结论（第十七条证伪定律）**：同启动 `16K` 冷预填（`17,882` tok）下 `SHEXP_ONLY` 为 `1,515.7 tok/s`（首遍 `+0.77%`，各档 `512..2048` 热稳态净 `0.0%..+0.8%`），但 `ROUTED_UP_ONLY` 仅 `1,264.8 tok/s`（**`-15.9%`**）、`WQA_ONLY` `1,356.8 tok/s`（**`-9.8%`**，而且因 BFP16 Q-RoPE 敏感**改变了标准 `4K-64`/`4K-256` 哈希**）、`WQB_ONLY` `1,403.0 tok/s`（**`-6.7%`**）、`ARENA2_ALL` `1,328.9 tok/s`（**`-11.7%`**）。GPU 早已把 `shared_expert` 藏在 `kArLatent` RDMA 后面，且两套引擎共用同一个 `120 W` PPT 封装预算，把负载搬到侧面并不会创造余量。因此**默认关闭**，仅作可选。

**逃生开关（Step 30 默认开启轨道）**：`HY4_NO_STEP30`、`HY4_NO_STEP30_AR_F16`、`HY4_NO_STEP30_SAMPLED_TREE`、`HY4_NO_STEP30_VIT_GEMM`，以及对应的 `/tmp/hy4-no-step30`、`/tmp/hy4-no-step30-ar-f16`、`/tmp/hy4-no-step30-sampled-tree`、`/tmp/hy4-no-step30-vit-gemm` 哨兵与活调参数 `/tmp/hy4-sampled-{max-nodes,max-frontier,k,root-gap,branch-gap,min-accept}`。**可选开关（诚实门下默认关闭）**：`HY4_DFLY_Q4K=1`（覆盖 `/tmp/hy4-no-step30-dfly-q4k`）与 `HY4_STEP30_NPU_ARENA2=1`（逐算子 `/tmp/hy4-no-step30-npu{,-shexp,-routed-up,-wqa,-wqb}` 与 `/tmp/hy4-npu-{shexp,routed-up,wqa,wqb}-max-rows`）。
### 10.12 Steps 31–35（`v0.9.0`，`b85`–`b89`）—— 中 `T` 分派闭合、零溢出 `prune_exact_occ` / `router_topk_lds` / 词表行辅助核与 `DirectIoRing` 零页缓存 NVMe I/O

Steps 31–35 的核预算花在剩余中 `T` 分派悬崖、稀疏注意力/Indexer/路由核的溢出、TP2 词表拼接路径，以及恢复 L2 NVMe 检查点的主机 I/O 栈上。

#### 10.12.1 `Bf16GemmWmmaHy4V2<kQkvSplitBf16>` 与中 `T` 分派悬崖闭合（Step 31，`b85-step31`）
1. **融合 ViT QKV 切分尾**：`Bf16GemmWmmaHy4V2` 新增 `VitGemmEpilogue::kQkvSplitBf16`（[`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)），审计为 **`VGPR=205, LDS=20,480 B, PRIV=0, VSP=0, SSP=0`**，相对独立辅助核 **`0`-bit diff**。它在每遍 TP2 ViT 中消除全部 **`54`** 次独立 `QkvSplitHy4` 发射：`rocprofv3` `2048²` GEMM+QKV **`-29.74 ms` / `-5.4%`**，实机 TP2 `2048²` **`-70.8 ms`**。
2. **无损中 `T` 分派拓宽**：FP16 注意力头 + WMMA `wv_b` 由 `T <= 64` 拓到 `T <= 127`（`conc 12` `K=6` `T=84` **`+4.0%`**）；融合 iHC 归一化/状态步由 `T <= 48` 拓到 `T <= 96`（`T=84` **`+1.4%`**）；`dense_f16_kernel` 把 `m3/w3` 三合拓到 `T <= 96`、`wq_b` 对拓到 `T <= 128`（`24/24` 实例 `PRIV=0`，**`+0.5%`**）。
3. **诚实门可选开关（默认关闭）**：`HY4_STEP31_{MOE,SWIGLU,DFLY_CORR,HEAD,VIT_LN,VIT_MERGER,VIT_V6}=1`；逃生开关 `HY4_NO_STEP31*`。

#### 10.12.2 完整零溢出 `MlaPrefillFastKernel` 分派闭合与在途检查点网格操作（Step 32，`b86-step32`）
1. **完整 `MLA_FAST` 闭合**（[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)）：所有剩余 `heads=16` MLA 区间（`T >= 1`，单流与多流）以及 `kMulti` `heads=32` SWA（`T >= 65`）均路由到 `MlaPrefillFastKernel`，**`VGPR=167..174`、`42/42` `PRIV=0`**。直接 GPU ABBA：`pf=72` 稀疏 MLA **`-30.7%`**（`-3.03 ms`），`conc 12` `T=84` 稀疏 MLA **`-28.0%`**（`-4.37 ms`）加 `kMulti` SWA **`-13.2%`**（`-0.35 ms`，合计 **`-4.72 ms/step`**），`T=420` MLA **`-17.3%`**（`-0.95 ms`）。
2. **在途检查点网格操作**：FIFO TP2 操作 `kPrefillThrough` / `kBeginInPassCapture` / `kEndInPassCapture` 在一次不切分的 42 层预填过程中捕获中间网格检查点（共享 SP2 多行 HC 广播 + 稠密/稀疏 DFly tap 捕获 + 环预检）-> `~1,400` tok 下 TTFT **`-14.7%`**（预填 `+17.1%`：`1,100.8 -> 1,288.6 tok/s`），`~2,940` tok 下 **`-12.0%`**（`+13.3%`：`1,260.2 -> 1,427.8 tok/s`），稠密/稀疏边界恢复 `100%` 逐位一致。
3. **诚实门（第十八条证伪定律）**：可选 `HY4_STEP32_SWA_MULTI=1` 使用 `SwaPrefill64Kernel<*, true>`（`VGPR=183`、`LDS=55,552 B`、`PRIV=0`），其 `> 32 KiB` LDS 把驻留压到 `1 WG/WGP`，在 `T=3,600` 比 `MlaPrefillFastKernel` 慢 **`+26.9%`**（`6.04` 对 `4.76 ms`），因此默认关闭。逃生开关 `HY4_NO_STEP32`、`HY4_NO_STEP32_INPASS`、`HY4_NO_STEP32_MLA_FAST`。

#### 10.12.3 零溢出 `prune_exact_occ_kernel` 与 33-stride `router_topk_lds_kernel`（Step 33，`b87-step33`）
1. **`prune_exact_occ_kernel`**（[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)）：`kGroup=4`、`launch_bounds(128, 8)`，**`VGPR 254 -> 189`**、**`LDS 32 -> 16 KiB`**、**`69/69` `PRIV=0`**，`0`-bit diff。LDS 减半解锁了剪枝步额外的 `2 WGs/WGP` 驻留。
2. **`router_topk_lds_kernel`**（[`hy4_router.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp)）：33-stride 填充 LDS 布局消除全部私有内存访问（**`PRIV 144 -> 0`**、`VGPR=16`、`LDS=24 KiB`、**`5/5` `PRIV=0`**），`0`-bit diff。
3. **`T <= 128` 单次发射融合 MoE 预处理**：`pf~86` **`-1.79%`**（`257.29 -> 252.69 ms`）；`16K` 冷预填峰值达到 **`1,566.6 tok/s`**。可选默认关闭：`HY4_STEP33_MOE_SMALL=1`、`HY4_STEP33_BATCH_SAMPLED_TREE=1`；逃生开关 `HY4_NO_STEP33*`。

#### 10.12.4 `rope_delta` 树提交池化、零溢出词表行辅助核与子集验证 Logits（Step 34，`b88-step34`）
1. **`rope_delta` 平移 1D 提交池化 + `PostImageTreeSafe`**：提交池化为图像后树分支平移位置增量，配合图像跨度 `-1` PLD 边界与注入后立即释放 `vision_prompt`，解锁视觉 token 之后的 16 节点树投机、批量微树与 PLD：`MM_CODE` **`85.4 -> 90.9 tok/s`（`+6.4%`，`0`-bit diff）**，`MM_TREE` 冷态 **`39.5 -> 43.6 tok/s`（`+10.4%`）**、语料预热 **`39.5 -> 70.9 tok/s`（`+79.5%` / `1.79×`）**，4 流 `MM_BATCH_C4` **`101.1 -> 107.7 tok/s`（`+6.5%`）**。
2. **零溢出词表行辅助核**（[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp)）：`hy4_gather_rows_f32`、`hy4_scatter_rows_f32` 与 `hy4_stitch_tp2_vocab_f32` 均审计为 **`VGPR=9..20`、`PRIV=0`**。`M <= 4` 行时配合 `197.2 MB` 半词表 GEMM + `StartSliced`（`CheckQueued` + `hy4_gate`）+ `hy4_stitch_tp2_vocab_f32`，相对 `483.3 KB` 零填充 `AllReduce` 线路字节减半；`M > 4` 保持单次 `394.4 MB` 头读取 + 锁页子集 D2H（`SetNextVerifyLogitRows`，D2H **`-83%`**）。结果：`6×` 严格 `json_schema` **`123.1 -> 124.8 tok/s`（`+1.4%`）**，`10 greedy + 2 json_schema` **`240.6 -> 241.6 tok/s`**；批量 `OutputHeadBatch` + 栈上 `std::array<TokenId, 20>` 零分配 `CollectLogprobs` 在 `top_logprobs=20` 达 `49.6 tok/s`。
3. **诚实门（第十九条证伪定律）**：可选 `HY4_STEP34_SUBSET_HEAD_GEMM=1` 运行两阶段 GPU 子集头 GEMM（`HeadArgmaxRows` + 子集 `DenseMatmulN`），在 `M > 4` 读取 `197.2 + 394.4 = 591.6 MB`，比单次 `394.4 MB` 头读取 + 锁页子集 D2H 慢 **`+36%`**，故默认关闭。
4. **ViT 64 行切片让出与 Track 4**：`FirstUnencodedImageOffsetInSpan` 把活跃文本 `worst_itl` 从 **`862.1` 压到 `771.2 ms`（`-10.5%`）**，并把活跃解码从 **`41.8` 抬到 `51.7 tok/s`（`+23.7%`）**；`--sessions > 8` 自动扩缩 `max_pending = 24`、`max_connections = 44`（**`0` 次 HTTP `503`** 对比 `20–32`），`16 GiB` `--cache-ram-bytes` 对称借调空闲 `StateLedger` 页面至 **`24.0 GiB/rank`（`+50%`）**。逃生开关 `HY4_NO_STEP34*`。

#### 10.12.5 `DirectIoRing`：`IORING_REGISTER_BUFFERS` 固定缓冲 `O_DIRECT` I/O 与 `lcm(576, 4096) = 36,864 B` DMA 对齐（Step 35，`b89-step35`）
1. **平台 I/O**（[`direct_io.hpp`](../../src/core/platform/direct_io.hpp)、[`direct_io_posix.cpp`](../../src/core/platform/direct_io_posix.cpp)、[`direct_io_windows.cpp`](../../src/core/platform/direct_io_windows.cpp)、[`fs.hpp`](../../src/core/platform/fs.hpp)、[`fs_posix.cpp`](../../src/core/platform/fs_posix.cpp)、[`fs_windows.cpp`](../../src/core/platform/fs_windows.cpp)）：4 KiB 对齐 `OpenAtDirect` 采用两步 `O_CREAT|O_EXCL` + `fcntl(F_SETFL, O_DIRECT)`；`DirectIoRing` 通过 **`IORING_REGISTER_BUFFERS`** 注册 `hipHostMallocCoherent` 锁页暂存缓冲，并在 `<= 8 MiB` 分块上提交 `IORING_OP_READ_FIXED` / `WRITE_FIXED`，带非 `EINTR` SQ/CQ 错误重同步、`EINTR` 安全 `Truncate` 与运行时 `EINVAL` 缓冲回退。
2. **Rank 0 `.bin` 恢复**：尾部零填充 + `ftruncate` 保持 `.bin` `100%` 前向/后向兼容与精确逻辑字节记账；`576`-byte MLA 行采用 **`std::lcm(row_bytes, 4096) = 36,864 B`** 分片对齐（`1,032,192 B` = 每条 `1 MiB` 通道 `1,792` 行）；跳过 16 线程 `POSIX_FADV_WILLNEED` 风暴，保留常驻 `RestoreReaderPool`。
3. **Rank 1 `.tps` 恢复**：单次 DMA `[64B FileHeader | Payload]` 走 `O_DIRECT + io_uring` + `ftruncate`（`208,670` 条条目 / `67.38 GB` 在 `1.85 s` 恢复完成、`discarded = 0`），从单线程串行 `QD=1` 升级为惰性 **`8 × 4 MiB` 并行 `DirectIoRing` 预取池 + 4 深流水 SDMA `CopyRowsIn`**（`noexcept` 回退 + 单流活锁守卫）。
4. **同启动 L2 冷闪 ABBA**（`--cache-ram-bytes off`，12 槽刷空，`40,960` tok = 每 rank `628.55 MiB` = 双 rank `1,257.10 MiB` / `1.32 GB`，`mincore` 验证恢复前驻留页为 `0`）：`cache_restore_ms` **`749.29 ms`（`A1 775.65`、`A2 722.92`）-> `293.48 ms`（`B1 268.51`、`B2 318.45`）**（**快 `2.55×` / `-60.8%`**，集群聚合 `4.49 GB/s` 对比 `1.76 GB/s`，`24.6K` 恢复 `169.24 ms`）；恢复后 OS 页缓存污染 **`1,250.11 MiB`（双 rank `100%` 驻留）-> `0.00 MiB`（双 rank `0` 页、`0.0%`）**，贪心 `0`-bit 一致。逃生开关 `HY4_NO_STEP35`、`HY4_NO_STEP35_DIRECT_IO`、`HY4_NO_STEP35_TP_LOAD`（+ `/tmp/hy4-no-step35*`）。

**逃生开关（Steps 31–35）**：`HY4_NO_STEP31*`、`HY4_NO_STEP32`、`HY4_NO_STEP32_INPASS`、`HY4_NO_STEP32_MLA_FAST`、`HY4_NO_STEP33*`、`HY4_NO_STEP34*`、`HY4_NO_STEP35`、`HY4_NO_STEP35_DIRECT_IO`、`HY4_NO_STEP35_TP_LOAD`（以及对应 `/tmp/hy4-no-step31*` .. `/tmp/hy4-no-step35*` 哨兵）。**可选开关（诚实门下默认关闭）**：`HY4_STEP31_{MOE,SWIGLU,DFLY_CORR,HEAD,VIT_LN,VIT_MERGER,VIT_V6}=1`、`HY4_STEP32_SWA_MULTI=1`、`HY4_STEP33_MOE_SMALL=1`、`HY4_STEP33_BATCH_SAMPLED_TREE=1`、`HY4_STEP34_SUBSET_HEAD_GEMM=1`。

### 10.13 Steps 36–44（`v1.0.0`，`b90`–`b101`）—— `Hy4.1-Flash` + `DFly2.1`、`16×1M` 零拷贝缓存、亚 8K `256`-tok 网格与并发 `Reset`/`Invalidate` 隔离

Steps 36–44 把算子栈推进到 `Hy4.1-Flash` + `DFly2.1`，将无损 FP16 池推到 `16 × 1M`，并加固并发流量下的缓存重置路径。每条默认开启轨道均保持无损 FP16（`layout 7`）；`HY4_KV_Q8=auto`（`>=512K`）仅作为可选密度配置发布。

#### 10.13.1 `DFly2.1` 因果 block-8 MLA、`fuse012`、Q8 LC 与 `DflyDraftBatch` `B1/B2/B3` `hipGraph`（Steps 36–38）
1. **`DFly2.1` 草稿器**（`tools/convert_dfly2_1.py`，Step 37）：块内因果 block-8 MLA（`attn_causal`）、融合 `fuse012`、低秩 128 Q8/BF16 `logit_correction` + `scale_and_conf`（`3,200` 维置信度）与紧凑批 `base_logits`。默认开启的 Q8 LC 镜像让 `logit_correction` 走 Q8，BF16 镜像仍可经 `HY4_DFLY21_LC_Q8=0` 使用。
2. **`DflyDraftBatch` 图重放**（Step 38）：`B1/B2/B3` `hipGraph` 重放与 `512` 项缓存。Engram 热行使用基于 `HostAvailableBytes` 自动扩缩的 `mlock` RAM 缓存——`>= 96 GiB` 主机 `6,672 MiB` / `67.1M` 行，`>= 64 GiB` 为 `3,336 MiB`，否则 `512 MiB`——可用 `HY4_ENGRAM_CACHE_MB` 覆盖。
3. **零 DFly2 PLD 预旁路与可选图重放**（Step 36）：`19`-float TP2 包、环境对称 `HasRankSymmetricSelfPld6` 门控与 `O(1)` 最新优先查找在 PLD 命中时跳过 DFly2；可选 `HY4_STEP36_DFLY_GRAPH` 启用 `96` 项 DFly2 `hipGraph` 缓存，带缓冲失效与原子 scratch 就绪标志。

#### 10.13.2 无损头筛选、XOR-swizzle F16 MLA LDS 与在线 `SessionSam`（Steps 39、41）
1. **`41B` `s^2/27` 2-bit 输出头筛选**：`41`-float 列抖动筛选，`56.0 MiB` 草图与 `0.53 MiB` scratch；默认开启且无损。
2. **`41C` XOR-swizzle F16 MLA LDS**：无填充 XOR-swizzle F16 MLA LDS 布局加 `Q8Half` 加载器，以 `kWholeFrag` 守卫防止溢出；8K 预填 `+1.43%`。`41D` 增加 `InstantiateGraph` 流查询栅栏，`41E` 覆盖空闲缓存尾部裁剪 / `returns_memory` / `grid_reach` / `OnStatePage` / `starved`。
3. **在线 `SessionSam`**（Step 39）：默认开启惰性 `64` 探针溢出窗口在线后缀自动机（双缓冲 `2 × 32,768 = 65,536` token、`5,735` 次 oracle 校验、激活时分配 `~8.7 MiB`、空闲 `0 B`），在 80 条审计日志上拿下 **`+19.75%`**。`41A` RDMA IRQ 隔离 / `BlockingSync` / 设备 `SEND_WITH_IMM` 经同启动 ABBA 证伪（68 线程双线 APU 上 `21.95 -> 19.97 tok/s`，`-9.0%`），默认关闭。

#### 10.13.3 原生 `1M` VMM `state_pages` 池与确定性抗抖动贪心验证（Steps 40、42）
1. **原生 `1M` 上下文**（Step 40）：AngelSlim imatrix `Q4_K_M` Shard 1 上 `1,048,576` token，配套零 `userptr` 可借调 `2 MiB` VMM `state_pages` L1 池（`HY4_STEP40_BOOT_RESERVE_GIB` 默认 `16`，拒绝运行时 `hipHostRegister` 回退使 `long_term_pinned_bytes=0`）与 `>512K` `PrefillBesideDecode` `prefill_lookahead` 不重叠修复。
2. **确定性贪心验证**（Step 42）：会话槽 `ResetSpecPldState` 隔离、`T <= 16` 精确 FP32 RDMA AllReduce 验证地板、跨请求 `shared_corpus_` 默认隔离关闭（可选 `HY4_STEP26_CORPUS=1`，排除 `random_sampling` 提交）、会话内零 DFly `mode=3` `5+2` 双分支 Y 树 PLD 与软 `0/1/2..8` 冷却，以及校准 `N7_F3`（`nodes=7, frontier=3, gap=1.4, min_acc=0.28`）贪心 `DFly2.1` 树。

#### 10.13.4 Token 自愈字节对齐 PLD 与非对称批调度（Step 43）
1. **`43A` `SessionByteIndex` PLD**（`src/models/hy4_flash/byte_pld.hpp`）：token 自愈字节对齐 PLD，带 BPE 分叉守卫、单次子 token 冷却自愈与 `7`-token 冷上限。
2. **`43C` 非对称批调度**：`C=2..12` `k_s` 批调度（`ema>=760` 提升、`ema<180` 裁剪）、更宽批量 PLD 与 `SyncBatchSpec` 修复。
3. **`43D` RDMA + Indexer**：`spin_yield_mask=511`、`IBV_SEND_INLINE=256` 与融合 Indexer top-k 候选重映射。
4. **诚实门可选开关（默认关闭）**：`HY4_STEP43_DFLY=1`（`>3`-token GEMV 比 WMMA 慢 `+0.20 ms/r`）、`HY4_STEP43_HOST_AR=1`（`AllReduceHostSpan` 纯 CPU 在统一内存上 `0.00%` 中性）、`HY4_STEP43_HOST_AR_SLOTS=1`（比零拷贝 `QueuePartial` 慢 `+0.47 ms/r`）。

#### 10.13.5 Step 44（`b101`）：零拷贝 `BorrowRowsView`、亚 8K `256`-tok 网格、`16` 会话拓宽结构体、短尾 SP2 与可选 Q8 密度
1. **`44A` 零拷贝缓存借调**：`BorrowKvRowsView` / `BorrowIndexerPoolRowsView`、`512 MiB` 未借出下限、空闲长槽回收（`ReclaimIdleLongSlotPages`）与近尾 `PersistGrid`。`378,180`-token 请求同时持久化 `376,832`（`5.91 GB`，`5.24 s`）与 `378,180`（`5.94 GB`，`30 ms` 块共享），`0` 次 `capture_refused`、`0` `VmSwap`、`19.3 GiB` 空闲主机内存。
2. **`44B` 亚 8K `256`-token 在途网格**：`sub_grid_step=256` 以 `in_pass_checkpoint` 为门控；`pt=5975` 热回合由 `cached=0 (0.0%) / 4.612 s` 变为 `cached=5888 (98.5%) / 0.420 s`（**快 `11.0×`**）。
3. **`44C` `16` 会话拓宽单遍池**：`kHy4MaxBatchSessions=16`、`kDflyBatchRows=128`、`16` 会话 `DFly2.1`/MLA 结构体与 `>=128K/256K` 深度分层隔离（`PushDecodedRequest`）。`16` 流冷突发达 `max_bw=16`、`TTFT p50=5.40 s`、`p95=9.44 s`；`1×378K` 巨型解码 `27.1 tok/s`（`serial-fallback`），而 `4×685` 并发短请求合并为 `batched-w4` 达 `32.8–35.2 tok/s`（`9.86–10.21 s` 墙钟，对比 `b100` `37–58 s`）。
4. **`44D` 短尾 SP2**：`T=160..287`（`160..384` SP2 门控）`short_sp2` 实测 `delta=252` ABBA `462.5 vs 492.6 ms`（**`-30.1 ms` / `-6.1%` TTFT**）；`byte_pld_guard` 保持 `0`-bit 无损（`75.6` / `45.5 tok/s`）。
5. **`44E` 可选 Q8 密度**：`HY4_KV_Q8=auto`（`>=512K`，`HY4_KV_Q8_AUTO_MIN_CTX`）选择 `layout 6`（`672 B/row`，MLA KV `-41.7%`）并带 `-q8kv` 缓存目录隔离；默认仍为 **无损 FP16（`layout 7`，`16×1M`）**。ELF 审计覆盖 `860` 个 `gfx1151` 核函数，**Step 44 / `16` 会话核函数 `100%` 满足 `PRIV=0, VSP=0, SSP=0`**。

#### 10.13.6 并发 `Reset`/`Invalidate` `reset_stream_` 隔离与逃生开关（Step 44）
1. **线程安全根因修复**：移除 `Impl::Reset(State&)` 中的 `current_ = &state;` 覆盖（把 `current_->` 改为 `state.`），将约 `81` 次 stream-0 `hipMemset` 移到互斥保护的非阻塞 `reset_stream_`（在 `~Impl()` 中销毁），用 `mutable std::mutex shared_corpus_mu_` 保护全部 `5` 处 `shared_corpus_` 作用域，收紧 `ReclaimIdleLongSlotPages`（`!exclude->slot->ExecutionComplete()` + 无兄弟 `busy || frontier_active`），在 `cache_adapter.cpp::Invalidate()` 记录 `Reset` 异常文本，在 `streaming.cpp::RestoreFromDisk()` 串联 `orig_reason`，并修复既有 `text_generation_scheduler.cpp:3471` 的 `assemble_initial_batch` 覆盖。
2. **压力验证**：并发 `48K`（`59,030`-tok）预填 + `6` 热 + `4` 新 + `16` 脏槽轮转（`STRESS_OK count=11 elapsed=55.13s`，`0` 次 `restore_failed`/`device_lost`/`[ERROR]`，双机 `VmSwap: 0 kB`）。单测：`HY4_OPS_OK`、`cache_retention_test` PASS（`0.02 s`）、`suffix_automaton_test`、`tp_partition_test`、`tp_peer_store_test`、`tools/ci/check-extension-api.py` PASS（`0.3.30`，`146` 条路径）。
3. **逃生开关**：`HY4_NO_STEP36` / `HY4_NO_STEP36_{DFLY_GRAPH,PLD_PREBYPASS,PLD_SELF_GATE}`（可选 `HY4_STEP36_DFLY_GRAPH`）；`HY4_NO_STEP37` / `HY4_NO_STEP37_CAUSAL`；`HY4_NO_STEP38` / `HY4_NO_STEP38_{BATCH_GRAPH,ENGRAM_CACHE,LC_Q8}`（`HY4_DFLY21_LC_Q8=0`、`HY4_ENGRAM_CACHE_MB`）；`HY4_NO_STEP39` / `HY4_NO_STEP39_{SAM,LOCAL_DFLY,MOE_PRUNE,SAM_GRAFT}`（可选 `HY4_STEP39_{LOCAL_DFLY,LOCAL_SLOTS_ONLY,MOE_PRUNE,SAM_GRAFT,SAM_EAGER}=1`）；`HY4_NO_STEP40` / `HY4_NO_STEP40_{STATE_PAGES,BORROW}`（`HY4_STEP40_BOOT_RESERVE_GIB=16`）；`HY4_NO_STEP41` / `HY4_NO_STEP41_{HEAD_SCREEN,F16_SWIZZLE,GRAPH_FENCE,CACHE_TAIL,RDMA,IRQ_AFFINITY,BLOCKING_SYNC}`（可选 `HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1`）；`HY4_NO_STEP42` / `HY4_NO_STEP42_{SLOT_ISOLATION,VERIFY_AR,VERIFY_PREC,CORPUS_ISOLATION,DUAL_PLD,GREEDY_TREE}`（可选 `HY4_STEP26_CORPUS=1`）；`HY4_NO_STEP43` / `HY4_NO_STEP43_{ASYM_BATCH,BYTE_PLD,RDMA,LONGCTX,DFLY,HOST_AR}`（可选 `HY4_STEP43_{DFLY,HOST_AR}=1`、`HY4_STEP43_HOST_AR_SLOTS=1`）；`HY4_NO_STEP44` / `HY4_NO_STEP44_{CACHE,BORROW_ROWS,UNLENT_FLOOR,SUBGRID,WIDE16,BATCH_KS,LONG_ISO,SHORT_SP2,BYTE_PLD_GUARD,KVQ8}`（`HY4_KV_Q8=auto / 0 / 1`、`HY4_KV_Q8_AUTO_MIN_CTX`）。

### 10.14 Step 44.1（`v1.0.1`，`b102-step44-512k`）—— 状态容量余量预留、`>=256K` 混合 pass 隔离、`C=5..8` `T<=32` 悬崖上限与可选 `1M` 门控

Step 44.1 收口 `v1.0.0` 暴露的四个边界，完整保留 Step 1–44 历史与 100% 无损 FP16 `layout 7` 默认（`16 × 512K`、`mla_row_bytes=1152`、`swa_window=512`、`swa_trim=1`）。

1. **`StateCapacityBytes()` 余量预留（`src/models/hy4_flash/runner.cpp`）**：`StateCapacityBytes()` 运行在 `CommittedBackingPool` 提交 `14.76–17.18 GiB` 不可换出锁页 L1 RAM 后备**之前**，也运行在 Rank 1 未借出的 `TpPeerStore` 副本填满 RAM 之前。单纯把 `--context 1M -> 512K` 减半会让 `FitSessions` 自动把 `full_context_sessions` 从 `2` 翻倍到 `4`（`shared_state_bytes = 31.13 GB`，比 `16 × 1M` 的 `30.57 GB` 反而高 `+0.56 GB`），在 `512K` 冷预填期间耗尽 Rank 1 的 `122 GiB` 物理内存。`Step44StateCapEnabled()` 现在从 `host_left` 预留 `16 GiB` 给 L1 缓存 + OS/旁路服务（原始 `host_left` 允许时保留 `22 GiB` 最低承诺地板）；退出开关为 `HY4_NO_STEP44=1`、`HY4_NO_STEP44_STATE_CAP=1`、`/tmp/hy4-no-step44` 或 `/tmp/hy4-no-step44-state-cap`，显式 `HY4_STATE_CAPACITY_GIB` 仍直接覆盖。2×128 GiB Strix Halo TP2（`16 × 512K`）实测：`full_context_sessions = 2`、`shared_state_bytes = 13,771,530,640`（`12.83 GiB`，对比 `4×512K` 的 `31.13 GB` 与 `16×1M` 的 `30.57 GB`，每 rank 释放 `~16.2 GiB`，`-55.8%` / `-54.9%`）、`state_reserved_mib=13133`、`own_grant_bytes=17179869184`（`16 GiB`），完整跑完 `lcdb-v1.3` 前后双机 **`VmSwap: 0 kB`**（消除 `v1.0.0` 的 Rank 0 `~495 MiB` swap 注意项）。
2. **`StepPrefillBesideDecode` 的 `>=256K` 单树隔离（`src/cli/serve/text_generation_scheduler.cpp`）**：把 Step 44 的 `kSoloTreeContextTokens`（`262144`）隔离从 `DecodeBatch` 扩展到 `StepPrefillBesideDecode`；当 `decoding` 中存在到期可跑的 `>=256K` 解码器时返回 `false`（避免饿死），构建 `riders` 时跳过 `>=256K` 候选。这消除了 `v1.0.0` 的 `512K` 混合 pass 崩塌（`2.5 tok/s` / `TPOT 405.94 ms` -> **`30.9 tok/s`** / **`TPOT 32.32 ms`**，**快 `12.4×`**）。实机混合负载验证（`338,493`-token 请求活跃时到达 `4 × 2,133`-token 冷请求）：`338K` 请求以 `plan=serial-fallback` 完成（`batch_width=1`、`decode_tps=70.7 tok/s`、`draft_accepted=18/26`、`draft_rounds=3`、`prefill_tps=1427.2 tok/s`），同时 4 条短请求全部并发完成。单测（`tests/cli/text_generation_scheduler_test.cpp`）新增 `run_mixed(true/false)` 与确定性 `unit_tokens=300000` / `block_advance_label=1` 重叠；4 个 Step 44 隔离子用例全部通过（`ALL_4_STEP44_SUBTESTS_PASSED`）。
3. **`C=5..8` 验证预算悬崖上限（`src/models/hy4_flash/runner.cpp`）**：将 `decodes.size() <= 8` 的 `verify_budget` 限制在 `T <= 32u`，并把 `ema >= 460` 的 `row_cap = max(width, 4u)` 提升限制到 `decodes.size() <= 4`，使 `C = 8` 留在全部 6 个 `n <= 32u` 的 `gfx1151` 单瓦片核内。结合隔离基准执行（测试端口无外部 LAN 流量），把 `Distinct Cold C=8` 从 `102.3 agg / 13.8 med`（`SLO max_streams=4`）恢复到 **`120.4 agg / 130.7 ovl / 16.7 med`（`p10 15.98`、`min 15.69`、`TTFT p95 765 ms`、`SLO max_streams=8`）**。
4. **可选 `1M` 门控（`src/models/hy4_flash/engine.cpp`）**：把 `Step44AutoKvQ8Enabled` 的默认 `min_ctx` 从 `524288u` 提高到 **`1048576u`**，让 `16 × 512K` 保持 100% 无损 FP16（`layout 7`），同时完整保留可选的 `HY4_CONTEXT=1048576`（可配 `HY4_KV_Q8=auto` -> `-q8kv` 隔离 `layout 6`）。
5. **Step 44.1 开关**：`HY4_NO_STEP44_STATE_CAP`（另 `/tmp/hy4-no-step44-state-cap`；以及 `HY4_NO_STEP44=1` / `/tmp/hy4-no-step44`）禁用 `16 GiB` 余量预留；`HY4_STATE_CAPACITY_GIB` 为 `StateCapacityBytes()` 显式覆盖；`HY4_KV_Q8_AUTO_MIN_CTX` 默认 **`1048576`**（`1M`），因此 `HY4_KV_Q8=auto` 不再在 `512K` 选择 `layout 6`。已验证 `lcdb-v1.3`（`16 × 512K` FP16，`--aligned --max-ctx 524288 --concurrency 1,4,8,16 --require-vision`，种子 `20261221`，`0` 公平性告警 / `0` thinking 泄漏 / `0` 冷缓存违规 / `0` usage 缺失）：C1 Think OFF `41.39 tok/s` / TTFT `224.46 ms`，C1 Think ON `41.17 tok/s` / TTFT `212.41 ms`；Distinct `C=8` `120.4 agg · 130.7 ovl · 16.7 med · 765 ms`，Shared `C=8` `127.0 agg · 138.6 ovl · 17.2 med · 691 ms`（平均缓存命中 `99.27%`）；`512K` 冷预填 `1,283.9 tok/s`（`402.888 s`）、热缓存 `2.1884 s / 99.8%`（恢复 `507.4 ms`，对比 `b101` `21.75 s` 快 `9.9×`）、深度解码 `30.9 tok/s`；Hard-20 Think OFF `20/20` / Think ON `17/20`；RULER `75.0%`、Structured `100.0%`、视觉 `6/6`（`med_ttft 509.4 ms`、`med_decode 53.28 tok/s`）、Logprobs KL 对比 `b100` `1,784` 匹配 / First-tok `0.00000` / Forward KL `0.00025` / Top-1 `99.94%`。

### 10.15 Step 45（`v1.0.2`，`b103-step45`）—— 快车道调度、智能前缀缓存 + 显式 `cache_control` 与 Track 45C 证伪

Step 45 为纯主机侧调度/缓存版本：**零 kernel、零权重、零 `engine.cpp` 改动**。

1. **Track 45A 快车道调度（`src/sched/policy.cpp`、`src/cli/serve/text_generation_scheduler.cpp`、`src/cli/serve/component_text_cache.cpp`）**：`decoding.empty()` 时启用真 SJF；弹性尾吸收（`769..960` tok 伴随活跃解码器 -> 热 ABBA `852.6 ms` 对 `1,152.4 ms`，`-299.8 ms` / TTFT 快 `1.35×`）；`kMultiPrefillMaxRequests = 16`；`<=128`-tok `prefer_decode_rounds == 1` 旁路并带 `>=256K` 单树守卫；`<=64 MiB` `WarmDisk` 跳过；500 ms TTL 的 `PolicyTmpToggleExists`。
2. **Track 45B 智能前缀缓存 + 5 项修复（`src/models/hy4_flash/chat_template.{hpp,cpp}`、`runner.cpp`、`src/cli/serve/text_model_runner.{hpp,cpp}`、`text_generation_backend.hpp`、`http_server.cpp`、`openai_chat.cpp`、`inference_backend.cpp`）**：`system_prefix_bytes` + 自动 `system+tools` 在途捕获（`229.7 ms` 对 `621.7 ms`，快 `2.9×`）；`kSharedBranchMinTokens 192 -> 128`（`191.0 ms` 对 `444.4–469.8 ms`，`2.3×–2.5×`）；Anthropic `/v1/messages` 与 OpenAI `/v1/chat/completions` 显式 `cache_control` 校验（`HTTP 400`，含 Fix #4 递归 `tool_result.content`）；Fix #1 长前缀 `PersistGrid` + `kContinuation`（`purpose=2`）；Fix #2 `PrefillBatch` 上限 `12 -> 16`（`requests=14 rows=1036 ms=905.0`）；Fix #3 图像前缀跳过（防止 SigLIP 双重编码）。
3. **Track 45C 已回滚**：`engine_impl.hpp`、`engine.cpp`、`npu_offload.cpp` 逐字恢复至 `f0c0dfe2`（见 #26–#28）。
4. **逃生开关与验证**：`HY4_NO_STEP45`、`HY4_NO_STEP45_SCHED`、`HY4_NO_STEP45_CACHE`（另 `/tmp/hy4-no-step45*`）；Hard-20 OFF `20/20` `avg TTFT 99.2 ms`（对 `b102` `297.0 ms` 的 `3.0×`），ON `18/20` `avg TTFT 58.4 ms`（对 `b102` `244.5 ms` 的 `4.2×`）；Distinct `C16` `158.1 · 172.2 · 1,262 ms`；`C8 SLO 8/8`；`KL vs b102 = 0.000181`（排除 `long16k_03`，`Top-1 100.00%`）；视觉 `6/6`；`VmSwap 0 kB`。

---

## 11. 反直觉踩坑实录与三层无损精度守门体系

### 11.1 二十八条实测证伪的“反直觉定律”

| 常见直觉假设 | Strix Halo 实测真相 | 物理根因与最终决策 |
|---|---|---|
| “`N = 8`（DFly2 单流草稿块）对齐 8 行，应该上 `16×16` WMMA 更快” | `[dfly-tree]` 实测：`hy4_gemv` **`5.73 ms`** vs `16×16` WMMA **`6.20 ms`**（WMMA 反而慢 `0.47 ms`） | `16×16` WMMA 在 `N = 8` 时一半矩阵行是无效零填充且多了 FP16 转换核；Wave32 `hy4_gemv<kCols=8>` 100% 通道有效且寄存器极低，故 `N >= 16` 才切 WMMA |
| “`wkv_a`（576 行）很窄，给它开 Split-K 能提升 CU 占用率” | 单跑 `576` 行开 Split-K 反而从 `0.068 ms` 退化到 **`0.113 ms`** | 输出行数和计算量太小时，Split-K 翻倍了输入读取与原子归约同步开销；**横向多矩阵融合（`hy4_gemv_triple`）** 才是扩宽网格的唯一正途，Split-K 仅对 `K >= 1024` 且块数适中的中等批次（`T=9..64`）有效 |
| “预填 `wv_b + attn_gate + wo` 切成小片流式重叠 RDMA 一定更快” | `118 W` 功耗墙或 `T = 516` 混合块下切片使权重被重读 2–3 遍，每块反而慢 **`+45 ms` 至 `+80 ms`** | APU 统一内存带宽与功耗预算共享，重读数 GB 权重的代价远大于隐藏那一点点 RDMA 尾巴；**单遍权重流式读取 + FP16 对端半块重叠** 严格更优 |
| “并发投机草稿宽度 `Spec-K` 越大或单流/多流统一策略越好” | 单流 `k=6` Top-2 树在散文上仍比 `k=0` 快 `+50%`；而 6 并发链式投机在 `code` 上 **`k=3` 最优**、在 `story` 上 **`k=0` 快 `+41%`** | 单流有 Top-2 分支容错且 MoE 激活专家少；6 并发每多猜 1 步增加 `6 × 16 = 96` 次专家命中拉爆带宽，故用**双机确定性整数 EMA 在线控制器**动态在 `4 / 3 / 2 / 0` 间无感切换 |
| “把 Engram 切片行数从 `384` 改成整整齐齐的 `512` 不会影响贪心结果” | `512 % 256 == 0` 触发底层 GEMM 切换到另一套分块累加模板，1-ULP 舍入变化导致 4350-tok 贪心序列分叉 | 深度 MoE 网络在路由与 Top-1 临界点对 1-ULP 敏感；所有新算子必须遵守**同一累加树顺序**并通过逐位对拍门禁 |
| “`32` 行小矩阵开 Split-K=2 一定比 `64` 行版本更快” | `dense_f16_small_sk2_32_kernel` 通过了零溢出 ELF 审计与 `memcmp == 0`，但同启动 ABBA 实测为 **`-1.06% .. 0%`** | `T = 32` 时翻倍的激活读取与原子末位归约开销超过了它想掩盖的尾波排空；已整体回滚，Hy4 LLM 的 `24/24` 个 `.hip_fatbin` `.text` 段保持与出厂一致 |
| “中批次 MoE（`T = 65..512`）的 `128`-slot 填充很浪费，所以 16/32-slot 合并瓦片在这里也一定更快” | 把 `hy4_f16_routed_coalesced_16/32` 扩展到 `T = 65..255`（非 SP2）与 `T <= 512`（SP2），同启动 ABBA 退化 **`+2.1% .. +12.3%`** | `T = 72..504` 的 MoE 是 **LPDDR5X 专家权重带宽受限**：`128`/`160`-slot 瓦片对每个活跃专家严格只读一次，而拆成小瓦片会让其各自重读权重；已回滚，`24/24` Hy4 LLM `.text` 段不变 |
| “V3 注意力已经串行在 `P×V` 上，所以 `2×` 波私有 `sP` 双缓冲一定更快” | V3.5（`2× sP`、`LDS = 47,616 B`、`VGPR = 208`、`SCR = 0`、输出逐位一致）在 `1024×1024` 实测 **`121.3–124.0 ms`** vs V3 的 **`113.9–115.5 ms`**，即**慢 `6–9%`** | 双缓冲想拿掉的那道屏障已被 V3 波私有单 `sP` 写入天然遮住，每瓦片多出的 `12,544 B` LDS 并未换来延迟收益；已否决，V3 继续是唯一 WMMA 注意力路径且 `.text` 逐字节不变 |
| “直接 `::pread()` 加载器本身就是随机访问，`POSIX_FADV_RANDOM` 理应帮它一把” | 在 `::pread()` 流之前加 `POSIX_FADV_RANDOM` 使双机冷启动 **`+9 s`** 变慢（`70.1 s` vs `60.7 s`） | 它会**关闭内核异步预读重叠**，而 `UploadExpertCols` 的 `~2 MiB` 连续批量读正靠它提速；只保留上传后驱逐的 `POSIX_FADV_DONTNEED` |
| “贪心验证不会改变输出，所以采样自适应 `Spec-K` 控制器可以扩到纯贪心（低接受率散文上 `K = 6 -> 2`）” | `48K story` 实测 **`28.63 tok/s` 对 `28.91 tok/s`**（**`-1.0%`**），而且精确贪心哈希变了 | `K = 2` 对应 `T = 3`、`K = 6` 对应 `T = 7`，两者都压在同一个 `T <= 8` 的权重带宽验证地板（约 `36 ms`）上，因此更窄的草稿省不下验证时间，却放弃了真正划算的 `3–6` token 偶发连击；并且跨过验证 `T` 区间边界会改变累加树形状，足以重设确定性哈希。贪心固定为 `K = 6` |
| “在长 `48K` GPU 预填期间做 `GrowAhead(2 GiB)`，会被预填遮住” | `1,515.6 -> 1,000.0 tok/s`（同一个 `48K` 块上 **`-34%`**、**`+17.0 s`**） | 统一内存 KFD 上的 `hipMemCreate/Map/SetAccess` 要拿 MMU notifier 锁，并对正在被在线 GPU 核遍历的页表制造 **UTCL2 shootdown**，进而触发 GPU 队列抢占——预填并没有重叠，而是排在分配后面卡住并丢掉在飞 wave。只保留**空闲启动期**的 `4.00 GiB` 预提交 |
| “主干权重已经是 `Q4_K_M` 量化过的，所以把 MLA KV 缓存也按每 `32` 对称 `Q8_0`（`rel_l2 ~ 4e-3`）量化，当默认也安全” | 真实 harness 上 `46/49`：焦橙色 `RGB(200, 60, 20)` BMP/GIF 从 `'Red'` 翻转成 `'Rust'`（2 项），严格 `json_schema` 高思考档推理从 `673` 拉长到 `978..1,130` 字符，与宽 PLD 叠加后溢出 `max_tokens=256`；非 SP2 `mixed-bench` 也掉 **`-20%`**（`939.3` 对 `1,169.3 tok/s`）。而在 `conc 12` 上带 Q8 的 `312.3` 反而**慢于**无损 FP16 的 `385.9` | `c_kv` 是唯一一个被三类消费者同时读取的张量（颜色命名、JSON 语法前缀、以及草稿器自己的 MLP），所以**载荷**容差并不等于**判决**容差。性能侧则因 `MlaPrefillQ8FastKernel` 按 `16 头 × 1 token` 分块，而 `SwaPrefill128` 是 `8 头 × 16 token`。因此 `Q8_0` KV 只作为 `HY4_KV_Q8=1` 的可选路径，换取 `5 × 512K` 槽位与 `-47%` 检查点；生产默认仍是 100% 无损 FP16（`49/49`，`12 × 48K` 只占 `23.4 GB` 中的 `~7.6 GiB`，既有 `64 GiB` layout-5 缓存零影响） |
| “在 `C = 2..6` 并发下把线性批量草稿升级成 Top-2 批内小树（`hy4_head_top2`），每轮接受率提升 `+10%..+26.5%`，净吞吐一定更高” | 每轮接受数确实提高（`C=4` `1.02 -> 1.29`、`C=6` `1.20 -> 1.38`，4/4 逐位一致），但端到端净吞吐反而回退 **`-0.9%..-3.9%`**（贪心：`C=2` `-3.8%`、`C=4` `-0.9%`、`C=6` `-3.9%`），采样 `T=0.7` 更跌 **`-5.8%`** | `C = 2..6` 的线性校验批（`T = 10..30`）全程走融合多会话 MLA（`MlaPrefillMulti`）与整批 KV 写入；而树验证必须逐会话串行跑树掩码 MLA、树 KV 压缩（`CompactTreeKv`）与树 Indexer 提交，额外的逐会话核发射与访存开销大于多出的 `+0.18..+0.27` 个接受 token。默认**关闭**（仅保留 `HY4_STEP28_BATCH_TREE=1` 可选，`b81` 已加固 `path_nodes[16]` 同步） |
| “把 `C = 2..6` 的树校验/提交融合成巨型核一定能让批内小树翻盘，因为融合已比串行树快 `+1.4%..+5.2%`” | 融合路径（`hy4_mla_prefill_tree_multi_f16` + `hy4_compact_tree_kv_batch_f16` + `hy4_indexer_commit_tree_batch`）确实比串行快 **`+1.43%`**（`4K` 贪心）与 **`+4.0%..+5.2%`**（`4K` 采样），但在采样故事上仍落后**线性**批 `-3.1%..-4.2%`（`4K`）与 `-5.12%`（`48K`） | 融合消除的是逐会话发射开销，可融合后的校验批跑在 `T = 54` 行，而不是 `T <= 32` 的单瓦片区制，每次校验多花约 **`+11%`**；低接受率采样故事每轮只多 `+6.6%` 的 token，摊不平这笔账。因此融合路径**只在 `HY4_STEP28_BATCH_TREE=1` 被开启时默认生效**，发布默认仍为关闭 |
| “把 `Exp2Fast` 交织进视觉注意力的 `P×V` 循环、并把循环底部 `__syncthreads()` 改成 `if (next_base < count)` 守卫，两处都该是白赚的优化” | 交织版 `CandC_PvPipeOnly` 需要额外一次 `wave_barrier()`，实测**慢 `3.4%`**（`58.47` 对 `56.53 ms/L`）；条件屏障则切开了 LLVM AMDGPU 循环锁存 CFG，产生 **`416–440 B` 寄存器溢出（`VSP=142–143`）** | `P×V` 阶段本来就靠波私有写入把 LDS 往返藏在后面，多出的屏障比交织调度省下的时间更贵；而任何切开循环锁存的控制流都会强迫寄存器分配器在整个分支期间保住整套 K/V 预取寄存器。保持 `__syncthreads()` 无条件后恢复为 **`VGPR=234, VSP=0, PRIV=0`**、`LDS=38,144 B`，这正是最终发布的 `FusedAttentionHy4WmmaV5`（注意力 `-11.0%`，端到端 TTFT `-3.11%` / `-4.21%`） |
| “DFly2 草稿器的五层稠密主干是整套权重里最便宜的部分，把它们从 `Q8_0` 量化成 `Q4_K`（`434.5 MiB/rank`）省下的草稿时间一定大于代价” | 在线 `Q4_K` 镜像保住了两个标准哈希（`6f6094b2c58153a6`、`bde5b43a5e7985b2`），单流 `code 512` 也确实拿到 **`+0.9%`**（`57.51 -> 58.04 tok/s`），但 `story 512` **回退到 `30.96`**（`31.49 -> 30.96`，**`-1.7%`**）、`4K code 256` **`63.56 -> 61.08`**（**`-3.9%`**），而对比轨道 1A 的 `conc 12` 更从 **`274.2 -> 265.7 tok/s`**（**`-3.1%`**） | 草稿器只负责提议，真正付账的是逐位精确的贪心验证器。`Q4_K` 量化噪声轻微降低了草稿接受率，于是一部分廉价的 `T <= 8` 草稿步被换成昂贵的完整校验行，而一条校验行的成本（`~7.5` 个新专家 × `41` 层 × `3.98 MB`）远大于 `~29%` 的权重字节节省。因此**默认关闭**，仅留 `HY4_DFLY_Q4K=1`（覆盖 `/tmp/hy4-no-step30-dfly-q4k`）——第十六条证伪定律 |
| “88 算子的 Arena-0 已经打破了 `118 W` 的 GPU 功耗墙，那么再加一块 `<= 2 GiB` 的 XDNA2 权重竞技场（`207` 个算子）只会多出余量” | Arena-2 确实干净落地（`1,296.00 MiB`、`207` 算子、`286.9–299.0 ms`、双 NPU `0` 错误），`SHEXP_ONLY` 也略微为正（`1,515.7 tok/s`，首遍 `+0.77%`；热稳态净 `0.0%..+0.8%`），但 `ROUTED_UP_ONLY` **`-15.9%`**（`1,264.8`）、`WQA_ONLY` **`-9.8%`**（`1,356.8`，**而且因 BFP16 Q-RoPE 敏感改变了标准 `4K-64`/`4K-256` 哈希**）、`WQB_ONLY` **`-6.7%`**（`1,403.0`）、`ARENA2_ALL` **`-11.7%`**（`1,328.9`） | GPU 早已把 `shared_expert` 藏在 `kArLatent` RDMA 后面，紧接着 `shexp_dn` 在 MoE 之后又得等 NPU，而 NPU 与 GPU 共用**同一个 `120 W` PPT 封装预算**——把负载搬到侧面不创造功耗余量，只创造一个新的串行点。因此 Arena-2 默认**关闭**（仅通过 `HY4_STEP30_NPU_ARENA2=1` 可选开启），默认关闭可省下 `1,296 MiB/rank`（共 `2.53 GiB`）主机内存与 `~290 ms` 首块上传延迟，同时 Arena-0（`2,045 MiB`、88 算子）完全不动——第十七条证伪定律 |
| “既然 `MlaPrefillFastKernel` 是最快的零溢出预填注意力核，那么给宽 `kMulti` SWA 单独做一个 `SwaPrefill64Kernel<*, true>` 特化应能胜出通用快核” | `SwaPrefill64Kernel<*, true>` 审计为 `VGPR=183, LDS=55,552 B`（`55.5 KiB`）、`PRIV=0`，但在 `T=3,600` 跑出 **`6.04 ms` 对 `4.76 ms`**——比 `MlaPrefillFastKernel` 慢 **`+26.9%`** | `55,552 B` 的 LDS（约 `54.3 KiB`，超过 `32 KiB` 半 WGP 共享线）把驻留压到 **`1 WG/WGP`**，让可用于隐藏 VMEM 与屏障延迟的并发工作组减半。把 `kMulti` SWA 路由到 `MlaPrefillFastKernel`（`LDS=10,240 B`、`VGPR=167..174`）反而在零溢出的前提下让 `conc 12` `T=84` SWA 快 **`-13.2%`**，因此 `HY4_STEP32_SWA_MULTI=1` 默认保持 **关闭**——第十八条证伪定律 |
| “在 `M > 4` 校验行时，把词表头 GEMM 拆成两阶段 GPU 子集 pass（`HeadArgmaxRows` + 子集 `DenseMatmulN`）一定能比读取完整头省权重流量” | 两阶段子集头 GEMM 在 `M > 4` 读取 `197.2 + 394.4 = 591.6 MB`，比单次 `394.4 MB` 头读取 + 锁页子集 D2H（`SetNextVerifyLogitRows`，D2H `-83%`）慢 **`+36%`** | 拆 GEMM 反而在已经流式读取的 `394.4 MB` 头之外又加了一整遍；`M <= 4` 时 `197.2 MB` 半词表 GEMM 配合 `StartSliced` + `hy4_stitch_tp2_vocab_f32` 仍是赢家（相对 `483.3 KB` 零填充 `AllReduce` 线路字节减半），而 `M > 4` 保留单次 `394.4 MB` 读取。因此 `HY4_STEP34_SUBSET_HEAD_GEMM=1` 默认 **关闭**——第十九条证伪定律 |
| “在统一 APU 上把 `DFly2.1` 草稿器只放在 Rank 0 本地运行（`HY4_STEP39_LOCAL_DFLY=1`）应该省下 TP2 草稿带宽” | 单 APU Mode 2 相对 TP2 分片草稿器回退 **`-3.35%`**；`HY4_STEP39_LOCAL_SLOTS_ONLY=1` **`-2.69%`**、`HY4_STEP39_MOE_PRUNE=1` **`-0.48%`**、`HY4_STEP39_SAM_GRAFT=1` **`-0.06%`** | 统一 APU 没有免费算力余量：单机跑草稿会把流程串行化而另一端空闲，共享的 LPDDR5X/算力预算不变。所有本地草稿变体保持可选 **关闭**——第二十条证伪定律 |
| “把 RDMA IRQ 从专用核隔离、改用阻塞同步并开启设备 `SEND_WITH_IMM`（`41A`）应该降低双线中断抖动” | 68 线程双线 APU 同启动 ABBA 实测 **`21.95 -> 19.97 tok/s`**（**`-9.0%`**） | 在共享 20G USB4/TB4 链路上，IRQ 导向与阻塞同步增加延迟，而轮询线程已经隐藏了完成开销；`HY4_STEP41_{IRQ_AFFINITY,BLOCKING_SYNC,DEVICE_SEND_WINDOWS}=1` 保持可选 **关闭**——第二十一条证伪定律 |
| “纯 CPU `AllReduceHostSpan`（`HY4_STEP43_HOST_AR=1`）或 GPU 槽 D2H host-AR（`HY4_STEP43_HOST_AR_SLOTS=1`）应该降低 RDMA 验证成本” | `AllReduceHostSpan` 在统一内存上 **`0.00%`** 中性；GPU 槽 D2H host-AR 比零拷贝 `QueuePartial` 慢 **`+0.47 ms/r`** | 统一内存上主机与 GPU 共享同一 LPDDR5X，CPU 归约买不到带宽，额外 D2H/H2D 往返也输给零拷贝 `QueuePartial`。两条 host-AR 路径保持可选 **关闭**——第二十二条证伪定律 |
| “`>3`-token `DFly2.1` 草稿 GEMV（`HY4_STEP43_DFLY=1`）在批草稿宽度上应该胜过 WMMA” | 实测比 WMMA 慢 **`+0.20 ms/r`** | 超过 `3` 行后 WMMA 能摊平分块与转换开销，而 SIMT GEMV 逐行重读权重；`HY4_STEP43_DFLY=1` 保持可选 **关闭**——第二十三条证伪定律 |
| “`HY4_KV_Q8`（`layout 6`、`672 B/row`、MLA KV `-41.7%`）精度足够在 `16×1M` 上转正为默认” | `Hard-20 Think OFF` 从 **`100% -> 90%`**（`18/20`，失败 `h09, h19`），尽管相对 `b100` FP16 的匹配前缀 `Forward KL=0.00222` 且 `RULER`/`Structured` 保持 `75.0%` / `100.0%` | 约 `0.002` nats 的载荷漂移仍会翻转 `2/20` 个 Hard-20 判决；默认仍为 **无损 FP16（`layout 7`，`16×1M`）**，Q8 仅作为可选 `HY4_KV_Q8=auto`（`>=512K`）/ `=1` 并带 `-q8kv` 隔离——第二十四条证伪定律 |
| “把 `--context` 从 `1M` 减半到 `512K` 会自动把 `shared_state_bytes` 减半” | 错误：`StateCapacityBytes()` 运行在 `CommittedBackingPool` 提交 `14.76–17.18 GiB` 锁页 L1 后备之前、也在 Rank 1 的 `TpPeerStore` 副本填满 RAM 之前，于是 `FitSessions` 把 `full_context_sessions` 从 `2` 翻倍到 `4`，`shared_state_bytes` 升到 `31.13 GB`（比 `16×1M` 的 `30.57 GB` 高 `+0.56 GB`），在 `512K` 冷预填期间耗尽 Rank 1 的 `122 GiB` 内存 | `Step44StateCapEnabled()` 从 `host_left` 预留 `16 GiB` 给 L1 + OS/旁路服务（原始 `host_left` 允许时保留 `22 GiB` 最低承诺地板），锁定 `full_context_sessions = 2` 与 `shared_state_bytes = 13,771,530,640`（`12.83 GiB`，每 rank 释放 `~16.2 GiB`，双机 `VmSwap 0 kB`）；可用 `HY4_NO_STEP44_STATE_CAP` / `/tmp/hy4-no-step44-state-cap` 关闭，或用 `HY4_STATE_CAPACITY_GIB` 覆盖——第二十五条证伪定律 |
| “把 `Step45ShortNpuEnabled` 的 `min_op_rows` 从 `512 -> 256` 应在 XDNA2 上吃到 `T = 330..476` 短预填带” | `T=512 (pt=476)` 回退 **`-8% / +45 ms`**（`566.5 ms` 对 `521.1 ms` OFF / `525.9 ms` NPU-OFF），并引发 XRT 尖刺（`T=330` 达 **`1,703 ms`**、`T=768` 达 **`1,066 ms`**） | 512 行 XDNA2 频带有一半算力浪费在零填充上，`min_op_rows` 降到 `256` 使 NPU 算子数翻倍却只填半瓦片并触发 XRT 同步停顿；已回滚——第二十六条证伪定律 |
| “把 `Step45ShortPrefillEnabled`（`step7_moe_coal`）扩到 `T=65..255` 应改善中 `T` MoE” | 在 `~3–5` slots/expert 下只是 HBM 带宽噪声（`0.97×–1.06×`），且在 `T=111` 造成 1-token FP 归约顺序 argmax 翻转 | 中 `T` MoE 受 LPDDR5X 专家权重带宽限制，`~3–5` slots/expert 下合并只会重读权重而无收益，改变归约顺序又破坏贪心逐位一致；已回滚——第二十七条证伪定律 |
| “为 `T=128..159` 启用 `Step45ShortSp2Enabled` 应补上短 SP2 缺口” | 中性（`T=152` `1.00×`），且与 `T=129..143` 不兼容，因为 `ProjTiled`（`hy4_proj.hip.cpp:32`）与 `hy4_absorb_q_packed_pos0_f16_tiled`（`hy4_attn_wmma.hip.cpp:1432`）硬性要求 `n_tokens >= 64` | 低于 64 行的尾部落在分块核契约之外，而 SP2 频带本身也无实测收益；已回滚——第二十八条证伪定律 |

### 11.2 三层无损精度守门体系
任何算子改动上线前必须连续通过三道铁门：
1. **L1 算子单测门（[`hy4_ops_test.hip`](../../tests/models/hy4_flash/hy4_ops_test.hip) -> `HY4_OPS_OK`）**：与参考核在随机/极端张量上比对，同算法路径（如窄 `K` GEMV、3 合 1 投影、`96-WG` SK=2、160-slot MoE、2-Half SWA、批量 DFly2 融合）要求 **`memcmp == 0`（0-bit-diff）**。
2. **L2 端到端贪心逐位哈希门（`hy4bench.py`）**：`4K code 64` 冷预填与热缓存恢复均必须精确产出 **`sha256=6f6094b2c58153a6`**（及 256-token `4K/48K code & story` 固定哈希），且保持 `kNumericsId` 兼容不破坏 67 GB L2 NVMe 生产缓存。
3. **L3 全协议与高分辨率视觉门（[`verify-harness.py`](../../benchmarks/verify-harness.py) -> `49/49 PASS`）**：覆盖四挡原生思考、工具调用、Strict `json_schema` 约束投机解码、Anthropic `/v1/messages` 及最高 4K 分辨率多图并发预填（`b48` 为 `150.9 s`，`v0.5.1` 为 `70.6 s`，`v0.5.3` 为 `64.0 s`，`v0.6.0` 为 **`62.4–64.4 s`**）。Step 26 的 INT8 ViT 交换与 `FusedAttentionHy4WmmaV4` **不**放宽这道门：`49/49` 是在发布默认配置（FP16 KV + INT8 ViT 传输）上跑出来的，`2048²` 发票 OCR 校验是在其之上额外的一条 100% 精确断言。

---

## 12. 核心算子源码全景速查表

| 模块分类 | 源码文件 | 代表核函数 | 活跃批次区间 | `gfx1151` 资源（VGPR / LDS / Spill） | 核心技术标签 |
|---|---|---|---|---|---|
| **瘦批 GEMV & 融合** | [`hy4_gemv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp#L153-L845) | `gemv_kernel` / `split_gemv_kernel` | `T = 1..8` | `27–94` / `0–4 KB` / **`0/0`** | Wave32 FP32 直算、`triple/pair/swiglu` 横向融合、窄 `K` `kSlices=1/2/4/8` |
| **小批 WMMA & SK=2** | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L663-L1486) | `dense_f16_small3_kernel`<br>`dense_f16_small_sk2_kernel`<br>`dense_f16_small_swiglu_kernel` | `T = 8, 9..64` | `127–190` / `4.6–13.8 KB` / **`0/0`** | `17..64` 三路融合、`K>=1024` `80–96 WG` Split-K=2、`160`-块 SwiGLU |
| **预填稠密 WMMA** | [`prefill_fp16.hip`](../../src/families/qwen/kernels/prefill_fp16.hip#L849-L865) | `HalfPrefillGemmKernel<128,128,4,4>` | `T >= 512` | `140–164` / `32 KB` / **`0/0`** | 消除旧 `<128,256>` 溢出，稳定 **2 WGs/WGP** 双驻留 |
| **MoE 路由 & 解码核** | [`hy4_router.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp#L39)<br>[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2941) | `router_topk_warp512_kernel`<br>`routed_f16_small512_kernel` | `T = 2..64` | `98–124` / **`8.5 KB`** / **`0/0`** | 单 Warp 512 选 16；16-slot + 半精度尾 LDS + `Q6_K` 预取 -> **3 WGs/WGP** |
| **MoE 大块预填核** | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L2432-L2455)<br>[`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L209) | `routed_f16_160_512_kernel`<br>`routed_f16_160_dn_2wg_kernel`<br>`moe_wsum_16x1536_fast_kernel` | `T >= 1024` | GU: `186` / `46.7 KB` / **`0/0`**<br>DN: **`168`** / `46.7 KB` / **`0/0`** (2 WG)<br>WSum: `69–77` / `0` / **`0/0`** | 非对称 160-slot GU + 2-WG/WGP `Q6_K` Down；`uint4` 无取模加权求和 |
| **MLA 吸收投影** | [`hy4_proj_gemm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_proj_gemm.hip.cpp#L406-L615) | `absorb_q_128x512_kernel`<br>`proj_batched_256x256_grid_kernel` | `T >= 128` | `156–174` / `40–64 KB` / **`0/0`** | 单 WG 全 512 列吸收 + 64 维精确 RoPE，`67.1 MB` `b_q_` 仅读 1 次 |
| **SWA / MLA 注意力** | [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp#L111-L1835) | `SwaPrefill128Kernel`<br>`MlaPrefillFastKernel`<br>`MlaPrefillKernel<kSplitD=8>`<br>`DflyMlaBlockKernel` | 预填 `T >= 512`<br>解码 `T = 1..64`<br>DFly2 `8×ns` | SWA128: `192` / `59.1 KB` / **`0/0`**<br>MLAFast: **`167` / `10 KB` (32 waves)**<br>DecSplit8: `182–188` / **`0/0`** | SWA `16q×8h` 预取；MLA 寄存器直装稀疏 KV + Wave 私有归约；DFly2 块直读 KV |
| **稀疏 Indexer** | [`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp#L3126) | `prune_exact_reg_kernel<false/true>` | 单流 / 多流 | `190` / `4 KB` / **`0/0`** | `iq` 锁寄存器 + `kGroup=2` 双缓冲池预取，`idx.prep 29ms -> 1.0ms` |
| **iHC & 跨机 Stage** | [`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp#L1931-L2945) | `hc_step_fused_1024_kernel`<br>`hy4_stage_partial_f16_kernel` | 全批次 | `12–19` / `0.25–1.3 KB` / **`0/0`** | 5 步 iHC 状态转移单核融合；尾 WG 自清零省去 ~95 次/步 `hipMemsetAsync` |
| **词表头 & DFly2 融合** | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp#L3396-L3650)<br>[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp#L684-L1092) | `head_q4k_gemv_kernel<1..6,kTop2>`<br>`head_argmax_quant_wmma_kernel`<br>`dfly_residual_norm_f16_kernel`<br>`dfly_fuse_prep/gate_batch_kernel` | 草稿 `1..6`<br>验证 `1..64` | HeadQ4K: **`49–76`** / **`0/0`**<br>HeadWMMA: `120–248` / **`0/0`**<br>DflyFuse: **`9–32`** / **`0/0`** | 草稿头带宽 `-47%`；主干零 DRAM Logits 归约；DFly2 10 处过渡与 `18->2` 批量融合 |
| **XDNA2 NPU 桥接核** | [`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp#L54-L325) | `hy4_npu_encode_q8_weights_kernel`<br>`hy4_npu_pack_a_f16_kernel`<br>`hy4_npu_attn_gate_epilogue_f16`<br>`hy4_npu_linear_epilogue_f32` | `T >= 512`<br>(含混合 `T=516`) | `8–24` / `0` / **`0/0`** | 88 算子 `2.00 GiB` BFP16 瓦片编码与解包门控融合，配合 WB 4 线程搬运突破 118W 墙 |
| **KV 环存与批量表**（Step 16） | [`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `hy4_kv_store_ring_f16_multi` + 单次 `BatchKvTables` 上传 | `T = 2..64` 批步 | `~40` / `0` / **`0/0`** | 单次多层环存发射 + 单次表上传，每批步省去 **`210` 次小算子与 `30+` 次 H2D 拷贝** |
| **Indexer 瘦队列**（Step 16） | [`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp) | `prune_thin` | 解码 `T = 1..64` | **`70–74`**（原 `213`）/ `2–4 KB` / **`0/0`** | VGPR `213 -> 70/74` + 自清零到达协议 -> **每步少 `24` 次 `hipMemsetAsync`** |
| **视觉 ViT WMMA**（Step 22–23） | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | **`Bf16GemmWmmaHy4`**<br>**`FusedAttentionHy4Wmma`**（V2）<br>**`FusedAttentionHy4WmmaV3`** | ViT 预填（任意图尺寸） | GEMM：**`138` / `20,480 B` / `0/0`**，`SCR = 0`<br>Attn V2：**`179` / `28,928 B` / `0/0`**，`SCR = 0`<br>Attn V3：**`242` / `35,072 B` / `0/0`**，`SCR = 0`（`1` WG/CU） | 替代 `hipblasGemmEx` 标量 FMA 回退；`128×128×32` 瓦片 + `80 B` 无冲突 LDS 步长；V2 `64×64` 瓦片、Q 驻留寄存器、`uint4` K/V union LDS、`exp2f`、`prob_reg[32]` 全展开；V3 `256×64` + 16 waves、分数留 VGPR（无 `p_lds.f32`/`stats`）、宽度 16 行最大值蝶形、`Exp2Fast` + `PackBf16Pair` 波私有 `sP[16][16][24]`、每 K 瓦片 `2` 次屏障 -> **`18.1–19.0 TFLOPS`**，相对 V2 **`1.60×`** / 相对标量 **`2.34×`** |
| **16 线程直接 `::pread` 加载**（Step 23） | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `FastUploadPool` + `GgufReader::GetMappedRegions()` + `posix_fadvise(POSIX_FADV_DONTNEED)` | 双机冷启动 | —（主机 I/O 路径，无核函数） | 15 个读线程 / 共 16 线程、二分区间解析、`pinned[slot]` 双缓冲暂存（`100%` 保持 SVM 不变量，短读回退 `std::memcpy`）、`1 MiB` 条带、`~2 MiB` 批量专家行 `::pread()`；冷启动 **`59.3–61.7 s`**（相对 `v0.5.0` **`-37% .. -40%`**，相对 `v0.4.0` `5.5×–5.7×`） |
| **硬件 SDMA 恢复**（Step 20） | [`copy_engine.cpp`](../../src/core/hip/copy_engine.cpp)<br>[`tp_executor.cpp`](../../src/cli/serve/tp_executor.cpp) | `HsaCopyEngine`（`restore_beside_decode`）+ FIFO `LoadWorkerLoop` | 解码期间的热/冷 L2 恢复 | —（DMA 队列，无核函数） | NVMe→H2D 改走 SDMA 硬件队列；并发 `49K` 恢复停顿 **`-58.3%`**、冷启动停顿 **`-96.6%`** |
| **无锁 RDMA 完成**（Step 21） | [`verbs.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/verbs.cpp) | 原子 `poisoned_` / `queued_` CQ + `job_spin_us_ = 2000` | 全部集合通信 | —（host/verbs 路径） | 零互斥完成 + `2 ms` 自旋：热 `6×48K` **`+5.8%`**，空闲 **`0.0%` CPU / `16.0 W`** |
| **锁页 RDMA 底座**（Step 24、P0） | [`verbs.cpp`](../../src/models/qwen38_flash_next/kernels/rocm/verbs.cpp) | `MapFixedBuffer` / `UnmapFixedBuffer`（`memset` -> `MADV_DONTFORK` -> `mlock` -> `hipHostRegister(Mapped)`） | 双机冷启动与全部交换 | —（主机内存注册路径） | 注册前先预缺页 `288 MiB` 固定收发窗口（`0x6000_0000_0000..0x6000_1200_0000`）；线上 `smaps` 为 **`Locked: 147456 kB × 2`** 且 `VmFlags: lo dc`，`1.76 s` / `0.89 s` 内存压缩尖刺下**零 GPU 缺页** |
| **VMM 回收刹车与多轮缓存体验**（Step 24，上游 `#1363` / `#1894` / `#1938`） | [`ledger.*`](../../src/mem/ledger.cpp)<br>[`state_page_pool.*`](../../src/core/hip/state_page_pool.cpp)<br>[`retention.*`](../../src/cache/retention.cpp) | `HostRefaultedFileBytes()` + `kReclaimPause` / `kHighPages` 归还；互斥 `HostReserve` + 防下溢下界；`turn_reused` / `frontier_used` + 6 元组 `PressureOrder` | RAM/VRAM 缓存压力 | —（主机策略路径） | `/proc/vmstat` 的 `workingset_refault_file` 触发暂停回收 `60 s` 并归还 `kHighPages` 以上冗余页；预热页受 `2× HostFreeFloorBytes()` 门槛约束；被续写的深会话与刚恢复的重试副本后于刚准入的短检查点被淘汰（`sizeof(RetentionPolicy) = 11,392 B` 不变） |
| **视觉嵌入 LRU 与多图 TP2 DP**（Step 24） | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `Encode()` 嵌入 LRU（`EmbeddingCacheKey`）+ `EncodeImagesDataParallel` + `kWorkspacePool16kMaxPatches` | 多图视觉预填 | —（设备缓冲；复用 Step 22–23 ViT 核） | `256 MiB` sha256 备忘，键含像素 + grid + 宽度 + 全部四个派发开关（命中 `1.3–5.2 ms`、0 次发射）；锁步奇偶分机 + `<= 24 MiB` `ExchangePartial` 分块与零填充不对称尾部；`8192 -> 16384` patch 池；`worker_scratch` 复用省去每次 `LoadWeights()` 约 `7,200` 对 `mmap`/`munmap` 与约 `3.6M` 次 minor fault |
| **单图高分 TP2 并行 ViT**（Step 25） | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)<br>[`vision_encoder.hpp`](../../src/models/hy4_flash/vision_encoder.hpp)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `EncodeTp2` + `FusedAttentionHy4WmmaV3<kOutStride>`<br>`QkvSplitHalfHy4`<br>`PackF32ToBf16Hy4`<br>`AddBf16PairBiasResidualHy4`<br>`SyncTpVitDecision` | 单图 `>= 8192` patch（`1536²` 及以上） | 注意力 `<1152>` / `<576>`：**`242` / `35,072 B` / `0/0`**，`SCR = 0`<br>FFN `Bf16GemmWmmaHy4`：**`138` / `20,480 B` / `0/0`**，`SCR = 0`<br>辅助核：`14` / `5` / `12` VGPR，均 `SCR = 0` | 每机 `8` 头（`kHalfHeads = 8`、`kHalfHidden = 576`）；stride 提升为模板参数，使两个半宽实例都保持 V3 的驻留形状且**零溢出**；FFN `2160 + 2144 = 4304`，两者 `% 16 == 0`，`Bf16GemmWmmaHy4` 保持 **100% WMMA**；零 LDS 辅助核不会挤掉驻留 WG；默认流 `nullptr` 上的分块 **BF16 AllReduce + 融合 BiasResidual**（零溢出、可交换、`hidden` 逐位一致）；8 字节 `SyncTpVitDecision` 带来锁步 LRU 命中与非对称开关免疫 -> `2048²` 端到端 **`-13.5%`** / 纯 ViT **`-28.1%`**，`3072²` **`-21.2%`**，`1024²` **`0.0%`** |
| **首 token 预取与启动预留**（Step 25） | [`runner.cpp`](../../src/models/hy4_flash/runner.cpp)<br>[`component_cache_resources.cpp`](../../src/core/hip/component_cache_resources.cpp) | `Hy4TextRunner::PreviewFirstToken()`<br>`Step25BootReserveEnabled()` + `GrowAhead(min(4 GiB, budget / 2))` | 磁盘恢复 / 热 TTFT 与启动 | —（主机 logits + `hipMemCreate` 路径，无核函数） | 预取在阻塞式 L1 `Capture()` **之前**用 Rank 0 的逐会话主机 logits 选出首 token，由 `hy4.pending() < 0` 守卫使 `CheckPreviewResult` 保持逐位一致（零 RDMA）；修正 `disk_step != 0` 的预留算法，使 `--cache-ram-bytes 16G` 在 `StartServing()` 前于双机预留 **`4.00 GiB`**（`743 / 730 ms`），而 `--cache-ram-bytes off` 保持 `512 MiB` -> `48K code` 磁盘 TTFT `3,605.2 -> 329.8 ms`（**`10.9×`**），`48K story` `5,209.3 -> 222.1 ms`（**`23.5×`**），热 `p50` **`-20.8%`** |
| **十二会话融合池**（Step 26，Track 1A） | [`tp_control.cpp`](../../src/cli/serve/tp_control.cpp)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp)<br>[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)<br>[`hy4_dense.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp) | `DflyMlaBlockKernel`<br>`dfly_slot_prep_batch_kernel`<br>`Hy4DflyMlaMeta` / `Hy4DflySlotMeta` `[8] -> [12]` | 至 `12` 会话 | `DflyMlaBlockKernel`：**`177 / 178` / `37,056 B` / `0/0`**，`SCR = 0`<br>`dfly_slot_prep_batch_kernel`：**`13` / `SCR = 0`** | `kMaxBatchMembers 8 -> 16`、`kMaxBatchSessions` / `kDflyMaxSessions` `6 -> 12`、`kDflyBatchRows = 96`、`kMaxBatchSyncWords = 792`、`SupportedPlans 2..12`、解码宽度 `12`；十行元数据拓宽让两个核在 FP16 上对十二会话保持**融合** -> `12×48K` **`+13.3%`**、`conc 12` **`+7.1%`**、`6×48K` **`+4.2%`** |
| **`Q8_0` MLA KV 套件**（Step 26，Track 1B —— 可选 `HY4_KV_Q8=1`） | [`hy4_mla_q8kv.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp)<br>[`cache_adapter.*`](../../src/models/hy4_flash/cache_adapter.cpp) | `Hy4Q8KvRow`（`672 B = 42 × uint4`）<br>`Hy4DflyMlaMeta12`<br>`CompactTreeKvQ8Kernel`<br>`hy4_q8kv_test` | MLA 全注意力行与 layout-6 恢复 | **`40/40`** 个核 `VSP=0, SSP=0, SCR=0`（`-O3 -g0`，无 `-ffast-math`） | `qs[512]@0` + `scales[16]@512` + 精确 FP16 `kpe[64]@544` = 相对 `1,152 B` 的 **`-41.7%`**；SP2 不透明 `uint4` 分块（`sp2_kv_w = 336`，`336 % 8 == 0`）使 MLA `q_pack` RDMA 降 `-41.7%` 且冷 `48K` 保持 **`1,539.9 tok/s`**；layout-6 把 SWA 裁到 `4,607 -> 512` 行（`lo_t = max(lo, p - window + 1)`）-> `50K` 检查点 `999 -> 529.3 MB`（**`-47.0%`**）、`512K` 槽位 `3 -> 5`、`50K` 恢复 TTFT `183.0 ms`（哈希逐位一致 `5da759d0f79ca987`）；因 `46/49` 而保持默认 FP16（见 §11.1） |
| **宽树 / PLD 投机**（Step 26，Track 2） | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)<br>[`runner.cpp`](../../src/models/hy4_flash/runner.cpp) | `LookupPromptNgram`（`mlen < 8u -> 24u`）<br>`SharedNgramCorpus`（`262,144` token 环）<br>`IngestContinuation`<br>混合批量 PLD + `SyncRank0Int` | 单流、采样、批量与语法约束 | —（主机侧 Rank-0 索引，**零** RDMA） | `k1_extra = 26` 固定包使非对称开关永不拖步；`15` token 零 DFly2 bypass（含采样 `SampleVerifier`）；语料 `~4.3 MiB`、`uint64_t` 槽位戳、`-1` 会话/图像哨兵、RAII `ScopedSpecVerifyFlag`；树默认 `kMaxTreeFrontier 4 -> 6`、`max_tree_nodes 12 -> 16`、`max_frontier 4 -> 6`；批量 PLD 跳过 `HasConstraint()` 成员，仅一次 4 字节同步 -> `4K 64` **`2.71×–2.76×`**、`4K 256` **`2.00×`**、`48K story` **`2.15×`**、代码编辑 `temp=0` **`+23.6%`** / `temp=0.7` **`+37.8%`**，哈希全部精确 |
| **INT8 ViT TP2 交换与 `FusedAttentionHy4WmmaV4`**（Step 26，Track 3） | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `PackF32ToInt8Group64Hy4`<br>`AddInt8PairBiasResidualHy4`<br>`StartPartial` / `FinishPartial`（两半重叠）<br>**`FusedAttentionHy4WmmaV4<kOutStride, 320>`** | ViT 预填 + TP2 交换 | Pack：**`10` / `0`**，`SGPR = 10`，`SCR = 0`<br>Add：**`13` / `0`**，`SGPR = 14`，`SCR = 0`<br>Attn V4：**`217` / `38,144 B` / `0/0`**，`SGPR = 17`，`SCR = 0` | 每 patch `1,232 B` 逐 group-64 对称 INT8（`1,152` int8 + `18` FP32 缩放 + `8` 对齐）= 相对 `2,304 B` BF16 的 **`-46.5%`**；`MaterializeFp32` 击穿 `-ffast-math` 合并，使 `rank0 + rank1` 严格可交换（0 位差异）；`320×64` / `20` waves / `640` 线程，相对 V3 逐位一致（`cos = 0.9999971`），注意力快 **`7.9–8.1%`**（`256×64` 的 `+2.1%` 与 `128×64` 的 `+4.9%` 被否决）-> `2048²` 端到端 **`-5.7%`** / ViT `-15.3%`，`3072²` **`-8.8%`** / `-16.7%`，`2048²` 发票 OCR 100% 精确 |
| **多请求预填合批、96 行验证与 `batch_mode` SP2**（Step 27–28） | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)<br>[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)<br>[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)<br>[`text_generation_scheduler.cpp`](../../src/cli/serve/text_generation_scheduler.cpp) | `PrefillBatchMulti` + `use_sp2_pipe`（`batch_mode`）<br>`hy4_head_argmax`（`<=64` 行分块至 `96`）<br>`SelectBatchMultiImpl`（`kPruneMaxMultiTokens = 96`）<br>`routed_f16_64`（`kLazyWeight`）与 `routed_f16_wide` | 突发预填 `T <= 4,096`、验证 `T <= 96`、`T >= 128` 批 | `head_argmax_*`：**`0/0`**，`SCR = 0`<br>`hy4_indexer`：**`65/65` `0/0`**，`SCR = 0`<br>`routed_f16_64`（`6/6`）与 `wide`（`9/9`）：**`0/0`**，`PRIV = 0` | `kPrefillBatch = 23`（`kVersion = 25`）、`StepPrefillBatch` 纯突发扩至 `2,048/条` 与 `4,096` 总行 + `batch_mode` SP2（按 run 精确 `EnsureIndexerScores`）、突发并行 `AcquireDeferred` + 双机 `event_leases = 217`、`PublishImmediateFirstTokenPreview`，以及 `Z_BEST_SPEED` V2 视觉传输（`35.8×–36.0×` + 48 KiB 探针）+ `<= 4,607` 弹性单块 `2048²` -> Steady `C=12` TTFT **`-75.7%`**、32K 热 Agent `C=12` **`-66.6%`**（Step 27）再降 **`-20.4%`**（Step 28）、1K 冷突发 P95 **`-27.1%`** |
| **视觉注意力 V5**（Step 29） | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | **`FusedAttentionHy4WmmaV5<kHidden / kHalfHidden>`** | ViT 预填、单图 TP2 与多图数据并行 | **`VGPR=234` / `LDS=38,144 B` / `PRIV=0, VSP=0, SSP=0`**，`SGPR=17`（V4：`217` / `38,144 B` / `0`） | 8 VGPR 全局 K/V 寄存器预取；`seg`-major `sVt` 暂存（`key = tid % 64, seg = tid / 64`）在同等 `38,144 B` LDS 下消除 9 路 bank 冲突；循环底部 `__syncthreads()` 保持无条件（条件式会切开循环锁存 CFG 并溢出 `416–440 B`、`VSP=142–143`）-> `992²`/`1024²`/`2048²` 相对 V4 全 0-bit diff，注意力 `-11.0%`，微基准 `-9.9%..-12.1%`，`2048²` 端到端 `-3.11%`、`3072²` 端到端 `-4.21%` |
| **融合批内树校验与提交**（Step 29，可选 `HY4_STEP28_BATCH_TREE=1`） | [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)<br>[`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp)<br>[`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp) | `hy4_mla_prefill_tree_multi_f16[_out_half]`<br>`hy4_compact_tree_kv_batch_f16`<br>`hy4_indexer_commit_tree_batch` | `C = 2..6` 树校验 `T <= 96` | MLAFast：**`169–174` / `10,240 B` / `0/0`**<br>MLA 稀疏：`176–185` / `27,904–37,056 B` / **`0/0`**<br>KV 批压缩：**`8` / `0` / `0/0`**<br>Indexer：`7`（`store`）/ `20`（`pool`）/ `2,048 B` / **`0/0`** | 用各一次融合发射取代逐会话串行树 MLA、树 KV 压缩与树 Indexer 提交（惰性 8 槽 `3,760 B` / `11,872 B` 元数据环 + 2 次连续 D2D `iv`/`ig` 拷贝）；`TestStep29BatchTreeOps` `HY4_OPS_OK` 且融合对串行 0-bit diff -> 相对 SerialTree `+1.4%..+5.2%`，采样故事上仍比 Linear 低 `-3.1%..-5.12%`（`T = 30 -> 54` 校验屋脊线，第十四条证伪定律） |
| **混合负载投机骑乘与 `layout 7` 检查点裁剪**（Step 29） | [`policy.cpp`](../../src/sched/policy.cpp)<br>[`text_generation_scheduler.cpp`](../../src/cli/serve/text_generation_scheduler.cpp)<br>[`runner.cpp`](../../src/models/hy4_flash/runner.cpp)<br>[`cache_adapter.hpp`](../../src/models/hy4_flash/cache_adapter.hpp)<br>[`component_text_cache.cpp`](../../src/cli/serve/component_text_cache.cpp) | `PrefillBesideDecode` 骑乘（`LookupBatchPld` + `DraftBatchNext` + `SyncBatchSpec`）<br>`kCheckpointLayoutFp16Trim = 7`<br>`BesideDecodersSlice 512 -> 768` | 混合预填伴随解码；`4K..48K` 检查点恢复 | —（调度/主机缓存路径，无新核函数） | `TextMixedDecode::max_tokens` 打包进 `BatchMember::token`（TP2 协议零破坏、双机摘要一致），在 `kMaxVerifyRows = 96` 与活阈值 `HY4_MIXED_RIDER_K`（默认 `5`）下每个 `~750 ms` 步完成 `rider_toks = 16–24`；自适应 `prefer_decode_rounds`（`350 ms` 阈值）；SWA 裁剪 `4,607 -> 512` 行且 MLA 行保持精确 FP16（`1,152 B/行`），带 `-swatrim` `state_abi` 一致性后缀 -> 混合 `4×1024 + 16K` 预填 `+14.9%`、4 流解码 `+57%..+81%`，`~4K` 检查点 `221.7 -> 88.0 MB`（**`-60.3%`**），`15 s` 持久化让出使冷预填均值 `+2.74%` |
| **ViT 融合尾 GEMM V2**（Step 30） | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip) | **`Bf16GemmWmmaHy4V2<VitGemmEpilogue>`**（`kPlainF32`、`kBiasGeluBf16`、`kBiasBf16`、`kBiasResidualF32`、`kInt8Group64`、`kBiasErfGeluBf16`） | ViT 预填（任意图尺寸） | 模式 `0,1,2,3,5`：**`156`**；模式 `4`：**`180`**；`LDS = 20,480 B`；`PRIV=0, VSP=0, SSP=0` | `128×128×32`、8 wave、末 K 瓦片剥入寄存器、**零条件屏障**；`kInt8Group64` 用宽度 16 蝶形把 `1,232 B` TP2 INT8 包直接在寄存器里拼成（不过 F32 全局内存），`kBiasErfGeluBf16` 给 `mm.0` 投影精确 erf-GELU；`use_gemm_v2` 加入 `EmbeddingCacheKey`；V1 逐字节保留在 `HY4_NO_STEP30_VIT_GEMM` 后 -> `992²`/`1024²`/`2048²` 全 `0-bit diff`，`rocprofv3` GEMM+EPI `-25.7%`（`673.70 -> 500.66 ms`），ViT 总时长 `-8.4%`，在机 TP2 `-72.7 ms` / `-89.4 ms` |
| **采样 Top-4 词表头与收紧树**（Step 30） | [`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp) | **`hy4_head_top4`**：`head_top4_q4k_gemv_kernel<1,2,4,6>`、`head_top4_bf16_wmma_kernel`、`head_top4_quant_wmma_kernel`、`head_top4_reduce_kernel` | 采样解码 `1..6`、校验 `T <= 96` | Q4K GEMV：**`50–76` / `128–768 B` / `0/0`**<br>WMMA：**`89–129` / `4,608 B` / `0/0`**<br>归约：**`32` / `8,192 B` / `0/0`**（`PRIV=0`） | 4 步**无分支交换网络**归约（带分支的初版审计为 `PRIV=48`）；仅在 `uses_random_sampling() && cfg.constraint == nullptr` 时经 `SyncRank0Flag` 进入，贪心/语法约束零 RDMA 开销；`TestStep30HeadTop4` 为 `HY4_OPS_OK`；512 专家屋脊线（每条额外校验行 `+1.22 GB` 读取 = `+5.5 ms`，每节点回本命中概率需 `> ~0.18`）正是默认改为物理收紧 `TIGHT_1.0` 树（`max_nodes=5`、`max_frontier=4`、`k=3`）的原因 -> 采样 `temp=0.7` **`+1.7%`**、`temp=0.9` **`+1.0%`** |
| **NPU Arena-2 尾核**（Step 30，可选 `HY4_STEP30_NPU_ARENA2=1`） | [`hy4_npu.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp)<br>[`npu_offload.*`](../../src/models/hy4_flash/npu_offload.cpp) | `hy4_npu_swiglu_epilogue_f16_kernel`<br>`hy4_npu_linear_add_epilogue_f32_kernel` | `T >= 512` | SwiGLU：**`66` / `0` / `0/0`**<br>LinearAdd：**`22` / `0` / `0/0`** | 第二个 `<= 2 GiB` 权重 BO（`arena2_`，`1,296.00 MiB`，`207` 算子：`shexp`/`routed_up`/`wq_a`/`wq_b`）在两块 NPU 上以 `286.9–299.0 ms` 上传完成、`0` 错误；SwiGLU 尾核避免堆叠 `shexp` NPU 输出再走一遭全局内存，LinearAdd 在单次发射内完成 BF16 解包 + FP32 残差累加；每个算子组均输给 GPU 重叠（`SHEXP_ONLY` `+0.77%`、`ROUTED_UP -15.9%`、`WQA -9.8%` **且哈希偏移**、`WQB -6.7%`、`ALL -11.7%`）-> **默认关闭**（省 `1,296 MiB/rank` / `2.53 GiB` 主机内存与 `~290 ms` 首块上传），第十七条证伪定律 |
| **ViT `kQkvSplitBf16` 与中 `T` 分派**（Step 31） | [`vision_encoder.hip`](../../src/models/hy4_flash/vision_encoder.hip)<br>[`hy4_ops.hpp`](../../src/models/hy4_flash/kernels/rocm/hy4_ops.hpp) | **`Bf16GemmWmmaHy4V2<kQkvSplitBf16>`**<br>`dense_f16_kernel` `m3/w3` 三合 + `wq_b` 对<br>FP16 注意力头 + WMMA `wv_b`（`T <= 127`） | ViT 预填；中 `T` `64..128` | **`205` / `20,480 B` / `PRIV=0`**；`dense_f16` `24/24` `PRIV=0` | 把 QKV 切分融进 V2 GEMM 尾（`0`-bit diff），每遍 TP2 ViT 消除全部 `54` 次独立 `QkvSplitHy4` 发射 -> `rocprofv3` `2048²` **`-29.74 ms` / `-5.4%`**，实机 TP2 **`-70.8 ms`**；中 `T` 闭合换来 **`+4.0%`**（`conc 12` `K=6` `T=84`）、融合 iHC **`+1.4%`**、`dense_f16` **`+0.5%`** |
| **在途检查点与完整 `MlaPrefillFastKernel` 闭合**（Step 32） | [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | **`MlaPrefillFastKernel`**（完整分派）<br>`kPrefillThrough` / `kBeginInPassCapture` / `kEndInPassCapture`<br>可选 `SwaPrefill64Kernel<*, true>` | MLA `T >= 1` 单流与多流；`kMulti` SWA `T >= 65` | **`167..174` / `10,240 B` / `42/42` `PRIV=0`**<br>可选 SWA64：`183` / `55,552 B` / `PRIV=0`（1 WG/WGP） | 一次不切分 42 层 pass 内的零切分 FIFO 网格捕获 -> TTFT **`-14.7%`** / **`-12.0%`**（预填 `+17.1%` / `+13.3%`），`100%` 逐位一致；MLA_FAST 闭合带来稀疏 MLA **`-28.0%..-30.7%`**、`kMulti` SWA **`-13.2%`**（合计 `-4.72 ms/step`）、`T=420` **`-17.3%`**；`SwaPrefill64Kernel` 在 `T=3,600` 慢 **`+26.9%`**（#18，默认关闭） |
| **采样骑乘与零溢出 Prune/Router**（Step 33） | [`hy4_indexer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp)<br>[`hy4_router.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp)<br>[`component_text_cache.cpp`](../../src/cli/serve/component_text_cache.cpp) | **`prune_exact_occ_kernel`**（`kGroup=4`）<br>**`router_topk_lds_kernel`**（33-stride 填充）<br>单次发射融合 MoE 预处理（`T <= 128`） | prune/解码；路由；MoE 预处理 `T <= 128` | **`189` / `16 KiB` / `69/69` `PRIV=0`**（`launch_bounds(128,8)`）<br>**`16` / `24 KiB` / `5/5` `PRIV=0`**（原 `PRIV=144`） | `0`-bit diff 零溢出重写；采样/约束混合骑乘（资格 `0% -> 100%`、解码 `+5.6%`、`max_itl -6.2%`）；`WarmDisk` 热 L1 提升（`7.7–11.8 ms` 对比 `35–125 ms`）；MoE 预处理 `-1.79%`；`16K` 冷预填峰值 **`1,566.6 tok/s`** |
| **图像后投机与词表行辅助核**（Step 34） | [`hy4_layer.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp)<br>[`runner.cpp`](../../src/models/hy4_flash/runner.cpp)<br>[`tp_peer_store.hpp`](../../src/cli/serve/tp_peer_store.hpp) | `PostImageTreeSafe` + `rope_delta` 提交池化<br>**`hy4_gather_rows_f32`** / **`hy4_scatter_rows_f32`**<br>**`hy4_stitch_tp2_vocab_f32`**<br>`SetNextVerifyLogitRows` / `OutputHeadBatch` / `CollectLogprobs` | 视觉后树/PLD；词表 `M <= 4` / `M > 4` | **`9..20` / `0` / `PRIV=0`**（3/3 词表辅助核） | `rope_delta` 平移 1D 提交池化 + 图像跨度 `-1` PLD 边界解锁视觉后 16 节点树 -> `MM_TREE` 语料预热 **`+79.5%`**（`39.5 -> 70.9 tok/s`）、`MM_CODE` **`+6.4%`** `0`-bit diff；`M <= 4` 半词表 `197.2 MB` + TP2 拼接输出（相对 `483.3 KB` 零填充 AllReduce 线路字节减半），`M > 4` 单次 `394.4 MB` 头读取 + 锁页子集 D2H（`-83%`）；可选两阶段子集 GEMM 读取 `591.6 MB` -> 慢 **`+36%`**（#19，默认关闭）；对称 `24 GiB/rank` L1 借调 |
| **`DirectIoRing` 零页缓存 NVMe 恢复**（Step 35） | [`direct_io.hpp`](../../src/core/platform/direct_io.hpp)<br>[`fs.hpp`](../../src/core/platform/fs.hpp)<br>[`disk.cpp`](../../src/cache/disk.cpp)<br>[`tp_peer_store.cpp`](../../src/cli/serve/tp_peer_store.cpp) | `OpenAtDirect`（`O_CREAT\|O_EXCL` + `O_DIRECT`）<br>**`DirectIoRing`**（`IORING_REGISTER_BUFFERS`、`READ_FIXED`/`WRITE_FIXED`）<br>Rank 1 `8 × 4 MiB` 预取 + 4 深 SDMA `CopyRowsIn` | L2 `.bin` / `.tps` 冷恢复 | —（主机 I/O 路径，无设备核） | 4 KiB 对齐直接 I/O；`hipHostMallocCoherent` 锁页暂存经 `IORING_REGISTER_BUFFERS` 注册并在 `<= 8 MiB` 分块上提交，非 `EINTR` 错误重同步、`EINTR` 安全 `Truncate`、运行时 `EINVAL` 缓冲回退；尾部零填充 + `ftruncate` 保持 `.bin`/`.tps` 兼容；`576`-byte MLA 行采用 `std::lcm(row_bytes, 4096) = 36,864 B` 对齐（每条 `1 MiB` 通道 `1,792` 行）；跳过 16 线程 `POSIX_FADV_WILLNEED`；Rank 1 惰性 `8 × 4 MiB` 并行池 + `noexcept` 回退 -> `cache_restore_ms` **`749.29 -> 293.48 ms`**（**`2.55×`**、`-60.8%`），页缓存 **`1,250.11 -> 0.00 MiB`**，`0`-bit 贪心一致 |
| **`DFly2.1` 草稿器与 PLD 预旁路**（Steps 36–37） | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp)<br>`tools/convert_dfly2_1.py` | `DflyDraftBatch` `B1/B2/B3` `hipGraph`<br>`fuse012` + `attn_causal`<br>`logit_correction` + `scale_and_conf` | 草稿 block-8 / 批 | —（草稿图 + 核函数，`PRIV=0` 族） | 块内因果 block-8 MLA、低秩 128 Q8/BF16 LC（`3,200` 维置信度）、紧凑 `base_logits`、`19`-float TP2 PLD 旁路包、`O(1)` 最新优先查找、`HasRankSymmetricSelfPld6` 对称门控 |
| **Engram 热行缓存与草稿批图**（Step 38） | [`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `DflyDraftBatch` `B1/B2/B3` `hipGraph`（`512` 项缓存） | Engram 热行 | —（主机缓存 + 图路径） | `HostAvailableBytes` 自动扩缩：`6,672 MiB` / `67.1M` 行（`>= 96 GiB`）、`3,336 MiB`（`>= 64 GiB`）、否则 `512 MiB`；`HY4_ENGRAM_CACHE_MB`；默认开启 `DFly2.1` Q8 LC 镜像 |
| **在线后缀自动机 `SessionSam`**（Step 39） | `src/models/hy4_flash/suffix_automaton.hpp` | 惰性 `64` 探针溢出 `SessionSam` | 在线后缀索引 | —（主机在线 SAM，激活 `~8.7 MiB` / 空闲 `0 B`） | 双缓冲 `2 × 32,768 = 65,536` token 窗口、`5,735` 次 oracle 校验、80 条审计日志 `+19.75%`；本地 DFly 变体可选关闭（`-3.35%`） |
| **原生 `1M` VMM `state_pages` L1 池**（Step 40） | [`cache_adapter.cpp`](../../src/models/hy4_flash/cache_adapter.cpp)<br>[`tp_executor.cpp`](../../src/cli/serve/tp_executor.cpp) | 零 `userptr` `2 MiB` VMM `state_pages` 池 | `1M`（`1,048,576`）上下文 | —（VMM 页池，无设备核） | `HY4_STEP40_BOOT_RESERVE_GIB` 默认 `16`，拒绝运行时 `hipHostRegister` 回退（`long_term_pinned_bytes=0`）；`>512K` `prefill_lookahead` 不重叠修复 |
| **无损头筛选与 XOR-swizzle F16 MLA LDS**（Step 41） | [`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp)<br>[`hy4_f16_mm.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp) | `41B` `s^2/27` 2-bit 头筛选<br>`41C` XOR-swizzle F16 MLA LDS + `Q8Half` 加载器<br>`41D` `InstantiateGraph` 栅栏 | 解码头筛选；MLA 预填/解码 | `41B` `56.0 MiB` 草图 / `0.53 MiB` scratch；`41C` `kWholeFrag` 溢出守卫；`100%` `PRIV=0, VSP=0, SSP=0` | `41`-float 列抖动 2-bit 筛选、无填充 XOR-swizzle LDS（8K 预填 `+1.43%`）、`InstantiateGraph` 流查询栅栏、空闲缓存尾部裁剪 / `returns_memory` / `grid_reach` / `OnStatePage` / `starved`；`41A` 可选关闭（`-9.0%`） |
| **确定性验证、字节对齐 PLD 与非对称批**（Steps 42–43） | `src/models/hy4_flash/byte_pld.hpp`<br>[`text_generation_scheduler.cpp`](../../src/cli/serve/text_generation_scheduler.cpp)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `N7_F3` 贪心 `DFly2.1` 树（`nodes=7, frontier=3, gap=1.4, min_acc=0.28`）<br>`SessionByteIndex` PLD<br>非对称 `k_s` 批调度 | 验证 `T <= 16`；`C=2..12`；字节 PLD | —（调度/验证策略 + 主机 PLD） | 会话槽 `ResetSpecPldState` 隔离、精确 FP32 RDMA AllReduce 验证地板、`5+2` Y 树与软 `0/1/2..8` 冷却、BPE 分叉守卫 + 单次子 token 自愈 + `7`-tok 冷上限、`ema>=760` 提升 / `ema<180` 裁剪、RDMA `spin_yield_mask=511` + `IBV_SEND_INLINE=256`；host-AR 与 DFly-GEMV 可选关闭 |
| **`16×1M` 零拷贝缓存、拓宽结构体与线程安全重置**（Step 44） | [`cache_adapter.cpp`](../../src/models/hy4_flash/cache_adapter.cpp)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp)<br>[`hy4_mla_fused.hip.cpp`](../../src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp) | `BorrowKvRowsView` / `BorrowIndexerPoolRowsView`<br>`16` 会话 `DFly2.1`/MLA 结构体<br>`ReclaimIdleLongSlotPages` / `reset_stream_` | `16 × 1M`；亚 8K `256`-tok 网格；`T=160..287` | **Step 44 / `16` 会话核函数 `100%` `PRIV=0, VSP=0, SSP=0`**（审计 `860` 核） | `kHy4MaxBatchSessions=16`、`kDflyBatchRows=128`、`>=128K/256K` 深度分层隔离、`512 MiB` 未借出下限 + 近尾 `PersistGrid`、`sub_grid_step=256`（亚 8K 热回合 `11.0×`）、短尾 `short_sp2`（TTFT `-6.1%`）、`reset_stream_` 互斥隔离 + `shared_corpus_mu_`（压力 `STRESS_OK`、`VmSwap 0 kB`） |
| **Step 44.1 状态容量余量预留与 `>=256K` 单树隔离**（Step 44.1，`b102-step44-512k`） | [`runner.cpp`](../../src/models/hy4_flash/runner.cpp)<br>[`text_generation_scheduler.cpp`](../../src/cli/serve/text_generation_scheduler.cpp)<br>[`text_generation_scheduler_test.cpp`](../../tests/cli/text_generation_scheduler_test.cpp) | `Step44StateCapEnabled()` / `StateCapacityBytes()`<br>`StepPrefillBesideDecode` | `16 × 512K` 默认；`>=256K` 单树 | —（主机状态容量策略 + 调度） | 在 `CommittedBackingPool`/`TpPeerStore` 提交前从 `host_left` 预留 `16 GiB`（原始 `host_left` 允许时保留 `22 GiB` 最低承诺地板）：`full_context_sessions=2`、`shared_state_bytes=13,771,530,640`（`12.83 GiB`，对比 `4×512K` 释放 `~16.2 GiB/rank`、`-55.8%`）、`state_reserved_mib=13133`、`own_grant_bytes=17179869184`、双机 `VmSwap 0 kB`；`StepPrefillBesideDecode` 的 `>=256K` 隔离把 `512K` 混合解码从 `2.5 -> 30.9 tok/s`（`12.4×`，`TPOT 405.94 -> 32.32 ms`），实机 `338,493`-tok + `4×2,133` PASS、`ALL_4_STEP44_SUBTESTS_PASSED`；开关 `HY4_NO_STEP44_STATE_CAP`（另 `/tmp/hy4-no-step44-state-cap`）、`HY4_STATE_CAPACITY_GIB` |
| **Step 44.1 `C=5..8` 悬崖上限与 `1M` auto-Q8 门控**（Step 44.1，`b102-step44-512k`） | [`runner.cpp`](../../src/models/hy4_flash/runner.cpp)<br>[`engine.cpp`](../../src/models/hy4_flash/engine.cpp) | `Step44AutoKvQ8Enabled`<br>`verify_budget` / `row_cap` 上限 | `C=5..8` 验证 `T <= 32u`；可选 `1M` | —（验证预算策略 + auto-Q8 门控） | 将 `decodes.size() <= 8` 的 `verify_budget` 限制在 `T <= 32u`，并把 `ema >= 460` 的 `row_cap = max(width, 4u)` 提升限制到 `decodes.size() <= 4`，使 `C=8` 留在全部 6 个 `n <= 32u` 单瓦片核内：`Distinct C8` `120.4 agg / 130.7 ovl / 16.7 med`（`p10 15.98`、`min 15.69`、`TTFT p95 765 ms`、SLO `max_streams=8`）；把 `HY4_KV_Q8_AUTO_MIN_CTX` 默认从 `524288 -> 1048576`，使 `16 × 512K` 保持 100% 无损 FP16，同时保留可选 `HY4_CONTEXT=1048576` + 可选 `HY4_KV_Q8=auto`（`-q8kv` layout 6） |
| **Step 45A 快车道调度与小磁盘跳过**（`b103-step45`） | [`policy.cpp`](../../src/sched/policy.cpp)<br>[`text_generation_scheduler.cpp`](../../src/cli/serve/text_generation_scheduler.cpp)<br>[`component_text_cache.cpp`](../../src/cli/serve/component_text_cache.cpp) | `decoding.empty()` 时真 SJF<br>弹性尾吸收（`769..960` tok）<br>`kMultiPrefillMaxRequests = 16`<br>`PolicyTmpToggleExists`（500 ms TTL） | 混合预填伴随解码；`<=128`-tok 快车道；`<=64 MiB` `WarmDisk` | —（主机调度/缓存策略，无核函数） | `<=128`-tok `prefer_decode_rounds == 1` 旁路并带 `>=256K` 单树守卫；尾吸收热 ABBA `852.6 ms` 对 `1,152.4 ms`（`-299.8 ms`、TTFT `1.35×`）；`<=64 MiB` `WarmDisk` 跳过；Hard-20 OFF `20/20` `avg TTFT 99.2 ms`（`3.0×`），ON `18/20` `avg TTFT 58.4 ms`（`4.2×`）；`VmSwap 0 kB`；开关 `HY4_NO_STEP45_SCHED`（另 `/tmp/hy4-no-step45*`） |
| **Step 45B 智能前缀缓存与显式 `cache_control`**（`b103-step45`） | [`chat_template.hpp`](../../src/models/hy4_flash/chat_template.hpp)<br>[`chat_template.cpp`](../../src/models/hy4_flash/chat_template.cpp)<br>[`runner.cpp`](../../src/models/hy4_flash/runner.cpp)<br>[`text_model_runner.cpp`](../../src/cli/serve/text_model_runner.cpp)<br>[`http_server.cpp`](../../src/cli/serve/http_server.cpp)<br>[`openai_chat.cpp`](../../src/cli/serve/openai_chat.cpp)<br>[`inference_backend.cpp`](../../src/cli/serve/inference_backend.cpp) | `system_prefix_bytes` + 自动 `system+tools` 在途捕获<br>`kSharedBranchMinTokens = 128`<br>`cache_control` 校验（`HTTP 400`） | 前缀缓存捕获；Anthropic `/v1/messages` 与 OpenAI `/v1/chat/completions` | —（主机模板/缓存/HTTP 路径，无核函数） | `system_prefix_bytes` + 自动 `system+tools` 在途捕获（`229.7 ms` 对 `621.7 ms`，`2.9×`）；`kSharedBranchMinTokens 192 -> 128`（`191.0 ms` 对 `444.4–469.8 ms`，`2.3×–2.5×`）；显式 `cache_control` 校验含 Fix #4 递归 `tool_result.content`；Fix #1 长前缀 `PersistGrid` + `kContinuation`（`purpose=2`）；Fix #2 `PrefillBatch` 上限 `12 -> 16`（`requests=14 rows=1036 ms=905.0`）；Fix #3 图像前缀跳过（防止 SigLIP 双重编码）；零 kernel/权重/`engine.cpp` 改动，Track 45C 逐字回滚至 `f0c0dfe2`；开关 `HY4_NO_STEP45_CACHE`（另 `/tmp/hy4-no-step45*`），`KL vs b102 = 0.000181`（排除 `long16k_03`，`Top-1 100.00%`），视觉 `6/6` |
