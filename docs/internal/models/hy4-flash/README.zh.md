# Hy4-Flash 中文说明

Hy4-Flash（`hy_v4_flash`）是腾讯的稀疏 MoE 模型：42 层主干加一层 MTP，MLA 隐注意力，512 个路由专家每 token 选 16 个，其中 4 层带一张查表式的 Engram 旁路。输入文字和图片，输出文字，原生上下文 1,048,576 token。

这是一个移植，不是正式发布。Q4_K_M 的 GGUF 有 156.78 GiB，单机 128 GB 装不下，所以 Gufo 把它按张量并行（TP2）切到**两台** Strix Halo 上跑。下面所有数字都是 2026-11-30 在两台 Ryzen AI Max+ 395（`gfx1151`、ROCm 7.2.4、USB4 Thunderbolt 上的 RDMA）实测的，构建号 `b17-fe993e31`。

> **说明**：本文档记录了早期 `b17-fe993e31` 移植里程碑；最新 **`v0.4.0`（`b64-step15-lossless`：异构冷预填 `1,458 tok/s`、混合预填 `1,110 tok/s`、`6×短码` `195.1 tok/s`、`1×48K Agent` `65.3 tok/s`）** 请以根目录 [README.zh-CN.md](../../../../README.zh-CN.md)、[OPTIMIZATION.zh-CN.md](../../../hy4-flash/OPTIMIZATION.zh-CN.md) 与 [OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md](../../../hy4-flash/OPERATOR_OPTIMIZATION_GUIDE.zh-CN.md) 为准。

中文公开说明请以 [README.zh-CN.md](../../../../README.zh-CN.md) 为主；英文模型页见 [hy4-flash.md](../../../models/hy4-flash.md)。

## 文件

| 文件 | 大小 | 用途 |
| --- | --- | --- |
| `Hy4-flash-Q4_K_M-00001-of-00002.gguf` | 92.0 GB | 主干和 MTP 头 |
| `Hy4-flash-Q4_K_M-00002-of-00002.gguf` | 63.4 GB | Engram 表 |
| `dfly2.safetensors` | 1.7 GB | 投机解码的 drafter |
| `mmproj-Hy4-flash-bf16.gguf` | 1.0 GB | 图片 |

没有 `gufo model install` 条目，文件得自己放到两台机器的第二块 NVMe 上，路径用参数传进去。

GGUF 里没有任何许可字段。权重是腾讯的，转发前请先确认模型发布页的许可。本仓库的代码是 MIT。

## 怎么跑

两台机器不对等：各自一个 rank，rank 1 通过有线网连 rank 0 的控制端口，集合通信走 USB4 RDMA。`start-pair.sh` 会先起 rank 0，等它监听后再起 rank 1。

```sh
# rank 0
HY4_CONTEXT=524288 HY4_SESSIONS=6 ./hy4-tp2.sh start 0
# rank 1
HY4_CONTEXT=524288 HY4_SESSIONS=6 ./hy4-tp2.sh start 1
```

单 rank 展开后的参数：

```sh
HY4_MTP=1 HY4_DFLY_MODEL=/mnt/data4t/hy4/dfly2.safetensors \
HY4_SPEC_K=6 HY4_BATCH_SPEC_K=7 HY4_CHUNK_TOKENS=4096 \
gufo serve llm --host 0.0.0.0 --port 8080 \
  --model /mnt/data4t/hy4/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj /mnt/data4t/hy4/mmproj-Hy4-flash-bf16.gguf \
  --tp-world-size 2 --tp-rank 0 --tp-bootstrap-host 192.168.100.10 \
  --tp-bootstrap-port 18515 --tp-control-port 18516 --tp-control-token tp2m \
  --tp-rdma-device usb4_rdma0 --cache-ram-bytes off \
  --cache-disk /mnt/data4t/hy4-cache/hy4-cache-l5-r0 \
  --cache-disk-bytes 68719476736 \
  --sessions 6 --context 524288 --speculative mtp
```

## 每个 rank 占多少内存

| | |
| --- | --- |
| 复制的权重（注意力、embedding、输出头、norm） | 7.67 GiB |
| 路由专家，本 rank 的那一半 | 45.05 GiB |
| Engram 表，本 rank 的行区间（从 NVMe 读，不常驻） | 29.50 GiB |
| 6 会话 × 512K 的状态池 | 40.05 GB，两个 rank 共用 |

启动时 rank 0 报的设备占用是 67.9 GiB。Engram 表从第二块盘 mmap，常驻缓存固定 512 MiB 并 `mlock` 锁住 —— 之前没锁的时候内核把它们换出去了，每次查表要 7-13 ms。

6 路 512K 就是装得下的配置。想更多路就要减上下文：12 × 256K 用的还是那 40 GB。我们实测 12 路总吞吐只比 6 路高 9%，所以跑 6 路。

## 速度

单流、512 个贪心 token、`temperature 0`：

| 负载 | 速度 |
| --- | --- |
| 解码，单流 | 42.0-42.7 token/s |
| 解码，6 并发 | 合计 135.8-137.3 token/s（每路约 23） |
| 预填，32K 冷 | 1016-1024 token/s |
| 预填，128K 冷 | 779-982 token/s（139-175 s，三次） |
| 预填，510K 冷 | 840-850 token/s（600-607 s，两次） |

长上下文检索（口令埋在文本正中间）：

| 提示长度 | 冷跑 | 第二次请求（走磁盘缓存） |
| --- | --- | --- |
| 136,450 token | 138.9 s，通过 | 1.34 s，恢复 136,450 token |
| 136,450 token | 175.2 s，通过 | 29.0 s，只恢复 114,688 token |
| 136,450 token | 143.1 s，通过 | 1.74 s，恢复 136,450 token |
| 509,950 token | 599.6 s，通过 | 28.8 s，恢复 507,904 token |
| 509,950 token | 606.7 s，通过 | 11.1 s，恢复 507,904 token |

冷跑那 26% 的差距不是客户端噪声：三次用不同种子（都是真预填，`cached_tokens=0`）、同一个构建。慢的那次是机器空闲一段时间之后跑的，只剩 4 GB page cache 去应付 6.6 亿行的 Engram 表随机读。把快的当热缓存，慢的当冷缓存看。

完整的表（含并发标度、投机宽度、图片开销）在 [BENCHMARKS.md](BENCHMARKS.md)。

投机解码是个取舍。单流从 19.7 提到 42 token/s，但**6 路并发反而更慢**：关掉投机是合计 153 token/s，开着只有 136 —— 因为批量校验同样多的 token 要跑 100 个 pass，而不是 79 个。做吞吐服务器就 `HY4_SPEC_K=0`，做聊天就留着。

## 图片

sidecar 放在模型旁边会被自动发现，也可以用 `--mmproj PATH` 指定。支持 PNG、JPEG、WebP、BMP、GIF（只取第一帧，透明区域画在白底上）。一次请求最多 8 张图。`detail: low` 把长边限制在 512 像素。

`--vision-max-pixels` 决定单张图最大像素数，而它就是 token 预算：32×32 像素一个 token。sidecar 自己声明的是 4,194,304 像素（4,160 token），我们把它抬到 16,777,216（16,512 token），这样 4K 图能保住细节。超过 2048×2048 之后，SigLIP 把 128×128 的位置网格插值到更大的 patch 网格上 —— 细节更清楚了，但位置信号比它训练时见过的更平滑。

视觉 sidecar 每个 rank 占 971 MB 设备内存。两个 rank 都要编码图片；图片 token 作为普通行进入提示，位置用 3D M-RoPE（`[12, 10, 10]` 交错），每一行图像末尾还有一行学出来的换行 token。

## 缓存

RAM 检查点保持关闭（`--cache-ram-bytes off`），磁盘缓存每 rank 64 GiB —— 上面那个 28.8 s 的恢复就是它省出来的。检查点按提示 token 加（图片时）像素来标识，所以换一张图绝不会复用上一张的状态。

## 测试

在开了 `-DGUFO_BUILD_TESTS=ON` 的构建目录里：

```sh
ctest -R "hy4_flash|image_decode|png_decode|openai_chat|json_constraint|tp_executor"
```

一共 12 个 CPU 测试：本模型 7 个（config、weights、engram、engram NVMe、TP 分区、聊天模板、视觉提示），加上图片/PNG 解码、聊天 API、JSON 约束、TP executor。GPU kernel 靠联机检查覆盖。

对着跑起来的 pair：49 项接口检查（其中 19 项是图片）、ViT 与参考实现的比对（内容行余弦 0.9999856，换行行逐位一致）、7 个由真实 `pi` 和 `codex` agent 驱动的场景。这些脚本位于本仓库的
[`ops/`](../../../../ops/) 与 [`benchmarks/`](../../../../benchmarks/) 目录。我们**没有**跑过 MMLU/GPQA 这类公开基准，详见 [QUALITY.md](QUALITY.md)。

## 还糙的地方

- 只跑过 Q4_K_M，只跑过两台机器，只跑过 `gfx1151`。
- 解码总吞吐在 125-150 token/s 附近饱和，跟开多少路关系不大。pass 的成本主要来自随行数增长的专家读取，所以多加会话买到的是延迟，不是吞吐。
- 每层那些小投影（576 行的 kv、512 行的 router）单测只有 12-40 GB/s：行数太少，是 launch-bound。切分归约和把权重镜像成 Q8 都试过，没用；要动就得写融合 kernel。
- TP 链路协商在 10 Gbps（`active_speed 10.0 Gbps`，4X）。一个 4096 token 的预填 chunk 要往上面压约 2.1 GB，占用 40-60%，但两个 rank 等它的时间只占 3.6%。链路更快是给更宽的 pass 留余量，不是当下的瓶颈。

几何结构、Q3_K 与 Q4_K_M 的量化账、以及我们踩过的坑，在
[../hy4-flash/PORTING.md](../../../models/hy4-flash/PORTING.md)；失败的优化实验在
[EXPERIMENTS.md](EXPERIMENTS.md)。
