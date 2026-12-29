# Qwen4-8GB

在 **RTX 5060 Laptop 8 GB + 32 GB 内存** 的 Windows 笔记本上，用 CPU 和 GPU 协同运行 Qwen4 35B-A3B。支持 **256K 上下文**、NVFP4 KV、单路 DFlash2 推测解码和引擎分阶段计时。

Run Qwen4 35B-A3B on an 8 GB laptop GPU with CPU offload on Windows. [Quick start in English](docs/QUICKSTART.en.md)

[下载 v0.1.0-alpha 源码](https://github.com/AnHuanAo/Qwen4-8GB/releases/tag/v0.1.0-alpha) · [安装指南](docs/INSTALL.md) · [启动与统计](docs/USAGE.md) · [DSH 实测明细](docs/DSH-日常表现.md)

## 日常使用有多快

以下是作者在上述硬件上使用 **DeepSeek Harness（DSH）** 的一段真实工作会话。172 条完整回复中有 165 条包含工具调用，合计输出 **370,021 tokens**。最长一次输入为 191,775 tokens，按输入总量计算的缓存读取占比为 95.35%。

| DSH 客户端观测，单位 token/s | 单条峰值 | 单条中位数 | 整体吞吐 |
|---|---:|---:|---:|
| 流式生成 | **145.10** | **81.26** | **75.59** |
| 生成，计入首块等待 | 142.82 | 68.94 | 67.11 |
| 新增输入处理，计入首块前全部等待 | **2,920.82** | 220.04 | **1,393.91** |

在输入至少 131,072 tokens 的 57 条回复中，流式生成中位数为 **62.85 token/s**。整体吞吐按对应阶段的总量除以累计耗时计算。各项峰值可能来自不同的请求。

> 这些数据来自重构前的日用配置。客户端等待包含网关和调度开销，无法还原引擎的纯 Prefill 耗时。256K 是配置上限，样本没有填满窗口。详见[采样方法、分组和限制](docs/DSH-日常表现.md)及[脱敏汇总](docs/dsh-workload.json)。

本版直接记录 **Prefill 和 Decode** 的引擎耗时，分别展示峰值、中位数和整体吞吐，Prefill 只计算新增输入。后续日常 DSH 样本可按[计时说明](docs/USAGE.md)采集。当前没有发布本版的原生 DSH 速度数据。

## 从源码启动

这是 Windows x64 源码预览版，目标 GPU 架构为 sm_120a，CPU 需要 AVX2 和 AVX-VNNI。请先阅读[安装指南](docs/INSTALL.md)，准备 CUDA 13.0、VS 2022 C++、PCRE2、Python 3.12、固定提交的 Extensa 源码和两套模型。主模型使用 Qwen4-35B-A3B-abliterated-NVFP4-w3joe，草稿使用 radixark-qwen4-dflash2。

配置好本机的 `local.json` 后，在项目根目录的 PowerShell 中依次执行以下命令。运行前需确认没有其他推理服务占用资源。

```powershell
.\build.cmd --probe
.\start.cmd --check --no-npu
.\start.cmd --no-npu
```

服务就绪后打开 [本机速度面板](http://127.0.0.1:18080/)。若希望沿用 DSH 的 8080 地址，退出当前服务，确认端口空闲，再使用 `.\start.cmd --port 8080 --no-npu`。具备 Intel NPU 运行库时可以直接使用 `start.cmd` 或 `start-dsh.cmd`。每次只运行一个入口，启动脚本不会修改客户端配置。

## 8 GB 显存如何分配

- **KV 缓存**使用 E2M1 数据，每 16 个值独立使用 E4M3 缩放，QSA 索引使用 FP8。每页 1,024 tokens，GPU 最多保留 96 个热页。
- **内存压力控制**限制主存权重锁页上限为 8,192 MiB。保留 SSD 冷页兜底，余量恢复后逐步回迁。实际占用随工作负载和其他进程变化。
- **生成**采用标准 DFlash2，窗口为 6，关闭宽松推测。上下文上限 262,144 tokens，单次输出上限 49,152 tokens，输入和输出共享上下文预算。详见[运行配置](profiles/qwen4-8gb-256k.json)。

## 预览版范围

[构建脚本](engine/build.py)核验基线和五个生成文件，在独立目录编译。[本机网关](pulse)提供 API、速度面板、WebP 输入转换和受限故障恢复。服务仅监听回环地址，无身份认证，请勿转发到公网。

本版保留会话内 KV 复用，暂未接入持久化快照、Wave29 切换和完整桌面控制。重启后可能重新预填充。长时间满窗口运行及独立版 NPU 视觉路径仍需验证。仓库不含权重、二进制、运行缓存或个人会话。

[本版文件清单](RELEASE-FILES.sha256)列出发布源码、文档与模板的 SHA-256，校验时统一使用 LF 换行，清单自身除外。

## 许可与来源

新增代码使用 [Apache-2.0](LICENSE)。感谢 Extensa、Strata 及相关项目。上游声明、设计参考和外部依赖见 [NOTICE](NOTICE) 与 [THIRD_PARTY.md](THIRD_PARTY.md)。模型和依赖遵循各自的许可。
