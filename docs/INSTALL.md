# 在 Windows 上从零部署

[首页](../README.md) · [English](QUICKSTART.en.md) · [使用和计时](USAGE.md)

这是源码预览版。需要 NVIDIA GPU、对应的开发工具、Extensa 固定版本源码，以及自行取得的主模型与草稿。无需安装 Strata 桌面程序或 DSH。启动器不会下载模型、升级已有服务或写入 DSH 配置。

## 1. 先检查机器

本版只在 RTX 5060 Laptop 8 GB、32 GB 内存的 Windows x64 机器上验证。编译目标固定为 sm_120a，CPU 路径使用 AVX2 和 AVX-VNNI。其他硬件需要另行适配与验证。

| 组件 | 要求 |
|---|---|
| Python | 64 位 Python 3.12，推荐独立虚拟环境 |
| 编译器 | Visual Studio 2022 的 C++ 桌面开发工具、Windows SDK、VS Installer 提供的 vswhere 和 Ninja |
| NVIDIA | 可用的 nvidia-smi、CUDA Toolkit 13.0，包含 NVCC、cuBLAS 和 cuBLASLt |
| PCRE2 | 64 位、8 位接口。需要 pcre2.h、pcre2-8.lib 和 pcre2-8.dll |
| 可选视觉 | 兼容的 Intel NPU 驱动、OpenVINO C 运行库、Intel NPU 插件及依赖。只跑文本可加 `--no-npu` |
| 启动余量 | 显存至少 5,500 MiB，可用内存至少 16,000 MiB，系统提交余量至少 30,000 MiB，项目盘可用空间大于 5 GiB |

这些数值是启动保护线。权重和工具链需要单独的存储空间。运行时保留 SSD 冷页兜底，系统仍可能分页。不要为满足保护线而关闭分页文件。

## 2. 准备源码

下载 [v0.1.0-alpha 源码包](https://github.com/AnHuanAo/Qwen4-8GB/releases/tag/v0.1.0-alpha)，或者在 PowerShell 中运行以下命令。

```powershell
git clone --branch v0.1.0-alpha --depth 1 https://github.com/AnHuanAo/Qwen4-8GB.git
Set-Location Qwen4-8GB
```

另需 Extensa 的固定基线 `f8d6844d99297742d773f54e5a578e42bb3a1a4f`。已有该对象的本地仓库可以直接复用，构建会读取 Git 对象，工作区保持原样。没有仓库时，下载[固定提交 ZIP](https://github.com/AnHuanAo/extensa/archive/f8d6844d99297742d773f54e5a578e42bb3a1a4f.zip)并解压。将下文的 extensa 指向直接含 src 和 include 的目录，注意 ZIP 常有一层外目录。构建会校验所用文件，不能使用任意最新提交代替。

## 3. 安装最少的 Python 依赖

以下命令在项目根目录执行。已有同名配置时，保留自己的文件。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .\local.json)) {
    Copy-Item -LiteralPath .\local.example.json -Destination .\local.json
}
```

编辑 local.json，使用正斜杠或双反斜杠。相对路径以本项目为起点，引用原有文件即可。

| 字段 | 指向的目录 |
|---|---|
| extensa | 上述 Extensa 仓库或解压目录 |
| cuda | 含 bin/nvcc.exe、include 和 lib/x64 的 CUDA 根目录 |
| pcre2 | 含 include、lib、bin 的 PCRE2 安装根，或上述三个文件所在的同一目录 |
| openvino | 含 openvino_c.dll、openvino.dll 和 openvino_intel_npu_plugin.dll 的目录。使用 --no-npu 时不读取 |
| model | Qwen4-35B-A3B-abliterated-NVFP4-w3joe，含 11 个 model-xxxxx-of-00011.safetensors 分片、config.json、model.safetensors.index.json 和 tiktoken.model |
| draft | 兼容的 radixark-qwen4-dflash2 目录，含 config.json 与 model.safetensors |

可用相应的 Q4_EXTENSA、Q4_CUDA、Q4_PCRE2、Q4_OPENVINO、Q4_MODEL、Q4_DRAFT 环境变量覆盖路径。解释器依次尝试 Q4_PYTHON、.venv、相邻 Strata 的 Python 和 PATH 上的 python.exe。只使用可信来源的源码、模型、依赖和动态库。

## 4. 构建、测试、启动

启动前确认没有其他模型在运行，8080 端口空闲。即使只使用 18080，保护逻辑也会检查 8080。各命令成功后再执行下一条。

```powershell
.\run-python.cmd -m unittest discover -s pulse
.\build.cmd --probe
.\start.cmd --check --no-npu
.\start.cmd --smoke --no-npu
.\start.cmd --no-npu
```

有 NPU 运行库时可以去掉 --no-npu。--smoke 会实际加载模型，占用 GPU，在临时回环端口执行两轮合成请求，然后退出。它会核对增量预填充、流式输出、API 用量、指标重读、专家缓存路径以及模型和草稿的文件清单、大小、修改时间。测试数据不会写入日常统计。

看到 Ready 后在浏览器打开 [18080 面板](http://127.0.0.1:18080/)。在另一个 PowerShell 窗口验证服务。

```powershell
Invoke-RestMethod http://127.0.0.1:18080/health
(Invoke-RestMethod http://127.0.0.1:18080/metrics).session.groups.all
```

要让现有 DSH 客户端继续使用 8080，先在空闲时用 Ctrl+C 退出当前服务，再运行 `.\start-dsh.cmd`。无 NPU 时使用 `.\start.cmd --port 8080 --no-npu`。服务绑定本机回环地址。不要将此无认证端口转发到公网或不受信任的网络。

## 5. 排查与回退

- 找不到 Git blob 或输入校验失败时，核对基线提交和解压层级。只有其他版本的浅克隆可能缺少固定对象。
- 找不到 NVCC 或 Ninja 时，先检查开发工具和 local.json。编译资源不足可用 `.\build.cmd --jobs 1`。
- 启动时网络或内存检查失败，先关闭无关占用。不要强制终止正在推理的进程。
- 退出后等到 Worker shutdown，再从原入口启动原服务。独立构建只在本项目的 .build 目录生成代码和可执行文件。不要手工覆盖其他引擎的 EXE 或复用其他格式的 KV 快照。
- 发布包未附机器配置、第三方运行库或预编译程序。不要把 local.json、runtime、.build、.venv、DSH 配置或任何日志发到公开问题区。
