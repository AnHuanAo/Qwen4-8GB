# Qwen4-8GB on Windows

[Overview](../README.md) · [Detailed installation in Chinese](INSTALL.md) · [Third-party notices](../THIRD_PARTY.md)

This is a source-only alpha for a single active request. The development machine has an RTX 5060 Laptop GPU with 8 GB of VRAM and 32 GB of system RAM. The 262,144-token context is a configured limit. The longest input in the published historical DSH sample was 191,775 tokens.

## Prerequisites

- Windows x64, a CPU supporting AVX2 and AVX-VNNI, an NVIDIA GPU supporting the sm_120a target, a compatible driver with nvidia-smi, and CUDA Toolkit 13.0.
- Visual Studio 2022 with Desktop development with C++, Windows SDK, vswhere and Ninja. Install 64-bit Python 3.12 and 64-bit PCRE2 with pcre2.h, pcre2-8.lib and pcre2-8.dll.
- An [Extensa source archive](https://github.com/AnHuanAo/extensa/archive/f8d6844d99297742d773f54e5a578e42bb3a1a4f.zip) extracted at the exact revision, or a local Git repository containing that commit. Point `extensa` to the directory containing src and include. The build verifies pinned blobs and generated sources.
- Locally obtained Qwen4-35B-A3B-abliterated-NVFP4-w3joe with all 11 shards, index, config and tiktoken.model, plus radixark-qwen4-dflash2 with config.json and model.safetensors. Check the respective licenses. No model is downloaded by the scripts.

## Build and start

From the project root in PowerShell, prepare the Python environment and machine-local paths.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .\local.json)) {
    Copy-Item -LiteralPath .\local.example.json -Destination .\local.json
}
```

Edit `local.json` to point to Extensa, CUDA, PCRE2, the main model and draft. Relative paths start at the project root. For text only, use the commands below. Intel NPU vision requires additional OpenVINO C libraries, an Intel NPU driver and the NPU plugin.

Run one command at a time while the machine is idle. Keep port 8080 free even when starting on 18080. The launcher checks for 5,500 MiB free VRAM, 16,000 MiB available RAM, 30,000 MiB of commit headroom and over 5 GiB free disk space. Allow additional space for the models and toolchain.

```powershell
.\run-python.cmd -m unittest discover -s pulse
.\build.cmd --probe
.\start.cmd --check --no-npu
.\start.cmd --smoke --no-npu
.\start.cmd --no-npu
```

The smoke check loads the real weights, sends two synthetic requests locally and exits. The final command starts the [local dashboard](http://127.0.0.1:18080/). Use Ctrl+C and wait for worker shutdown. To serve a DSH client on port 8080 instead, run `.\start.cmd --port 8080 --no-npu` after shutdown. Never expose the unauthenticated loopback endpoint to an untrusted network.

## Measuring performance

Open [metrics](http://127.0.0.1:18080/metrics) and inspect `session.groups.all`. Prefill counts newly processed input tokens. Decode counts generated tokens. Each stage reports its fastest completed request, median request rate and total tokens divided by total stage time. Use DSH as the sole client for a DSH-only session. The [historical workload](DSH-日常表现.md) uses client-side timing from an earlier daily setup. Those figures cannot establish native prefill speed or a speedup for this alpha.

Long sessions at capacity and the standalone NPU path still need validation. Persistent snapshots and model switching are outside the alpha. Keep local.json, runtime, logs and client configuration private.
