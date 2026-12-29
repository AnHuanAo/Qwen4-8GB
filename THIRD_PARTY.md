# Origins and licensing

New project code is licensed under [Apache-2.0](LICENSE). Retained copyright and permission notices apply to the corresponding upstream material. See [NOTICE](NOTICE).

## Distributed sources

| Source | Where to look | Terms and changes |
|---|---|---|
| [Extensa](https://github.com/dialectmaterial/extensa) by dialectmaterial, [pinned source revision](https://github.com/AnHuanAo/extensa/tree/f8d6844d99297742d773f54e5a578e42bb3a1a4f) | [engine/overlay](engine/overlay), [engine/nvkv.py](engine/nvkv.py), [engine/sources.json](engine/sources.json) | [Apache-2.0](engine/LICENSE) and [upstream notice](engine/NOTICE). Modified upstream files are marked individually. The build reads exact base blobs from a separate source tree. |
| Local Pulse integration for [Strata](https://github.com/Niko1221/Strata) | [pulse](pulse) and Windows launch scripts | The local gateway, monitor and WebP adapter were adapted for a single independent engine. The [Strata MIT notice](third-party/Strata-MIT.txt) is retained for any Strata-derived portions. The Strata application and installed control modules are not bundled. |

The overlay changes memory accounting, KV staging and return, prefix reuse and cancellation, tool handling, vision planning and NPU detection. It adds timing events and cooperative shutdown. The generator rewrites the KV store, load and attention paths for E2M1 data with group-of-16 E4M3 scales, updates mode selection and identifies snapshots separately. The NVFP4 generator and device probe are part of this project. Ordinary INT4 snapshots cannot be substituted.

[Basalt Qwen4](https://github.com/XuanzhengZhou/qwen4-35b-a3b-5060ti) and [HorizonKV](https://github.com/ashhart/HKV) are design references. Their published performance figures are not used here.

## Provided by the operator

- Qwen4, the w3joe quantization, the tokenizer and DFlash2 are separately obtained assets. Check each distribution's terms. No weights, model metadata files or draft packs are included.
- Windows, Visual Studio, Ninja, CUDA, the NVIDIA driver, PCRE2, OpenVINO and Intel NPU drivers are external build or runtime dependencies. The build does not redistribute their SDKs or binaries.
- [psutil](https://github.com/giampaolo/psutil) and [Pillow](https://github.com/python-pillow/Pillow) are installed separately. Their own licenses apply.
- [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) is an optional HTTP client. This release includes neither its source nor a user profile. The published DSH figures contain only aggregated numerical observations.

Project and product names identify compatibility targets. This is an independent integration.
