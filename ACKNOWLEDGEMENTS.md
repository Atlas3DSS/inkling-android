# Acknowledgements and Third-Party Licenses

Original code and documentation in `Atlas3DSS/inkling-android` are released under the [Apache License 2.0](LICENSE).

This repository integrates or targets the following third-party projects and models, each governed by its own upstream license:

- **`ggml-org/llama.cpp`** (MIT License) — pinned at commit `d7cb78c` in `scripts/setup_third_party.sh` for Track 1 runtime and Arm KleidiAI CPU acceleration.
- **Arm KleidiAI** (Apache-2.0) — ARM64 NEON / dot-product kernels integrated via `llama.cpp`.
- **Khronos `SPIRV-Headers` and Vulkan SDK** (MIT / Apache-2.0) — Vulkan shader compilation and Android GPU headers.
- **`stable-diffusion.cpp`** (MIT License) — optional on-device SDXS-512 GGUF image worker (`SdNeuralImageWorker.kt`).
- **Microsoft ONNX Runtime Android** (MIT License) — on-device runtime for neural TTS (`KokoroNeuralTtsWorker.kt`).
- **Kokoro-82M INT8 ONNX** (Apache-2.0) — on-device neural TTS weights.
- **Inkling-2-Mini** (Thinking Machines Lab) — primary offline-first mobile LLM target.
- **`Qwen/Qwen3.5-0.8B`** (Apache-2.0) — Tier 1 fast-talker model.
- **`Tongyi-MAI/Z-Image-Turbo`** (Apache-2.0) — Voltron Plato's Key image-conditioning target.
- **Android Jetpack Compose and Material 3** (Apache-2.0) — Android UI framework.
