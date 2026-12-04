# inkling-android

Offline-first Inkling-2-Mini Android runtime, Samsung Galaxy qualification probes, and mobile application.

## Layout

- `native/`: C++20 runtime core behind versioned C ABI (`include/inkling/runtime_c.h`):
  - `memory_budget.{h,cpp}`: separate `staging_ring_capacity_bytes` vs deduplicated `AppManagedPeak` + OS headroom, per-heap `VK_EXT_memory_budget` incremental gating with fallback, non-double-counted observed RSS/PSS/Graphics, separate warm/cold logical and storage I/O counters.
  - `staging_ring.{h,cpp}`: full 256-bit opened-fd/chunk-manifest pack identity pinning, dual-completion recycle invariant (I/O complete or cancel-and-join and GPU compute/transfer complete), `nonCoherentAtomSize` flush/invalidate, charged bounce buffers.
  - `kv_checkpoint.{h,cpp}`: `kv_ckpt_v1` text-only atomic checkpointing (disk-media checkpoints rejected in v1), producer+reader identity verification, per-cache SWA/full KV and numerical binding, single-fd transactional load, unique per-writer temp file.
  - `probe.{h,cpp}` + `tools/galaxy_probe_main.cpp`: Gate G0a shell hardware/Vulkan/OpenCL/UFS probe (`probe_vulkan=false` default on Linux host safety).
- `android/`: Gradle Kotlin app workspace (`app/` with `oss` and `play` flavors; `probe-app` for Gate G0b app-UID probe with `specialUse` foreground service, JNI self-tests, and `SIGKILL` recovery).
- `scripts/`: `env.sh` (SDK/NDK environment template), `setup_third_party.sh` (pins `llama.cpp` at `d7cb78c`), and `adb_harness.py` (Gate G0a/G0b automation and artifact self-test).
- `reports/`: Hardware roofline measurements, Galaxy qualification summaries, and Voltron LAN array simulation/wire reports.

## Build Quickstart

Configure `ANDROID_SDK_ROOT` (with NDK `27.3.13750724`, build-tools `36.0.0`, CMake `3.31.6`) and JDK 17, then run:

```bash
source scripts/env.sh
./scripts/setup_third_party.sh
cd android && ./gradlew :app:testOssDebugUnitTest :app:assembleOssDebug
```

## License and Acknowledgements

- Apache License 2.0 ([LICENSE](LICENSE)).
- Third-party components and model licenses are listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).
