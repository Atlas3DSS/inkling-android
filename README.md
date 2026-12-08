# inkling-android

Offline-first Inkling-2-Mini Android runtime, Samsung Galaxy qualification probes, and mobile application.

Architecture & bring-up contract: `../experiments/kernals/PLAN_android_inkling_galaxy.md` (Architect decision `att-efa03740`, plan receipt `att-48916b54`).

## Layout

- `native/`: C++20 runtime core behind versioned C ABI (`include/inkling/runtime_c.h`):
  - `memory_budget.{h,cpp}`: separate `staging_ring_capacity_bytes` vs deduplicated `AppManagedPeak` + OS headroom, per-heap `VK_EXT_memory_budget` incremental gating with fallback, non-double-counted observed RSS/PSS/Graphics, separate warm/cold logical & storage I/O counters.
  - `staging_ring.{h,cpp}`: full 256-bit opened-fd/chunk-manifest pack identity pinning, dual-completion recycle invariant (I/O complete or cancel-and-join AND GPU compute/transfer complete), `nonCoherentAtomSize` flush/invalidate, charged bounce buffers.
  - `kv_checkpoint.{h,cpp}`: `kv_ckpt_v1` text-only atomic checkpointing (media rejected through `#827`), producer+reader identity verification, per-cache SWA/full KV + numerical binding, single-fd transactional load, unique per-writer temp file.
  - `probe.{h,cpp}` + `tools/galaxy_probe_main.cpp`: Gate G0a shell hardware/Vulkan/OpenCL/UFS probe (`probe_vulkan=false` default on Linux host safety).
- `android/`: Gradle Kotlin app workspace (`probe-app` for Gate G0b app-UID probe with `specialUse` foreground service + JNI self-tests + `SIGKILL` recovery).
- `scripts/`: `env.sh` (isolated SDK/NDK paths) and `adb_harness.py` (Gate G0a/G0b automation & artifact self-test).

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
