# Voltron #914: 2x vs 4x Galaxy S26 Offline Multimedia Studio Simulation & VPKE v1 LAN Benchmark

## 1. Bottom Line (Direct Answer to 2x vs 4x S26 Tipping Point)

- **What works cleanly on 2x Galaxy S26**: Brain (`Inkling-2-Mini` with shrunk `2.4 GiB` expert cache) + **Fast Preview Media** (`SDXS-512` 1-step `1.15 GiB` + compact music `1.20 GiB` + `Kokoro-82M` `0.32 GiB` = `2.67 GiB <= 4.80 GiB` safe budget on S26-2) fits with **0 model swaps**, finishing a steady-state turn in **50.52 s** (serialized media) vs **33.09 s** on 4x S26 (**1.53x** faster).
- **Where 2x Galaxy S26 hits the hard memory & concurrency cliff (Flagship Z-Image-Turbo Studio)**: Co-hosting `Z-Image-Turbo` 6B EXL3 2.5bpw (`2.65 GiB`) + Neural Music (`2.10 GiB`) + `Kokoro-82M` (`0.32 GiB`) on S26-2 totals **`5,070 MiB` resident (`5,320 MiB` peak with activations)**, exceeding S26's measured **`4,800 MiB`** safe resident ceiling (`5,801.6 MiB` idle `MemAvailable`). S26-2 is forced into **LRU eviction + UFS/Vulkan model swaps every turn** (**+6.3 s/turn** swap stall, **5 swaps** across 3 turns) AND full media serialization (**90.32 s/turn**), while S26-1 must shrink Inkling-2-Mini's expert cache by **`1,440 MiB`** (`3840 -> 2400 MiB`) and contend with Director UI.
- **Why 4x Galaxy S26 is the clean production full-studio point**: Dedicated Brain (`S26-1`, full `3,840 MiB` expert cache) + Dedicated Artist (`S26-2`, `Z-Image-Turbo` permanently resident, `1,950 MiB` headroom) + Dedicated Band+Voice (`S26-3`, `2,130 MiB` headroom) + Dedicated Zero-Chrome Director Canvas + Verified Ledger + `Qwen3.5-0.8B` (`S26-4`, `3,600 MiB` headroom) achieves **0 model swaps**, **0 LMKD pressure**, **0 Director UI contention**, and drops steady-state flagship turn latency from **90.32 s -> 60.49 s** (**1.49x** faster; media phase **81.94 s -> 53.62 s**).

## 2. Measured Hardware Anchors vs Explicitly Labeled Simulated S26 Envelopes

| Metric | Value | Provenance | Source |
|---|---:|---|---|
| Galaxy S26 RAM (`MemTotal` / idle `MemAvailable` / safe Vulkan cap) | `11,085` / `5,801.6` / `4,800 MiB` | `MEASURED_S26` | `z_image_turbo_mobile_feasibility.json` |
| Galaxy S26 `Z-Image-Turbo` 30-block x 8-step `coopmat` GEMM subtotal | `49.21 s` (`1.04-2.68 TFLOPS`) | `MEASURED_S26` | `z_image_turbo_mobile_feasibility.json` |
| Galaxy S26 `Inkling-2-Mini` EXL3 decode / load / cache | `9.77-10.71 tok/s` / `5,343 ms` / `3,840 MiB` | `MEASURED_S26` | `s26_iter7_1_matched_q4.log` |
| Tab S8+ NEON FP16 Plato's Key (`45.1 MiB`, 4t) 16-tok / 64-tok | `20.33` min (`29.60` med) / `82.00` min (`87.25` med) ms | `MEASURED_TAB_S8P` | `z_image_turbo_arm64_neon_tabs8p_report.json` (`att-dc05a1c2`) |
| Simulated S26 NEON FP16 Plato's Key (1.7x nominal, [1.5x-2.0x]) | `17.41 ms` (16t) / `51.32 ms` (64t) | `SIMULATED_S26_SCALED` | Scaled transparently from live Tab S8+ baseline |
| Live Wi-Fi `VPKE v1` (`328,223 B`) HTTP POST to Tab S8+ (`192.168.86.146`) | `76.92` min / `115.99` med ms (`3.82 MB/s`) | `MEASURED_WIFI_LAN` | Live 5-round probe (`sha256=959c90a1e7ef...`) |

## 3. Cluster Comparison: Flagship Z-Image-Turbo Full Studio (3-Turn Simulation)

| Cluster | Safe RAM Pool | Steady Turn (s) | Media Phase (s) | Swap Stall / Turn | 3-Turn Swaps | Brain Cache Shrink | Director UI Contention | Co-Resident LMKD Risk |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **2x Galaxy S26** (min try-first) | `9,600 MiB` | `90.32 s` | `81.94 s` | `+6.3 s` | `5` | `-1440 MiB` | `3/3 turns` | **YES** (`5,320 > 4,800 MiB` on S26-2) |
| **3x Galaxy S26** (bridge) | `14,400 MiB` | `60.77 s` | `53.62 s` | `0.0 s` | `0` | `0 MiB` | `3/3 turns` | No (S26-3 shares Music+Director) |
| **4x Galaxy S26** (full studio) | `19,200 MiB` | `60.49 s` | `53.62 s` | `0.0 s` | `0` | `0 MiB` | `0/3 turns` | **NO** (`min headroom 170.0 MiB`) |

## 4. Cluster Comparison: Fast Preview Studio (SDXS-512 + Compact Music + Kokoro)

| Cluster | Steady Turn (s) | Media Phase (s) | Swap Stall / Turn | 3-Turn Swaps | Brain Cache Shrink | Director UI Contention |
|---|---:|---:|---:|---:|---:|---:|
| **2x Galaxy S26** | `50.52 s` | `42.15 s` | `0.0 s` | `0` | `-1440 MiB` | `3/3 turns` |
| **4x Galaxy S26** | `33.09 s` | `26.23 s` | `0.0 s` | `0` | `0 MiB` | `0/3 turns` |

## 5. Live VPKE v1 Wire Verification (Real 328,223 B Frozen Z-Image-Turbo Packet)

- **Packet**: `328,223 B` (`<= 2 MiB` hard cap), `sha256=959c90a1e7efe09d0a2e777e8f5645720ddfafa178a759c267327c4cc1cd10ee`, projected from 64 real Inkling-2-Mini `fit_valdev` tokens (`d_2027=0.0` verified) through frozen `inkling_to_z_image_turbo_platos_key.safetensors` (`sha256=ea18a75d8f03992c...`).
- **Live Wi-Fi LAN transfer (Devbox -> Galaxy Tab S8+)**: `5/5` rounds SHA-256 verified, median RTT **`115.99 ms`** (`min=76.92 ms`, `max=295.41 ms`) — `<0.3%` of generation time.
- **Simulated 2x vs 4x S26 HTTP cluster fan-out**: `isSimulatedPeer=true` enforced on all simulated peers; 1-byte payload tamper rejected fail-closed with **HTTP 400**; 2x serialized wire fan-out **`11.67 ms`** (`3 x 328,223 B`), 4x parallel 4-lane wire fan-out **`18.46 ms`** (`4 x 328,223 B`).
