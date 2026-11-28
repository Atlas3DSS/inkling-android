# Hard-Physics Roofline Audit (Galaxy S24 Ultra & Galaxy Tab S8+) & Zero-Filler Hybrid Architecture Blueprint

**Date:** 2026-11-26 (PST)  
**Target Devices Measured Live:**
- **Samsung Galaxy S24 Ultra** (`SM-S928U1`, `R5CX12H854H`, Snapdragon 8 Gen 3 `SM8650`, `Adreno (TM) 750`, 12 GB LPDDR5X-8533 / `10.82 GiB` usable, UFS 4.0)
- **Samsung Galaxy Tab S8+** (`SM-X800`, `R52TC07TV2V`, Snapdragon 8 Gen 1 `SM8450`, `Adreno (TM) 730`, 8 GB LPDDR5-6400 / `7.12 GiB` usable, UFS 3.1)

---

## Executive Verdict (25 tok/s Decision Gate)

> **GATE VERDICT: NO-GO for standalone full-intelligence 3-pass `Inkling-2-Mini` >= 25 tok/s on S24 Ultra and Tab S8+ (even in ultra-quant).**  
> **GO for the Timing-Engineered Zero-Filler Hybrid Architecture (Phone → Home Desktop GPU → Server)** — combined with fixing `PortableEngine`'s `5.5×` software sync/IO gap (`3.27 → ~10–14 tok/s`) for offline resilience and running `#901` Quincy quality calibration for an optional offline 1-pass Edge specialist.

**Why (pure physics, zero guesswork):**
1. **`Inkling-2-Mini` is a 3-pass looped MoE (`Inkling2LoopForConditionalGeneration`):** 24 physical layers (`6` entry + `12` core × `3` passes + `6` exit = **48 effective layer executions per decode token**), `128` experts/layer (`top_k = 8` → **384 expert matmuls/token**), plus `27.2–29.6M` dense params/layer and an untied `200,058 × 2,304` `unembed` head (`460.9M` params).
2. **Exact active bytes read per decode token:**
   - Current `EXL3-9g-fp8disk` (`9.60 GB`): **`2,914.5 MB/tok`** (`940.5 MB` MoE + `1,497.3 MB` FP8 dense + `461.7 MB` FP8 unembed + `~15 MB` KV).
   - Existing `Inkling-2-Mini-Atlas-8G-IQ1S-IQ2XXS-IQ3XXS.gguf` (`10.39 GB`): **`3,094.7 MB/tok`** (`1,098.8 MB` MoE + `1,420.5 MB` Q8 dense + `560.4 MB` Q6_K head).
   - Theoretical full 3-pass Top-8 ultra-quant (`1.75b` MoE + `Q4` dense/head, `6.25 GB`): **`1,727.1 MB/tok`**.
3. **Measured sustained Vulkan GPU DRAM bandwidth:**
   - **Galaxy S24 Ultra (`Adreno 750`):** **`52.73 GB/s`** (`50.78 GB/s` 8T CPU NEON; `2.98 GB/s` random `O_DIRECT` UFS 4.0).
   - **Galaxy Tab S8+ (`Adreno 730`):** **`48.87 GB/s`** (`44.86 GB/s` 8T CPU NEON; `1.12 GB/s` random `O_DIRECT` UFS 3.1).
4. **Hard Speed-of-Light Ceiling (`Sustained BW / Active Bytes`):**
   - Current `EXL3-9g` at 100% DRAM roofline (zero overhead, 100% RAM-resident): **`18.1 tok/s` (S24 Ultra)** / **`16.8 tok/s` (Tab S8+)** — physically impossible to reach `25 tok/s`.
   - Realistic 75% kernel efficiency + UFS overflow for `1.75b` ultra-quant (3-pass Top-8): **`21.1 tok/s` (S24 Ultra)** / **`6.4 tok/s` (Tab S8+)** — still `< 25 tok/s` on both devices.
   - Only aggressive architectural pruning (`#901` 1-pass 24L + Top-4 + 64 experts = `3.58 GB`, `818.5 MB/tok`) clears 25 tok/s on both devices (`48.3` / `32.5 tok/s`), at the cost of removing 2 loop passes and half the experts (making it an offline specialist, not full-depth Inkling).

---

## 1. Live Measured Hardware Bandwidths (2026-11-26)

Measured directly on both physical devices via cross-compiled NDK ARM64 binaries (`/tmp/arm64_roofline_bench`, `/tmp/vk_bw_bench`, `/tmp/lan_rtt_bench`):

| Physical Metric | Galaxy S24 Ultra (`SM-S928U1` / `SM8650`) | Galaxy Tab S8+ (`SM-X800` / `SM8450`) | Notes |
|---|---:|---:|---|
| Theoretical Peak DRAM BW | `68.26 GB/s` (LPDDR5X-8533) | `51.20 GB/s` (LPDDR5-6400) | 64-bit bus |
| **Vulkan GPU Sustained Read (10.24 GB SSBO)** | **`52.73 GB/s`** (`Adreno 750`, 77.2% peak) | **`48.87 GB/s`** (`Adreno 730`, 95.4% peak) | 256 MB buffer >> SLC, 40× dispatches |
| **CPU NEON Sustained Read (15 GB, 8T)** | **`50.78 GB/s`** (1T: `24.17`, 4T: `51.64`) | **`44.86 GB/s`** (1T: `24.63`, 6T: `43.19`) | 256 MB uncached `vld1q_u64` |
| **UFS Cold `O_DIRECT` Sequential Read** | **`2.91 GB/s`** (UFS 4.0) | **`1.14 GB/s`** (UFS 3.1) | 128 MB test file |
| **UFS Cold `O_DIRECT` Random 2.4 MB Expert** | **`2.98 GB/s`** (`0.82 ms`/expert) | **`1.12 GB/s`** (`2.19 ms`/expert) | Exact EXL3-9g expert chunk size |
| **OS Page-Cache Warm `pread`** | **`7.70 GB/s`** | **`3.78 GB/s`** | Kernel `copy_to_user` ceiling |
| **Total / Android LMK-Safe App RAM Budget** | `10.82 GiB` / `~5.5 GB` | `7.12 GiB` / `~3.0 GB` | `MemAvailable` after load: `3.06` / `2.24 GiB` |
| **Active Wi-Fi LAN TCP RTT → Devbox (`.28`)** | **`5.24 ms` p50** (`3.98` min, `10.71` p95) | **`7.97 ms` p50** (`5.22` min, `9.73` p95) | `TCP_NODELAY`, radio awake |
| **Measured `Qwen3.5-0.8B` Fast Talker Decode** | **`46.84 tok/s`** (`load 1.65s`) | **`26.62 tok/s`** (`load 2.11s`) | ARM64 KleidiAI CPU, 4 threads |

---

## 2. Exact Active Bytes/Token & Physical Roofline Table

Derived directly from `model.safetensors` headers (`Inkling-2-Mini-atlas-exl3-9g-fp8disk`) and `Inkling-2-Mini-Atlas-8G-IQ1S-IQ2XXS-IQ3XXS.gguf` headers (excluding vision & MTP tensors, including `~8–15 MB` active KV at 512–1K context):

| Configuration | Disk Footprint | Active MB/tok | S24U 100% DRAM Ceiling | S24U Realistic (75% Vk + UFS) | Tab S8+ 100% DRAM Ceiling | Tab S8+ Realistic (75% Vk + UFS) | Meets >=25 tok/s? |
|---|---:|---:|---:|---:|---:|---:|---|
| **1. Current EXL3-9g** (3-pass 48L, top-8, FP8 dense/head) | `9.60 GB` | `2,914.5 MB` | **`18.1 tok/s`** | `10.8 tok/s` *(measured: `3.27`)* | **`16.8 tok/s`** | `3.6 tok/s` *(UFS-bound)* | **NO** |
| **2. Actual 8G Elastic GGUF** (IQ1S/2XXS + Q8 dense + Q6K head) | `10.39 GB` | `3,094.7 MB` | `17.0 tok/s` | `9.8 tok/s` *(G1 bench: `0.40`)* | `15.8 tok/s` | `3.0 tok/s` | **NO** |
| **3. EXL3-9g + Q4 dense/head** (3-pass 48L, top-8) | `8.46 GB` | `1,998.7 MB` | `26.4 tok/s` | `15.2 tok/s` | `24.5 tok/s` | `4.1 tok/s` | **NO** |
| **4. Ultra-Quant 1.75b MoE + Q4 dense/head** (3-pass, top-8) | `6.25 GB` | `1,727.1 MB` | `30.5 tok/s` | `21.1 tok/s` | `28.3 tok/s` | `6.4 tok/s` | **NO** |
| **5. Ultra-Quant 1.58b MoE + Q3 dense/head** (3-pass, top-8) | `5.38 GB` | `1,430.4 MB` | `36.9 tok/s` | `27.6 tok/s` | `34.2 tok/s` | `8.2 tok/s` | S24U only *(heavy KL loss)* |
| **6. `#901` 2-pass Varloop** (36L, top-4, 1.75b + Q4) | `6.25 GB` | `1,106.0 MB` | `47.7 tok/s` | `34.0 tok/s` | `44.2 tok/s` | `14.1 tok/s` | S24U only |
| **7. `#901` Edge 64-exp Pruned** (1-pass 24L, top-4, 1.75b + Q4) | `3.58 GB` | `818.5 MB` | `64.4 tok/s` | **`48.3 tok/s`** | `59.7 tok/s` | **`32.5 tok/s`** | **BOTH** *(quality TBD `#901`)* |
| **8. `#901` Extreme 64-exp** (1-pass 24L, top-4, 1.58b + Q3) | `3.18 GB` | `659.4 MB` | `80.0 tok/s` | **`60.0 tok/s`** | `74.1 tok/s` | **`48.4 tok/s`** | **BOTH** *(quality TBD `#901`)* |
| **9. Chantless-style Pruned** (3-pass, top-4, 2b + Q4) | `4.17 GB` | `1,438.2 MB` | `36.7 tok/s` | `27.5 tok/s` | `34.0 tok/s` | `13.8 tok/s` | S24U only |
| **10. Qwen3.5-0.8B-Q4_K_M** (Tier 1 Fast Talker) | `0.55 GB` | `494.0 MB` | `106.7 tok/s` | `80.1 tok/s` *(CPU: `46.8`)* | `98.9 tok/s` | `74.2 tok/s` *(CPU: `26.6`)* | **BOTH (LIVE)** |

*Note on MTP Speculative Decoding (`block_size=8`):* Batching `K=4–6` draft tokens amortizes weight reads by `~2.5–3×` on S24 Ultra (potentially lifting a fixed `11 tok/s` EXL3-9g engine to `~25–30 tok/s` on low-entropy prose/code), but collapses to single-token speed on hard reasoning, requires keeping the `~607 MB` MTP head resident, and cannot solve Tab S8+'s `7.12 GiB` RAM wall.

---

## 3. Software/Runtime Error Audit (`PortableEngine` — Separating Fixable Bugs from Hard Physics)

Comparing our live Galaxy S24 Ultra measurement (`3.267 tok/s` = `306.1 ms/tok`, `18.1%` of DRAM roofline) against `atlas-ingine-vulkan/native/src/portable/portable_engine.cpp` exposes **four exact, fixable software bottlenecks** (`~234 ms/tok` of avoidable overhead):

| Measured Stage (S24 Ultra, 118-tok pass 1) | Measured (`ms/tok`) | Active Bytes | Effective BW | Hardware Ceiling | Diagnosis & Exact Source Location |
|---|---:|---:|---:|---:|---|
| **`unemb`** (FP8 `lm_head` on Adreno 750) | `9.9 ms` | `461.7 MB` | **`46.64 GB/s` (88.4% of Vk BW!)** | `8.8 ms` | **PROOF OF HARDWARE HEALTH:** Single coalesced `run_fp8_row_gemv` (`portable_engine.cpp:1846`) already hits **88.4%** of Adreno 750's measured `52.73 GB/s` DRAM ceiling. |
| **`gpu`** (MoE EXL3 up+down, 48×) | **`98.1 ms`** | `940.5 MB` | **`9.59 GB/s` (18.2% of Vk BW)** | `17.8 ms` | **BUG/BOTTLENECK #1:** `stream_.synchronize()` + `invalidate_host_reads` after EVERY layer pass (`portable_engine.cpp:1358–1360`), plus ALU/register-bound EXL3 dequant shader (`5.5×` below `unemb` BW). |
| **`den`** (FP8 QKV + Wo, 48×) | **`76.8 ms`** | `1,497.3 MB` | **`19.50 GB/s` (37.0% of Vk BW)** | `28.4 ms` | **BUG/BOTTLENECK #2:** Two `stream_.synchronize()` barriers per layer (`portable_engine.cpp:1718` and `1765`) splitting QKV and Wo around CPU attention! |
| **`fet`** (3 GB LRU UFS misses) | **`71.7 ms`** | `49.2 MB` (`5.2%` miss) | **`0.686 GB/s` (23.0% of UFS 4.0!)** | `16.5 ms` | **BUG/BOTTLENECK #3:** Synchronous blocking `pread` inside `fetch_missing_experts()` (`portable_engine.cpp:1299`) achieves only `0.69 GB/s` vs S24 Ultra's measured `2.98 GB/s` `O_DIRECT` random UFS 4.0 (zero async prefetch of next layer's predicted experts + VFS buffered/FUSE overhead). |
| **`att` + `misc`** (Attention, conv, mix, router) | **`48.1 ms`** | `~25 MB` | CPU-bound | `< 4 ms` (GPU) | **BUG/BOTTLENECK #4:** `portable_attn_step()` (`:1739`), `portable_static_conv()` (`:1774`), `portable_mix()` (`:1781`), `portable_router()` (`:1790`) run on CPU, forcing **145 CPU↔Vulkan fences per single token** (`~80 ms` pure ping-pong latency!). |

**Summary of Software vs Physics Split:**
- **Fixing Bugs #1–#4** (moving attention/conv/mix/router onto Vulkan inside 1 command buffer per token, optimizing EXL3 dequant warps, and using async `O_DIRECT` expert prefetch + Q4 dense/head) lifts **S24 Ultra EXL3-9g** from `3.27 tok/s` → **`~11–15 tok/s`** (`3.5–4.5×` real speedup — worth doing for offline mode!).
- **Hard Physics Wall:** Even after fixing **100%** of those bugs, full 3-pass `Inkling-2-Mini` remains **below 25 tok/s** on S24 Ultra (`~11–21 tok/s`) and **far below 25 tok/s** on 8 GB Tab S8+ (`~4–8 tok/s`).

---

## 4. Timing-Engineered Zero-Filler Hybrid Architecture (Phone ↔ Home GPU ↔ Server)

Because full-intelligence on-device `Inkling-2-Mini` is physically memory-bandwidth/RAM-capped below 25 tok/s on both devices, while our **Home GPU (`RTX 3090`: `155–220 tok/s`, `2,980 tok/s` prefill)** and **Server (`RTX PRO 6000`: `461–586 tok/s`, `11,800 tok/s` prefill)** sit just **`5.24 ms` (S24U) / `7.97 ms` (Tab S8+)** away on Wi-Fi LAN, the winning architecture is **Invisible Dynamic Intelligence Scaling** across 3 tiers with **ZERO awkward filler (`"um"`, `"ah"`, `"let me think"`)**.

### A. Measured End-to-End Millisecond Budget

| Path / Stage | S24 Ultra (`SM8650`) | Tab S8+ (`SM8450`) | Source |
|---|---:|---:|---|
| **Local Fast 0.8B TTFT** (`~96 tok` prompt) | `~280–350 ms` | `~501–747 ms` | Live `FastTalkerNative` logs |
| **Local Fast 0.8B Clause 1 (`20 tok` substantive opening)** | **`~700–780 ms`** (`46.8 tok/s`) | **`~1,250–1,490 ms`** (`26.6 tok/s`) | Live `FastTalkerNative` logs |
| **TTS Audio Runway for 20-tok (~16-word) Clause 1** | **`5,300 – 6,500 ms`** | **`5,300 – 6,500 ms`** | Natural speech (`~2.7 words/s`) |
| **PQ-QUIC 0-RTT Wire Overhead (`#872` ML-KEM-768+X25519)** | **`5.2 ms` LAN** / `~40 ms` WAN | **`8.0 ms` LAN** / `~45 ms` WAN | Live TCP bench (`41999`) |
| **Home GPU (`RTX 3090`, warm `#887` KV) TTFT + Decode** | **`~35–75 ms` TTFT**, **`155–220 tok/s`** | **`~38–80 ms` TTFT**, **`155–220 tok/s`** | `atlas-ingine` measured |
| **Server (`RTX PRO 6000`, warm KV) TTFT + Decode** | **`~25–90 ms` TTFT**, **`461–586 tok/s`** | **`~30–95 ms` TTFT**, **`461–586 tok/s`** | `atlas-ingine` measured |
| **Deep Reasoning / Tool / Cold Context Brain TTFT** | `900 – 4,500 ms` | `900 – 4,500 ms` | Prefill + thinking + web/ledger |

### B. The 4-Mechanism Zero-Filler Seamless Handoff Protocol

```
User speaks / types
  │
  ├─[T = -600 ms (Endpointing Pre-Warm)]──────────────────────────────────────┐
  │   Partial ASR / 250ms keystroke pause sends delta + Verified Ledger keys  │
  │   over persistent PQ-QUIC 0-RTT (5.2ms LAN) -> Home GPU prefills prefix!  │
  │                                                                           ▼
  ├─[T = 0 ms: User End-of-Turn / Send]                                Home GPU / Server
  │   Race Timer starts (T_race = 180 ms LAN / 250 ms WAN)             prefills final 4 tok
  │   │                                                                (2–15 ms on 3090/6000)
  │   ├─► FAST PATH (Warm LAN, non-thinking, ~85% of home turns):             │
  │   │   Home GPU token 1 arrives at T = 40–95 ms (< T_race!)                │
  │   │   -> Fast 0.8B suppressed cleanly; Brain streams directly at 155–586 tok/s!
  │   │
  │   └─► SEAMLESS BRIDGE PATH (Cold / Deep Thinking / WAN / Tool turn, T_brain > 180 ms):
  │       1. At T = 180 ms: Phone Fast 0.8B emits ONLY Clause 1 (16–26 tok, strictly
  │          grounded in Verified Ledger facts + problem framing — ZERO "um/ah/let me think",
  │          ZERO unverified final answer guesses!).
  │       2. At T = 750 ms (S24U) / 1,350 ms (Tab S8+): Clause 1 finishes & streams into
  │          TTS (creating a 5,300–6,500 ms continuous audio runway!).
  │       3. Phone immediately sends `assistant_prefix = clause_1_tokens` (~22 tok) over
  │          QUIC (6 ms LAN) to Home GPU / Server.
  │       4. Home GPU prefills those 22 tokens in ~7 ms, finishes thinking/tools inside
  │          the 5.3s audio runway, and CONTINUES SEAMLESSLY FROM TOKEN 23 at 155–586 tok/s!
  │          -> User hears ONE unbroken, ultra-competent voice (or reads ONE unbroken
  │             accelerating paragraph) with zero stall, zero filler, zero restart!
```

### C. Grounded Cross-Tier State Bridges (Strict Evidence Boundary)

1. **Exact Token-ID `assistant_prefix` Continuation + Warm `INGCKPT1` KV (`#887`):** Zero-loss (`0.000000` KL), `~200 bytes` over PQ-QUIC 0-RTT; guarantees token 23 from Home GPU/Server continues grammatically and logically off Fast 0.8B's Clause 1.
2. **Shared Verified Ledger (`SQLite` delta sync, `1–4 KB`):** Phone (`0.8B`), Home GPU (`Inkling-2-Mini`), and Server (`Overmind`) share the exact same deterministic local memory & tool schemas so Clause 1 never contradicts the deeper tier.
3. **Contradiction-Free Guard:** Clause 1 is prompt-constrained to **verified facts + concrete framing** (never speculative numbers or final proofs). If the deeper model detects a necessary correction after reasoning, a lightweight natural discourse pivot (*"— checking the boundary condition, it actually simplifies further..."*) preserves human-grade competence without stalling.
4. **Cross-Modal Bridge Boundary (`#912` vs `#915`):**
   - **DO NOT** rely on `#915` (`4096→64` soft-token ridge — frozen NO-GO) or `#912` Packet B vision ridge_norm (`OCR 3/48`, `charts_ui 2/48` — REJECTED) for text/OCR transfer.
   - **DO** use `#912` Packet A 4-tap Plato's Key (`90 MiB` concat4 map, `0.9146` held-out word cosine, `100.12%` margin retention, `att-31c1f088`) strictly for **Home-GPU generative media conditioning** (bridging Inkling hidden states into MiniMax-H3 video/image/audio without loading a 27 GB encoder).

### D. Recommended Execution Order (Next Concrete Engineering Steps)
1. **Ship Zero-Filler Prefix-Locked Handoff in `inkling-android` + `ingine-serve` (`#872` / `#914`):** Implement the `180 ms` race window + `Clause-1` bounded Fast Talker prompt + `assistant_prefix` continuation over local LAN (extending `/v1/voltron/chat` and `HomeBrainClient`) and verify live on **S24 Ultra + Tab S8+ → Devbox Home Brain** with exact TTFT and zero-seam transcript captures!
2. **Add Endpointing Pre-Warm over Persistent QUIC/HTTP2 Stream:** Send incremental context/ledger warm-up packets on 250ms composer pause / streaming ASR partials.
3. **Offline Resilience Track (Secondary to Hybrid):** Fix `PortableEngine`'s `145` CPU↔Vulkan fences + async `O_DIRECT` UFS prefetch (`3.27 → ~11–15 tok/s` offline on S24U) and run the `$0` Quincy `#901` 1-pass Edge calibration sweep once the manifest clears `astartes-maxima`.
