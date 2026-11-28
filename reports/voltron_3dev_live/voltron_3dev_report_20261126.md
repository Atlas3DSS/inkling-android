# Atlas Inkling — Live 3-Device Samsung Voltron Array Verification & Benchmark Report

**Date:** 2026-11-26 (PST)  
**Repo:** `/home/orwel/dev_genius/engines/inkling-android`  
**Verified APK:** `app-oss-debug.apk` (`sha256=4770a83e1521c0d020b632ab3aa0d863a859a26b9ac5b5a1300ad64ea482af40`)  
**Unit Tests:** `24/24` PASS (`:app:testOssDebugUnitTest`, `BUILD SUCCESSFUL in 4s`, zero Kotlin warnings)

## 1. Live 3-Device Samsung Voltron Array Topology

All three physical Samsung devices discovered each other automatically on local Wi-Fi LAN (`192.168.86.0/24`) in **< 2 seconds** via UDP broadcast beacon (port `41914`) + NSD (`_atlas-voltron._tcp.`) + `MulticastLock` + `WifiLock` + Pocket-Mode Foreground Service (`InklingInferenceService`), with **zero cloud servers** and strict RFC1918 LAN guards:

| Device | Serial / ADB | Model / SoC / GPU | RAM / OS | Staged Local Tiers | Auto-Assigned Voltron Role |
|---|---|---|---|---|---|
| **Galaxy S26** | `R5GLA0QJ0BJ` (USB) | `SM-S947U` / `SM8850` / **`Adreno (TM) 840`** | 12 GB (`11085 MB`) / Android 17 (SDK 37) | `Qwen3.5-0.8B` + **`Inkling-2-Mini EXL3-9g`** | **`[Brain]` Primary Brain + Host** (running in locked pocket mode!) |
| **Galaxy S24 Ultra** | `192.168.86.162:43937` (Wi-Fi) | `SM-S928U1` / `SM8650` / **`Adreno (TM) 750`** | 12 GB (`11084 MB`) / Android 16 | `Qwen3.5-0.8B` + **`Inkling-2-Mini EXL3-9g`** | **`[Voice]` Fast+Voice + Hot-Standby Failover Brain** |
| **Galaxy Tab S8+** | `R52TC07TV2V` (USB) | `SM-X800` / `SM8450` / `Adreno 730` | 8 GB (`7292 MB`) / Android 16 (SDK 36) | `Qwen3.5-0.8B` only (no 9.6 GB EXL3 on 8 GB tablet) | **`[TV]` Avatar / Smart View Cast + 12.4" Tablet Console** |

## 2. Live End-to-End Cross-Device Voltron Proof (`Tab S8+` 8 GB → Locked `Galaxy S26` `Adreno 840`)

Prompt entered directly on the **Galaxy Tab S8+** UI (`Think: Off`, `Tier: Array`, `Web: On`):
> *"Give me a mathematical proof that there are infinitely many prime numbers"*

Measured live execution chain:
1. **Tier 1 Local Quick Take on Tab S8+ (`SM8450`, KleidiAI CPU):**
   - `InklingArray: auto_escalate tier1->tier2 reason="mathematical / formal reasoning"`
   - `FastTalkerNative: fast_gen_done prompt=96 gen=72 prefill_ms=501.1 decode_ms=2704.6 decode_tok_s=26.62`
   - Rendered immediately inside the collapsible lime **`Fast 0.8B Quick Take`** card while keeping the Atlas spinner continuously rotating.
2. **Tier 2 Cross-Device Voltron Handoff over Wi-Fi LAN (`192.168.86.146` → `192.168.86.170`):**
   - Locked **Galaxy S26 (`Adreno 840`, Android 17)** remained unfrozen via Pocket-Mode Foreground Service (`InklingInferenceService`) and received:
     `VoltronArray: voltron_peer_chat_start from="Galaxy Tab S8+" mode=OFF msgs=1`
   - Streamed a complete **344-token** Euclid's proof over LAN HTTP SSE (`/v1/voltron/chat`):
     - S26 native log: `InklingNative: gen_done prompt=28 gen=344 prefill_ms=8202.3 decode_ms=82653.4 decode_tok_s=4.162 finish=stop`
     - Tab S8+ client log: `VoltronArray: voltron_peer_chat_client_done peer="Galaxy S26" tok=344 ttft_ms=8368.8 tok_s=4.2 finish=stop`
     - Measured LAN transport overhead (connect + JSON + first SSE delta): **`166.5 ms`**.
   - Mid-stream status pill climbed cleanly to **`4.2 tok/s · Voltron · S26`**; zero repetition, zero truncation, zero errors.

## 3. Head-to-Head Hardware Benchmark: Galaxy S26 (`SM8850` / `Adreno 840`) vs Galaxy S24 Ultra (`SM8650` / `Adreno 750`) vs Galaxy Tab S8+ (`SM8450`)

### A. `Inkling-2-Mini EXL3-9g` (Same 50-token `sqrt(2)` proof, `Thinking: Off`, `expert_cache_mb=3072`, identical 118-token bit-exact output, `85,166 hits / 4,690 misses / 5.81 GB` expert reads)

| Metric | **Galaxy S26 (`SM8850` / `Adreno 840`)** | **Galaxy S24 Ultra (`SM8650` / `Adreno 750`)** | **S26 vs S24U** |
|---|---|---|---|
| Cold Load (`Inkling-2-Mini EXL3-9g`) | **`7,239.6–7,519.9 ms`** | `8,780.5–9,241.9 ms` | **`+17%` to `+21%` faster** |
| Cold Pass (`50 tok` prefill / `118 tok` decode) | **`3.374 tok/s`** (`prefill 11,488 ms`, `decode 34,977 ms`) | `3.267 tok/s` (`prefill 13,664 ms`, `decode 36,120 ms`) | `+3.3%` decode / **`+18.9%` prefill** |
| **Sustained Pass 2 (`50 tok` prefill / `118 tok` decode)** | **`4.218 tok/s`** (`prefill 8,083 ms`, `decode 27,977 ms`) | `2.737 tok/s` (`prefill 10,690 ms`, `decode 43,116 ms`) | **`+54.1%` sustained decode** (**`+32.3%` prefill**) |
| Pass 2 Vulkan GPU stage (`gpu`) | **`8,465.5 ms`** (`71.7 ms/tok`) | `12,612.3 ms` (`106.9 ms/tok`) | **`1.49×` faster Adreno 840** |
| Pass 2 Dense CPU stage (`den`) | **`7,483.4 ms`** | `10,833.2 ms` | **`1.45×` faster CPU** |
| Pass 2 Flash Expert Fetch (`fet`, `5.81 GB`) | **`6,400.1 ms`** (`~908 MB/s`) | `10,501.2 ms` (`~553 MB/s`) | **`1.64×` faster storage/cache** |
| Pass 2 Attention stage (`att`) | **`2,149.2 ms`** | `3,680.9 ms` | **`1.71×` faster attention** |

### B. `Qwen3.5-0.8B-Q4_K_M.gguf` (Tier 1 Fast Talker, ARM64 KleidiAI CPU, 4 threads)

| Metric | **Galaxy S26 (`SM8850`)** | **Galaxy S24 Ultra (`SM8650`)** | **Galaxy Tab S8+ (`SM8450`)** |
|---|---|---|---|
| Cold Load (`fast_talker_loaded`) | **`1,305.9 ms`** | `1,645.7 ms` | `2,114.3 ms` |
| Measured Live Decode (`fast_gen_done`) | Loaded & verified (`ctx=4096`) | **`46.84 tok/s`** (84-tok Quick Take) | **`26.62 tok/s`** (72-tok Quick Take) |

## 4. Real-Device Bugs Found & Fixed During Live 3-Device Testing

1. **Android 17 Cached-App Freezer vs Locked Pocket-Mode Brain (`Galaxy S26`):** Without a foreground service, Android 17 froze the app ~10s after screen lock, causing LAN TCP requests to time out. Fixed by running `InklingInferenceService` + `WifiLock` while Voltron Mesh is active (`VoltronMeshService.startMesh()` / `stopMesh()` and keeping FGS alive after local turns finish in `MainViewModel.kt`).
2. **Android `NetworkSecurityPolicy` Blocked Local-LAN Peer HTTP (`192.168.86.x`):** Real device-to-device escalation (`Tab S8+` → `S26` → failover `S24U`) hit `Cleartext HTTP traffic to 192.168.86.x not permitted`. Fixed via `res/xml/network_security_config.xml` while retaining strict app-level private-LAN-only guards (`VoltronWireProtocol.isLocalLanIpOrLoopback`, `HomeBrainClient.isLocalLanUrl`).
3. **Config Overwrite Bug:** `MainViewModel.saveAndTestHomeBrainUrl()` previously reset `voltronMeshEnabled = false` when saving Home Brain settings; fixed to preserve `voltronMeshEnabled`.
4. **Banner Truncation & Raw LaTeX Proof Readability:** Replaced clipped model-code strings (`SM-S928U1`, `SM-X800`) with friendly Samsung names (`Voltron · 3` `Brain: S26 · Voice: S24U · TV: Tab S8+`), added per-node live telemetry roster in the Voltron drawer card, added SoC generation ranking (`SM8850 > SM8650 > SM8450`) + automatic peer-brain failover, and added zero-dependency `ChatTextFormatter` rendering LaTeX math (`p₁, p₂, …, pₙ`, `N = (p₁ · p₂ · p₃ ⋯ pₙ) + 1`, `√2`, `∎`) and Markdown (`**bold**`, `*italic*`, `` `code` ``) cleanly in Compose.

## 5. Evidence Screenshots (`reports/voltron_3dev_live/`)

- `tabs8p_voltron_live_mid.png` — Live mid-stream `Fast 0.8B Quick Take` + `3.6 tok/s · Voltron · S26` streaming Euclid's proof on Tab S8+
- `tabs8p_voltron_live_final.png` — Live streaming at `4.2 tok/s · Voltron · S26` on Tab S8+
- `tabs8p_final_polished_math.png` — Completed Euclid's proof on Tab S8+ rendered with `ChatTextFormatter` Unicode math + `Voltron · 3` banner
- `tabs8p_final_drawer_3dev.png` & `s24u_drawer_3dev.png` — Live 3-device Voltron Array drawer roster (`[Brain] S26`, `[Voice] S24U`, `[TV] Tab S8+`)
- `s24u_final_polished_3dev.png` — Live Galaxy S24 Ultra connected in `Voltron · 3`
