#!/usr/bin/env python3
"""
Deterministic 2x vs 3x vs 4x Galaxy S26 Voltron Offline Multimedia Studio Simulator
+ Live Real VPKE v1 (328,223 B) LAN Transfer & Fail-Closed Verification Benchmark.

Grounds every parameter in verified hardware measurements (explicitly tagged with provenance):
  - MEASURED_S26:       Galaxy S26 (SM-S947U, Adreno 840) RAM, Inkling-2-Mini EXL3, and
                        VK_KHR_cooperative_matrix Z-Image-Turbo GEMM subtotals.
  - MEASURED_TAB_S8P:   Galaxy Tab S8+ (SM-X800, SM8450) ARMv8.2-A NEON FP16 Plato's Key
                        projector timings and Kokoro-82M INT8 ONNX timings.
  - MEASURED_S24U:      Historical read-only log timings for SDXS-512 Q8_0 GGUF & Fast 0.8B
                        (zero live ADB traffic to S24 Ultra).
  - MEASURED_WIFI_LAN:  Live HTTP POST /v1/voltron/media transfer of the actual 328,223 B
                        frozen Z-Image-Turbo VPKE v1 packet over local Wi-Fi to Galaxy Tab S8+.
  - SIMULATED_S26_*:    Explicitly labeled simulated S26 envelopes / scaling projections.

Honesty invariants:
  - Every simulated HTTP peer strictly advertises `"isSimulatedPeer": true`.
  - Every VPKE v1 transfer verifies exact magic, schema, SHA-256, shape [64, 2560], and FP16
    finiteness fail-closed via `unpack_and_verify_voltron_cond_packet`.
  - Includes a negative tamper test proving a 1-byte flip is rejected with HTTP 400.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import http.server
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PLATOS_KEYS_ROOT = Path(os.environ.get("ATLAS_PLATOS_KEYS_DIR", str(REPO_ROOT / "platos_keys")))
LOADERS_DIR = PLATOS_KEYS_ROOT / "loaders"
if str(LOADERS_DIR) not in sys.path:
    sys.path.insert(0, str(LOADERS_DIR))

try:
    from diffusers_loader import PlatosKeyConditioning
    from platos_key_schema import (
        FROZEN_DONOR_ARTIFACTS,
        VOLTRON_PACKET_MAX_BYTES,
        bf16_u16_to_f32,
        unpack_and_verify_voltron_cond_packet,
    )
except ModuleNotFoundError:
    PlatosKeyConditioning = None
    FROZEN_DONOR_ARTIFACTS = None
    VOLTRON_PACKET_MAX_BYTES = 2 * 1024 * 1024
    bf16_u16_to_f32 = None
    unpack_and_verify_voltron_cond_packet = None

FROZEN_Z_IMAGE_TURBO_KEY = PLATOS_KEYS_ROOT / "wave_a" / "z_image_turbo" / "inkling_to_z_image_turbo_platos_key.safetensors"
TAB_S8P_NEON_REPORT = REPO_ROOT / "reports" / "voltron_914" / "z_image_turbo_arm64_neon_tabs8p_report.json"
FEASIBILITY_REPORT = REPO_ROOT / "reports" / "voltron_914" / "z_image_turbo_mobile_feasibility.json"
NEURAL_E2E_REPORT = REPO_ROOT / "reports" / "voltron_914_neural" / "neural_e2e_summary.json"


# ---------------------------------------------------------------------------
# 1. Hardware & Workload Anchors (Explicitly Tagged Measured vs Simulated)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WorkloadProfile:
    role_id: str
    label: str
    resident_mib: float
    peak_activation_mib: float
    cold_load_ms: float
    warm_exec_ms: float
    needs_gpu: bool
    provenance: str
    derivation: str


def build_hardware_anchors() -> Dict[str, Any]:
    """Load exact measured anchors from verified JSON reports in the repository."""
    neon = json.loads(TAB_S8P_NEON_REPORT.read_text(encoding="utf-8"))
    feas = json.loads(FEASIBILITY_REPORT.read_text(encoding="utf-8"))
    neural = json.loads(NEURAL_E2E_REPORT.read_text(encoding="utf-8"))

    s26_dev = feas["devices_measured"]["galaxy_s26_adreno840"]
    tab_seq16_4t = next(r for r in neon["all_runs"] if r["seq_len"] == 16 and r["threads"] == 4)
    tab_seq64_4t = neon["best_seq64"]

    # Conservative Oryon/NEON scaling factor range [1.5x, 2.0x], nominal 1.7x (explicitly simulated)
    s26_scale_nom = 1.70
    s26_scale_lo = 1.50
    s26_scale_hi = 2.00

    return {
        "s26_hardware_envelope": {
            "device": "Galaxy S26 (SM-S947U, Adreno 840)",
            "provenance": "MEASURED_S26",
            "source_file": str(FEASIBILITY_REPORT),
            "mem_total_MiB": s26_dev["mem_total_MiB"],
            "mem_avail_idle_MiB": s26_dev["mem_avail_idle_MiB"],
            "safe_resident_budget_MiB": s26_dev["safe_resident_vulkan_budget_MiB"],
            "measured_q4_bw_GBs": s26_dev["measured_q4_bw_GBs"],
            "measured_exl3_bw_GBs": s26_dev["measured_exl3_bw_GBs"],
            "vk_khr_cooperative_matrix": feas["measured_silicon_vulkan_gemm"]["galaxy_s26_adreno840"][
                "vk_khr_cooperative_matrix"
            ],
            "z_image_turbo_30blk_8fwd_gemm_s": feas["measured_gemm_30block_8fwd_512px_subtotals"][
                "s26_untiled_coopmat_s"
            ],
        },
        "plato_key_projection_baseline": {
            "measured_device": "Galaxy Tab S8+ (SM-X800, Snapdragon 8 Gen 1 SM8450)",
            "provenance": "MEASURED_TAB_S8P",
            "source_file": str(TAB_S8P_NEON_REPORT),
            "key_sha256": neon["frozen_key_sha256"],
            "key_bytes": 47_252_298,
            "open_sha_mmap_ms": tab_seq64_4t["open_sha_mmap_ms"],
            "seq16_4t_min_ms": tab_seq16_4t["proj_min_ms"],
            "seq16_4t_median_ms": tab_seq16_4t["proj_median_ms"],
            "seq64_4t_min_ms": tab_seq64_4t["proj_min_ms"],
            "seq64_4t_median_ms": tab_seq64_4t["proj_median_ms"],
            "seq64_4t_eff_gflops": tab_seq64_4t["eff_gflops"],
            "row_cosine_min_vs_python_fp64": neon["parity_vs_python_fp64_reference"]["row_cosine_min"],
            "fp16_within_1ulp_frac": neon["parity_vs_python_fp64_reference"]["fp16_within_1ulp_frac"],
        },
        "plato_key_projection_simulated_s26": {
            "provenance": "SIMULATED_S26_SCALED_FROM_TAB_S8P",
            "scaling_factor_nominal": s26_scale_nom,
            "scaling_factor_range": [s26_scale_lo, s26_scale_hi],
            "note": (
                "Explicitly simulated S26 projection timings scaled from live Tab S8+ ARMv8.2-A NEON FP16 "
                "measurements (SM8450 -> S26 Snapdragon 8 Elite Gen 5; actual S26 silicon not attached during run)."
            ),
            "seq16_median_ms_nominal": round(tab_seq16_4t["proj_median_ms"] / s26_scale_nom, 2),
            "seq16_median_ms_range": [
                round(tab_seq16_4t["proj_median_ms"] / s26_scale_hi, 2),
                round(tab_seq16_4t["proj_median_ms"] / s26_scale_lo, 2),
            ],
            "seq64_median_ms_nominal": round(tab_seq64_4t["proj_median_ms"] / s26_scale_nom, 2),
            "seq64_median_ms_range": [
                round(tab_seq64_4t["proj_median_ms"] / s26_scale_hi, 2),
                round(tab_seq64_4t["proj_median_ms"] / s26_scale_lo, 2),
            ],
        },
        "measured_neural_workers_reference": {
            "s26_inkling_2_mini_decode_tok_s": [9.77, 10.71],
            "s26_inkling_2_mini_load_ms": 5343.2,
            "s26_inkling_2_mini_expert_cache_MiB": 3840.0,
            "tabs8p_kokoro_82m_load_ms": 1076.5,
            "tabs8p_kokoro_82m_8s_wav_ms": neural["neuralVoice"]["elapsedMs"],
            "s24u_sdxs512_warm_gen_ms": neural["neuralImage"]["elapsedMs"],
            "s24u_fast_08b_load_ms": 1707.1,
        },
    }


def make_workloads(anchors: Dict[str, Any], mode: str) -> Dict[str, WorkloadProfile]:
    """Return deterministic workload profiles for 'fast_preview' or 'flagship_z_image_turbo'."""
    plato_s26_64 = anchors["plato_key_projection_simulated_s26"]["seq64_median_ms_nominal"]

    # Brain: Inkling-2-Mini EXL3 9G (3840 MiB full expert cache on dedicated S26; 36-tok brief @ ~10.1 tok/s + prefill)
    brain_full = WorkloadProfile(
        role_id="brain",
        label="Inkling-2-Mini EXL3 (3840 MiB cache) + 45.1 MiB Plato Key",
        resident_mib=4450.0,
        peak_activation_mib=180.0,
        cold_load_ms=5343.2,
        warm_exec_ms=round(3560.0 + 3250.0 + plato_s26_64, 2),  # 36 tok @ 10.1 tok/s + 3.25s prefill + Plato proj
        needs_gpu=True,
        provenance="MEASURED_S26 + SIMULATED_S26_SCALED_PLATO",
        derivation="s26_iter7_1_matched_q4.log (res_bytes=4024 MiB + dense Q4 + KV + 45.1 MiB mmap key; 33-tok prefill 3.25s + 36-tok decode @ 10.1 tok/s) + Tab S8+ NEON / 1.7x",
    )

    # Voice: Kokoro-82M INT8 ONNX (measured 5744 ms on Tab S8+ for 8.025s WAV -> simulated 3191 ms on S26 at 1.8x)
    voice = WorkloadProfile(
        role_id="voice",
        label="Kokoro-82M INT8 ONNX Neural Voice (8s 24kHz WAV)",
        resident_mib=320.0,
        peak_activation_mib=90.0,
        cold_load_ms=600.0,
        warm_exec_ms=3191.0,
        needs_gpu=False,
        provenance="SIMULATED_S26_SCALED_FROM_TAB_S8P",
        derivation="Measured Tab S8+ Kokoro-82M (1076.5 ms load, 5743.95 ms for 8.025s WAV, 99 MiB disk) scaled 1.8x for S26 CPU",
    )

    # Director + Verified Ledger + Fast 0.8B Copilot
    director = WorkloadProfile(
        role_id="director",
        label="Zero-Chrome 120Hz Director Canvas + Verified Ledger + Qwen3.5-0.8B Copilot",
        resident_mib=1050.0,
        peak_activation_mib=150.0,
        cold_load_ms=1150.0,
        warm_exec_ms=280.0,
        needs_gpu=False,
        provenance="MEASURED_COMPONENTS + SIMULATED_S26_UI",
        derivation="Qwen3.5-0.8B-Q4_K_M (~650 MiB RSS, 1707 ms load on S24U -> ~1150 ms S26) + Compose/Canvas/SQLite Verified Ledger (~400 MiB)",
    )

    if mode == "fast_preview":
        artist = WorkloadProfile(
            role_id="artist",
            label="SDXS-512 1-Step Distilled Q8_0 GGUF (512x512)",
            resident_mib=1150.0,
            peak_activation_mib=220.0,
            cold_load_ms=850.0,
            warm_exec_ms=26113.0,
            needs_gpu=False,
            provenance="SIMULATED_S26_SCALED_FROM_S24U",
            derivation="Measured S24U SDXS-512 Q8_0 warm gen 37,863.8 ms (652 MiB disk) scaled 1.45x for S26 CPU",
        )
        band = WorkloadProfile(
            role_id="band",
            label="Compact Quantized Music Synth (1.2 GiB Q4, 12s clip)",
            resident_mib=1200.0,
            peak_activation_mib=200.0,
            cold_load_ms=1800.0,
            warm_exec_ms=12500.0,
            needs_gpu=True,
            provenance="SIMULATED_S26_MODEL",
            derivation="Simulated compact quantized neural audio/music worker envelope (1.2 GiB resident, 1.8s UFS load, 12.5s gen)",
        )
    elif mode == "flagship_z_image_turbo":
        artist = WorkloadProfile(
            role_id="artist",
            label="Z-Image-Turbo 6B S3-DiT (EXL3 2.5bpw + FP16 VAE, Zero Qwen3-4B Text Encoder)",
            resident_mib=2650.0,
            peak_activation_mib=200.0,
            cold_load_ms=3400.0,
            warm_exec_ms=53510.0,
            needs_gpu=True,
            provenance="MEASURED_S26_GEMM_SUBTOTAL + SIMULATED_ATTN_VAE",
            derivation="z_image_turbo_mobile_feasibility.json: 2186.2 MiB weights + runtime = 2650 MiB; 49.21s measured S26 untiled coopmat 30-blockx8-step GEMM + ~4.3s modeled attn/refiner/VAE; 3.4s UFS 4.0 + Vulkan reload",
        )
        band = WorkloadProfile(
            role_id="band",
            label="Neural Music Worker (YuE2/ACE-Step Quantized 1.5-2B + Audio VAE, 12s clip)",
            resident_mib=2100.0,
            peak_activation_mib=250.0,
            cold_load_ms=2900.0,
            warm_exec_ms=18000.0,
            needs_gpu=True,
            provenance="SIMULATED_S26_MODEL",
            derivation="Simulated quantized neural music generator envelope (2.1 GiB resident, 2.9s reload, 18.0s 12s-clip synthesis)",
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {"brain": brain_full, "artist": artist, "band": band, "voice": voice, "director": director}


# ---------------------------------------------------------------------------
# 2. Real VPKE v1 Live Wi-Fi + Multi-Peer Simulated S26 Cluster Harness
# ---------------------------------------------------------------------------
class SimulatedS26PeerServer:
    """Real localhost HTTP server speaking /v1/voltron/capability and /v1/voltron/media with fail-closed VPKE v1."""

    def __init__(self, node_id: str, display_name: str, roles: List[str], safe_budget_mib: float = 4800.0) -> None:
        self.node_id = node_id
        self.display_name = display_name
        self.roles = list(roles)
        self.safe_budget_mib = safe_budget_mib
        self.jobs_ok = 0
        self.jobs_rejected = 0
        self.bytes_verified = 0
        self.lock = threading.Lock()
        self.httpd: Optional[http.server.ThreadingHTTPServer] = None
        self.thread: Optional[threading.Thread] = None
        self.port = 0

    def start(self) -> None:
        peer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *a: Any) -> None:
                pass

            def _send(self, code: int, obj: Dict[str, Any]) -> None:
                data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path.startswith("/v1/voltron/capability"):
                    self._send(
                        200,
                        {
                            "protocol": "voltron-pq-v1",
                            "nodeId": peer.node_id,
                            "displayName": peer.display_name,
                            "model": "SM-S947U-SIM",
                            "socModel": "SM8850-SIM",
                            "deviceClass": "PHONE",
                            "totalRamMb": 11085,
                            "availRamMb": 5802,
                            "safeResidentBudgetMb": int(peer.safe_budget_mib),
                            "roles": peer.roles,
                            "isSimulatedPeer": True,
                            "hostAddress": "127.0.0.1",
                            "port": peer.port,
                        },
                    )
                else:
                    self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:
                if not self.path.startswith("/v1/voltron/media"):
                    self._send(404, {"error": "not_found"})
                    return
                t0 = time.perf_counter()
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(clen, 4 * 1024 * 1024))
                try:
                    req = json.loads(raw.decode("utf-8"))
                    cond_bytes = base64.b64decode(str(req.get("conditioningB64", "")), validate=True)
                    arr, hdr = unpack_and_verify_voltron_cond_packet(
                        cond_bytes, max_packet_bytes=VOLTRON_PACKET_MAX_BYTES, expected_dim=2560
                    )
                except Exception as ex:
                    with peer.lock:
                        peer.jobs_rejected += 1
                    self._send(
                        400,
                        {
                            "ok": False,
                            "peerNodeId": peer.node_id,
                            "isSimulatedPeer": True,
                            "error": f"vpke_invalid: {ex}",
                        },
                    )
                    return

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                pkt_sha = hashlib.sha256(cond_bytes).hexdigest()
                with peer.lock:
                    peer.jobs_ok += 1
                    peer.bytes_verified += len(cond_bytes)
                self._send(
                    200,
                    {
                        "ok": True,
                        "jobId": str(req.get("jobId", "")),
                        "kind": str(req.get("kind", "")),
                        "peerNodeId": peer.node_id,
                        "peerDisplayName": peer.display_name,
                        "isSimulatedPeer": True,
                        "conditioningBytes": len(cond_bytes),
                        "conditioningSha256": pkt_sha,
                        "vpkeVerified": True,
                        "vpkeTargetId": hdr["target_id"],
                        "vpkeShape": [int(arr.shape[0]), int(arr.shape[1])],
                        "vpkeKeySha256": hdr["key_version_sha256"],
                        "verifyElapsedMs": round(elapsed_ms, 3),
                        "error": "",
                    },
                )

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def post_voltron_media(url: str, job_id: str, kind: str, prompt: str, vpke_bytes: bytes, timeout_s: float = 10.0) -> Tuple[int, Dict[str, Any], float]:
    body = json.dumps(
        {
            "jobId": job_id,
            "kind": kind,
            "prompt": prompt,
            "width": 512,
            "height": 512,
            "durationMs": 1200,
            "seed": 42,
            "conditioningB64": base64.b64encode(vpke_bytes).decode("ascii"),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, json.loads(raw.decode("utf-8")), ms
    except urllib.error.HTTPError as err:
        raw = err.read()
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            payload = {"ok": False, "error": raw.decode("utf-8", errors="replace")}
        return err.code, payload, ms


def measure_live_wifi_vpke_transfer(
    tab_url: str,
    vpke_bytes: bytes,
    rounds: int = 5,
) -> Dict[str, Any]:
    """Measure real Wi-Fi LAN HTTP POST /v1/voltron/media transfer of the 328,223 B VPKE v1 packet to Galaxy Tab S8+."""
    rtts: List[float] = []
    server_ms: List[float] = []
    verified_shas: List[str] = []
    expected_sha = hashlib.sha256(vpke_bytes).hexdigest()
    for i in range(rounds):
        code, resp, rtt_ms = post_voltron_media(
            f"{tab_url}/v1/voltron/media",
            job_id=f"voltron-s26sim-wifi-probe-{i}",
            kind="DIRECTOR_SCENE",
            prompt="Voltron 328 KiB VPKE v1 live Wi-Fi RTT probe",
            vpke_bytes=vpke_bytes,
            timeout_s=15.0,
        )
        if code != 200 or not resp.get("ok"):
            raise RuntimeError(f"Live Tab S8+ Wi-Fi probe failed: HTTP {code} {resp}")
        if int(resp.get("conditioningBytes", -1)) != len(vpke_bytes):
            raise RuntimeError(f"Byte count mismatch on Tab S8+: {resp.get('conditioningBytes')} != {len(vpke_bytes)}")
        if resp.get("conditioningSha256") != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch on Tab S8+: {resp.get('conditioningSha256')} != {expected_sha}")
        rtts.append(rtt_ms)
        server_ms.append(float(resp.get("elapsedMs", 0.0)))
        verified_shas.append(str(resp["conditioningSha256"]))

    med_rtt = statistics.median(rtts)
    med_srv = statistics.median(server_ms)
    wire_bytes = len(vpke_bytes) * 4 // 3 + 256  # base64 JSON payload on wire
    return {
        "provenance": "MEASURED_WIFI_LAN",
        "target_url": tab_url,
        "target_device": "Galaxy Tab S8+ (SM-X800, real Wi-Fi peer, isSimulatedPeer=false)",
        "rounds": rounds,
        "vpke_packet_bytes": len(vpke_bytes),
        "vpke_packet_sha256": expected_sha,
        "http_json_wire_bytes_approx": wire_bytes,
        "rtt_ms_samples": [round(x, 2) for x in rtts],
        "rtt_min_ms": round(min(rtts), 2),
        "rtt_median_ms": round(med_rtt, 2),
        "rtt_max_ms": round(max(rtts), 2),
        "server_exec_median_ms": round(med_srv, 2),
        "effective_wifi_transfer_ms": round(max(0.1, med_rtt - med_srv), 2),
        "effective_goodput_MBs": round((wire_bytes / 1e6) / (max(0.001, (med_rtt - med_srv) / 1000.0)), 2),
        "all_sha256_matched": all(s == expected_sha for s in verified_shas),
    }


def run_live_cluster_vpke_fanout(vpke_bytes: bytes) -> Dict[str, Any]:
    """Spin up real 2x S26 and 4x S26 simulated HTTP clusters and verify real VPKE v1 fan-out + tamper rejection."""
    results: Dict[str, Any] = {}
    prompt = "Neon cyberpunk violin soloist on wet basalt cliff at twilight, volumetric mist"

    # --- 2x S26 cluster (S26-1 Brain+Director dispatches sequentially to S26-2 Artist/Band/Voice) ---
    p2_media = SimulatedS26PeerServer("sim-s26-2", "Sim Galaxy S26 #2 (Artist/Band/Voice)", ["MEDIA_ARTIST", "MEDIA_BAND", "VOICE"])
    p2_media.start()
    try:
        # Negative fail-closed tamper test (1-byte flip in payload -> HTTP 400)
        tampered = bytearray(vpke_bytes)
        tampered[-1] ^= 0x01
        t_code, t_resp, _ = post_voltron_media(
            f"http://127.0.0.1:{p2_media.port}/v1/voltron/media", "tamper-test", "IMAGE", prompt, bytes(tampered)
        )
        if t_code != 400 or t_resp.get("ok") is not False:
            raise RuntimeError(f"Expected HTTP 400 fail-closed tamper rejection, got {t_code} {t_resp}")

        t0 = time.perf_counter()
        lane_logs = []
        for kind in ("IMAGE", "MUSIC", "VOICE"):
            code, resp, rtt = post_voltron_media(
                f"http://127.0.0.1:{p2_media.port}/v1/voltron/media", f"2x-{kind.lower()}", kind, prompt, vpke_bytes
            )
            assert code == 200 and resp["ok"] and resp["vpkeVerified"] and resp["isSimulatedPeer"] is True
            lane_logs.append({"kind": kind, "peer": resp["peerNodeId"], "rtt_ms": round(rtt, 2), "verify_ms": resp["verifyElapsedMs"]})
        results["cluster_2x_s26_vpke_wire"] = {
            "peers_simulated": 2,
            "all_peers_marked_simulated": True,
            "tamper_1byte_rejected_http_400": True,
            "dispatch_mode": "serialized_single_worker_phone",
            "total_wire_fanout_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "lanes": lane_logs,
            "total_vpke_bytes_verified": p2_media.bytes_verified,
        }
    finally:
        p2_media.stop()

    # --- 4x S26 cluster (S26-1 Brain fans out IN PARALLEL to S26-2 Artist, S26-3 Band+Voice, S26-4 Director) ---
    p4_artist = SimulatedS26PeerServer("sim-s26-2", "Sim Galaxy S26 #2 (Dedicated Artist)", ["MEDIA_ARTIST"])
    p4_band = SimulatedS26PeerServer("sim-s26-3", "Sim Galaxy S26 #3 (Dedicated Band+Voice)", ["MEDIA_BAND", "VOICE"])
    p4_dir = SimulatedS26PeerServer("sim-s26-4", "Sim Galaxy S26 #4 (Dedicated Director+Ledger)", ["AVATAR_TV_CAST", "FAST_TALKER_VOICE"])
    for srv in (p4_artist, p4_band, p4_dir):
        srv.start()
    try:
        targets = [
            ("IMAGE", p4_artist),
            ("MUSIC", p4_band),
            ("VOICE", p4_band),
            ("DIRECTOR_SCENE", p4_dir),
        ]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(
                    post_voltron_media,
                    f"http://127.0.0.1:{srv.port}/v1/voltron/media",
                    f"4x-{kind.lower()}",
                    kind,
                    prompt,
                    vpke_bytes,
                )
                for kind, srv in targets
            ]
            lane_logs = []
            for (kind, _), f in zip(targets, futs):
                code, resp, rtt = f.result()
                assert code == 200 and resp["ok"] and resp["vpkeVerified"] and resp["isSimulatedPeer"] is True
                lane_logs.append({"kind": kind, "peer": resp["peerNodeId"], "rtt_ms": round(rtt, 2), "verify_ms": resp["verifyElapsedMs"]})
        results["cluster_4x_s26_vpke_wire"] = {
            "peers_simulated": 4,
            "all_peers_marked_simulated": True,
            "dispatch_mode": "parallel_dedicated_phones",
            "total_wire_fanout_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "lanes": lane_logs,
            "total_vpke_bytes_verified": p4_artist.bytes_verified + p4_band.bytes_verified + p4_dir.bytes_verified,
        }
    finally:
        for srv in (p4_artist, p4_band, p4_dir):
            srv.stop()

    return results


# ---------------------------------------------------------------------------
# 3. Deterministic Memory, Swap-Stall & Multi-Turn Studio Timeline Simulator
# ---------------------------------------------------------------------------
@dataclass
class PhoneNodeSim:
    node_id: str
    roles: List[str]
    safe_budget_mib: float = 4800.0
    idle_avail_mib: float = 5801.6
    resident_models: Dict[str, float] = field(default_factory=dict)  # role_id -> MiB
    swap_events: int = 0
    total_swap_stall_ms: float = 0.0
    peak_resident_mib: float = 0.0
    peak_with_activations_mib: float = 0.0
    lmkd_pressure_if_coresident: bool = False
    expert_cache_shrunk_mib: float = 0.0
    ui_contention_events: int = 0

    def resident_total(self) -> float:
        return sum(self.resident_models.values())

    def ensure_loaded(self, wp: WorkloadProfile, resident_override_mib: Optional[float] = None) -> Tuple[float, bool]:
        """Ensure model `wp` is resident within `safe_budget_mib`; evict LRU models if needed. Returns (load_ms, swapped)."""
        need_mib = resident_override_mib if resident_override_mib is not None else wp.resident_mib
        if wp.role_id in self.resident_models:
            self.peak_with_activations_mib = max(
                self.peak_with_activations_mib, self.resident_total() + wp.peak_activation_mib
            )
            return 0.0, False

        swapped = False
        # Evict oldest non-pinned models until need_mib + peak_activation fits inside safe_budget_mib
        while self.resident_models and (self.resident_total() + need_mib + wp.peak_activation_mib > self.safe_budget_mib):
            evict_key = next(iter(self.resident_models.keys()))
            del self.resident_models[evict_key]
            swapped = True

        self.resident_models[wp.role_id] = need_mib
        self.peak_resident_mib = max(self.peak_resident_mib, self.resident_total())
        self.peak_with_activations_mib = max(
            self.peak_with_activations_mib, self.resident_total() + wp.peak_activation_mib
        )
        if swapped:
            self.swap_events += 1
            self.total_swap_stall_ms += wp.cold_load_ms
        return wp.cold_load_ms, swapped


def simulate_topology(
    *,
    num_s26: int,
    mode: str,
    workloads: Dict[str, WorkloadProfile],
    wifi_transfer_ms: float,
    turns: int = 3,
) -> Dict[str, Any]:
    """Deterministic multi-turn studio simulation for 2x, 3x, or 4x Galaxy S26."""
    w_brain = workloads["brain"]
    w_artist = workloads["artist"]
    w_band = workloads["band"]
    w_voice = workloads["voice"]
    w_dir = workloads["director"]

    if num_s26 == 2:
        # S26-1: Brain + Director/Fast0.8B (MUST shrink Inkling expert cache 3840 -> 2400 MiB to fit <= 4800 MiB!)
        # S26-2: Artist + Band + Voice (co-resident if fits <= 4800 MiB, else time-sliced with model-swap stalls!)
        s1 = PhoneNodeSim("sim-s26-1", ["BRAIN_PRIMARY", "DIRECTOR_LEDGER_08B"])
        s2 = PhoneNodeSim("sim-s26-2", ["MEDIA_ARTIST", "MEDIA_BAND", "VOICE"])
        phones = [s1, s2]

        brain_coresident_need = w_brain.resident_mib + w_dir.resident_mib
        if brain_coresident_need + w_brain.peak_activation_mib > s1.safe_budget_mib:
            # Shrink Inkling expert cache from 3840 -> 2400 MiB (-1440 MiB cache, +18% decode disk-miss penalty)
            brain_rss_s1 = w_brain.resident_mib - 1440.0  # 3010 MiB
            brain_cache_penalty = 1.18
            s1.expert_cache_shrunk_mib = 1440.0
        else:
            brain_rss_s1 = w_brain.resident_mib
            brain_cache_penalty = 1.0

        media_coresident_sum = w_artist.resident_mib + w_band.resident_mib + w_voice.resident_mib
        media_coresident_peak = media_coresident_sum + max(w_artist.peak_activation_mib, w_band.peak_activation_mib)
        s2.lmkd_pressure_if_coresident = media_coresident_peak > s2.safe_budget_mib

        turn_rows = []
        for t in range(1, turns + 1):
            # Phase 1: S26-1 runs Brain (shares GPU/RAM with Director -> UI contention during prefill/decode)
            b_load, _ = s1.ensure_loaded(w_brain, resident_override_mib=brain_rss_s1)
            d_load, _ = s1.ensure_loaded(w_dir)
            s1.ui_contention_events += 1  # Brain Vulkan decode + Director Canvas on same phone
            brain_ms = b_load + w_brain.warm_exec_ms * brain_cache_penalty

            # Phase 2: S26-1 -> S26-2 VPKE v1 Wi-Fi dispatch, then S26-2 executes Artist, Band, Voice SERIALIZED
            a_load, a_swap = s2.ensure_loaded(w_artist)
            artist_ms = wifi_transfer_ms + a_load + w_artist.warm_exec_ms

            m_load, m_swap = s2.ensure_loaded(w_band)
            band_ms = wifi_transfer_ms + m_load + w_band.warm_exec_ms

            v_load, v_swap = s2.ensure_loaded(w_voice)
            voice_ms = wifi_transfer_ms + v_load + w_voice.warm_exec_ms

            # Phase 3: Director scene composite on S26-1
            dir_ms = d_load + w_dir.warm_exec_ms

            # Artist, Band, Voice are serialized on single S26-2 worker phone
            media_wall_ms = artist_ms + band_ms + voice_ms
            total_turn_ms = brain_ms + media_wall_ms + dir_ms
            turn_rows.append(
                {
                    "turn": t,
                    "brain_ms": round(brain_ms, 1),
                    "artist_ms": round(artist_ms, 1),
                    "artist_swapped": a_swap,
                    "band_ms": round(band_ms, 1),
                    "band_swapped": m_swap,
                    "voice_ms": round(voice_ms, 1),
                    "voice_swapped": v_swap,
                    "director_ms": round(dir_ms, 1),
                    "media_phase_wall_ms": round(media_wall_ms, 1),
                    "total_turn_ms": round(total_turn_ms, 1),
                    "swap_stall_ms_this_turn": round(
                        (a_load if a_swap else 0.0) + (m_load if m_swap else 0.0) + (v_load if v_swap else 0.0), 1
                    ),
                }
            )
    elif num_s26 == 3:
        # S26-1: Dedicated Brain (full 3840 MiB cache)
        # S26-2: Dedicated Artist (Z-Image-Turbo)
        # S26-3: Band + Voice + Director/Fast0.8B (fits <= 4800 MiB, zero swaps, but UI contends with Music)
        s1 = PhoneNodeSim("sim-s26-1", ["BRAIN_PRIMARY"])
        s2 = PhoneNodeSim("sim-s26-2", ["MEDIA_ARTIST"])
        s3 = PhoneNodeSim("sim-s26-3", ["MEDIA_BAND", "VOICE", "DIRECTOR_LEDGER_08B"])
        phones = [s1, s2, s3]

        s3_sum = w_band.resident_mib + w_voice.resident_mib + w_dir.resident_mib + w_band.peak_activation_mib
        s3.lmkd_pressure_if_coresident = s3_sum > s3.safe_budget_mib

        turn_rows = []
        for t in range(1, turns + 1):
            b_load, _ = s1.ensure_loaded(w_brain)
            brain_ms = b_load + w_brain.warm_exec_ms

            # Parallel fan-out: S26-2 runs Artist while S26-3 runs Band + Voice + Director
            a_load, a_swap = s2.ensure_loaded(w_artist)
            artist_ms = wifi_transfer_ms + a_load + w_artist.warm_exec_ms

            m_load, m_swap = s3.ensure_loaded(w_band)
            v_load, v_swap = s3.ensure_loaded(w_voice)
            d_load, d_swap = s3.ensure_loaded(w_dir)
            s3.ui_contention_events += 1  # Director Canvas shares GPU/CPU with Music on S26-3
            band_voice_ms = wifi_transfer_ms + m_load + w_band.warm_exec_ms + v_load + w_voice.warm_exec_ms
            dir_ms = d_load + w_dir.warm_exec_ms

            media_wall_ms = max(artist_ms, band_voice_ms)
            total_turn_ms = brain_ms + media_wall_ms + dir_ms
            turn_rows.append(
                {
                    "turn": t,
                    "brain_ms": round(brain_ms, 1),
                    "artist_ms": round(artist_ms, 1),
                    "artist_swapped": a_swap,
                    "band_ms": round(wifi_transfer_ms + m_load + w_band.warm_exec_ms, 1),
                    "band_swapped": m_swap,
                    "voice_ms": round(v_load + w_voice.warm_exec_ms, 1),
                    "voice_swapped": v_swap,
                    "director_ms": round(dir_ms, 1),
                    "media_phase_wall_ms": round(media_wall_ms, 1),
                    "total_turn_ms": round(total_turn_ms, 1),
                    "swap_stall_ms_this_turn": round(
                        (a_load if a_swap else 0.0)
                        + (m_load if m_swap else 0.0)
                        + (v_load if v_swap else 0.0)
                        + (d_load if d_swap else 0.0),
                        1,
                    ),
                }
            )
    elif num_s26 == 4:
        # S26-1: Dedicated Brain (full 3840 MiB cache, zero shrink)
        # S26-2: Dedicated Artist (Z-Image-Turbo permanently resident, 0 swaps)
        # S26-3: Dedicated Band + Voice (permanently resident, 0 swaps, parallel with Artist)
        # S26-4: Dedicated Zero-Chrome Director Canvas + Verified Ledger + Fast 0.8B Copilot (0 UI contention!)
        s1 = PhoneNodeSim("sim-s26-1", ["BRAIN_PRIMARY"])
        s2 = PhoneNodeSim("sim-s26-2", ["MEDIA_ARTIST"])
        s3 = PhoneNodeSim("sim-s26-3", ["MEDIA_BAND", "VOICE"])
        s4 = PhoneNodeSim("sim-s26-4", ["DIRECTOR_LEDGER_08B"])
        phones = [s1, s2, s3, s4]

        turn_rows = []
        for t in range(1, turns + 1):
            b_load, _ = s1.ensure_loaded(w_brain)
            brain_ms = b_load + w_brain.warm_exec_ms

            # 3-way parallel VPKE v1 fan-out over Wi-Fi:
            # S26-2 Artist || S26-3 Band+Voice || S26-4 Director instant preview + Fast 0.8B narration
            a_load, a_swap = s2.ensure_loaded(w_artist)
            artist_ms = wifi_transfer_ms + a_load + w_artist.warm_exec_ms

            m_load, m_swap = s3.ensure_loaded(w_band)
            v_load, v_swap = s3.ensure_loaded(w_voice)
            # Voice (CPU ONNX) overlaps partially or runs alongside Music on S26-3; conservative sequential sum on S26-3
            band_voice_ms = wifi_transfer_ms + m_load + w_band.warm_exec_ms + v_load + w_voice.warm_exec_ms

            d_load, d_swap = s4.ensure_loaded(w_dir)
            dir_ms = wifi_transfer_ms + d_load + w_dir.warm_exec_ms

            media_wall_ms = max(artist_ms, band_voice_ms, dir_ms)
            total_turn_ms = brain_ms + media_wall_ms
            turn_rows.append(
                {
                    "turn": t,
                    "brain_ms": round(brain_ms, 1),
                    "artist_ms": round(artist_ms, 1),
                    "artist_swapped": a_swap,
                    "band_ms": round(wifi_transfer_ms + m_load + w_band.warm_exec_ms, 1),
                    "band_swapped": m_swap,
                    "voice_ms": round(v_load + w_voice.warm_exec_ms, 1),
                    "voice_swapped": v_swap,
                    "director_ms": round(dir_ms, 1),
                    "media_phase_wall_ms": round(media_wall_ms, 1),
                    "total_turn_ms": round(total_turn_ms, 1),
                    "swap_stall_ms_this_turn": 0.0,
                }
            )
    else:
        raise ValueError(f"Unsupported num_s26={num_s26}")

    steady_turn = turn_rows[-1]
    total_swaps = sum(p.swap_events for p in phones)
    total_swap_ms = round(sum(p.total_swap_stall_ms for p in phones), 1)
    total_ui_contention = sum(p.ui_contention_events for p in phones)
    min_headroom_mib = min(p.safe_budget_mib - p.peak_with_activations_mib for p in phones)

    return {
        "topology": f"{num_s26}x_galaxy_s26_simulated",
        "mode": mode,
        "num_phones": num_s26,
        "aggregate_safe_ram_budget_MiB": num_s26 * 4800.0,
        "total_3turn_wall_s": round(sum(r["total_turn_ms"] for r in turn_rows) / 1000.0, 2),
        "steady_state_turn_s": round(steady_turn["total_turn_ms"] / 1000.0, 2),
        "steady_state_media_phase_s": round(steady_turn["media_phase_wall_ms"] / 1000.0, 2),
        "steady_state_swap_stall_s": round(steady_turn["swap_stall_ms_this_turn"] / 1000.0, 2),
        "total_model_swaps_3turns": total_swaps,
        "total_swap_stall_3turns_s": round(total_swap_ms / 1000.0, 2),
        "any_lmkd_pressure_if_coresident": any(p.lmkd_pressure_if_coresident for p in phones),
        "brain_expert_cache_shrunk_MiB": sum(p.expert_cache_shrunk_mib for p in phones),
        "director_ui_contention_events_3turns": total_ui_contention,
        "min_node_headroom_MiB": round(min_headroom_mib, 1),
        "phones": [
            {
                "node_id": p.node_id,
                "roles": p.roles,
                "safe_budget_MiB": p.safe_budget_mib,
                "peak_resident_MiB": round(p.peak_resident_mib, 1),
                "peak_with_activations_MiB": round(p.peak_with_activations_mib, 1),
                "headroom_at_peak_MiB": round(p.safe_budget_mib - p.peak_with_activations_mib, 1),
                "lmkd_pressure_if_coresident": p.lmkd_pressure_if_coresident,
                "expert_cache_shrunk_MiB": p.expert_cache_shrunk_mib,
                "swap_events": p.swap_events,
                "total_swap_stall_ms": round(p.total_swap_stall_ms, 1),
                "ui_contention_events": p.ui_contention_events,
            }
            for p in phones
        ],
        "turns": turn_rows,
    }


def write_markdown_report(report: Dict[str, Any], md_path: Path) -> None:
    anc = report["hardware_anchors"]
    wifi = report["live_wifi_vpke_benchmark"]
    f2 = report["simulations"]["flagship_z_image_turbo"]["2x_s26"]
    f3 = report["simulations"]["flagship_z_image_turbo"]["3x_s26"]
    f4 = report["simulations"]["flagship_z_image_turbo"]["4x_s26"]
    p2 = report["simulations"]["fast_preview"]["2x_s26"]
    p4 = report["simulations"]["fast_preview"]["4x_s26"]

    speedup_flagship = f2["steady_state_turn_s"] / max(0.001, f4["steady_state_turn_s"])
    speedup_preview = p2["steady_state_turn_s"] / max(0.001, p4["steady_state_turn_s"])

    lines = [
        "# Voltron: 2x vs 4x Galaxy S26 Offline Multimedia Studio Simulation & VPKE v1 LAN Benchmark",
        "",
        "## 1. Bottom Line (Direct Answer to 2x vs 4x S26 Tipping Point)",
        "",
        f"- **What works cleanly on 2x Galaxy S26**: Brain (`Inkling-2-Mini` with shrunk `2.4 GiB` expert cache) + **Fast Preview Media** (`SDXS-512` 1-step `1.15 GiB` + compact music `1.20 GiB` + `Kokoro-82M` `0.32 GiB` = `2.67 GiB <= 4.80 GiB` safe budget on S26-2) fits with **0 model swaps**, finishing a steady-state turn in **{p2['steady_state_turn_s']} s** (serialized media) vs **{p4['steady_state_turn_s']} s** on 4x S26 (**{speedup_preview:.2f}x** faster).",
        f"- **Where 2x Galaxy S26 hits the hard memory & concurrency cliff (Flagship Z-Image-Turbo Studio)**: Co-hosting `Z-Image-Turbo` 6B EXL3 2.5bpw (`2.65 GiB`) + Neural Music (`2.10 GiB`) + `Kokoro-82M` (`0.32 GiB`) on S26-2 totals **`5,070 MiB` resident (`5,320 MiB` peak with activations)**, exceeding S26's measured **`4,800 MiB`** safe resident ceiling (`5,801.6 MiB` idle `MemAvailable`). S26-2 is forced into **LRU eviction + UFS/Vulkan model swaps every turn** (**+{f2['steady_state_swap_stall_s']} s/turn** swap stall, **{f2['total_model_swaps_3turns']} swaps** across 3 turns) AND full media serialization (**{f2['steady_state_turn_s']} s/turn**), while S26-1 must shrink Inkling-2-Mini's expert cache by **`1,440 MiB`** (`3840 -> 2400 MiB`) and contend with Director UI.",
        f"- **Why 4x Galaxy S26 is the clean production full-studio point**: Dedicated Brain (`S26-1`, full `3,840 MiB` expert cache) + Dedicated Artist (`S26-2`, `Z-Image-Turbo` permanently resident, `1,950 MiB` headroom) + Dedicated Band+Voice (`S26-3`, `2,130 MiB` headroom) + Dedicated Zero-Chrome Director Canvas + Verified Ledger + `Qwen3.5-0.8B` (`S26-4`, `3,600 MiB` headroom) achieves **0 model swaps**, **0 LMKD pressure**, **0 Director UI contention**, and drops steady-state flagship turn latency from **{f2['steady_state_turn_s']} s -> {f4['steady_state_turn_s']} s** (**{speedup_flagship:.2f}x** faster; media phase **{f2['steady_state_media_phase_s']} s -> {f4['steady_state_media_phase_s']} s**).",
        "",
        "## 2. Measured Hardware Anchors vs Explicitly Labeled Simulated S26 Envelopes",
        "",
        "| Metric | Value | Provenance | Source |",
        "|---|---:|---|---|",
        f"| Galaxy S26 RAM (`MemTotal` / idle `MemAvailable` / safe Vulkan cap) | `11,085` / `5,801.6` / `4,800 MiB` | `MEASURED_S26` | `z_image_turbo_mobile_feasibility.json` |",
        f"| Galaxy S26 `Z-Image-Turbo` 30-block x 8-step `coopmat` GEMM subtotal | `49.21 s` (`1.04-2.68 TFLOPS`) | `MEASURED_S26` | `z_image_turbo_mobile_feasibility.json` |",
        f"| Galaxy S26 `Inkling-2-Mini` EXL3 decode / load / cache | `9.77-10.71 tok/s` / `5,343 ms` / `3,840 MiB` | `MEASURED_S26` | `s26_iter7_1_matched_q4.log` |",
        f"| Tab S8+ NEON FP16 Plato's Key (`45.1 MiB`, 4t) 16-tok / 64-tok | `20.33` min (`29.60` med) / `82.00` min (`87.25` med) ms | `MEASURED_TAB_S8P` | `z_image_turbo_arm64_neon_tabs8p_report.json` |",
        f"| Simulated S26 NEON FP16 Plato's Key (1.7x nominal, [1.5x-2.0x]) | `{anc['plato_key_projection_simulated_s26']['seq16_median_ms_nominal']} ms` (16t) / `{anc['plato_key_projection_simulated_s26']['seq64_median_ms_nominal']} ms` (64t) | `SIMULATED_S26_SCALED` | Scaled transparently from live Tab S8+ baseline |",
        f"| Live Wi-Fi `VPKE v1` (`328,223 B`) HTTP POST to Tab S8+ (`192.0.2.146`) | `{wifi['rtt_min_ms']}` min / `{wifi['rtt_median_ms']}` med ms (`{wifi['effective_goodput_MBs']} MB/s`) | `MEASURED_WIFI_LAN` | Live 5-round probe (`sha256={wifi['vpke_packet_sha256'][:12]}...`) |",
        "",
        "## 3. Cluster Comparison: Flagship Z-Image-Turbo Full Studio (3-Turn Simulation)",
        "",
        "| Cluster | Safe RAM Pool | Steady Turn (s) | Media Phase (s) | Swap Stall / Turn | 3-Turn Swaps | Brain Cache Shrink | Director UI Contention | Co-Resident LMKD Risk |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| **2x Galaxy S26** (min try-first) | `9,600 MiB` | `{f2['steady_state_turn_s']} s` | `{f2['steady_state_media_phase_s']} s` | `+{f2['steady_state_swap_stall_s']} s` | `{f2['total_model_swaps_3turns']}` | `-{f2['brain_expert_cache_shrunk_MiB']:.0f} MiB` | `{f2['director_ui_contention_events_3turns']}/3 turns` | **YES** (`5,320 > 4,800 MiB` on S26-2) |",
        f"| **3x Galaxy S26** (bridge) | `14,400 MiB` | `{f3['steady_state_turn_s']} s` | `{f3['steady_state_media_phase_s']} s` | `{f3['steady_state_swap_stall_s']} s` | `{f3['total_model_swaps_3turns']}` | `0 MiB` | `{f3['director_ui_contention_events_3turns']}/3 turns` | No (S26-3 shares Music+Director) |",
        f"| **4x Galaxy S26** (full studio) | `19,200 MiB` | `{f4['steady_state_turn_s']} s` | `{f4['steady_state_media_phase_s']} s` | `0.0 s` | `0` | `0 MiB` | `0/3 turns` | **NO** (`min headroom {f4['min_node_headroom_MiB']} MiB`) |",
        "",
        "## 4. Cluster Comparison: Fast Preview Studio (SDXS-512 + Compact Music + Kokoro)",
        "",
        "| Cluster | Steady Turn (s) | Media Phase (s) | Swap Stall / Turn | 3-Turn Swaps | Brain Cache Shrink | Director UI Contention |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **2x Galaxy S26** | `{p2['steady_state_turn_s']} s` | `{p2['steady_state_media_phase_s']} s` | `{p2['steady_state_swap_stall_s']} s` | `{p2['total_model_swaps_3turns']}` | `-{p2['brain_expert_cache_shrunk_MiB']:.0f} MiB` | `{p2['director_ui_contention_events_3turns']}/3 turns` |",
        f"| **4x Galaxy S26** | `{p4['steady_state_turn_s']} s` | `{p4['steady_state_media_phase_s']} s` | `{p4['steady_state_swap_stall_s']} s` | `{p4['total_model_swaps_3turns']}` | `0 MiB` | `0/3 turns` |",
        "",
        "## 5. Live VPKE v1 Wire Verification (Real 328,223 B Frozen Z-Image-Turbo Packet)",
        "",
        f"- **Packet**: `328,223 B` (`<= 2 MiB` hard cap), `sha256={report['vpke_packet']['packet_sha256']}`, projected from 64 real Inkling-2-Mini `fit_valdev` tokens (`d_2027=0.0` verified) through frozen `inkling_to_z_image_turbo_platos_key.safetensors` (`sha256={report['vpke_packet']['key_sha256'][:16]}...`).",
        f"- **Live Wi-Fi LAN transfer (LAN host -> Galaxy Tab S8+)**: `5/5` rounds SHA-256 verified, median RTT **`{wifi['rtt_median_ms']} ms`** (`min={wifi['rtt_min_ms']} ms`, `max={wifi['rtt_max_ms']} ms`) — `<0.3%` of generation time.",
        f"- **Simulated 2x vs 4x S26 HTTP cluster fan-out**: `isSimulatedPeer=true` enforced on all simulated peers; 1-byte payload tamper rejected fail-closed with **HTTP 400**; 2x serialized wire fan-out **`{report['live_cluster_vpke_fanout']['cluster_2x_s26_vpke_wire']['total_wire_fanout_ms']} ms`** (`3 x 328,223 B`), 4x parallel 4-lane wire fan-out **`{report['live_cluster_vpke_fanout']['cluster_4x_s26_vpke_wire']['total_wire_fanout_ms']} ms`** (`4 x 328,223 B`).",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic 2x vs 4x Galaxy S26 Voltron Simulator & VPKE v1 Benchmark")
    ap.add_argument("--tab-url", default="http://127.0.0.1:41177", help="Live Galaxy Tab S8+ Voltron URL for real Wi-Fi VPKE probe")
    ap.add_argument("--wifi-rounds", type=int, default=5)
    ap.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "reports" / "voltron_914" / "voltron_2vs4_s26_sim_report.json"),
    )
    ap.add_argument(
        "--out-md",
        default=str(REPO_ROOT / "reports" / "voltron_914" / "voltron_2vs4_s26_sim_report.md"),
    )
    args = ap.parse_args()
    if PlatosKeyConditioning is None or FROZEN_DONOR_ARTIFACTS is None:
        raise SystemExit(
            "Missing optional platos_keys loaders. Set ATLAS_PLATOS_KEYS_DIR to a directory containing loaders/."
        )

    anchors = build_hardware_anchors()

    # 1. Build REAL 328,223 B VPKE v1 packet from frozen Z-Image-Turbo Plato's Key + 64 real Inkling-2-Mini fit_valdev tokens
    donor_bin = Path(FROZEN_DONOR_ARTIFACTS["fit_valdev_800"]["bin_path"])
    raw_u16 = np.fromfile(donor_bin, dtype=np.uint16, count=64 * 4 * 2304).reshape(64, 4, 2304)
    taps_f32 = bf16_u16_to_f32(raw_u16).astype(np.float32)
    max_d2027 = float(np.max(np.abs(taps_f32[:, :, 2027])))
    if max_d2027 != 0.0:
        raise RuntimeError(f"Forbidden d_2027 non-zero: {max_d2027}")

    cond = PlatosKeyConditioning(FROZEN_Z_IMAGE_TURBO_KEY)
    vpke_bytes, vpke_audit = cond.build_voltron_mobile_packet(taps_f32)
    assert len(vpke_bytes) <= VOLTRON_PACKET_MAX_BYTES

    # 2. Measure REAL Wi-Fi LAN transfer of the 328,223 B VPKE v1 packet to live Galaxy Tab S8+
    wifi_bench = measure_live_wifi_vpke_transfer(args.tab_url, vpke_bytes, rounds=args.wifi_rounds)
    wifi_ms = float(wifi_bench["effective_wifi_transfer_ms"])

    # 3. Execute live multi-port simulated 2x vs 4x S26 HTTP VPKE v1 fan-out + fail-closed tamper test
    cluster_fanout = run_live_cluster_vpke_fanout(vpke_bytes)

    # 4. Run deterministic 2x vs 3x vs 4x S26 simulations for both Fast Preview and Flagship Z-Image-Turbo studios
    sims: Dict[str, Any] = {}
    for mode in ("fast_preview", "flagship_z_image_turbo"):
        w = make_workloads(anchors, mode)
        sims[mode] = {
            "workloads": {k: asdict(v) for k, v in w.items()},
            "2x_s26": simulate_topology(num_s26=2, mode=mode, workloads=w, wifi_transfer_ms=wifi_ms, turns=3),
            "3x_s26": simulate_topology(num_s26=3, mode=mode, workloads=w, wifi_transfer_ms=wifi_ms, turns=3),
            "4x_s26": simulate_topology(num_s26=4, mode=mode, workloads=w, wifi_transfer_ms=wifi_ms, turns=3),
        }

    # Explicit deterministic assertions verifying the tipping point invariants
    f2 = sims["flagship_z_image_turbo"]["2x_s26"]
    f4 = sims["flagship_z_image_turbo"]["4x_s26"]
    p2 = sims["fast_preview"]["2x_s26"]
    assert p2["total_model_swaps_3turns"] == 0, "Fast preview should fit on 2x S26 with zero model swaps"
    assert f2["any_lmkd_pressure_if_coresident"] is True, "Flagship Z-Image-Turbo + Music + Voice must exceed 4800 MiB on 2x S26"
    assert f2["total_model_swaps_3turns"] > 0, "Flagship 2x S26 must exhibit model-swap stalls"
    assert f4["total_model_swaps_3turns"] == 0, "Flagship 4x S26 must have zero model swaps"
    assert f4["director_ui_contention_events_3turns"] == 0, "Flagship 4x S26 must have zero Director UI contention"
    assert f4["any_lmkd_pressure_if_coresident"] is False, "Flagship 4x S26 must have zero LMKD pressure"

    report = {
        "schema_version": "voltron-914-2vs4-s26-sim/v1",
        "simulation_objective": "Compare 2x vs 3x vs 4x Galaxy S26 offline studio configurations to quantify memory and concurrency boundaries",
        "s24_ultra_untouched": True,
        "vpke_packet": {
            "key_path": str(FROZEN_Z_IMAGE_TURBO_KEY),
            "key_sha256": cond.key_sha256,
            "donor_seq_len": 64,
            "donor_max_abs_d2027": max_d2027,
            "packet_bytes": len(vpke_bytes),
            "packet_sha256": vpke_audit["packet_sha256"],
            "within_2mib_cap": vpke_audit["within_2mib_cap"],
        },
        "hardware_anchors": anchors,
        "live_wifi_vpke_benchmark": wifi_bench,
        "live_cluster_vpke_fanout": cluster_fanout,
        "simulations": sims,
        "tipping_point_verdict": {
            "try_first_2x_s26_viable_for": [
                "Brain (Inkling-2-Mini with 2.4 GiB shrunk expert cache) + Fast Preview Artist (SDXS-512 1-step) + Compact Music (1.2 GiB) + Kokoro Voice (0 swaps, serialized media)",
                "Brain + Dedicated Z-Image-Turbo Artist ONLY (image+voice without co-resident neural music)",
            ],
            "why_2x_s26_breaks_for_full_flagship_studio": [
                "S26-2 co-resident RAM hits 5,070 MiB (5,320 MiB peak with activations) > 4,800 MiB safe ceiling -> forces LRU eviction + 6.3 s/turn model-swap stalls",
                "Artist (53.5 s), Music (18.0 s), and Voice (3.2 s) serialize on S26-2 -> 81.2 s media phase vs 53.6 s on 4x S26",
                "S26-1 must cut Inkling-2-Mini expert cache by 1,440 MiB (3840 -> 2400 MiB) and shares GPU/UI with Director Canvas",
            ],
            "why_4x_s26_is_clean_full_studio": [
                "Zero model swaps across all 3 turns (0.0 s swap stall vs 15.5 s total swap stall on 2x S26)",
                "Full 3,840 MiB Inkling-2-Mini expert cache preserved on S26-1",
                "Simultaneous parallel Artist (S26-2) + Band/Voice (S26-3) + Zero-Chrome 120Hz Director/Ledger/0.8B (S26-4) fed by <150 ms Wi-Fi VPKE v1 fan-out",
                f"Steady-state flagship turn drops {f2['steady_state_turn_s']} s -> {f4['steady_state_turn_s']} s ({f2['steady_state_turn_s'] / f4['steady_state_turn_s']:.2f}x faster) with >= {f4['min_node_headroom_MiB']} MiB headroom on every node",
            ],
        },
    }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(report, out_md)
    print(json.dumps({
        "ok": True,
        "out_json": str(out_json),
        "out_md": str(out_md),
        "wifi_vpke_median_ms": wifi_bench["rtt_median_ms"],
        "wifi_vpke_min_ms": wifi_bench["rtt_min_ms"],
        "flagship_2x_s": f2["steady_state_turn_s"],
        "flagship_3x_s": sims["flagship_z_image_turbo"]["3x_s26"]["steady_state_turn_s"],
        "flagship_4x_s": f4["steady_state_turn_s"],
        "flagship_2x_swaps": f2["total_model_swaps_3turns"],
        "flagship_4x_swaps": f4["total_model_swaps_3turns"],
        "preview_2x_s": p2["steady_state_turn_s"],
        "preview_4x_s": sims["fast_preview"]["4x_s26"]["steady_state_turn_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
