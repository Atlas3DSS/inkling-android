#!/usr/bin/env python3
"""
Memory/compute-capped simulated 4th phone peer for #914 Voltron N-phone Local Multimedia Mesh testing.

Speaks the exact same LAN protocol as the Android VoltronMeshService:
  - UDP port 41914 capability beacons (broadcast + optional unicast targets)
  - GET  /v1/voltron/capability
  - GET  /v1/voltron/plan
  - POST /v1/voltron/media   (verifies <=2 MB Plato-Key conditioning bytes + synthesizes deterministic PNG/WAV/scene)

Honesty invariant:
  Always advertises `"isSimulatedPeer": true` on the wire so every real Samsung device
  and every topology summary explicitly reports `N real + 1 simulated` peers.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import json
import math
import os
import resource
import socket
import struct
import threading
import time
import zlib
from typing import Any, Dict, List

DISCOVERY_UDP_PORT = 41914
MAX_CONDITIONING_BYTES = 2 * 1024 * 1024  # 2 MiB Plato-Key budget


def detect_lan_ip(target_ip: str = "192.168.86.1") -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((target_ip, 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def apply_memory_cap(cap_mb: int) -> None:
    if cap_mb <= 0:
        return
    try:
        cap_bytes = cap_mb * 1024 * 1024
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard == resource.RLIM_INFINITY or cap_bytes <= hard:
            resource.setrlimit(resource.RLIMIT_AS, (cap_bytes, hard))
    except Exception:
        pass


def make_png_bytes(width: int, height: int, seed_bytes: bytes) -> bytes:
    width = max(16, min(width, 256))
    height = max(16, min(height, 256))
    h = hashlib.sha256(seed_bytes).digest()
    r0, g0, b0 = h[0], h[1], h[2]
    r1, g1, b1 = h[3], h[4], h[5]
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        fy = y / max(1, height - 1)
        for x in range(width):
            fx = x / max(1, width - 1)
            wave = int(28 * math.sin((fx * 6.0 + fy * 4.0) * math.pi + (h[6] / 255.0) * 6.28))
            r = max(0, min(255, int(r0 * (1.0 - fx) + r1 * fx) + wave))
            g = max(0, min(255, int(g0 * (1.0 - fy) + g1 * fy) + wave))
            b = max(0, min(255, int((b0 + b1) * 0.5) - wave))
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_wav_bytes(duration_ms: int, seed_bytes: bytes) -> bytes:
    duration_ms = max(250, min(duration_ms, 5000))
    sample_rate = 22050
    num_samples = int(sample_rate * duration_ms / 1000)
    h = hashlib.sha256(seed_bytes).digest()
    root_hz = 220.0 * (2.0 ** ((h[0] % 12) / 12.0))
    chord = (root_hz, root_hz * 1.25, root_hz * 1.5, root_hz * 2.0)
    pcm = bytearray(num_samples * 2)
    for i in range(num_samples):
        t = i / sample_rate
        env = min(1.0, t / 0.04) * min(1.0, (num_samples - i) / (sample_rate * 0.08))
        note = chord[(i // max(1, num_samples // 4)) % len(chord)]
        val = 0.25 * math.sin(2.0 * math.pi * root_hz * t) + 0.20 * math.sin(2.0 * math.pi * note * t)
        sample = max(-32767, min(32767, int(round(val * env * 32767.0))))
        struct.pack_into("<h", pcm, i * 2, sample)
    data_size = len(pcm)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        1,  # mono
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return hdr + bytes(pcm)


class SimulatedPeerState:
    def __init__(self, args: argparse.Namespace, lan_ip: str, port: int) -> None:
        self.node_id = args.node_id
        self.display_name = args.display_name
        self.model = args.model
        self.soc_model = args.soc_model
        self.ram_mb = args.ram_mb
        self.compute_delay_ms = args.compute_delay_ms
        self.lan_ip = lan_ip
        self.port = port
        self.peers: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.jobs_handled = 0

    def local_capability(self) -> Dict[str, Any]:
        return {
            "protocol": "voltron-pq-v1",
            "nodeId": self.node_id,
            "displayName": self.display_name,
            "manufacturer": "Atlas Simulated",
            "model": self.model,
            "socModel": self.soc_model,
            "deviceClass": "PHONE",
            "totalRamMb": self.ram_mb,
            "availRamMb": int(self.ram_mb * 0.62),
            "batteryPct": 88,
            "isCharging": True,
            "thermal": "NOMINAL",
            "hasVulkan": True,
            "hasFastTalker": True,
            "hasInklingMini": False,
            "hasHomeGpu": False,
            "hasImageWorker": True,
            "hasMusicWorker": True,
            "isSimulatedPeer": True,
            "hostAddress": self.lan_ip,
            "port": self.port,
            "lastSeenMs": int(time.time() * 1000),
        }

    def snapshot_nodes(self) -> List[Dict[str, Any]]:
        now = int(time.time() * 1000)
        with self.lock:
            stale = [k for k, v in self.peers.items() if now - int(v.get("lastSeenMs", now)) > 180_000]
            for k in stale:
                del self.peers[k]
            nodes = [self.local_capability()] + list(self.peers.values())
        return sorted(nodes, key=lambda n: n["nodeId"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulated 4th phone peer for #914 Voltron LAN mesh")
    ap.add_argument("--node-id", default="simphone4-voltron04")
    ap.add_argument("--display-name", default="Sim Phone 4")
    ap.add_argument("--model", default="SIM-PHONE4")
    ap.add_argument("--soc-model", default="SM8550-SIM")
    ap.add_argument("--ram-mb", type=int, default=8192)
    ap.add_argument("--mem-cap-mb", type=int, default=1024, help="RLIMIT_AS cap in MiB for the simulated process")
    ap.add_argument("--compute-delay-ms", type=int, default=120, help="Simulated mobile synthesis latency in ms")
    ap.add_argument("--port", type=int, default=41984)
    ap.add_argument("--bind-ip", default="")
    ap.add_argument("--unicast-peers", default="", help="Comma-separated LAN IPs to also send UDP 41914 beacons to")
    args = ap.parse_args()

    apply_memory_cap(args.mem_cap_mb)
    lan_ip = args.bind_ip or detect_lan_ip()
    unicast_ips = [x.strip() for x in args.unicast_peers.split(",") if x.strip()]

    state = SimulatedPeerState(args, lan_ip, args.port)
    stop_ev = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.startswith("/v1/voltron/capability") or self.path == "/":
                self._send_json(200, state.local_capability())
            elif self.path.startswith("/v1/voltron/plan"):
                nodes = state.snapshot_nodes()
                real_count = sum(1 for n in nodes if not n.get("isSimulatedPeer", False) and n.get("deviceClass") != "DESKTOP_GPU")
                sim_count = sum(1 for n in nodes if n.get("isSimulatedPeer", False))
                self._send_json(
                    200,
                    {
                        "localNodeId": state.node_id,
                        "isSimulatedPeer": True,
                        "realMobileCount": real_count,
                        "simulatedPeerCount": sim_count,
                        "jobsHandled": state.jobs_handled,
                        "nodes": nodes,
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self.path.startswith("/v1/voltron/media"):
                self._send_json(404, {"error": "not_found"})
                return
            t0 = time.monotonic()
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(clen, 4 * 1024 * 1024))
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as ex:
                self._send_json(400, {"ok": False, "error": f"bad_json: {ex}"})
                return

            cond_b64 = str(req.get("conditioningB64", ""))
            try:
                cond_bytes = base64.b64decode(cond_b64) if cond_b64 else b""
            except Exception:
                self._send_json(400, {"ok": False, "error": "invalid_conditioning_b64"})
                return
            if len(cond_bytes) > MAX_CONDITIONING_BYTES:
                self._send_json(413, {"ok": False, "error": "conditioning_exceeds_2mb_limit"})
                return

            if state.compute_delay_ms > 0:
                time.sleep(state.compute_delay_ms / 1000.0)

            kind = str(req.get("kind", "MUSIC")).upper()
            job_id = str(req.get("jobId", f"sim-{int(time.time()*1000)}"))
            prompt = str(req.get("prompt", ""))
            seed = int(req.get("seed", 42))
            cond_sha = hashlib.sha256(cond_bytes).hexdigest()
            seed_bytes = f"{job_id}|{kind}|{prompt}|{seed}|{cond_sha}".encode("utf-8")

            if kind == "IMAGE":
                art = make_png_bytes(int(req.get("width", 128)), int(req.get("height", 128)), seed_bytes)
                mime = "image/png"
                mode = "simulated_peer_procedural_png_v1"
            elif kind in ("MUSIC", "VOICE"):
                art = make_wav_bytes(int(req.get("durationMs", 1200)), seed_bytes)
                mime = "audio/wav"
                mode = "simulated_peer_pcm_synth_wav_v1"
            else:
                scene = {
                    "jobId": job_id,
                    "prompt": prompt,
                    "conditioningSha256": cond_sha,
                    "directorNode": state.node_id,
                    "isSimulatedPeer": True,
                }
                art = json.dumps(scene, separators=(",", ":")).encode("utf-8")
                mime = "application/json"
                mode = "simulated_peer_director_scene_v1"

            art_sha = hashlib.sha256(art).hexdigest()
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
            state.jobs_handled += 1
            self._send_json(
                200,
                {
                    "ok": True,
                    "jobId": job_id,
                    "kind": kind,
                    "peerNodeId": state.node_id,
                    "peerDisplayName": state.display_name,
                    "isSimulatedPeer": True,
                    "workerMode": mode,
                    "conditioningBytes": len(cond_bytes),
                    "conditioningSha256": cond_sha,
                    "artifactMime": mime,
                    "artifactBytes": len(art),
                    "artifactSha256": art_sha,
                    "artifactB64": base64.b64encode(art).decode("ascii"),
                    "elapsedMs": elapsed_ms,
                    "error": "",
                },
            )

    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    state.port = httpd.server_address[1]

    def udp_rx() -> None:
        ds = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ds.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            ds.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except OSError:
            pass
        ds.settimeout(1.0)
        ds.bind(("", DISCOVERY_UDP_PORT))
        while not stop_ev.is_set():
            try:
                data, addr = ds.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                cap = json.loads(data.decode("utf-8"))
            except Exception:
                continue
            nid = cap.get("nodeId")
            if not nid or nid == state.node_id:
                continue
            cap["hostAddress"] = addr[0]
            cap["lastSeenMs"] = int(time.time() * 1000)
            with state.lock:
                is_new = nid not in state.peers
                state.peers[nid] = cap
            if is_new:
                print(
                    f"[sim-peer] discovered peer node={nid} name={cap.get('displayName')} "
                    f"ip={addr[0]}:{cap.get('port')} sim={cap.get('isSimulatedPeer', False)}",
                    flush=True,
                )
        ds.close()

    def udp_tx() -> None:
        ds = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ds.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        while not stop_ev.is_set():
            payload = json.dumps(state.local_capability(), separators=(",", ":")).encode("utf-8")
            targets = ["255.255.255.255"]
            parts = lan_ip.split(".")
            if len(parts) == 4:
                targets.append(f"{parts[0]}.{parts[1]}.{parts[2]}.255")
            targets.extend(unicast_ips)
            for tgt in dict.fromkeys(targets):
                try:
                    ds.sendto(payload, (tgt, DISCOVERY_UDP_PORT))
                except OSError:
                    pass
            stop_ev.wait(2.0)
        ds.close()

    threading.Thread(target=udp_rx, daemon=True).start()
    threading.Thread(target=udp_tx, daemon=True).start()
    print(
        f"[sim-peer] STARTED node={state.node_id} ip={lan_ip}:{state.port} "
        f"ramMb={state.ram_mb} memCapMb={args.mem_cap_mb} isSimulatedPeer=true",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        httpd.shutdown()


if __name__ == "__main__":
    main()
