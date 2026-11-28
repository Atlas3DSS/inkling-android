#!/usr/bin/env python3
"""
Lightweight zero-GPU local LAN Home Brain test harness for Step 1 of the
Zero-Filler Hybrid Architecture (180ms Race Window + Endpointing Pre-Warm +
Substantive Clause-1 Prefix-Locked Continuation).

Usage:
  python3 scripts/hybrid_home_brain_harness.py --host 192.168.86.28 --port 18080 --mode deep --delay-ms 1500
  python3 scripts/hybrid_home_brain_harness.py --host 192.168.86.28 --port 18080 --mode fast --delay-ms 45
"""
import argparse
import hashlib
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE_LOCK = threading.Lock()
STATE = {
    "mode": "deep",           # "fast" (wins 180ms race) or "deep" (triggers Clause-1 bridge)
    "probe_delay_ms": 1500,   # simulated deep prefill/thinking delay on fresh T=0 turn
    "cont_delay_ms": 22,      # warm KV continuation TTFT after assistant_prefix (~7ms prefill + overhead)
    "decode_tok_s": 180.0,    # simulated RTX 3090 decode speed
    "prewarm_events": [],
    "chat_events": [],
}

CONTINUATION_BY_TOPIC = {
    "prime": (
        " Formally, suppose only finitely many primes p_1, p_2, ..., p_n exist, and construct "
        "N = (p_1 * p_2 * ... * p_n) + 1. Because N leaves remainder 1 when divided by every p_i, "
        "any prime divisor q of N must lie outside that finite list—contradicting completeness. QED."
    ),
    "sqrt": (
        " Assuming sqrt(2) = a/b in lowest terms gives a^2 = 2b^2, forcing a to be even (a = 2k). "
        "Substituting yields 4k^2 = 2b^2, so b^2 = 2k^2 and b is also even, contradicting coprimality."
    ),
    "default": (
        " From that foundation, the Home Brain completes the full derivation with warm KV context: "
        "every constraint resolves deterministically without repeating the opening clause, proving "
        "seamless token-23 continuation across the local LAN link."
    ),
}


def pick_continuation(user_text: str, assistant_prefix: str) -> str:
    low = (user_text + " " + assistant_prefix).lower()
    if "prime" in low:
        body = CONTINUATION_BY_TOPIC["prime"]
    elif "sqrt" in low or "square root" in low or "irrational" in low:
        body = CONTINUATION_BY_TOPIC["sqrt"]
    else:
        body = CONTINUATION_BY_TOPIC["default"]
    if not assistant_prefix:
        # Full direct answer for Fast Path
        return "Here is the direct Home Brain response on warm LAN KV." + body
    return body


class HybridHarnessHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, obj: dict):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send_json(200, {"status": "ok", "model": "inkling-2-mini-home-harness", "mode": STATE["mode"]})
        elif self.path.startswith("/v1/models"):
            self._send_json(200, {"object": "list", "data": [{"id": "inkling-2-mini-home-harness", "object": "model"}]})
        elif self.path.startswith("/v1/atlas/harness/stats"):
            with STATE_LOCK:
                self._send_json(200, {
                    "mode": STATE["mode"],
                    "probe_delay_ms": STATE["probe_delay_ms"],
                    "cont_delay_ms": STATE["cont_delay_ms"],
                    "prewarm_events": STATE["prewarm_events"][-20:],
                    "chat_events": STATE["chat_events"][-20:],
                })
        else:
            self._send_json(404, {"error": "not_found"})

    def do_POST(self):
        clen = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(clen) if clen > 0 else b"{}"
        body = json.loads(raw.decode("utf-8", "replace"))

        if self.path.startswith("/v1/atlas/harness/config"):
            with STATE_LOCK:
                if "mode" in body:
                    STATE["mode"] = str(body["mode"])
                if "probe_delay_ms" in body:
                    STATE["probe_delay_ms"] = int(body["probe_delay_ms"])
                if "cont_delay_ms" in body:
                    STATE["cont_delay_ms"] = int(body["cont_delay_ms"])
                if body.get("reset_stats"):
                    STATE["prewarm_events"].clear()
                    STATE["chat_events"].clear()
            print(f"[HARNESS] config updated mode={STATE['mode']} probe_delay_ms={STATE['probe_delay_ms']} cont_delay_ms={STATE['cont_delay_ms']}", flush=True)
            self._send_json(200, {"ok": True, "mode": STATE["mode"], "probe_delay_ms": STATE["probe_delay_ms"]})
            return

        if self.path.startswith("/v1/atlas/prewarm"):
            ts = time.time()
            sid = str(body.get("session_id", ""))
            partial = str(body.get("partial_user_text", ""))
            msgs = body.get("messages", [])
            est_toks = max(16, sum(len(str(m.get("content", "")).split()) for m in msgs) + len(partial.split()))
            evt = {"ts": ts, "client": self.client_address[0], "session_id": sid, "partial_len": len(partial), "cached_tokens": est_toks}
            with STATE_LOCK:
                STATE["prewarm_events"].append(evt)
            print(f"[PREWARM] from={self.client_address[0]} sid={sid} partial_chars={len(partial)} cached_tok={est_toks}", flush=True)
            self._send_json(200, {"ok": True, "cached_tokens": est_toks})
            return

        if self.path.startswith("/v1/chat/completions"):
            t0 = time.monotonic()
            msgs = body.get("messages", [])
            cont_final = bool(body.get("continue_final_message", False))
            prefix = str(body.get("atlas_assistant_prefix", "") or "")
            if not prefix and cont_final and msgs and msgs[-1].get("role") == "assistant":
                prefix = str(msgs[-1].get("content", "") or "")
            user_msgs = [str(m.get("content", "")) for m in msgs if m.get("role") == "user"]
            last_user = user_msgs[-1] if user_msgs else ""
            sid = str(body.get("atlas_session_id", ""))

            with STATE_LOCK:
                mode = STATE["mode"]
                delay_ms = STATE["cont_delay_ms"] if prefix else (40 if mode == "fast" else STATE["probe_delay_ms"])
                tok_s = STATE["decode_tok_s"]

            prefix_sha = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16] if prefix else ""
            print(
                f"[CHAT_REQ] from={self.client_address[0]} sid={sid} mode={mode} "
                f"continue_final={cont_final} prefix_chars={len(prefix)} prefix_sha256={prefix_sha} "
                f"delay_ms={delay_ms} prefix={prefix!r}",
                flush=True,
            )

            # Simulate prefill/thinking delay while actively polling for client socket disconnect (EOF)
            self.connection.setblocking(False)
            aborted_during_wait = False
            sleep_end = time.monotonic() + (delay_ms / 1000.0)
            while time.monotonic() < sleep_end:
                try:
                    peek = self.connection.recv(1, 2)  # MSG_PEEK = 2
                    if peek == b"":
                        aborted_during_wait = True
                        break
                except BlockingIOError:
                    pass
                except OSError:
                    aborted_during_wait = True
                    break
                time.sleep(min(0.01, max(0.0, sleep_end - time.monotonic())))
            self.connection.setblocking(True)

            if aborted_during_wait:
                abort_ms = (time.monotonic() - t0) * 1000.0
                rec = {
                    "ts": time.time(),
                    "client": self.client_address[0],
                    "session_id": sid,
                    "continue_final_message": cont_final,
                    "prefix_chars": len(prefix),
                    "abort_observed_ms": round(abort_ms, 1),
                    "aborted": True,
                }
                with STATE_LOCK:
                    STATE["chat_events"].append(rec)
                print(f"[CHAT_ABORTED] from={self.client_address[0]} observed_at_ms={abort_ms:.1f} (during prefill wait)", flush=True)
                return

            text = pick_continuation(last_user, prefix).strip()
            words = [w for w in text.split(" ") if w]
            chunks = [(("" if i == 0 else " ") + w) for i, w in enumerate(words)]
            inter_tok_s = 1.0 / max(tok_s, 1.0)

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for idx, ch in enumerate(chunks):
                    if not ch:
                        continue
                    evt = {
                        "id": f"chatcmpl-hybrid-{int(t0*1000)}",
                        "object": "chat.completion.chunk",
                        "model": "inkling-2-mini-home-harness",
                        "choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if idx + 1 < len(chunks):
                        time.sleep(inter_tok_s)
                done_evt = {
                    "id": f"chatcmpl-hybrid-{int(t0*1000)}",
                    "object": "chat.completion.chunk",
                    "model": "inkling-2-mini-home-harness",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 96 + len(prefix.split()),
                        "completion_tokens": len(chunks),
                        "prompt_tokens_details": {"cached_tokens": 96},
                    },
                }
                self.wfile.write(f"data: {json.dumps(done_evt)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                dt_ms = (time.monotonic() - t0) * 1000.0
                rec = {
                    "ts": time.time(),
                    "client": self.client_address[0],
                    "session_id": sid,
                    "continue_final_message": cont_final,
                    "prefix_chars": len(prefix),
                    "prefix": prefix,
                    "completion_tokens": len(chunks),
                    "delay_ms": delay_ms,
                    "total_ms": round(dt_ms, 1),
                    "aborted": False,
                }
                with STATE_LOCK:
                    STATE["chat_events"].append(rec)
                print(f"[CHAT_DONE] from={self.client_address[0]} prefix_chars={len(prefix)} tok={len(chunks)} total_ms={dt_ms:.1f}", flush=True)
            except (BrokenPipeError, ConnectionResetError):
                rec = {
                    "ts": time.time(),
                    "client": self.client_address[0],
                    "session_id": sid,
                    "continue_final_message": cont_final,
                    "prefix_chars": len(prefix),
                    "aborted": True,
                }
                with STATE_LOCK:
                    STATE["chat_events"].append(rec)
                print(f"[CHAT_ABORTED] from={self.client_address[0]} (probe canceled cleanly by 180ms race)", flush=True)
            return

        self._send_json(404, {"error": "not_found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.86.28")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--mode", choices=["fast", "deep"], default="deep")
    ap.add_argument("--delay-ms", type=int, default=1500)
    ap.add_argument("--cont-delay-ms", type=int, default=22)
    args = ap.parse_args()
    STATE["mode"] = args.mode
    STATE["probe_delay_ms"] = args.delay_ms
    STATE["cont_delay_ms"] = args.cont_delay_ms
    srv = ThreadingHTTPServer((args.host, args.port), HybridHarnessHandler)
    print(f"Hybrid Home Brain Harness listening on http://{args.host}:{args.port} mode={args.mode} probe_delay_ms={args.delay_ms} cont_delay_ms={args.cont_delay_ms}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
