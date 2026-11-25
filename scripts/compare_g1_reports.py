#!/usr/bin/env python3
"""Compare two Track 1 G1 JSON benchmark reports and optional full-vocab logit dumps."""

import argparse
import json
import math
import struct
import sys
from pathlib import Path


def load_logits_bin(path: Path, n_steps: int) -> tuple[int, list[list[float]]]:
    data = path.read_bytes()
    total_floats = len(data) // 4
    if n_steps <= 0 or total_floats == 0 or (total_floats % n_steps) != 0:
        raise ValueError(
            f"Logits dump {path} size {len(data)} B not divisible by {n_steps} steps"
        )
    n_vocab = total_floats // n_steps
    rows = []
    for s in range(n_steps):
        off = s * n_vocab * 4
        rows.append(list(struct.unpack_from(f"<{n_vocab}f", data, off)))
    return n_vocab, rows


def log_softmax(vals: list[float]) -> list[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    lse = m + math.log(sum(exps))
    return [v - lse for v in vals]


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify B=1 Track 1 G1 greedy & identical-history logit parity")
    ap.add_argument("reference", type=Path, help="Reference JSON report (e.g. desktop resident)")
    ap.add_argument("candidate", type=Path, help="Candidate JSON report (e.g. streamed or forced-history)")
    ap.add_argument("--ref-logits-bin", type=Path, default=None, help="Optional reference float32 logits bin")
    ap.add_argument("--cand-logits-bin", type=Path, default=None, help="Optional candidate float32 logits bin")
    ap.add_argument(
        "--max-logit-diff",
        type=float,
        default=1e-5,
        help="Maximum allowed abs diff across logits for exact gate",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))

    errors: list[str] = []
    if not ref.get("passed"):
        errors.append(f"Reference did not pass: {ref.get('error')}")
    if not cand.get("passed"):
        errors.append(f"Candidate did not pass: {cand.get('error')}")

    if ref.get("pack_sha256") != cand.get("pack_sha256"):
        errors.append(
            f"Pack SHA-256 mismatch: ref={ref.get('pack_sha256')} vs cand={cand.get('pack_sha256')}"
        )

    is_forced = bool(cand.get("forced_history", False))
    if not is_forced and ref.get("prompt_tokens") != cand.get("prompt_tokens"):
        errors.append("Prompt tokenization mismatch between reference and candidate")
    elif ref.get("prompt_tokens") != cand.get("prompt_tokens"):
        # Vision chunk placeholder representations should still match length when paired identically.
        if len(ref.get("prompt_tokens", [])) != len(cand.get("prompt_tokens", [])):
            errors.append("Prompt token length mismatch between reference and candidate")

    ref_toks = ref.get("generated_tokens", [])
    cand_toks = cand.get("generated_tokens", [])
    cmp_steps = min(len(ref_toks), len(cand_toks))
    if len(cand_toks) < len(ref_toks) and len(ref_toks) != len(cand_toks):
        # Allow comparing 16 steps of a 32-step reference cleanly.
        pass

    top1_matches = sum(1 for a, b in zip(ref_toks[:cmp_steps], cand_toks[:cmp_steps]) if a == b)
    first_tok_div = next(
        (i for i, (a, b) in enumerate(zip(ref_toks[:cmp_steps], cand_toks[:cmp_steps])) if a != b),
        None,
    )
    if first_tok_div is not None:
        errors.append(
            f"Generated token mismatch at step {first_tok_div}: "
            f"ref={ref_toks[first_tok_div]} vs cand={cand_toks[first_tok_div]}"
        )

    max_top5_diff = 0.0
    top5_overlaps = []
    for step_idx, (r_row, c_row) in enumerate(
        zip(ref.get("step_top5_logits", [])[:cmp_steps], cand.get("step_top5_logits", [])[:cmp_steps])
    ):
        r_map = {e["id"]: e["logit"] for e in r_row}
        c_map = {e["id"]: e["logit"] for e in c_row}
        common = set(r_map.keys()) & set(c_map.keys())
        top5_overlaps.append(len(common))
        for tid in common:
            d = abs(r_map[tid] - c_map[tid])
            if d > max_top5_diff:
                max_top5_diff = d
        if step_idx == 0 and r_row and c_row and r_row[0]["id"] != c_row[0]["id"]:
            errors.append(f"Step 0 top-1 logit token mismatch: {r_row[0]} vs {c_row[0]}")

    full_vocab_stats = None
    first_tol_exceeded_step = None
    overall_max_diff = max_top5_diff

    if args.ref_logits_bin is not None and args.cand_logits_bin is not None:
        n_vocab_r, r_full = load_logits_bin(args.ref_logits_bin, len(ref_toks))
        n_vocab_c, c_full = load_logits_bin(args.cand_logits_bin, len(cand_toks))
        if n_vocab_r != n_vocab_c:
            errors.append(f"Vocab width mismatch in logits bin: {n_vocab_r} vs {n_vocab_c}")
        else:
            step_metrics = []
            max_full_diff = 0.0
            max_kl = 0.0
            for s in range(cmp_steps):
                rv = r_full[s]
                cv = c_full[s]
                diffs = [abs(a - b) for a, b in zip(rv, cv)]
                step_max = max(diffs)
                step_mean = sum(diffs) / len(diffs)
                step_rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
                lpr = log_softmax(rv)
                lpc = log_softmax(cv)
                kl = sum(math.exp(a) * (a - b) for a, b in zip(lpr, lpc))
                if step_max > max_full_diff:
                    max_full_diff = step_max
                if kl > max_kl:
                    max_kl = kl
                if first_tol_exceeded_step is None and step_max > args.max_logit_diff:
                    first_tol_exceeded_step = s
                step_metrics.append(
                    {
                        "step": s,
                        "ref_top1": ref_toks[s],
                        "cand_top1": cand_toks[s],
                        "top1_match": ref_toks[s] == cand_toks[s],
                        "max_abs_diff": step_max,
                        "mean_abs_diff": step_mean,
                        "rmse": step_rmse,
                        "kl_ref_to_cand": kl,
                    }
                )
            overall_max_diff = max_full_diff
            full_vocab_stats = {
                "n_vocab": n_vocab_r,
                "steps_compared": cmp_steps,
                "max_abs_logit_diff": max_full_diff,
                "max_kl_ref_to_cand": max_kl,
                "first_tol_exceeded_step": first_tol_exceeded_step,
                "per_step": step_metrics,
            }

    if overall_max_diff > args.max_logit_diff:
        errors.append(
            f"Max logit diff {overall_max_diff:.6e} exceeded tolerance {args.max_logit_diff:.6e}"
        )

    summary = {
        "prompt_id": cand.get("prompt_id"),
        "forced_history": is_forced,
        "exact_gate_passed": len(errors) == 0,
        "parity_ok": len(errors) == 0,
        "tolerance": args.max_logit_diff,
        "pack_sha256_match": ref.get("pack_sha256") == cand.get("pack_sha256"),
        "steps_compared": cmp_steps,
        "top1_match_count": top1_matches,
        "tokens_exact_match": ref_toks[:cmp_steps] == cand_toks[:cmp_steps],
        "first_token_divergence_step": first_tok_div,
        "min_top5_overlap": min(top5_overlaps) if top5_overlaps else None,
        "max_top5_logit_diff": max_top5_diff,
        "max_abs_logit_diff": overall_max_diff,
        "first_tol_exceeded_step": first_tol_exceeded_step,
        "full_vocab": full_vocab_stats,
        "ref_ram_bytes": ref.get("memory", {}).get("model_ram_bytes"),
        "cand_ram_bytes": cand.get("memory", {}).get("model_ram_bytes"),
        "cand_vk_bytes": cand.get("memory", {}).get("model_vulkan_bytes"),
        "cand_moe_cache_bytes": cand.get("memory", {}).get("moe_cache_bytes"),
        "cand_vk_mmqid": cand.get("memory", {}).get("n_mul_mat_id_vk"),
        "cand_cpu_mmqid": cand.get("memory", {}).get("n_mul_mat_id_cpu"),
        "errors": errors,
    }
    text = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
