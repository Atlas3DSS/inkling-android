#!/usr/bin/env python3
"""Compare two Track 1 G1 JSON benchmark reports (e.g. resident vs streamed / desktop vs Galaxy)."""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify B=1 Track 1 G1 greedy & logit parity")
    ap.add_argument("reference", type=Path, help="Reference JSON report (e.g. desktop resident)")
    ap.add_argument("candidate", type=Path, help="Candidate JSON report (e.g. streamed)")
    ap.add_argument(
        "--max-logit-diff",
        type=float,
        default=1e-5,
        help="Maximum allowed abs diff across recorded top-5 logits for matching token IDs",
    )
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
    if ref.get("prompt_tokens") != cand.get("prompt_tokens"):
        errors.append("Prompt tokenization mismatch between reference and candidate")

    ref_toks = ref.get("generated_tokens", [])
    cand_toks = cand.get("generated_tokens", [])
    if ref_toks != cand_toks:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(ref_toks, cand_toks)) if a != b),
            min(len(ref_toks), len(cand_toks)),
        )
        errors.append(
            f"Generated token mismatch at index {first_diff}: "
            f"ref={ref_toks[:8]}... vs cand={cand_toks[:8]}..."
        )

    max_diff = 0.0
    for step_idx, (r_row, c_row) in enumerate(
        zip(ref.get("step_top5_logits", []), cand.get("step_top5_logits", []))
    ):
        r_map = {e["id"]: e["logit"] for e in r_row}
        c_map = {e["id"]: e["logit"] for e in c_row}
        for tid in set(r_map.keys()) & set(c_map.keys()):
            d = abs(r_map[tid] - c_map[tid])
            if d > max_diff:
                max_diff = d
        if step_idx == 0 and r_row and c_row and r_row[0]["id"] != c_row[0]["id"]:
            errors.append(f"Step 0 top-1 logit token mismatch: {r_row[0]} vs {c_row[0]}")

    if max_diff > args.max_logit_diff:
        errors.append(
            f"Max top-5 logit diff {max_diff:.6e} exceeded tolerance {args.max_logit_diff:.6e}"
        )

    summary = {
        "parity_ok": len(errors) == 0,
        "pack_sha256_match": ref.get("pack_sha256") == cand.get("pack_sha256"),
        "token_count": len(cand_toks),
        "tokens_exact_match": ref_toks == cand_toks,
        "max_top5_logit_diff": max_diff,
        "ref_ram_bytes": ref.get("memory", {}).get("model_ram_bytes"),
        "cand_ram_bytes": cand.get("memory", {}).get("model_ram_bytes"),
        "cand_vk_bytes": cand.get("memory", {}).get("model_vulkan_bytes"),
        "cand_moe_cache_bytes": cand.get("memory", {}).get("moe_cache_bytes"),
        "cand_vk_mmqid": cand.get("memory", {}).get("n_mul_mat_id_vk"),
        "cand_cpu_mmqid": cand.get("memory", {}).get("n_mul_mat_id_cpu"),
        "errors": errors,
    }
    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
