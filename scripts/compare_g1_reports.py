#!/usr/bin/env python3
"""Compare two Track 1 G1 JSON benchmark reports and optional full-vocab logit dumps."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any


DEFAULT_EXPECTED_VOCAB = 200058


def argmax_index(vals: list[float]) -> int:
    """Match C++ argmax_token strict `>` tie-break."""
    best_i = 0
    best_v = vals[0]
    for i in range(1, len(vals)):
        if vals[i] > best_v:
            best_v = vals[i]
            best_i = i
    return best_i


def load_logits_bin(
    path: Path, n_steps: int, expected_vocab: int
) -> tuple[int, str, list[list[float]]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if n_steps <= 0:
        raise ValueError(f"Logits dump {path} cannot be validated for n_steps={n_steps}")
    if expected_vocab < 2:
        raise ValueError(
            f"Logits dump {path} rejected trivial expected_vocab={expected_vocab} (< 2)"
        )
    if (len(data) % 4) != 0:
        raise ValueError(
            f"Logits dump {path} byte size {len(data)} is not a multiple of sizeof(float)"
        )
    expected_bytes = n_steps * expected_vocab * 4
    if len(data) != expected_bytes:
        raise ValueError(
            f"Logits dump {path} size {len(data)} B != expected {expected_bytes} B "
            f"(n_steps={n_steps}, expected_vocab={expected_vocab})"
        )
    rows: list[list[float]] = []
    for s in range(n_steps):
        off = s * expected_vocab * 4
        row = list(struct.unpack_from(f"<{expected_vocab}f", data, off))
        for idx, v in enumerate(row):
            if not math.isfinite(v):
                raise ValueError(
                    f"Non-finite logit value ({v}) in {path} at step {s}, vocab index {idx}"
                )
        rows.append(row)
    return expected_vocab, digest, rows


def log_softmax(vals: list[float]) -> list[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    lse = m + math.log(sum(exps))
    return [v - lse for v in vals]


def _is_int_list(vals: Any) -> bool:
    return isinstance(vals, list) and all(
        isinstance(v, int) and not isinstance(v, bool) for v in vals
    )


def compare_reports(
    ref_path: Path,
    cand_path: Path,
    ref_logits_bin: Path | None = None,
    cand_logits_bin: Path | None = None,
    max_logit_diff: float = 1e-5,
    expected_steps: int | None = None,
    expected_vocab: int = DEFAULT_EXPECTED_VOCAB,
) -> dict[str, Any]:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    summary_errors: list[str] = []

    def add_both(msg: str) -> None:
        errors.append(msg)
        summary_errors.append(msg)

    if not math.isfinite(max_logit_diff) or max_logit_diff < 0.0:
        add_both(f"Invalid max_logit_diff tolerance: {max_logit_diff}")
    if expected_vocab < 2:
        add_both(f"Invalid expected_vocab={expected_vocab}: must be >= 2")
    if expected_steps is not None and expected_steps <= 0:
        add_both(f"Invalid expected_steps={expected_steps}: must be > 0")

    if not ref.get("passed"):
        add_both(f"Reference did not pass: {ref.get('error')}")
    if not cand.get("passed"):
        add_both(f"Candidate did not pass: {cand.get('error')}")

    ref_sha = ref.get("pack_sha256")
    cand_sha = cand.get("pack_sha256")
    pack_sha_match = (
        isinstance(ref_sha, str) and bool(ref_sha) and ref_sha == cand_sha
    )
    if not isinstance(ref_sha, str) or not ref_sha or not isinstance(cand_sha, str) or not cand_sha:
        add_both(f"Missing pack_sha256: ref={ref_sha!r} vs cand={cand_sha!r}")
    elif ref_sha != cand_sha:
        add_both(f"Pack SHA-256 mismatch: ref={ref_sha} vs cand={cand_sha}")

    if ref.get("prompt_id") and cand.get("prompt_id") and ref.get("prompt_id") != cand.get("prompt_id"):
        add_both(f"prompt_id mismatch: ref={ref.get('prompt_id')} vs cand={cand.get('prompt_id')}")
    if (
        ref.get("chat_template_id")
        and cand.get("chat_template_id")
        and ref.get("chat_template_id") != cand.get("chat_template_id")
    ):
        add_both(
            f"chat_template_id mismatch: ref={ref.get('chat_template_id')} "
            f"vs cand={cand.get('chat_template_id')}"
        )

    if bool(ref.get("forced_history", False)):
        add_both("Reference report cannot itself use forced_history=true")

    is_forced = bool(cand.get("forced_history", False))
    ref_prompt = ref.get("prompt_tokens")
    cand_prompt = cand.get("prompt_tokens")
    prompt_tokens_exact_match = (
        _is_int_list(ref_prompt) and len(ref_prompt) > 0 and ref_prompt == cand_prompt
    )
    if not _is_int_list(ref_prompt) or len(ref_prompt) == 0:
        add_both("Reference prompt_tokens missing or empty")
    elif not _is_int_list(cand_prompt) or len(cand_prompt) == 0:
        add_both("Candidate prompt_tokens missing or empty")
    elif ref_prompt != cand_prompt:
        add_both("Prompt tokenization mismatch between reference and candidate")

    ref_toks = ref.get("generated_tokens")
    cand_toks = cand.get("generated_tokens")
    if not _is_int_list(ref_toks):
        ref_toks = []
        add_both("Reference generated_tokens invalid")
    if not _is_int_list(cand_toks):
        cand_toks = []
        add_both("Candidate generated_tokens invalid")

    if len(ref_toks) == 0 or len(cand_toks) == 0:
        add_both(
            f"No steps to compare (ref_steps={len(ref_toks)}, cand_steps={len(cand_toks)})"
        )
    elif len(ref_toks) != len(cand_toks):
        add_both(
            f"Generated step count mismatch: ref={len(ref_toks)} vs cand={len(cand_toks)}"
        )

    cmp_steps = min(len(ref_toks), len(cand_toks))
    ref_cfg_pred = ref.get("config", {}).get("n_predict")
    cand_cfg_pred = cand.get("config", {}).get("n_predict")
    if ref_cfg_pred is not None and len(ref_toks) != ref_cfg_pred:
        add_both(f"Reference generated_tokens len {len(ref_toks)} != config.n_predict {ref_cfg_pred}")
    if cand_cfg_pred is not None and len(cand_toks) != cand_cfg_pred:
        add_both(f"Candidate generated_tokens len {len(cand_toks)} != config.n_predict {cand_cfg_pred}")
    if expected_steps is not None:
        if len(ref_toks) != expected_steps or len(cand_toks) != expected_steps:
            add_both(
                f"Step count does not match --expected-steps {expected_steps}: "
                f"ref={len(ref_toks)}, cand={len(cand_toks)}"
            )

    expected_fed = ref_toks[: max(0, cmp_steps - 1)]
    cand_forced_inputs = cand.get("forced_input_tokens")
    fed_history_match = False
    if cmp_steps == 0:
        fed_history_match = False
    elif is_forced:
        if not _is_int_list(cand_forced_inputs):
            add_both("Candidate forced_history=true but forced_input_tokens missing or invalid")
        elif cand_forced_inputs != expected_fed:
            add_both(
                f"Forced decode input history mismatch vs reference: "
                f"len ref_fed={len(expected_fed)} vs cand_fed={len(cand_forced_inputs)}"
            )
        else:
            fed_history_match = True
    else:
        if cand_forced_inputs not in (None, []):
            add_both("Candidate forced_history=false unexpectedly contains forced_input_tokens")
        elif cand_toks[: max(0, cmp_steps - 1)] != expected_fed:
            add_both("Decode fed token history mismatch in non-forced comparison")
        else:
            fed_history_match = True

    top1_matches = sum(1 for a, b in zip(ref_toks[:cmp_steps], cand_toks[:cmp_steps]) if a == b)
    first_tok_div = next(
        (i for i, (a, b) in enumerate(zip(ref_toks[:cmp_steps], cand_toks[:cmp_steps])) if a != b),
        None,
    )
    if first_tok_div is not None:
        add_both(
            f"Generated token mismatch at step {first_tok_div}: "
            f"ref={ref_toks[first_tok_div]} vs cand={cand_toks[first_tok_div]}"
        )

    ref_top5 = ref.get("step_top5_logits") or []
    cand_top5 = cand.get("step_top5_logits") or []
    if len(ref_top5) < cmp_steps or len(cand_top5) < cmp_steps:
        add_both(
            f"step_top5_logits length short: ref={len(ref_top5)}, cand={len(cand_top5)}, expected={cmp_steps}"
        )

    max_top5_diff = 0.0
    top5_overlaps: list[int] = []
    for step_idx, (r_row, c_row) in enumerate(
        zip(ref_top5[:cmp_steps], cand_top5[:cmp_steps])
    ):
        r_map = {e["id"]: e["logit"] for e in r_row}
        c_map = {e["id"]: e["logit"] for e in c_row}
        for tid, rv in r_map.items():
            if not math.isfinite(rv):
                add_both(f"Non-finite ref top5 logit at step {step_idx} tid={tid}")
        for tid, cv in c_map.items():
            if not math.isfinite(cv):
                add_both(f"Non-finite cand top5 logit at step {step_idx} tid={tid}")
        common = set(r_map.keys()) & set(c_map.keys())
        top5_overlaps.append(len(common))
        for tid in common:
            d = abs(r_map[tid] - c_map[tid])
            if d > max_top5_diff:
                max_top5_diff = d
        if step_idx == 0 and r_row and c_row and r_row[0]["id"] != c_row[0]["id"]:
            add_both(f"Step 0 top-1 logit token mismatch: {r_row[0]} vs {c_row[0]}")

    if max_top5_diff > max_logit_diff:
        summary_errors.append(
            f"Max top-5 logit diff {max_top5_diff:.6e} exceeded tolerance {max_logit_diff:.6e}"
        )

    full_vocab_stats = None
    first_tol_exceeded_step = None
    overall_max_diff = max_top5_diff

    if (ref_logits_bin is None) != (cand_logits_bin is None):
        comparison_mode = "invalid_partial_dumps"
        errors.append(
            "Both --ref-logits-bin and --cand-logits-bin must be provided together"
        )
    elif ref_logits_bin is None and cand_logits_bin is None:
        comparison_mode = "top5_summary_only"
        errors.append(
            "Summary-only comparison without full-vocab float32 dumps cannot pass exact_gate_passed"
        )
        if max_top5_diff > max_logit_diff:
            errors.append(
                f"Max top-5 logit diff {max_top5_diff:.6e} exceeded tolerance {max_logit_diff:.6e}"
            )
    else:
        comparison_mode = "full_vocab_exact"
        assert ref_logits_bin is not None and cand_logits_bin is not None
        try:
            n_vocab_r, ref_bin_sha, r_full = load_logits_bin(
                ref_logits_bin, len(ref_toks), expected_vocab
            )
            n_vocab_c, cand_bin_sha, c_full = load_logits_bin(
                cand_logits_bin, len(cand_toks), expected_vocab
            )
        except ValueError as exc:
            errors.append(str(exc))
        else:
            for side_name, report in (("reference", ref), ("candidate", cand)):
                bcount = report.get("kv_checkpoint_v1", {}).get("boundary_logits_count", 0)
                if bcount and bcount != expected_vocab:
                    errors.append(
                        f"{side_name} boundary_logits_count={bcount} != expected_vocab={expected_vocab}"
                    )

            step_metrics = []
            max_full_diff = 0.0
            max_kl = 0.0
            argmax_ok = True
            for s in range(cmp_steps):
                rv = r_full[s]
                cv = c_full[s]
                r_argmax = argmax_index(rv)
                c_argmax = argmax_index(cv)
                if r_argmax != ref_toks[s]:
                    argmax_ok = False
                    errors.append(
                        f"Reference step {s} logits argmax {r_argmax} != generated_tokens[{s}] {ref_toks[s]}"
                    )
                if c_argmax != cand_toks[s]:
                    argmax_ok = False
                    errors.append(
                        f"Candidate step {s} logits argmax {c_argmax} != generated_tokens[{s}] {cand_toks[s]}"
                    )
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
                if first_tol_exceeded_step is None and step_max > max_logit_diff:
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
                "ref_logits_sha256": ref_bin_sha,
                "cand_logits_sha256": cand_bin_sha,
                "argmax_verified": argmax_ok,
                "max_abs_logit_diff": max_full_diff,
                "max_kl_ref_to_cand": max_kl,
                "first_tol_exceeded_step": first_tol_exceeded_step,
                "per_step": step_metrics,
            }
            if max_full_diff > max_logit_diff:
                errors.append(
                    f"Max logit diff {max_full_diff:.6e} exceeded tolerance {max_logit_diff:.6e}"
                )

    exact_gate_passed = (comparison_mode == "full_vocab_exact") and (len(errors) == 0)
    summary = {
        "prompt_id": cand.get("prompt_id"),
        "forced_history": is_forced,
        "comparison_mode": comparison_mode,
        "exact_gate_passed": exact_gate_passed,
        "summary_only_passed": (comparison_mode == "top5_summary_only") and (len(summary_errors) == 0),
        "parity_ok": exact_gate_passed,
        "tolerance": max_logit_diff,
        "expected_steps": expected_steps,
        "expected_vocab": expected_vocab,
        "pack_sha256_match": pack_sha_match,
        "prompt_tokens_exact_match": prompt_tokens_exact_match,
        "fed_history_match": fed_history_match,
        "steps_compared": cmp_steps,
        "top1_match_count": top1_matches,
        "tokens_exact_match": cmp_steps > 0 and len(ref_toks) == len(cand_toks) and ref_toks == cand_toks,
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
    return summary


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
    ap.add_argument(
        "--expected-steps",
        type=int,
        default=None,
        help="Required generated step count for both reports",
    )
    ap.add_argument(
        "--expected-vocab",
        type=int,
        default=DEFAULT_EXPECTED_VOCAB,
        help=f"Required full vocabulary width for .bin dumps (default: {DEFAULT_EXPECTED_VOCAB})",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    summary = compare_reports(
        args.reference,
        args.candidate,
        ref_logits_bin=args.ref_logits_bin,
        cand_logits_bin=args.cand_logits_bin,
        max_logit_diff=args.max_logit_diff,
        expected_steps=args.expected_steps,
        expected_vocab=args.expected_vocab,
    )
    text = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if summary["exact_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
