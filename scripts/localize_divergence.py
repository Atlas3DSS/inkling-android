#!/usr/bin/env python3
"""Compare two Track 1 G1 node-trace JSONL dumps to localize the first diverging op/node."""

import argparse
import json
import math
import re
from pathlib import Path


def load_trace(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            s = re.sub(r"(?<=[:\[,])-?inf\b", "null", s)
            s = re.sub(r"(?<=[:\[,])nan\b", "null", s)
            rows.append(json.loads(s))
    return rows


def compute_node_diff(r: dict, c: dict) -> dict:
    r_vals = r.get("first8", [])
    c_vals = c.get("first8", [])
    pairs = [(a, b) for a, b in zip(r_vals, c_vals) if a is not None and b is not None]
    max_head_abs = max((abs(a - b) for a, b in pairs), default=0.0)
    head_l2_diff = math.sqrt(sum((a - b) ** 2 for a, b in pairs))
    head_l2_ref = math.sqrt(sum(a ** 2 for a, _ in pairs))
    head_rel = head_l2_diff / max(head_l2_ref, 1e-12) if pairs else 0.0

    r_l2 = r.get("l2_norm")
    c_l2 = c.get("l2_norm")
    if r_l2 is not None and c_l2 is not None:
        l2_rel = abs(r_l2 - c_l2) / max(abs(r_l2), 1e-12)
    else:
        l2_rel = 0.0
    rel = max(head_rel, l2_rel)

    return {
        "ref_idx": r.get("idx"),
        "cand_idx": c.get("idx"),
        "name": c.get("name"),
        "op": c.get("op"),
        "src0_name": c.get("src0_name"),
        "src0_type": c.get("src0_type"),
        "src1_type": c.get("src1_type"),
        "n_elem": c.get("n_elem"),
        "ref_backend": r.get("backend"),
        "cand_backend": c.get("backend"),
        "ref_l2": r_l2,
        "cand_l2": c_l2,
        "head_max_abs_diff": max_head_abs,
        "rel_diff": rel,
        "ref_first8": r_vals,
        "cand_first8": c_vals,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Localize first diverging F32 graph node between two traces")
    ap.add_argument("reference", type=Path, help="Reference node trace JSONL (e.g. CPU repack=0)")
    ap.add_argument("candidate", type=Path, help="Candidate node trace JSONL (e.g. Galaxy Vulkan)")
    ap.add_argument("--rel-tol", type=float, default=1e-4, help="Relative L2 threshold to flag divergence")
    ap.add_argument("--abs-tol", type=float, default=1e-4, help="Max abs first8 threshold to flag divergence")
    ap.add_argument("--max-report", type=int, default=20, help="Maximum diverging named nodes to print")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    ref = load_trace(args.reference)
    cand = load_trace(args.candidate)

    by_name_ref: dict[str, list[dict]] = {}
    for row in ref:
        by_name_ref.setdefault(row.get("name", ""), []).append(row)

    occ_cand: dict[str, int] = {}
    divergences = []
    first_divergent = None
    first_layer_out_diff = None
    layer_checkpoints = []
    compared_named = 0
    matched_final_pair = None

    for c in cand:
        nm = c.get("name", "")
        idx = occ_cand.get(nm, 0)
        occ_cand[nm] = idx + 1
        if nm.startswith("node_"):
            continue
        ref_list = by_name_ref.get(nm, [])
        if idx >= len(ref_list):
            continue
        r = ref_list[idx]
        compared_named += 1
        entry = compute_node_diff(r, c)
        if nm in ("result_norm", "result_output"):
            matched_final_pair = entry

        if nm.startswith(("l_out-", "result_norm", "result_output")):
            layer_checkpoints.append(
                {
                    "name": nm,
                    "ref_l2": entry["ref_l2"],
                    "cand_l2": entry["cand_l2"],
                    "rel_diff": entry["rel_diff"],
                    "head_max_abs_diff": entry["head_max_abs_diff"],
                }
            )
            if first_layer_out_diff is None and (
                entry["rel_diff"] > args.rel_tol or entry["head_max_abs_diff"] > args.abs_tol
            ):
                first_layer_out_diff = entry

        if entry["rel_diff"] > args.rel_tol or entry["head_max_abs_diff"] > args.abs_tol:
            if first_divergent is None:
                first_divergent = entry
            if len(divergences) < args.max_report:
                divergences.append(entry)

    summary = {
        "ref_nodes": len(ref),
        "cand_nodes": len(cand),
        "compared_named_nodes": compared_named,
        "rel_tol": args.rel_tol,
        "abs_tol": args.abs_tol,
        "first_divergent_named_node": first_divergent,
        "first_divergent_layer_out": first_layer_out_diff,
        "divergences_head": divergences,
        "layer_out_progression": layer_checkpoints,
        "final_result_output": matched_final_pair,
    }
    text = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
