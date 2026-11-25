#!/usr/bin/env python3
"""Unit tests for scripts/compare_g1_reports.py exact-gate invariants."""

import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import compare_g1_reports as cmp_mod  # noqa: E402


def _make_report_and_logits(
    n_steps: int = 4,
    n_vocab: int = 16,
    *,
    prompt_tokens: list[int] | None = None,
    forced_history: bool = False,
    forced_input_tokens: list[int] | None = None,
    base_offset: float = 0.0,
) -> tuple[dict, bytes]:
    if prompt_tokens is None:
        prompt_tokens = [10, 20, 30]
    gen_toks: list[int] = []
    top5_rows: list[list[dict]] = []
    raw_floats: list[float] = []
    for s in range(n_steps):
        row = [-1.0 + 0.01 * i + base_offset for i in range(n_vocab)]
        winner = (s * 3 + 2) % n_vocab
        row[winner] = 12.0 + s + base_offset
        gen_toks.append(winner)
        pairs = sorted(
            [(idx, val) for idx, val in enumerate(row)],
            key=lambda x: (-x[1], x[0]),
        )[:5]
        top5_rows.append([{"id": idx, "logit": val} for idx, val in pairs])
        raw_floats.extend(row)

    blob = struct.pack(f"<{len(raw_floats)}f", *raw_floats) if raw_floats else b""
    rep = {
        "passed": True,
        "forced_history": forced_history,
        "prompt_id": "p0_factual",
        "chat_template_id": "raw",
        "pack_sha256": "a" * 64,
        "config": {"n_predict": n_steps},
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_toks,
        "step_top5_logits": top5_rows,
        "memory": {
            "model_ram_bytes": 1000,
            "model_vulkan_bytes": 0,
            "moe_cache_bytes": 0,
            "n_mul_mat_id_vk": 0,
            "n_mul_mat_id_cpu": 96,
        },
    }
    if forced_input_tokens is not None:
        rep["forced_input_tokens"] = forced_input_tokens
    return rep, blob


class CompareG1ReportsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_pair(
        self,
        ref_rep: dict,
        cand_rep: dict,
        ref_bin: bytes | None = None,
        cand_bin: bytes | None = None,
    ) -> tuple[Path, Path, Path | None, Path | None]:
        rp = self.td / "ref.json"
        cp = self.td / "cand.json"
        rp.write_text(json.dumps(ref_rep), encoding="utf-8")
        cp.write_text(json.dumps(cand_rep), encoding="utf-8")
        rbp = cbp = None
        if ref_bin is not None:
            rbp = self.td / "ref.bin"
            rbp.write_bytes(ref_bin)
        if cand_bin is not None:
            cbp = self.td / "cand.bin"
            cbp.write_bytes(cand_bin)
        return rp, cp, rbp, cbp

    def test_valid_full_vocab_exact_pass(self) -> None:
        ref, rbin = _make_report_and_logits(n_steps=4, n_vocab=16)
        cand, cbin = _make_report_and_logits(n_steps=4, n_vocab=16)
        rp, cp, rbp, cbp = self._write_pair(ref, cand, rbin, cbin)

        out = cmp_mod.compare_reports(
            rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp, expected_steps=4, expected_vocab=16
        )
        self.assertTrue(out["exact_gate_passed"])
        self.assertTrue(out["parity_ok"])
        self.assertEqual(out["comparison_mode"], "full_vocab_exact")
        self.assertTrue(out["fed_history_match"])
        self.assertTrue(out["prompt_tokens_exact_match"])
        self.assertEqual(out["full_vocab"]["n_vocab"], 16)
        self.assertEqual(len(out["full_vocab"]["ref_logits_sha256"]), 64)
        self.assertTrue(out["full_vocab"]["argmax_verified"])
        self.assertEqual(out["max_abs_logit_diff"], 0.0)

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/compare_g1_reports.py"),
                str(rp),
                str(cp),
                "--ref-logits-bin",
                str(rbp),
                "--cand-logits-bin",
                str(cbp),
                "--expected-steps",
                "4",
                "--expected-vocab",
                "16",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_zero_steps_fails_exact_gate(self) -> None:
        ref, rbin = _make_report_and_logits(n_steps=0, n_vocab=16)
        cand, cbin = _make_report_and_logits(n_steps=0, n_vocab=16)
        rp, cp, rbp, cbp = self._write_pair(ref, cand, rbin, cbin)

        out = cmp_mod.compare_reports(rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp, expected_vocab=16)
        self.assertFalse(out["exact_gate_passed"])
        self.assertFalse(out["tokens_exact_match"])
        self.assertFalse(out["fed_history_match"])

    def test_one_column_dump_rejected(self) -> None:
        ref, _ = _make_report_and_logits(n_steps=4, n_vocab=16)
        cand, _ = _make_report_and_logits(n_steps=4, n_vocab=16)
        one_col = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        rp, cp, rbp, cbp = self._write_pair(ref, cand, one_col, one_col)

        out_default = cmp_mod.compare_reports(rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp)
        self.assertFalse(out_default["exact_gate_passed"])

        out_explicit = cmp_mod.compare_reports(
            rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp, expected_vocab=1
        )
        self.assertFalse(out_explicit["exact_gate_passed"])

    def test_changed_forced_input_tokens_rejected(self) -> None:
        ref, rbin = _make_report_and_logits(n_steps=4, n_vocab=16)
        bad_forced = list(ref["generated_tokens"][:3])
        bad_forced[1] ^= 1
        cand, cbin = _make_report_and_logits(
            n_steps=4, n_vocab=16, forced_history=True, forced_input_tokens=bad_forced
        )
        rp, cp, rbp, cbp = self._write_pair(ref, cand, rbin, cbin)

        out = cmp_mod.compare_reports(
            rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp, expected_steps=4, expected_vocab=16
        )
        self.assertFalse(out["exact_gate_passed"])
        self.assertFalse(out["fed_history_match"])

    def test_changed_prompt_tokens_under_forced_history_rejected(self) -> None:
        ref, rbin = _make_report_and_logits(n_steps=4, n_vocab=16, prompt_tokens=[1, 2, 3])
        cand, cbin = _make_report_and_logits(
            n_steps=4,
            n_vocab=16,
            prompt_tokens=[1, 999, 3],
            forced_history=True,
            forced_input_tokens=ref["generated_tokens"][:3],
        )
        rp, cp, rbp, cbp = self._write_pair(ref, cand, rbin, cbin)

        out = cmp_mod.compare_reports(
            rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp, expected_steps=4, expected_vocab=16
        )
        self.assertFalse(out["exact_gate_passed"])
        self.assertFalse(out["prompt_tokens_exact_match"])

    def test_nonfinite_logits_rejected(self) -> None:
        ref, rbin = _make_report_and_logits(n_steps=4, n_vocab=16)
        cand, _ = _make_report_and_logits(n_steps=4, n_vocab=16)
        vals = list(struct.unpack("<64f", rbin))
        vals[19] = math.nan
        bad_nan = struct.pack("<64f", *vals)
        rp, cp, rbp, cbp = self._write_pair(ref, cand, rbin, bad_nan)
        out_nan = cmp_mod.compare_reports(
            rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp, expected_vocab=16
        )
        self.assertFalse(out_nan["exact_gate_passed"])

        vals[19] = math.inf
        bad_inf = struct.pack("<64f", *vals)
        cbp.write_bytes(bad_inf)
        out_inf = cmp_mod.compare_reports(
            rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp, expected_vocab=16
        )
        self.assertFalse(out_inf["exact_gate_passed"])

    def test_summary_only_cannot_pass_exact_gate(self) -> None:
        ref, _ = _make_report_and_logits(n_steps=4, n_vocab=16)
        cand, _ = _make_report_and_logits(n_steps=4, n_vocab=16)
        rp, cp, _, _ = self._write_pair(ref, cand)

        out = cmp_mod.compare_reports(rp, cp, expected_steps=4, expected_vocab=16)
        self.assertEqual(out["comparison_mode"], "top5_summary_only")
        self.assertTrue(out["summary_only_passed"])
        self.assertFalse(out["exact_gate_passed"])
        self.assertFalse(out["parity_ok"])

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/compare_g1_reports.py"),
                str(rp),
                str(cp),
                "--expected-steps",
                "4",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)

    def test_partial_dump_args_rejected(self) -> None:
        ref, rbin = _make_report_and_logits(n_steps=4, n_vocab=16)
        cand, _ = _make_report_and_logits(n_steps=4, n_vocab=16)
        rp, cp, rbp, _ = self._write_pair(ref, cand, rbin, None)

        out = cmp_mod.compare_reports(rp, cp, ref_logits_bin=rbp, expected_vocab=16)
        self.assertEqual(out["comparison_mode"], "invalid_partial_dumps")
        self.assertFalse(out["exact_gate_passed"])

    def test_truncated_bin_rejected(self) -> None:
        ref, rbin = _make_report_and_logits(n_steps=4, n_vocab=16)
        cand, cbin = _make_report_and_logits(n_steps=4, n_vocab=16)
        rp, cp, rbp, cbp = self._write_pair(ref, cand, rbin, cbin[:-4])

        out = cmp_mod.compare_reports(
            rp, cp, ref_logits_bin=rbp, cand_logits_bin=cbp, expected_vocab=16
        )
        self.assertFalse(out["exact_gate_passed"])

    def test_committed_reports_sanity(self) -> None:
        desk_res = ROOT / "reports/g1_desktop_resident_4k_f16.json"
        desk_str = ROOT / "reports/g1_desktop_streamed_4k_f16.json"
        gal_forced = ROOT / "reports/g1_galaxy_vulkan_text_forced_4k_f16_SM-S928U1.json"

        sum_desk = cmp_mod.compare_reports(desk_res, desk_str, expected_steps=32)
        self.assertEqual(sum_desk["comparison_mode"], "top5_summary_only")
        self.assertTrue(sum_desk["summary_only_passed"])
        self.assertFalse(sum_desk["exact_gate_passed"])
        self.assertTrue(sum_desk["fed_history_match"])

        sum_forced = cmp_mod.compare_reports(desk_str, gal_forced, expected_steps=32)
        self.assertEqual(sum_forced["comparison_mode"], "top5_summary_only")
        self.assertTrue(sum_forced["fed_history_match"])
        self.assertTrue(sum_forced["prompt_tokens_exact_match"])
        self.assertFalse(sum_forced["exact_gate_passed"])


if __name__ == "__main__":
    unittest.main()
