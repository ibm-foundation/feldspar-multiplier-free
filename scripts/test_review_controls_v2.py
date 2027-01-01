#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Local Zero-GPU / Zero-Modal Unit Test & Dry-Run Verification Suite for WS-7.

Tests:
  1. Python syntax compilation (`py_compile`) of all WS-7 scripts.
  2. Exact Wilson 95% CI parity with `paper/scripts/td_style.py::wilson`.
  3. Deterministic bootstrap CI, paired bootstrap delta CI, and exact McNemar p-value.
  4. Strict calibration-contamination guard (positive & negative cases + prompt hash collisions).
  5. Bit-exact Oct1.5 (`k_bits=102`, `k_bits=103`) pair & superblock packing/unpacking roundtrip
     and FNV-1a 64-bit digest verification matching `crates/twindragon-runtime/src/main.rs`.
  6. End-to-end CLI `--dry-run` across `--control 1|2|3|4|all` + `aggregate_review_controls_v2.py`
     merge + strict schema validation + `paper/scripts/gen_trilogy_figures.py` compatibility.
  7. Negative schema validation tests (missing storage / KL / FNV-64 / contaminated calibration).

Usage:
  python3 scripts/test_review_controls_v2.py
"""

from __future__ import annotations

import json
import math
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
PAPER_SCRIPTS_DIR = REPO_ROOT / "paper" / "scripts"

for p in (str(SCRIPTS_DIR), str(PAPER_SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import aggregate_review_controls_v2 as agg
import modal_review_controls_v2 as mrc2
import td_style


class TestWS7ReviewControlsV2(unittest.TestCase):
    def test_01_py_compile_scripts(self) -> None:
        targets = [
            SCRIPTS_DIR / "aggregate_review_controls_v2.py",
            SCRIPTS_DIR / "modal_review_controls_v2.py",
            SCRIPTS_DIR / "test_review_controls_v2.py",
            SCRIPTS_DIR / "modal_review_controls.py",
            SCRIPTS_DIR / "modal_oct15_30b_kl_h200.py",
        ]
        for t in targets:
            self.assertTrue(t.exists(), f"Missing script {t}")
            py_compile.compile(str(t), doraise=True)

    def test_02_wilson_ci_parity_with_td_style(self) -> None:
        cases = [
            (0.0, 164),
            (50.0, 164),
            (85.37, 164),
            (75.13, 378),
            (85.6, 500),
            (54.04, 198),
            (2.8, 500),
            (99.07, 108),
            (100.0, 108),
        ]
        for pct, n in cases:
            lo_a, hi_a = agg.wilson_ci(pct, n, z=1.96)
            lo_t, hi_t = td_style.wilson(pct, n, z=1.96)
            self.assertAlmostEqual(lo_a, lo_t, places=12)
            self.assertAlmostEqual(hi_a, hi_t, places=12)
            self.assertGreaterEqual(lo_a, 0.0)
            self.assertLessEqual(hi_a, 100.0)
            self.assertLessEqual(lo_a, hi_a)

        wc = agg.wilson_from_counts(140, 164)
        self.assertEqual(wc["pct"], 85.37)
        self.assertEqual(wc["n"], 164)
        self.assertEqual(len(wc["wilson_ci95"]), 2)
        self.assertLess(wc["wilson_ci95"][0], wc["pct"])
        self.assertGreater(wc["wilson_ci95"][1], wc["pct"])

    def test_03_bootstrap_and_mcnemar(self) -> None:
        vals = [0.10, 0.12, 0.11, 0.15, 0.09, 0.13, 0.14, 0.10]
        b1 = agg.bootstrap_ci(vals, n_resamples=1000, seed=42)
        b2 = agg.bootstrap_ci(vals, n_resamples=1000, seed=42)
        self.assertEqual(b1, b2)  # strictly deterministic
        self.assertLess(b1["ci95"][0], b1["mean"])
        self.assertGreater(b1["ci95"][1], b1["mean"])

        # Paired delta: A consistently better (lower KL) than B
        a = [0.08, 0.09, 0.07, 0.10, 0.08, 0.09, 0.08, 0.07]
        b = [0.16, 0.17, 0.15, 0.18, 0.16, 0.17, 0.15, 0.16]
        pd = agg.paired_bootstrap_delta_ci(a, b, n_resamples=1000, seed=42)
        self.assertLess(pd["delta_mean"], 0.0)
        self.assertLess(pd["ci95"][1], 0.0)
        self.assertLess(pd["p_value_two_sided"], 0.01)

        # McNemar exact p-values
        self.assertEqual(agg.mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(agg.mcnemar_exact_p(5, 5), 1.0, places=6)
        self.assertLess(agg.mcnemar_exact_p(20, 2), 0.001)

    def test_04_calibration_contamination_guard(self) -> None:
        # Allowed canonical pools pass
        ok1 = agg.validate_calibration_pool("cal6p_mix_bal", sources=["cal6p_mix_bal_qwen3_512x2048.pt"])
        self.assertTrue(ok1["contamination_guard_passed"])
        ok2 = agg.validate_calibration_pool(
            "uniform-8p",
            sources=["pillar_pool/qwen3-30b-a3b__olmoe_dclm__256x1024_k64.pt"],
            pillars=list(agg.ALLOWED_UNIF8P_PILLARS),
        )
        self.assertTrue(ok2["contamination_guard_passed"])

        # Unapproved pool rejected
        with self.assertRaises(agg.CalibrationContaminationError):
            agg.validate_calibration_pool("random_mix")

        # Forbidden test splits rejected
        forbidden_sources = [
            "/cache/wikitext-2-raw/wiki.test.raw",
            "Salesforce/wikitext:wikitext-2-raw-v1:test",
            "openai/gsm8k:test",
            "evalplus/mbpp_plus",
            "mbpp+",
            "HumanEval+",
            "hendrycks_math500_test.jsonl",
            "idavidrein/gpqa-diamond",
            "simpleqa_500.json",
            "ruler_longctx_16k.jsonl",
            "allenai/c4:validation",
        ]
        for bad_src in forbidden_sources:
            with self.assertRaises(agg.CalibrationContaminationError, msg=f"Failed to block {bad_src}"):
                agg.validate_calibration_pool("cal6p_mix_bal", sources=[bad_src])

        # Unapproved pillar rejected
        with self.assertRaises(agg.CalibrationContaminationError):
            agg.validate_calibration_pool("uniform-8p", pillars=["olmoe_dclm", "wikitext2_secret"])

        # Prompt-hash overlap rejected
        cal_hashes = [agg.fingerprint_prompt("Calculate 2 + 2."), agg.fingerprint_prompt("Define a function foo.")]
        test_hashes = [agg.fingerprint_prompt("  calculate   2 + 2.  ")]
        with self.assertRaises(agg.CalibrationContaminationError):
            agg.validate_calibration_pool(
                "cal6p_mix_bal",
                cal_prompt_hashes=cal_hashes,
                test_prompt_hashes=test_hashes,
            )

    def test_05_oct15_packing_and_fnv64(self) -> None:
        # C2g (20-bit pairs -> 80 bytes per 256 weights = 32 pairs)
        rows, chunks = 4, 128  # 64 pairs per row = 2 superblocks
        pairs_c2g = [
            [
                mrc2.pack_oct15_c2g_pair(
                    (r * 13 + m) % 121,
                    (r * 7 + m * 3) % 121,
                    (r + m) & 3,
                    (m + 1) & 3,
                    (r + 2) & 3,
                )
                for m in range(chunks // 2)
            ]
            for r in range(rows)
        ]
        b2, nb2, qs2, st2 = mrc2.pack_oct15_dot_blocks_py(pairs_c2g, rows, chunks, mrc2.K_BITS_C2G_O15)
        self.assertEqual((nb2, qs2, st2), (2, 80, 80))
        self.assertEqual(len(b2), rows * nb2 * st2)
        self.assertEqual(mrc2.unpack_oct15_dot_blocks_py(b2, rows, chunks, mrc2.K_BITS_C2G_O15), pairs_c2g)

        # C3g (24-bit pairs -> 96 bytes per 256 weights = 32 pairs)
        pairs_c3g = [
            [
                mrc2.pack_oct15_c3g_pair(
                    (r * 17 + m) % 121,
                    (r * 11 + m * 5) % 121,
                    (r + m) & 3,
                    (m * 3) & 15,
                    (r * 5 + m) & 15,
                )
                for m in range(chunks // 2)
            ]
            for r in range(rows)
        ]
        b3, nb3, qs3, st3 = mrc2.pack_oct15_dot_blocks_py(pairs_c3g, rows, chunks, mrc2.K_BITS_C3G_O15)
        self.assertEqual((nb3, qs3, st3), (2, 96, 96))
        self.assertEqual(len(b3), rows * nb3 * st3)
        self.assertEqual(mrc2.unpack_oct15_dot_blocks_py(b3, rows, chunks, mrc2.K_BITS_C3G_O15), pairs_c3g)

        # FNV-1a 64-bit empty input == offset basis 0xcbf29ce484222325
        self.assertEqual(agg.fnv1a_64_u32s([]), 0xCBF29CE484222325)
        # Deterministic float32 digest formatting
        hex_d = agg.fnv1a_64_f32s([0.0, 1.0, -2.5, 3.1415927])
        self.assertEqual(len(hex_d), 16)
        self.assertEqual(hex_d, agg.fnv1a_64_f32s([0.0, 1.0, -2.5, 3.1415927]))

    def test_06_dry_run_cli_and_aggregator_and_figure_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Run modal_review_controls_v2.py --control all --dry-run via subprocess
            p1 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "modal_review_controls_v2.py"),
                    "--control",
                    "all",
                    "--dry-run",
                    "--dry-run-dir",
                    str(tmp),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("DRY-RUN", p1.stdout)

            # Remove the inline merged file to test standalone aggregate_review_controls_v2.py CLI
            dry_merged = tmp / "review_controls_v2.dry_run.json"
            self.assertTrue(dry_merged.exists())
            dry_merged.unlink()

            out_json = tmp / "review_controls_v2.json"
            p2 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "aggregate_review_controls_v2.py"),
                    "--inputs-dir",
                    str(tmp),
                    "--output",
                    str(out_json),
                    "--strict-complete",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[OK] Wrote", p2.stdout)

            # Validate via --validate-only
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "aggregate_review_controls_v2.py"),
                    "--validate-only",
                    str(out_json),
                    "--strict-complete",
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], "review_controls_v2")
            self.assertEqual(doc["suite_version"], "rt_v2")

            # Verify exact compatibility with `paper/scripts/gen_trilogy_figures.py::load_rt2_map`
            for ckey in agg.CONTROL_KEYS:
                sec = doc[ckey]
                self.assertGreater(len(sec["results"]), 0)
                rt2_map = {r["id"]: r["summary"] for r in sec["results"]}
                for rid, sm in rt2_map.items():
                    for task_col in ("humaneval_plus", "mbpp_plus", "math500"):
                        self.assertIn(task_col, sm, f"{ckey}/{rid} missing {task_col}")
                        mkey = "pass_at_1" if task_col in ("humaneval_plus", "mbpp_plus") else "acc"
                        val = float(sm[task_col][mkey])
                        lo, hi = td_style.wilson(val, agg.RT_V2_TASK_NS[task_col])
                        self.assertAlmostEqual(sm[task_col]["wilson_ci95"][0], round(lo, 2), places=2)
                        self.assertAlmostEqual(sm[task_col]["wilson_ci95"][1], round(hi, 2), places=2)

            # Verify Control 2 contains all 4 variants x 2 profiles = 8 entries
            self.assertEqual(len(doc["control_2_stage1_gauge_ablation"]["results"]), 8)
            # Verify Control 3 contains all 5 profiles + competitor_registry (QuIP#, QTIP, AQLM, llama.cpp)
            self.assertEqual(len(doc["control_3_llama31_8b_ladder"]["results"]), 5)
            comp_fams = {v["family"] for v in doc["control_3_llama31_8b_ladder"]["competitor_registry"].values()}
            self.assertTrue({"quipsharp", "qtip", "aqlm", "llamacpp", "bf16"}.issubset(comp_fams))
            # Verify Control 4 contains both Td-C2g-O15 and Td-C3g-O15
            c4_ids = {r["id"] for r in doc["control_4_oct15_30b_moe"]["results"]}
            self.assertEqual(c4_ids, {"Td-C2g-O15", "Td-C3g-O15"})

    def test_07_schema_validator_rejects_missing_invariants(self) -> None:
        plan = mrc2.build_dry_run_plan(control="4")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c4.json"
            p.write_text(json.dumps(plan["artifacts"]["control_4_oct15_30b_moe"]), encoding="utf-8")
            doc = agg.aggregate_control_artifacts([p], allow_pending=True)

            # Missing whole_file_effective_bpw -> fail
            bad1 = json.loads(json.dumps(doc))
            del bad1["control_4_oct15_30b_moe"]["results"][0]["storage"]["whole_file_effective_bpw"]
            with self.assertRaises(agg.SchemaValidationError):
                agg.validate_review_controls_v2(bad1, allow_pending=True)

            # Missing teacher_kl -> fail
            bad2 = json.loads(json.dumps(doc))
            del bad2["control_4_oct15_30b_moe"]["results"][0]["fidelity"]["teacher_kl"]
            with self.assertRaises(agg.SchemaValidationError):
                agg.validate_review_controls_v2(bad2, allow_pending=True)

            # Bad FNV-64 hex digest -> fail
            bad3 = json.loads(json.dumps(doc))
            bad3["control_4_oct15_30b_moe"]["results"][0]["determinism"]["all_logits_fnv64"] = "not-a-hash"
            with self.assertRaises(agg.SchemaValidationError):
                agg.validate_review_controls_v2(bad3, allow_pending=True)

            # Contaminated calibration source -> fail
            bad4 = json.loads(json.dumps(doc))
            bad4["control_4_oct15_30b_moe"]["results"][0]["calibration"]["sources"].append("wiki.test.raw")
            with self.assertRaises(agg.CalibrationContaminationError):
                agg.validate_review_controls_v2(bad4, allow_pending=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
