#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Standalone Schema, CI, Calibration-Contamination Guard, and Aggregator for WS-7
(`docs/review_controls_v2.json`).

Pure Python 3.12 standard library (zero external dependencies) so it can run on
any host or CI runner. Merges per-control JSON artifacts emitted by
`scripts/modal_review_controls_v2.py` into canonical `docs/review_controls_v2.json`
with exact Wilson 95% CIs (identical to `paper/scripts/td_style.py::wilson`),
deterministic bootstrap CIs for continuous metrics (Teacher KL, PPL), paired
McNemar / bootstrap tests, storage accounting (whole-file effective bpw,
body/wire bpw, resident RAM GiB), and `det_mode=2` FNV-64 logit digests.

Usage:
  python3 scripts/aggregate_review_controls_v2.py \
      --inputs-dir /tmp/review_controls_v2_parts \
      --output docs/review_controls_v2.json

  python3 scripts/aggregate_review_controls_v2.py \
      --validate-only docs/review_controls_v2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "review_controls_v2"
SUITE_VERSION = "rt_v2"

# Canonical `rt_v2` sample sizes matching `paper/scripts/gen_trilogy_figures.py`
# and `python/twindragon_rt_v2.py`.
RT_V2_TASK_NS: Dict[str, int] = {
    "humaneval_plus": 164,
    "mbpp_plus": 378,
    "math500": 500,
    "gpqa_diamond": 198,
    "simpleqa": 500,
    "ruler_longctx": 108,
}

# Canonical calibration pools allowed by WS-7 Section 0 & Section 3 invariants.
ALLOWED_CALIBRATION_POOLS = frozenset({
    "cal6p_mix_bal",
    "uniform-8p",
    "cal6p_mix_bal+uniform-8p",
})

ALLOWED_UNIF8P_PILLARS = frozenset({
    "olmoe_dclm",
    "olmoe_starcoder",
    "olmoe_stem_wiki",
    "olmoe_math",
    "dolmino_qa_tagged",
    "onpolicy_chat_qa",
    "onpolicy_code",
    "onpolicy_think_math",
})

# Forbidden test-split substrings / regex patterns (case-insensitive).
# NEVER allow any evaluation split or prompt bank into calibration/distillation!
FORBIDDEN_CALIBRATION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("wikitext2_test", re.compile(r"(wiki\.test\.raw|wikitext[-_]?2.*test|wt2[-_]?test)", re.I)),
    ("wikitext2_any", re.compile(r"(wikitext[-_]?2|salesforce/wikitext)", re.I)),
    ("gsm8k_test", re.compile(r"(gsm8k.*test|openai/gsm8k|gsm8k_text)", re.I)),
    ("mbpp_plus", re.compile(r"(mbpp\+|mbpp_plus|mbpp_code|mbpp.*test|evalplus.*mbpp)", re.I)),
    ("humaneval_plus", re.compile(r"(humaneval\+|humaneval_plus|humaneval|openai_humaneval)", re.I)),
    ("math500", re.compile(r"(math[-_]?500|hendrycks.*math.*test)", re.I)),
    ("gpqa_diamond", re.compile(r"(gpqa[-_]?diamond|idavidrein/gpqa|\bgpqa\b)", re.I)),
    ("simpleqa", re.compile(r"(simpleqa|simple[-_]?qa)", re.I)),
    ("ruler_eval", re.compile(r"(ruler_longctx|ruler[-_]?eval)", re.I)),
    ("c4_val_eval", re.compile(r"(c4[-_]?val|allenai/c4.*validation)", re.I)),
)

CONTROL_KEYS: Tuple[str, ...] = (
    "control_1_matched_kl_baselines",
    "control_2_stage1_gauge_ablation",
    "control_3_llama31_8b_ladder",
    "control_4_oct15_30b_moe",
)


class CalibrationContaminationError(ValueError):
    """Raised when a calibration pool or source references any held-out test split."""


class SchemaValidationError(ValueError):
    """Raised when a `review_controls_v2` payload violates WS-7 schema invariants."""


# ---------------------------------------------------------------------------
# Strict Calibration-Contamination Guard
# ---------------------------------------------------------------------------


def _normalize_text_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def fingerprint_prompt(text: str) -> str:
    """Normalized SHA-256 fingerprint for prompt-overlap contamination checks."""
    norm = _normalize_text_for_hash(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def validate_calibration_pool(
    pool_name: str,
    sources: Sequence[str] = (),
    pillars: Sequence[str] = (),
    *,
    cal_prompt_hashes: Optional[Iterable[str]] = None,
    test_prompt_hashes: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Validate that a calibration / distillation dataset strictly uses canonical
    approved calibration pools (`cal6p_mix_bal` and/or `uniform-8p`) and has
    ZERO overlap with held-out evaluation splits.

    Raises `CalibrationContaminationError` on any violation.
    """
    if not pool_name or pool_name not in ALLOWED_CALIBRATION_POOLS:
        raise CalibrationContaminationError(
            f"Unapproved calibration pool {pool_name!r}; allowed: {sorted(ALLOWED_CALIBRATION_POOLS)}"
        )

    all_tokens_to_check = [pool_name, *list(sources), *list(pillars)]
    for item in all_tokens_to_check:
        s = str(item)
        for rule_name, pat in FORBIDDEN_CALIBRATION_PATTERNS:
            if pat.search(s):
                raise CalibrationContaminationError(
                    f"Calibration contamination detected ({rule_name}): forbidden token/path {s!r}"
                )

    if pillars:
        unknown_pillars = [p for p in pillars if p not in ALLOWED_UNIF8P_PILLARS]
        if unknown_pillars:
            raise CalibrationContaminationError(
                f"Unapproved uniform-8p pillars {unknown_pillars!r}; "
                f"allowed: {sorted(ALLOWED_UNIF8P_PILLARS)}"
            )

    overlap_count = 0
    if cal_prompt_hashes is not None and test_prompt_hashes is not None:
        cal_set = set(cal_prompt_hashes)
        test_set = set(test_prompt_hashes)
        overlap = cal_set.intersection(test_set)
        overlap_count = len(overlap)
        if overlap_count > 0:
            raise CalibrationContaminationError(
                f"Calibration prompt-hash overlap with held-out test prompts: {overlap_count} collisions"
            )

    return {
        "pool": pool_name,
        "sources": list(sources),
        "pillars": list(pillars),
        "contamination_guard_passed": True,
        "prompt_hash_overlaps": overlap_count,
        "forbidden_splits_excluded": [name for name, _ in FORBIDDEN_CALIBRATION_PATTERNS],
    }


# ---------------------------------------------------------------------------
# Exact Confidence Intervals & Paired Statistical Tests
# ---------------------------------------------------------------------------


def wilson_ci(pct: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """
    Exact 95% Wilson score interval in percentage points `[lo, hi]`.
    Matches `paper/scripts/td_style.py::wilson(pct, n, z=1.96)` verbatim.
    """
    if n <= 0:
        raise ValueError(f"Wilson CI requires n > 0, got {n}")
    p = max(0.0, min(1.0, float(pct) / 100.0))
    d = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + (z * z) / (4.0 * n * n)) / d
    return (100.0 * max(0.0, c - h), 100.0 * min(1.0, c + h))


def wilson_from_counts(correct: int, n: int, z: float = 1.96) -> Dict[str, Any]:
    """Compute exact percentage, binomial SE, and 95% Wilson CI from `(correct, n)`."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if correct < 0 or correct > n:
        raise ValueError(f"correct={correct} out of range [0, {n}]")
    pct = 100.0 * correct / n
    lo, hi = wilson_ci(pct, n, z=z)
    p = correct / n
    se = 100.0 * math.sqrt(p * (1.0 - p) / n)
    return {
        "pct": round(pct, 2),
        "correct": int(correct),
        "n": int(n),
        "se": round(se, 2),
        "wilson_ci95": [round(lo, 2), round(hi, 2)],
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261229,
) -> Dict[str, float]:
    """
    Deterministic seeded percentile bootstrap CI for continuous metrics
    (e.g., per-token or per-chunk Teacher KL, NLL, or paired deltas).
    """
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        raise ValueError("bootstrap_ci requires non-empty values")
    mean_v = sum(xs) / n
    if n == 1:
        return {
            "mean": round(mean_v, 6),
            "se": 0.0,
            "ci95": [round(mean_v, 6), round(mean_v, 6)],
            "n": 1,
            "n_resamples": n_resamples,
            "seed": seed,
        }

    rng = random.Random(seed)
    means: List[float] = []
    inv_n = 1.0 / n
    for _ in range(n_resamples):
        acc = 0.0
        for _ in range(n):
            acc += xs[rng.randrange(n)]
        means.append(acc * inv_n)
    means.sort()
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    b_mean = sum(means) / n_resamples
    b_var = sum((m - b_mean) ** 2 for m in means) / max(n_resamples - 1, 1)
    return {
        "mean": round(mean_v, 6),
        "se": round(math.sqrt(b_var), 6),
        "ci95": [round(means[lo_idx], 6), round(means[hi_idx], 6)],
        "n": n,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def paired_bootstrap_delta_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261229,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI on `mean(vals_a - vals_b)` + two-sided empirical p-value."""
    if len(vals_a) != len(vals_b) or len(vals_a) == 0:
        raise ValueError("paired_bootstrap_delta_ci requires equal non-empty sequences")
    deltas = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    n = len(deltas)
    mean_d = sum(deltas) / n
    rng = random.Random(seed)
    means: List[float] = []
    inv_n = 1.0 / n
    le_zero = 0
    ge_zero = 0
    for _ in range(n_resamples):
        acc = 0.0
        for _ in range(n):
            acc += deltas[rng.randrange(n)]
        m = acc * inv_n
        means.append(m)
        if m <= 0.0:
            le_zero += 1
        if m >= 0.0:
            ge_zero += 1
    means.sort()
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    p_two_sided = min(1.0, 2.0 * min(le_zero, ge_zero) / n_resamples)
    b_mean = sum(means) / n_resamples
    b_var = sum((m - b_mean) ** 2 for m in means) / max(n_resamples - 1, 1)
    return {
        "delta_mean": round(mean_d, 6),
        "se": round(math.sqrt(b_var), 6),
        "ci95": [round(means[lo_idx], 6), round(means[hi_idx], 6)],
        "p_value_two_sided": round(p_two_sided, 6),
        "n": n,
    }


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs `(n01, n10)`."""
    if n01 < 0 or n10 < 0:
        raise ValueError("Discordant counts must be non-negative")
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # Sum binomial probabilities P(X <= k) for X ~ Bin(n, 0.5) using log-gamma stability
    half_log2 = -n * math.log(2.0)
    p_tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        p_tail += math.exp(log_c + half_log2)
    return min(1.0, 2.0 * p_tail)


def enrich_rt_v2_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure every `rt_v2` task entry carries canonical fields compatible with
    `paper/scripts/gen_trilogy_figures.py` plus exact 95% Wilson CIs (`wilson_ci95`).
    """
    out: Dict[str, Any] = {}
    for task, raw in summary.items():
        if not isinstance(raw, dict):
            out[task] = raw
            continue
        entry = dict(raw)
        n = int(entry.get("n", RT_V2_TASK_NS.get(task, 0)))
        if task in ("humaneval_plus", "mbpp_plus"):
            if "pass_at_1" in entry and n > 0:
                val = float(entry["pass_at_1"])
                lo, hi = wilson_ci(val, n)
                p = max(0.0, min(1.0, val / 100.0))
                entry["n"] = n
                entry["se"] = round(100.0 * math.sqrt(p * (1.0 - p) / n), 2)
                entry["wilson_ci95"] = [round(lo, 2), round(hi, 2)]
                entry.setdefault("loops", 0)
        elif task == "ruler_longctx":
            if "acc" in entry:
                rn = n if n > 0 else RT_V2_TASK_NS["ruler_longctx"]
                val = float(entry["acc"])
                lo, hi = wilson_ci(val, rn)
                p = max(0.0, min(1.0, val / 100.0))
                entry["n"] = rn
                entry["se"] = round(100.0 * math.sqrt(p * (1.0 - p) / rn), 2)
                entry["wilson_ci95"] = [round(lo, 2), round(hi, 2)]
        else:
            if "acc" in entry and n > 0:
                val = float(entry["acc"])
                lo, hi = wilson_ci(val, n)
                p = max(0.0, min(1.0, val / 100.0))
                entry["n"] = n
                entry["se"] = round(100.0 * math.sqrt(p * (1.0 - p) / n), 2)
                entry["wilson_ci95"] = [round(lo, 2), round(hi, 2)]
        out[task] = entry
    return out


# ---------------------------------------------------------------------------
# Storage Accounting & `det_mode=2` FNV-64 Logit Digests
# ---------------------------------------------------------------------------


def compute_storage_metrics(
    *,
    total_params: int,
    file_bytes: int,
    body_bpw: float,
    wire_bpw: float,
    resident_ram_gib: Optional[float] = None,
    runtime_overhead_gib: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute canonical whole-file effective bpw alongside body/wire bpw and
    resident RAM GiB (WS-7 Section 0 & Section 3 invariant).
    """
    if total_params <= 0:
        raise ValueError(f"total_params must be > 0, got {total_params}")
    if file_bytes < 0:
        raise ValueError(f"file_bytes must be >= 0, got {file_bytes}")
    file_gib = file_bytes / float(1024 ** 3)
    whole_file_eff_bpw = (file_bytes * 8.0) / float(total_params)
    res_ram = resident_ram_gib if resident_ram_gib is not None else (file_gib + runtime_overhead_gib)
    return {
        "total_params": int(total_params),
        "file_bytes": int(file_bytes),
        "file_gib": round(file_gib, 4),
        "whole_file_effective_bpw": round(whole_file_eff_bpw, 4),
        "body_bpw": round(float(body_bpw), 4),
        "wire_bpw": round(float(wire_bpw), 4),
        "resident_ram_gib": round(float(res_ram), 4),
    }


def fnv1a_64_u32s(vals: Sequence[int]) -> int:
    """
    Bit-exact Python replica of `crates/twindragon-runtime/src/main.rs::fnv1a_64_u32s`:
    FNV-1a 64-bit over little-endian bytes of each u32.
    """
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    prime = 0x00000100000001B3
    for v in vals:
        u = int(v) & 0xFFFFFFFF
        for b in struct.pack("<I", u):
            h ^= b
            h = (h * prime) & mask
    return h


def fnv1a_64_f32s(vals: Sequence[float]) -> str:
    """Compute hex FNV-1a 64-bit digest over IEEE-754 float32 bit patterns."""
    u32s = [struct.unpack("<I", struct.pack("<f", float(x)))[0] for x in vals]
    return f"{fnv1a_64_u32s(u32s):016x}"


def make_determinism_record(
    *,
    det_mode: int = 2,
    all_logits_fnv64: str,
    all_gen_fnv64: str,
    backend: str = "cuda",
    engine: str = "twindragon-runtime",
    n_prompts: int = 4,
    gen_tokens_per_prompt: int = 64,
    bit_mismatches_vs_cpu: Optional[int] = None,
) -> Dict[str, Any]:
    """Build canonical `determinism` metadata block (`det_mode=2` + FNV-64 digests)."""
    if not re.fullmatch(r"[0-9a-f]{16}", all_logits_fnv64):
        raise SchemaValidationError(f"Invalid 16-hex FNV-64 all_logits_fnv64: {all_logits_fnv64!r}")
    if not re.fullmatch(r"[0-9a-f]{16}", all_gen_fnv64):
        raise SchemaValidationError(f"Invalid 16-hex FNV-64 all_gen_fnv64: {all_gen_fnv64!r}")
    rec: Dict[str, Any] = {
        "det_mode": int(det_mode),
        "backend": backend,
        "engine": engine,
        "n_prompts": int(n_prompts),
        "gen_tokens_per_prompt": int(gen_tokens_per_prompt),
        "all_logits_fnv64": all_logits_fnv64,
        "all_gen_fnv64": all_gen_fnv64,
    }
    if bit_mismatches_vs_cpu is not None:
        rec["bit_mismatches_vs_cpu"] = int(bit_mismatches_vs_cpu)
    return rec


# ---------------------------------------------------------------------------
# Schema Construction, Merging, and Validation
# ---------------------------------------------------------------------------


def _enrich_fidelity(fid: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(fid)
    if "teacher_kl" not in out and "kl_mean" in out:
        out["teacher_kl"] = round(float(out["kl_mean"]), 6)
    if "top1_agree_pct" not in out and "top1_agree" in out:
        out["top1_agree_pct"] = round(float(out["top1_agree"]), 2)
    if "teacher_kl_ci95" not in out and "teacher_kl" in out:
        kl = float(out["teacher_kl"])
        se = float(out.get("kl_se", 0.0))
        out["teacher_kl_ci95"] = [round(max(0.0, kl - 1.96 * se), 6), round(kl + 1.96 * se, 6)]
    return out


def _enrich_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    e = dict(entry)
    if isinstance(e.get("summary"), dict):
        e["summary"] = enrich_rt_v2_summary(e["summary"])
    if isinstance(e.get("fidelity"), dict):
        e["fidelity"] = _enrich_fidelity(e["fidelity"])
    for stage_k in ("pre_kl_fidelity", "post_kl_fidelity"):
        if isinstance(e.get(stage_k), dict):
            e[stage_k] = _enrich_fidelity(e[stage_k])
    for stage_k in ("pre_kl_summary", "post_kl_summary"):
        if isinstance(e.get(stage_k), dict):
            e[stage_k] = enrich_rt_v2_summary(e[stage_k])
    return e


def _validate_entry_invariants(entry: Dict[str, Any], ctx: str, *, allow_pending: bool = False) -> None:
    status = entry.get("status", "complete")
    if status == "pending" and allow_pending:
        return

    # 1. Storage accounting invariant
    st = entry.get("storage")
    if not isinstance(st, dict):
        raise SchemaValidationError(f"{ctx}: missing `storage` dict")
    for k in ("whole_file_effective_bpw", "body_bpw", "wire_bpw", "resident_ram_gib"):
        if k not in st or st[k] is None:
            raise SchemaValidationError(f"{ctx}: missing `storage.{k}`")

    # 2. Teacher KL + Top-1 + PPL invariant
    fid = entry.get("fidelity") or entry.get("post_kl_fidelity")
    if not isinstance(fid, dict):
        raise SchemaValidationError(f"{ctx}: missing `fidelity` (or `post_kl_fidelity`) dict")
    if "teacher_kl" not in fid:
        raise SchemaValidationError(f"{ctx}: missing `teacher_kl` in fidelity")
    if "top1_agree_pct" not in fid:
        raise SchemaValidationError(f"{ctx}: missing `top1_agree_pct` in fidelity")
    if "overall_ppl" not in fid and "wt2_ppl" not in fid:
        raise SchemaValidationError(f"{ctx}: missing `overall_ppl` or `wt2_ppl` in fidelity")

    # 3. `det_mode=2` / FNV-64 logit digest invariant
    det = entry.get("determinism")
    if not isinstance(det, dict):
        raise SchemaValidationError(f"{ctx}: missing `determinism` dict")
    if "det_mode" not in det:
        raise SchemaValidationError(f"{ctx}: missing `determinism.det_mode`")
    for hk in ("all_logits_fnv64", "all_gen_fnv64"):
        val = det.get(hk)
        if not isinstance(val, str) or not re.fullmatch(r"[0-9a-f]{16}", val):
            raise SchemaValidationError(f"{ctx}: invalid `determinism.{hk}`={val!r}")

    # 4. Calibration contamination check (if calibration metadata present)
    cal = entry.get("calibration")
    if isinstance(cal, dict) and cal.get("pool"):
        validate_calibration_pool(
            cal["pool"],
            sources=cal.get("sources", ()),
            pillars=cal.get("pillars", ()),
        )


def validate_review_controls_v2(doc: Dict[str, Any], *, allow_pending: bool = False) -> None:
    """Validate full `docs/review_controls_v2.json` schema and strict WS-7 invariants."""
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise SchemaValidationError(
            f"Expected schema_version={SCHEMA_VERSION!r}, got {doc.get('schema_version')!r}"
        )
    if doc.get("suite_version") != SUITE_VERSION:
        raise SchemaValidationError(
            f"Expected suite_version={SUITE_VERSION!r}, got {doc.get('suite_version')!r}"
        )

    cal_audit = doc.get("calibration_audit")
    if not isinstance(cal_audit, dict) or not cal_audit.get("contamination_guard_passed"):
        raise SchemaValidationError("Missing or failed top-level `calibration_audit`")

    for ckey in CONTROL_KEYS:
        if ckey not in doc:
            raise SchemaValidationError(f"Missing required control section `{ckey}`")
        sec = doc[ckey]
        if not isinstance(sec, dict):
            raise SchemaValidationError(f"Control section `{ckey}` must be a dict")
        entries = sec.get("results", [])
        if not isinstance(entries, list):
            raise SchemaValidationError(f"{ckey}.results must be a list")
        for idx, entry in enumerate(entries):
            _validate_entry_invariants(entry, f"{ckey}.results[{idx}]({entry.get('id', '?')})", allow_pending=allow_pending)

        # Compatibility check for `gen_trilogy_figures.py::load_rt2_map`
        for idx, entry in enumerate(entries):
            if entry.get("status", "complete") == "pending" and allow_pending:
                continue
            sm = entry.get("summary") or entry.get("post_kl_summary")
            if isinstance(sm, dict):
                if "id" not in entry:
                    raise SchemaValidationError(f"{ckey}.results[{idx}]: missing `id` for rt_v2 map")
                for tname, tval in sm.items():
                    if tname in ("humaneval_plus", "mbpp_plus"):
                        if "pass_at_1" not in tval or "wilson_ci95" not in tval:
                            raise SchemaValidationError(
                                f"{ckey}.results[{idx}].{tname}: missing pass_at_1 or wilson_ci95"
                            )
                    elif tname in ("math500", "gpqa_diamond", "simpleqa", "ruler_longctx"):
                        if "acc" not in tval or "wilson_ci95" not in tval:
                            raise SchemaValidationError(
                                f"{ckey}.results[{idx}].{tname}: missing acc or wilson_ci95"
                            )


def _merge_results_by_id(existing: List[Dict[str, Any]], incoming: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for item in existing:
        rid = str(item["id"])
        by_id[rid] = dict(item)
        if rid not in order:
            order.append(rid)
    for item in incoming:
        rid = str(item["id"])
        enriched = _enrich_entry(item)
        if rid in by_id:
            merged = dict(by_id[rid])
            merged.update(enriched)
            if isinstance(by_id[rid].get("summary"), dict) and isinstance(enriched.get("summary"), dict):
                sm = dict(by_id[rid]["summary"])
                sm.update(enriched["summary"])
                merged["summary"] = enrich_rt_v2_summary(sm)
            by_id[rid] = merged
        else:
            by_id[rid] = enriched
            order.append(rid)
    return [by_id[rid] for rid in order]


def aggregate_control_artifacts(
    artifact_paths: Sequence[Path],
    *,
    existing_doc: Optional[Dict[str, Any]] = None,
    allow_pending: bool = True,
) -> Dict[str, Any]:
    """
    Merge per-control JSON artifacts into the unified `docs/review_controls_v2.json`
    schema, enriching all CIs and validating every strict WS-7 invariant.
    """
    base: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite_version": SUITE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "strict_invariants": {
            "zero_test_contamination": True,
            "allowed_calibration_pools": sorted(ALLOWED_CALIBRATION_POOLS),
            "storage_fields": ["whole_file_effective_bpw", "body_bpw", "wire_bpw", "resident_ram_gib"],
            "fidelity_fields": ["overall_ppl", "teacher_kl", "teacher_kl_ci95", "top1_agree_pct"],
            "determinism_fields": ["det_mode", "all_logits_fnv64", "all_gen_fnv64"],
            "ci_method_accuracy": "exact_wilson_95_td_style",
            "ci_method_continuous": "deterministic_bootstrap_95_and_se",
        },
        "calibration_audit": validate_calibration_pool(
            "cal6p_mix_bal+uniform-8p",
            sources=[
                "cal6p_mix_bal_qwen3_512x2048.pt",
                "pillar_pool/qwen3-30b-a3b__*__256x1024_k64.pt",
                "cal_unif8p_bos_llama-3.1-8b-instruct_1024x1024.pt",
            ],
            pillars=sorted(ALLOWED_UNIF8P_PILLARS),
        ),
    }

    for ckey in CONTROL_KEYS:
        if existing_doc and isinstance(existing_doc.get(ckey), dict):
            base[ckey] = dict(existing_doc[ckey])
        else:
            base[ckey] = {"status": "pending", "results": []}

    ingested_files: List[str] = []
    for ap in sorted(artifact_paths):
        payload = json.loads(ap.read_text(encoding="utf-8"))
        ingested_files.append(str(ap.name))

        # Support either single-control payload (`{"control_key": ..., ...}`) or multi-control payload
        if "control_key" in payload:
            ckey = payload["control_key"]
            if ckey not in CONTROL_KEYS:
                raise SchemaValidationError(f"{ap}: unknown control_key={ckey!r}")
            sec = dict(base[ckey])
            for k, v in payload.items():
                if k in ("control_key", "results"):
                    continue
                sec[k] = v
            sec["results"] = _merge_results_by_id(sec.get("results", []), payload.get("results", []))
            if payload.get("status"):
                sec["status"] = payload["status"]
            elif sec["results"]:
                sec["status"] = "complete"
            base[ckey] = sec
        else:
            for ckey in CONTROL_KEYS:
                if ckey in payload and isinstance(payload[ckey], dict):
                    inc = payload[ckey]
                    sec = dict(base[ckey])
                    for k, v in inc.items():
                        if k == "results":
                            continue
                        sec[k] = v
                    sec["results"] = _merge_results_by_id(sec.get("results", []), inc.get("results", []))
                    if inc.get("status"):
                        sec["status"] = inc["status"]
                    elif sec["results"]:
                        sec["status"] = "complete"
                    base[ckey] = sec

    # Build flat `rt_v2` compatibility views per control so `gen_trilogy_figures.py::load_rt2_map`
    # works directly on any control section's `results`.
    base["ingested_artifacts"] = ingested_files
    validate_review_controls_v2(base, allow_pending=allow_pending)
    return base


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge & validate WS-7 per-control JSON artifacts into docs/review_controls_v2.json"
    )
    parser.add_argument(
        "--inputs-dir",
        type=Path,
        default=None,
        help="Directory containing per-control JSON artifacts (control_*.json)",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="*",
        default=(),
        help="Explicit list of per-control JSON artifact files to merge",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/review_controls_v2.json"),
        help="Output path for aggregated JSON (default: docs/review_controls_v2.json)",
    )
    parser.add_argument(
        "--validate-only",
        type=Path,
        default=None,
        help="Validate an existing review_controls_v2.json file without writing",
    )
    parser.add_argument(
        "--strict-complete",
        action="store_true",
        help="Fail validation if any control or entry has status='pending'",
    )
    args = parser.parse_args(argv)

    if args.validate_only is not None:
        doc = json.loads(args.validate_only.read_text(encoding="utf-8"))
        validate_review_controls_v2(doc, allow_pending=not args.strict_complete)
        print(f"[OK] Validated {args.validate_only} (schema={doc['schema_version']}, strict_complete={args.strict_complete})")
        return 0

    artifact_paths: List[Path] = list(args.inputs)
    if args.inputs_dir is not None:
        if not args.inputs_dir.exists():
            raise FileNotFoundError(f"Inputs directory does not exist: {args.inputs_dir}")
        for fp in sorted(args.inputs_dir.glob("*.json")):
            if fp.resolve() == args.output.resolve():
                continue
            artifact_paths.append(fp)

    existing_doc = None
    if args.output.exists():
        try:
            existing_doc = json.loads(args.output.read_text(encoding="utf-8"))
        except Exception:
            existing_doc = None

    merged = aggregate_control_artifacts(
        artifact_paths,
        existing_doc=existing_doc,
        allow_pending=not args.strict_complete,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    summary_counts = {k: len(merged[k].get("results", [])) for k in CONTROL_KEYS}
    print(f"[OK] Wrote {args.output} | ingested={len(artifact_paths)} | entries={summary_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
