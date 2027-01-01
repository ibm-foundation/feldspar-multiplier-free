#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Zero-GPU offline re-grader for cached Modal `rt_v2` per-item JSONs.

Re-grades `math500.json`, `simpleqa.json`, and `ruler_longctx.json` across all
checkpoints of a model on the `feldspar-moe-cache` Modal volume using the fixed
graders in `python/twindragon_rt_v2.py` (with SymPy + ANTLR4), updates the
cached JSONs and `summary.json` files on the volume, and writes the refreshed
local summary into `docs/qwen3_{30b,235b}_rt_v2.json`.

Usage:
  uvx modal run scripts/regrade_rt_v2_modal.py --model 30b
  uvx modal run scripts/regrade_rt_v2_modal.py --model 235b
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "twindragon-regrade-rt-v2"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

regrade_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("sympy", "antlr4-python3-runtime==4.11.1")
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
)

app = modal.App(APP_NAME, image=regrade_image)
vol = modal.Volume.from_name(VOLUME_NAME)


def _regrade_math500(data: dict) -> tuple[dict, int, int]:
    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_rt_v2 import _math_equiv

    items = data.get("items", [])
    old_ok = sum(1 for x in items if x.get("correct"))
    new_ok = 0
    by_level: Dict[str, List[int]] = {}
    for x in items:
        ok = _math_equiv(x.get("pred"), x["gold"])
        x["correct"] = bool(ok)
        new_ok += int(ok)
        lv = str(x.get("level", "?"))
        by_level.setdefault(lv, [0, 0])
        by_level[lv][0] += int(ok)
        by_level[lv][1] += 1
    n = len(items)
    p_acc = new_ok / max(n, 1)
    data["correct"] = new_ok
    data["acc"] = round(100.0 * p_acc, 2)
    data["se"] = round(100.0 * math.sqrt(p_acc * (1.0 - p_acc) / max(n, 1)), 2)
    data["by_level"] = {k: round(100.0 * v[0] / max(v[1], 1), 2) for k, v in sorted(by_level.items())}
    return data, old_ok, new_ok


def _regrade_simpleqa(data: dict) -> tuple[dict, int, int]:
    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_rt_v2 import _grade_simpleqa

    items = data.get("items", [])
    old_ok = sum(1 for x in items if x.get("correct"))
    new_ok = 0
    for x in items:
        ok = _grade_simpleqa(x.get("pred", ""), x["gold"])
        x["correct"] = bool(ok)
        new_ok += int(ok)
    n = len(items)
    p_acc = new_ok / max(n, 1)
    data["correct"] = new_ok
    data["acc"] = round(100.0 * p_acc, 2)
    data["se"] = round(100.0 * math.sqrt(p_acc * (1.0 - p_acc) / max(n, 1)), 2)
    return data, old_ok, new_ok


def _regrade_ruler(data: dict) -> tuple[dict, int, int]:
    items = data.get("items", [])
    old_ok = sum(1 for x in items if x.get("correct"))
    new_ok = 0
    by_len: Dict[str, dict] = {}
    by_sub: Dict[str, List[int]] = {}
    for x in items:
        clean = x.get("pred", "")
        gold = str(x["gold"])
        ok = bool(re.search(rf"(?<!\d){re.escape(gold)}(?!\d)", clean))
        x["correct"] = ok
        new_ok += int(ok)
        lk = str(x["ctx_len"])
        by_len.setdefault(lk, {"ok": 0, "n": 0, "pf_tok": 0, "pf_ms": 0.0, "sub": {}})
        by_len[lk]["ok"] += int(ok)
        by_len[lk]["n"] += 1
        by_len[lk]["pf_tok"] += int(x.get("actual_toks", x["ctx_len"]))
        by_len[lk]["pf_ms"] += float(x.get("pf_ms", 0.0))
        sk = x["subtask"]
        by_len[lk]["sub"].setdefault(sk, [0, 0])
        by_len[lk]["sub"][sk][0] += int(ok)
        by_len[lk]["sub"][sk][1] += 1
        by_sub.setdefault(sk, [0, 0])
        by_sub[sk][0] += int(ok)
        by_sub[sk][1] += 1

    n = len(items)
    data["correct"] = new_ok
    data["acc"] = round(100.0 * new_ok / max(n, 1), 2)
    data["by_length"] = {
        lk: {
            "acc": round(100.0 * d["ok"] / max(d["n"], 1), 2),
            "correct": d["ok"],
            "n": d["n"],
            "prefill_tok_s": round(d["pf_tok"] / max(d["pf_ms"] / 1000.0, 1e-6), 1),
            "by_subtask": {sk: round(100.0 * sv[0] / max(sv[1], 1), 2) for sk, sv in d["sub"].items()},
        }
        for lk, d in by_len.items()
    }
    data["by_subtask"] = {sk: round(100.0 * sv[0] / max(sv[1], 1), 2) for sk, sv in by_sub.items()}
    return data, old_ok, new_ok


@app.function(volumes={CACHE_DIR: vol}, cpu=4, memory=8192, timeout=1800)
def regrade_model_volume(model_key: str, valid_ids: List[str], write_back: bool = True) -> dict:
    try:
        vol.reload()
    except Exception:
        pass
    root = Path(CACHE_DIR) / "eval_rt_v2" / model_key
    if not root.exists():
        raise FileNotFoundError(f"Missing cache dir: {root}")

    out_summaries: Dict[str, dict] = {}
    audit_log: List[str] = []

    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        sum_path = sub / "summary.json"
        if not sum_path.exists():
            continue
        sdata = json.loads(sum_path.read_text())
        cid = sdata.get("id", sub.name)
        if valid_ids and cid not in valid_ids:
            continue

        # Refresh all task summaries from disk (and regrade math500, simpleqa, ruler_longctx)
        task_sum = dict(sdata.get("summary") or {})
        trunc_stats: Dict[str, dict] = {}

        for tname in ("humaneval_plus", "mbpp_plus", "math500", "gpqa_diamond", "simpleqa", "ruler_longctx"):
            tf = sub / f"{tname}.json"
            if not tf.exists():
                continue
            tdata = json.loads(tf.read_text())
            if tname == "math500":
                tdata, o, n = _regrade_math500(tdata)
                hit4k = sum(1 for x in tdata["items"] if x.get("gen_tokens", 0) >= 4090)
                nulls = sum(1 for x in tdata["items"] if x.get("pred") is None)
                trunc_stats["math500"] = {"hit_cap": hit4k, "pred_none": nulls}
                audit_log.append(f"  {cid:12s} math500:  {o:3d} -> {n:3d} ({tdata['acc']:5.2f}%, cap={hit4k}, none={nulls})")
                if write_back:
                    tf.write_text(json.dumps(tdata, indent=2))
                task_sum[tname] = {"acc": tdata["acc"], "correct": tdata["correct"], "n": tdata["n"], "se": tdata.get("se")}
            elif tname == "simpleqa":
                tdata, o, n = _regrade_simpleqa(tdata)
                if o != n:
                    audit_log.append(f"  {cid:12s} simpleqa: {o:3d} -> {n:3d} ({tdata['acc']:5.2f}%)")
                if write_back:
                    tf.write_text(json.dumps(tdata, indent=2))
                task_sum[tname] = {"acc": tdata["acc"], "correct": tdata["correct"], "n": tdata["n"], "se": tdata.get("se")}
            elif tname == "ruler_longctx":
                tdata, o, n = _regrade_ruler(tdata)
                if o != n:
                    audit_log.append(f"  {cid:12s} ruler:    {o:3d} -> {n:3d} ({tdata['acc']:5.2f}%)")
                if write_back:
                    tf.write_text(json.dumps(tdata, indent=2))
                task_sum[tname] = {"acc": tdata["acc"], "by_length": tdata["by_length"], "by_subtask": tdata["by_subtask"]}
            elif tname == "gpqa_diamond":
                hit4k = sum(1 for x in tdata["items"] if x.get("gen_tokens", 0) >= 4090)
                nulls = sum(1 for x in tdata["items"] if x.get("pred") is None)
                trunc_stats["gpqa_diamond"] = {"hit_cap": hit4k, "pred_none": nulls}
                audit_log.append(f"  {cid:12s} gpqa_d:   {tdata['correct']:3d}/{tdata['n']} ({tdata['acc']:5.2f}%, cap={hit4k}, none={nulls})")
                task_sum[tname] = {"acc": tdata["acc"], "correct": tdata["correct"], "n": tdata["n"], "se": tdata.get("se")}
            elif tname in ("humaneval_plus", "mbpp_plus"):
                hit384 = sum(1 for x in tdata["items"] if x.get("gen_tokens", 0) >= 380)
                max_t = max((x.get("gen_tokens", 0) for x in tdata["items"]), default=0)
                trunc_stats[tname] = {"max_tok": max_t, "ge380": hit384}
                task_sum[tname] = {
                    "pass_at_1": tdata["pass_at_1"],
                    "passed": tdata["passed"],
                    "n": tdata["n"],
                    "loops": tdata.get("loop_count", 0),
                }

        sdata["summary"] = task_sum
        sdata["truncation_audit"] = trunc_stats
        if write_back:
            sum_path.write_text(json.dumps(sdata, indent=2))
        out_summaries[cid] = sdata

    if write_back:
        vol.commit()
    return {"summaries": out_summaries, "log": audit_log}


@app.local_entrypoint()
def main(model: str = "30b", write_back: bool = True):
    if model == "30b":
        model_key = "qwen3-30b-a3b"
        valid_ids = ["BF16", "Td-24", "Td-600", "Td-h2", "Td-h23", "Td-h3", "Q4_K_M", "MXFP4_MOE", "UD-Q2_K_XL", "IQ2_XXS"]
        out_path = REPO_ROOT / "docs" / "qwen3_30b_rt_v2.json"
    elif model == "235b":
        model_key = "qwen3-235b-a22b-instruct-2507"
        valid_ids = ["BF16", "Td-24", "Td-600", "Td-h2", "Td-h23", "Td-h3", "Q4_K_M", "UD-Q2_K_XL", "IQ2_XS", "IQ1_M"]
        out_path = REPO_ROOT / "docs" / "qwen3_235b_rt_v2.json"
    else:
        raise ValueError(f"Unknown model={model!r}")

    res = regrade_model_volume.remote(model_key, valid_ids, write_back=write_back)
    print(f"=== Re-grade audit for {model_key} ===")
    for line in res["log"]:
        print(line)

    ordered = [res["summaries"][cid] for cid in valid_ids if cid in res["summaries"]]
    payload = {
        "model": model_key,
        "suite_version": "rt_v2",
        "tasks": ["humaneval_plus", "mbpp_plus", "math500", "gpqa_diamond", "simpleqa", "ruler_longctx"],
        "results": ordered,
    }
    if write_back:
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Updated {out_path} ({len(ordered)} checkpoints)")
