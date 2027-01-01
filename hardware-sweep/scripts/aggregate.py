#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Sync all results from S3 to hardware-sweep/results/ and compile hardware-sweep/SUMMARY.md.

Usage:
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/aggregate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import boto3

SCRIPT_DIR = Path(__file__).resolve().parent
SWEEP_DIR = SCRIPT_DIR.parent
RESULTS_DIR = SWEEP_DIR / "results"


def load_matrix() -> dict:
    return json.loads((SWEEP_DIR / "matrix.json").read_text())


def sync_results(s3, bucket: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix="results/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len("results/"):]
            dst = RESULTS_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(dst))
            print(f"[SYNC] s3://{bucket}/{key} -> {dst.relative_to(SWEEP_DIR)}")


def best_row(rows: list[dict], key: str) -> dict | None:
    ok_rows = [r for r in rows if r.get("ok") and key in r]
    if not ok_rows:
        return None
    return max(ok_rows, key=lambda r: r[key])


def compile_summary() -> None:
    lines: list[str] = [
        "# Twindragon Multi-Hardware AWS Sweep Summary (`us-east-2`)",
        "",
        "## 1. Server CPU Sweep (x86_64 AVX-512 & Arm64 Graviton3/4)",
        "",
    ]

    cpu_files = sorted((RESULTS_DIR / "cpu").glob("*.json")) if (RESULTS_DIR / "cpu").exists() else []
    cpu_data = [json.loads(p.read_text()) for p in cpu_files]

    for mkey, f_prof, l_pat in [
        ("qwen3-0.6b", "h4-dot", "Q4_K_M"),
        ("olmoe", "moe-h34", "q4_k_m"),
        ("qwen3-30b-a3b", "moe-h34", "Q4_K_M"),
        ("qwen3-235b-a22b", "moe-h34", "Q3_K_M"),
    ]:
        rows_md = []
        for d in cpu_data:
            m = d.get("models", {}).get(mkey)
            if not m:
                continue
            f_best = best_row(m.get("feldspar", {}).get(f_prof, []), "tg_tps")
            l_best = best_row(m.get("llamacpp", {}).get(l_pat, []), "tg64_tps") or best_row(
                m.get("llamacpp", {}).get(l_pat, []), "tg32_tps"
            )
            f_str = (
                f"**{f_best['pp_tps']:.1f}** \\| **{f_best['tg_tps']:.1f}** ({f_best['threads']}T)"
                if f_best and "pp_tps" in f_best
                else "—"
            )
            if l_best:
                l_tg = l_best.get("tg64_tps") or l_best.get("tg32_tps") or 0.0
                l_pp = l_best.get("pp128_tps", 0.0)
                l_str = f"{l_pp:.1f} \\| {l_tg:.1f} ({l_best['threads']}T)"
            else:
                l_str = "—"
            rows_md.append(
                f"| `{d['instance_type']}` | {d.get('label', '')} | {f_str} | {l_str} |"
            )
        if rows_md:
            lines.extend([
                f"### `{mkey}` (Twindragon `{f_prof}` vs `llama.cpp` `{l_pat}`, `pp128` | `tg` tok/s)",
                "",
                "| Instance | Architecture | Twindragon (`pp` \\| `tg`) | `llama.cpp` (`pp` \\| `tg`) |",
                "|---|---|---:|---:|",
                *rows_md,
                "",
            ])

    mac_files = sorted((RESULTS_DIR / "mac").glob("*.json")) if (RESULTS_DIR / "mac").exists() else []
    if mac_files:
        lines.extend(["## 2. Apple Silicon Dedicated Hosts (Metal GPU & CPU)", ""])
        for p in mac_files:
            d = json.loads(p.read_text())
            lines.append(f"### `{d['instance_type']}` — {d.get('label', '')}")
            lines.append("")
            lines.append("| Model | Twindragon Metal (`pp` \\| `tg`) | Twindragon CPU (`pp` \\| `tg`) | `llama.cpp` Metal (`pp` \\| `tg`) |")
            lines.append("|---|---:|---:|---:|")
            for mkey, m in d.get("models", {}).items():
                for prof, fg in m.get("twindragon_gpu", {}).items():
                    fg_str = f"**{fg.get('pp_tps', 0):.1f}** | **{fg.get('tg_tps', 0):.1f}**" if fg.get("ok") else "ERR"
                    fc = best_row(m.get("feldspar_cpu", {}).get(prof, []), "tg_tps")
                    fc_str = f"{fc['pp_tps']:.1f} | {fc['tg_tps']:.1f} ({fc['threads']}T)" if fc else "—"
                    lg_dict = m.get("llamacpp_gpu", {})
                    lg_first = next(iter(lg_dict.values()), None)
                    lg_str = (
                        f"{lg_first.get('pp128_tps', 0):.1f} | {lg_first.get('tg64_tps', 0):.1f}"
                        if lg_first and lg_first.get("ok")
                        else "—"
                    )
                    lines.append(f"| `{mkey}` `{prof}` | {fg_str} | {fc_str} | {lg_str} |")
            lines.append("")

    out_path = SWEEP_DIR / "SUMMARY.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"[WRITE] {out_path}")


def main() -> int:
    cfg = load_matrix()
    session = boto3.Session(region_name=cfg["region"])
    s3 = session.client("s3")
    sync_results(s3, cfg["bucket"])
    compile_summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
