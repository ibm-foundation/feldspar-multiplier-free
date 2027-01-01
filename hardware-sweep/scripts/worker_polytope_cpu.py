#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Dedicated CPU Polytope (Td-24 / Td-600) Benchmark Worker for AWS Zen 5 (AVX-512 VBMI+VNNI)
and AWS Graviton4 (ARM NEON sdot).

1. Runs `cargo test --release -p twindragon-kernels bit_exact_polytope` natively on-host to verify
   100% bit-exact parity of the AVX-512 VBMI+VNNI and 4-row NEON sdot polytope kernels.
2. Downloads cached `moe-f24.fspr` and `moe-f600.fspr` checkpoints for Qwen3-30B-A3B and
   Qwen3-235B-A22B from S3 and benchmarks Prefill (128 tok) and Decode (64 tok) across thread counts.
3. Uploads results to `s3://<bucket>/results/cpu_polytope/<instance_type>.json`.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/mnt/work")
SRC_DIR = WORK / "feldspar"
MODEL_CACHE = WORK / "models"


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_capture(cmd: list[str], cwd: Path | None = None, env: dict | None = None, timeout: int = 1800) -> tuple[int, str, str]:
    print(f"[{ts()}] $ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, text=True, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def s3_upload_json(bucket: str, key: str, data: dict) -> None:
    p = WORK / Path(key).name
    p.write_text(json.dumps(data, indent=2) + "\n")
    subprocess.run(["aws", "s3", "cp", str(p), f"s3://{bucket}/{key}", "--only-show-errors"], check=True)


def s3_download(bucket: str, key: str, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return True
    r = subprocess.run(["aws", "s3", "cp", f"s3://{bucket}/{key}", str(dst), "--only-show-errors"])
    return r.returncode == 0


def parse_twindragon_run(stderr: str) -> dict:
    out: dict = {}
    m_pp = re.search(r"Prefill:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s", stderr)
    m_tg = re.search(r"Decode:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s", stderr)
    m_load = re.search(r"Loaded \.fspr checkpoint.*?in\s+([\d.]+)s", stderr)
    if m_pp:
        out["prompt_toks"] = int(m_pp.group(1))
        out["prefill_tps"] = float(m_pp.group(2))
    if m_tg:
        out["decode_toks"] = int(m_tg.group(1))
        out["decode_tps"] = float(m_tg.group(2))
    if m_load:
        out["load_s"] = float(m_load.group(1))
    return out


def main() -> int:
    bucket = os.environ["SWEEP_BUCKET"]
    inst_type = os.environ["INSTANCE_TYPE"]
    result_key = f"results/cpu_polytope/{inst_type}.json"
    status_key = f"status/cpu_polytope_{inst_type}.json"

    cpu_info = {"arch": platform.machine(), "cpus": os.cpu_count()}
    try:
        lscpu = subprocess.check_output(["lscpu"], text=True)
        for line in lscpu.splitlines():
            if line.startswith("Model name:"):
                cpu_info["model_name"] = line.split(":", 1)[1].strip()
            elif line.startswith("Flags:"):
                flags = line.split(":", 1)[1].strip()
                cpu_info["has_avx512vnni"] = "avx512_vnni" in flags
                cpu_info["has_avx512vbmi"] = "avx512vbmi" in flags
                cpu_info["has_asimddp"] = "asimddp" in flags
    except Exception:
        pass

    result: dict = {
        "instance_type": inst_type,
        "started_at": ts(),
        "cpu_info": cpu_info,
        "unit_test_passed": False,
        "models": {},
    }
    s3_upload_json(bucket, status_key, {"state": "building", "updated_at": ts(), "cpu_info": cpu_info})

    env = os.environ.copy()
    env["PATH"] = f"/root/.cargo/bin:{env.get('PATH', '')}"
    env["RUSTFLAGS"] = "-C target-cpu=native"

    # 1. Native bit-exact unit test of NEON / AVX-512 polytope kernels
    rc, out, err = run_capture(
        ["cargo", "test", "--release", "-p", "twindragon-kernels", "--", "--nocapture", "bit_exact_polytope"],
        cwd=SRC_DIR, env=env,
    )
    result["unit_test_rc"] = rc
    result["unit_test_passed"] = (rc == 0)
    result["unit_test_out"] = (out + "\n" + err)[-1500:]
    if rc != 0:
        s3_upload_json(bucket, result_key, result)
        raise RuntimeError(f"Polytope unit test failed on {inst_type}:\n{err[-2000:]}")

    # 2. Build twindragon-runtime natively
    rc, out, err = run_capture(["cargo", "build", "--release", "-p", "twindragon-runtime"], cwd=SRC_DIR, env=env)
    if rc != 0:
        result["build_error"] = err[-2000:]
        s3_upload_json(bucket, result_key, result)
        raise RuntimeError(f"Build failed:\n{err[-2000:]}")

    bin_path = str(SRC_DIR / "target/release/twindragon-runtime")
    prompt_128 = (
        "The quaternion number system extends the complex numbers to four dimensions, "
        "introduced by William Rowan Hamilton in 1843. Every unit quaternion represents a "
        "three-dimensional rotation, and the Hurwitz integers form a maximal order whose "
        "24 units give the vertices of the 24-cell in four-dimensional Euclidean space. "
        "Explain the geometric relationship between regular 4-polytopes, the 24-cell, the "
        "600-cell, and efficient low-bit integer matrix multiplication in transformer inference:"
    )

    jobs = [
        ("qwen3-30b-a3b", "Td-24", "cache/fspr/qwen3-30b-a3b/qwen3-30b-a3b-moe-f24.fspr", "cache/hf/qwen3-30b-a3b/tokenizer.json", [32, 64, 96]),
        ("qwen3-30b-a3b", "Td-600", "cache/fspr/qwen3-30b-a3b/qwen3-30b-a3b-moe-f600.fspr", "cache/hf/qwen3-30b-a3b/tokenizer.json", [32, 64, 96]),
        ("qwen3-235b-a22b", "Td-24", "cache/fspr/qwen3-235b-a22b/qwen3-235b-a22b-moe-f24.fspr", "cache/hf/qwen3-235b-a22b/tokenizer.json", [64, 96]),
        ("qwen3-235b-a22b", "Td-600", "cache/fspr/qwen3-235b-a22b/qwen3-235b-a22b-moe-f600.fspr", "cache/hf/qwen3-235b-a22b/tokenizer.json", [64, 96]),
    ]

    ncpu = os.cpu_count() or 16
    for model_key, profile, s3_fspr, s3_tok, thread_list in jobs:
        s3_upload_json(bucket, status_key, {"state": f"running {model_key} {profile}", "updated_at": ts()})
        local_fspr = MODEL_CACHE / Path(s3_fspr).name
        local_tok = MODEL_CACHE / f"{model_key}_tokenizer.json"
        if not s3_download(bucket, s3_tok, local_tok) or not s3_download(bucket, s3_fspr, local_fspr):
            result["models"].setdefault(model_key, {})[profile] = {"error": f"download failed for {s3_fspr}"}
            continue

        size_gib = round(local_fspr.stat().st_size / (1024 ** 3), 3)
        prof_res = {"size_gib": size_gib, "threads": {}}
        threads_to_run = [t for t in thread_list if t <= ncpu] or [ncpu]
        for nt in threads_to_run:
            cmd = [
                bin_path, "run", str(local_fspr),
                "--tokenizer", str(local_tok),
                "--prompt", prompt_128,
                "--max-tokens", "64",
                "--threads", str(nt),
                "--temp", "0",
            ]
            rc, out, err = run_capture(cmd, env=env, timeout=900)
            parsed = parse_twindragon_run(err + "\n" + out)
            parsed["rc"] = rc
            if rc != 0:
                parsed["stderr_tail"] = err[-600:]
            prof_res["threads"][str(nt)] = parsed
            print(f"[{model_key} {profile} {nt}T] {parsed}", flush=True)

        result["models"].setdefault(model_key, {})[profile] = prof_res
        s3_upload_json(bucket, result_key, result)
        # Clean up large 235B file after benchmarking to keep disk free
        if "235b" in model_key:
            try:
                local_fspr.unlink()
            except Exception:
                pass

    result["finished_at"] = ts()
    s3_upload_json(bucket, result_key, result)
    s3_upload_json(bucket, status_key, {"state": "done", "updated_at": ts()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
