#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Phase 1 On-Instance Worker: Server CPU Benchmark Suite (x86_64 AVX-512 & Arm64 Graviton).

Runs natively compiled `twindragon-cli`, `twindragon-train`, `twindragon-runtime`, and upstream
`llama.cpp` (`llama-bench`) across thread counts and models, streaming incremental JSON results
to S3 after every model so partial progress is always preserved even on Spot preemption.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/mnt/work")
SRC_DIR = WORK / "feldspar"
LLAMA_DIR = WORK / "llama.cpp"
MODEL_CACHE = WORK / "models"


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_capture(cmd: list[str], cwd: Path | None = None, env: dict | None = None, timeout: int = 1800) -> tuple[int, str, str]:
    print(f"[{ts()}] $ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, text=True, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def s3_upload_json(bucket: str, key: str, data: dict) -> None:
    p = WORK / (Path(key).name)
    p.write_text(json.dumps(data, indent=2))
    subprocess.run(["aws", "s3", "cp", str(p), f"s3://{bucket}/{key}", "--only-show-errors"], check=True)


def s3_download(bucket: str, key: str, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["aws", "s3", "cp", f"s3://{bucket}/{key}", str(dst), "--only-show-errors"])
    return r.returncode == 0


def s3_sync_prefix(bucket: str, prefix: str, dst_dir: Path) -> bool:
    dst_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["aws", "s3", "sync", f"s3://{bucket}/{prefix}", str(dst_dir), "--only-show-errors"])
    return r.returncode == 0


def detect_cpu_info() -> dict:
    info = {
        "arch": platform.machine(),
        "os": platform.platform(),
        "cpus": os.cpu_count(),
        "model_name": "",
        "flags": "",
    }
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                info["model_name"] = line.split(":", 1)[1].strip()
            elif line.startswith("Flags:"):
                info["flags"] = line.split(":", 1)[1].strip()[:300]
    except Exception:
        pass
    try:
        mem = Path("/proc/meminfo").read_text()
        m = re.search(r"MemTotal:\s+(\d+)\s+kB", mem)
        if m:
            info["ram_gib"] = round(int(m.group(1)) / (1024 * 1024), 1)
    except Exception:
        pass
    return info


def parse_twindragon_run(stderr: str) -> dict:
    out: dict = {}
    # Match CPU or GPU stats line:
    # [Prefill: 128 tok (942.9 tok/s) | Decode: 64 tok (205.3 tok/s) | ...]
    m_pp = re.search(r"Prefill:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s", stderr)
    m_tg = re.search(r"Decode:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s", stderr)
    m_load = re.search(r"Loaded \.fspr checkpoint.*?in\s+([\d.]+)s", stderr)
    if m_pp:
        out["prompt_toks"] = int(m_pp.group(1))
        out["pp_tps"] = float(m_pp.group(2))
    if m_tg:
        out["decode_toks"] = int(m_tg.group(1))
        out["tg_tps"] = float(m_tg.group(2))
    if m_load:
        out["load_s"] = float(m_load.group(1))
    return out


def parse_llama_bench(stdout: str) -> dict:
    try:
        rows = json.loads(stdout)
    except Exception:
        return {"raw": stdout[-400:]}
    res: dict = {}
    for row in rows:
        n_prompt = row.get("n_prompt", 0)
        n_gen = row.get("n_gen", 0)
        avg_ts = float(row.get("avg_ts", 0.0))
        if n_prompt > 0 and n_gen == 0:
            res[f"pp{n_prompt}_tps"] = round(avg_ts, 2)
        elif n_gen > 0 and n_prompt == 0:
            res[f"tg{n_gen}_tps"] = round(avg_ts, 2)
    return res


def main() -> int:
    bucket = os.environ["SWEEP_BUCKET"]
    inst_type = os.environ["INSTANCE_TYPE"]
    matrix = json.loads((WORK / "matrix.json").read_text())

    inst_cfg = None
    for group in ("phase1_highram", "phase1a_x86", "phase1b_arm", "phase1_4xl"):
        for item in matrix.get(group, []):
            if item["instance_type"] == inst_type:
                inst_cfg = item
                break
    if not inst_cfg:
        raise RuntimeError(f"Unknown instance_type {inst_type} in matrix.json")

    status_key = f"status/cpu_{inst_type}.json"
    result_key = f"results/cpu/{inst_type}.json"
    cpu_info = detect_cpu_info()

    result: dict = {
        "instance_type": inst_type,
        "label": inst_cfg["label"],
        "started_at": ts(),
        "cpu_info": cpu_info,
        "microkernels": {},
        "train_cpu": {},
        "models": {},
    }
    s3_upload_json(bucket, status_key, {"state": "building", "updated_at": ts(), "cpu_info": cpu_info})

    # 1. Build Twindragon natively for this CPU (AVX-512 on x86_64, NEON+sdot/i8mm on Graviton3/4)
    env = os.environ.copy()
    env["PATH"] = f"/root/.cargo/bin:{env.get('PATH', '')}"
    env["RUSTFLAGS"] = "-C target-cpu=native"

    t0 = time.time()
    rc, out, err = run_capture(
        ["cargo", "build", "--release", "-p", "twindragon-runtime", "-p", "twindragon-cli", "-p", "twindragon-train"],
        cwd=SRC_DIR,
        env=env,
    )
    if rc != 0:
        result["build_error"] = err[-2000:]
        s3_upload_json(bucket, result_key, result)
        s3_upload_json(bucket, status_key, {"state": "failed:cargo_build", "updated_at": ts()})
        return 1
    result["twindragon_build_s"] = round(time.time() - t0, 1)

    bin_rt = SRC_DIR / "target" / "release" / "twindragon-runtime"
    bin_cli = SRC_DIR / "target" / "release" / "twindragon-cli"
    bin_train = SRC_DIR / "target" / "release" / "twindragon-train"

    # 2. Build upstream llama.cpp natively (reuse if already built on interactive dev box)
    t0 = time.time()
    bin_lbench = LLAMA_DIR / "build" / "bin" / "llama-bench"
    if bin_lbench.exists():
        rc, err = 0, ""
    else:
        if not LLAMA_DIR.exists():
            rc, out, err = run_capture(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(LLAMA_DIR)])
        else:
            rc, err = 0, ""
        if rc == 0:
            rc, out, err = run_capture([
                "cmake", "-S", str(LLAMA_DIR), "-B", str(LLAMA_DIR / "build"),
                "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF",
            ])
        if rc == 0:
            rc, out, err = run_capture([
                "cmake", "--build", str(LLAMA_DIR / "build"),
                "--target", "llama-bench", "-j", str(os.cpu_count() or 16),
            ])
    result["llamacpp_ok"] = (rc == 0 and bin_lbench.exists())
    result["llamacpp_build_s"] = round(time.time() - t0, 1)
    if not result["llamacpp_ok"]:
        result["llamacpp_err"] = err[-1000:]

    # 3. Microkernel & CPU Training benchmarks
    s3_upload_json(bucket, status_key, {"state": "bench:microkernels", "updated_at": ts()})
    rc, out, err = run_capture([str(bin_cli), "speed"], cwd=SRC_DIR, timeout=300)
    result["microkernels"] = {"ok": rc == 0, "stdout": out[-6000:]}

    rc, out, err = run_capture([str(bin_train), "--algo-steps", "100", "--lm-steps", "120"], cwd=SRC_DIR, timeout=600)
    result["train_cpu"] = {"ok": rc == 0, "stdout": out[-6000:]}
    s3_upload_json(bucket, result_key, result)

    # 4. Pull cache manifest from S3
    manifest_path = WORK / "cache_manifest.json"
    s3_download(bucket, "status/cache_manifest.json", manifest_path)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": {}}

    prompt_128 = matrix["prompt_128"]
    threads_list = inst_cfg["threads"]
    model_by_key = {m["key"]: m for m in matrix["models"]}

    for mkey in inst_cfg["models"]:
        m_cfg = model_by_key[mkey]
        s3_upload_json(bucket, status_key, {"state": f"bench:{mkey}", "updated_at": ts()})
        m_res: dict = {"feldspar": {}, "llamacpp": {}}
        m_dir = MODEL_CACHE / mkey
        m_dir.mkdir(parents=True, exist_ok=True)

        # Download tokenizer (reuse if already cached locally)
        tok_local = m_dir / "tokenizer.json"
        if not tok_local.exists():
            s3_download(bucket, f"cache/hf/{mkey}/tokenizer.json", tok_local)

        # Pick thread counts: full sweep for smaller models; peak thread count(s) for 235B
        t_sweep = (
            threads_list
            if mkey != "qwen3-235b-a22b"
            else ([t for t in threads_list if t >= 32] or [threads_list[-1]])
        )
        n_gen = 64 if mkey != "qwen3-235b-a22b" else 32

        # 4A. Twindragon profiles
        for prof in m_cfg["profiles"]:
            fspr_key = f"cache/fspr/{mkey}/{mkey}-{prof}.fspr"
            fspr_local = m_dir / f"{mkey}-{prof}.fspr"
            if not fspr_local.exists() and not s3_download(bucket, fspr_key, fspr_local):
                print(f"[WARN] Missing s3://{bucket}/{fspr_key}, skipping", flush=True)
                continue
            prof_rows = []
            for nt in t_sweep:
                rc, out, err = run_capture(
                    [
                        str(bin_rt), "run", str(fspr_local),
                        "--tokenizer", str(tok_local),
                        "--prompt", prompt_128,
                        "--max-tokens", str(n_gen),
                        "--temp", "0",
                        "--kv", "i8",
                        "--threads", str(nt),
                    ],
                    timeout=1800,
                )
                parsed = parse_twindragon_run(err)
                prof_rows.append({
                    "threads": nt,
                    "ok": rc == 0,
                    "size_gib": round(fspr_local.stat().st_size / (1024.0 ** 3), 3),
                    **parsed,
                    "sample": out.strip()[:160],
                    "stderr_tail": err.strip()[-240:],
                })
                print(f"  [Twindragon {inst_type}] {mkey} {prof} t={nt}: {parsed}", flush=True)
            m_res["feldspar"][prof] = prof_rows
            fspr_local.unlink(missing_ok=True)
            result["models"][mkey] = m_res
            s3_upload_json(bucket, result_key, result)

        # 4B. llama.cpp GGUF baselines
        if result["llamacpp_ok"]:
            gguf_entries = manifest.get("models", {}).get(mkey, {}).get("gguf", [])
            for g in gguf_entries:
                pat = g["pattern"]
                if mkey == "qwen3-235b-a22b" and pat.upper() == "Q4_K_M" and inst_cfg.get("ram_gib", 0) < 160:
                    m_res["llamacpp"][pat] = [{"ok": False, "skipped": "exceeds_128gib_ram (~142 GiB)"}]
                    result["models"][mkey] = m_res
                    s3_upload_json(bucket, result_key, result)
                    continue
                g_dir = m_dir / "gguf" / pat
                if not s3_sync_prefix(bucket, f"cache/gguf/{mkey}/{pat}/", g_dir):
                    continue
                gguf_files = sorted(g_dir.glob("*.gguf"))
                if not gguf_files:
                    continue
                entry_gguf = gguf_files[0]
                tot_gib = round(sum(f.stat().st_size for f in gguf_files) / (1024.0 ** 3), 3)
                g_rows = []
                for nt in t_sweep:
                    rc, out, err = run_capture(
                        [
                            str(bin_lbench),
                            "-m", str(entry_gguf),
                            "-ngl", "0",
                            "-p", "128",
                            "-n", str(n_gen),
                            "-t", str(nt),
                            "-r", "2" if mkey != "qwen3-235b-a22b" else "1",
                            "-o", "json",
                        ],
                        timeout=1800,
                    )
                    parsed = parse_llama_bench(out) if rc == 0 else {"err": err[-300:]}
                    g_rows.append({"threads": nt, "ok": rc == 0, "size_gib": tot_gib, **parsed})
                    print(f"  [llama.cpp {inst_type}] {mkey} {pat} t={nt}: {parsed}", flush=True)
                m_res["llamacpp"][pat] = g_rows
                shutil.rmtree(g_dir, ignore_errors=True)
                result["models"][mkey] = m_res
                s3_upload_json(bucket, result_key, result)

        shutil.rmtree(m_dir, ignore_errors=True)

    result["finished_at"] = ts()
    s3_upload_json(bucket, result_key, result)
    s3_upload_json(bucket, status_key, {"state": "done", "finished_at": ts()})
    print(f"[{ts()}] CPU sweep complete on {inst_type}!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
