#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Phase 3 On-Instance Worker: Apple Silicon Dedicated Host Benchmark (mac-m4pro.metal & mac2.metal).

Benchmarks natively compiled `twindragon-runtime` (Metal GPU `--gpu` AND Apple AMX/NEON CPU),
`twindragon-cli`, `twindragon-train`, and upstream `llama.cpp` (`-ngl 99` Metal AND `-ngl 0` CPU)
across Qwen3-0.6B, OLMoE-1B-7B, and Qwen3-30B-A3B, streaming incremental JSON to S3.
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

WORK = Path(os.environ.get("SWEEP_WORK", "/Users/ec2-user/work"))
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


def detect_mac_info() -> dict:
    info: dict = {"arch": platform.machine(), "macos": platform.mac_ver()[0], "cpus": os.cpu_count()}
    for k, sysctl_key in [
        ("chip", "machdep.cpu.brand_string"),
        ("mem_bytes", "hw.memsize"),
        ("perf_cores", "hw.perflevel0.physicalcpu"),
        ("eff_cores", "hw.perflevel1.physicalcpu"),
    ]:
        try:
            v = subprocess.check_output(["sysctl", "-n", sysctl_key], text=True).strip()
            info[k] = int(v) if v.isdigit() else v
        except Exception:
            pass
    if isinstance(info.get("mem_bytes"), int):
        info["ram_gib"] = round(info["mem_bytes"] / (1024 ** 3), 1)
    return info


def parse_twindragon_run(stderr: str) -> dict:
    out: dict = {}
    m_pp = re.search(r"Prefill:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s", stderr)
    m_tg = re.search(r"Decode:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s", stderr)
    m_gpu = re.search(r"([\d.]+)\s*ms\s*GPU\s*kernel", stderr)
    m_load = re.search(r"Loaded \.fspr checkpoint.*?in\s+([\d.]+)s", stderr)
    if m_pp:
        out["prompt_toks"] = int(m_pp.group(1))
        out["pp_tps"] = float(m_pp.group(2))
    if m_tg:
        out["decode_toks"] = int(m_tg.group(1))
        out["tg_tps"] = float(m_tg.group(2))
    if m_gpu:
        ms = float(m_gpu.group(1))
        out["decode_gpu_ms"] = ms
        if ms > 0:
            out["decode_gpu_tps"] = round(1000.0 / ms, 1)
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

    inst_cfg = next((x for x in matrix["phase3_mac"] if x["instance_type"] == inst_type), None)
    if not inst_cfg:
        raise RuntimeError(f"Unknown mac instance_type {inst_type}")

    status_key = f"status/mac_{inst_type}.json"
    result_key = f"results/mac/{inst_type}.json"
    mac_info = detect_mac_info()

    # Raise Metal wired memory limit if configured
    wired_mb = inst_cfg.get("wired_limit_mb")
    if wired_mb:
        subprocess.run(["sudo", "sysctl", f"iogpu.wired_limit_mb={wired_mb}"], check=False)

    result: dict = {
        "instance_type": inst_type,
        "label": inst_cfg["label"],
        "started_at": ts(),
        "mac_info": mac_info,
        "microkernels": {},
        "train_cpu": {},
        "models": {},
    }
    s3_upload_json(bucket, status_key, {"state": "building", "updated_at": ts(), "mac_info": mac_info})

    env = os.environ.copy()
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    env["PATH"] = f"{cargo_bin}:/opt/homebrew/bin:/usr/local/bin:{env.get('PATH', '')}"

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

    # Build upstream llama.cpp with Metal + Apple Accelerate (AMX)
    t0 = time.time()
    if not LLAMA_DIR.exists():
        run_capture(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(LLAMA_DIR)], env=env)
    rc, out, err = run_capture([
        "cmake", "-S", str(LLAMA_DIR), "-B", str(LLAMA_DIR / "build"),
        "-DCMAKE_BUILD_TYPE=Release", "-DGGML_METAL=ON", "-DGGML_ACCELERATE=ON", "-DLLAMA_CURL=OFF",
    ], env=env)
    if rc == 0:
        rc, out, err = run_capture([
            "cmake", "--build", str(LLAMA_DIR / "build"),
            "--target", "llama-bench", "-j", str(os.cpu_count() or 8),
        ], env=env)
    bin_lbench = LLAMA_DIR / "build" / "bin" / "llama-bench"
    result["llamacpp_ok"] = (rc == 0 and bin_lbench.exists())
    result["llamacpp_build_s"] = round(time.time() - t0, 1)
    if not result["llamacpp_ok"]:
        result["llamacpp_err"] = err[-1000:]

    # Microkernel + CPU training
    s3_upload_json(bucket, status_key, {"state": "bench:microkernels", "updated_at": ts()})
    rc, out, err = run_capture([str(bin_cli), "speed"], cwd=SRC_DIR, env=env, timeout=300)
    result["microkernels"] = {"ok": rc == 0, "stdout": out[-6000:]}
    rc, out, err = run_capture([str(bin_train), "--algo-steps", "100", "--lm-steps", "120"], cwd=SRC_DIR, env=env, timeout=600)
    result["train_cpu"] = {"ok": rc == 0, "stdout": out[-6000:]}
    s3_upload_json(bucket, result_key, result)

    manifest_path = WORK / "cache_manifest.json"
    s3_download(bucket, "status/cache_manifest.json", manifest_path)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": {}}

    prompt_128 = matrix["prompt_128"]
    threads_list = inst_cfg["threads"]
    is_m1_16g = (inst_cfg["ram_gib"] <= 16)
    model_by_key = {m["key"]: m for m in matrix["models"]}

    for mkey in inst_cfg["models"]:
        m_cfg = model_by_key[mkey]
        profiles = m_cfg["mac_m1_profiles"] if is_m1_16g else m_cfg["profiles"]
        if not profiles:
            continue
        s3_upload_json(bucket, status_key, {"state": f"bench:{mkey}", "updated_at": ts()})
        m_res: dict = {"twindragon_gpu": {}, "feldspar_cpu": {}, "llamacpp_gpu": {}, "llamacpp_cpu": {}}
        m_dir = MODEL_CACHE / mkey
        m_dir.mkdir(parents=True, exist_ok=True)
        tok_local = m_dir / "tokenizer.json"
        s3_download(bucket, f"cache/hf/{mkey}/tokenizer.json", tok_local)

        for prof in profiles:
            fspr_key = f"cache/fspr/{mkey}/{mkey}-{prof}.fspr"
            fspr_local = m_dir / f"{mkey}-{prof}.fspr"
            if not s3_download(bucket, fspr_key, fspr_local):
                continue
            sz_gib = round(fspr_local.stat().st_size / (1024.0 ** 3), 3)

            # Metal GPU run
            rc, out, err = run_capture(
                [
                    str(bin_rt), "run", str(fspr_local),
                    "--tokenizer", str(tok_local),
                    "--prompt", prompt_128,
                    "--max-tokens", "64",
                    "--temp", "0",
                    "--gpu",
                ],
                env=env,
                timeout=900,
            )
            m_res["twindragon_gpu"][prof] = {
                "ok": rc == 0,
                "size_gib": sz_gib,
                **parse_twindragon_run(err),
                "sample": out.strip()[:160],
                "stderr_tail": err.strip()[-240:],
            }
            print(f"  [Twindragon Metal {inst_type}] {mkey} {prof}: {m_res['twindragon_gpu'][prof]}", flush=True)

            # CPU thread sweep (skip 1T on 30B-A3B M1 to keep snappy)
            cpu_rows = []
            for nt in threads_list:
                if mkey == "qwen3-30b-a3b" and nt < 4:
                    continue
                rc, out, err = run_capture(
                    [
                        str(bin_rt), "run", str(fspr_local),
                        "--tokenizer", str(tok_local),
                        "--prompt", prompt_128,
                        "--max-tokens", "64",
                        "--temp", "0",
                        "--kv", "i8",
                        "--threads", str(nt),
                    ],
                    env=env,
                    timeout=900,
                )
                cpu_rows.append({"threads": nt, "ok": rc == 0, "size_gib": sz_gib, **parse_twindragon_run(err)})
            m_res["feldspar_cpu"][prof] = cpu_rows
            fspr_local.unlink(missing_ok=True)
            result["models"][mkey] = m_res
            s3_upload_json(bucket, result_key, result)

        # llama.cpp Metal + CPU baselines
        if result["llamacpp_ok"]:
            allowed_ggufs = m_cfg["mac_m1_gguf"] if is_m1_16g else m_cfg["gguf_patterns"]
            gguf_entries = manifest.get("models", {}).get(mkey, {}).get("gguf", [])
            for g in gguf_entries:
                pat = g["pattern"]
                if pat not in allowed_ggufs:
                    continue
                g_dir = m_dir / "gguf" / pat
                if not s3_sync_prefix(bucket, f"cache/gguf/{mkey}/{pat}/", g_dir):
                    continue
                gguf_files = sorted(g_dir.glob("*.gguf"))
                if not gguf_files:
                    continue
                entry_gguf = gguf_files[0]
                tot_gib = round(sum(f.stat().st_size for f in gguf_files) / (1024.0 ** 3), 3)

                # Metal (-ngl 99)
                rc, out, err = run_capture(
                    [str(bin_lbench), "-m", str(entry_gguf), "-ngl", "99", "-p", "128", "-n", "64", "-r", "3", "-o", "json"],
                    env=env,
                    timeout=900,
                )
                m_res["llamacpp_gpu"][pat] = {"ok": rc == 0, "size_gib": tot_gib, **(parse_llama_bench(out) if rc == 0 else {"err": err[-300:]})}

                # CPU (-ngl 0) at peak perf threads
                max_t = threads_list[-1]
                rc, out, err = run_capture(
                    [str(bin_lbench), "-m", str(entry_gguf), "-ngl", "0", "-p", "128", "-n", "64", "-t", str(max_t), "-r", "2", "-o", "json"],
                    env=env,
                    timeout=900,
                )
                m_res["llamacpp_cpu"][pat] = {"threads": max_t, "ok": rc == 0, "size_gib": tot_gib, **(parse_llama_bench(out) if rc == 0 else {"err": err[-300:]})}

                shutil.rmtree(g_dir, ignore_errors=True)
                result["models"][mkey] = m_res
                s3_upload_json(bucket, result_key, result)

        shutil.rmtree(m_dir, ignore_errors=True)

    result["finished_at"] = ts()
    s3_upload_json(bucket, result_key, result)
    s3_upload_json(bucket, status_key, {"state": "done", "finished_at": ts()})
    print(f"[{ts()}] Apple Silicon sweep complete on {inst_type}!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
