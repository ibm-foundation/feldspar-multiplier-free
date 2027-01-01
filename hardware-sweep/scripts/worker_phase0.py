#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Phase 0 On-Instance Worker: Pre-Quantize & Cache Models + GGUFs + WikiText-2 to S3.

Runs inside an EC2 Spot instance (e.g. c8i.16xlarge with 1.1 TB gp3 EBS):
  - Idempotent: checks S3 before downloading/quantizing each artifact (Spot-preemption safe!).
  - Streams each model one at a time, uploads .fspr + tokenizer.json + matching GGUFs to S3,
    then immediately deletes local BF16/GGUF scratch so EBS never fills.
  - Emits phase0_core3.done.json as soon as Core 3 models (0.6B, OLMoE, 30B-A3B) finish,
    so Phase 1A + Phase 3 Mac hosts can launch immediately while Qwen3-235B-A22B continues!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/mnt/work")
SRC_DIR = WORK / "feldspar"
SCRATCH = WORK / "scratch"


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"[{ts()}] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=check)


def s3_exists(bucket: str, key: str) -> bool:
    r = subprocess.run(
        ["aws", "s3api", "head-object", "--bucket", bucket, "--key", key],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return r.returncode == 0


def s3_upload(local_path: Path, bucket: str, key: str) -> None:
    run(["aws", "s3", "cp", str(local_path), f"s3://{bucket}/{key}", "--only-show-errors"])


def write_status(bucket: str, name: str, payload: dict) -> None:
    p = WORK / f"{name}.json"
    p.write_text(json.dumps(payload, indent=2))
    s3_upload(p, bucket, f"status/{name}.json")


def ensure_wikitext2(bucket: str) -> None:
    key = "cache/wikitext-2-raw/wiki.test.raw"
    if s3_exists(bucket, key):
        print(f"[SKIP] s3://{bucket}/{key} already cached", flush=True)
        return
    wt_dir = SCRATCH / "wt2"
    wt_dir.mkdir(parents=True, exist_ok=True)
    zip_path = wt_dir / "wikitext-2-raw-v1.zip"
    run(["curl", "-fsSL", "-o", str(zip_path), "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"])
    run(["unzip", "-o", str(zip_path), "-d", str(wt_dir)])
    s3_upload(wt_dir / "wikitext-2-raw" / "wiki.test.raw", bucket, key)
    shutil.rmtree(wt_dir, ignore_errors=True)


def download_and_upload_ggufs(bucket: str, model: dict) -> list[dict]:
    from huggingface_hub import HfApi, hf_hub_download

    mkey = model["key"]
    gguf_repo = model["gguf_repo"]
    patterns = model["gguf_patterns"]
    api = HfApi()
    files = api.list_repo_files(gguf_repo)
    uploaded: list[dict] = []

    for pat in patterns:
        pat_l = pat.lower()
        # Match either single file (*{pat}.gguf) or split shards in subdir ({pat}/*-00001-of-*.gguf)
        matched = [
            f for f in files
            if f.lower().endswith(".gguf")
            and (
                pat_l in Path(f).name.lower()
                or any(part.lower() == pat_l for part in Path(f).parts[:-1])
            )
            and "mmproj" not in f.lower()
            and "imatrix" not in f.lower()
        ]
        # Prefer exact quantization match (avoid Q4_K_M matching IQ4_K_M or UD-Q4_K_XL)
        exact = [
            f for f in matched
            if (f"-{pat_l}.gguf" in Path(f).name.lower())
            or (f"-{pat_l}-" in Path(f).name.lower())
            or (f"_{pat_l}." in Path(f).name.lower())
        ]
        if exact:
            matched = exact
        matched.sort()
        if not matched:
            print(f"[WARN] No GGUF matched {pat} in {gguf_repo}", flush=True)
            continue

        # If split shards exist for multiple variants, pick the first prefix group
        first_parent = str(Path(matched[0]).parent)
        matched = [f for f in matched if str(Path(f).parent) == first_parent]

        dl_dir = SCRATCH / "gguf" / mkey / pat
        dl_dir.mkdir(parents=True, exist_ok=True)
        shard_keys = []
        total_bytes = 0
        for fname in matched:
            s3_key = f"cache/gguf/{mkey}/{pat}/{Path(fname).name}"
            if s3_exists(bucket, s3_key):
                print(f"[SKIP] s3://{bucket}/{s3_key} already cached", flush=True)
                shard_keys.append(s3_key)
                continue
            print(f"[{ts()}] Downloading {gguf_repo}/{fname} ...", flush=True)
            local = Path(hf_hub_download(repo_id=gguf_repo, filename=fname, local_dir=str(dl_dir)))
            total_bytes += local.stat().st_size
            s3_upload(local, bucket, s3_key)
            shard_keys.append(s3_key)
            local.unlink(missing_ok=True)
        shutil.rmtree(dl_dir, ignore_errors=True)
        uploaded.append({
            "pattern": pat,
            "repo": gguf_repo,
            "files": shard_keys,
            "entry": shard_keys[0],
        })
    return uploaded


def process_model(bucket: str, bin_rt: Path, model: dict, threads: int) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    mkey = model["key"]
    hf_repo = model["hf_repo"]
    t_start = time.time()
    rec = {"key": mkey, "hf_repo": hf_repo, "fspr": [], "gguf": [], "ok": True}

    # 1. Check which .fspr profiles still need quantizing
    missing_profiles = []
    for prof in model["profiles"]:
        s3_key = f"cache/fspr/{mkey}/{mkey}-{prof}.fspr"
        if s3_exists(bucket, s3_key):
            print(f"[SKIP] s3://{bucket}/{s3_key} already cached", flush=True)
            rec["fspr"].append({"profile": prof, "s3_key": s3_key, "cached": True})
        else:
            missing_profiles.append(prof)

    tok_key = f"cache/hf/{mkey}/tokenizer.json"
    cfg_key = f"cache/hf/{mkey}/config.json"

    if missing_profiles or not s3_exists(bucket, tok_key):
        hf_dir = SCRATCH / "hf" / mkey
        hf_dir.mkdir(parents=True, exist_ok=True)
        if missing_profiles:
            print(f"[{ts()}] Downloading BF16 HF weights for {hf_repo} -> {hf_dir}", flush=True)
            snapshot_download(
                repo_id=hf_repo,
                local_dir=str(hf_dir),
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "*.safetensors",
                    "*.safetensors.index.json",
                ],
            )
            if (hf_dir / "tokenizer.json").exists() and not s3_exists(bucket, tok_key):
                s3_upload(hf_dir / "tokenizer.json", bucket, tok_key)
            if (hf_dir / "config.json").exists() and not s3_exists(bucket, cfg_key):
                s3_upload(hf_dir / "config.json", bucket, cfg_key)

            for prof in missing_profiles:
                out_fspr = SCRATCH / f"{mkey}-{prof}.fspr"
                s3_key = f"cache/fspr/{mkey}/{mkey}-{prof}.fspr"
                tq0 = time.time()
                run([
                    str(bin_rt),
                    "quantize",
                    str(hf_dir),
                    "--out",
                    str(out_fspr),
                    "--profile",
                    prof,
                    "--threads",
                    str(threads),
                ])
                q_s = time.time() - tq0
                sz_gib = out_fspr.stat().st_size / (1024.0 ** 3)
                print(f"[{ts()}] Quantized {mkey}-{prof}.fspr ({sz_gib:.2f} GiB) in {q_s:.1f}s -> uploading to S3", flush=True)
                s3_upload(out_fspr, bucket, s3_key)
                out_fspr.unlink(missing_ok=True)
                rec["fspr"].append({
                    "profile": prof,
                    "s3_key": s3_key,
                    "size_gib": round(sz_gib, 3),
                    "quant_s": round(q_s, 1),
                })
        else:
            local_tok = Path(hf_hub_download(repo_id=hf_repo, filename="tokenizer.json", local_dir=str(hf_dir)))
            s3_upload(local_tok, bucket, tok_key)
        shutil.rmtree(hf_dir, ignore_errors=True)

    # 2. Download & upload matching llama.cpp GGUFs
    rec["gguf"] = download_and_upload_ggufs(bucket, model)
    rec["elapsed_s"] = round(time.time() - t_start, 1)
    return rec


def main() -> int:
    bucket = os.environ["SWEEP_BUCKET"]
    matrix = json.loads((WORK / "matrix.json").read_text())
    threads = os.cpu_count() or 32

    write_status(bucket, "phase0", {"state": "building", "started_at": ts(), "cpus": threads})

    # Build twindragon-runtime release with native AVX-512
    env = os.environ.copy()
    env["PATH"] = f"/root/.cargo/bin:{env.get('PATH', '')}"
    env["RUSTFLAGS"] = "-C target-cpu=native"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    run(["cargo", "build", "--release", "-p", "twindragon-runtime"], cwd=SRC_DIR, env=env)
    bin_rt = SRC_DIR / "target" / "release" / "twindragon-runtime"

    SCRATCH.mkdir(parents=True, exist_ok=True)
    ensure_wikitext2(bucket)

    manifest = {"started_at": ts(), "models": {}}
    core3_keys = {"qwen3-0.6b", "olmoe", "qwen3-30b-a3b"}
    core3_announced = False

    for model in matrix["models"]:
        mkey = model["key"]
        write_status(bucket, "phase0", {"state": f"processing:{mkey}", "updated_at": ts(), "completed": list(manifest["models"].keys())})
        try:
            rec = process_model(bucket, bin_rt, model, threads)
        except Exception as e:
            rec = {"key": mkey, "ok": False, "error": str(e)}
            print(f"[ERROR] Failed {mkey}: {e}", flush=True)
        manifest["models"][mkey] = rec
        write_status(bucket, "cache_manifest", manifest)

        if not core3_announced and core3_keys.issubset(manifest["models"].keys()):
            core3_announced = True
            write_status(bucket, "phase0_core3", {"state": "done", "finished_at": ts(), "models": {k: manifest["models"][k] for k in core3_keys}})

    manifest["finished_at"] = ts()
    write_status(bucket, "cache_manifest", manifest)
    write_status(bucket, "phase0", {"state": "done", "finished_at": ts(), "models": list(manifest["models"].keys())})
    print(f"[{ts()}] Phase 0 complete!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
