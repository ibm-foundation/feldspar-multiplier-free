#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Launch AWS EC2 r8a.24xlarge (Zen 5 AVX-512) and r8g.24xlarge (Graviton4 NEON)
to test and benchmark Td-24 and Td-600 CPU runtime kernels, then pull JSON results locally."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

SCRIPT_DIR = Path(__file__).resolve().parent
SWEEP_DIR = SCRIPT_DIR.parent
REPO_ROOT = SWEEP_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import run_sweep  # noqa: E402


def upload_fresh_code(s3, bucket: str) -> None:
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tar_path = Path(tf.name)
    # Archive working tree (Cargo.toml, crates/, cuda/, metal/) including uncommitted kernel upgrades
    subprocess.run(
        ["tar", "-czf", str(tar_path), "Cargo.toml", "Cargo.lock", "crates", "cuda", "metal"],
        cwd=str(REPO_ROOT),
        check=True,
    )
    s3.upload_file(str(tar_path), bucket, "code/twindragon-src.tar.gz")
    s3.upload_file(str(SCRIPT_DIR / "worker_polytope_cpu.py"), bucket, "code/scripts/worker_polytope_cpu.py")
    tar_path.unlink(missing_ok=True)
    print(f"[OK] Uploaded fresh source + worker_polytope_cpu.py to s3://{bucket}/code/", flush=True)


def wait_for_instance(ec2, s3, bucket: str, iid: str, inst_type: str, out_path: Path, timeout_s: int = 3600) -> bool:
    result_key = f"results/cpu_polytope/{inst_type}.json"
    status_key = f"status/cpu_polytope_{inst_type}.json"
    t0 = time.time()
    last_state = ""
    while time.time() - t0 < timeout_s:
        # Check S3 status
        try:
            st = json.loads(s3.get_object(Bucket=bucket, Key=status_key)["Body"].read().decode())
            if st.get("state") != last_state:
                last_state = st.get("state", "")
                print(f"[{inst_type} {int(time.time()-t0)}s] status={last_state}", flush=True)
            if last_state == "done":
                out_path.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, result_key, str(out_path))
                print(f"[{inst_type}] DONE -> {out_path}", flush=True)
                return True
        except ClientError:
            pass
        # Check EC2 instance state
        resp = ec2.describe_instances(InstanceIds=[iid])
        ec2_state = resp["Reservations"][0]["Instances"][0]["State"]["Name"]
        if ec2_state in ("terminated", "stopped", "shutting-down"):
            print(f"[{inst_type}] EC2 state={ec2_state}; downloading partial/final result...", flush=True)
            try:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, result_key, str(out_path))
                return True
            except ClientError:
                return False
        time.sleep(20)
    return False


def main() -> int:
    cfg = run_sweep.load_matrix()
    region = cfg["region"]
    bucket = cfg["bucket"]
    s3 = boto3.client("s3", region_name=region)
    ec2 = boto3.client("ec2", region_name=region)
    ssm = boto3.client("ssm", region_name=region)

    upload_fresh_code(s3, bucket)

    targets = [
        ("r8a.24xlarge", "amd64", "twindragon-polytope-zen5"),
        ("r8g.24xlarge", "arm64", "twindragon-polytope-g4"),
    ]
    out_dir = SWEEP_DIR / "results" / "cpu_polytope"

    # Try Spot for both in parallel first; if quota/capacity blocks, fall back to sequential On-Demand
    launched = []
    for inst_type, arch, name in targets:
        # Clear stale S3 status/result keys
        for k in (f"status/cpu_polytope_{inst_type}.json", f"results/cpu_polytope/{inst_type}.json"):
            try:
                s3.delete_object(Bucket=bucket, Key=k)
            except Exception:
                pass

    # Launch Spot in parallel; if second fails with VcpuLimitExceeded, wait for first then launch second
    for inst_type, arch, name in targets:
        iid = None
        for market in ("spot", "on-demand"):
            try:
                iid = run_sweep.launch_linux(
                    ec2, ssm, cfg,
                    name=name,
                    instance_type=inst_type,
                    arch=arch,
                    ebs_gb=180,
                    worker_script="worker_polytope_cpu.py",
                    log_name=f"polytope_{inst_type}",
                    watchdog_minutes=90,
                    extra_env={"INSTANCE_TYPE": inst_type},
                    ebs_iops=4000,
                    ebs_throughput=400,
                    market=market,
                )
                print(f"[LAUNCHED] {inst_type} ({market}) -> {iid}", flush=True)
                launched.append((iid, inst_type))
                break
            except Exception as e:
                print(f"[WARN] {inst_type} ({market}) failed: {e}", flush=True)
        if iid is None and launched:
            # Wait for earlier instance to finish freeing vCPUs, then retry on-demand
            prev_iid, prev_type = launched[-1]
            wait_for_instance(ec2, s3, bucket, prev_iid, prev_type, out_dir / f"{prev_type}.json")
            iid = run_sweep.launch_linux(
                ec2, ssm, cfg,
                name=name,
                instance_type=inst_type,
                arch=arch,
                ebs_gb=180,
                worker_script="worker_polytope_cpu.py",
                log_name=f"polytope_{inst_type}",
                watchdog_minutes=90,
                extra_env={"INSTANCE_TYPE": inst_type},
                ebs_iops=4000,
                ebs_throughput=400,
                market="on-demand",
            )
            print(f"[LAUNCHED] {inst_type} (on-demand after wait) -> {iid}", flush=True)
            launched.append((iid, inst_type))

    for iid, inst_type in launched:
        out_p = out_dir / f"{inst_type}.json"
        if not out_p.exists():
            wait_for_instance(ec2, s3, bucket, iid, inst_type, out_p)

    print("[ALL CPU POLYTOPE BENCHMARKS COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
