#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Interactive Single-Box Optimization Harness (zero inbound ports, IMDSv2, S3 job queue, dead-man auto-terminate).

Protocol:
  1. `launch <instance_type>`          — upload current worktree code, launch 1 interactive box with
     `shutdown -h +120` dead-man switch, build Twindragon + llama-bench + sync models from S3, start job poller.
  2. `sync <session_id>`               — upload local `Cargo.toml` + `crates/` to S3 and unpack on box (~2s).
  3. `run <session_id> "<cmd>"`        — execute any test/bench/perf command on the box and stream output.
  4. `terminate <session_id>`          — immediately terminate the box (also cleanable via `teardown.py`).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

SCRIPT_DIR = Path(__file__).resolve().parent
SWEEP_DIR = SCRIPT_DIR.parent
REPO_ROOT = SWEEP_DIR.parent

REGION = "us-east-2"
BUCKET = "feldspar-sweep-000000000000-us-east-2"
SG_NAME = "feldspar-sweep-sg"
PROFILE_NAME = "feldspar-sweep-ec2-profile"
STATE_FILE = SWEEP_DIR / ".dev_box_state.json"


def pack_and_upload_code(s3) -> None:
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "twindragon-src.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for name in ("Cargo.toml", "Cargo.lock", "crates"):
                p = REPO_ROOT / name
                if p.exists():
                    tf.add(p, arcname=name)
        s3.upload_file(str(tar_path), BUCKET, "code/twindragon-src.tar.gz")
        s3.upload_file(str(SWEEP_DIR / "matrix.json"), BUCKET, "code/matrix.json")
        s3.upload_file(str(SCRIPT_DIR / "worker_cpu.py"), BUCKET, "code/scripts/worker_cpu.py")
    print(f"[SYNC] Uploaded Cargo.toml + crates/ + matrix.json + worker_cpu.py to s3://{BUCKET}/code/")


def get_ubuntu_ami(ssm, arch: str) -> str:
    param = f"/aws/service/canonical/ubuntu/server/24.04/stable/current/{arch}/hvm/ebs-gp3/ami-id"
    return ssm.get_parameter(Name=param)["Parameter"]["Value"]


def get_sg_id(ec2) -> str:
    sgs = ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": [SG_NAME]}])["SecurityGroups"]
    if not sgs:
        raise RuntimeError(f"Security group {SG_NAME} not found")
    return sgs[0]["GroupId"]


def make_dev_userdata(inst_type: str, session_id: str, models: list[str], watchdog_minutes: int) -> str:
    fast_models = [m for m in models if m in ("qwen3-0.6b", "olmoe")]
    bg_models = [m for m in models if m not in fast_models]

    def dl_cmds(mlist: list[str]) -> str:
        lines = []
        for m in mlist:
            lines.append(f'mkdir -p /mnt/work/models/{m}')
            lines.append(f'aws s3 cp "s3://{BUCKET}/cache/hf/{m}/tokenizer.json" "/mnt/work/models/{m}/tokenizer.json" --only-show-errors || true')
            lines.append(f'aws s3 sync "s3://{BUCKET}/cache/fspr/{m}/" "/mnt/work/models/{m}/" --only-show-errors || true')
            lines.append(f'aws s3 sync "s3://{BUCKET}/cache/gguf/{m}/" "/mnt/work/models/{m}/" --only-show-errors || true')
        return "\n".join(lines)

    fast_dl = dl_cmds(fast_models)
    bg_dl = dl_cmds(bg_models)

    return f"""#!/usr/bin/env bash
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
exec > >(tee -a /var/log/twindragon-dev.log) 2>&1

# Dead-man auto-terminate safety net
shutdown -h +{watchdog_minutes} "Twindragon interactive dev-box watchdog limit reached"

mkdir -p /mnt/work/twindragon /mnt/work/models
cd /mnt/work

apt-get update -y
apt-get install -y build-essential cmake clang pkg-config curl git unzip python3 libcurl4-openssl-dev linux-tools-common || true
apt-get install -y "linux-tools-$(uname -r)" || true

if ! command -v aws >/dev/null 2>&1; then
  ARCH=$(uname -m)
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-${{ARCH}}.zip" -o /tmp/awscliv2.zip
  unzip -q /tmp/awscliv2.zip -d /tmp
  /tmp/aws/install
  rm -rf /tmp/aws /tmp/awscliv2.zip
fi

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="/root/.cargo/bin:$PATH"

aws s3 cp "s3://{BUCKET}/code/twindragon-src.tar.gz" /mnt/work/twindragon-src.tar.gz --only-show-errors
tar -xzf /mnt/work/twindragon-src.tar.gz -C /mnt/work/twindragon
aws s3 cp "s3://{BUCKET}/code/matrix.json" /mnt/work/matrix.json --only-show-errors
aws s3 cp "s3://{BUCKET}/code/scripts/worker_cpu.py" /mnt/work/worker_cpu.py --only-show-errors

# Build Twindragon natively + llama-bench + download fast models in parallel!
(
  cd /mnt/work/twindragon
  RUSTFLAGS="-C target-cpu=native" cargo build --release -p twindragon-runtime -p twindragon-cli -p twindragon-train
) &
PID_FELD=$!

(
  git clone --depth 1 https://github.com/ggml-org/llama.cpp /mnt/work/llama.cpp
  cmake -S /mnt/work/llama.cpp -B /mnt/work/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
  cmake --build /mnt/work/llama.cpp/build --target llama-bench -j $(nproc)
) &
PID_LLAMA=$!

{fast_dl}

# Start large model download in background so we can begin tuning immediately
(
  {bg_dl}
  echo "BG_MODELS_READY $(date -u +%FT%TZ)" > /mnt/work/BG_READY
  aws s3 cp /mnt/work/BG_READY "s3://{BUCKET}/dev/{session_id}/bg_ready.txt" --only-show-errors || true
) &

wait $PID_FELD
wait $PID_LLAMA

# Write S3 job-queue runner
cat > /mnt/work/dev_runner.py << 'PYEOF'
#!/usr/bin/env python3
import json, os, subprocess, time
from pathlib import Path

BUCKET = "{BUCKET}"
SESSION = "{session_id}"
PREFIX = f"dev/{{SESSION}}"

def s3_cp(src, dst):
    return subprocess.run(["aws", "s3", "cp", src, dst, "--only-show-errors"], capture_output=True, text=True)

def s3_rm(uri):
    subprocess.run(["aws", "s3", "rm", uri, "--only-show-errors"], capture_output=True, text=True)

def s3_ls(uri):
    r = subprocess.run(["aws", "s3", "ls", uri], capture_output=True, text=True)
    if r.returncode != 0:
        return []
    out = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            out.append(parts[3])
    return sorted(out)

ready = {{"session": SESSION, "instance_type": "{inst_type}", "ready_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
Path("/mnt/work/ready.json").write_text(json.dumps(ready))
s3_cp("/mnt/work/ready.json", f"s3://{{BUCKET}}/{{PREFIX}}/ready.json")
print("[DEV-RUNNER] Ready and polling S3 queue...", flush=True)

env = os.environ.copy()
env["PATH"] = "/root/.cargo/bin:" + env.get("PATH", "")

while True:
    items = [k for k in s3_ls(f"s3://{{BUCKET}}/{{PREFIX}}/queue/") if k.endswith(".json")]
    for name in items:
        job_id = name[:-5]
        local_q = f"/tmp/job_{{job_id}}.json"
        if s3_cp(f"s3://{{BUCKET}}/{{PREFIX}}/queue/{{name}}", local_q).returncode != 0:
            continue
        s3_rm(f"s3://{{BUCKET}}/{{PREFIX}}/queue/{{name}}")
        job = json.loads(Path(local_q).read_text())
        cmd = job["cmd"]
        timeout = int(job.get("timeout", 1800))
        print(f"[JOB {{job_id}}] $ {{cmd}}", flush=True)
        t0 = time.time()
        try:
            p = subprocess.run(["bash", "-lc", cmd], cwd="/mnt/work/twindragon", env=env, capture_output=True, text=True, timeout=timeout)
            res = {{"job_id": job_id, "rc": p.returncode, "elapsed_s": round(time.time() - t0, 2), "stdout": p.stdout[-120000:], "stderr": p.stderr[-40000:]}}
        except subprocess.TimeoutExpired as e:
            so = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            se = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            res = {{"job_id": job_id, "rc": 124, "elapsed_s": round(time.time() - t0, 2), "stdout": so[-60000:], "stderr": f"TIMEOUT after {{timeout}}s\\n" + se[-20000:]}}
        except Exception as e:
            res = {{"job_id": job_id, "rc": 1, "elapsed_s": round(time.time() - t0, 2), "stdout": "", "stderr": str(e)}}
        out_path = f"/tmp/out_{{job_id}}.json"
        Path(out_path).write_text(json.dumps(res))
        s3_cp(out_path, f"s3://{{BUCKET}}/{{PREFIX}}/out/{{job_id}}.json")
    time.sleep(1.5)
PYEOF

python3 /mnt/work/dev_runner.py
"""


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {}


def save_state(st: dict) -> None:
    STATE_FILE.write_text(json.dumps(st, indent=2))


def run_remote(s3, session_id: str, cmd: str, timeout: int = 1200) -> tuple[int, str, str]:
    job_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    q_key = f"dev/{session_id}/queue/{job_id}.json"
    out_key = f"dev/{session_id}/out/{job_id}.json"
    s3.put_object(Bucket=BUCKET, Key=q_key, Body=json.dumps({"cmd": cmd, "timeout": timeout}).encode())

    deadline = time.time() + timeout + 60
    while time.time() < deadline:
        time.sleep(1.5)
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=out_key)
            data = json.loads(obj["Body"].read().decode())
            return int(data["rc"]), data.get("stdout", ""), data.get("stderr", "")
        except ClientError as e:
            if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
                continue
            raise
    return 124, "", f"Timed out waiting for job {job_id}"


def cmd_launch(args) -> int:
    ec2 = boto3.client("ec2", region_name=REGION)
    ssm = boto3.client("ssm", region_name=REGION)
    s3 = boto3.client("s3", region_name=REGION)

    pack_and_upload_code(s3)
    arch = "arm64" if any(k in args.instance_type for k in ("g.", "g-")) else "amd64"
    ami = get_ubuntu_ami(ssm, arch)
    sg_id = get_sg_id(ec2)

    session_id = f"{args.instance_type.replace('.', '-')}_{int(time.time())}"
    models = args.models.split(",") if args.models else ["qwen3-0.6b", "olmoe", "qwen3-30b-a3b"]
    ud = make_dev_userdata(args.instance_type, session_id, models, args.watchdog)
    ud_b64 = base64.b64encode(ud.encode()).decode()

    resp = ec2.run_instances(
        ImageId=ami,
        InstanceType=args.instance_type,
        MinCount=1,
        MaxCount=1,
        SecurityGroupIds=[sg_id],
        IamInstanceProfile={"Name": PROFILE_NAME},
        InstanceInitiatedShutdownBehavior="terminate",
        MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
        BlockDeviceMappings=[
            {
                "DeviceName": "/dev/sda1",
                "Ebs": {
                    "VolumeSize": args.disk_gb,
                    "VolumeType": "gp3",
                    "Iops": 6000,
                    "Throughput": 750,
                    "DeleteOnTermination": True,
                },
            }
        ],
        UserData=ud_b64,
        TagSpecifications=[
            {
                "ResourceType": "instance",
                "Tags": [
                    {"Key": "Name", "Value": f"twindragon-dev-{args.instance_type}"},
                    {"Key": "Project", "Value": "twindragon-sweep"},
                    {"Key": "Mode", "Value": "interactive-opt"},
                ],
            }
        ],
    )
    iid = resp["Instances"][0]["InstanceId"]
    az = resp["Instances"][0]["Placement"]["AvailabilityZone"]
    save_state({"instance_id": iid, "instance_type": args.instance_type, "session_id": session_id, "az": az})
    print(f"[LAUNCH] Started {args.instance_type} -> {iid} in {az} (session={session_id}, disk={args.disk_gb}GB, watchdog={args.watchdog}m)", flush=True)

    ready_key = f"dev/{session_id}/ready.json"
    t0 = time.time()
    for i in range(180):
        time.sleep(5)
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=ready_key)
            info = json.loads(obj["Body"].read().decode())
            print(f"[READY] {info} in {time.time() - t0:.0f}s!", flush=True)
            return 0
        except ClientError as e:
            if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
                if i % 6 == 5:
                    print(f"  [{int(time.time() - t0)}s] waiting for bootstrap...", flush=True)
                continue
            raise
    print("[ERROR] Bootstrap timed out", file=sys.stderr)
    return 1


def resolve_session(arg_id: str | None) -> tuple[str, str]:
    st = load_state()
    if arg_id and arg_id != "current":
        return arg_id, st.get("instance_id", "")
    if not st.get("session_id"):
        raise RuntimeError("No active dev_box state found")
    return st["session_id"], st["instance_id"]


def cmd_sync(args) -> int:
    s3 = boto3.client("s3", region_name=REGION)
    session_id, _ = resolve_session(args.session_id)
    pack_and_upload_code(s3)
    rc, out, err = run_remote(
        s3,
        session_id,
        f'aws s3 cp "s3://{BUCKET}/code/twindragon-src.tar.gz" /mnt/work/twindragon-src.tar.gz --only-show-errors && '
        f'tar -xzf /mnt/work/twindragon-src.tar.gz -C /mnt/work/twindragon && '
        f'aws s3 cp "s3://{BUCKET}/code/scripts/worker_cpu.py" /mnt/work/worker_cpu.py --only-show-errors && '
        f'echo SYNC_OK',
        timeout=120,
    )
    print(out, end="")
    if err:
        print(err, file=sys.stderr, end="")
    return rc


def cmd_run(args) -> int:
    s3 = boto3.client("s3", region_name=REGION)
    session_id, _ = resolve_session(args.session_id)
    rc, out, err = run_remote(s3, session_id, args.cmd, timeout=args.timeout)
    print(out, end="")
    if err:
        print(err, file=sys.stderr, end="")
    return rc


def cmd_terminate(args) -> int:
    ec2 = boto3.client("ec2", region_name=REGION)
    st = load_state()
    iid = args.instance_id if (args.instance_id and args.instance_id != "current") else st.get("instance_id")
    if not iid:
        print("[TERMINATE] No instance_id to terminate")
        return 0
    ec2.terminate_instances(InstanceIds=[iid])
    print(f"[TERMINATE] Terminated {iid}")
    if STATE_FILE.exists():
        STATE_FILE.unlink()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="sub", required=True)

    p_l = sub.add_parser("launch")
    p_l.add_argument("instance_type")
    p_l.add_argument("--disk-gb", type=int, default=160)
    p_l.add_argument("--watchdog", type=int, default=120)
    p_l.add_argument("--models", default="qwen3-0.6b,olmoe,qwen3-30b-a3b")

    p_s = sub.add_parser("sync")
    p_s.add_argument("session_id", nargs="?", default="current")

    p_r = sub.add_parser("run")
    p_r.add_argument("cmd")
    p_r.add_argument("--session-id", default="current")
    p_r.add_argument("--timeout", type=int, default=1200)

    p_t = sub.add_parser("terminate")
    p_t.add_argument("instance_id", nargs="?", default="current")

    args = ap.parse_args()
    if args.sub == "launch":
        return cmd_launch(args)
    if args.sub == "sync":
        return cmd_sync(args)
    if args.sub == "run":
        return cmd_run(args)
    if args.sub == "terminate":
        return cmd_terminate(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
