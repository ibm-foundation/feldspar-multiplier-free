#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Twindragon Multi-Hardware AWS Sweep Orchestrator.

Launches Spot Linux CPU instances (Phases 0, 1A, 1B) and Apple Silicon Dedicated Hosts
(Phase 3) in us-east-2 with IMDSv2 required, SSM-only access (zero inbound ports),
auto-terminate watchdogs, cheapest-AZ Spot selection, and S3 status monitoring.

Usage:
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/run_sweep.py --phase 0
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/run_sweep.py --phase 1a
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/run_sweep.py --phase 1b
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/run_sweep.py --phase 3
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/run_sweep.py --status
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

SCRIPT_DIR = Path(__file__).resolve().parent
SWEEP_DIR = SCRIPT_DIR.parent


def load_matrix() -> dict:
    return json.loads((SWEEP_DIR / "matrix.json").read_text())


def get_sg_id(ec2, sg_name: str) -> str:
    sgs = ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": [sg_name]}])["SecurityGroups"]
    if not sgs:
        raise RuntimeError(f"Security group {sg_name} not found. Run setup_aws.py first.")
    return sgs[0]["GroupId"]


def get_ubuntu_ami(ssm, arch: str) -> str:
    param = f"/aws/service/canonical/ubuntu/server/24.04/stable/current/{arch}/hvm/ebs-gp3/ami-id"
    return ssm.get_parameter(Name=param)["Parameter"]["Value"]


def get_macos_ami(ec2) -> str:
    # Latest official AWS macOS Sequoia (15) or Sonoma (14) arm64 AMI
    for name_pat in ["amzn-ec2-macos-15.*-arm64*", "amzn-ec2-macos-14.*-arm64*"]:
        imgs = ec2.describe_images(
            Owners=["amazon"],
            Filters=[
                {"Name": "name", "Values": [name_pat]},
                {"Name": "architecture", "Values": ["arm64_mac"]},
                {"Name": "state", "Values": ["available"]},
            ],
        )["Images"]
        if imgs:
            imgs.sort(key=lambda x: x["CreationDate"], reverse=True)
            print(f"[AMI] Selected macOS AMI: {imgs[0]['ImageId']} ({imgs[0]['Name']})")
            return imgs[0]["ImageId"]
    raise RuntimeError("No official arm64_mac AMI found")


def pick_best_spot_az(ec2, instance_type: str) -> tuple[str, float]:
    now = datetime.now(timezone.utc)
    hist = ec2.describe_spot_price_history(
        InstanceTypes=[instance_type],
        ProductDescriptions=["Linux/UNIX"],
        StartTime=now - timedelta(hours=2),
    )["SpotPriceHistory"]
    by_az: dict[str, tuple[datetime, float]] = {}
    for row in hist:
        az = row["AvailabilityZone"]
        ts = row["Timestamp"]
        price = float(row["SpotPrice"])
        if az not in by_az or ts > by_az[az][0]:
            by_az[az] = (ts, price)
    if not by_az:
        # Fallback to any offered AZ
        off = ec2.describe_instance_type_offerings(
            LocationType="availability-zone",
            Filters=[{"Name": "instance-type", "Values": [instance_type]}],
        )["InstanceTypeOfferings"]
        return off[0]["Location"], 0.0
    best_az, (_, best_price) = min(by_az.items(), key=lambda kv: kv[1][1])
    return best_az, best_price


def get_default_subnet_for_az(ec2, az: str) -> str:
    subs = ec2.describe_subnets(
        Filters=[
            {"Name": "availability-zone", "Values": [az]},
            {"Name": "default-for-az", "Values": ["true"]},
        ]
    )["Subnets"]
    if not subs:
        subs = ec2.describe_subnets(Filters=[{"Name": "availability-zone", "Values": [az]}])["Subnets"]
    return subs[0]["SubnetId"]


def make_linux_userdata(
    bucket: str,
    worker_script: str,
    log_name: str,
    watchdog_minutes: int,
    extra_env: dict[str, str],
) -> str:
    env_lines = "\n".join(f'export {k}="{v}"' for k, v in extra_env.items())
    return f"""#!/usr/bin/env bash
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
exec > >(tee -a /var/log/twindragon-worker.log) 2>&1

# Hard auto-terminate watchdog before any work starts
shutdown -h +{watchdog_minutes} "Twindragon sweep watchdog limit reached"

upload_log() {{
  aws s3 cp /var/log/twindragon-worker.log "s3://{bucket}/logs/{log_name}.log" --only-show-errors || true
}}
on_exit() {{
  rc=$?
  echo "[EXIT] Worker exiting with code $rc at $(date -u +%FT%TZ)"
  upload_log
  shutdown -h now || poweroff -f
}}
trap on_exit EXIT

mkdir -p /mnt/work/twindragon
cd /mnt/work

apt-get update -y
apt-get install -y build-essential cmake clang pkg-config curl git unzip python3 python3-pip python3-venv libcurl4-openssl-dev libopenblas-dev

# Install AWS CLI v2 if missing
if ! command -v aws >/dev/null 2>&1; then
  ARCH=$(uname -m)
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-${{ARCH}}.zip" -o /tmp/awscliv2.zip
  unzip -q /tmp/awscliv2.zip -d /tmp
  /tmp/aws/install
  rm -rf /tmp/aws /tmp/awscliv2.zip
fi

# Install Rust minimal toolchain
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="/root/.cargo/bin:$PATH"

# Python venv for huggingface_hub + hf_transfer
python3 -m venv /mnt/work/venv
/mnt/work/venv/bin/pip install --upgrade pip
/mnt/work/venv/bin/pip install "huggingface_hub[hf_transfer]"

# Pull repo tarball + matrix + worker script from S3
aws s3 cp "s3://{bucket}/code/twindragon-src.tar.gz" /mnt/work/twindragon-src.tar.gz --only-show-errors
tar -xzf /mnt/work/twindragon-src.tar.gz -C /mnt/work/twindragon
aws s3 cp "s3://{bucket}/code/matrix.json" /mnt/work/matrix.json --only-show-errors
aws s3 cp "s3://{bucket}/code/scripts/{worker_script}" "/mnt/work/{worker_script}" --only-show-errors

export SWEEP_BUCKET="{bucket}"
export HF_HUB_ENABLE_HF_TRANSFER="1"
{env_lines}

# Background periodic log uploader every 3 min
(while true; do sleep 180; aws s3 cp /var/log/twindragon-worker.log "s3://{bucket}/logs/{log_name}.log" --only-show-errors || true; done) &
LOG_PID=$!

/mnt/work/venv/bin/python3 "/mnt/work/{worker_script}"
kill $LOG_PID 2>/dev/null || true
"""


def launch_linux(
    ec2,
    ssm,
    cfg: dict,
    name: str,
    instance_type: str,
    arch: str,
    ebs_gb: int,
    worker_script: str,
    log_name: str,
    watchdog_minutes: int,
    extra_env: dict[str, str],
    ebs_iops: int = 4000,
    ebs_throughput: int = 350,
    market: str = "on-demand",
) -> str:
    sg_id = get_sg_id(ec2, cfg["security_group_name"])
    ami_id = get_ubuntu_ami(ssm, arch)

    off = ec2.describe_instance_type_offerings(
        LocationType="availability-zone",
        Filters=[{"Name": "instance-type", "Values": [instance_type]}],
    )["InstanceTypeOfferings"]
    if market == "spot":
        best_az, best_price = pick_best_spot_az(ec2, instance_type)
        az_order = [best_az] + [o["Location"] for o in off if o["Location"] != best_az]
    else:
        best_price = 0.0
        az_order = sorted(o["Location"] for o in off)

    userdata = make_linux_userdata(cfg["bucket"], worker_script, log_name, watchdog_minutes, extra_env)
    ud_b64 = base64.b64encode(userdata.encode("utf-8")).decode("ascii")

    last_err = None
    for az in az_order:
        subnet_id = get_default_subnet_for_az(ec2, az)
        run_kwargs = dict(
            ImageId=ami_id,
            InstanceType=instance_type,
            MinCount=1,
            MaxCount=1,
            IamInstanceProfile={"Name": cfg["iam_profile_name"]},
            InstanceInitiatedShutdownBehavior="terminate",
            NetworkInterfaces=[
                {
                    "DeviceIndex": 0,
                    "SubnetId": subnet_id,
                    "AssociatePublicIpAddress": True,
                    "Groups": [sg_id],
                }
            ],
            BlockDeviceMappings=[
                {
                    "DeviceName": "/dev/sda1",
                    "Ebs": {
                        "VolumeSize": ebs_gb,
                        "VolumeType": "gp3",
                        "Iops": ebs_iops,
                        "Throughput": ebs_throughput,
                        "DeleteOnTermination": True,
                        "Encrypted": True,
                    },
                }
            ],
            MetadataOptions={
                "HttpEndpoint": "enabled",
                "HttpTokens": "required",
                "HttpPutResponseHopLimit": 2,
            },
            UserData=ud_b64,
            TagSpecifications=[
                {
                    "ResourceType": "instance",
                    "Tags": [
                        {"Key": "Name", "Value": name},
                        {"Key": "Project", "Value": cfg["project_tag"]},
                        {"Key": "SweepRole", "Value": log_name},
                    ],
                },
                {
                    "ResourceType": "volume",
                    "Tags": [
                        {"Key": "Name", "Value": f"{name}-root"},
                        {"Key": "Project", "Value": cfg["project_tag"]},
                    ],
                },
            ],
        )
        if market == "spot":
            run_kwargs["InstanceMarketOptions"] = {
                "MarketType": "spot",
                "SpotOptions": {
                    "SpotInstanceType": "one-time",
                    "InstanceInterruptionBehavior": "terminate",
                },
            }
        try:
            resp = ec2.run_instances(**run_kwargs)
            iid = resp["Instances"][0]["InstanceId"]
            mode_str = f"Spot ~${best_price:.3f}/hr" if market == "spot" else "On-Demand"
            print(f"[LAUNCH] {name} ({instance_type} {mode_str} in {az}) -> {iid}")
            return iid
        except ClientError as e:
            code = e.response["Error"].get("Code", "")
            print(f"[WARN] Launch {instance_type} ({market}) in {az} failed ({code}): {e.response['Error'].get('Message')}")
            last_err = e
    raise RuntimeError(f"Failed to launch {instance_type} in any AZ: {last_err}")


def launch_phase3_mac(ec2, ssm, cfg: dict, only_types: list[str] | None = None) -> list[dict]:
    sg_id = get_sg_id(ec2, cfg["security_group_name"])
    mac_ami = get_macos_ami(ec2)
    launched = []

    for mc in cfg["phase3_mac"]:
        itype = mc["instance_type"]
        if only_types and itype not in only_types:
            continue

        # Reuse existing available Dedicated Host for this instance type if already allocated
        hosts = ec2.describe_hosts(
            Filters=[
                {"Name": "instance-type", "Values": [itype]},
                {"Name": "state", "Values": ["available"]},
                {"Name": "tag:Project", "Values": [cfg["project_tag"]]},
            ]
        )["Hosts"]
        host_id = None
        az = None
        if hosts:
            host_id = hosts[0]["HostId"]
            az = hosts[0]["AvailabilityZone"]
            print(f"[REUSE] Dedicated Host {host_id} ({itype} in {az})")
        else:
            off = ec2.describe_instance_type_offerings(
                LocationType="availability-zone",
                Filters=[{"Name": "instance-type", "Values": [itype]}],
            )["InstanceTypeOfferings"]
            azs = sorted(o["Location"] for o in off)
            for cand_az in azs:
                try:
                    hresp = ec2.allocate_hosts(
                        InstanceType=itype,
                        AvailabilityZone=cand_az,
                        Quantity=1,
                        AutoPlacement="off",
                        HostRecovery="off",
                        TagSpecifications=[
                            {
                                "ResourceType": "dedicated-host",
                                "Tags": [
                                    {"Key": "Name", "Value": f"twindragon-sweep-{itype}"},
                                    {"Key": "Project", "Value": cfg["project_tag"]},
                                ],
                            }
                        ],
                    )
                    host_id = hresp["HostIds"][0]
                    az = cand_az
                    print(f"[ALLOC] Dedicated Host {host_id} ({itype} in {az}, 24h min lease)")
                    break
                except ClientError as e:
                    print(f"[WARN] allocate_hosts {itype} in {cand_az}: {e.response['Error'].get('Message')}")
            if not host_id:
                raise RuntimeError(f"Could not allocate Dedicated Host for {itype}")

        subnet_id = get_default_subnet_for_az(ec2, az)
        resp = ec2.run_instances(
            ImageId=mac_ami,
            InstanceType=itype,
            MinCount=1,
            MaxCount=1,
            IamInstanceProfile={"Name": cfg["iam_profile_name"]},
            Placement={"Tenancy": "host", "HostId": host_id, "AvailabilityZone": az},
            NetworkInterfaces=[
                {
                    "DeviceIndex": 0,
                    "SubnetId": subnet_id,
                    "AssociatePublicIpAddress": True,
                    "Groups": [sg_id],
                }
            ],
            BlockDeviceMappings=[
                {
                    "DeviceName": "/dev/sda1",
                    "Ebs": {
                        "VolumeSize": mc["ebs_gb"],
                        "VolumeType": "gp3",
                        "Iops": 4000,
                        "Throughput": 350,
                        "DeleteOnTermination": True,
                        "Encrypted": True,
                    },
                }
            ],
            MetadataOptions={
                "HttpEndpoint": "enabled",
                "HttpTokens": "required",
                "HttpPutResponseHopLimit": 2,
            },
            TagSpecifications=[
                {
                    "ResourceType": "instance",
                    "Tags": [
                        {"Key": "Name", "Value": f"twindragon-mac-{itype}"},
                        {"Key": "Project", "Value": cfg["project_tag"]},
                        {"Key": "SweepRole", "Value": f"mac_{itype}"},
                    ],
                },
                {
                    "ResourceType": "volume",
                    "Tags": [
                        {"Key": "Name", "Value": f"twindragon-mac-{itype}-root"},
                        {"Key": "Project", "Value": cfg["project_tag"]},
                    ],
                },
            ],
        )
        iid = resp["Instances"][0]["InstanceId"]
        print(f"[LAUNCH] Mac instance {iid} ({itype}) on host {host_id} in {az}")
        launched.append({"instance_id": iid, "host_id": host_id, "instance_type": itype, "az": az})

    # Wait for SSM online on Mac instances and dispatch worker_mac.py detached via SSM
    if launched:
        print("[WAIT] Waiting for Mac instances to register with SSM (typically 4–8 min on bare-metal macOS)...")
        pending = {x["instance_id"]: x for x in launched}
        deadline = time.time() + 900
        while pending and time.time() < deadline:
            info = ssm.describe_instance_information(
                Filters=[{"Key": "InstanceIds", "Values": list(pending.keys())}]
            ).get("InstanceInformationList", [])
            for item in info:
                iid = item["InstanceId"]
                if item.get("PingStatus") == "Online" and iid in pending:
                    meta = pending.pop(iid)
                    dispatch_mac_ssm(ssm, cfg["bucket"], iid, meta["instance_type"])
            if pending:
                time.sleep(20)
        if pending:
            print(f"[WARN] Mac instances still booting SSM: {list(pending.keys())} — re-run `--dispatch-mac` once Online.")
    return launched


def dispatch_mac_ssm(ssm, bucket: str, instance_id: str, itype: str) -> str:
    script = f"""#!/bin/bash
set -euxo pipefail
# Grow APFS root container to fill gp3 EBS volume
PDISK=$(diskutil list physical external | head -n1 | cut -d" " -f1 || true)
CONT=$(diskutil list | awk '/Apple_APFS/ {{print $NF; exit}}' || true)
if [ -n "$CONT" ]; then
  diskutil repairDisk "$(echo "$CONT" | sed 's/s[0-9]*$//')" || true
  diskutil apfs resizeContainer "$CONT" 0 || true
fi

sudo -u ec2-user -i bash << 'EOF_USER'
set -euxo pipefail
export PATH="/Users/ec2-user/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
mkdir -p /Users/ec2-user/work/twindragon
cd /Users/ec2-user/work

# Ensure awscli, cmake, rustup
if ! command -v aws >/dev/null 2>&1; then
  brew install awscli || true
fi
if ! command -v cmake >/dev/null 2>&1; then
  brew install cmake || true
fi
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="/Users/ec2-user/.cargo/bin:$PATH"
fi

aws s3 cp "s3://{bucket}/code/twindragon-src.tar.gz" /Users/ec2-user/work/twindragon-src.tar.gz --only-show-errors
tar -xzf /Users/ec2-user/work/twindragon-src.tar.gz -C /Users/ec2-user/work/twindragon
aws s3 cp "s3://{bucket}/code/matrix.json" /Users/ec2-user/work/matrix.json --only-show-errors
aws s3 cp "s3://{bucket}/code/scripts/worker_mac.py" /Users/ec2-user/work/worker_mac.py --only-show-errors

cat > /Users/ec2-user/work/run_bg.sh << 'EOF_BG'
#!/bin/bash
set -uxo pipefail
export PATH="/Users/ec2-user/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export SWEEP_BUCKET="{bucket}"
export INSTANCE_TYPE="{itype}"
export SWEEP_WORK="/Users/ec2-user/work"
(while true; do sleep 180; aws s3 cp /Users/ec2-user/work/mac.log "s3://{bucket}/logs/mac_{itype}.log" --only-show-errors || true; done) &
LPID=$!
python3 /Users/ec2-user/work/worker_mac.py
RC=$?
kill $LPID 2>/dev/null || true
aws s3 cp /Users/ec2-user/work/mac.log "s3://{bucket}/logs/mac_{itype}.log" --only-show-errors || true
exit $RC
EOF_BG
chmod +x /Users/ec2-user/work/run_bg.sh
nohup /Users/ec2-user/work/run_bg.sh > /Users/ec2-user/work/mac.log 2>&1 < /dev/null &
echo "Dispatched Mac worker PID=$!"
EOF_USER
"""
    cmd = ssm.send_command(
        InstanceIds=[instance_id],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": [script], "executionTimeout": ["3600"]},
        Comment=f"Twindragon Mac sweep bootstrap ({itype})",
    )["Command"]
    print(f"[SSM] Dispatched worker_mac.py to {instance_id} ({itype}) -> CommandId={cmd['CommandId']}")
    return cmd["CommandId"]


def show_status(ec2, s3, cfg: dict) -> dict:
    bucket = cfg["bucket"]
    print(f"\n=== EC2 Instances (Project={cfg['project_tag']}, {cfg['region']}) ===")
    res = ec2.describe_instances(
        Filters=[
            {"Name": "tag:Project", "Values": [cfg["project_tag"]]},
            {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]},
        ]
    )
    active = []
    for r in res["Reservations"]:
        for inst in r["Instances"]:
            name = next((t["Value"] for t in inst.get("Tags", []) if t["Key"] == "Name"), "-")
            print(f"  {inst['InstanceId']}  {inst['InstanceType']:<16}  {inst['State']['Name']:<10}  {inst['Placement']['AvailabilityZone']}  {name}")
            active.append(inst)
    if not active:
        print("  (none running)")

    print(f"\n=== Dedicated Hosts (Project={cfg['project_tag']}) ===")
    hosts = ec2.describe_hosts(
        Filters=[
            {"Name": "tag:Project", "Values": [cfg["project_tag"]]},
            {"Name": "state", "Values": ["available", "under-assessment", "pending"]},
        ]
    )["Hosts"]
    for h in hosts:
        alloc = h.get("AllocationTime")
        rem = ""
        if alloc:
            elig = alloc + timedelta(hours=24)
            rem = f"release_after={elig.strftime('%Y-%m-%dT%H:%MZ')}"
        print(f"  {h['HostId']}  {h['HostProperties']['InstanceType']:<16}  {h['State']:<10}  {h['AvailabilityZone']}  {rem}")
    if not hosts:
        print("  (none allocated)")

    print(f"\n=== S3 Status (s3://{bucket}/status/) ===")
    statuses: dict = {}
    objs = s3.list_objects_v2(Bucket=bucket, Prefix="status/").get("Contents", [])
    for o in objs:
        key = o["Key"]
        if key.endswith("cache_manifest.json"):
            continue
        body = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        statuses[Path(key).stem] = body
        print(f"  {Path(key).stem:<24}  state={body.get('state')}  at={body.get('updated_at') or body.get('finished_at') or body.get('started_at')}")

    print(f"\n=== S3 Results (s3://{bucket}/results/) ===")
    robjs = s3.list_objects_v2(Bucket=bucket, Prefix="results/").get("Contents", [])
    for o in robjs:
        print(f"  {o['Key']:<44}  {o['Size'] / 1024:.1f} KB  ({o['LastModified'].strftime('%H:%M:%SZ')})")
    if not robjs:
        print("  (none yet)")
    return statuses


def main() -> int:
    ap = argparse.ArgumentParser(description="Twindragon Multi-Hardware AWS Sweep Orchestrator")
    ap.add_argument("--phase", choices=["0", "1a", "1b", "1-4xl", "1-highram", "3"], help="Phase to launch")
    ap.add_argument("--market", choices=["on-demand", "spot"], default=None, help="EC2 market type (default from matrix.json)")
    ap.add_argument("--only", nargs="+", help="Restrict phase launch to specific instance types")
    ap.add_argument("--dispatch-mac", action="store_true", help="Dispatch worker_mac.py via SSM to already-running Mac instances")
    ap.add_argument("--status", action="store_true", help="Show live EC2, Dedicated Host, and S3 sweep status")
    args = ap.parse_args()

    cfg = load_matrix()
    session = boto3.Session(region_name=cfg["region"])
    ec2 = session.client("ec2")
    ssm = session.client("ssm")
    s3 = session.client("s3")

    if args.status:
        show_status(ec2, s3, cfg)
        return 0

    if args.dispatch_mac:
        res = ec2.describe_instances(
            Filters=[
                {"Name": "tag:Project", "Values": [cfg["project_tag"]]},
                {"Name": "instance-state-name", "Values": ["running"]},
            ]
        )
        for r in res["Reservations"]:
            for inst in r["Instances"]:
                if inst["InstanceType"].startswith("mac"):
                    dispatch_mac_ssm(ssm, cfg["bucket"], inst["InstanceId"], inst["InstanceType"])
        return 0

    market = args.market or cfg.get("market_type", "on-demand")

    if args.phase == "0":
        p0 = cfg["phase0"]
        launch_linux(
            ec2, ssm, cfg,
            name="twindragon-phase0-cache",
            instance_type=p0["instance_type"],
            arch=p0["arch"],
            ebs_gb=p0["ebs_gb"],
            worker_script="worker_phase0.py",
            log_name="phase0",
            watchdog_minutes=p0["watchdog_minutes"],
            extra_env={},
            ebs_iops=p0["ebs_iops"],
            ebs_throughput=p0["ebs_throughput_mbps"],
            market=market,
        )
    elif args.phase in ("1a", "1b", "1-4xl", "1-highram"):
        group = {"1a": "phase1a_x86", "1b": "phase1b_arm", "1-4xl": "phase1_4xl", "1-highram": "phase1_highram"}[args.phase]
        for item in cfg[group]:
            itype = item["instance_type"]
            if args.only and itype not in args.only:
                continue
            launch_linux(
                ec2, ssm, cfg,
                name=f"twindragon-cpu-{itype}",
                instance_type=itype,
                arch=item["arch"],
                ebs_gb=item["ebs_gb"],
                worker_script="worker_cpu.py",
                log_name=f"cpu_{itype}",
                watchdog_minutes=item["watchdog_minutes"],
                extra_env={"INSTANCE_TYPE": itype},
                market=market,
            )
    elif args.phase == "3":
        launch_phase3_mac(ec2, ssm, cfg, only_types=args.only)
    else:
        ap.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
