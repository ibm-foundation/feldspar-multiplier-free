#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Zero-Leak Teardown & Audit for all AWS resources tagged Project=twindragon-sweep.

Terminates EC2 instances, cancels active Spot requests, releases eligible Mac Dedicated
Hosts (reporting exact 24h release time if still inside minimum allocation window),
deletes unattached EBS volumes, and verifies zero leaked compute resources.

Usage:
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/teardown.py --audit
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/teardown.py --terminate
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/teardown.py --terminate --release-hosts
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

SWEEP_DIR = Path(__file__).resolve().parent.parent


def load_matrix() -> dict:
    return json.loads((SWEEP_DIR / "matrix.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description="Twindragon AWS Sweep Zero-Leak Teardown & Audit")
    ap.add_argument("--audit", action="store_true", help="Read-only audit of active Project=twindragon-sweep resources")
    ap.add_argument("--terminate", action="store_true", help="Terminate all Project=twindragon-sweep EC2 instances & cancel Spot requests")
    ap.add_argument("--release-hosts", action="store_true", help="Release all eligible Project=twindragon-sweep Dedicated Hosts")
    args = ap.parse_args()

    cfg = load_matrix()
    tag = cfg["project_tag"]
    session = boto3.Session(region_name=cfg["region"])
    ec2 = session.client("ec2")

    # 1. Instances
    res = ec2.describe_instances(
        Filters=[
            {"Name": "tag:Project", "Values": [tag]},
            {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]},
        ]
    )
    inst_ids = [i["InstanceId"] for r in res["Reservations"] for i in r["Instances"]]
    print(f"[AUDIT] Active EC2 instances: {len(inst_ids)} {inst_ids}")
    if args.terminate and inst_ids:
        ec2.terminate_instances(InstanceIds=inst_ids)
        print(f"[TEARDOWN] Terminated instances: {inst_ids}")

    # 2. Active Spot requests
    sreqs = ec2.describe_spot_instance_requests(
        Filters=[
            {"Name": "tag:Project", "Values": [tag]},
            {"Name": "state", "Values": ["open", "active"]},
        ]
    )["SpotInstanceRequests"]
    sreq_ids = [s["SpotInstanceRequestId"] for s in sreqs]
    print(f"[AUDIT] Active Spot requests: {len(sreq_ids)} {sreq_ids}")
    if args.terminate and sreq_ids:
        ec2.cancel_spot_instance_requests(SpotInstanceRequestIds=sreq_ids)
        print(f"[TEARDOWN] Cancelled Spot requests: {sreq_ids}")

    # 3. Dedicated Hosts
    hosts = ec2.describe_hosts(
        Filters=[
            {"Name": "tag:Project", "Values": [tag]},
            {"Name": "state", "Values": ["available", "under-assessment", "pending"]},
        ]
    )["Hosts"]
    print(f"[AUDIT] Dedicated Hosts: {len(hosts)}")
    now = datetime.now(timezone.utc)
    for h in hosts:
        hid = h["HostId"]
        itype = h["HostProperties"]["InstanceType"]
        alloc = h.get("AllocationTime")
        elig = alloc + timedelta(hours=24) if alloc else now
        print(f"  - {hid} ({itype}, state={h['State']}, instances={len(h.get('Instances', []))}, release_after={elig.strftime('%Y-%m-%dT%H:%MZ')})")
        if args.release_hosts:
            if h.get("Instances"):
                print(f"    [SKIP] Host {hid} still has running instances; terminate them first.")
                continue
            try:
                resp = ec2.release_hosts(HostIds=[hid])
                print(f"    [RELEASE] {resp}")
            except ClientError as e:
                print(f"    [WAIT] Could not release {hid} yet: {e.response['Error'].get('Message')}")

    # 4. Unattached EBS volumes
    vols = ec2.describe_volumes(
        Filters=[
            {"Name": "tag:Project", "Values": [tag]},
            {"Name": "status", "Values": ["available"]},
        ]
    )["Volumes"]
    print(f"[AUDIT] Unattached EBS volumes: {len(vols)}")
    if args.terminate and vols:
        for v in vols:
            ec2.delete_volume(VolumeId=v["VolumeId"])
            print(f"[TEARDOWN] Deleted unattached EBS volume {v['VolumeId']} ({v['Size']} GiB)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
