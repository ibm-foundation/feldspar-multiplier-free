#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Twindragon Multi-Hardware AWS Sweep — $0 Read-Only Preflight Check.

Verifies AWS credentials, checks region/AZ overlap for all planned CPU, CUDA GPU,
and Apple Silicon Dedicated Host instance types, fetches live Spot prices, and
audits AWS Service Quotas (printing exact quota-increase CLI commands if needed).

Usage:
  uv run --with boto3 python3 hardware-sweep/scripts/preflight.py
  uv run --with boto3 python3 hardware-sweep/scripts/preflight.py --regions us-east-1 us-west-2
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

CPU_INSTANCES = [
    "c7i.16xlarge",   # Intel Sapphire Rapids (AVX-512), 64 vCPU
    "c8i.16xlarge",   # Intel Granite Rapids (AVX-512), 64 vCPU
    "c7a.16xlarge",   # AMD EPYC Genoa (AVX-512), 64 vCPU
    "c8a.16xlarge",   # AMD EPYC Turin Zen 5 (AVX-512), 64 vCPU
    "c7g.16xlarge",   # Graviton3 (Arm NEON+sdot), 64 vCPU
    "c8g.16xlarge",   # Graviton4 (Armv9), 64 vCPU
    "r8g.24xlarge",   # Graviton4 768 GiB RAM, 96 vCPU
]

GPU_INSTANCES = [
    "g6.2xlarge",     # 1x L4 (24 GB)
    "g5.2xlarge",     # 1x A10G (24 GB)
    "g6e.2xlarge",    # 1x L40S (48 GB)
    "p4d.24xlarge",   # 8x A100-40GB
]

MAC_INSTANCES = [
    "mac2.metal",       # M1 16 GB
    "mac-m4pro.metal",  # M4 Pro 48 GB
    "mac-m4max.metal",  # M4 Max 128 GB
]

ALL_INSTANCES = CPU_INSTANCES + GPU_INSTANCES + MAC_INSTANCES

# EC2 Service Quota codes (AWS standard codes)
QUOTA_CHECKS = [
    ("ec2", "L-34B43A08", "All Standard (A, C, D, H, I, M, R, T, Z) Spot vCPUs", 256),
    ("ec2", "L-3819A6DF", "All G and VT Spot Instance Requests (vCPUs)", 32),
    ("ec2", "L-7212CCBC", "All P Spot Instance Requests (vCPUs)", 96),
]


def check_identity(profile: str | None) -> bool:
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    sts = session.client("sts")
    try:
        ident = sts.get_caller_identity()
    except NoCredentialsError:
        print("[FAIL] No AWS credentials found.")
        print("       Run `aws configure sso` (recommended) or `aws configure` first.")
        return False
    except ClientError as e:
        print(f"[FAIL] STS GetCallerIdentity failed: {e}")
        return False

    arn = ident["Arn"]
    print(f"[OK]   Account : {ident['Account']}")
    print(f"       ARN     : {arn}")
    if ":root" in arn:
        print("[WARN] You are authenticated as the AWS root user! Use SSO or a scoped IAM user instead.")
    return True


def check_region(session: boto3.Session, region: str) -> None:
    print(f"\n================ REGION: {region} ================")
    ec2 = session.client("ec2", region_name=region)

    # 1. Availability by AZ
    try:
        resp = ec2.describe_instance_type_offerings(
            LocationType="availability-zone",
            Filters=[{"Name": "instance-type", "Values": ALL_INSTANCES}],
        )
        az_map: dict[str, list[str]] = {it: [] for it in ALL_INSTANCES}
        for item in resp.get("InstanceTypeOfferings", []):
            az_map[item["InstanceType"]].append(item["Location"])
        for it in az_map:
            az_map[it].sort()
    except ClientError as e:
        print(f"  [ERR] describe_instance_type_offerings: {e}")
        return

    # 2. Latest Spot prices for CPU + GPU instances
    spot_prices: dict[str, tuple[float, str]] = {}
    try:
        now = datetime.now(timezone.utc)
        sp_resp = ec2.describe_spot_price_history(
            InstanceTypes=CPU_INSTANCES + GPU_INSTANCES,
            ProductDescriptions=["Linux/UNIX"],
            StartTime=now - timedelta(hours=1),
        )
        for row in sp_resp.get("SpotPriceHistory", []):
            it = row["InstanceType"]
            price = float(row["SpotPrice"])
            az = row["AvailabilityZone"]
            if it not in spot_prices or price < spot_prices[it][0]:
                spot_prices[it] = (price, az)
    except ClientError as e:
        print(f"  [WARN] describe_spot_price_history: {e}")

    print(f"  {'Instance':<18} {'Spot $/hr':>10}  {'Best AZ / Available AZs'}")
    print(f"  {'-'*18} {'-'*10}  {'-'*44}")
    missing = []
    for it in ALL_INSTANCES:
        azs = az_map.get(it, [])
        if not azs:
            missing.append(it)
            print(f"  {it:<18} {'N/A':>10}  NOT OFFERED in {region}")
            continue
        if it in spot_prices:
            p, best_az = spot_prices[it]
            print(f"  {it:<18} ${p:>9.3f}  min@{best_az}  (all: {', '.join(azs)})")
        elif it in MAC_INSTANCES:
            print(f"  {it:<18} {'24h host':>10}  AZs: {', '.join(azs)}")
        else:
            print(f"  {it:<18} {'no spot':>10}  AZs: {', '.join(azs)}")

    if not missing:
        print(f"  [PASS] All {len(ALL_INSTANCES)} planned instance types are offered in {region}!")
    else:
        print(f"  [INFO] Missing in {region}: {', '.join(missing)}")

    # 3. Service Quotas
    sq = session.client("service-quotas", region_name=region)
    print("\n  Service Quotas:")
    for svc, code, label, needed in QUOTA_CHECKS:
        try:
            q = sq.get_service_quota(ServiceCode=svc, QuotaCode=code)["Quota"]
            val = float(q["Value"])
            status = "OK" if val >= needed else "NEEDS INCREASE"
            print(f"    [{status:<14}] {label}: current={val:.0f}, planned>={needed}")
            if val < needed:
                print(
                    f"      -> aws service-quotas request-service-quota-increase "
                    f"--region {region} --service-code {svc} --quota-code {code} --desired-value {needed}"
                )
        except ClientError as e:
            print(f"    [WARN] Could not read quota {code} ({label}): {e.response['Error']['Code']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Twindragon AWS Hardware Sweep $0 Preflight")
    ap.add_argument("--profile", default=None, help="AWS CLI profile name")
    ap.add_argument(
        "--regions",
        nargs="+",
        default=["us-east-2"],
        help="Regions to check for instance overlap, Spot pricing, and quotas",
    )
    args = ap.parse_args()

    if not check_identity(args.profile):
        return 1

    session = boto3.Session(profile_name=args.profile) if args.profile else boto3.Session()
    for reg in args.regions:
        check_region(session, reg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
