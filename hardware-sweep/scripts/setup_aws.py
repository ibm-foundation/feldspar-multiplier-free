#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Idempotent AWS infrastructure bootstrap for the Twindragon Multi-Hardware Sweep.

Creates (all tagged Project=twindragon-sweep):
  1. Private encrypted S3 bucket with PublicAccessBlock + 30-day lifecycle expiration.
  2. Validated least-privilege IAM Role + EC2 Instance Profile:
     - Validates BOTH trust policy and bucket-scoped S3 policy via IAM Access Analyzer
       `validate_policy` before attaching!
     - Attaches `AmazonSSMManagedInstanceCore` + bucket-scoped inline S3 policy.
  3. Egress-only Security Group in the default VPC (ZERO inbound ports — SSM only).
  4. Uploads clean git-archive source tarball + matrix + worker scripts to S3 `code/`.

Usage:
  uv run --with boto3 --with "botocore[crt]" python3 hardware-sweep/scripts/setup_aws.py
"""

from __future__ import annotations

import argparse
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


def load_matrix() -> dict:
    return json.loads((SWEEP_DIR / "matrix.json").read_text())


def validate_iam_policy(
    aa_client, doc: dict, policy_type: str, label: str, resource_type: str | None = None
) -> None:
    """Validate an IAM policy with IAM Access Analyzer before creating/attaching."""
    kwargs = {"policyDocument": json.dumps(doc), "policyType": policy_type}
    if resource_type:
        kwargs["validatePolicyResourceType"] = resource_type
    resp = aa_client.validate_policy(**kwargs)
    findings = resp.get("findings", [])
    errors = [f for f in findings if f.get("findingType") in ("ERROR", "SECURITY_WARNING")]
    print(f"  [IAM Access Analyzer] {label} ({policy_type}): {len(findings)} finding(s)")
    for f in findings:
        print(f"    - {f['findingType']}: {f['issueCode']} — {f['findingDetails']}")
    if errors:
        raise RuntimeError(f"IAM policy validation failed for {label}: {errors}")


def ensure_bucket(s3, bucket: str, region: str, project_tag: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
        print(f"[OK] S3 bucket exists: s3://{bucket}")
    except ClientError as e:
        code = e.response["Error"].get("Code", "")
        if code in ("404", "NoSuchBucket"):
            print(f"[CREATE] Creating private S3 bucket s3://{bucket} in {region}...")
            kwargs = {"Bucket": bucket}
            if region != "us-east-1":
                kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
            s3.create_bucket(**kwargs)
        else:
            raise

    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    s3.put_bucket_encryption(
        Bucket=bucket,
        ServerSideEncryptionConfiguration={
            "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]
        },
    )
    s3.put_bucket_tagging(
        Bucket=bucket,
        Tagging={"TagSet": [{"Key": "Project", "Value": project_tag}]},
    )
    s3.put_bucket_lifecycle_configuration(
        Bucket=bucket,
        LifecycleConfiguration={
            "Rules": [
                {
                    "ID": "expire-sweep-cache-30d",
                    "Filter": {"Prefix": "cache/"},
                    "Status": "Enabled",
                    "Expiration": {"Days": 30},
                    "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 2},
                },
                {
                    "ID": "abort-multipart-all",
                    "Filter": {"Prefix": ""},
                    "Status": "Enabled",
                    "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 2},
                },
            ]
        },
    )
    print(f"[OK] S3 bucket hardened (private, AES256, 30d cache lifecycle, tagged Project={project_tag})")


def ensure_iam(iam, aa, role_name: str, profile_name: str, bucket: str, project_tag: str) -> str:
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "AllowEC2AssumeRole",
                "Effect": "Allow",
                "Principal": {"Service": "ec2.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }
    s3_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "ListSweepBucket",
                "Effect": "Allow",
                "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
                "Resource": f"arn:aws:s3:::{bucket}",
            },
            {
                "Sid": "ReadWriteSweepObjects",
                "Effect": "Allow",
                "Action": [
                    "s3:GetObject",
                    "s3:PutObject",
                    "s3:DeleteObject",
                    "s3:AbortMultipartUpload",
                    "s3:ListMultipartUploadParts",
                ],
                "Resource": f"arn:aws:s3:::{bucket}/*",
            },
        ],
    }

    # Mandatory IAM Access Analyzer validation before creating/attaching
    validate_iam_policy(
        aa, trust_policy, "RESOURCE_POLICY", f"{role_name} trust policy",
        resource_type="AWS::IAM::AssumeRolePolicyDocument",
    )
    validate_iam_policy(aa, s3_policy, "IDENTITY_POLICY", f"{role_name} S3 policy")

    created_role = False
    try:
        iam.get_role(RoleName=role_name)
        print(f"[OK] IAM role exists: {role_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "NoSuchEntity":
            print(f"[CREATE] Creating IAM role {role_name}...")
            iam.create_role(
                RoleName=role_name,
                AssumeRolePolicyDocument=json.dumps(trust_policy),
                Description="Scoped EC2 instance role for Twindragon multi-hardware sweep (SSM + bucket-scoped S3)",
                Tags=[{"Key": "Project", "Value": project_tag}],
            )
            created_role = True
        else:
            raise

    iam.attach_role_policy(
        RoleName=role_name,
        PolicyArn="arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore",
    )
    iam.put_role_policy(
        RoleName=role_name,
        PolicyName="feldspar-sweep-s3-scoped",
        PolicyDocument=json.dumps(s3_policy),
    )

    created_profile = False
    try:
        prof = iam.get_instance_profile(InstanceProfileName=profile_name)["InstanceProfile"]
        print(f"[OK] IAM instance profile exists: {profile_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "NoSuchEntity":
            print(f"[CREATE] Creating IAM instance profile {profile_name}...")
            prof = iam.create_instance_profile(
                InstanceProfileName=profile_name,
                Tags=[{"Key": "Project", "Value": project_tag}],
            )["InstanceProfile"]
            created_profile = True
        else:
            raise

    attached_roles = [r["RoleName"] for r in prof.get("Roles", [])]
    if role_name not in attached_roles:
        iam.add_role_to_instance_profile(InstanceProfileName=profile_name, RoleName=role_name)
        created_profile = True

    if created_role or created_profile:
        print("[WAIT] Waiting 12s for IAM instance profile propagation...")
        waiter = iam.get_waiter("instance_profile_exists")
        waiter.wait(InstanceProfileName=profile_name)
        time.sleep(12)

    return prof["Arn"]


def ensure_security_group(ec2, sg_name: str, project_tag: str) -> str:
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])["Vpcs"]
    if not vpcs:
        raise RuntimeError("No default VPC found in region")
    vpc_id = vpcs[0]["VpcId"]

    sgs = ec2.describe_security_groups(
        Filters=[
            {"Name": "group-name", "Values": [sg_name]},
            {"Name": "vpc-id", "Values": [vpc_id]},
        ]
    )["SecurityGroups"]
    if sgs:
        sg_id = sgs[0]["GroupId"]
        print(f"[OK] Security group exists (egress-only, 0 inbound rules): {sg_id}")
        return sg_id

    resp = ec2.create_security_group(
        GroupName=sg_name,
        Description="Twindragon sweep egress-only SG (no inbound SSH; SSM Session Manager only)",
        VpcId=vpc_id,
        TagSpecifications=[
            {
                "ResourceType": "security-group",
                "Tags": [
                    {"Key": "Name", "Value": sg_name},
                    {"Key": "Project", "Value": project_tag},
                ],
            }
        ],
    )
    sg_id = resp["GroupId"]
    print(f"[CREATE] Security group {sg_id} in {vpc_id} (0 inbound rules, SSM-only)")
    return sg_id


def upload_code_bundle(s3, bucket: str) -> str:
    """Create a clean git-archive tarball of HEAD + upload worker scripts & matrix.json."""
    rev = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "twindragon-src.tar.gz"
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "archive", "--format=tar.gz", "-o", str(tar_path), "HEAD"],
            check=True,
        )
        s3.upload_file(str(tar_path), bucket, "code/twindragon-src.tar.gz")
        print(f"[UPLOAD] s3://{bucket}/code/twindragon-src.tar.gz (commit {rev}, {tar_path.stat().st_size / 1e6:.2f} MB)")

    for rel in [
        "matrix.json",
        "scripts/worker_phase0.py",
        "scripts/worker_cpu.py",
        "scripts/worker_mac.py",
    ]:
        p = SWEEP_DIR / rel
        if p.exists():
            key = f"code/{rel}"
            s3.upload_file(str(p), bucket, key)
            print(f"[UPLOAD] s3://{bucket}/{key}")
    return rev


def main() -> int:
    ap = argparse.ArgumentParser(description="Bootstrap AWS resources for Twindragon hardware sweep")
    ap.add_argument("--code-only", action="store_true", help="Only re-upload code bundle & worker scripts to S3")
    args = ap.parse_args()

    cfg = load_matrix()
    region = cfg["region"]
    bucket = cfg["bucket"]
    project_tag = cfg["project_tag"]

    session = boto3.Session(region_name=region)
    sts = session.client("sts")
    ident = sts.get_caller_identity()
    print(f"[AWS] Account={ident['Account']} Region={region} ARN={ident['Arn']}")

    s3 = session.client("s3", region_name=region)
    if not args.code_only:
        iam = session.client("iam")
        aa = session.client("accessanalyzer", region_name=region)
        ec2 = session.client("ec2", region_name=region)
        ensure_bucket(s3, bucket, region, project_tag)
        ensure_iam(iam, aa, cfg["iam_role_name"], cfg["iam_profile_name"], bucket, project_tag)
        ensure_security_group(ec2, cfg["security_group_name"], project_tag)

    rev = upload_code_bundle(s3, bucket)
    print(f"\n[READY] AWS bootstrap complete (commit {rev}, bucket s3://{bucket})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
