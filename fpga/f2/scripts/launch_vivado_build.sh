#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# One-command launcher: packages `cl_twindragon` + RTL + Rust vectors, uploads to
# S3 (`twindragon-fpga-000000000000-us-east-1`), and launches a hardened,
# auto-terminating `r6i.4xlarge` (16 vCPU, 128 GiB RAM) FPGA Developer AMI
# build instance in `us-east-1` to produce the real VU47P DCP & AFI.
#
# Prerequisite (one-time free Marketplace opt-in):
#   Ubuntu 1.19.4 (ami-01d857e067d2bbed4):
#     https://aws.amazon.com/marketplace/pp?sku=e4txuxx6uz6371b7tgmotozac
#   OR Rocky 1.19.5 (ami-00a9175da40155cbe):
#     https://aws.amazon.com/marketplace/pp?sku=dhd5uoidkh9mqmlv5jargxaqt
# =============================================================================
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="${TWINDRAGON_FPGA_BUCKET:-twindragon-fpga-${ACCOUNT_ID}-${REGION}}"
AMI_ID="${F2_DEV_AMI:-ami-01d857e067d2bbed4}"
INSTANCE_TYPE="${BUILD_INSTANCE_TYPE:-r6i.4xlarge}"
INSTANCE_PROFILE="${F2_INSTANCE_PROFILE:-feldspar-sweep-ec2-profile}"
TAG="$(date -u +%Y%m%d_%H%M%S)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FPGA_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=== 1. Packaging cl_twindragon bundle ==="
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/design" "$STAGE/build/scripts" "$STAGE/build/constraints" "$STAGE/software" "$STAGE/vectors" "$STAGE/mac_compare"
cp "$FPGA_DIR"/rtl/*.sv "$FPGA_DIR"/rtl/twindragon_cxl_defs.svh "$STAGE/design/"
cp "$FPGA_DIR"/rtl/mac_baseline/*.sv "$STAGE/mac_compare/"
cp "$FPGA_DIR"/rtl/twindragon_t16_builder.sv "$FPGA_DIR"/rtl/twindragon_htwist_pe.sv "$STAGE/mac_compare/"
cp "$SCRIPT_DIR/run_vivado_mac_compare.tcl" "$STAGE/mac_compare/"
cp "$FPGA_DIR"/f2/cl_twindragon/design/* "$STAGE/design/"
cp "$FPGA_DIR"/f2/cl_twindragon/build/scripts/* "$STAGE/build/scripts/"
cp "$FPGA_DIR"/f2/cl_twindragon/build/constraints/* "$STAGE/build/constraints/"
cp "$FPGA_DIR"/f2/software/* "$STAGE/software/"
if [ -d "$FPGA_DIR/build/vectors" ]; then
  cp "$FPGA_DIR"/build/vectors/*.bin "$STAGE/vectors/" || true
fi

TAR_LOCAL="$STAGE/cl_twindragon_bundle.tar.gz"
tar -czf "$TAR_LOCAL" -C "$STAGE" design build software vectors mac_compare
aws s3 cp "$TAR_LOCAL" "s3://${BUCKET}/src/cl_twindragon_bundle.tar.gz" --region "$REGION"
aws s3 cp "$SCRIPT_DIR/on_instance_build_afi.sh" "s3://${BUCKET}/src/on_instance_build_afi.sh" --region "$REGION"
echo "Uploaded bundle & build script to s3://${BUCKET}/src/"

echo "=== 2. Launching auto-terminating ${INSTANCE_TYPE} (${AMI_ID}) in ${REGION} ==="
USER_DATA_FILE="$STAGE/userdata.sh"
cat > "$USER_DATA_FILE" <<EOF
#!/usr/bin/env bash
set -euo pipefail
# Hard 4-hour safety watchdog so the instance can never idle overnight
(sleep 14400 && shutdown -h now) &
aws s3 cp "s3://${BUCKET}/src/on_instance_build_afi.sh" /tmp/on_instance_build_afi.sh --region "${REGION}"
chmod +x /tmp/on_instance_build_afi.sh
exec /tmp/on_instance_build_afi.sh "${BUCKET}" "${TAG}"
EOF

IID="$(aws ec2 run-instances \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
  --instance-initiated-shutdown-behavior terminate \
  --metadata-options "HttpTokens=required,HttpEndpoint=enabled" \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":200,"VolumeType":"gp3","Encrypted":true,"DeleteOnTermination":true}}]' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=twindragon-vu47p-build-${TAG}},{Key=Project,Value=twindragon-fpga}]" \
  --user-data "file://${USER_DATA_FILE}" \
  --query 'Instances[0].InstanceId' \
  --output text)"

echo "Launched build instance: ${IID} (tag: ${TAG})"
echo "Monitor logs/reports at: s3://${BUCKET}/builds/${TAG}/"
echo "Or attach via SSM:       aws ssm start-session --region ${REGION} --target ${IID}"
