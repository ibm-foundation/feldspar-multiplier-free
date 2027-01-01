#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# One-command live VU47P benchmark launcher on AWS EC2 `f2.6xlarge` (Spot by
# default, ~$0.67/hr in us-east-1d; auto-terminates immediately after benchmark).
#
# Usage:
#   ./fpga/f2/scripts/launch_f2_bench.sh <agfi-id> [spot|ondemand]
# =============================================================================
set -euo pipefail

AGFI_ID="${1:?usage: launch_f2_bench.sh <agfi-xxxxxxxxxxxxxxxxx> [spot|ondemand]}"
MODE="${2:-spot}"
REGION="${AWS_REGION:-us-east-1}"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="${TWINDRAGON_FPGA_BUCKET:-twindragon-fpga-${ACCOUNT_ID}-${REGION}}"
AMI_ID="${F2_DEV_AMI:-ami-01d857e067d2bbed4}"
INSTANCE_PROFILE="${F2_INSTANCE_PROFILE:-feldspar-sweep-ec2-profile}"
TAG="$(date -u +%Y%m%d_%H%M%S)"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cat > "$STAGE/f2_bench_userdata.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export HOME="\${HOME:-/root}"
export USER="\${USER:-root}"
(sleep 1800 && shutdown -h now) &
LOG="/tmp/f2_bench_${TAG}.log"
exec > >(tee -a "\$LOG") 2>&1
trap 'aws s3 cp "\$LOG" "s3://${BUCKET}/bench/${TAG}/f2_bench.log" --region "${REGION}" || true; sudo shutdown -h now || true' EXIT

echo "=== Live AWS EC2 F2 (VU47P HBM) Benchmark (${AGFI_ID}) ==="
date -u
cd /tmp
git clone --depth 1 --branch f2 https://github.com/aws/aws-fpga.git
cd /tmp/aws-fpga
set --
set +u
source sdk_setup.sh
set -u

sudo fpga-clear-local-image -S 0
sudo fpga-load-local-image -S 0 -I "${AGFI_ID}"
sudo fpga-describe-local-image -S 0 -H

# Load XDMA driver if not already loaded
if [ ! -e /dev/xdma0_h2c_0 ]; then
  cd /tmp/aws-fpga/sdk/linux_kernel_drivers/xdma
  make && sudo make install && sudo modprobe xdma
fi

mkdir -p /tmp/twindragon_f2
aws s3 cp "s3://${BUCKET}/src/cl_twindragon_bundle.tar.gz" /tmp/cl_twindragon_bundle.tar.gz --region "${REGION}"
tar -xzf /tmp/cl_twindragon_bundle.tar.gz -C /tmp/twindragon_f2

cd /tmp/twindragon_f2/software
make
sudo ./twindragon_f2_bench /tmp/twindragon_f2/vectors 500
echo "=== LIVE VU47P BENCHMARK COMPLETE ==="
EOF

EXTRA_ARGS=()
if [ "$MODE" = "spot" ]; then
  EXTRA_ARGS+=(--instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time"}}')
fi

IID="$(aws ec2 run-instances \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type f2.6xlarge \
  --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
  --instance-initiated-shutdown-behavior terminate \
  --metadata-options "HttpTokens=required,HttpEndpoint=enabled" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=twindragon-f2-bench-${TAG}},{Key=Project,Value=twindragon-fpga}]" \
  --user-data "file://${STAGE}/f2_bench_userdata.sh" \
  "${EXTRA_ARGS[@]}" \
  --query 'Instances[0].InstanceId' \
  --output text)"

echo "Launched f2.6xlarge (${MODE}): ${IID}"
echo "Live VU47P benchmark results will upload to: s3://${BUCKET}/bench/${TAG}/f2_bench.log"
