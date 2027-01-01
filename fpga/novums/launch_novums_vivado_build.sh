#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Compiles ready-to-upload Novums.co `.bit` bitstreams (Arty A7-100T &
# Nexys Video) using Vivado 2025.2 on an auto-terminating Spot `c6i.4xlarge`
# (~$0.22/hr -> ~$0.03 total) in `us-east-1`, uploading bitstreams & Vivado
# timing/utilization/power reports to S3.
# =============================================================================
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="${TWINDRAGON_FPGA_BUCKET:-twindragon-fpga-${ACCOUNT_ID}-${REGION}}"
AMI_ID="${F2_DEV_AMI:-ami-01d857e067d2bbed4}"
INSTANCE_PROFILE="${F2_INSTANCE_PROFILE:-feldspar-sweep-ec2-profile}"
TAG="$(date -u +%Y%m%d_%H%M%S)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FPGA_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/rtl" "$STAGE/novums/rom" "$STAGE/novums/constraints"
cp "$FPGA_DIR"/rtl/*.sv "$FPGA_DIR"/rtl/twindragon_cxl_defs.svh "$STAGE/rtl/"
cp "$SCRIPT_DIR"/uart_tx.sv "$SCRIPT_DIR"/twindragon_novums_bist_top.sv "$SCRIPT_DIR"/build_novums_bit.tcl "$STAGE/novums/"
cp "$SCRIPT_DIR"/rom/* "$STAGE/novums/rom/"
cp "$SCRIPT_DIR"/constraints/* "$STAGE/novums/constraints/"

tar -czf "$STAGE/novums_bundle.tar.gz" -C "$STAGE" rtl novums
aws s3 cp "$STAGE/novums_bundle.tar.gz" "s3://${BUCKET}/src/novums_bundle.tar.gz" --region "$REGION"

cat > "$STAGE/userdata.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export HOME=/root
export USER=root
(sleep 3600 && shutdown -h now) &
WORKDIR="/tmp/novums_build"
mkdir -p "\$WORKDIR"
LOG="\$WORKDIR/build.log"
exec > >(tee -a "\$LOG") 2>&1

cleanup() {
  local rc=\$?
  echo "=== Novums Vivado build exiting rc=\$rc at \$(date -u) ==="
  aws s3 cp "\$LOG" "s3://${BUCKET}/novums/${TAG}/build.log" --region "${REGION}" || true
  for b in arty_a7_100t nexys_video; do
    if [ -d "\$WORKDIR/novums/out_\${b}" ]; then
      aws s3 sync "\$WORKDIR/novums/out_\${b}" "s3://${BUCKET}/novums/${TAG}/\${b}/" --region "${REGION}" || true
    fi
  done
  sudo shutdown -h now || true
}
trap cleanup EXIT

for vdir in /opt/Xilinx/Vivado/* /tools/Xilinx/Vivado/* /opt/Xilinx/*/Vivado; do
  if [ -f "\$vdir/settings64.sh" ]; then
    set +u; source "\$vdir/settings64.sh"; set -u
    break
  fi
done
vivado -version

aws s3 cp "s3://${BUCKET}/src/novums_bundle.tar.gz" "\$WORKDIR/novums_bundle.tar.gz" --region "${REGION}"
tar -xzf "\$WORKDIR/novums_bundle.tar.gz" -C "\$WORKDIR"
cd "\$WORKDIR/novums"

for board in nexys_video arty_a7_100t; do
  echo "=== Building bitstream for \${board} ==="
  vivado -mode batch -source build_novums_bit.tcl -tclargs "\$board" || echo "WARN: \${board} failed"
done
EOF

IID="$(aws ec2 run-instances \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type c6i.4xlarge \
  --instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time"}}' \
  --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
  --instance-initiated-shutdown-behavior terminate \
  --metadata-options "HttpTokens=required,HttpEndpoint=enabled" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=twindragon-novums-bit-${TAG}},{Key=Project,Value=twindragon-fpga}]" \
  --user-data "file://${STAGE}/userdata.sh" \
  --query 'Instances[0].InstanceId' \
  --output text)"

echo "Launched Spot c6i.4xlarge for Novums bitstreams: ${IID} (tag: ${TAG})"
echo "Artifacts will upload to: s3://${BUCKET}/novums/${TAG}/"
