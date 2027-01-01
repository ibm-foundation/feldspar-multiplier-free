#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Fast auto-terminating Vivado 2025.2 XCVU47P (250 MHz) post-route benchmark
# for Code-to-Code `gemv_coded` (T=0, T=2) + Zero-FP `fld_emit` (~10-12 min).
# =============================================================================
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="${FELDSPAR_FPGA_BUCKET:-feldspar-fpga-${ACCOUNT_ID}-${REGION}}"
AMI_ID="${F2_DEV_AMI:-ami-01d857e067d2bbed4}"
INSTANCE_TYPE="${BUILD_INSTANCE_TYPE:-r6i.4xlarge}"
INSTANCE_PROFILE="${F2_INSTANCE_PROFILE:-feldspar-sweep-ec2-profile}"
TAG="$(date -u +%Y%m%d_%H%M%S)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FPGA_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/coded_bench"
cp "$FPGA_DIR"/rtl/coded/*.sv "$STAGE/coded_bench/"
cp "$SCRIPT_DIR/run_vivado_coded_bench.tcl" "$STAGE/coded_bench/"

TAR_LOCAL="$STAGE/coded_bench_bundle.tar.gz"
tar -czf "$TAR_LOCAL" -C "$STAGE" coded_bench
aws s3 cp "$TAR_LOCAL" "s3://${BUCKET}/src/coded_bench_${TAG}.tar.gz" --region "$REGION"

USER_DATA_FILE="$STAGE/userdata.sh"
cat > "$USER_DATA_FILE" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export HOME="\${HOME:-/root}"
export AWS_DEFAULT_REGION="${REGION}"

# Hard 60-minute safety watchdog so instance can never idle
(sleep 3600 && sudo shutdown -h now) &

WORKDIR=/tmp/coded_bench_run
OUTDIR="\${WORKDIR}/reports"
LOGFILE="\${WORKDIR}/vivado_coded.log"
mkdir -p "\${OUTDIR}"

cleanup() {
  echo "=== Uploading logs & reports to s3://${BUCKET}/coded_bench/${TAG}/ ===" | tee -a "\${LOGFILE}"
  aws s3 sync "\${OUTDIR}" "s3://${BUCKET}/coded_bench/${TAG}/reports/" --region "${REGION}" || true
  aws s3 cp "\${LOGFILE}" "s3://${BUCKET}/coded_bench/${TAG}/vivado_coded.log" --region "${REGION}" || true
  echo "DONE" | aws s3 cp - "s3://${BUCKET}/coded_bench/${TAG}/DONE" --region "${REGION}" || true
  sudo shutdown -h now
}
trap cleanup EXIT

exec > >(tee -a "\${LOGFILE}") 2>&1
echo "=== Starting coded_bench ${TAG} on \$(hostname) ==="

aws s3 cp "s3://${BUCKET}/src/coded_bench_${TAG}.tar.gz" "\${WORKDIR}/bundle.tar.gz" --region "${REGION}"
tar -xzf "\${WORKDIR}/bundle.tar.gz" -C "\${WORKDIR}"

# Locate Vivado 2025.2
if ! command -v vivado >/dev/null 2>&1; then
  for s in /opt/Xilinx/Vivado/*/settings64.sh /tools/Xilinx/Vivado/*/settings64.sh /opt/Xilinx/*/Vivado/settings64.sh; do
    if [ -f "\$s" ]; then
      echo "Sourcing \$s"
      # shellcheck disable=SC1090
      set +u
      source "\$s"
      set -u
      break
    fi
  done
fi
vivado -version

cd "\${WORKDIR}"
vivado -mode batch -nojournal -nolog \
  -source "\${WORKDIR}/coded_bench/run_vivado_coded_bench.tcl" \
  -tclargs "\${WORKDIR}/coded_bench" "\${OUTDIR}"

echo "=== Vivado coded_bench completed successfully ==="
EOF

IID="$(aws ec2 run-instances \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
  --instance-initiated-shutdown-behavior terminate \
  --metadata-options "HttpTokens=required,HttpEndpoint=enabled" \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":150,"VolumeType":"gp3","Encrypted":true,"DeleteOnTermination":true}}]' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=twindragon-coded-bench-${TAG}},{Key=Project,Value=twindragon-fpga}]" \
  --user-data "file://${USER_DATA_FILE}" \
  --query 'Instances[0].InstanceId' \
  --output text)"

echo "INSTANCE_ID=${IID}"
echo "TAG=${TAG}"
echo "S3_PREFIX=s3://${BUCKET}/coded_bench/${TAG}/"
