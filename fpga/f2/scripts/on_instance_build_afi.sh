#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Runs INSIDE an AWS FPGA Developer AMI (Ubuntu/Rocky) build instance in us-east-1.
# Builds the real XCVU47P post-route DCP for `cl_twindragon` (250 MHz, xdma_shell),
# uploads Vivado timing/utilization/power reports + DCP tarball to S3, submits
# `aws ec2 create-fpga-image` (AFI), and powers off (auto-terminating EC2).
# =============================================================================
set -euo pipefail

export HOME="${HOME:-/root}"
export USER="${USER:-root}"
BUCKET="${1:?usage: on_instance_build_afi.sh <s3-bucket> <tag>}"
TAG="${2:-$(date -u +%Y%m%d_%H%M%S)}"
REGION="us-east-1"
WORKDIR="/home/ubuntu/twindragon_build"
[ -d "/home/rocky" ] && WORKDIR="/home/rocky/twindragon_build"
mkdir -p "$WORKDIR"
LOG="$WORKDIR/build_${TAG}.log"

exec > >(tee -a "$LOG") 2>&1

cleanup_and_shutdown() {
  local rc=$?
  echo "=== Build exiting with rc=$rc at $(date -u) ==="
  aws s3 cp "$LOG" "s3://${BUCKET}/builds/${TAG}/build.log" --region "$REGION" || true
  if [ -d "${CL_DIR:-/nonexistent}/build/scripts" ]; then
    for vl in "${CL_DIR}/build/scripts/"*.vivado.log; do
      [ -f "$vl" ] && aws s3 cp "$vl" "s3://${BUCKET}/builds/${TAG}/$(basename "$vl")" --region "$REGION" || true
    done
  fi
  if [ -d "${CL_DIR:-/nonexistent}/build/reports" ]; then
    aws s3 sync "${CL_DIR}/build/reports" "s3://${BUCKET}/builds/${TAG}/reports/" --region "$REGION" || true
  fi
  if [ -d "${WORKDIR:-/nonexistent}/mac_compare_out" ]; then
    aws s3 sync "${WORKDIR}/mac_compare_out" "s3://${BUCKET}/builds/${TAG}/mac_compare/" --region "$REGION" || true
  fi
  echo "Powering off instance (auto-terminate enabled)..."
  sudo shutdown -h now || true
}
trap cleanup_and_shutdown EXIT

echo "=== Twindragon AWS F2 VU47P Vivado AFI Build ($TAG) ==="
date -u
uname -a
nproc
free -h
df -h

# Ensure Vivado is on PATH (FPGA Developer AMI installs under /opt/Xilinx/Vivado/* or /tools/Xilinx/Vivado/*)
if ! command -v vivado >/dev/null 2>&1; then
  for vdir in /opt/Xilinx/Vivado/* /tools/Xilinx/Vivado/* /opt/Xilinx/*/Vivado; do
    if [ -f "$vdir/settings64.sh" ]; then
      echo "Sourcing Vivado from $vdir/settings64.sh"
      set +u
      source "$vdir/settings64.sh"
      set -u
      break
    fi
  done
fi
vivado -version

# Clone official aws-fpga F2 HDK
cd "$WORKDIR"
if [ ! -d aws-fpga ]; then
  git clone --depth 1 --branch f2 https://github.com/aws/aws-fpga.git
fi
cd "$WORKDIR/aws-fpga"
# Clear positional args so hdk_setup.sh doesn't inherit $1 (bucket) / $2 (tag)
set --
set +u
source hdk_setup.sh
set -u

# Fetch and unpack Twindragon CL bundle from S3
export CL_DIR="$HDK_DIR/cl/developer_designs/cl_twindragon"
rm -rf "$CL_DIR"
mkdir -p "$CL_DIR"
aws s3 cp "s3://${BUCKET}/src/cl_twindragon_bundle.tar.gz" "$WORKDIR/cl_twindragon_bundle.tar.gz" --region "$REGION"
tar -xzf "$WORKDIR/cl_twindragon_bundle.tar.gz" -C "$CL_DIR"

# Create official HDK script symlinks (matching CL_TEMPLATE)
cd "$CL_DIR/build/scripts"
for f in aws_build_dcp_from_cl.py build_all.tcl build_level_1_cl.tcl encrypt.tcl; do
  ln -sf "$HDK_SHELL_DIR/build/scripts/$f" "$f"
done

# Upload early heartbeat so caller can verify boot + Vivado setup immediately
aws s3 cp "$LOG" "s3://${BUCKET}/builds/${TAG}/build_started.log" --region "$REGION" || true

echo "=== Launching Vivado Synthesis + P&R for cl_twindragon (xdma_shell, default A1=250MHz) ==="
python3 aws_build_dcp_from_cl.py \
  -c cl_twindragon \
  -m xdma_shell \
  --no-encrypt \
  -t "$TAG"

echo "=== Vivado Build Finished! Collecting DCP Tarball & Reports ==="
TARBALL="$CL_DIR/build/checkpoints/${TAG}.Developer_CL.tar"
if [ ! -f "$TARBALL" ]; then
  TARBALL=$(ls -1t "$CL_DIR/build/checkpoints/"*.Developer_CL.tar | head -n 1)
fi
TAR_NAME=$(basename "$TARBALL")
echo "DCP Tarball: $TARBALL"

aws s3 cp "$TARBALL" "s3://${BUCKET}/builds/${TAG}/${TAR_NAME}" --region "$REGION"
aws s3 sync "$CL_DIR/build/reports" "s3://${BUCKET}/builds/${TAG}/reports/" --region "$REGION"

# Print key summary numbers into the log
grep -E "CLB LUTs|DSPs|Block RAM Tile|URAM|WNS\(ns\)|TNS\(ns\)|Total On-Chip Power" \
  "$CL_DIR/build/reports/"*.rpt 2>/dev/null | head -n 40 || true

echo "=== Submitting AWS EC2 create-fpga-image (AFI) ==="
aws ec2 create-fpga-image \
  --region "$REGION" \
  --name "twindragon-cxl-vu47p-${TAG}" \
  --description "Twindragon v0.2 4ch 128-PE 0-DSP48 H-Twist Near-Memory Compute (cl_twindragon, xdma_shell, 250MHz)" \
  --input-storage-location "Bucket=${BUCKET},Key=builds/${TAG}/${TAR_NAME}" \
  --logs-storage-location "Bucket=${BUCKET},Key=builds/${TAG}/afi-logs/" \
  --output json | tee "$WORKDIR/afi_${TAG}.json"

aws s3 cp "$WORKDIR/afi_${TAG}.json" "s3://${BUCKET}/builds/${TAG}/afi.json" --region "$REGION"

# Run controlled 6-way apples-to-apples Vivado 2025.2 XCVU47P 250 MHz MAC comparison
if [ -f "$CL_DIR/mac_compare/run_vivado_mac_compare.tcl" ]; then
  echo "=== Running 6-way Vivado 2025.2 XCVU47P 250 MHz H-Twist vs MAC Baseline Study ==="
  mkdir -p "$WORKDIR/mac_compare_out"
  vivado -mode batch \
    -log "$WORKDIR/mac_compare_out/mac_compare.vivado.log" \
    -nojournal \
    -source "$CL_DIR/mac_compare/run_vivado_mac_compare.tcl" \
    -tclargs "$CL_DIR/mac_compare" "$WORKDIR/mac_compare_out"
  aws s3 sync "$WORKDIR/mac_compare_out" "s3://${BUCKET}/builds/${TAG}/mac_compare/" --region "$REGION"
  cat "$WORKDIR/mac_compare_out/mac_compare_summary.txt" || true
fi

echo "=== DONE! AFI submitted and reports uploaded to s3://${BUCKET}/builds/${TAG}/ ==="
