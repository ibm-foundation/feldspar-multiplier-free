#!/usr/bin/env bash
# run_qemu.sh — cross-compile the exactness suite and run it under
# qemu-user for both a FEAT_SHA3 part (-cpu max) and a pre-SHA3 part
# (-cpu cortex-a57), so both dispatch arms are exercised with no arm
# hardware in the loop (the CI-less-environment path from the design doc).
# On an arm64 host just `make test` natively; QK_NO_SHA3=1 ./fk_test
# forces the generic arm on SHA3-capable machines.
set -eu
cd "$(dirname "$0")"

CROSS="${CROSS:-aarch64-linux-gnu-gcc}"
QEMU="${QEMU:-qemu-aarch64}"
command -v "$CROSS" >/dev/null || { echo "need $CROSS (or set CROSS=)"; exit 1; }
command -v "$QEMU"  >/dev/null || { echo "need $QEMU (or set QEMU=)"; exit 1; }

make clean >/dev/null
make CC="$CROSS" LDFLAGS=-static fk_test >/dev/null

rc=0
for cpu in max cortex-a57; do
    echo "== qemu -cpu $cpu =="
    "$QEMU" -cpu "$cpu" ./fk_test || rc=1
done
exit $rc
