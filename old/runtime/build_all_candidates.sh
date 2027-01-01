#!/bin/sh
# Parity check: every candidate must build feldspar-chat + fc_bench from
# a clean tree. Run from runtime/.
set -u
fails=0
for c in example codec-vehicle llama mup; do   # archived: archive/feldspar-v1 archive/feldspar-dq archive/neon-v1
    make clean >/dev/null 2>&1
    if make ENGINE=feldspar FELDSPAR_CANDIDATE=$c fc_bench feldspar-chat \
         >/dev/null 2>&1; then
        echo "BUILD OK   $c"
    else
        echo "BUILD FAIL $c"
        make ENGINE=feldspar FELDSPAR_CANDIDATE=$c fc_bench 2>&1 | tail -4
        fails=$((fails + 1))
    fi
done
make clean >/dev/null 2>&1
if make >/dev/null 2>&1; then echo "BUILD OK   stub"; else
    echo "BUILD FAIL stub"; fails=$((fails + 1)); fi
exit $fails
