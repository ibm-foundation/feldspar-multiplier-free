#!/bin/bash
LIB=/tmp/sky130.lib
OUT=$(yosys -q -p "read_verilog $2; synth -top $1 -flatten; dfflibmap -liberty $LIB; abc -liberty $LIB; stat -liberty $LIB" 2>/dev/null)
CELLS=$(echo "$OUT" | grep "Number of cells" | tail -1 | awk "{print \$4}")
AREA=$(echo "$OUT" | grep "Chip area" | tail -1 | awk "{print \$6}")
echo "$1 cells=$CELLS area_um2=$AREA"
