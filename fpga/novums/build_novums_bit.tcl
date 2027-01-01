# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# One-command Vivado Batch Bitstream Builder for Novums.co Boards
# Usage:
#   vivado -mode batch -source build_novums_bit.tcl -tclargs arty_a7_100t
#   vivado -mode batch -source build_novums_bit.tcl -tclargs nexys_video
# =============================================================================
set board [lindex $argv 0]
if {$board eq ""} { set board "arty_a7_100t" }

if {$board eq "arty_a7_100t"} {
    set part "xc7a100tcsg324-1"
    set xdc  "constraints/arty_a7_100t.xdc"
    set actw 16
} elseif {$board eq "nexys_video"} {
    set part "xc7a200tsbg484-1"
    set xdc  "constraints/nexys_video.xdc"
    set actw 16
} else {
    error "Unknown board: $board (expected arty_a7_100t or nexys_video)"
}

file mkdir "out_${board}"
create_project -in_memory -part $part

read_verilog -sv [list \
    ../rtl/twindragon_t16_builder.sv \
    ../rtl/twindragon_htwist_pe.sv \
    ../rtl/twindragon_rht64.sv \
    ../rtl/twindragon_htwist_engine.sv \
    ../rtl/cxl_io_csr.sv \
    ../rtl/cxl_hdm_arbiter.sv \
    ../rtl/cxl_hdm_ram.sv \
    ../rtl/twindragon_cxl_device_top.sv \
    uart_tx.sv \
    twindragon_novums_bist_top.sv \
]
add_files -norecurse [list rom/bist_hdm_init.mem rom/bist_exp_out.mem]
read_xdc $xdc

synth_design -top twindragon_novums_bist_top -part $part \
    -include_dirs [list ../rtl rom] \
    -generic ACT_W=$actw

opt_design
place_design
phys_opt_design
route_design

set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
report_utilization -file "out_${board}/utilization.rpt"
report_timing_summary -file "out_${board}/timing.rpt"
report_power -file "out_${board}/power.rpt"
write_bitstream -force "out_${board}/twindragon_${board}.bit"
puts "=== DONE: out_${board}/twindragon_${board}.bit ==="
