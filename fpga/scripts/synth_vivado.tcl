# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Non-Project-Mode Vivado Synthesis Script for Twindragon CXL 3.0 NMC PoC
# Target: AMD/Xilinx Virtex UltraScale+ XCVU47P (Alveo U55C / HBM2)
# Usage:  vivado -mode batch -source scripts/synth_vivado.tcl
# =============================================================================
set part "xcvu47p-fsvh2892-2-e"
set top  "twindragon_cxl_multichan_top"
set out_dir "build/vivado"
file mkdir $out_dir

read_verilog -sv [list \
    rtl/twindragon_t16_builder.sv \
    rtl/twindragon_htwist_pe.sv \
    rtl/twindragon_rht64.sv \
    rtl/twindragon_htwist_engine.sv \
    rtl/cxl_io_csr.sv \
    rtl/cxl_hdm_arbiter.sv \
    rtl/cxl_hdm_ram.sv \
    rtl/twindragon_cxl_device_top.sv \
    rtl/twindragon_cxl_multichan_top.sv \
]
set_property include_dirs [list rtl] [current_fileset]
read_xdc constraints/twindragon_cxl_timing.xdc

# Out-of-context synthesis (user logic sits behind hardened CXL IP)
# Pass -generic ACT_W=8 for ultra-compact A8 LUTRAM footprint matching paper Sec. 6
synth_design -top $top -part $part -mode out_of_context -flatten_hierarchy rebuilt

report_utilization -hierarchical -file $out_dir/utilization.rpt
report_timing_summary -file $out_dir/timing_summary.rpt
write_checkpoint -force $out_dir/post_synth.dcp

puts "Synthesis complete. Check $out_dir/utilization.rpt (verify DSPs == 0)."
