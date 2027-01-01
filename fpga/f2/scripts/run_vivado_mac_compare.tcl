# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Controlled Apples-to-Apples Vivado 2025.2 XCVU47P (250 MHz) Post-Route Study
#
# Runs identical OOC synthesis -> opt_design -> place_design -> route_design ->
# report_utilization / report_timing_summary / report_power on:
#   1. htwist_a16      : 4ch (128 PEs, 512 w/cyc) H-Twist select-add, ACT_W=16
#   2. htwist_a8       : 4ch (128 PEs, 512 w/cyc) H-Twist select-add, ACT_W=8
#   3. mac_dsp_a16     : 4ch (128 lanes, 512 MACs/cyc) INT4xINT16 DSP48E2
#   4. mac_dsp_a8      : 4ch (128 lanes, 512 MACs/cyc) INT4xINT8  DSP48E2
#   5. mac_lut_a16     : 4ch (128 lanes, 512 MACs/cyc) INT4xINT16 LUT-only (0 DSP)
#   6. mac_lut_a8      : 4ch (128 lanes, 512 MACs/cyc) INT4xINT8  LUT-only (0 DSP)
#
# Usage: vivado -mode batch -source run_vivado_mac_compare.tcl -tclargs <src_dir> <out_dir>
# =============================================================================

set src_dir [lindex $argv 0]
set out_dir [lindex $argv 1]
set part    "xcvu47p-fsvh2892-2-e"
file mkdir $out_dir

set configs [list \
    [list "htwist_a16"  "twindragon_htwist_4ch_core" [list "ACT_W=16"]               [list "${src_dir}/twindragon_t16_builder.sv" "${src_dir}/twindragon_htwist_pe.sv" "${src_dir}/twindragon_htwist_4ch_core.sv"]] \
    [list "htwist_a8"   "twindragon_htwist_4ch_core" [list "ACT_W=8"]                [list "${src_dir}/twindragon_t16_builder.sv" "${src_dir}/twindragon_htwist_pe.sv" "${src_dir}/twindragon_htwist_4ch_core.sv"]] \
    [list "mac_dsp_a16" "mac_baseline_4ch_core"    [list "ACT_W=16" "USE_DSP_EN=1"] [list "${src_dir}/mac_baseline_pe.sv" "${src_dir}/mac_baseline_4ch_core.sv"]] \
    [list "mac_dsp_a8"  "mac_baseline_4ch_core"    [list "ACT_W=8"  "USE_DSP_EN=1"] [list "${src_dir}/mac_baseline_pe.sv" "${src_dir}/mac_baseline_4ch_core.sv"]] \
    [list "mac_lut_a16" "mac_baseline_4ch_core"    [list "ACT_W=16" "USE_DSP_EN=0"] [list "${src_dir}/mac_baseline_pe.sv" "${src_dir}/mac_baseline_4ch_core.sv"]] \
    [list "mac_lut_a8"  "mac_baseline_4ch_core"    [list "ACT_W=8"  "USE_DSP_EN=0"] [list "${src_dir}/mac_baseline_pe.sv" "${src_dir}/mac_baseline_4ch_core.sv"]] \
]

set sum_fh [open "${out_dir}/mac_compare_summary.txt" "w"]
puts $sum_fh "config,top,WNS_ns,TNS_ns,WHS_ns,THS_ns,Fmax_MHz"

foreach cfg $configs {
    set name     [lindex $cfg 0]
    set top_mod  [lindex $cfg 1]
    set generics [lindex $cfg 2]
    set files    [lindex $cfg 3]

    puts "======================================================================"
    puts "=== Running Vivado 2025.2 XCVU47P 250 MHz OOC P&R: $name ($top_mod) ==="
    puts "======================================================================"

    create_project -in_memory -part $part
    foreach f $files {
        read_verilog -sv $f
    }

    set synth_cmd [list synth_design -mode out_of_context -top $top_mod -part $part]
    foreach g $generics {
        lappend synth_cmd -generic $g
    }
    eval $synth_cmd

    # 250 MHz (4.000 ns) target clock
    create_clock -name clk -period 4.000 [get_ports clk]

    opt_design
    place_design
    phys_opt_design
    route_design

    report_utilization -file "${out_dir}/${name}_util.rpt"
    report_timing_summary -delay_type min_max -max_paths 5 -file "${out_dir}/${name}_timing.rpt"
    report_power -file "${out_dir}/${name}_power.rpt"

    set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
    set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
    set period_eff [expr {4.000 - $wns}]
    set fmax [expr {1000.0 / $period_eff}]
    puts $sum_fh [format "%s,%s,%.3f,0,%.3f,0,%.1f" $name $top_mod $wns $whs $fmax]
    flush $sum_fh

    close_project
}

close $sum_fh
puts "=== ALL 6 APPLES-TO-APPLES VIVADO XCVU47P P&R RUNS COMPLETED! ==="
