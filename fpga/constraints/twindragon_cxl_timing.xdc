# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Twindragon v0.2 CXL-NMC FPGA PoC — Reference Vivado Constraints
# Target: AMD/Xilinx Alveo U55C / Virtex UltraScale+ XCVU47P (HBM2)
#         (portable to Versal CPM5 / Intel Agilex 7 R-Tile with vendor CXL IP)
# =============================================================================

# Primary CXL user logic & NMC clock: 250 MHz (4.0 ns period)
# Matches PCIe Gen4/Gen5 x8/x16 512-bit user clock domain.
create_clock -period 4.000 -name cxl_clk [get_ports clk]

# False path on asynchronous active-low reset input
set_false_path -from [get_ports rst_n]

# Keep zero-DSP select-add structure explicit (prevent tool from inferring DSPs
# on the 64-bit accumulators — pure CARRY8 fabric easily closes 250+ MHz).
set_property USE_DSP no [get_cells -hierarchical -filter {NAME =~ *u_pe*}]
set_property USE_DSP no [get_cells -hierarchical -filter {NAME =~ *u_t16_builder*}]
