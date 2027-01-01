# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Twindragon v0.2 CXL 3.0 Near-Memory Compute FPGA Proof-of-Concept Makefile
# =============================================================================
RTL_DIR := rtl
TB_DIR  := tb
BUILD   := build

RTL_CORE_SRCS := \
	$(RTL_DIR)/twindragon_t16_builder.sv \
	$(RTL_DIR)/twindragon_htwist_pe.sv \
	$(RTL_DIR)/twindragon_rht64.sv \
	$(RTL_DIR)/twindragon_htwist_engine.sv \
	$(RTL_DIR)/cxl_io_csr.sv \
	$(RTL_DIR)/cxl_hdm_arbiter.sv \
	$(RTL_DIR)/cxl_hdm_ram.sv

RTL_1CH_SRCS := $(RTL_CORE_SRCS) $(RTL_DIR)/twindragon_cxl_device_top.sv
RTL_4CH_SRCS := $(RTL_CORE_SRCS) $(RTL_DIR)/twindragon_cxl_multichan_top.sv

TB_1CH_SRC   := $(TB_DIR)/tb_twindragon_cxl_device.sv
TB_COSIM_CPP := $(TB_DIR)/tb_multichan_cosim.cpp

.PHONY: all lint-verilator sim-iverilog sim-verilator cosim-4ch cosim-f2 cosim-coded sim-lutram-parity synth-yosys synth-yosys-a8 synth-vivado verify-model verify-rust clean

all: lint-verilator sim-iverilog sim-verilator cosim-4ch verify-rust

# 1. Strict Verilator -Wall lint on 1-channel, 4-channel, F2, coded/emit, and LUTRAM tops (0 warnings)
lint-verilator:
	verilator --lint-only -Wall -I$(RTL_DIR) --top-module twindragon_cxl_device_top $(RTL_1CH_SRCS)
	verilator --lint-only -Wall -I$(RTL_DIR) --top-module twindragon_cxl_multichan_top $(RTL_4CH_SRCS)
	verilator --lint-only -Wall -I$(RTL_DIR) -If2/cl_twindragon/design -If2/tb --top-module cl_twindragon \
		$(RTL_4CH_SRCS) f2/cl_twindragon/design/axi_skid_reg.sv f2/cl_twindragon/design/axi4_to_cxl_mem_bridge.sv \
		f2/tb/sh_ddr_stub.sv f2/cl_twindragon/design/cl_twindragon.sv
	verilator --lint-only -Wall --top-module twindragon_emit_nearest $(RTL_DIR)/coded/twindragon_emit_nearest.sv
	verilator --lint-only -Wall --top-module twindragon_emit_4ch $(RTL_DIR)/coded/twindragon_emit_nearest.sv $(RTL_DIR)/coded/twindragon_emit_4ch.sv
	verilator --lint-only -Wall --top-module twindragon_t16_lutram -GUSE_LUTRAM_T16=1 $(RTL_DIR)/twindragon_t16_lutram.sv
	verilator --lint-only -Wall --top-module twindragon_t16_lutram -GUSE_LUTRAM_T16=0 $(RTL_DIR)/twindragon_t16_lutram.sv
	verilator --lint-only -Wall --top-module twindragon_htwist_pe_lutram -GUSE_LUTRAM_T16=1 $(RTL_DIR)/twindragon_t16_lutram.sv
	verilator --lint-only -Wall --top-module twindragon_htwist_pe_lutram -GUSE_LUTRAM_T16=0 $(RTL_DIR)/twindragon_t16_lutram.sv

# 2. Icarus Verilog 1-channel RTL simulation
sim-iverilog:
	@mkdir -p $(BUILD)
	iverilog -g2012 -I$(RTL_DIR) -o $(BUILD)/tb_twindragon_cxl.vvp $(RTL_1CH_SRCS) $(TB_1CH_SRC)
	vvp $(BUILD)/tb_twindragon_cxl.vvp

# 3. Verilator 1-channel RTL simulation (CXL.io, CXL 3.0 DVSEC, CXL.mem, H2/H3/H4)
sim-verilator:
	@mkdir -p $(BUILD)/verilator_1ch
	verilator --binary --timing -Wall -Wno-UNUSED -I$(RTL_DIR) \
		--Mdir $(BUILD)/verilator_1ch --top-module tb_twindragon_cxl_device \
		$(RTL_1CH_SRCS) $(TB_1CH_SRC)
	$(BUILD)/verilator_1ch/Vtb_twindragon_cxl_device

# 4. 4-Channel (128-PE) Verilator + Rust Crate End-to-End Co-Simulation (with VCD waveform)
cosim-4ch:
	@mkdir -p $(BUILD)
	rustc -O -C lto=thin --edition 2021 tools/gen_rust_vectors.rs \
		--extern twindragon_core=../target/release/libtwindragon_core.rlib \
		--extern twindragon_kernels=../target/release/libtwindragon_kernels.rlib \
		-L dependency=../target/release/deps \
		-o $(BUILD)/gen_rust_vectors
	$(BUILD)/gen_rust_vectors
	verilator --cc --exe --build --build-jobs 8 --trace -O3 -Wall -Wno-UNUSED -I$(RTL_DIR) \
		--Mdir $(BUILD)/verilator_4ch --top-module twindragon_cxl_multichan_top \
		$(RTL_4CH_SRCS) $(CURDIR)/$(TB_COSIM_CPP) -o Vtwindragon_cxl_multichan_top
	$(BUILD)/verilator_4ch/Vtwindragon_cxl_multichan_top

# 4b. AWS EC2 F2 `cl_twindragon` Shell Verilator Co-Simulation (OCL + PCIS + Bit-28/39 Broadcast)
cosim-f2:
	@mkdir -p $(BUILD)/verilator_f2
	verilator --cc --exe --build --build-jobs 8 -O3 -Wall \
		-I$(RTL_DIR) -If2/cl_twindragon/design -If2/tb \
		--Mdir $(BUILD)/verilator_f2 --top-module cl_twindragon \
		$(RTL_4CH_SRCS) f2/cl_twindragon/design/axi_skid_reg.sv \
		f2/cl_twindragon/design/axi4_to_cxl_mem_bridge.sv \
		f2/tb/sh_ddr_stub.sv f2/cl_twindragon/design/cl_twindragon.sv \
		$(CURDIR)/f2/tb/tb_cl_twindragon_f2.cpp -o Vcl_twindragon
	$(BUILD)/verilator_f2/Vcl_twindragon $(BUILD)/vectors

# 4c. Coded Core (T=0, T=2) + 4-Stage Emit Nearest (26,705 vectors) Verilator Co-Simulation
cosim-coded:
	@mkdir -p $(BUILD)/coded_emit $(BUILD)/coded_t0 $(BUILD)/coded_t2
	verilator --cc --exe --build --build-jobs 8 -O3 -Wall \
		--Mdir $(BUILD)/coded_emit --top-module twindragon_emit_nearest \
		-CFLAGS "-O3 -DTEST_EMIT -I$(CURDIR)/$(RTL_DIR)/coded" \
		$(RTL_DIR)/coded/twindragon_emit_nearest.sv $(CURDIR)/$(RTL_DIR)/coded/tb_coded_cosim.cpp -o Vemit_cosim
	$(BUILD)/coded_emit/Vemit_cosim
	verilator --cc --exe --build --build-jobs 8 -O3 -Wall -GHAS_TAIL2=0 \
		--Mdir $(BUILD)/coded_t0 --top-module twindragon_coded_4ch_core \
		-CFLAGS "-O3 -DTEST_CODED_T0 -I$(CURDIR)/$(RTL_DIR)/coded" \
		$(RTL_DIR)/coded/twindragon_coded_rom_t0.sv $(RTL_DIR)/coded/twindragon_coded_rom_t2.sv \
		$(RTL_DIR)/coded/twindragon_coded_pe.sv $(RTL_DIR)/coded/twindragon_coded_4ch_core.sv \
		$(CURDIR)/$(RTL_DIR)/coded/tb_coded_cosim.cpp -o Vcoded_t0_cosim
	$(BUILD)/coded_t0/Vcoded_t0_cosim
	verilator --cc --exe --build --build-jobs 8 -O3 -Wall -GHAS_TAIL2=1 \
		--Mdir $(BUILD)/coded_t2 --top-module twindragon_coded_4ch_core \
		-CFLAGS "-O3 -DTEST_CODED_T2 -I$(CURDIR)/$(RTL_DIR)/coded" \
		$(RTL_DIR)/coded/twindragon_coded_rom_t0.sv $(RTL_DIR)/coded/twindragon_coded_rom_t2.sv \
		$(RTL_DIR)/coded/twindragon_coded_pe.sv $(RTL_DIR)/coded/twindragon_coded_4ch_core.sv \
		$(CURDIR)/$(RTL_DIR)/coded/tb_coded_cosim.cpp -o Vcoded_t2_cosim
	$(BUILD)/coded_t2/Vcoded_t2_cosim

# 4d. Runtime-T16 Xilinx RAM32X1D Distributed LUTRAM Parity Verification (ACT_W=16 & ACT_W=8)
sim-lutram-parity:
	@mkdir -p $(BUILD)/t16_lutram_a16 $(BUILD)/t16_lutram_a8
	verilator --cc --exe --build --build-jobs 8 -O3 -Wall -GACT_W=16 \
		--Mdir $(BUILD)/t16_lutram_a16 --top-module tb_t16_lutram_parity_top \
		-CFLAGS "-O3 -DACT_W=16" \
		$(RTL_DIR)/twindragon_t16_builder.sv $(RTL_DIR)/twindragon_htwist_pe.sv $(RTL_DIR)/twindragon_t16_lutram.sv \
		$(TB_DIR)/tb_t16_lutram_parity_top.sv $(CURDIR)/$(TB_DIR)/tb_t16_lutram_parity.cpp -o Vt16_lutram_a16
	$(BUILD)/t16_lutram_a16/Vt16_lutram_a16
	verilator --cc --exe --build --build-jobs 8 -O3 -Wall -GACT_W=8 \
		--Mdir $(BUILD)/t16_lutram_a8 --top-module tb_t16_lutram_parity_top \
		-CFLAGS "-O3 -DACT_W=8" \
		$(RTL_DIR)/twindragon_t16_builder.sv $(RTL_DIR)/twindragon_htwist_pe.sv $(RTL_DIR)/twindragon_t16_lutram.sv \
		$(TB_DIR)/tb_t16_lutram_parity_top.sv $(CURDIR)/$(TB_DIR)/tb_t16_lutram_parity.cpp -o Vt16_lutram_a8
	$(BUILD)/t16_lutram_a8/Vt16_lutram_a8

# 5. Open-source Yosys UltraScale+ synthesis (verifies LUT/FF/CARRY8 & DSP == 0)
synth-yosys:
	yosys -s scripts/synth_yosys.ys

synth-yosys-a8:
	yosys -s scripts/synth_yosys_a8.ys

# 6. AMD/Xilinx Vivado out-of-context synthesis (XCVU47P)
synth-vivado:
	vivado -mode batch -source scripts/synth_vivado.tcl

# 7. Cycle-accurate Python model + static RTL checker
verify-model:
	python3 tools/cxl_nmc_sim.py --verify-rtl

# 8. Standalone Rust crate parity harness
verify-rust:
	@mkdir -p $(BUILD)
	rustc -O -C lto=thin --edition 2021 tools/verify_against_rust.rs \
		--extern twindragon_core=../target/release/libtwindragon_core.rlib \
		--extern twindragon_kernels=../target/release/libtwindragon_kernels.rlib \
		-L dependency=../target/release/deps \
		-o $(BUILD)/verify_against_rust
	$(BUILD)/verify_against_rust

clean:
	rm -rf $(BUILD)
