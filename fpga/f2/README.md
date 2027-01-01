# Twindragon v0.2 — AWS EC2 F2 (`XCVU47P` HBM) Bring-Up Package (`cl_twindragon`)

Maps the 4-channel (128-PE, 0-DSP48) `twindragon_cxl_multichan_top` accelerator directly onto the official AWS EC2 F2 `xdma_shell` (AMD Virtex UltraScale+ **VU47P HBM**):

- **AppPF BAR0 (`ocl_cl_*`, 32-bit AXI4-Lite):** `cxl_io_*` CSR + CXL 3.0 DVSEC (`0x1E98`) router
- **AppPF BAR4 (`sh_cl_dma_pcis_*`, 512-bit AXI4 XDMA):** `axi4_to_cxl_mem_bridge` → 4-channel URAM288 HDM (`LINE_ADDR_W=13`, 512 KiB/ch = 2 MiB total on-chip URAM; bit-28 `0x1000_0000` broadcast aperture delivers activations to all 4 channels in a single XDMA burst)
- **AppPF MSI-X IRQ 0:** global completion interrupt (`cl_sh_apppf_irq_req[0]`)
- **PCIe IDs:** `CL_SH_ID0 = 32'hF05D_1D0F`, `CL_SH_ID1 = 32'h1D51_F31D`

## Layout
- `cl_twindragon/design/` — `cl_twindragon.sv`, `axi4_to_cxl_mem_bridge.sv`, `cl_id_defines.vh`
- `cl_twindragon/build/scripts/synth_cl_twindragon.tcl` — official `aws-fpga` `f2` branch Vivado synthesis script (DSP packing naturally enabled)
- `cl_twindragon/build/constraints/` — user synthesis, timing, and P&R `.xdc` files
- `tb/` — `tb_cl_twindragon_f2.cpp` + `sh_ddr_stub.sv` (Verilator co-sim against official `cl_ports.vh` & Rust golden vectors)
- `software/` — `twindragon_f2_bench.c` + `Makefile` (real AWS FPGA SDK BAR0 + XDMA BAR4 benchmark)
- `scripts/` — `launch_vivado_build.sh`, `on_instance_build_afi.sh`, `launch_f2_bench.sh`

## Quick Start (After 1-Click Free Marketplace AMI Opt-In)
1. Accept the free (\$0.00/hr) **FPGA Developer AMI (Ubuntu)** Marketplace terms once:
   https://aws.amazon.com/marketplace/pp?sku=e4txuxx6uz6371b7tgmotozac
2. Launch the auto-terminating `r6i.4xlarge` VU47P Vivado P&R + AFI build in `us-east-1` (uploads DCP + timing/utilization/power reports + AFI ID to `s3://feldspar-fpga-000000000000-us-east-1/builds/<tag>/`):
   ```bash
   ./fpga/f2/scripts/launch_vivado_build.sh
   ```
3. Once the AFI reaches `available` and the 24-vCPU F-instance quota clears, run the auto-terminating live VU47P benchmark on `f2.6xlarge` (Spot ~\$0.67/hr in `us-east-1d`):
   ```bash
   ./fpga/f2/scripts/launch_f2_bench.sh agfi-xxxxxxxxxxxxxxxxx spot
   ```
