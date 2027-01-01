// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// AWS EC2 F2 Custom Logic PCIe ID Definitions for Twindragon (`cl_twindragon`)
// =============================================================================
`ifndef CL_ID_DEFINES
`define CL_ID_DEFINES

  // CL_SH_ID0: [31:16] PCIe Device ID (0xF000..0xF0FF), [15:0] Vendor ID (0x1D0F Amazon)
  `define CL_SH_ID0 32'hF05D_1D0F

  // CL_SH_ID1: [31:16] Subsystem ID, [15:0] Subsystem Vendor ID
  `define CL_SH_ID1 32'h1D51_F31D

`endif
