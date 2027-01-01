// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=TWINDRAGON_USE_OPENBLAS");
    println!("cargo:rustc-check-cfg=cfg(twindragon_openblas)");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        // Link Apple Accelerate for hardware AMX matrix coprocessor GEMM (cblas_sgemm) on Apple Silicon.
        println!("cargo:rustc-link-lib=framework=Accelerate");
    } else if target_os == "linux" && env::var("TWINDRAGON_USE_OPENBLAS").as_deref() == Ok("1") {
        // Optional Linux OpenBLAS (AVX2/AVX-512 cblas_sgemm) for high-throughput cloud CPU prefill.
        println!("cargo:rustc-cfg=twindragon_openblas");
        println!("cargo:rustc-link-lib=openblas");
    }
}
