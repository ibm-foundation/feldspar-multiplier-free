// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<String> {
    if let Ok(p) = env::var("TWINDRAGON_CUDA_NVCC") {
        if !p.is_empty() && Path::new(&p).exists() {
            return Some(p);
        }
    }
    for cand in ["nvcc", "/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"] {
        if Command::new(cand).arg("--version").output().map(|o| o.status.success()).unwrap_or(false) {
            return Some(cand.to_string());
        }
    }
    None
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(twindragon_cuda)");
    println!("cargo:rerun-if-changed=../../metal/twindragon_metal_rt.mm");
    println!("cargo:rerun-if-changed=../../metal/twindragon_runtime.metal");
    println!("cargo:rerun-if-changed=../../cuda/twindragon_cuda_rt.cu");
    println!("cargo:rerun-if-env-changed=TWINDRAGON_CUDA");
    println!("cargo:rerun-if-env-changed=TWINDRAGON_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=TWINDRAGON_CUDA_NVCC");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));

    if target_os == "macos" {
        let mm_path = manifest_dir.join("../../metal/twindragon_metal_rt.mm");
        let obj_path = out_dir.join("twindragon_metal_rt.o");
        let lib_path = out_dir.join("libtwindragon_metal_rt.a");

        let status = Command::new("clang++")
            .args([
                "-std=c++17",
                "-O3",
                "-fobjc-arc",
                "-c",
                mm_path.to_str().unwrap(),
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("failed to invoke clang++ for twindragon_metal_rt.mm");
        assert!(status.success(), "clang++ failed compiling twindragon_metal_rt.mm");

        let status = Command::new("ar")
            .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
            .status()
            .expect("failed to invoke ar");
        assert!(status.success(), "ar failed archiving libtwindragon_metal_rt.a");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=twindragon_metal_rt");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=c++");
        return;
    }

    if target_os == "linux" && env::var("TWINDRAGON_CUDA").as_deref() != Ok("0") {
        if let Some(nvcc) = find_nvcc() {
            let cu_path = manifest_dir.join("../../cuda/twindragon_cuda_rt.cu");
            let obj_path = out_dir.join("twindragon_cuda_rt.o");
            let lib_path = out_dir.join("libtwindragon_cuda_rt.a");

            let mut cmd = Command::new(&nvcc);
            cmd.args([
                "-std=c++17",
                "-O3",
                "-Xcompiler",
                "-fPIC",
            ]);
            if let Ok(arch) = env::var("TWINDRAGON_CUDA_ARCH") {
                if !arch.is_empty() {
                    cmd.arg(format!("-arch={arch}"));
                }
            } else {
                // Multi-arch fatbin covering Ampere (A100/A10G), Ada (L4/L40S), and Hopper (H100)
                cmd.args([
                    "-gencode", "arch=compute_80,code=sm_80",
                    "-gencode", "arch=compute_86,code=sm_86",
                    "-gencode", "arch=compute_89,code=sm_89",
                    "-gencode", "arch=compute_90,code=sm_90",
                ]);
            }
            cmd.args([
                "-c",
                cu_path.to_str().unwrap(),
                "-o",
                obj_path.to_str().unwrap(),
            ]);

            let status = cmd.status().expect("failed to invoke nvcc for twindragon_cuda_rt.cu");
            assert!(status.success(), "nvcc failed compiling twindragon_cuda_rt.cu");

            let status = Command::new("ar")
                .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
                .status()
                .expect("failed to invoke ar");
            assert!(status.success(), "ar failed archiving libtwindragon_cuda_rt.a");

            println!("cargo:rustc-cfg=twindragon_cuda");
            println!("cargo:rustc-link-search=native={}", out_dir.display());
            for cuda_lib_dir in [
                "/usr/local/cuda/lib64",
                "/usr/local/cuda/targets/x86_64-linux/lib",
                "/usr/local/cuda/targets/sbsa-linux/lib",
                "/usr/lib/x86_64-linux-gnu",
            ] {
                if Path::new(cuda_lib_dir).exists() {
                    println!("cargo:rustc-link-search=native={cuda_lib_dir}");
                }
            }
            println!("cargo:rustc-link-lib=static=twindragon_cuda_rt");
            println!("cargo:rustc-link-lib=cudart");
            println!("cargo:rustc-link-lib=cublas");
            println!("cargo:rustc-link-lib=stdc++");
        }
    }
}
