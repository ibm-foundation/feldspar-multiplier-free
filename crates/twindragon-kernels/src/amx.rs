// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! High-Throughput Batched Prefill GEMM (`cblas_sgemm` + Pure-Rust Cache-Blocked SIMD Fallback).
//!
//! Zero external Cargo dependencies:
//! - **macOS (Apple Silicon)**: links directly against `Accelerate.framework` for hardware AMX `cblas_sgemm`.
//! - **Linux/Unix**: supports compile-time `TWINDRAGON_USE_OPENBLAS=1` (`twindragon_openblas`) AND runtime
//!   `dlopen` auto-detection of `libopenblas.so.0` / `libopenblas.so` / `libblas.so.3` (set
//!   `TWINDRAGON_USE_OPENBLAS=0` to force the pure-Rust SIMD fallback, or `TWINDRAGON_OPENBLAS_LIB` to
//!   override the shared library path).
//! - **Pure-Rust SIMD GEMM (`sgemm_nt_strided_st` / `sgemm_nt_strided_simd_par`)**:
//!   L1/L2 cache-blocked register-tiled FP32 GEMM (`4×6` AVX-512F, `4×3` AVX2+FMA, `4×4` Arm NEON)
//!   used both as a zero-dependency multi-threaded fallback when OpenBLAS isn't present AND as a
//!   lock-free single-threaded GEMM inside expert-parallel MoE prefill (zero nested BLAS contention!).

use std::cell::RefCell;

#[cfg(any(target_os = "macos", unix))]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(any(target_os = "macos", unix))]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(any(target_os = "macos", unix))]
const CBLAS_TRANS: i32 = 112;

#[cfg(any(target_os = "macos", twindragon_openblas))]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(all(unix, not(target_os = "macos"), not(twindragon_openblas)))]
mod dyn_blas {
    use core::ffi::{c_char, c_int, c_void};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    pub type CblasSgemmFn = unsafe extern "C" fn(
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        *const f32,
        i32,
        *const f32,
        i32,
        f32,
        *mut f32,
        i32,
    );
    type SetNumThreadsFn = unsafe extern "C" fn(i32);

    pub struct DynBlas {
        pub sgemm: CblasSgemmFn,
        set_threads: Option<SetNumThreadsFn>,
    }

    // Function pointers are plain addresses valid for process lifetime once dlopen'd.
    unsafe impl Send for DynBlas {}
    unsafe impl Sync for DynBlas {}

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    const RTLD_LAZY: c_int = 1;

    static DYN_BLAS: OnceLock<Option<DynBlas>> = OnceLock::new();
    static LAST_THREADS: AtomicUsize = AtomicUsize::new(0);

    pub fn get() -> Option<&'static DynBlas> {
        DYN_BLAS
            .get_or_init(|| {
                if std::env::var("TWINDRAGON_USE_OPENBLAS").as_deref() == Ok("0") {
                    return None;
                }
                let mut candidates: Vec<Vec<u8>> = Vec::new();
                if let Ok(custom) = std::env::var("TWINDRAGON_OPENBLAS_LIB") {
                    if !custom.is_empty() {
                        let mut b = custom.into_bytes();
                        b.push(0);
                        candidates.push(b);
                    }
                }
                for name in [
                    b"libopenblas.so.0\0".as_slice(),
                    b"libopenblas.so\0".as_slice(),
                    b"libopenblas_pthreads.so.0\0".as_slice(),
                    b"libopenblas64_.so.0\0".as_slice(),
                    b"libblas.so.3\0".as_slice(),
                ] {
                    candidates.push(name.to_vec());
                }
                for cand in &candidates {
                    unsafe {
                        let handle = dlopen(cand.as_ptr() as *const c_char, RTLD_LAZY);
                        if handle.is_null() {
                            continue;
                        }
                        let sym = dlsym(handle, b"cblas_sgemm\0".as_ptr() as *const c_char);
                        if sym.is_null() {
                            continue;
                        }
                        let sgemm: CblasSgemmFn = std::mem::transmute(sym);
                        let set_sym =
                            dlsym(handle, b"openblas_set_num_threads\0".as_ptr() as *const c_char);
                        let set_threads = if set_sym.is_null() {
                            None
                        } else {
                            Some(std::mem::transmute::<*mut c_void, SetNumThreadsFn>(set_sym))
                        };
                        return Some(DynBlas { sgemm, set_threads });
                    }
                }
                None
            })
            .as_ref()
    }

    #[inline]
    pub fn maybe_set_threads(blas: &DynBlas, num_threads: usize) {
        if let Some(f) = blas.set_threads {
            let want = num_threads.max(1);
            if LAST_THREADS.load(Ordering::Relaxed) != want {
                LAST_THREADS.store(want, Ordering::Relaxed);
                unsafe { f(want as i32) };
            }
        }
    }
}

#[cfg(all(not(target_os = "macos"), twindragon_openblas))]
fn openblas_runtime_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TWINDRAGON_USE_OPENBLAS").as_deref() != Ok("0"))
}

/// Returns `true` ONLY on macOS (Apple Silicon hardware AMX coprocessor via Accelerate).
#[inline]
pub fn apple_amx_available() -> bool {
    cfg!(target_os = "macos")
}

/// Returns `true` when external hardware BLAS `cblas_sgemm` (Apple Silicon AMX Accelerate or
/// Linux OpenBLAS via static link or dynamic `dlopen`) is active.
#[inline]
pub fn amx_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        true
    }
    #[cfg(all(not(target_os = "macos"), twindragon_openblas))]
    {
        openblas_runtime_enabled()
    }
    #[cfg(all(unix, not(target_os = "macos"), not(twindragon_openblas)))]
    {
        dyn_blas::get().is_some()
    }
    #[cfg(not(any(target_os = "macos", unix)))]
    {
        false
    }
}

/// Returns `true` when a fast pure-Rust cache-blocked SIMD FP32 GEMM microkernel is available
/// on the current CPU (`AVX-512F`, `AVX2+FMA`, or `AArch64 NEON`).
#[inline]
pub fn simd_gemm_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            || (std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// Returns `true` whenever fast batched FP32 prefill GEMM is available (Apple AMX, Linux OpenBLAS,
/// or pure-Rust cache-blocked AVX-512F / AVX2+FMA / NEON GEMM).
#[inline]
pub fn batched_gemm_available() -> bool {
    amx_available() || simd_gemm_available()
}

// =============================================================================
// Pure-Rust Cache-Blocked Register-Tiled SIMD SGEMM: C[m × n] = A[m × k] * B[n × k]^T
// =============================================================================

#[cfg(target_arch = "x86_64")]
mod sgemm_x86 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s1 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
        let s3 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        _mm_cvtss_f32(s3)
    }

    /// 4×3 AVX2+FMA microkernel: 12 YMM accumulators + 3 B regs + 1 A reg = 16 YMMs exact (zero spills!).
    /// 7 vector loads + 12 FMAs per 8-float k-step = 100% FMA-bound (16 FLOPs/cycle/core).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn micro_4x3_avx2(
        a0: *const f32,
        a1: *const f32,
        a2: *const f32,
        a3: *const f32,
        b0: *const f32,
        b1: *const f32,
        b2: *const f32,
        k_len: usize,
        c0: *mut f32,
        c1: *mut f32,
        c2: *mut f32,
        c3: *mut f32,
        first_k: bool,
    ) {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c02 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c12 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps();
        let mut c21 = _mm256_setzero_ps();
        let mut c22 = _mm256_setzero_ps();
        let mut c30 = _mm256_setzero_ps();
        let mut c31 = _mm256_setzero_ps();
        let mut c32 = _mm256_setzero_ps();

        let k8 = k_len & !7;
        let mut p = 0usize;
        while p < k8 {
            let bv0 = _mm256_loadu_ps(b0.add(p));
            let bv1 = _mm256_loadu_ps(b1.add(p));
            let bv2 = _mm256_loadu_ps(b2.add(p));

            let av0 = _mm256_loadu_ps(a0.add(p));
            c00 = _mm256_fmadd_ps(av0, bv0, c00);
            c01 = _mm256_fmadd_ps(av0, bv1, c01);
            c02 = _mm256_fmadd_ps(av0, bv2, c02);

            let av1 = _mm256_loadu_ps(a1.add(p));
            c10 = _mm256_fmadd_ps(av1, bv0, c10);
            c11 = _mm256_fmadd_ps(av1, bv1, c11);
            c12 = _mm256_fmadd_ps(av1, bv2, c12);

            let av2 = _mm256_loadu_ps(a2.add(p));
            c20 = _mm256_fmadd_ps(av2, bv0, c20);
            c21 = _mm256_fmadd_ps(av2, bv1, c21);
            c22 = _mm256_fmadd_ps(av2, bv2, c22);

            let av3 = _mm256_loadu_ps(a3.add(p));
            c30 = _mm256_fmadd_ps(av3, bv0, c30);
            c31 = _mm256_fmadd_ps(av3, bv1, c31);
            c32 = _mm256_fmadd_ps(av3, bv2, c32);
            p += 8;
        }

        let mut s = [
            [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02)],
            [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12)],
            [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22)],
            [hsum256_ps(c30), hsum256_ps(c31), hsum256_ps(c32)],
        ];
        while p < k_len {
            let bb0 = *b0.add(p);
            let bb1 = *b1.add(p);
            let bb2 = *b2.add(p);
            let aa0 = *a0.add(p);
            s[0][0] += aa0 * bb0;
            s[0][1] += aa0 * bb1;
            s[0][2] += aa0 * bb2;
            let aa1 = *a1.add(p);
            s[1][0] += aa1 * bb0;
            s[1][1] += aa1 * bb1;
            s[1][2] += aa1 * bb2;
            let aa2 = *a2.add(p);
            s[2][0] += aa2 * bb0;
            s[2][1] += aa2 * bb1;
            s[2][2] += aa2 * bb2;
            let aa3 = *a3.add(p);
            s[3][0] += aa3 * bb0;
            s[3][1] += aa3 * bb1;
            s[3][2] += aa3 * bb2;
            p += 1;
        }

        let cptrs = [c0, c1, c2, c3];
        if first_k {
            for r in 0..4 {
                *cptrs[r] = s[r][0];
                *cptrs[r].add(1) = s[r][1];
                *cptrs[r].add(2) = s[r][2];
            }
        } else {
            for r in 0..4 {
                *cptrs[r] += s[r][0];
                *cptrs[r].add(1) += s[r][1];
                *cptrs[r].add(2) += s[r][2];
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn micro_3x3_avx2(
        a0: *const f32,
        a1: *const f32,
        a2: *const f32,
        b0: *const f32,
        b1: *const f32,
        b2: *const f32,
        k_len: usize,
        c0: *mut f32,
        c1: *mut f32,
        c2: *mut f32,
        first_k: bool,
    ) {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c02 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c12 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps();
        let mut c21 = _mm256_setzero_ps();
        let mut c22 = _mm256_setzero_ps();
        let k8 = k_len & !7;
        let mut p = 0usize;
        while p < k8 {
            let bv0 = _mm256_loadu_ps(b0.add(p));
            let bv1 = _mm256_loadu_ps(b1.add(p));
            let bv2 = _mm256_loadu_ps(b2.add(p));
            let av0 = _mm256_loadu_ps(a0.add(p));
            c00 = _mm256_fmadd_ps(av0, bv0, c00);
            c01 = _mm256_fmadd_ps(av0, bv1, c01);
            c02 = _mm256_fmadd_ps(av0, bv2, c02);
            let av1 = _mm256_loadu_ps(a1.add(p));
            c10 = _mm256_fmadd_ps(av1, bv0, c10);
            c11 = _mm256_fmadd_ps(av1, bv1, c11);
            c12 = _mm256_fmadd_ps(av1, bv2, c12);
            let av2 = _mm256_loadu_ps(a2.add(p));
            c20 = _mm256_fmadd_ps(av2, bv0, c20);
            c21 = _mm256_fmadd_ps(av2, bv1, c21);
            c22 = _mm256_fmadd_ps(av2, bv2, c22);
            p += 8;
        }
        let mut s = [
            [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02)],
            [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12)],
            [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22)],
        ];
        while p < k_len {
            let bb0 = *b0.add(p);
            let bb1 = *b1.add(p);
            let bb2 = *b2.add(p);
            let aa0 = *a0.add(p);
            s[0][0] += aa0 * bb0;
            s[0][1] += aa0 * bb1;
            s[0][2] += aa0 * bb2;
            let aa1 = *a1.add(p);
            s[1][0] += aa1 * bb0;
            s[1][1] += aa1 * bb1;
            s[1][2] += aa1 * bb2;
            let aa2 = *a2.add(p);
            s[2][0] += aa2 * bb0;
            s[2][1] += aa2 * bb1;
            s[2][2] += aa2 * bb2;
            p += 1;
        }
        let cptrs = [c0, c1, c2];
        if first_k {
            for r in 0..3 {
                *cptrs[r] = s[r][0];
                *cptrs[r].add(1) = s[r][1];
                *cptrs[r].add(2) = s[r][2];
            }
        } else {
            for r in 0..3 {
                *cptrs[r] += s[r][0];
                *cptrs[r].add(1) += s[r][1];
                *cptrs[r].add(2) += s[r][2];
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn micro_2x3_avx2(
        a0: *const f32,
        a1: *const f32,
        b0: *const f32,
        b1: *const f32,
        b2: *const f32,
        k_len: usize,
        c0: *mut f32,
        c1: *mut f32,
        first_k: bool,
    ) {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c02 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c12 = _mm256_setzero_ps();
        let k8 = k_len & !7;
        let mut p = 0usize;
        while p < k8 {
            let bv0 = _mm256_loadu_ps(b0.add(p));
            let bv1 = _mm256_loadu_ps(b1.add(p));
            let bv2 = _mm256_loadu_ps(b2.add(p));
            let av0 = _mm256_loadu_ps(a0.add(p));
            c00 = _mm256_fmadd_ps(av0, bv0, c00);
            c01 = _mm256_fmadd_ps(av0, bv1, c01);
            c02 = _mm256_fmadd_ps(av0, bv2, c02);
            let av1 = _mm256_loadu_ps(a1.add(p));
            c10 = _mm256_fmadd_ps(av1, bv0, c10);
            c11 = _mm256_fmadd_ps(av1, bv1, c11);
            c12 = _mm256_fmadd_ps(av1, bv2, c12);
            p += 8;
        }
        let mut s = [
            [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02)],
            [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12)],
        ];
        while p < k_len {
            let bb0 = *b0.add(p);
            let bb1 = *b1.add(p);
            let bb2 = *b2.add(p);
            let aa0 = *a0.add(p);
            s[0][0] += aa0 * bb0;
            s[0][1] += aa0 * bb1;
            s[0][2] += aa0 * bb2;
            let aa1 = *a1.add(p);
            s[1][0] += aa1 * bb0;
            s[1][1] += aa1 * bb1;
            s[1][2] += aa1 * bb2;
            p += 1;
        }
        if first_k {
            *c0 = s[0][0];
            *c0.add(1) = s[0][1];
            *c0.add(2) = s[0][2];
            *c1 = s[1][0];
            *c1.add(1) = s[1][1];
            *c1.add(2) = s[1][2];
        } else {
            *c0 += s[0][0];
            *c0.add(1) += s[0][1];
            *c0.add(2) += s[0][2];
            *c1 += s[1][0];
            *c1.add(1) += s[1][1];
            *c1.add(2) += s[1][2];
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn micro_1x3_avx2(
        a0: *const f32,
        b0: *const f32,
        b1: *const f32,
        b2: *const f32,
        k_len: usize,
        c0: *mut f32,
        first_k: bool,
    ) {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c02 = _mm256_setzero_ps();
        let k8 = k_len & !7;
        let mut p = 0usize;
        while p < k8 {
            let av0 = _mm256_loadu_ps(a0.add(p));
            c00 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(b0.add(p)), c00);
            c01 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(b1.add(p)), c01);
            c02 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(b2.add(p)), c02);
            p += 8;
        }
        let mut s0 = hsum256_ps(c00);
        let mut s1 = hsum256_ps(c01);
        let mut s2 = hsum256_ps(c02);
        while p < k_len {
            let aa0 = *a0.add(p);
            s0 += aa0 * *b0.add(p);
            s1 += aa0 * *b1.add(p);
            s2 += aa0 * *b2.add(p);
            p += 1;
        }
        if first_k {
            *c0 = s0;
            *c0.add(1) = s1;
            *c0.add(2) = s2;
        } else {
            *c0 += s0;
            *c0.add(1) += s1;
            *c0.add(2) += s2;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_avx2(a: *const f32, b: *const f32, k_len: usize) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let k16 = k_len & !15;
        let mut p = 0usize;
        while p < k16 {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(p)), _mm256_loadu_ps(b.add(p)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(p + 8)),
                _mm256_loadu_ps(b.add(p + 8)),
                acc1,
            );
            p += 16;
        }
        let mut s = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while p < k_len {
            s += *a.add(p) * *b.add(p);
            p += 1;
        }
        s
    }

    /// Cache-blocked single-threaded AVX2+FMA `C[0..m, col_off..col_off+n] = A[m×k] * B[n×k]^T`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sgemm_nt_strided_avx2(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        col_off: usize,
    ) {
        const KC: usize = 512;
        const NC: usize = 48; // multiple of 3

        let mut k0 = 0usize;
        while k0 < k {
            let k_len = (k - k0).min(KC);
            let first_k = k0 == 0;
            let mut j0 = 0usize;
            while j0 < n {
                let n_len = (n - j0).min(NC);
                let j_end = j0 + n_len;
                let j_end3 = j0 + (n_len / 3) * 3;

                let mut i = 0usize;
                while i + 4 <= m {
                    let a0 = a.add(i * k + k0);
                    let a1 = a.add((i + 1) * k + k0);
                    let a2 = a.add((i + 2) * k + k0);
                    let a3 = a.add((i + 3) * k + k0);
                    let c0_base = c.add(i * ldc + col_off);
                    let c1_base = c.add((i + 1) * ldc + col_off);
                    let c2_base = c.add((i + 2) * ldc + col_off);
                    let c3_base = c.add((i + 3) * ldc + col_off);

                    let mut j = j0;
                    while j < j_end3 {
                        micro_4x3_avx2(
                            a0,
                            a1,
                            a2,
                            a3,
                            b.add(j * k + k0),
                            b.add((j + 1) * k + k0),
                            b.add((j + 2) * k + k0),
                            k_len,
                            c0_base.add(j),
                            c1_base.add(j),
                            c2_base.add(j),
                            c3_base.add(j),
                            first_k,
                        );
                        j += 3;
                    }
                    while j < j_end {
                        let bp = b.add(j * k + k0);
                        let s0 = dot_avx2(a0, bp, k_len);
                        let s1 = dot_avx2(a1, bp, k_len);
                        let s2 = dot_avx2(a2, bp, k_len);
                        let s3 = dot_avx2(a3, bp, k_len);
                        if first_k {
                            *c0_base.add(j) = s0;
                            *c1_base.add(j) = s1;
                            *c2_base.add(j) = s2;
                            *c3_base.add(j) = s3;
                        } else {
                            *c0_base.add(j) += s0;
                            *c1_base.add(j) += s1;
                            *c2_base.add(j) += s2;
                            *c3_base.add(j) += s3;
                        }
                        j += 1;
                    }
                    i += 4;
                }

                if i + 3 == m {
                    let a0 = a.add(i * k + k0);
                    let a1 = a.add((i + 1) * k + k0);
                    let a2 = a.add((i + 2) * k + k0);
                    let c0_base = c.add(i * ldc + col_off);
                    let c1_base = c.add((i + 1) * ldc + col_off);
                    let c2_base = c.add((i + 2) * ldc + col_off);
                    let mut j = j0;
                    while j < j_end3 {
                        micro_3x3_avx2(
                            a0,
                            a1,
                            a2,
                            b.add(j * k + k0),
                            b.add((j + 1) * k + k0),
                            b.add((j + 2) * k + k0),
                            k_len,
                            c0_base.add(j),
                            c1_base.add(j),
                            c2_base.add(j),
                            first_k,
                        );
                        j += 3;
                    }
                    while j < j_end {
                        let bp = b.add(j * k + k0);
                        let s0 = dot_avx2(a0, bp, k_len);
                        let s1 = dot_avx2(a1, bp, k_len);
                        let s2 = dot_avx2(a2, bp, k_len);
                        if first_k {
                            *c0_base.add(j) = s0;
                            *c1_base.add(j) = s1;
                            *c2_base.add(j) = s2;
                        } else {
                            *c0_base.add(j) += s0;
                            *c1_base.add(j) += s1;
                            *c2_base.add(j) += s2;
                        }
                        j += 1;
                    }
                    i += 3;
                } else if i + 2 <= m {
                    let a0 = a.add(i * k + k0);
                    let a1 = a.add((i + 1) * k + k0);
                    let c0_base = c.add(i * ldc + col_off);
                    let c1_base = c.add((i + 1) * ldc + col_off);
                    let mut j = j0;
                    while j < j_end3 {
                        micro_2x3_avx2(
                            a0,
                            a1,
                            b.add(j * k + k0),
                            b.add((j + 1) * k + k0),
                            b.add((j + 2) * k + k0),
                            k_len,
                            c0_base.add(j),
                            c1_base.add(j),
                            first_k,
                        );
                        j += 3;
                    }
                    while j < j_end {
                        let bp = b.add(j * k + k0);
                        let s0 = dot_avx2(a0, bp, k_len);
                        let s1 = dot_avx2(a1, bp, k_len);
                        if first_k {
                            *c0_base.add(j) = s0;
                            *c1_base.add(j) = s1;
                        } else {
                            *c0_base.add(j) += s0;
                            *c1_base.add(j) += s1;
                        }
                        j += 1;
                    }
                    i += 2;
                }

                if i < m {
                    let a0 = a.add(i * k + k0);
                    let c0_base = c.add(i * ldc + col_off);
                    let mut j = j0;
                    while j < j_end3 {
                        micro_1x3_avx2(
                            a0,
                            b.add(j * k + k0),
                            b.add((j + 1) * k + k0),
                            b.add((j + 2) * k + k0),
                            k_len,
                            c0_base.add(j),
                            first_k,
                        );
                        j += 3;
                    }
                    while j < j_end {
                        let s0 = dot_avx2(a0, b.add(j * k + k0), k_len);
                        if first_k {
                            *c0_base.add(j) = s0;
                        } else {
                            *c0_base.add(j) += s0;
                        }
                        j += 1;
                    }
                }
                j0 += n_len;
            }
            k0 += k_len;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn hsum512_ps(v: __m512) -> f32 {
        let a = _mm512_castps512_ps128(v);
        let b = _mm512_extractf32x4_ps::<1>(v);
        let c = _mm512_extractf32x4_ps::<2>(v);
        let d = _mm512_extractf32x4_ps::<3>(v);
        let s1 = _mm_add_ps(_mm_add_ps(a, b), _mm_add_ps(c, d));
        let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
        let s3 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        _mm_cvtss_f32(s3)
    }

    /// 4×6 AVX-512F microkernel: 24 ZMM accumulators + 6 B regs + 1 A reg = 31 ZMMs (zero spills!).
    /// 10 loads + 24 FMAs per 16-float k-step = 384 FLOPs/iter, 100% FMA-bound!
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn micro_4x6_avx512(
        a_ptrs: [*const f32; 4],
        b_ptrs: [*const f32; 6],
        k_len: usize,
        c_ptrs: [*mut f32; 4],
        first_k: bool,
    ) {
        let mut c00 = _mm512_setzero_ps();
        let mut c01 = _mm512_setzero_ps();
        let mut c02 = _mm512_setzero_ps();
        let mut c03 = _mm512_setzero_ps();
        let mut c04 = _mm512_setzero_ps();
        let mut c05 = _mm512_setzero_ps();
        let mut c10 = _mm512_setzero_ps();
        let mut c11 = _mm512_setzero_ps();
        let mut c12 = _mm512_setzero_ps();
        let mut c13 = _mm512_setzero_ps();
        let mut c14 = _mm512_setzero_ps();
        let mut c15 = _mm512_setzero_ps();
        let mut c20 = _mm512_setzero_ps();
        let mut c21 = _mm512_setzero_ps();
        let mut c22 = _mm512_setzero_ps();
        let mut c23 = _mm512_setzero_ps();
        let mut c24 = _mm512_setzero_ps();
        let mut c25 = _mm512_setzero_ps();
        let mut c30 = _mm512_setzero_ps();
        let mut c31 = _mm512_setzero_ps();
        let mut c32 = _mm512_setzero_ps();
        let mut c33 = _mm512_setzero_ps();
        let mut c34 = _mm512_setzero_ps();
        let mut c35 = _mm512_setzero_ps();

        let k16 = k_len & !15;
        let mut p = 0usize;
        while p < k16 {
            let bv0 = _mm512_loadu_ps(b_ptrs[0].add(p));
            let bv1 = _mm512_loadu_ps(b_ptrs[1].add(p));
            let bv2 = _mm512_loadu_ps(b_ptrs[2].add(p));
            let bv3 = _mm512_loadu_ps(b_ptrs[3].add(p));
            let bv4 = _mm512_loadu_ps(b_ptrs[4].add(p));
            let bv5 = _mm512_loadu_ps(b_ptrs[5].add(p));

            let av0 = _mm512_loadu_ps(a_ptrs[0].add(p));
            c00 = _mm512_fmadd_ps(av0, bv0, c00);
            c01 = _mm512_fmadd_ps(av0, bv1, c01);
            c02 = _mm512_fmadd_ps(av0, bv2, c02);
            c03 = _mm512_fmadd_ps(av0, bv3, c03);
            c04 = _mm512_fmadd_ps(av0, bv4, c04);
            c05 = _mm512_fmadd_ps(av0, bv5, c05);

            let av1 = _mm512_loadu_ps(a_ptrs[1].add(p));
            c10 = _mm512_fmadd_ps(av1, bv0, c10);
            c11 = _mm512_fmadd_ps(av1, bv1, c11);
            c12 = _mm512_fmadd_ps(av1, bv2, c12);
            c13 = _mm512_fmadd_ps(av1, bv3, c13);
            c14 = _mm512_fmadd_ps(av1, bv4, c14);
            c15 = _mm512_fmadd_ps(av1, bv5, c15);

            let av2 = _mm512_loadu_ps(a_ptrs[2].add(p));
            c20 = _mm512_fmadd_ps(av2, bv0, c20);
            c21 = _mm512_fmadd_ps(av2, bv1, c21);
            c22 = _mm512_fmadd_ps(av2, bv2, c22);
            c23 = _mm512_fmadd_ps(av2, bv3, c23);
            c24 = _mm512_fmadd_ps(av2, bv4, c24);
            c25 = _mm512_fmadd_ps(av2, bv5, c25);

            let av3 = _mm512_loadu_ps(a_ptrs[3].add(p));
            c30 = _mm512_fmadd_ps(av3, bv0, c30);
            c31 = _mm512_fmadd_ps(av3, bv1, c31);
            c32 = _mm512_fmadd_ps(av3, bv2, c32);
            c33 = _mm512_fmadd_ps(av3, bv3, c33);
            c34 = _mm512_fmadd_ps(av3, bv4, c34);
            c35 = _mm512_fmadd_ps(av3, bv5, c35);
            p += 16;
        }

        let mut s = [
            [
                hsum512_ps(c00),
                hsum512_ps(c01),
                hsum512_ps(c02),
                hsum512_ps(c03),
                hsum512_ps(c04),
                hsum512_ps(c05),
            ],
            [
                hsum512_ps(c10),
                hsum512_ps(c11),
                hsum512_ps(c12),
                hsum512_ps(c13),
                hsum512_ps(c14),
                hsum512_ps(c15),
            ],
            [
                hsum512_ps(c20),
                hsum512_ps(c21),
                hsum512_ps(c22),
                hsum512_ps(c23),
                hsum512_ps(c24),
                hsum512_ps(c25),
            ],
            [
                hsum512_ps(c30),
                hsum512_ps(c31),
                hsum512_ps(c32),
                hsum512_ps(c33),
                hsum512_ps(c34),
                hsum512_ps(c35),
            ],
        ];
        while p < k_len {
            let bb = [
                *b_ptrs[0].add(p),
                *b_ptrs[1].add(p),
                *b_ptrs[2].add(p),
                *b_ptrs[3].add(p),
                *b_ptrs[4].add(p),
                *b_ptrs[5].add(p),
            ];
            for r in 0..4 {
                let aa = *a_ptrs[r].add(p);
                for q in 0..6 {
                    s[r][q] += aa * bb[q];
                }
            }
            p += 1;
        }
        if first_k {
            for r in 0..4 {
                for q in 0..6 {
                    *c_ptrs[r].add(q) = s[r][q];
                }
            }
        } else {
            for r in 0..4 {
                for q in 0..6 {
                    *c_ptrs[r].add(q) += s[r][q];
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn dot_avx512(a: *const f32, b: *const f32, k_len: usize) -> f32 {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let k32 = k_len & !31;
        let mut p = 0usize;
        while p < k32 {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(p)), _mm512_loadu_ps(b.add(p)), acc0);
            acc1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.add(p + 16)),
                _mm512_loadu_ps(b.add(p + 16)),
                acc1,
            );
            p += 32;
        }
        let k16 = k_len & !15;
        if p < k16 {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(p)), _mm512_loadu_ps(b.add(p)), acc0);
            p += 16;
        }
        let mut s = hsum512_ps(_mm512_add_ps(acc0, acc1));
        while p < k_len {
            s += *a.add(p) * *b.add(p);
            p += 1;
        }
        s
    }

    /// Cache-blocked single-threaded AVX-512F `C[0..m, col_off..col_off+n] = A[m×k] * B[n×k]^T`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn sgemm_nt_strided_avx512(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        col_off: usize,
    ) {
        const KC: usize = 512;
        const NC: usize = 48; // multiple of 6

        let mut k0 = 0usize;
        while k0 < k {
            let k_len = (k - k0).min(KC);
            let first_k = k0 == 0;
            let mut j0 = 0usize;
            while j0 < n {
                let n_len = (n - j0).min(NC);
                let j_end = j0 + n_len;
                let j_end6 = j0 + (n_len / 6) * 6;

                let mut i = 0usize;
                while i + 4 <= m {
                    let a_ptrs = [
                        a.add(i * k + k0),
                        a.add((i + 1) * k + k0),
                        a.add((i + 2) * k + k0),
                        a.add((i + 3) * k + k0),
                    ];
                    let c_base = [
                        c.add(i * ldc + col_off),
                        c.add((i + 1) * ldc + col_off),
                        c.add((i + 2) * ldc + col_off),
                        c.add((i + 3) * ldc + col_off),
                    ];
                    let mut j = j0;
                    while j < j_end6 {
                        let b_ptrs = [
                            b.add(j * k + k0),
                            b.add((j + 1) * k + k0),
                            b.add((j + 2) * k + k0),
                            b.add((j + 3) * k + k0),
                            b.add((j + 4) * k + k0),
                            b.add((j + 5) * k + k0),
                        ];
                        let c_ptrs = [
                            c_base[0].add(j),
                            c_base[1].add(j),
                            c_base[2].add(j),
                            c_base[3].add(j),
                        ];
                        micro_4x6_avx512(a_ptrs, b_ptrs, k_len, c_ptrs, first_k);
                        j += 6;
                    }
                    while j < j_end {
                        let bp = b.add(j * k + k0);
                        for r in 0..4 {
                            let s = dot_avx512(a_ptrs[r], bp, k_len);
                            if first_k {
                                *c_base[r].add(j) = s;
                            } else {
                                *c_base[r].add(j) += s;
                            }
                        }
                        j += 1;
                    }
                    i += 4;
                }
                while i < m {
                    let ap = a.add(i * k + k0);
                    let cp = c.add(i * ldc + col_off);
                    let mut j = j0;
                    while j + 4 <= j_end {
                        let mut c0 = _mm512_setzero_ps();
                        let mut c1 = _mm512_setzero_ps();
                        let mut c2 = _mm512_setzero_ps();
                        let mut c3 = _mm512_setzero_ps();
                        let b0 = b.add(j * k + k0);
                        let b1 = b.add((j + 1) * k + k0);
                        let b2 = b.add((j + 2) * k + k0);
                        let b3 = b.add((j + 3) * k + k0);
                        let k16 = k_len & !15;
                        let mut p = 0usize;
                        while p < k16 {
                            let av = _mm512_loadu_ps(ap.add(p));
                            c0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b0.add(p)), c0);
                            c1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b1.add(p)), c1);
                            c2 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b2.add(p)), c2);
                            c3 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b3.add(p)), c3);
                            p += 16;
                        }
                        let mut s0 = hsum512_ps(c0);
                        let mut s1 = hsum512_ps(c1);
                        let mut s2 = hsum512_ps(c2);
                        let mut s3 = hsum512_ps(c3);
                        while p < k_len {
                            let av = *ap.add(p);
                            s0 += av * *b0.add(p);
                            s1 += av * *b1.add(p);
                            s2 += av * *b2.add(p);
                            s3 += av * *b3.add(p);
                            p += 1;
                        }
                        if first_k {
                            *cp.add(j) = s0;
                            *cp.add(j + 1) = s1;
                            *cp.add(j + 2) = s2;
                            *cp.add(j + 3) = s3;
                        } else {
                            *cp.add(j) += s0;
                            *cp.add(j + 1) += s1;
                            *cp.add(j + 2) += s2;
                            *cp.add(j + 3) += s3;
                        }
                        j += 4;
                    }
                    while j < j_end {
                        let s = dot_avx512(ap, b.add(j * k + k0), k_len);
                        if first_k {
                            *cp.add(j) = s;
                        } else {
                            *cp.add(j) += s;
                        }
                        j += 1;
                    }
                    i += 1;
                }
                j0 += n_len;
            }
            k0 += k_len;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn bf16_slice_to_f32_avx2(src: &[u16], dst: &mut [f32]) {
        let n = src.len();
        let n16 = n & !15;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i < n16 {
            let lo = _mm_loadu_si128(sp.add(i) as *const __m128i);
            let hi = _mm_loadu_si128(sp.add(i + 8) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(lo)));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(hi)));
            _mm256_storeu_ps(dp.add(i), f0);
            _mm256_storeu_ps(dp.add(i + 8), f1);
            i += 16;
        }
        while i < n {
            *dp.add(i) = f32::from_bits((*sp.add(i) as u32) << 16);
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod sgemm_neon {
    use std::arch::aarch64::*;

    /// 4×4 NEON microkernel: 16 accumulators + 4 B + 4 A = 24 vector registers (zero spills!).
    #[inline(always)]
    unsafe fn micro_4x4_neon(
        a0: *const f32,
        a1: *const f32,
        a2: *const f32,
        a3: *const f32,
        b0: *const f32,
        b1: *const f32,
        b2: *const f32,
        b3: *const f32,
        k_len: usize,
        c0: *mut f32,
        c1: *mut f32,
        c2: *mut f32,
        c3: *mut f32,
        first_k: bool,
    ) {
        let mut c00 = vdupq_n_f32(0.0);
        let mut c01 = vdupq_n_f32(0.0);
        let mut c02 = vdupq_n_f32(0.0);
        let mut c03 = vdupq_n_f32(0.0);
        let mut c10 = vdupq_n_f32(0.0);
        let mut c11 = vdupq_n_f32(0.0);
        let mut c12 = vdupq_n_f32(0.0);
        let mut c13 = vdupq_n_f32(0.0);
        let mut c20 = vdupq_n_f32(0.0);
        let mut c21 = vdupq_n_f32(0.0);
        let mut c22 = vdupq_n_f32(0.0);
        let mut c23 = vdupq_n_f32(0.0);
        let mut c30 = vdupq_n_f32(0.0);
        let mut c31 = vdupq_n_f32(0.0);
        let mut c32 = vdupq_n_f32(0.0);
        let mut c33 = vdupq_n_f32(0.0);

        let k4 = k_len & !3;
        let mut p = 0usize;
        while p < k4 {
            let bv0 = vld1q_f32(b0.add(p));
            let bv1 = vld1q_f32(b1.add(p));
            let bv2 = vld1q_f32(b2.add(p));
            let bv3 = vld1q_f32(b3.add(p));

            let av0 = vld1q_f32(a0.add(p));
            c00 = vfmaq_f32(c00, av0, bv0);
            c01 = vfmaq_f32(c01, av0, bv1);
            c02 = vfmaq_f32(c02, av0, bv2);
            c03 = vfmaq_f32(c03, av0, bv3);

            let av1 = vld1q_f32(a1.add(p));
            c10 = vfmaq_f32(c10, av1, bv0);
            c11 = vfmaq_f32(c11, av1, bv1);
            c12 = vfmaq_f32(c12, av1, bv2);
            c13 = vfmaq_f32(c13, av1, bv3);

            let av2 = vld1q_f32(a2.add(p));
            c20 = vfmaq_f32(c20, av2, bv0);
            c21 = vfmaq_f32(c21, av2, bv1);
            c22 = vfmaq_f32(c22, av2, bv2);
            c23 = vfmaq_f32(c23, av2, bv3);

            let av3 = vld1q_f32(a3.add(p));
            c30 = vfmaq_f32(c30, av3, bv0);
            c31 = vfmaq_f32(c31, av3, bv1);
            c32 = vfmaq_f32(c32, av3, bv2);
            c33 = vfmaq_f32(c33, av3, bv3);
            p += 4;
        }

        let mut s = [
            [vaddvq_f32(c00), vaddvq_f32(c01), vaddvq_f32(c02), vaddvq_f32(c03)],
            [vaddvq_f32(c10), vaddvq_f32(c11), vaddvq_f32(c12), vaddvq_f32(c13)],
            [vaddvq_f32(c20), vaddvq_f32(c21), vaddvq_f32(c22), vaddvq_f32(c23)],
            [vaddvq_f32(c30), vaddvq_f32(c31), vaddvq_f32(c32), vaddvq_f32(c33)],
        ];
        while p < k_len {
            let bb = [*b0.add(p), *b1.add(p), *b2.add(p), *b3.add(p)];
            let aa = [*a0.add(p), *a1.add(p), *a2.add(p), *a3.add(p)];
            for r in 0..4 {
                for q in 0..4 {
                    s[r][q] += aa[r] * bb[q];
                }
            }
            p += 1;
        }
        let cptrs = [c0, c1, c2, c3];
        if first_k {
            for r in 0..4 {
                for q in 0..4 {
                    *cptrs[r].add(q) = s[r][q];
                }
            }
        } else {
            for r in 0..4 {
                for q in 0..4 {
                    *cptrs[r].add(q) += s[r][q];
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn dot_neon(a: *const f32, b: *const f32, k_len: usize) -> f32 {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let k8 = k_len & !7;
        let mut p = 0usize;
        while p < k8 {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(p)), vld1q_f32(b.add(p)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(p + 4)), vld1q_f32(b.add(p + 4)));
            p += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
        while p < k_len {
            s += *a.add(p) * *b.add(p);
            p += 1;
        }
        s
    }

    /// Cache-blocked single-threaded NEON `C[0..m, col_off..col_off+n] = A[m×k] * B[n×k]^T`.
    pub unsafe fn sgemm_nt_strided_neon(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        col_off: usize,
    ) {
        const KC: usize = 512;
        const NC: usize = 48; // multiple of 4

        let mut k0 = 0usize;
        while k0 < k {
            let k_len = (k - k0).min(KC);
            let first_k = k0 == 0;
            let mut j0 = 0usize;
            while j0 < n {
                let n_len = (n - j0).min(NC);
                let j_end = j0 + n_len;
                let j_end4 = j0 + (n_len & !3);

                let mut i = 0usize;
                while i + 4 <= m {
                    let a0 = a.add(i * k + k0);
                    let a1 = a.add((i + 1) * k + k0);
                    let a2 = a.add((i + 2) * k + k0);
                    let a3 = a.add((i + 3) * k + k0);
                    let c0_base = c.add(i * ldc + col_off);
                    let c1_base = c.add((i + 1) * ldc + col_off);
                    let c2_base = c.add((i + 2) * ldc + col_off);
                    let c3_base = c.add((i + 3) * ldc + col_off);

                    let mut j = j0;
                    while j < j_end4 {
                        micro_4x4_neon(
                            a0,
                            a1,
                            a2,
                            a3,
                            b.add(j * k + k0),
                            b.add((j + 1) * k + k0),
                            b.add((j + 2) * k + k0),
                            b.add((j + 3) * k + k0),
                            k_len,
                            c0_base.add(j),
                            c1_base.add(j),
                            c2_base.add(j),
                            c3_base.add(j),
                            first_k,
                        );
                        j += 4;
                    }
                    while j < j_end {
                        let bp = b.add(j * k + k0);
                        let s0 = dot_neon(a0, bp, k_len);
                        let s1 = dot_neon(a1, bp, k_len);
                        let s2 = dot_neon(a2, bp, k_len);
                        let s3 = dot_neon(a3, bp, k_len);
                        if first_k {
                            *c0_base.add(j) = s0;
                            *c1_base.add(j) = s1;
                            *c2_base.add(j) = s2;
                            *c3_base.add(j) = s3;
                        } else {
                            *c0_base.add(j) += s0;
                            *c1_base.add(j) += s1;
                            *c2_base.add(j) += s2;
                            *c3_base.add(j) += s3;
                        }
                        j += 1;
                    }
                    i += 4;
                }

                while i < m {
                    let ap = a.add(i * k + k0);
                    let cp = c.add(i * ldc + col_off);
                    let mut j = j0;
                    while j + 4 <= j_end {
                        let b0 = b.add(j * k + k0);
                        let b1 = b.add((j + 1) * k + k0);
                        let b2 = b.add((j + 2) * k + k0);
                        let b3 = b.add((j + 3) * k + k0);
                        let mut c0 = vdupq_n_f32(0.0);
                        let mut c1 = vdupq_n_f32(0.0);
                        let mut c2 = vdupq_n_f32(0.0);
                        let mut c3 = vdupq_n_f32(0.0);
                        let k4 = k_len & !3;
                        let mut p = 0usize;
                        while p < k4 {
                            let av = vld1q_f32(ap.add(p));
                            c0 = vfmaq_f32(c0, av, vld1q_f32(b0.add(p)));
                            c1 = vfmaq_f32(c1, av, vld1q_f32(b1.add(p)));
                            c2 = vfmaq_f32(c2, av, vld1q_f32(b2.add(p)));
                            c3 = vfmaq_f32(c3, av, vld1q_f32(b3.add(p)));
                            p += 4;
                        }
                        let mut s0 = vaddvq_f32(c0);
                        let mut s1 = vaddvq_f32(c1);
                        let mut s2 = vaddvq_f32(c2);
                        let mut s3 = vaddvq_f32(c3);
                        while p < k_len {
                            let av = *ap.add(p);
                            s0 += av * *b0.add(p);
                            s1 += av * *b1.add(p);
                            s2 += av * *b2.add(p);
                            s3 += av * *b3.add(p);
                            p += 1;
                        }
                        if first_k {
                            *cp.add(j) = s0;
                            *cp.add(j + 1) = s1;
                            *cp.add(j + 2) = s2;
                            *cp.add(j + 3) = s3;
                        } else {
                            *cp.add(j) += s0;
                            *cp.add(j + 1) += s1;
                            *cp.add(j + 2) += s2;
                            *cp.add(j + 3) += s3;
                        }
                        j += 4;
                    }
                    while j < j_end {
                        let s = dot_neon(ap, b.add(j * k + k0), k_len);
                        if first_k {
                            *cp.add(j) = s;
                        } else {
                            *cp.add(j) += s;
                        }
                        j += 1;
                    }
                    i += 1;
                }
                j0 += n_len;
            }
            k0 += k_len;
        }
    }
}

#[inline]
unsafe fn sgemm_nt_strided_st_raw(
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
    col_off: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            sgemm_x86::sgemm_nt_strided_avx512(m, n, k, a, b, c, ldc, col_off);
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            sgemm_x86::sgemm_nt_strided_avx2(m, n, k, a, b, c, ldc, col_off);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        sgemm_neon::sgemm_nt_strided_neon(m, n, k, a, b, c, ldc, col_off);
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..m {
        let a_row = a.add(i * k);
        let c_row = c.add(i * ldc + col_off);
        for j in 0..n {
            let b_row = b.add(j * k);
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += *a_row.add(p) * *b_row.add(p);
            }
            *c_row.add(j) = acc;
        }
    }
}

/// Single-threaded cache-blocked SIMD GEMM:
/// `C[0..m, col_off..col_off + n] = A[m × k] * B[n × k]^T` (all row-major).
///
/// Safe to invoke concurrently inside expert-parallel `parallel_run` workers with zero thread-pool
/// nesting or external BLAS contention!
#[inline]
pub fn sgemm_nt_strided_st(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    ldc: usize,
    col_off: usize,
) {
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= n * k);
    debug_assert!(c.len() >= m * ldc);
    debug_assert!(col_off + n <= ldc);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    unsafe {
        sgemm_nt_strided_st_raw(m, n, k, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc, col_off);
    }
}

/// Multi-threaded pure-Rust cache-blocked SIMD GEMM (`AVX-512F` / `AVX2+FMA` / `NEON`),
/// parallelized over disjoint cache-line-aligned column strips via `crate::pool::parallel_run`
/// with L3/CCD-aware thread capping and microkernel-friendly tiling.
pub fn sgemm_nt_strided_simd_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    ldc: usize,
    col_off: usize,
    num_threads: usize,
) {
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= n * k);
    debug_assert!(c.len() >= m * ldc);
    debug_assert!(col_off + n <= ldc);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let threads = crate::pool::prefill_effective_threads(num_threads, n, m, k);
    if threads == 1 || (m * n * k) < 65_536 {
        sgemm_nt_strided_st(m, n, k, a, b, c, ldc, col_off);
        return;
    }

    let a_addr = a.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let c_addr = c.as_mut_ptr() as usize;

    // Prefer splitting along `n` in cache-line-aligned strips (>= 32 floats = 2 cache lines per
    // thread when possible) so every worker retains full 4-token microkernel register reuse
    // (`micro_4x6` / `micro_4x3` / `micro_4x4`) and avoids redundantly streaming `B` across CCDs.
    if n >= 32 {
        let strips = (n + 15) / 16;
        let max_n_threads = (strips / 2).max(1).min(threads);
        let strips_per_t = (strips + max_n_threads - 1) / max_n_threads;
        let actual_t = (strips + strips_per_t - 1) / strips_per_t;
        if actual_t <= 1 {
            sgemm_nt_strided_st(m, n, k, a, b, c, ldc, col_off);
            return;
        }
        crate::pool::parallel_run(actual_t, |tid, _| unsafe {
            let j0 = tid * strips_per_t * 16;
            if j0 >= n {
                return;
            }
            let j1 = (j0 + strips_per_t * 16).min(n);
            sgemm_nt_strided_st_raw(
                m,
                j1 - j0,
                k,
                a_addr as *const f32,
                (b_addr as *const f32).add(j0 * k),
                c_addr as *mut f32,
                ldc,
                col_off + j0,
            );
        });
    } else if m >= 8 {
        // Round row strips up to multiples of 4 so each worker keeps full 4-row microkernels.
        let rows_per_t = (((m + threads - 1) / threads) + 3) & !3;
        let actual_t = (m + rows_per_t - 1) / rows_per_t;
        if actual_t <= 1 {
            sgemm_nt_strided_st(m, n, k, a, b, c, ldc, col_off);
            return;
        }
        crate::pool::parallel_run(actual_t, |tid, _| unsafe {
            let i0 = tid * rows_per_t;
            if i0 >= m {
                return;
            }
            let i1 = (i0 + rows_per_t).min(m);
            sgemm_nt_strided_st_raw(
                i1 - i0,
                n,
                k,
                (a_addr as *const f32).add(i0 * k),
                b_addr as *const f32,
                (c_addr as *mut f32).add(i0 * ldc),
                ldc,
                col_off,
            );
        });
    } else {
        sgemm_nt_strided_st(m, n, k, a, b, c, ldc, col_off);
    }
}

/// Compute `C[m × ldc]` (writing sub-block `C[0..m, col_off..col_off + n]`) `= A[m × k] * B[n × k]^T`
/// using hardware BLAS (`Accelerate` AMX on macOS, linked or `dlopen` OpenBLAS on Linux) when
/// available, or the multi-threaded pure-Rust cache-blocked SIMD GEMM fallback otherwise.
#[inline]
pub fn sgemm_nt_strided_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    ldc: usize,
    col_off: usize,
    num_threads: usize,
) {
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= n * k);
    debug_assert!(c.len() >= m * ldc);
    debug_assert!(col_off + n <= ldc);
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let _ = num_threads;
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0f32,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                k as i32,
                0.0f32,
                c.as_mut_ptr().add(col_off),
                ldc as i32,
            );
        }
        return;
    }

    #[cfg(all(not(target_os = "macos"), twindragon_openblas))]
    if openblas_runtime_enabled() {
        let _ = num_threads;
        let _spin_guard = crate::pool::SpinLimitGuard::set(0);
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0f32,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                k as i32,
                0.0f32,
                c.as_mut_ptr().add(col_off),
                ldc as i32,
            );
        }
        return;
    }

    #[cfg(all(unix, not(target_os = "macos"), not(twindragon_openblas)))]
    if let Some(blas) = dyn_blas::get() {
        let eff_threads = crate::pool::prefill_effective_threads(num_threads, n, m, k);
        let _spin_guard = crate::pool::SpinLimitGuard::set(0);
        dyn_blas::maybe_set_threads(blas, eff_threads);
        unsafe {
            (blas.sgemm)(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0f32,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                k as i32,
                0.0f32,
                c.as_mut_ptr().add(col_off),
                ldc as i32,
            );
        }
        return;
    }

    #[allow(unreachable_code)]
    sgemm_nt_strided_simd_par(m, n, k, a, b, c, ldc, col_off, num_threads);
}

/// Compute `C[m × n] = A[m × k] * B[n × k]^T` (all row-major) using Apple Accelerate AMX,
/// Linux OpenBLAS (`twindragon_openblas` or `dlopen`), or pure-Rust cache-blocked SIMD GEMM.
#[inline]
pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4);
    sgemm_nt_strided_par(m, n, k, a, b, c, n, 0, threads);
}

/// Compute `C[m × ldc]` (writing sub-block `C[0..m, col_off..col_off + n]`) `= A[m × k] * B[n × k]^T`.
#[inline]
pub fn sgemm_nt_strided(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    ldc: usize,
    col_off: usize,
) {
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4);
    sgemm_nt_strided_par(m, n, k, a, b, c, ldc, col_off, threads);
}

/// Fast SIMD-vectorized BF16 (`u16`) -> `f32` conversion (Arm NEON & x86_64 AVX2).
#[inline]
pub fn bf16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    let n = src.len();
    debug_assert_eq!(n, dst.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let n16 = n & !15;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut u32;
        while i < n16 {
            let v0 = vld1q_u16(sp.add(i));
            let v1 = vld1q_u16(sp.add(i + 8));
            let lo0 = vshll_n_u16::<16>(vget_low_u16(v0));
            let hi0 = vshll_n_u16::<16>(vget_high_u16(v0));
            let lo1 = vshll_n_u16::<16>(vget_low_u16(v1));
            let hi1 = vshll_n_u16::<16>(vget_high_u16(v1));
            vst1q_u32(dp.add(i), lo0);
            vst1q_u32(dp.add(i + 4), hi0);
            vst1q_u32(dp.add(i + 8), lo1);
            vst1q_u32(dp.add(i + 12), hi1);
            i += 16;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = f32::from_bits((*src.get_unchecked(i) as u32) << 16);
            i += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        unsafe {
            sgemm_x86::bf16_slice_to_f32_avx2(src, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        dst[i] = f32::from_bits((src[i] as u32) << 16);
    }
}

#[derive(Default)]
struct AmxBf16Scratch {
    w_f32: Vec<f32>,
    x_mat: Vec<f32>,
    y_mat: Vec<f32>,
}

thread_local! {
    static AMX_BF16_SCRATCH: RefCell<AmxBf16Scratch> = RefCell::new(AmxBf16Scratch::default());
}

/// Batched BF16 matmat `out_batch[t] = W_bf16[rows × cols] * x_batch[t]` using SIMD BF16 unpack +
/// hardware BLAS (`Accelerate` / `OpenBLAS`) or pure-Rust cache-blocked SIMD GEMM, tiling large
/// weight matrices so the unpacked FP32 slab stays L3/SLC-resident.
pub fn matmat_bf16_amx_par(
    w_bf16: &[u16],
    rows: usize,
    cols: usize,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
    num_threads: usize,
) {
    let batch = x_batch.len();
    assert_eq!(batch, out_batch.len());
    if batch == 0 || rows == 0 || cols == 0 {
        return;
    }

    // Keep unpacked weight slab L3/SLC-resident: 8 MB on non-macOS (or 48 MB on Apple Silicon SLC).
    let max_f32_slab = if cfg!(target_os = "macos") {
        12_582_912usize
    } else {
        2_097_152usize
    };
    let tile_rows = (max_f32_slab / cols.max(1)).max(256).min(rows);

    AMX_BF16_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc = &mut *sc_guard;
        sc.x_mat.resize(batch * cols, 0.0);
        for t in 0..batch {
            sc.x_mat[t * cols..(t + 1) * cols].copy_from_slice(x_batch[t]);
        }
        sc.y_mat.resize(batch * rows, 0.0);
        sc.w_f32.resize(tile_rows * cols, 0.0);

        let eff_threads = crate::pool::prefill_effective_threads(num_threads, rows, batch, cols);
        let mut r0 = 0usize;
        while r0 < rows {
            let r_cnt = (rows - r0).min(tile_rows);
            let w_slice = &mut sc.w_f32[..r_cnt * cols];
            let src_base = r0 * cols;
            crate::pool::parallel_for_mut(w_slice, cols, eff_threads, |i0, i1, dst_chunk| {
                bf16_slice_to_f32(&w_bf16[src_base + i0..src_base + i1], dst_chunk);
            });
            sgemm_nt_strided_par(
                batch,
                r_cnt,
                cols,
                &sc.x_mat[..batch * cols],
                &sc.w_f32[..r_cnt * cols],
                &mut sc.y_mat[..batch * rows],
                rows,
                r0,
                eff_threads,
            );
            r0 += r_cnt;
        }

        for t in 0..batch {
            out_batch[t].copy_from_slice(&sc.y_mat[t * rows..(t + 1) * rows]);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_sgemm_nt_strided_simd_par_across_thread_counts() {
        let cases = [
            // (m, n, k, ldc, col_off)
            (17usize, 512usize, 256usize, 544usize, 16usize),
            (35, 197, 131, 211, 7),
            (19, 24, 128, 32, 4),
            (5, 64, 96, 64, 0),
        ];
        for &(m, n, k, ldc, col_off) in &cases {
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.02)
                .collect();
            let b: Vec<f32> = (0..n * k)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let mut c_ref = vec![-9.5f32; m * ldc];
            sgemm_nt_strided_st(m, n, k, &a, &b, &mut c_ref, ldc, col_off);

            for &threads in &[1usize, 2, 4, 32, 96] {
                let mut c_par = vec![-9.5f32; m * ldc];
                sgemm_nt_strided_simd_par(m, n, k, &a, &b, &mut c_par, ldc, col_off, threads);
                for row in 0..m {
                    for col in 0..ldc {
                        let idx = row * ldc + col;
                        if col < col_off || col >= col_off + n {
                            assert_eq!(
                                c_par[idx].to_bits(),
                                (-9.5f32).to_bits(),
                                "out-of-bounds write m={m} n={n} k={k} threads={threads} r={row} c={col}"
                            );
                        } else {
                            let diff = (c_par[idx] - c_ref[idx]).abs();
                            assert!(
                                diff < 1e-4,
                                "sgemm_nt_strided_simd_par mismatch m={m} n={n} k={k} threads={threads} r={row} c={col}: got={} ref={} diff={diff}",
                                c_par[idx],
                                c_ref[idx]
                            );
                        }
                    }
                }
            }
        }
    }
}

