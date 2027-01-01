// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Bit-exact Twindragon matrix-vector kernels (scalar, AVX2, Arm NEON, parallel, and GPU simulator).

pub mod amx;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
pub mod coded_kernels;
pub mod fspec3_sdot;
pub mod gpu_sim;
pub mod htwist;
#[cfg(target_arch = "x86_64")]
pub mod htwist_avx2;
#[cfg(target_arch = "x86_64")]
pub mod htwist_avx512;
pub mod htwist_coded;
pub mod htwist_dot;
pub mod htwist_nested;
#[cfg(target_arch = "aarch64")]
pub mod htwist_neon;
pub mod layout;
pub mod etwist_coded;
pub mod packed_t2_t4;
pub mod permtf_1p;
pub mod pool;
pub mod q4k_baseline;
pub mod scalar;
pub mod trellis_dot;

#[cfg(target_arch = "x86_64")]
pub use avx2::{
    matvec_dq16_avx2, matvec_dq16_avx2_par, matvec_dq1b_avx2, matvec_dq1b_avx2_par,
    matvec_factored_avx2, matvec_permtf_avx2, matvec_permtf_avx2_par,
};
pub use coded_kernels::{
    build_plans_for_terms_with_table, run_raw_block_with_plans, CdpTilePlan, CodedKeyStore,
    CodedPermuteMatrix, CodedValueStore,
};
pub use fspec3_sdot::{
    matmat4_fspec3_q8, matvec_fspec3_i32, matvec_fspec3_q8, matvec_fspec3_q8_par,
    Fspec3PackedMatrix,
};
pub use gpu_sim::{simulate_gpu_factored, simulate_gpu_htwist, simulate_gpu_lutsm_tf};
pub use htwist::{
    active_simd_backend, matvec_htwist, matvec_htwist_grouped_par,
    matvec_htwist_grouped_scalar_par, matvec_htwist_par, matvec_htwist_scalar,
    matvec_htwist_scalar_par, HTwistBlockedMatrix, HTwistGroupedMatrix,
};
pub use amx::{
    amx_available, apple_amx_available, batched_gemm_available, bf16_slice_to_f32,
    matmat_bf16_amx_par, sgemm_nt, sgemm_nt_strided, sgemm_nt_strided_par,
    sgemm_nt_strided_simd_par, sgemm_nt_strided_st, simd_gemm_available,
};
pub use htwist_coded::{
    htwist_coded_chunk_bytes, pack_htwist_coded_blocks, run_htwist_block_single_plan_overwrite,
    run_htwist_block_with_plans_overwrite, run_htwist_half_block_single_plan_overwrite,
    run_htwist_half_block_with_plans_overwrite, HTwistCodedMatrix,
};
pub use htwist_dot::{
    build_x_tw_lut_into, ceil_pow2_f32, expf_det, has_avx512_vnni_htwist_dot, ldexp_i64_f32,
    matmat4_htwist_dot_grouped_pair_st, matmat_htwist_dot_grouped_expert_st,
    matmat_htwist_dot_grouped_multi_amx_par, matmat_htwist_dot_grouped_multi_par,
    matmat_htwist_dot_grouped_pair_prerht_st, matmat_htwist_dot_grouped_par, matvec_htwist_dot,
    matvec_htwist_dot_grouped_multi_par, matvec_htwist_dot_grouped_pair_rows_prequant,
    matvec_htwist_dot_grouped_par, matvec_htwist_dot_grouped_pow2_i64_par,
    matvec_htwist_dot_grouped_rows_prequant, matvec_htwist_dot_grouped_rows_with_lut,
    matvec_htwist_dot_par, matvec_htwist_dot_scalar_par, prepare_rht_batch_f32,
    quantize_grouped_activation_into, quantize_rht_batch_i8, snap_nearest_pow2_f16,
    HTwistDotMatrix, HTwistGroupedDotMatrix,
};
pub use htwist_nested::{
    moe_swiglu_nested_work_balanced_par, swiglu_nested_cpu_par, swiglu_nested_cpu_prequant_par,
    HTwistNestedColDownMatrix, HTwistNestedSoaMatrix, NestedSwiGluConfig,
};
#[cfg(target_arch = "x86_64")]
pub use htwist_avx2::{
    matvec_htwist_avx2, matvec_htwist_avx2_par, matvec_htwist_grouped_avx2_par,
};
#[cfg(target_arch = "x86_64")]
pub use htwist_avx512::{
    has_avx512_htwist, matvec_htwist_avx512, matvec_htwist_avx512_par,
    matvec_htwist_grouped_avx512_par,
};
#[cfg(target_arch = "aarch64")]
pub use htwist_neon::{
    matvec_htwist_grouped_neon_par, matvec_htwist_neon, matvec_htwist_neon_par,
};
pub use layout::{
    Dq16Matrix, FactoredGeneralMatrix, LutSmBlockedMatrix, LutSmRowMajorMatrix,
    PermTfRowMajorMatrix,
};
pub use etwist_coded::{
    etwist_coded_pair_bytes, pack_etwist_coded_blocks_from_pairs,
    pack_etwist_coded_blocks_from_symbols, run_etwist_block_single_plan_overwrite,
    run_etwist_block_with_plans_overwrite, run_etwist_half_block_single_plan_overwrite,
    run_etwist_half_block_with_plans_overwrite, unpack_etwist_coded_blocks_to_symbols,
    ETwistCdpTable, ETwistCodedMatrix,
};
pub use packed_t2_t4::{
    PackedT2BlockedMatrix, PackedT2RowMajorMatrix, PackedT4BlockedMatrix, PackedT4RowMajorMatrix,
};
pub use permtf_1p::{
    matvec_permtf_1p_t1, matvec_permtf_1p_t1_par, matvec_permtf_1p_t1_scalar, matvec_permtf_1p_tf,
    matvec_permtf_1p_tf_par, matvec_permtf_1p_tf_scalar, PermTf1pMatrix,
};
pub use pool::{
    cpu_topology, detect_topology_from_lists, parallel_for_mut, parallel_run, parse_cpu_list,
    prefill_effective_threads, prefill_effective_threads_with_topology,
    prefill_elementwise_threads, prefill_elementwise_threads_with_topology, CpuTopology,
    SpinLimitGuard,
};
#[cfg(target_arch = "x86_64")]
pub use packed_t2_t4::{
    matvec_dq_t2_avx2, matvec_dq_t2_avx2_par, matvec_dq_t4_avx2, matvec_dq_t4_avx2_par,
    matvec_perm_t2_avx2, matvec_perm_t2_avx2_par, matvec_perm_t4_avx2, matvec_perm_t4_avx2_par,
};
pub use q4k_baseline::{
    matvec_q4k_q8k, matvec_q4k_q8k_par, matvec_q4k_q8k_scalar_par, matvec_q6k_q8k_par,
    quantize_q8_k, BlockQ4K, BlockQ6K, BlockQ8K, Q4KMatrix, Q6KMatrix,
};
#[cfg(target_arch = "x86_64")]
pub use q4k_baseline::{matvec_q4k_q8k_avx2, matvec_q4k_q8k_avx2_par};
#[cfg(target_arch = "aarch64")]
pub use q4k_baseline::matvec_q4k_q8k_neon_par;
pub use scalar::{
    matvec_dq16_scalar, matvec_dq1b_scalar, matvec_factored_scalar, matvec_lutsm_scalar,
};
pub use trellis_dot::{
    has_avx2_trellis, has_avx512_vnni_trellis, has_neon_sdot_trellis, matvec_trellis,
    matvec_trellis_grouped_par, matvec_trellis_grouped_pow2_i64_par,
    matvec_trellis_grouped_prequant_par, matvec_trellis_i32_par, matvec_trellis_i32_scalar,
    matvec_trellis_par, matvec_trellis_scalar, TrellisDotMatrix, TrellisGroupedDotMatrix,
    TrellisScaleFormat,
};
#[cfg(target_arch = "x86_64")]
pub use trellis_dot::{matvec_trellis_avx2, matvec_trellis_avx512_vnni};
#[cfg(target_arch = "aarch64")]
pub use trellis_dot::matvec_trellis_neon;

#[cfg(test)]
mod tests {
    use super::*;
    use twindragon_core::{enumerate_rate_class, matvec_ref, matvec_ref_direct, Symbol};

    fn make_random_symbols(rows: usize, chunks: usize, tail_len: u8, seed: u64) -> Vec<Symbol> {
        let cb = enumerate_rate_class(tail_len);
        let mut state = seed;
        let mut out = Vec::with_capacity(rows * chunks);
        for _ in 0..(rows * chunks) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let idx = ((state >> 32) as usize) % cb.len();
            out.push(cb[idx]);
        }
        out
    }

    fn make_random_x(chunks: usize, max_abs: i32, seed: u64) -> Vec<i32> {
        let mut state = seed;
        let span = (2 * max_abs + 1) as u64;
        let mut out = Vec::with_capacity(chunks * 4);
        for _ in 0..(chunks * 4) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = ((state >> 16) % span) as i32 - max_abs;
            out.push(v);
        }
        out
    }

    #[test]
    fn bit_exact_tail_free_across_all_activation_widths_and_shapes() {
        let shapes = [(1, 1), (17, 13), (32, 64), (65, 131), (128, 256)];
        let widths = [7i32, 31, 127, 2047, 8191, 16383, 32767];

        for &(rows, chunks) in &shapes {
            let syms = make_random_symbols(rows, chunks, 0, (rows * 1009 + chunks) as u64);
            let lutsm_rm = LutSmRowMajorMatrix::from_symbols(&syms, rows, chunks);
            let _lutsm_blk = LutSmBlockedMatrix::from_symbols(&syms, rows, chunks, 32);
            let permtf_rm = PermTfRowMajorMatrix::from_symbols(&syms, rows, chunks);
            let dq16 = Dq16Matrix::from_symbols(&syms, rows, chunks);
            let fac = FactoredGeneralMatrix::from_symbols(&syms, rows, chunks, 32);

            for &max_x in &widths {
                let x = make_random_x(chunks, max_x, (max_x as u64) * 31 + rows as u64);
                let mut ref_out = vec![0i64; rows];
                let mut dir_out = vec![0i64; rows];
                matvec_ref(&syms, rows, chunks, &x, &mut ref_out);
                matvec_ref_direct(&syms, rows, chunks, &x, &mut dir_out);
                assert_eq!(ref_out, dir_out, "ref vs direct mismatch");

                let mut out = vec![0i64; rows];
                matvec_lutsm_scalar(&lutsm_rm, &x, &mut out);
                assert_eq!(out, ref_out, "lutsm_scalar mismatch at {rows}x{chunks} max_x={max_x}");

                matvec_dq1b_scalar(&permtf_rm, &x, &mut out);
                assert_eq!(out, ref_out, "dq1b_scalar mismatch");

                matvec_dq16_scalar(&dq16, &x, &mut out);
                assert_eq!(out, ref_out, "dq16_scalar mismatch");

                matvec_factored_scalar(&fac, &x, &mut out);
                assert_eq!(out, ref_out, "factored_scalar mismatch");

                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    matvec_permtf_avx2(&_lutsm_blk, &x, &mut out);
                    assert_eq!(out, ref_out, "permtf_avx2 mismatch at {rows}x{chunks} max_x={max_x}");

                    matvec_permtf_avx2_par(&_lutsm_blk, &x, &mut out, 4);
                    assert_eq!(out, ref_out, "permtf_avx2_par mismatch");

                    matvec_factored_avx2(&fac, &x, &mut out);
                    assert_eq!(out, ref_out, "factored_avx2 mismatch at max_x={max_x}");

                    matvec_dq1b_avx2(&permtf_rm, &x, &mut out);
                    assert_eq!(out, ref_out, "dq1b_avx2 mismatch at {rows}x{chunks} max_x={max_x}");

                    matvec_dq1b_avx2_par(&permtf_rm, &x, &mut out, 4);
                    assert_eq!(out, ref_out, "dq1b_avx2_par mismatch");

                    matvec_dq16_avx2(&dq16, &x, &mut out);
                    assert_eq!(out, ref_out, "dq16_avx2 mismatch");

                    matvec_dq16_avx2_par(&dq16, &x, &mut out, 4);
                    assert_eq!(out, ref_out, "dq16_avx2_par mismatch");
                }
            }
        }
    }

    #[test]
    fn bit_exact_general_tail_lengths_t1_to_t4() {
        let rows = 37;
        let chunks = 71;
        for tail_len in 1..=4u8 {
            let syms = make_random_symbols(rows, chunks, tail_len, 777 + tail_len as u64);
            let fac = FactoredGeneralMatrix::from_symbols(&syms, rows, chunks, 32);
            let _dq16 = Dq16Matrix::from_symbols(&syms, rows, chunks);
            for &max_x in &[31i32, 127, 8191, 32767] {
                let x = make_random_x(chunks, max_x, 999 + max_x as u64);
                let mut ref_out = vec![0i64; rows];
                matvec_ref(&syms, rows, chunks, &x, &mut ref_out);

                let mut out = vec![0i64; rows];
                matvec_factored_scalar(&fac, &x, &mut out);
                assert_eq!(out, ref_out, "factored_scalar T={tail_len} max_x={max_x}");

                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    matvec_factored_avx2(&fac, &x, &mut out);
                    assert_eq!(out, ref_out, "factored_avx2 T={tail_len} max_x={max_x}");
                    matvec_dq16_avx2(&_dq16, &x, &mut out);
                    assert_eq!(out, ref_out, "dq16_avx2 T={tail_len} max_x={max_x}");
                }
            }
        }
    }

    #[test]
    fn bit_exact_worst_case_accumulator_bounds_and_gpu_sim() {
        // Adversarial worst-case inputs driving narrow accumulators to exact saturation edges.
        let rows = 35;
        let chunks = 130;
        let syms: Vec<Symbol> = (0..rows * chunks)
            .map(|i| Symbol::tail_free((i % 24) as u8, ((i / 24) % 2) as u8, 3))
            .collect();
        let x = vec![32767i32; chunks * 4];
        let mut ref_out = vec![0i64; rows];
        matvec_ref(&syms, rows, chunks, &x, &mut ref_out);

        let lutsm_rm = LutSmRowMajorMatrix::from_symbols(&syms, rows, chunks);
        let _lutsm_blk = LutSmBlockedMatrix::from_symbols(&syms, rows, chunks, 32);

        let mut out = vec![0i64; rows];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            matvec_permtf_avx2(&_lutsm_blk, &x, &mut out);
            assert_eq!(out, ref_out, "worst-case permtf_avx2 overflow/mismatch");
        }

        // Verify GPU CTA simulator across block sizes smaller than, equal to, and larger than tile (64).
        for &bdim in &[16usize, 64, 96] {
            simulate_gpu_lutsm_tf(&lutsm_rm, &x, &mut out, bdim);
            assert_eq!(out, ref_out, "GPU sim mismatch at block_dim={bdim}");
        }

        // Verify general factored GPU simulator at T=2
        let syms_t2 = make_random_symbols(25, 70, 2, 12345);
        let x2 = make_random_x(70, 127, 67890);
        let mut ref2 = vec![0i64; 25];
        matvec_ref(&syms_t2, 25, 70, &x2, &mut ref2);
        let fac2 = FactoredGeneralMatrix::from_symbols(&syms_t2, 25, 70, 32);
        let mut out2 = vec![0i64; 25];
        simulate_gpu_factored(&fac2, &x2, &mut out2, 16);
        assert_eq!(out2, ref2, "GPU factored sim mismatch");
    }

    #[test]
    fn bit_exact_packed_t2_and_t4_across_all_widths() {
        let shapes = [(17usize, 13usize), (32, 64), (65, 131)];
        let widths = [15i32, 127, 2047, 32767];

        for &(rows, chunks) in &shapes {
            let syms_t2 = make_random_symbols(rows, chunks, 2, (rows * 71 + chunks) as u64);
            let _t2_blk = PackedT2BlockedMatrix::from_symbols(&syms_t2, rows, chunks);
            let _t2_rm = PackedT2RowMajorMatrix::from_symbols(&syms_t2, rows, chunks);

            let syms_t4 = make_random_symbols(rows, chunks, 4, (rows * 97 + chunks) as u64);
            let _t4_blk = PackedT4BlockedMatrix::from_symbols(&syms_t4, rows, chunks);
            let _t4_rm = PackedT4RowMajorMatrix::from_symbols(&syms_t4, rows, chunks);

            for &max_x in &widths {
                let x = make_random_x(chunks, max_x, max_x as u64 * 17 + rows as u64);
                let mut ref2 = vec![0i64; rows];
                let mut ref4 = vec![0i64; rows];
                matvec_ref(&syms_t2, rows, chunks, &x, &mut ref2);
                matvec_ref(&syms_t4, rows, chunks, &x, &mut ref4);

                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    let mut out = vec![0i64; rows];
                    matvec_perm_t2_avx2(&_t2_blk, &x, &mut out);
                    assert_eq!(out, ref2, "perm_t2_avx2 mismatch at {rows}x{chunks} max_x={max_x}");
                    matvec_perm_t2_avx2_par(&_t2_blk, &x, &mut out, 4);
                    assert_eq!(out, ref2, "perm_t2_avx2_par mismatch");
                    matvec_dq_t2_avx2(&_t2_rm, &x, &mut out);
                    assert_eq!(out, ref2, "dq_t2_avx2 mismatch at {rows}x{chunks} max_x={max_x}");
                    matvec_dq_t2_avx2_par(&_t2_rm, &x, &mut out, 4);
                    assert_eq!(out, ref2, "dq_t2_avx2_par mismatch");

                    matvec_perm_t4_avx2(&_t4_blk, &x, &mut out);
                    assert_eq!(out, ref4, "perm_t4_avx2 mismatch at {rows}x{chunks} max_x={max_x}");
                    matvec_perm_t4_avx2_par(&_t4_blk, &x, &mut out, 4);
                    assert_eq!(out, ref4, "perm_t4_avx2_par mismatch");
                    matvec_dq_t4_avx2(&_t4_rm, &x, &mut out);
                    assert_eq!(out, ref4, "dq_t4_avx2 mismatch at {rows}x{chunks} max_x={max_x}");
                    matvec_dq_t4_avx2_par(&_t4_rm, &x, &mut out, 4);
                    assert_eq!(out, ref4, "dq_t4_avx2_par mismatch");
                }
            }
        }
    }

    #[test]
    fn verify_q4k_q8k_matches_dequant_dot() {
        let rows = 32;
        let cols = 512;
        let w: Vec<f64> = (0..rows * cols)
            .map(|i| (((i * 37 + 13) % 101) as f64 - 50.0) * 0.002)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 19 + 7) % 83) as f32 - 41.0) * 0.05)
            .collect();

        let q4k = Q4KMatrix::quantize(&w, rows, cols, None);
        assert!((q4k.bits_per_weight() - 4.5).abs() < 1e-9);
        let w_dq = q4k.dequantize();
        let xq = quantize_q8_k(&x);

        let mut out_simd = vec![0.0f32; rows];
        let mut out_scalar = vec![0.0f32; rows];
        matvec_q4k_q8k_par(&q4k, &xq, &mut out_simd, 4);
        matvec_q4k_q8k_scalar_par(&q4k, &xq, &mut out_scalar, 2);
        for r in 0..rows {
            let mut ref_dot = 0.0f64;
            for c in 0..cols {
                let b = c / 256;
                let x_deq = (xq[b].qs[c % 256] as f64) * (xq[b].d as f64);
                ref_dot += w_dq[r * cols + c] * x_deq;
            }
            assert!(
                (out_simd[r] as f64 - ref_dot).abs() < 1e-4,
                "Q4_K SIMD mismatch at row {r}: {} vs {ref_dot}",
                out_simd[r]
            );
            assert!(
                (out_scalar[r] as f64 - ref_dot).abs() < 1e-4,
                "Q4_K scalar mismatch at row {r}: {} vs {ref_dot}",
                out_scalar[r]
            );
        }
    }

    #[test]
    fn bit_exact_htwist_k2_k3_k4_all_modes_and_gpu_sim() {
        use twindragon_core::{matvec_htwist_ref, HTwistSymbol};
        let shapes = [(17usize, 13usize), (32, 64), (65, 131)];
        // Covers all 4 tile modes: mode 0 (31), mode 1 (127), mode 2 (2047, 8191), mode 3 (32767)
        let widths = [31i32, 127, 2047, 8191, 32767];

        for k_bits in [2u8, 3u8, 4u8] {
            let max_odd = (1i32 << k_bits) - 1;
            let levels = 1u64 << k_bits;
            for &(rows, chunks) in &shapes {
                let mut state = (k_bits as u64) * 10007 + (rows as u64) * 97 + chunks as u64;
                let mut syms = Vec::with_capacity(rows * chunks);
                for _ in 0..(rows * chunks) {
                    let mut q = [0i32; 4];
                    for i in 0..4 {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let u = ((state >> 32) % levels) as i32;
                        q[i] = 2 * u - max_odd;
                    }
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let tw = ((state >> 40) & 1) as u8;
                    syms.push(HTwistSymbol::from_odd_coords(q, tw, k_bits));
                }

                let mat = HTwistBlockedMatrix::from_symbols(&syms, rows, chunks, k_bits);
                for &max_x in &widths {
                    let x = make_random_x(chunks, max_x, max_x as u64 * 53 + k_bits as u64);
                    let mut ref_out = vec![0i64; rows];
                    matvec_htwist_ref(&syms, rows, chunks, &x, &mut ref_out);

                    let mut out = vec![0i64; rows];
                    matvec_htwist_scalar(&mat, &x, &mut out);
                    assert_eq!(out, ref_out, "htwist_scalar K={k_bits} {rows}x{chunks} max_x={max_x}");

                    matvec_htwist(&mat, &x, &mut out);
                    assert_eq!(out, ref_out, "htwist K={k_bits} {rows}x{chunks} max_x={max_x}");

                    matvec_htwist_par(&mat, &x, &mut out, 4);
                    assert_eq!(out, ref_out, "htwist_par K={k_bits} max_x={max_x}");
                }

                // Verify Metal/CUDA CTA simulator across block sizes smaller/equal/larger than tile
                let x_gpu = make_random_x(chunks, 32767, 4242 + k_bits as u64);
                let mut ref_gpu = vec![0i64; rows];
                matvec_htwist_ref(&syms, rows, chunks, &x_gpu, &mut ref_gpu);
                let mut out_gpu = vec![0i64; rows];
                for &bdim in &[16usize, 64, 96] {
                    simulate_gpu_htwist(&mat, &x_gpu, &mut out_gpu, bdim);
                    assert_eq!(out_gpu, ref_gpu, "GPU H-Twist sim K={k_bits} bdim={bdim}");
                }
            }
        }

        // Verify grouped FP16-scale SIMD kernel matches portable scalar kernel across K=2,3,4
        let rows = 37usize;
        let chunks = 64usize; // 256 cols, 2 groups of 32 chunks (128 weights)
        let group_chunks = 32usize;
        let num_groups = chunks / group_chunks;
        let x_f32: Vec<f32> = (0..chunks * 4)
            .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let scales: Vec<f64> = (0..rows * num_groups)
            .map(|i| 0.005 + ((i % 13) as f64) * 0.001)
            .collect();
        for k_bits in [2u8, 3u8, 4u8] {
            let max_odd = (1i32 << k_bits) - 1;
            let levels = 1u64 << k_bits;
            let mut state = 99991u64 + k_bits as u64;
            let mut syms = Vec::with_capacity(rows * chunks);
            for _ in 0..(rows * chunks) {
                let mut q = [0i32; 4];
                for i in 0..4 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((state >> 32) % levels) as i32;
                    q[i] = 2 * u - max_odd;
                }
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                syms.push(HTwistSymbol::from_odd_coords(q, ((state >> 40) & 1) as u8, k_bits));
            }
            let layer = HTwistGroupedMatrix::from_parts(
                &syms,
                rows,
                chunks,
                k_bits,
                group_chunks,
                &scales,
                None,
                64,
            );
            for &qmax in &[31i32, 127] {
                let mut out_simd = vec![0.0f32; rows];
                let mut out_scalar = vec![0.0f32; rows];
                matvec_htwist_grouped_par(&layer, &x_f32, &mut out_simd, qmax, 4);
                matvec_htwist_grouped_scalar_par(&layer, &x_f32, &mut out_scalar, qmax, 2);
                for r in 0..rows {
                    assert!(
                        (out_simd[r] - out_scalar[r]).abs() < 1e-4,
                        "grouped H-Twist mismatch K={k_bits} qmax={qmax} row={r}: {} vs {}",
                        out_simd[r],
                        out_scalar[r]
                    );
                }
            }
        }
    }

    #[test]
    fn bit_exact_htwist_dot_k2_k3_k4_all_widths_and_grouped() {
        use twindragon_core::{matvec_htwist_ref, HTwistSymbol};
        let shapes = [(17usize, 13usize), (32, 64), (67, 131)];
        // Covers A6 (31), A7 (63 -> fast x-side twist), A8 (127 -> w-side twist), A15 (32767)
        let widths = [31i32, 63, 127, 32767];

        let ref_grouped_dot = |syms: &[HTwistSymbol],
                               rows: usize,
                               chunks: usize,
                               group_chunks: usize,
                               scales: &[f64],
                               x_f32: &[f32],
                               qmax: i32|
         -> Vec<f32> {
            let num_groups = chunks / group_chunks;
            let group_elems = group_chunks * 4;
            let qmax_f = qmax as f32;
            let mut x_q = vec![0i32; chunks * 4];
            let mut x_sc = vec![0.0f32; num_groups];
            for g in 0..num_groups {
                let slice = &x_f32[g * group_elems..(g + 1) * group_elems];
                let amax = slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let s = amax / qmax_f;
                x_sc[g] = s;
                if s > 1e-15 {
                    let inv_s = 1.0 / s;
                    for i in 0..group_elems {
                        x_q[g * group_elems + i] =
                            (slice[i] * inv_s).round().clamp(-qmax_f, qmax_f) as i32;
                    }
                }
            }
            let mut out = vec![0.0f32; rows];
            for r in 0..rows {
                let mut sum_f = 0.0f32;
                for g in 0..num_groups {
                    let mut g_acc = 0i64;
                    for c in (g * group_chunks)..((g + 1) * group_chunks) {
                        let xc = [
                            x_q[4 * c],
                            x_q[4 * c + 1],
                            x_q[4 * c + 2],
                            x_q[4 * c + 3],
                        ];
                        g_acc += syms[r * chunks + c].decode_w().dot_i64(xc);
                    }
                    sum_f += (g_acc as f32) * (scales[r * num_groups + g] as f32) * x_sc[g];
                }
                out[r] = sum_f;
            }
            out
        };

        for k_bits in [1u8, 2u8, 3u8, 4u8, 5u8] {
            let max_odd = (1i32 << k_bits) - 1;
            let levels = 1u64 << k_bits;
            for &(rows, chunks) in &shapes {
                let mut state = (k_bits as u64) * 20011 + (rows as u64) * 101 + chunks as u64;
                let mut syms = Vec::with_capacity(rows * chunks);
                for _ in 0..(rows * chunks) {
                    let mut q = [0i32; 4];
                    for i in 0..4 {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let u = ((state >> 32) % levels) as i32;
                        q[i] = 2 * u - max_odd;
                    }
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let tw = ((state >> 40) & 1) as u8;
                    syms.push(HTwistSymbol::from_odd_coords(q, tw, k_bits));
                }

                let dot_mat = HTwistDotMatrix::from_symbols(&syms, rows, chunks, k_bits);
                if chunks % htwist_dot::DOT_BLOCK_CHUNKS == 0 {
                    assert!(
                        (dot_mat.bits_per_weight() - (k_bits as f64 + 0.25)).abs() < 1e-12,
                        "unexpected bpw for K={k_bits}: {}",
                        dot_mat.bits_per_weight()
                    );
                }
                for &max_x in &widths {
                    let x = make_random_x(chunks, max_x, max_x as u64 * 71 + k_bits as u64);
                    let mut ref_out = vec![0i64; rows];
                    matvec_htwist_ref(&syms, rows, chunks, &x, &mut ref_out);

                    let mut out_sc = vec![0i64; rows];
                    let mut out_simd = vec![0i64; rows];
                    matvec_htwist_dot_scalar_par(&dot_mat, &x, &mut out_sc, 2);
                    matvec_htwist_dot_par(&dot_mat, &x, &mut out_simd, 4);
                    assert_eq!(out_sc, ref_out, "htwist_dot scalar K={k_bits} {rows}x{chunks} max_x={max_x}");
                    assert_eq!(out_simd, ref_out, "htwist_dot SIMD K={k_bits} {rows}x{chunks} max_x={max_x}");
                }
            }

            // Grouped G128 parity against exact reference (and HTwistGroupedMatrix 0-mul for K<=4)
            let rows = 37usize;
            let chunks = 64usize;
            let num_groups = chunks / 32;
            let x_f32: Vec<f32> = (0..chunks * 4)
                .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.03)
                .collect();
            let scales: Vec<f64> = (0..rows * num_groups)
                .map(|i| 0.005 + ((i % 13) as f64) * 0.001)
                .collect();
            let mut state = 55555u64 + k_bits as u64;
            let mut syms = Vec::with_capacity(rows * chunks);
            for _ in 0..(rows * chunks) {
                let mut q = [0i32; 4];
                for i in 0..4 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    q[i] = 2 * (((state >> 32) % levels) as i32) - max_odd;
                }
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                syms.push(HTwistSymbol::from_odd_coords(q, ((state >> 40) & 1) as u8, k_bits));
            }
            let grp_dot = HTwistGroupedDotMatrix::from_parts(&syms, rows, chunks, k_bits, 32, &scales, None, 64);
            let grp_0mul = (2..=4).contains(&k_bits).then(|| {
                HTwistGroupedMatrix::from_parts(&syms, rows, chunks, k_bits, 32, &scales, None, 64)
            });
            for &qmax in &[31i32, 63, 127] {
                let out_ref = ref_grouped_dot(&syms, rows, chunks, 32, &scales, &x_f32, qmax);
                let mut out_dot = vec![0.0f32; rows];
                matvec_htwist_dot_grouped_par(&grp_dot, &x_f32, &mut out_dot, qmax, 4);
                for r in 0..rows {
                    assert!(
                        (out_ref[r] - out_dot[r]).abs() < 1e-4,
                        "grouped G128 dot vs ref mismatch K={k_bits} qmax={qmax} row={r}: {} vs {}",
                        out_ref[r],
                        out_dot[r]
                    );
                }
                if let Some(ref g0) = grp_0mul {
                    let mut out_0mul = vec![0.0f32; rows];
                    matvec_htwist_grouped_par(g0, &x_f32, &mut out_0mul, qmax, 4);
                    for r in 0..rows {
                        assert!(
                            (out_0mul[r] - out_dot[r]).abs() < 1e-4,
                            "grouped dot mismatch K={k_bits} qmax={qmax} row={r}: {} vs {}",
                            out_0mul[r],
                            out_dot[r]
                        );
                    }
                }
            }

            // Verify G32 (group_chunks=8) parity against exact reference (and 0-mul for K<=4) + decode_row_f32!
            let ng32 = chunks / 8;
            let scales32: Vec<f64> = (0..rows * ng32)
                .map(|i| 0.004 + ((i % 11) as f64) * 0.001)
                .collect();
            let grp32_dot = HTwistGroupedDotMatrix::from_parts(&syms, rows, chunks, k_bits, 8, &scales32, None, 0);
            let grp32_0mul = (2..=4).contains(&k_bits).then(|| {
                HTwistGroupedMatrix::from_parts(&syms, rows, chunks, k_bits, 8, &scales32, None, 0)
            });
            for &qmax in &[63i32, 127] {
                let out_ref = ref_grouped_dot(&syms, rows, chunks, 8, &scales32, &x_f32, qmax);
                let mut out_dot = vec![0.0f32; rows];
                matvec_htwist_dot_grouped_par(&grp32_dot, &x_f32, &mut out_dot, qmax, 4);
                for r in 0..rows {
                    assert!(
                        (out_ref[r] - out_dot[r]).abs() < 1e-4,
                        "grouped G32 dot vs ref mismatch K={k_bits} qmax={qmax} row={r}: {} vs {}",
                        out_ref[r],
                        out_dot[r]
                    );
                }
                if let Some(ref g0) = grp32_0mul {
                    let mut out_0mul = vec![0.0f32; rows];
                    matvec_htwist_grouped_par(g0, &x_f32, &mut out_0mul, qmax, 4);
                    for r in 0..rows {
                        assert!(
                            (out_0mul[r] - out_dot[r]).abs() < 1e-4,
                            "grouped G32 dot mismatch K={k_bits} qmax={qmax} row={r}: {} vs {}",
                            out_0mul[r],
                            out_dot[r]
                        );
                    }
                }
            }
            // Verify decode_row_f32 AND decode_rows_f32_raw (NEON/AVX2 AMX unpack) match exact symbol decode!
            let mut decoded_row = vec![0.0f32; chunks * 4];
            grp32_dot.decode_row_f32(3, &mut decoded_row);
            let mut decoded_raw = vec![0.0f32; rows * chunks * 4];
            grp32_dot.decode_rows_f32_raw(0, rows, &mut decoded_raw);
            for c in 0..chunks {
                let w = syms[3 * chunks + c].decode_w().0;
                let sc = scales32[3 * ng32 + c / 8] as f32;
                for lane in 0..4 {
                    let expected = (w[lane] as f32) * sc;
                    assert!(
                        (decoded_row[4 * c + lane] - expected).abs() < 1e-6,
                        "decode_row_f32 exact weight mismatch K={k_bits} c={c} lane={lane}"
                    );
                    assert!(
                        (decoded_raw[3 * chunks * 4 + 4 * c + lane] - expected).abs() < 1e-6,
                        "decode_rows_f32_raw exact weight mismatch K={k_bits} c={c} lane={lane}"
                    );
                }
            }
            let ref_r3: f32 = decoded_row.iter().zip(x_f32.iter()).map(|(a, b)| a * b).sum();
            let mut out_dot_ref = vec![0.0f32; rows];
            matvec_htwist_dot_grouped_par(&grp32_dot, &x_f32, &mut out_dot_ref, 127, 2);
            assert!(
                (out_dot_ref[3] - ref_r3).abs() < 0.05,
                "decode_row_f32 mismatch K={k_bits}: {} vs {ref_r3}",
                out_dot_ref[3]
            );

            // Verify 4-token batched prefill matmat matches single-token matvec bit-for-bit!
            let x_b: Vec<Vec<f32>> = (0..4)
                .map(|b| {
                    (0..chunks * 4)
                        .map(|i| ((((i + b * 17) * 29 + 11) % 97) as f32 - 48.0) * 0.03)
                        .collect()
                })
                .collect();
            let x_refs: Vec<&[f32]> = x_b.iter().map(|v| v.as_slice()).collect();
            let mut out_b: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0f32; rows]).collect();
            {
                let mut out_muts: Vec<&mut [f32]> = out_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_par(&grp_dot, &x_refs, &mut out_muts, 127, 4);
            }
            for b in 0..4 {
                let mut single = vec![0.0f32; rows];
                matvec_htwist_dot_grouped_par(&grp_dot, &x_b[b], &mut single, 127, 4);
                for r in 0..rows {
                    assert!(
                        (out_b[b][r] - single[r]).abs() < 1e-4,
                        "matmat4 mismatch K={k_bits} b={b} r={r}: {} vs {}",
                        out_b[b][r],
                        single[r]
                    );
                }
            }

            // Verify AMX / batched multi-projection matmat (B=12, with RHT signs, G128 & G32)
            // matches exact dequantized FP32 dot product to < 1e-4!
            let cols = chunks * 4;
            let rht_signs: Vec<i8> = (0..cols).map(|i| if (i * 7 + 3) % 2 == 0 { 1 } else { -1 }).collect();
            let grp_rht_g128 = HTwistGroupedDotMatrix::from_parts(
                &syms, rows, chunks, k_bits, 32, &scales, Some(rht_signs.clone()), 64,
            );
            let grp_rht_g32 = HTwistGroupedDotMatrix::from_parts(
                &syms, rows, chunks, k_bits, 8, &scales32, Some(rht_signs), 64,
            );
            let x_b12: Vec<Vec<f32>> = (0..12)
                .map(|b| {
                    (0..cols)
                        .map(|i| ((((i + b * 23) * 31 + 5) % 89) as f32 - 44.0) * 0.025)
                        .collect()
                })
                .collect();
            let x_refs12: Vec<&[f32]> = x_b12.iter().map(|v| v.as_slice()).collect();
            let mut out_g128: Vec<Vec<f32>> = (0..12).map(|_| vec![0.0f32; rows]).collect();
            let mut out_g32: Vec<Vec<f32>> = (0..12).map(|_| vec![0.0f32; rows]).collect();
            {
                let mut m1: Vec<&mut [f32]> = out_g128.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut m2: Vec<&mut [f32]> = out_g32.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_multi_amx_par(
                    &[&grp_rht_g128, &grp_rht_g32],
                    &x_refs12,
                    &mut [&mut m1, &mut m2],
                    4,
                );
            }
            let mut row_buf = vec![0.0f32; cols];
            for r in [0usize, 5, rows - 1] {
                grp_rht_g128.decode_row_f32(r, &mut row_buf);
                for b in 0..12 {
                    let ref_v: f32 = row_buf.iter().zip(x_b12[b].iter()).map(|(a, c)| a * c).sum();
                    assert!(
                        (out_g128[b][r] - ref_v).abs() < 1e-3,
                        "AMX G128 RHT mismatch K={k_bits} b={b} r={r}: {} vs {ref_v}",
                        out_g128[b][r]
                    );
                }
                grp_rht_g32.decode_row_f32(r, &mut row_buf);
                for b in 0..12 {
                    let ref_v: f32 = row_buf.iter().zip(x_b12[b].iter()).map(|(a, c)| a * c).sum();
                    assert!(
                        (out_g32[b][r] - ref_v).abs() < 1e-3,
                        "AMX G32 RHT mismatch K={k_bits} b={b} r={r}: {} vs {ref_v}",
                        out_g32[b][r]
                    );
                }
            }
        }

        // Verify AMX BF16 matmat against exact scalar BF16 dot product
        let rows = 33usize;
        let cols = 256usize;
        let w_bf16: Vec<u16> = (0..rows * cols)
            .map(|i| {
                let v = (((i * 17 + 9) % 79) as f32 - 39.0) * 0.01;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let x_bf: Vec<Vec<f32>> = (0..10)
            .map(|b| (0..cols).map(|i| (((i + b * 11) % 61) as f32 - 30.0) * 0.02).collect())
            .collect();
        let x_refs: Vec<&[f32]> = x_bf.iter().map(|v| v.as_slice()).collect();
        let mut out_bf: Vec<Vec<f32>> = (0..10).map(|_| vec![0.0f32; rows]).collect();
        {
            let mut out_m: Vec<&mut [f32]> = out_bf.iter_mut().map(|v| v.as_mut_slice()).collect();
            matmat_bf16_amx_par(&w_bf16, rows, cols, &x_refs, &mut out_m, 4);
        }
        for b in 0..10 {
            for r in 0..rows {
                let ref_v: f32 = (0..cols)
                    .map(|c| f32::from_bits((w_bf16[r * cols + c] as u32) << 16) * x_bf[b][c])
                    .sum();
                assert!(
                    (out_bf[b][r] - ref_v).abs() < 1e-4,
                    "AMX BF16 mismatch b={b} r={r}: {} vs {ref_v}",
                    out_bf[b][r]
                );
            }
        }
        // Verify pure-Rust cache-blocked SIMD GEMM (st & par) across odd shapes, k > KC, and strided offsets!
        for &(m, n, k, ldc, col_off) in &[
            (1usize, 1usize, 17usize, 5usize, 2usize),
            (3, 7, 131, 16, 4),
            (7, 53, 600, 80, 11),
            (13, 100, 1031, 128, 16),
            (16, 128, 512, 128, 0),
        ] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 19 + 7) % 73) as f32 - 36.0) * 0.03)
                .collect();
            let b: Vec<f32> = (0..n * k)
                .map(|i| (((i * 23 + 11) % 67) as f32 - 33.0) * 0.025)
                .collect();
            let mut c_st = vec![-99.0f32; m * ldc];
            let mut c_par = vec![-99.0f32; m * ldc];
            sgemm_nt_strided_st(m, n, k, &a, &b, &mut c_st, ldc, col_off);
            sgemm_nt_strided_simd_par(m, n, k, &a, &b, &mut c_par, ldc, col_off, 4);
            for i in 0..m {
                for j in 0..ldc {
                    if j < col_off || j >= col_off + n {
                        assert_eq!(c_st[i * ldc + j], -99.0);
                        assert_eq!(c_par[i * ldc + j], -99.0);
                    } else {
                        let jj = j - col_off;
                        let mut ref_v = 0.0f64;
                        for p in 0..k {
                            ref_v += (a[i * k + p] as f64) * (b[jj * k + p] as f64);
                        }
                        assert!(
                            (c_st[i * ldc + j] as f64 - ref_v).abs() < 1e-3,
                            "sgemm_st mismatch ({m}x{n}x{k}) at ({i},{jj}): {} vs {ref_v}",
                            c_st[i * ldc + j]
                        );
                        assert!(
                            (c_par[i * ldc + j] as f64 - ref_v).abs() < 1e-3,
                            "sgemm_par mismatch ({m}x{n}x{k}) at ({i},{jj}): {} vs {ref_v}",
                            c_par[i * ldc + j]
                        );
                    }
                }
            }
        }

        // Verify matmat8 / pre-RHT MoE expert pair & expert_st across odd batch sizes (1..=11), K=2..=5, G128 & G32
        for k_bits in [1u8, 2u8, 3u8, 4u8, 5u8] {
            let rows = 40usize;
            let chunks = 64usize; // cols = 256
            let cols = chunks * 4;
            let max_odd = (1i32 << k_bits) - 1;
            let levels = 1u64 << k_bits;
            let mut state = 0x5EED_0001u64 + k_bits as u64;
            let mut mk_syms = || {
                let mut v = Vec::with_capacity(rows * chunks);
                for _ in 0..(rows * chunks) {
                    let mut q = [0i32; 4];
                    for i in 0..4 {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        q[i] = 2 * (((state >> 32) % levels) as i32) - max_odd;
                    }
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    v.push(twindragon_core::HTwistSymbol::from_odd_coords(q, ((state >> 40) & 1) as u8, k_bits));
                }
                v
            };
            let syms_a = mk_syms();
            let syms_b = mk_syms();
            let rht_signs: Vec<i8> = (0..cols).map(|i| if (i * 13 + 5) % 2 == 0 { 1 } else { -1 }).collect();
            for &grp_ch in &[32usize, 8usize] {
                let ng = chunks / grp_ch;
                let sc_a: Vec<f64> = (0..rows * ng).map(|i| 0.004 + (i % 7) as f64 * 0.001).collect();
                let sc_b: Vec<f64> = (0..rows * ng).map(|i| 0.003 + (i % 9) as f64 * 0.001).collect();
                let la = HTwistGroupedDotMatrix::from_parts(&syms_a, rows, chunks, k_bits, grp_ch, &sc_a, Some(rht_signs.clone()), 64);
                let lb = HTwistGroupedDotMatrix::from_parts(&syms_b, rows, chunks, k_bits, grp_ch, &sc_b, Some(rht_signs.clone()), 64);

                let total_b = 11usize;
                let xs: Vec<Vec<f32>> = (0..total_b)
                    .map(|b| (0..cols).map(|i| (((i * 17 + b * 29 + 3) % 83) as f32 - 41.0) * 0.02).collect())
                    .collect();
                let x_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                let mut x_rht = Vec::new();
                let mut x_xt0 = Vec::new();
                let mut x_xsc = Vec::new();
                prepare_rht_batch_f32(&la, &x_refs, &mut x_rht, 2);
                quantize_rht_batch_i8(&la, &x_rht, total_b, 127, &mut x_xt0, &mut x_xsc, 2);

                let idxs = [0usize, 2, 3, 5, 6, 7, 8, 9, 10]; // 9 tokens (> 8 to test 8+1 chunking!)
                let mut oa = vec![vec![0.0f32; rows]; idxs.len()];
                let mut ob = vec![vec![0.0f32; rows]; idxs.len()];
                {
                    let mut ma: Vec<&mut [f32]> = oa.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut mb: Vec<&mut [f32]> = ob.iter_mut().map(|v| v.as_mut_slice()).collect();
                    matmat_htwist_dot_grouped_pair_prerht_st(&la, &lb, &x_rht, &x_xt0, &x_xsc, &idxs, &mut ma, &mut mb, 127);
                }
                let mut oe = vec![vec![0.0f32; rows]; idxs.len()];
                {
                    let xr: Vec<&[f32]> = idxs.iter().map(|&tk| xs[tk].as_slice()).collect();
                    let mut me: Vec<&mut [f32]> = oe.iter_mut().map(|v| v.as_mut_slice()).collect();
                    matmat_htwist_dot_grouped_expert_st(&la, &xr, &mut me, 127);
                }
                let mut single_a = vec![0.0f32; rows];
                let mut single_b = vec![0.0f32; rows];
                let mut wa_f32 = vec![0.0f32; rows * cols];
                let mut wb_f32 = vec![0.0f32; rows * cols];
                la.decode_rows_f32_raw(0, rows, &mut wa_f32);
                lb.decode_rows_f32_raw(0, rows, &mut wb_f32);
                for (pos, &tk) in idxs.iter().enumerate() {
                    matvec_htwist_dot_grouped_par(&la, &xs[tk], &mut single_a, 127, 1);
                    matvec_htwist_dot_grouped_par(&lb, &xs[tk], &mut single_b, 127, 1);
                    let xr_tok = &x_rht[tk * cols..(tk + 1) * cols];
                    for r in 0..rows {
                        let fp32_a: f32 = (0..cols).map(|c| wa_f32[r * cols + c] * xr_tok[c]).sum();
                        let fp32_b: f32 = (0..cols).map(|c| wb_f32[r * cols + c] * xr_tok[c]).sum();
                        let err_a = (oa[pos][r] - single_a[r]).abs().min((oa[pos][r] - fp32_a).abs());
                        let err_b = (ob[pos][r] - single_b[r]).abs().min((ob[pos][r] - fp32_b).abs());
                        let err_e = (oe[pos][r] - single_a[r]).abs().min((oe[pos][r] - fp32_a).abs());
                        assert!(err_a < 1e-3, "prerht pair A mismatch K={k_bits} grp={grp_ch}: got={} int8={} fp32={}", oa[pos][r], single_a[r], fp32_a);
                        assert!(err_b < 1e-3, "prerht pair B mismatch K={k_bits} grp={grp_ch}: got={} int8={} fp32={}", ob[pos][r], single_b[r], fp32_b);
                        assert!(err_e < 1e-3, "expert_st mismatch K={k_bits} grp={grp_ch}: got={} int8={} fp32={}", oe[pos][r], single_a[r], fp32_a);
                    }
                }
            }
        }
    }

    #[test]
    fn bit_exact_permtf_1p_tf_and_t1() {
        use twindragon_core::{
            decode_act_t1_doubled, decode_act_tf_doubled, quantize_block16_act_t1_i32,
            quantize_block16_act_tf_i32,
        };
        for &(rows, chunks) in &[(37usize, 32usize), (128, 64)] {
            let syms = make_random_symbols(rows, chunks, 0, (rows * 131 + chunks) as u64);
            let mat = PermTf1pMatrix::from_symbols(&syms, rows, chunks);
            let x_raw = make_random_x(chunks, 12000, 0xCAFE + rows as u64);
            let num_blocks = chunks / 16;

            // 1. act-tf (193 symbols, 1 byte plane)
            let mut x_codes = vec![0u8; chunks];
            let mut x_shifts_tf = vec![0u32; num_blocks];
            let mut x_doubled_tf = vec![0i32; chunks * 4];
            for b in 0..num_blocks {
                let inp: &[i32; 64] = x_raw[b * 64..(b + 1) * 64].try_into().unwrap();
                let out_c: &mut [u8; 16] = (&mut x_codes[b * 16..(b + 1) * 16]).try_into().unwrap();
                x_shifts_tf[b] = quantize_block16_act_tf_i32(inp, true, out_c);
                for c in 0..16 {
                    let v2 = decode_act_tf_doubled(out_c[c], x_shifts_tf[b]).0;
                    x_doubled_tf[(b * 16 + c) * 4..(b * 16 + c + 1) * 4].copy_from_slice(&v2);
                }
            }
            let mut ref_tf = vec![0i64; rows];
            matvec_ref(&syms, rows, chunks, &x_doubled_tf, &mut ref_tf);

            let mut out_sc = vec![0i64; rows];
            let mut out_simd = vec![0i64; rows];
            matvec_permtf_1p_tf_scalar(&mat, &x_codes, &x_shifts_tf, &mut out_sc);
            matvec_permtf_1p_tf_par(&mat, &x_codes, &x_shifts_tf, &mut out_simd, 4);
            for r in 0..rows {
                assert_eq!(ref_tf[r], 2 * out_sc[r], "permtf_1p_tf scalar mismatch row={r}");
                assert_eq!(out_sc[r], out_simd[r], "permtf_1p_tf SIMD mismatch row={r}");
            }

            // 2. act-t1 (769 symbols, 1 byte plane)
            let mut x_syms = vec![0u16; chunks];
            let mut x_shifts_t1 = vec![0u32; num_blocks];
            let mut x_doubled_t1 = vec![0i32; chunks * 4];
            for b in 0..num_blocks {
                let inp: &[i32; 64] = x_raw[b * 64..(b + 1) * 64].try_into().unwrap();
                let out_s: &mut [u16; 16] = (&mut x_syms[b * 16..(b + 1) * 16]).try_into().unwrap();
                x_shifts_t1[b] = quantize_block16_act_t1_i32(inp, true, out_s);
                for c in 0..16 {
                    let v2 = decode_act_t1_doubled(out_s[c], x_shifts_t1[b]).0;
                    x_doubled_t1[(b * 16 + c) * 4..(b * 16 + c + 1) * 4].copy_from_slice(&v2);
                }
            }
            let mut ref_t1 = vec![0i64; rows];
            matvec_ref(&syms, rows, chunks, &x_doubled_t1, &mut ref_t1);

            matvec_permtf_1p_t1_scalar(&mat, &x_syms, &x_shifts_t1, &mut out_sc);
            matvec_permtf_1p_t1_par(&mat, &x_syms, &x_shifts_t1, &mut out_simd, 4);
            for r in 0..rows {
                assert_eq!(ref_t1[r], 2 * out_sc[r], "permtf_1p_t1 scalar mismatch row={r}");
                assert_eq!(out_sc[r], out_simd[r], "permtf_1p_t1 SIMD mismatch row={r}");
            }
        }
    }

    #[test]
    fn htwist_dot_prequant_rows_and_multi_matmat_parity() {
        use twindragon_core::{generate_rht_signs, matvec_htwist_ref, HTwistSymbol};
        // Test odd & even row counts across all K=2..=5 and G128/G32, including 2-row NEON / AVX-512 VNNI paths
        // and multi-layer batched prefill up to B=17 (exercises 16+1 and 8+8+1 chunk boundaries!).
        let cols = 512usize;
        let chunks = cols / 4;
        let signs = generate_rht_signs(cols, 0x2026_F15D);
        for &rows in &[33usize, 64usize, 79usize] {
            for k_bits in [2u8, 3u8, 4u8, 5u8] {
                let max_odd = (1i32 << k_bits) - 1;
                let levels = 1u64 << k_bits;
                let mut state = 0x9999u64 + (rows as u64) * 97 + k_bits as u64;
                let mut mk_syms = || {
                    let mut v = Vec::with_capacity(rows * chunks);
                    for _ in 0..(rows * chunks) {
                        let mut q = [0i32; 4];
                        for i in 0..4 {
                            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                            q[i] = 2 * (((state >> 32) % levels) as i32) - max_odd;
                        }
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        v.push(HTwistSymbol::from_odd_coords(q, ((state >> 40) & 1) as u8, k_bits));
                    }
                    v
                };
                let syms_a = mk_syms();
                let syms_b = mk_syms();

                // 1) Raw bit-exact i64 parity (exercises AVX-512 VNNI raw worker on x86_64 and NEON sdot on aarch64)
                let dot_mat = HTwistDotMatrix::from_symbols(&syms_a, rows, chunks, k_bits);
                for &max_x in &[31i32, 63i32, 127i32] {
                    let x = make_random_x(chunks, max_x, 0xABCD + (k_bits as u64) * 31 + max_x as u64);
                    let mut ref_out = vec![0i64; rows];
                    let mut simd_out = vec![0i64; rows];
                    matvec_htwist_ref(&syms_a, rows, chunks, &x, &mut ref_out);
                    matvec_htwist_dot_par(&dot_mat, &x, &mut simd_out, 4);
                    assert_eq!(simd_out, ref_out, "raw dot mismatch K={k_bits} rows={rows} max_x={max_x}");
                }

                // 2) Grouped prequant rows + multi-layer matmat parity (G128 & G32)
                for &grp_ch in &[32usize, 8usize] {
                    let ng = chunks / grp_ch;
                    let sc_a: Vec<f64> = (0..rows * ng).map(|i| 0.004 + (i % 11) as f64 * 0.001).collect();
                    let sc_b: Vec<f64> = (0..rows * ng).map(|i| 0.003 + (i % 7) as f64 * 0.001).collect();
                    let la = HTwistGroupedDotMatrix::from_parts(&syms_a, rows, chunks, k_bits, grp_ch, &sc_a, Some(signs.clone()), 64);
                    let lb = HTwistGroupedDotMatrix::from_parts(&syms_b, rows, chunks, k_bits, grp_ch, &sc_b, Some(signs.clone()), 64);
                    if (rows & 3) == 0 && grp_ch == 32 && ng == la.mat.num_blocks * 2 {
                        let mut la_r4 = la.clone();
                        la_r4.repack_r4_inplace();
                        assert!(la_r4.r4_interleaved);
                        let mut lb_r4 = lb.clone();
                        lb_r4.repack_r4_inplace();
                        assert!(lb_r4.r4_interleaved);
                        let x_f32: Vec<f32> = (0..cols).map(|i| (((i * 23 + 7) % 89) as f32 - 44.0) * 0.025).collect();
                        for &qmax in &[63i32, 127i32] {
                            let mut ref_out = vec![0.0f32; rows];
                            let mut r4_out = vec![0.0f32; rows];
                            matvec_htwist_dot_grouped_par(&la, &x_f32, &mut ref_out, qmax, 4);
                            matvec_htwist_dot_grouped_par(&la_r4, &x_f32, &mut r4_out, qmax, 4);
                            for r in 0..rows {
                                assert!(
                                    (ref_out[r] - r4_out[r]).abs() < 1e-4,
                                    "r4_interleaved matvec mismatch K={k_bits} rows={rows} qmax={qmax} r={r}: {} vs {}",
                                    ref_out[r],
                                    r4_out[r]
                                );
                            }
                            // Multi-projection fused matvec with r4_interleaved at both qmax=63 and qmax=127
                            let mut ref_a = vec![0.0f32; rows];
                            let mut ref_b = vec![0.0f32; rows];
                            let mut r4_a = vec![0.0f32; rows];
                            let mut r4_b = vec![0.0f32; rows];
                            matvec_htwist_dot_grouped_multi_par(&[&la, &lb], &x_f32, &mut [&mut ref_a, &mut ref_b], qmax, 4);
                            matvec_htwist_dot_grouped_multi_par(&[&la_r4, &lb_r4], &x_f32, &mut [&mut r4_a, &mut r4_b], qmax, 4);
                            for r in 0..rows {
                                assert!(
                                    (ref_a[r] - r4_a[r]).abs() < 1e-4 && (ref_b[r] - r4_b[r]).abs() < 1e-4,
                                    "r4_interleaved multi matvec mismatch K={k_bits} rows={rows} qmax={qmax} r={r}"
                                );
                            }
                            // Unaligned row sub-slice [5..rows-2] via both prequant and with_lut workers
                            let mut x_work = Vec::new();
                            let mut x_t0 = Vec::new();
                            let mut x_t1 = Vec::new();
                            let mut x_sc = Vec::new();
                            let use_xside = quantize_grouped_activation_into(&la_r4, &x_f32, qmax, &mut x_work, &mut x_t0, &mut x_t1, &mut x_sc);
                            let padded_cols = la_r4.mat.num_blocks * 256;
                            let xt0_s = &x_t0[..padded_cols];
                            let xt1_s = if use_xside { &x_t1[..padded_cols] } else { xt0_s };
                            let xsc_s = &x_sc[..ng];
                            let r0 = 5usize;
                            let r1 = rows - 2;
                            let mut sub_r4 = vec![0.0f32; r1 - r0];
                            matvec_htwist_dot_grouped_rows_prequant(&la_r4, xt0_s, xt1_s, xsc_s, use_xside, &mut sub_r4, r0, r1);
                            for r in r0..r1 {
                                assert!(
                                    (sub_r4[r - r0] - ref_out[r]).abs() < 1e-4,
                                    "r4_interleaved unaligned prequant mismatch K={k_bits} rows={rows} qmax={qmax} r={r}: {} vs {}",
                                    sub_r4[r - r0],
                                    ref_out[r]
                                );
                            }
                            let mut x_lut = Vec::new();
                            build_x_tw_lut_into(xt0_s, xt1_s, padded_cols, use_xside, &mut x_lut);
                            let mut sub_lut = vec![0.0f32; r1 - r0];
                            matvec_htwist_dot_grouped_rows_with_lut(&la_r4, xt0_s, xt1_s, &x_lut, xsc_s, use_xside, &mut sub_lut, r0, r1);
                            for r in r0..r1 {
                                assert!(
                                    (sub_lut[r - r0] - ref_out[r]).abs() < 1e-4,
                                    "r4_interleaved unaligned with_lut mismatch K={k_bits} rows={rows} qmax={qmax} r={r}: {} vs {}",
                                    sub_lut[r - r0],
                                    ref_out[r]
                                );
                            }
                            // Batched prefill matmat (B=5 exercises INT8 NEON matmat8 even on macOS)
                            let xs: Vec<Vec<f32>> = (0..5)
                                .map(|t| (0..cols).map(|i| (((i * 19 + t * 31 + 5) % 83) as f32 - 41.0) * 0.02).collect())
                                .collect();
                            let x_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                            let mut ref_mm = vec![vec![0.0f32; rows]; 5];
                            let mut r4_mm = vec![vec![0.0f32; rows]; 5];
                            {
                                let mut mr: Vec<&mut [f32]> = ref_mm.iter_mut().map(|v| v.as_mut_slice()).collect();
                                let mut m4: Vec<&mut [f32]> = r4_mm.iter_mut().map(|v| v.as_mut_slice()).collect();
                                matmat_htwist_dot_grouped_par(&la, &x_refs, &mut mr, qmax, 4);
                                matmat_htwist_dot_grouped_par(&la_r4, &x_refs, &mut m4, qmax, 4);
                            }
                            for t in 0..5 {
                                for r in 0..rows {
                                    assert!(
                                        (ref_mm[t][r] - r4_mm[t][r]).abs() < 1e-4,
                                        "r4_interleaved matmat mismatch K={k_bits} rows={rows} qmax={qmax} t={t} r={r}"
                                    );
                                }
                            }
                        }
                        let (rm_d, rm_s) = la_r4.to_row_major_buffers();
                        assert_eq!(rm_d, la.mat.data);
                        assert_eq!(rm_s, la.group_scales);
                    }

                    for &qmax in &[63i32, 127i32] {
                        let x_f32: Vec<f32> = (0..cols).map(|i| (((i * 23 + 7) % 89) as f32 - 44.0) * 0.025).collect();
                        let mut x_work = Vec::new();
                        let mut x_t0 = Vec::new();
                        let mut x_t1 = Vec::new();
                        let mut x_sc = Vec::new();
                        let use_xside = quantize_grouped_activation_into(&la, &x_f32, qmax, &mut x_work, &mut x_t0, &mut x_t1, &mut x_sc);
                        let padded_cols = la.mat.num_blocks * 256;
                        let xt0_s = &x_t0[..padded_cols];
                        let xt1_s = if use_xside { &x_t1[..padded_cols] } else { xt0_s };
                        let xsc_s = &x_sc[..ng];

                        // Test arbitrary odd sub-slice [5..rows-2]
                        let r0 = 5usize;
                        let r1 = rows - 2;
                        let mut sub_out = vec![0.0f32; r1 - r0];
                        matvec_htwist_dot_grouped_rows_prequant(&la, xt0_s, xt1_s, xsc_s, use_xside, &mut sub_out, r0, r1);
                        let mut full_out = vec![0.0f32; rows];
                        matvec_htwist_dot_grouped_par(&la, &x_f32, &mut full_out, qmax, 4);
                        for r in r0..r1 {
                            assert!(
                                (sub_out[r - r0] - full_out[r]).abs() < 1e-4,
                                "prequant rows mismatch K={k_bits} grp={grp_ch} rows={rows} qmax={qmax} r={r}: {} vs {}",
                                sub_out[r - r0],
                                full_out[r]
                            );
                        }
                    }

                    // Test matmat_htwist_dot_grouped_multi_par across BOTH B=7 (exercises INT8 matmat8/matmat16 even on macOS!)
                    // and B=17 (exercises 16+1 / 8+8+1 chunking and Apple AMX on macOS)!
                    for &batch in &[7usize, 17usize] {
                        let xs: Vec<Vec<f32>> = (0..batch)
                            .map(|t| (0..cols).map(|i| (((i * 19 + t * 31 + 5) % 83) as f32 - 41.0) * 0.02).collect())
                            .collect();
                        let x_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                        let mut oa = vec![vec![0.0f32; rows]; batch];
                        let mut ob = vec![vec![0.0f32; rows]; batch];
                        {
                            let mut ma: Vec<&mut [f32]> = oa.iter_mut().map(|v| v.as_mut_slice()).collect();
                            let mut mb: Vec<&mut [f32]> = ob.iter_mut().map(|v| v.as_mut_slice()).collect();
                            matmat_htwist_dot_grouped_multi_par(&[&la, &lb], &x_refs, &mut [&mut ma, &mut mb], 127, 4);
                        }
                        let uses_fp32_gemm = crate::amx::batched_gemm_available() && batch >= 8;
                        let tol = if uses_fp32_gemm { 5e-2 } else { 1e-4 };
                        let mut ref_a = vec![0.0f32; rows];
                        let mut ref_b = vec![0.0f32; rows];
                        let check_ts: &[usize] = if batch == 7 { &[0, 3, 6] } else { &[0, 7, 8, 15, 16] };
                        for &t in check_ts {
                            matvec_htwist_dot_grouped_par(&la, &xs[t], &mut ref_a, 127, 1);
                            matvec_htwist_dot_grouped_par(&lb, &xs[t], &mut ref_b, 127, 1);
                            for r in 0..rows {
                                assert!(
                                    (oa[t][r] - ref_a[r]).abs() < tol,
                                    "multi_matmat A mismatch batch={batch} K={k_bits} grp={grp_ch} rows={rows} t={t} r={r}: {} vs {}",
                                    oa[t][r],
                                    ref_a[r]
                                );
                                assert!(
                                    (ob[t][r] - ref_b[r]).abs() < tol,
                                    "multi_matmat B mismatch batch={batch} K={k_bits} grp={grp_ch} rows={rows} t={t} r={r}: {} vs {}",
                                    ob[t][r],
                                    ref_b[r]
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bit_exact_htwist_avx512_all_modes_and_grouped() {
        if !has_avx512_htwist() {
            return;
        }
        use twindragon_core::{generate_rht_signs, matvec_htwist_ref, HTwistSymbol};
        let shapes = [(17usize, 13usize), (32, 64), (64, 65), (65, 131), (129, 64)];
        let widths = [31i32, 127, 2047, 8191, 32767];

        for k_bits in [2u8, 3u8, 4u8] {
            let max_odd = (1i32 << k_bits) - 1;
            let levels = 1u64 << k_bits;
            for &(rows, chunks) in &shapes {
                let mut state = (k_bits as u64) * 20011 + (rows as u64) * 131 + chunks as u64;
                let mut syms = Vec::with_capacity(rows * chunks);
                for _ in 0..(rows * chunks) {
                    let mut q = [0i32; 4];
                    for i in 0..4 {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let u = ((state >> 32) % levels) as i32;
                        q[i] = 2 * u - max_odd;
                    }
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let tw = ((state >> 40) & 1) as u8;
                    syms.push(HTwistSymbol::from_odd_coords(q, tw, k_bits));
                }

                let mat = HTwistBlockedMatrix::from_symbols(&syms, rows, chunks, k_bits);
                for &max_x in &widths {
                    let x = make_random_x(chunks, max_x, max_x as u64 * 71 + k_bits as u64);
                    let mut ref_out = vec![0i64; rows];
                    matvec_htwist_ref(&syms, rows, chunks, &x, &mut ref_out);

                    let mut out = vec![0i64; rows];
                    matvec_htwist_avx512(&mat, &x, &mut out);
                    assert_eq!(out, ref_out, "avx512 1T K={k_bits} {rows}x{chunks} max_x={max_x}");

                    matvec_htwist_avx512_par(&mat, &x, &mut out, 4);
                    assert_eq!(out, ref_out, "avx512 4T K={k_bits} {rows}x{chunks} max_x={max_x}");
                }
            }
        }

        for &rows in &[37usize, 64, 97] {
            let chunks = 64usize;
            let group_chunks = 32usize;
            let num_groups = chunks / group_chunks;
            let x_f32: Vec<f32> = (0..chunks * 4)
                .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.03)
                .collect();
            let scales: Vec<f64> = (0..rows * num_groups)
                .map(|i| 0.005 + ((i % 13) as f64) * 0.001)
                .collect();
            let signs = generate_rht_signs(chunks * 4, 0x5120_CAFE);
            for k_bits in [2u8, 3u8, 4u8] {
                let max_odd = (1i32 << k_bits) - 1;
                let levels = 1u64 << k_bits;
                let mut state = 77773u64 + k_bits as u64 + rows as u64;
                let mut syms = Vec::with_capacity(rows * chunks);
                for _ in 0..(rows * chunks) {
                    let mut q = [0i32; 4];
                    for i in 0..4 {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let u = ((state >> 32) % levels) as i32;
                        q[i] = 2 * u - max_odd;
                    }
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    syms.push(HTwistSymbol::from_odd_coords(q, ((state >> 40) & 1) as u8, k_bits));
                }
                let layer = HTwistGroupedMatrix::from_parts(
                    &syms,
                    rows,
                    chunks,
                    k_bits,
                    group_chunks,
                    &scales,
                    Some(signs.clone()),
                    64,
                );
                for &qmax in &[31i32, 127, 1023] {
                    let mut out_512 = vec![0.0f32; rows];
                    let mut out_scalar = vec![0.0f32; rows];
                    matvec_htwist_grouped_avx512_par(&layer, &x_f32, &mut out_512, qmax, 4);
                    matvec_htwist_grouped_scalar_par(&layer, &x_f32, &mut out_scalar, qmax, 2);
                    for r in 0..rows {
                        assert!(
                            (out_512[r] - out_scalar[r]).abs() < 1e-4,
                            "avx512 grouped K={k_bits} rows={rows} qmax={qmax} r={r}: {} vs {}",
                            out_512[r],
                            out_scalar[r]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bit_exact_polytope_f24_and_f600_dot_and_grouped() {
        use twindragon_core::{F24_LUT, F600_LUT, K_BITS_F24, K_BITS_F600};
        let rows = 33usize;
        let chunks = 128usize; // 512 cols (2 full 256-weight super-blocks!)
        let cols = chunks * 4;
        let x_i32 = make_random_x(chunks, 127, 0xF24_600);
        let x_f32: Vec<f32> = x_i32.iter().map(|&v| v as f32 * 0.015).collect();

        for (k_bits, mod_n) in [(K_BITS_F24, 64usize), (K_BITS_F600, 256usize)] {
            let indices: Vec<u8> = (0..rows * chunks)
                .map(|i| ((i * 37 + 13) % mod_n) as u8)
                .collect();
            let mat = HTwistDotMatrix::from_polytope_indices(&indices, rows, chunks, k_bits);
            let mut ref_out = vec![0i64; rows];
            for r in 0..rows {
                let mut acc = 0i64;
                for c in 0..chunks {
                    let idx = indices[r * chunks + c] as usize;
                    let w = if k_bits == K_BITS_F24 { F24_LUT[idx] } else { F600_LUT[idx] };
                    for j in 0..4 {
                        acc += (w[j] as i64) * (x_i32[4 * c + j] as i64);
                    }
                }
                ref_out[r] = acc;
            }
            let mut got = vec![0i64; rows];
            matvec_htwist_dot_par(&mat, &x_i32, &mut got, 2);
            assert_eq!(got, ref_out, "polytope dot exact mismatch k_bits={k_bits}");

            // Test BOTH G128 (group_chunks=32) and G32 (group_chunks=8) across decode, multi, batched, and AMX!
            for group_chunks in [32usize, 8usize] {
                let num_groups = chunks / group_chunks;
                let scales: Vec<f64> = (0..rows * num_groups)
                    .map(|i| 0.01 + ((i % 11) as f64) * 0.002)
                    .collect();
                let layer = HTwistGroupedDotMatrix::from_polytope_indices(
                    &indices, rows, chunks, k_bits, group_chunks, &scales, None, 0,
                );
                let mut raw = vec![0.0f32; rows * cols];
                layer.decode_rows_f32_raw(0, rows, &mut raw);
                for r in 0..rows {
                    for c in 0..chunks {
                        let g = c / group_chunks;
                        let sc = scales[r * num_groups + g] as f32;
                        let idx = indices[r * chunks + c] as usize;
                        let w = if k_bits == K_BITS_F24 { F24_LUT[idx] } else { F600_LUT[idx] };
                        for j in 0..4 {
                            let exp = (w[j] as f32) * sc;
                            assert!(
                                (raw[r * cols + 4 * c + j] - exp).abs() < 1e-6,
                                "decode_rows_f32 mismatch k={k_bits} gc={group_chunks} r={r} c={c}"
                            );
                        }
                    }
                }
                // Reference FP32 matvec from exact decoded weights + quantized x (A7 and A8)
                for qmax in [63i32, 127i32] {
                    let mut y1 = vec![0.0f32; rows];
                    let mut y2 = vec![0.0f32; rows];
                    let mut y2_b = vec![0.0f32; rows];
                    matvec_htwist_dot_grouped_par(&layer, &x_f32, &mut y1, qmax, 2);
                    matvec_htwist_dot_grouped_multi_par(&[&layer, &layer], &x_f32, &mut [&mut y2, &mut y2_b], qmax, 2);
                    for r in 0..rows {
                        assert!((y1[r] - y2[r]).abs() < 1e-4, "multi mismatch k={k_bits} gc={group_chunks} qmax={qmax}");
                    }
                    // Batched matmat (batch=5) uses A8 (qmax=127) on NEON; verify bit-exact match at qmax=127!
                    if qmax == 127 {
                        let xb: Vec<&[f32]> = vec![&x_f32; 5];
                        let mut ob_vecs: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 5];
                        let mut ob_refs: Vec<&mut [f32]> = ob_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
                        matmat_htwist_dot_grouped_par(&layer, &xb, &mut ob_refs, qmax, 2);
                        for t in 0..5 {
                            for r in 0..rows {
                                assert!(
                                    (ob_vecs[t][r] - y1[r]).abs() < 1e-4,
                                    "batched matmat mismatch k={k_bits} gc={group_chunks} qmax={qmax} t={t} r={r}"
                                );
                            }
                        }
                    }
                }
                // AMX FP32 batched prefill vs exact FP32 dot product
                let xb12: Vec<&[f32]> = vec![&x_f32; 12];
                let mut oa_vecs: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 12];
                let mut oa_refs: Vec<&mut [f32]> = oa_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_multi_amx_par(&[&layer], &xb12, &mut [&mut oa_refs], 2);
                for r in 0..rows {
                    let mut exp = 0.0f64;
                    for j in 0..cols {
                        exp += (raw[r * cols + j] as f64) * (x_f32[j] as f64);
                    }
                    assert!(
                        (oa_vecs[0][r] as f64 - exp).abs() < 1e-2,
                        "AMX prefill mismatch k={k_bits} gc={group_chunks} r={r}: got={} exp={}",
                        oa_vecs[0][r], exp
                    );
                }
            }
        }
    }

    #[test]
    fn verify_prefill_multi_thread_parity_across_thread_counts() {
        // Exercises multi-tile Barrier 1 (35 tokens = 2 full 16-token tiles + 3-token partial tile)
        // and Barrier 2 row alignment across thread counts 1, 2, 4, 32, and simulated 96-core requests.
        let rows_a = 192usize;
        let rows_b = 144usize;
        let chunks = 128usize; // 512 cols (2 super-blocks)
        let cols = chunks * 4;
        let grp_ch = 32usize; // G128
        let ng = chunks / grp_ch;
        let batch = 35usize;

        let make_layer = |rows: usize, k_bits: u8, seed: usize| -> HTwistGroupedDotMatrix {
            let max_odd = (1i32 << k_bits) - 1;
            let syms: Vec<twindragon_core::HTwistSymbol> = (0..rows * chunks)
                .map(|idx| {
                    let twist = ((idx * 17 + seed) & 1) as u8;
                    let mut c = [0i32; 4];
                    for j in 0..4 {
                        let raw = (((idx * 31 + j * 13 + seed * 7) % (1usize << k_bits)) as i32) * 2
                            - max_odd;
                        c[j] = raw;
                    }
                    twindragon_core::HTwistSymbol::from_odd_coords(c, twist, k_bits)
                })
                .collect();
            let scales: Vec<f64> = (0..rows * ng)
                .map(|i| 0.004 + (((i * 19 + seed) % 23) as f64) * 0.0005)
                .collect();
            HTwistGroupedDotMatrix::from_parts(&syms, rows, chunks, k_bits, grp_ch, &scales, None, 0)
        };

        let xs: Vec<Vec<f32>> = (0..batch)
            .map(|t| {
                (0..cols)
                    .map(|i| (((i * 23 + t * 37 + 11) % 89) as f32 - 44.0) * 0.025)
                    .collect()
            })
            .collect();
        let x_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();

        for k_bits in [2u8, 3u8] {
            let la = make_layer(rows_a, k_bits, 3);
            let lb = make_layer(rows_b, k_bits, 11);

            let mut ref_int8_a = vec![vec![0.0f32; rows_a]; batch];
            let mut ref_int8_b = vec![vec![0.0f32; rows_b]; batch];
            {
                let mut ma: Vec<&mut [f32]> = ref_int8_a.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut mb: Vec<&mut [f32]> = ref_int8_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_multi_par(&[&la, &lb], &x_refs, &mut [&mut ma, &mut mb], 127, 1);
            }

            let mut ref_amx_a = vec![vec![0.0f32; rows_a]; batch];
            let mut ref_amx_b = vec![vec![0.0f32; rows_b]; batch];
            {
                let mut ma: Vec<&mut [f32]> = ref_amx_a.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut mb: Vec<&mut [f32]> = ref_amx_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_multi_amx_par(&[&la, &lb], &x_refs, &mut [&mut ma, &mut mb], 1);
            }

            for &threads in &[2usize, 4, 32, 96] {
                let mut par_int8_a = vec![vec![0.0f32; rows_a]; batch];
                let mut par_int8_b = vec![vec![0.0f32; rows_b]; batch];
                {
                    let mut ma: Vec<&mut [f32]> = par_int8_a.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut mb: Vec<&mut [f32]> = par_int8_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                    matmat_htwist_dot_grouped_multi_par(&[&la, &lb], &x_refs, &mut [&mut ma, &mut mb], 127, threads);
                }
                for t in 0..batch {
                    for r in 0..rows_a {
                        assert!(
                            (par_int8_a[t][r] - ref_int8_a[t][r]).abs() < 1e-4,
                            "int8 multi_par A mismatch k={k_bits} threads={threads} t={t} r={r}: {} vs {}",
                            par_int8_a[t][r],
                            ref_int8_a[t][r]
                        );
                    }
                    for r in 0..rows_b {
                        assert!(
                            (par_int8_b[t][r] - ref_int8_b[t][r]).abs() < 1e-4,
                            "int8 multi_par B mismatch k={k_bits} threads={threads} t={t} r={r}: {} vs {}",
                            par_int8_b[t][r],
                            ref_int8_b[t][r]
                        );
                    }
                }

                let mut par_amx_a = vec![vec![0.0f32; rows_a]; batch];
                let mut par_amx_b = vec![vec![0.0f32; rows_b]; batch];
                {
                    let mut ma: Vec<&mut [f32]> = par_amx_a.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut mb: Vec<&mut [f32]> = par_amx_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                    matmat_htwist_dot_grouped_multi_amx_par(&[&la, &lb], &x_refs, &mut [&mut ma, &mut mb], threads);
                }
                for t in 0..batch {
                    for r in 0..rows_a {
                        assert!(
                            (par_amx_a[t][r] - ref_amx_a[t][r]).abs() < 1e-4,
                            "amx multi_par A mismatch k={k_bits} threads={threads} t={t} r={r}: {} vs {}",
                            par_amx_a[t][r],
                            ref_amx_a[t][r]
                        );
                    }
                    for r in 0..rows_b {
                        assert!(
                            (par_amx_b[t][r] - ref_amx_b[t][r]).abs() < 1e-4,
                            "amx multi_par B mismatch k={k_bits} threads={threads} t={t} r={r}: {} vs {}",
                            par_amx_b[t][r],
                            ref_amx_b[t][r]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn verify_g64_zero_pad_704_and_2112_exact() {
        for &(cols, expected_ng) in &[(704usize, 11usize), (2112usize, 33usize)] {
            let rows = 16usize;
            let chunks = cols / 4;
            let group_chunks = 16usize; // G64: 16 chunks * 4 = 64 weights/group
            let group_elems = group_chunks * 4;
            assert_eq!(cols / group_elems, expected_ng);

            let rht_signs: Vec<i8> = (0..cols)
                .map(|i| if ((i * 7 + 3) & 1) == 0 { 1 } else { -1 })
                .collect();

            let x_f32: Vec<f32> = (0..cols)
                .map(|i| (((i * 29 + 13) % 97) as f32 - 48.0) * 0.02)
                .collect();

            for &k_bits in &[2u8, 3u8, 4u8, 5u8] {
                let max_odd = (1i32 << k_bits) - 1;
                let syms: Vec<twindragon_core::HTwistSymbol> = (0..rows * chunks)
                    .map(|idx| {
                        let twist = ((idx * 19 + k_bits as usize) & 1) as u8;
                        let mut c = [0i32; 4];
                        for j in 0..4 {
                            c[j] = (((idx * 31 + j * 11 + k_bits as usize * 5) % (1usize << k_bits)) as i32) * 2
                                - max_odd;
                        }
                        twindragon_core::HTwistSymbol::from_odd_coords(c, twist, k_bits)
                    })
                    .collect();
                let scales: Vec<f64> = (0..rows * expected_ng)
                    .map(|i| 0.005 + ((i * 13) % 17) as f64 * 0.0005)
                    .collect();

                for &with_rht in &[false, true] {
                    let layer = HTwistGroupedDotMatrix::from_parts(
                        &syms,
                        rows,
                        chunks,
                        k_bits,
                        group_chunks,
                        &scales,
                        if with_rht { Some(rht_signs.clone()) } else { None },
                        if with_rht { 64 } else { 0 },
                    );
                    // Zero-padding invariant: chunks & num_groups stay exact (704 -> 176 chunks / 11 groups, never 768!)
                    assert_eq!(layer.mat.chunks * 4, cols);
                    assert_eq!(layer.group_chunks, 16);
                    assert_eq!(layer.num_groups, expected_ng);

                    // Exact reference by decoding each row in original space
                    let mut ref_out = vec![0.0f32; rows];
                    let mut w_row = vec![0.0f32; cols];
                    for r in 0..rows {
                        layer.decode_row_f32(r, &mut w_row);
                        let dot: f64 = w_row
                            .iter()
                            .zip(x_f32.iter())
                            .map(|(&w, &x)| (w as f64) * (x as f64))
                            .sum();
                        ref_out[r] = dot as f32;
                    }

                    // Test 1-thread and 4-thread matvec at A8 (qmax=127) and A7 (qmax=63)
                    for &qmax in &[127i32, 63i32] {
                        let mut out_1t = vec![0.0f32; rows];
                        let mut out_4t = vec![0.0f32; rows];
                        matvec_htwist_dot_grouped_par(&layer, &x_f32, &mut out_1t, qmax, 1);
                        matvec_htwist_dot_grouped_par(&layer, &x_f32, &mut out_4t, qmax, 4);

                        // Build exact quantized-activation reference in the packed (RHT) domain
                        let mut x_work = Vec::new();
                        let mut x_t0 = Vec::new();
                        let mut x_t1 = Vec::new();
                        let mut x_sc = Vec::new();
                        quantize_grouped_activation_into(
                            &layer,
                            &x_f32,
                            qmax,
                            &mut x_work,
                            &mut x_t0,
                            &mut x_t1,
                            &mut x_sc,
                        );
                        let mut w_raw = vec![0.0f32; rows * cols];
                        layer.decode_rows_f32_raw(0, rows, &mut w_raw);
                        let mut exact_q_ref = vec![0.0f32; rows];
                        for r in 0..rows {
                            let mut acc = 0.0f64;
                            for g in 0..expected_ng {
                                let base = g * group_elems;
                                let xsg = x_sc[g] as f64;
                                for i in 0..group_elems {
                                    acc += (w_raw[r * cols + base + i] as f64)
                                        * (x_t0[base + i] as f64)
                                        * xsg;
                                }
                            }
                            exact_q_ref[r] = acc as f32;
                        }

                        for r in 0..rows {
                            assert!(
                                (out_1t[r] - out_4t[r]).abs() < 1e-5,
                                "G64 1t vs 4t mismatch cols={cols} k={k_bits} rht={with_rht} qmax={qmax} r={r}: {} vs {}",
                                out_1t[r],
                                out_4t[r]
                            );
                            assert!(
                                (out_1t[r] - exact_q_ref[r]).abs() < 1e-4,
                                "G64 matvec vs exact quantized ref mismatch cols={cols} k={k_bits} rht={with_rht} qmax={qmax} r={r}: got={} exact={}",
                                out_1t[r],
                                exact_q_ref[r]
                            );
                        }
                        let dot_rr: f64 = out_1t.iter().zip(ref_out.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                        let n1: f64 = out_1t.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
                        let n2: f64 = ref_out.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
                        let cos = dot_rr / (n1 * n2).max(1e-12);
                        let min_cos = if qmax == 127 { 0.998 } else { 0.99 };
                        assert!(
                            cos > min_cos,
                            "G64 cosine vs unquantized ref too low cols={cols} k={k_bits} rht={with_rht} qmax={qmax}: cos={cos}"
                        );
                    }

                    // Test batched matmat with 2 tokens
                    let mut out_b0 = vec![0.0f32; rows];
                    let mut out_b1 = vec![0.0f32; rows];
                    let mut out_single = vec![0.0f32; rows];
                    matvec_htwist_dot_grouped_par(&layer, &x_f32, &mut out_single, 127, 2);
                    matmat_htwist_dot_grouped_par(
                        &layer,
                        &[&x_f32, &x_f32],
                        &mut [&mut out_b0, &mut out_b1],
                        127,
                        2,
                    );
                    for r in 0..rows {
                        assert!((out_b0[r] - out_single[r]).abs() < 1e-4);
                        assert!((out_b1[r] - out_single[r]).abs() < 1e-4);
                    }

                    // Test deterministic pow2_i64 matvec (bit-exact across 1t and 4t)
                    let mut pow2_layer = layer.clone();
                    pow2_layer.snap_scales_pow2();
                    let mut p1 = vec![0.0f32; rows];
                    let mut p4 = vec![0.0f32; rows];
                    matvec_htwist_dot_grouped_pow2_i64_par(&pow2_layer, &x_f32, &mut p1, 127, 1);
                    matvec_htwist_dot_grouped_pow2_i64_par(&pow2_layer, &x_f32, &mut p4, 127, 4);
                    assert_eq!(p1, p4, "G64 pow2_i64 must be bit-identical across thread counts");
                }
            }
        }
    }
}

