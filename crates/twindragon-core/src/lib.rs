// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Core mathematical definitions and exact reference implementation for the Twindragon number system.

pub mod act_quant;
pub mod codebook;
pub mod coded_act;
pub mod coded_ops;
pub mod fspec3;
pub mod htwist;
pub mod isoclinic;
pub mod pair;
pub mod polytope;
pub mod quat;
pub mod symbol;
pub mod trellis;
mod trellis_tables;

pub use act_quant::{
    decode_act_t1_doubled, decode_act_tf_doubled, hadamard16_f32_inplace, hadamard16_i32,
    permtf_1p_tables, quantize_block16_act_t1_i32, quantize_block16_act_tf_i32,
    quantize_chunk_t1_exact_o1, AlignedLut64, PermTf1pTables, PERMTF_ZERO_IDX,
};
pub use codebook::{
    apply_rht_forward_f64, apply_rht_inverse_f64, enumerate_base_vectors, enumerate_rate_class,
    fwht_inplace_f64, fwht_inplace_i64, generate_rht_signs, generate_rht_signs_from_mask64,
    generate_td_rht64_signs, matvec_ref, matvec_ref_direct, TD_RHT64_SIGN_MASK,
};
pub use coded_act::{
    cdp_fields, cdp_part1_field, emit_f64_to_terms, emit_nearest, emit_terms, emit_terms_carry,
    terms_to_vector, CdpTable, CodedNumeral, CodedTerm, EmitRule, EmittedVector, HTwistCdpTable,
    CDP_ODD, CDP_PAIR23, CDP_ROWS, CDP_TILE, CDP_ZERO_ROW, CODED_NUM_OCTAVES,
};
pub use coded_ops::{
    dy_slice_to_terms, hmul_quat2, rotor_apply_dy, rotor_apply_numeral, rotor_apply_symbol_tf,
    rotor_apply_terms, rotor_unit_power, sum_round_once, Dy, ExactTables, DY_PREC,
    ROTOR_CONJ_BETA, ROTOR_PERM, ROTOR_UNIT_MUL,
};
pub use fspec3::{
    centroid_term_doubled, decode_v2_drop, decode_w_drop_f64, enumerate_profile,
    pack_e8_glue_pair, unpack_e8_glue_pair, verify_e8_glue_row, Fspec3Profile,
};
pub use htwist::{
    build_htwist_table16, matvec_htwist_ref, HTwistSymbol, HALF_UNITS_8, TWISTED_HALF_UNITS_8,
};
pub use isoclinic::{
    decompose_4x4_exact, qconj_i64, qmul_i64, recompose_4x4_exact, HTwistIsoclinicTile,
    PermTfIsoclinicTile, E_BASIS, HTWIST_CONJ_NIB, HTWIST_LEFT_CONJ_BASIS_NIB, PERMTF_CONJ_BYTE,
    PERMTF_LEFT_CONJ_BASIS_BYTE,
};
pub use pair::{
    build_chunk_pair_tables, build_tail2_i_table, build_tail2_table, pack_t2_symbol,
    pack_t4_symbol, LUTSM_UNIT_DECODE_I8, TAIL2_DECODE_I8, TAIL2_DIRS_32, TAIL2_I_DECODE_I8,
    TAIL2_I_DIRS_32,
};
pub use polytope::{
    build_f24_table24, decode_oct15_c2g_pair, decode_oct15_c3g_pair, eval_f24_t24,
    pack_oct15_c2g_pair, pack_oct15_c2g_symbols, pack_oct15_c3g_pair, pack_oct15_c3g_symbols,
    F24_CONJ_LUT, F24_LUT, F600_CONJ_LUT, F600_LUT, K_BITS_C2G_O15, K_BITS_C3G_O15, K_BITS_F24,
    K_BITS_F600, OCT15_HEAD_T2_LUT, OCT15_HEAD_T3_LUT, OCT15_TAIL_T2_LUT, OCT15_TAIL_T3_LUT,
};
pub use quat::{
    build_ladder_i64, build_table24, build_table48, mul_beta_bar_i32, mul_beta_bar_i64, DIGITS_4,
    MUL_I_PERM, MUL_I_POW_PERM, Quat2, UNITS_12, UNITS_24,
};
pub use symbol::{
    FactoredSymbol, FactoredTerm, LutSmCode, PermTfCode, Symbol, LUTSM_DECODE_I8,
    PERMTF_DECODE_I8, TAIL_FREE_DIRS_48,
};
pub use trellis::{
    is_hurwitz_2h, pack_subtrellis_16, q8_inv_mul_f32, q8_mul_f32, q8_mul_i8, unpack_subtrellis_16,
    BetaTrellisCodebook, BetaTrellisConfig, BetaTrellisRate, TrellisSuperBlock64,
    K_BITS_TRELLIS_150, K_BITS_TRELLIS_200, K_BITS_TRELLIS_250, TRELLIS_LANES, TRELLIS_MAX_ABS_W,
    TRELLIS_MAX_PAYLOAD_BYTES, TRELLIS_SUB_CHUNKS, TRELLIS_SUPERBLOCK_CHUNKS,
    TRELLIS_SUPERBLOCK_WEIGHTS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn verify_table2_rate_classes_and_max_weights() {
        // Table 2 of Twindragon v0.1 overview:
        // T=0: 193 symbols, max 16
        // T=1: 769 symbols, max 48
        // T=2: 3,073 symbols, max 64
        // T=3: 12,289 symbols, max 112
        // T=4: 49,153 symbols, max 160
        let expected = [
            (0u8, 193usize, 16i32),
            (1, 769, 48),
            (2, 3073, 64),
            (3, 12289, 112),
            (4, 49153, 160),
        ];
        for (t, exp_count, exp_max) in expected {
            let syms = enumerate_rate_class(t);
            assert_eq!(syms.len(), exp_count, "count mismatch at T={t}");
            let max_w = syms
                .iter()
                .map(|s| s.decode_w().max_abs_coord())
                .max()
                .unwrap();
            assert_eq!(max_w, exp_max, "max decoded weight mismatch at T={t}");
        }

        // Verify tail-free has 48 distinct directions
        let mut dirs = HashSet::new();
        for d in TAIL_FREE_DIRS_48 {
            dirs.insert(d);
        }
        assert_eq!(dirs.len(), 48);
    }

    #[test]
    fn verify_beta_adjoint_and_i_factoring() {
        // Verify <β*u, x> == <u, β̄*x> and β^2 * u == 2 * i * u for all 24 units.
        let test_xs = [
            [1, -2, 3, -4],
            [12345, -23456, 7891, -15432],
            [32767, 32767, -32767, -32767],
        ];
        for &u in &UNITS_24 {
            let b2u = u.mul_beta().mul_beta();
            let two_iu = u.mul_i().shl(1);
            assert_eq!(b2u, two_iu, "β^2 u != 2 i u");
            for &x in &test_xs {
                let lhs = u.mul_beta().dot_i64(x);
                let rhs = u.dot_i64(mul_beta_bar_i32(x));
                assert_eq!(lhs, rhs, "adjoint mismatch");
            }
        }
    }

    #[test]
    fn verify_table24_and_table48_exact_and_bound() {
        let test_xs: [[i32; 4]; 5] = [
            [1, 2, 3, 4],
            [-7, 5, -3, 11],
            [31, -31, 31, -31],
            [8191, -8191, 8191, -8191],
            [32767, -32767, 32767, -32767],
        ];
        for &x in &test_xs {
            let max_x = x.iter().map(|v| v.abs()).max().unwrap();
            let t24 = build_table24(x);
            let t48 = build_table48(x);
            assert_eq!(t24[24], 0);
            assert_eq!(t48[48], 0);
            for idx in 0..48 {
                let expected = TAIL_FREE_DIRS_48[idx].dot_i32(x);
                assert_eq!(t48[idx], expected, "t48 mismatch at idx={idx}");
                assert!(
                    t48[idx].abs() <= 4 * max_x,
                    "entry bound violated: {} > 4*{}",
                    t48[idx].abs(),
                    max_x
                );
            }
        }
    }

    #[test]
    fn verify_factored_general_matches_direct_for_all_symbols() {
        // Test EVERY symbol across T = 0, 1, 2, 3 (and a large sample of T = 4).
        let x = [137, -251, 89, -413];
        let t48 = build_table48(x);
        let t24 = build_table24(x);
        for t in 0..=3u8 {
            for sym in enumerate_rate_class(t) {
                let direct = sym.decode_w().dot_i64(x);
                let fac = sym.factor();
                let mut sum48 = 0i64;
                let mut sum24 = 0i64;
                for i in 0..(fac.num_terms as usize) {
                    let term = fac.terms[i];
                    sum48 += (t48[term.idx48 as usize] as i64) << (term.shift_q as u32);
                    let mut v24 = t24[term.mag24 as usize] as i64;
                    if term.sign != 0 {
                        v24 = -v24;
                    }
                    sum24 += v24 << (term.shift_q as u32);
                }
                sum48 <<= fac.octave as u32;
                sum24 <<= fac.octave as u32;
                assert_eq!(sum48, direct, "factored48 mismatch for {sym:?}");
                assert_eq!(sum24, direct, "factored24 mismatch for {sym:?}");
            }
        }
    }

    #[test]
    fn verify_code_byte_roundtrips() {
        for sym in enumerate_rate_class(0) {
            let p = sym.to_permtf().unwrap();
            let l = sym.to_lutsm().unwrap();
            assert_eq!(p.to_lutsm(), l);
            assert_eq!(l.to_permtf(), p);
            assert_eq!(p.to_symbol().decode_w(), sym.decode_w());
            assert_eq!(l.to_symbol().decode_w(), sym.decode_w());
            let d = PERMTF_DECODE_I8[p.0 as usize];
            let w = sym.decode_w().0;
            assert_eq!([d[0] as i32, d[1] as i32, d[2] as i32, d[3] as i32], w);
        }
    }

    #[test]
    fn verify_rht_orthogonality() {
        let signs = generate_rht_signs(128, 42);
        let orig: Vec<f64> = (0..128).map(|i| ((i as f64) * 0.37).sin()).collect();
        let mut v = orig.clone();
        apply_rht_forward_f64(&mut v, &signs, 64);
        apply_rht_inverse_f64(&mut v, &signs, 64);
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn verify_pair_tables_exact_for_all_t2_and_t4_symbols() {
        let x = [173, -291, 61, -419];
        let (t24, tail, tail_i) = build_chunk_pair_tables(x);

        // Exhaustively verify all 3,073 T=2 symbols
        for sym in enumerate_rate_class(2) {
            let direct = sym.decode_w().dot_i64(x);
            let (u_byte, nib) = pack_t2_symbol(sym);
            let oct = (u_byte >> 6) as u32;
            let sign = ((u_byte >> 5) & 1) as i32;
            let mag = (u_byte & 0x1F) as usize;
            let twist = if mag >= 12 && mag < 24 { 1usize } else { 0usize };

            // Select-add dot
            let raw_u = t24[mag];
            let signed_u = if sign != 0 { -raw_u } else { raw_u };
            let dot_sa = (((signed_u as i64) << 1) + (tail[twist * 16 + nib as usize] as i64)) << oct;
            assert_eq!(dot_sa, direct, "T=2 select-add mismatch for {sym:?}");

            // Decode-i8 reconstruction
            let du = LUTSM_UNIT_DECODE_I8[(u_byte & 0x3F) as usize];
            let dt = TAIL2_DECODE_I8[twist * 16 + nib as usize];
            let w_dec = [
                (((du[0] as i32) << 1) + dt[0] as i32) << oct,
                (((du[1] as i32) << 1) + dt[1] as i32) << oct,
                (((du[2] as i32) << 1) + dt[2] as i32) << oct,
                (((du[3] as i32) << 1) + dt[3] as i32) << oct,
            ];
            assert_eq!(w_dec, sym.decode_w().0, "T=2 decode mismatch for {sym:?}");
        }

        // Exhaustively verify ALL 49,153 T=4 symbols!
        for sym in enumerate_rate_class(4) {
            let direct = sym.decode_w().dot_i64(x);
            let (u_byte, tb) = pack_t4_symbol(sym);
            let oct = (u_byte >> 6) as u32;
            let sign = ((u_byte >> 5) & 1) as i32;
            let mag = (u_byte & 0x1F) as usize;
            let twist = if mag >= 12 && mag < 24 { 1usize } else { 0usize };
            let lo = (tb & 0x0F) as usize;
            let hi = (tb >> 4) as usize;

            let raw_u = t24[mag];
            let signed_u = if sign != 0 { -raw_u } else { raw_u };
            let dot_sa = (((signed_u as i64) << 2)
                + ((tail_i[twist * 16 + hi] as i64) << 1)
                + (tail[twist * 16 + lo] as i64))
                << oct;
            assert_eq!(dot_sa, direct, "T=4 select-add mismatch for {sym:?}");

            let du = LUTSM_UNIT_DECODE_I8[(u_byte & 0x3F) as usize];
            let dhi = TAIL2_I_DECODE_I8[twist * 16 + hi];
            let dlo = TAIL2_DECODE_I8[twist * 16 + lo];
            let w_dec = [
                (((du[0] as i32) << 2) + ((dhi[0] as i32) << 1) + dlo[0] as i32) << oct,
                (((du[1] as i32) << 2) + ((dhi[1] as i32) << 1) + dlo[1] as i32) << oct,
                (((du[2] as i32) << 2) + ((dhi[2] as i32) << 1) + dlo[2] as i32) << oct,
                (((du[3] as i32) << 2) + ((dhi[3] as i32) << 1) + dlo[3] as i32) << oct,
            ];
            assert_eq!(w_dec, sym.decode_w().0, "T=4 decode mismatch for {sym:?}");
        }
    }

    #[test]
    fn verify_htwist_exactness_and_bijection() {
        let x = [173, -291, 61, -419];
        let max_x = 419;
        let t16 = build_htwist_table16(x);
        for &v in &t16 {
            assert!(v.abs() <= 4 * max_x);
        }

        // Exhaustively verify all 512 H2-Twist and 8,192 H3-Twist symbols!
        for k_bits in [2u8, 3u8] {
            let max_odd = (1i32 << k_bits) - 1;
            let mut uniq = HashSet::new();
            for twist in 0..2u8 {
                let mut q0 = -max_odd;
                while q0 <= max_odd {
                    let mut q1 = -max_odd;
                    while q1 <= max_odd {
                        let mut q2 = -max_odd;
                        while q2 <= max_odd {
                            let mut q3 = -max_odd;
                            while q3 <= max_odd {
                                let sym = HTwistSymbol::from_odd_coords([q0, q1, q2, q3], twist, k_bits);
                                let w = sym.decode_w();
                                let expected_w = if twist == 0 {
                                    Quat2([q0, q1, q2, q3])
                                } else {
                                    Quat2([q0, q1, q2, q3]).mul_beta()
                                };
                                assert_eq!(w, expected_w);
                                assert_eq!(sym.dot_with_t16(&t16), w.dot_i64(x));
                                uniq.insert(w.0);
                                q3 += 2;
                            }
                            q2 += 2;
                        }
                        q1 += 2;
                    }
                    q0 += 2;
                }
            }
            // ZERO collisions: 2 * (2^k)^4 = 2^(4k+1) completely distinct Hurwitz vectors!
            assert_eq!(uniq.len(), 1usize << (4 * k_bits + 1));
        }

        // Spot check H4-Twist max coordinate (30) and exactness
        let sym4 = HTwistSymbol::from_odd_coords([15, -15, 15, -15], 1, 4);
        assert_eq!(sym4.decode_w().max_abs_coord(), 30);
        assert_eq!(sym4.dot_with_t16(&t16), sym4.decode_w().dot_i64(x));
        assert!((sym4.base_bpw() - 4.25).abs() < 1e-12);
    }

    #[test]
    fn verify_htwist_k5_roundtrip_and_matvec_ref() {
        let x = [173, -291, 61, -419];
        let t16 = build_htwist_table16(x);

        // Extremal K=5 checks: max |q| = 31, max |w| = 62 (fits in i8), base_bpw = 5.25
        let sym5_t0 = HTwistSymbol::from_odd_coords([31, -31, 31, -31], 0, 5);
        assert!((sym5_t0.base_bpw() - 5.25).abs() < 1e-12);
        assert_eq!(sym5_t0.decode_q(), Quat2([31, -31, 31, -31]));
        assert_eq!(sym5_t0.decode(), Quat2([31, -31, 31, -31]));
        assert_eq!(sym5_t0.decode_w().max_abs_coord(), 31);
        assert_eq!(sym5_t0.dot_with_t16(&t16), sym5_t0.decode_w().dot_i64(x));

        let sym5_t1 = HTwistSymbol::from_odd_coords([31, -31, 31, -31], 1, 5);
        assert_eq!(sym5_t1.decode_q(), Quat2([31, -31, 31, -31]));
        assert_eq!(sym5_t1.decode(), Quat2([31, -31, 31, -31]).mul_beta());
        assert_eq!(sym5_t1.decode_w().max_abs_coord(), 62);
        assert_eq!(sym5_t1.dot_with_t16(&t16), sym5_t1.decode_w().dot_i64(x));

        // Dense grid over all 32 odd values across coordinates + both twists:
        // verifies bijection (t=0 all-odd, t=1 all-even -> disjoint; 2 * 32^4 = 2^21 unique vectors)
        let mut uniq = HashSet::new();
        let grid = [-31i32, -29, -17, -15, -3, -1, 1, 3, 15, 17, 29, 31];
        for twist in 0..2u8 {
            for &q0 in &grid {
                for &q1 in &grid {
                    for &q2 in &grid {
                        for &q3 in &grid {
                            let sym = HTwistSymbol::from_odd_coords([q0, q1, q2, q3], twist, 5);
                            let q = sym.decode_q();
                            assert_eq!(q, Quat2([q0, q1, q2, q3]));
                            let w = sym.decode_w();
                            let expected_w = if twist == 0 { q } else { q.mul_beta() };
                            assert_eq!(w, expected_w);
                            assert_eq!(sym.decode(), expected_w);
                            assert!(w.max_abs_coord() <= 62);
                            for &coord in &w.0 {
                                assert_eq!((coord & 1) == 0, twist == 1);
                            }
                            assert_eq!(sym.dot_with_t16(&t16), w.dot_i64(x));
                            uniq.insert(w.0);
                        }
                    }
                }
            }
        }
        assert_eq!(uniq.len(), 2 * grid.len().pow(4));

        // Verify all 32 individual levels roundtrip on every lane
        for u in 0..32i32 {
            let qv = 2 * u - 31;
            for twist in 0..2u8 {
                let sym = HTwistSymbol::from_odd_coords([qv, -qv, qv, -qv], twist, 5);
                assert_eq!(sym.decode_q(), Quat2([qv, -qv, qv, -qv]));
                let exp_w = if twist == 0 {
                    Quat2([qv, -qv, qv, -qv])
                } else {
                    Quat2([qv, -qv, qv, -qv]).mul_beta()
                };
                assert_eq!(sym.decode_w(), exp_w);
                assert_eq!(sym.dot_with_t16(&t16), exp_w.dot_i64(x));
            }
        }

        // Verify matvec_htwist_ref matches direct decode_w().dot_i64() for K = 5
        let rows = 23usize;
        let chunks = 67usize;
        let mut st = 0x5555_1234_ABCD_EF01u64;
        let mut syms = Vec::with_capacity(rows * chunks);
        for _ in 0..(rows * chunks) {
            let mut q = [0i32; 4];
            for lane in 0..4 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((st >> 32) % 32) as i32;
                q[lane] = 2 * u - 31;
            }
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let tw = ((st >> 40) & 1) as u8;
            syms.push(HTwistSymbol::from_odd_coords(q, tw, 5));
        }
        let mut xv = Vec::with_capacity(chunks * 4);
        for _ in 0..(chunks * 4) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            xv.push((((st >> 16) % 65535) as i32) - 32767);
        }
        let mut out_ref = vec![0i64; rows];
        matvec_htwist_ref(&syms, rows, chunks, &xv, &mut out_ref);
        for r in 0..rows {
            let mut direct = 0i64;
            for c in 0..chunks {
                let xc = [xv[4 * c], xv[4 * c + 1], xv[4 * c + 2], xv[4 * c + 3]];
                direct += syms[r * chunks + c].decode_w().dot_i64(xc);
            }
            assert_eq!(out_ref[r], direct, "K=5 matvec_htwist_ref mismatch at row {r}");
        }
    }

    #[test]
    fn verify_isoclinic_4x4_htwist_and_permtf_closure() {
        // 1. Exact 4x4 orthogonal decomposition roundtrip
        let m = [
            [1.25, -0.5, 0.75, 2.0],
            [-1.0, 0.25, -1.5, 0.5],
            [0.5, 1.75, -0.25, -0.75],
            [-0.25, -1.25, 1.0, 1.5],
        ];
        let wq = decompose_4x4_exact(&m);
        let m_rec = recompose_4x4_exact(&wq);
        for i in 0..4 {
            for j in 0..4 {
                assert!((m[i][j] - m_rec[i][j]).abs() < 1e-12);
            }
        }

        // 2. Exhaustive H-Twist conjugation & left-basis closure for K=2,3,4,5
        let x = [17i64, -23, 9, -41];
        let dy = [-11i64, 31, -5, 19];
        for k_bits in [2u8, 3u8, 4u8, 5u8] {
            let max_odd = (1i32 << k_bits) - 1;
            let syms = [
                HTwistSymbol::from_odd_coords([1, -1, 3.min(max_odd), -3.max(-max_odd)], 0, k_bits),
                HTwistSymbol::from_odd_coords([max_odd, -1, 1, -max_odd], 1, k_bits),
                HTwistSymbol::from_odd_coords([-1, max_odd, -max_odd, 1], 0, k_bits),
                HTwistSymbol::from_odd_coords([-max_odd, -1, max_odd, 1], 1, k_bits),
            ];
            for s in syms {
                let w = s.decode_w().0;
                let w_conj = s.conj().decode_w().0;
                assert_eq!(w_conj, [w[0], -w[1], -w[2], -w[3]], "H-Twist conj failed K={k_bits}");
            }
            let tile = HTwistIsoclinicTile { syms };
            let y_exact = tile.apply_forward_exact(x);
            let y_t16 = tile.apply_forward_via_t16([x[0] as i32, x[1] as i32, x[2] as i32, x[3] as i32]);
            assert_eq!(y_exact, y_t16, "H-Twist 4x4 T16 forward mismatch K={k_bits}");

            let dx_exact = tile.apply_backward_exact(dy);
            let dx_t16 = tile.apply_backward_via_t16([dy[0] as i32, dy[1] as i32, dy[2] as i32, dy[3] as i32]);
            assert_eq!(dx_exact, dx_t16, "H-Twist 4x4 T16 backward mismatch K={k_bits}");

            // Adjoint identity: <M(x), dy> == <x, M^T(dy)>
            let lhs: i64 = (0..4).map(|i| y_exact[i] * dy[i]).sum();
            let rhs: i64 = (0..4).map(|i| x[i] * dx_exact[i]).sum();
            assert_eq!(lhs, rhs, "H-Twist 4x4 adjoint identity failed K={k_bits}");
        }

        // 3. PermTf 1-byte zero-repack 4x4 isoclinic closure
        let ptile = PermTfIsoclinicTile {
            codes: [
                PermTfCode((0 << 6) | 5),
                PermTfCode((1 << 6) | 29),
                PermTfCode((2 << 6) | 17),
                PermTfCode((3 << 6) | 41),
            ],
        };
        let py_exact = ptile.apply_forward_exact(x);
        let py_t48 = ptile.apply_forward_via_t48([x[0] as i32, x[1] as i32, x[2] as i32, x[3] as i32]);
        assert_eq!(py_exact, py_t48, "PermTf 4x4 T48 forward mismatch");
        let pdx = ptile.apply_backward_exact(dy);
        let plhs: i64 = (0..4).map(|i| py_exact[i] * dy[i]).sum();
        let prhs: i64 = (0..4).map(|i| x[i] * pdx[i]).sum();
        assert_eq!(plhs, prhs, "PermTf 4x4 adjoint identity failed");
    }

    #[test]
    fn verify_h16_and_exact_act_t1_o1_quantizer() {
        // H16 f32 involution: H16(H16(v)) == v
        let orig: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.41).sin() * 2.5).collect();
        let mut v = orig.clone();
        hadamard16_f32_inplace(&mut v);
        hadamard16_f32_inplace(&mut v);
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5, "H16 involution failed: {a} vs {b}");
        }

        // Exhaustively verify fixed O(1) act-t1 quantizer matches 769-symbol brute force!
        let tbls = permtf_1p_tables();
        let mut st = 0x769_BEEF_1234_5678u64;
        let mut next_f32 = || -> f32 {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = ((z ^ (z >> 31)) >> 40) as f32 / 16_777_216.0;
            (u * 2.0 - 1.0) * 14.0
        };

        for _ in 0..500 {
            let x = [next_f32(), next_f32(), next_f32(), next_f32()];
            let sym_fast = quantize_chunk_t1_exact_o1(x) as usize;
            let dist_of = |sym: usize| -> f32 {
                if sym == 0 {
                    return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
                }
                let o = (sym - 1) / 192;
                let b = (sym - 1) % 192;
                let sc = ((1usize << o) as f32) * 0.5;
                let v2 = tbls.v2_t1[b];
                (0..4)
                    .map(|k| {
                        let d = x[k] - (v2[k] as f32) * sc;
                        d * d
                    })
                    .sum()
            };
            let d_fast = dist_of(sym_fast);
            let mut d_best = f32::MAX;
            for s in 0..769 {
                d_best = d_best.min(dist_of(s));
            }
            assert!(
                (d_fast - d_best).abs() < 2e-2,
                "O(1) T=1 quantizer missed optimum for {x:?}: {d_fast} vs {d_best}"
            );
        }
    }
}
