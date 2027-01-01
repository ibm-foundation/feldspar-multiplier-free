// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! 100% End-to-End In-Codebook Transformer Runtime (`CodedTransformerBlock`, `CodedTransformerModel`).
//!
//! Brings together every piece ported from Feldspar (`feldspar-refresh` + `fcs-coded-attn`) into
//! Twindragon with **ZERO floating-point operations** from token ID to exact `Dy` logits:
//!
//! 1. **Coded Embeddings**: token rows stored directly as Hurwitz `Symbol`s + integer exponent
//!    (optional μP `embed_mult` scaling in exact `Dy`).
//! 2. **Exact Integer RMSNorm**: `ExactTables::rmsnorm_exact` (exact sum-of-squares + Newton `rsqrt`).
//! 3. **Multiplier-Free Emitter**: `dy_slice_to_terms` / `emit_terms` converts activations into
//!    `CodedTerm` lists (~8 dB/term, zero multiplies).
//! 4. **Code × Code Linear Projections**: `CodedPermuteMatrix` (`T = 0..4`, Arm NEON `vqtbl`
//!    select-add, 0 multiplies, `320–440 GMAC/s` on M3 Max).
//! 5. **Positional Encoding**:
//!    - `PositionMode::HurwitzRotor`: O(1) unit-index table lookup (`ROTOR_PERM`, 0 muls, 0 adds)
//!      for native Hurwitz-rotor checkpoints.
//!    - `PositionMode::ExactDyRope`: exact `Dy` half-split NeoX RoPE (0 floating-point ops on the
//!      datapath) for pre-trained HuggingFace checkpoints (Llama, Qwen).
//! 6. **In-Codebook Attention (`Q·K` + exact Softmax + `A·V`)**: `CodedKeyStore` (`T = 0` or `T = 2`)
//!    + `ExactTables::{softmax2, softmax_e}` + `CodedValueStore` (`T = 0` or `T = 2`), running both
//!    `Q·K` and `A·V` on the same 0-mul NEON `vqtbl` kernel.
//! 7. **Exact SwiGLU**: `ExactTables::{swiglu_exact, swiglu_e}` (byte-serial `exp2` + Newton `recip`)
//!    → `emit_terms` → `down`.

use std::sync::OnceLock;
use std::time::Instant;
use twindragon_core::{
    cdp_fields, coded_ops::LOG2_E_DY, dy_slice_to_terms, emit_nearest, emit_terms, rotor_apply_dy,
    rotor_apply_symbol_tf, rotor_apply_terms, CdpTable, CodedNumeral, CodedTerm, Dy, EmitRule,
    EmittedVector, ExactTables, HTwistCdpTable, HTwistSymbol, Quat2, Symbol, DY_PREC,
    TD_RHT64_SIGN_MASK, UNITS_24,
};

// ============================================================================
// Branchless 64-bit exact pinned-width Dyadic (`dy64`) arithmetic
// 100% bit-for-bit identical to `twindragon_core::Dy` for all renormed inputs
// (`|m| <= 2^DY_PREC`), eliminating 128-bit unpredictable sign/shift branches!
// ============================================================================

const DY64_LIM: i128 = 1i128 << DY_PREC;

#[inline(always)]
fn fits_dy64(d: Dy) -> bool {
    d.m >= -DY64_LIM && d.m <= DY64_LIM
}

/// Exact branchless `Dy::raw(m, e).renorm()` returning `(m_out: i64, e_out: i32)`.
/// Valid for ANY `m: i128` (since renormed `|m_out| <= 2^48 < 2^63`).
#[inline(always)]
fn renorm_i128_to_dy64(m: i128, e: i32) -> (i64, i32) {
    let mask = (m >> 127) as u128;
    let abs_u = ((m as u128) ^ mask).wrapping_sub(mask);
    let hi = (abs_u >> 64) as u64;
    let lo = abs_u as u64;
    let lz = if hi != 0 {
        hi.leading_zeros()
    } else {
        64 + lo.leading_zeros()
    };
    let b = 128u32 - lz;
    let s = b.saturating_sub(DY_PREC);
    let m_hi = (m >> 64) as i64;
    let m_lo = m as u64;
    let shifted = if s == 0 {
        m_lo as i64
    } else if s < 64 {
        ((m_lo >> s) | ((m_hi as u64) << (64 - s))) as i64
    } else {
        m_hi >> (s - 64)
    };
    let out_e = if m == 0 { 0 } else { e + s as i32 };
    (shifted, out_e)
}

/// Exact branchless `Dy::raw(m, e).renorm()` when `|m| < 2^111` (so `s <= 63` always).
#[inline(always)]
fn renorm_i128_lt111_to_dy64(m: i128, e: i32) -> (i64, i32) {
    let mask = (m >> 127) as u128;
    let abs_u = ((m as u128) ^ mask).wrapping_sub(mask);
    let hi = (abs_u >> 64) as u64;
    let lo = abs_u as u64;
    let lz = if hi != 0 {
        hi.leading_zeros()
    } else {
        64 + lo.leading_zeros()
    };
    let b = 128u32 - lz;
    let s = b.saturating_sub(DY_PREC); // guaranteed <= 63
    let m_hi = (m >> 64) as i64;
    let m_lo = m as u64;
    let sh_l = (64 - s) & 63;
    let hi_part = if s == 0 { 0u64 } else { (m_hi as u64) << sh_l };
    let shifted = ((m_lo >> s) | hi_part) as i64;
    let out_e = if m == 0 { 0 } else { e + s as i32 };
    (shifted, out_e)
}

/// Exact branchless `Dy::raw((s as i128) << k, le - k as i32).renorm()` for `k ∈ 36..=50`.
#[inline(always)]
fn renorm_i64_shifted(s: i64, k: u32, le: i32) -> (i64, i32) {
    let b = 64u32 - s.unsigned_abs().leading_zeros();
    let rsh = b.saturating_sub(DY_PREC);
    let lsh = DY_PREC.saturating_sub(b).min(k);
    // Compute both shifts unconditionally so LLVM emits branchless `asr`/`lsl` + `csel`!
    let sr = s >> rsh;
    let sl = s << lsh;
    let gt = b > DY_PREC;
    let out_m = if gt { sr } else { sl };
    let er = le + rsh as i32;
    let el = le - lsh as i32;
    let e_nz = if gt { er } else { el };
    let out_e = if s == 0 { 0 } else { e_nz };
    (out_m, out_e)
}

/// Exact `Dy::raw(am, ae).add(Dy::raw(bm, be))` for `|am|, |bm| <= 2^DY_PREC`.
/// Uses a pure 64-bit branchless fast path when `|ae - be| <= 14` (~95%+ of all adds!).
#[inline(always)]
fn add_dy64(am: i64, ae: i32, bm: i64, be: i32) -> (i64, i32) {
    if am == 0 {
        return (bm, be);
    }
    if bm == 0 {
        return (am, ae);
    }
    let swap = be > ae;
    let hm = if swap { bm } else { am };
    let he = if swap { be } else { ae };
    let lm = if swap { am } else { bm };
    let le = if swap { ae } else { be };
    let diff = (he as i64) - (le as i64); // >= 0
    if diff <= 14 {
        let s = (hm << (diff as u32)) + lm;
        return renorm_i64_shifted(s, (50 - diff) as u32, le);
    }
    let e0 = he - (DY_PREC as i32 + 2);
    let ma_lo = (hm as u64) << 50;
    let ma_hi = hm >> 14;
    let ma = ((ma_hi as i128) << 64) | (ma_lo as u128 as i128);
    let lsh = (50 - diff).clamp(0, 50) as u32;
    let rsh = (diff - 50).clamp(0, 63) as u32;
    let mb_l_lo = (lm as u64) << lsh;
    let mb_l_hi = if lsh == 0 { lm >> 63 } else { lm >> (64 - lsh) };
    let mb_r_lo = (lm >> rsh) as u64;
    let mb_r_hi = lm >> 63;
    let use_l = diff <= 50;
    let mb_lo = if use_l { mb_l_lo } else { mb_r_lo };
    let mb_hi = if use_l { mb_l_hi } else { mb_r_hi };
    let mb = ((mb_hi as i128) << 64) | (mb_lo as u128 as i128);
    renorm_i128_lt111_to_dy64(ma + mb, e0)
}

/// Fast exact `(a + b, a - b)` butterfly for RHT64, sharing swap + alignment across both outputs!
#[inline(always)]
fn add_sub_dy64(am: i64, ae: i32, bm: i64, be: i32) -> ((i64, i32), (i64, i32)) {
    if am == 0 {
        return ((bm, be), (-bm, be));
    }
    if bm == 0 {
        return ((am, ae), (am, ae));
    }
    let swap = be > ae;
    let hm = if swap { bm } else { am };
    let he = if swap { be } else { ae };
    let lm = if swap { am } else { bm };
    let le = if swap { ae } else { be };
    let diff = (he as i64) - (le as i64);
    if diff <= 14 {
        let hsh = hm << (diff as u32);
        let k = (50 - diff) as u32;
        let sum = renorm_i64_shifted(hsh + lm, k, le);
        let s_diff = if swap { lm - hsh } else { hsh - lm };
        let dif = renorm_i64_shifted(s_diff, k, le);
        return (sum, dif);
    }
    (add_dy64(am, ae, bm, be), add_dy64(am, ae, -bm, be))
}

/// Exact branchless unsigned positive `Dy::mul` (`am > 0, bm > 0, am, bm <= 2^DY_PREC`).
#[inline(always)]
fn mul_pos_dy64(am: u64, ae: i32, bm: u64, be: i32) -> (u64, i32) {
    let prod = (am as u128) * (bm as u128);
    let hi = (prod >> 64) as u64;
    let lo = prod as u64;
    let lz = if hi != 0 {
        hi.leading_zeros()
    } else {
        64 + lo.leading_zeros()
    };
    let b = 128u32 - lz;
    let s = b.saturating_sub(DY_PREC);
    let sh_l = (64 - s) & 63;
    let hi_part = if s == 0 { 0u64 } else { hi << sh_l };
    let m = (lo >> s) | hi_part;
    let e = if prod == 0 { 0 } else { ae + be + s as i32 };
    (m, e)
}

/// Exact branchless `Dy::raw(am, ae).mul(Dy::raw(bm, be))` for `|am|, |bm| <= 2^DY_PREC`.
#[inline(always)]
fn mul_dy64(am: i64, ae: i32, bm: i64, be: i32) -> (i64, i32) {
    let prod = (am as i128) * (bm as i128);
    renorm_i128_lt111_to_dy64(prod, ae + be)
}

/// Exact branchless `scale_acc_dy(acc, shift, Dy::raw(gm, ge))` for `|gm| <= 2^DY_PREC`.
#[inline(always)]
fn scale_acc_dy64(acc: i64, shift: i32, gm: i64, ge: i32) -> (i64, i32) {
    let prod = (acc as i128) * (gm as i128);
    renorm_i128_to_dy64(prod, shift + ge)
}

/// Exact branchless `scale_acc_dy` when `|acc| < 2^62` (always true for tile-bounded groups!),
/// avoiding the `s >= 64` path (`|prod| < 2^110 < 2^111`).
#[inline(always)]
fn scale_acc_dy64_lt111(acc: i64, shift: i32, gm: i64, ge: i32) -> (i64, i32) {
    let prod = (acc as i128) * (gm as i128);
    renorm_i128_lt111_to_dy64(prod, shift + ge)
}

#[inline(always)]
fn trunc_dy64(m: i64, e: i32, w: u32) -> (i64, i32) {
    let target = -(w as i32);
    let rsh = (target - e).clamp(0, 63) as u32;
    let use_orig = e >= target;
    let out_m = if use_orig { m } else { m >> rsh };
    let out_e = if use_orig { e } else { target };
    (out_m, out_e)
}

#[inline(always)]
fn floor_int_dy64(m: i64, e: i32) -> i128 {
    if e >= 0 {
        if e < 127 {
            (m as i128) << (e as u32)
        } else {
            0
        }
    } else {
        let s = (-e).min(63) as u32;
        (m >> s) as i128
    }
}

#[inline(always)]
fn bits_i64(m: i64) -> u32 {
    64 - m.unsigned_abs().leading_zeros()
}

/// Compact 12 KB L1-resident `exp2` byte-table (`[[u64; 256]; 6]` at fixed `e = -47`,
/// with `tab[ch][0] = 1 << 47` = exact `1.0`) enabling 4-instruction branchless `exp2`!
struct Exp2Compact {
    tab: [[u64; 256]; 6],
    valid: bool,
}

static EXP2_COMPACT: OnceLock<Exp2Compact> = OnceLock::new();

#[inline]
fn get_exp2_compact(tables: &ExactTables) -> Option<&'static [[u64; 256]; 6]> {
    if tables.w != 48 || tables.exp2_bytes.len() < 6 {
        return None;
    }
    let c = EXP2_COMPACT.get_or_init(|| {
        let mut tab = [[0u64; 256]; 6];
        let mut ok = true;
        for ch in 0..6 {
            tab[ch][0] = 1u64 << 47;
            for b in 1..256 {
                let d = tables.exp2_bytes[ch][b];
                // Normalize `d = m * 2^e` to exact fixed `e = -47`: `t = m << (e + 47)`.
                let sh = d.e + 47;
                if d.m <= 0 || sh < 0 || sh > 16 {
                    ok = false;
                } else {
                    let scaled = (d.m as u128) << (sh as u32);
                    if scaled < (1u128 << 47) || scaled >= (1u128 << 48) {
                        ok = false;
                    } else {
                        tab[ch][b] = scaled as u64;
                    }
                }
            }
        }
        // Monotonicity check: verify worst-case `frac_48 = 2^48 - 1` (all bytes = 255)
        // always stays in `[2^94, 2^96)` (`s ∈ {47, 48}`) across all 6 chunks!
        if ok {
            let mut rm = 1u64 << 47;
            for ch in 0..6 {
                let prod = (rm as u128) * (tab[ch][255] as u128);
                if prod < (1u128 << 94) || prod >= (1u128 << 96) {
                    ok = false;
                    break;
                }
                let hi31 = (prod >> 95) as u32;
                rm = (prod >> (47 + hi31)) as u64;
            }
        }
        Exp2Compact { tab, valid: ok }
    });
    if c.valid { Some(&c.tab) } else { None }
}

/// Ultra-fast 100% bit-exact `ExactTables::exp2` using the 12 KB L1-resident compact table:
/// 6 branchless multiply-shift steps (`prod ∈ [2^94, 2^96)` => `s ∈ {47, 48}`), zero `clz`, zero `trunc`!
#[inline(always)]
fn exp2_dy64_compact(tab: &[[u64; 256]; 6], tables: &ExactTables, xm: i64, xe: i32) -> (i64, i32) {
    let n = floor_int_dy64(xm, xe);
    if n < -120 {
        return (0, 0);
    }
    if n > DY64_LIM {
        let d = tables.exp2(Dy::raw(xm as i128, xe));
        return (d.m as i64, d.e);
    }
    let (fm, fe) = add_dy64(xm, xe, -(n as i64), 0);
    if fm == 0 {
        return (1, n as i32);
    }
    let sh = fe + 48;
    let frac_48: u64 = if sh >= 0 {
        if sh < 64 {
            (fm as u64) << sh
        } else {
            0
        }
    } else {
        let rsh = (-sh) as u32;
        if rsh < 64 {
            (fm >> rsh) as u64
        } else {
            0
        }
    };
    // If 0 or 1 fractional bits are set, `ExactTables::exp2` may return `e = 0` or `e = -40`.
    if (frac_48 & frac_48.wrapping_sub(1)) == 0 {
        return exp2_dy64(tables, xm, xe);
    }
    let b0 = ((frac_48 >> 40) & 0xff) as usize;
    let b1 = ((frac_48 >> 32) & 0xff) as usize;
    let b2 = ((frac_48 >> 24) & 0xff) as usize;
    let b3 = ((frac_48 >> 16) & 0xff) as usize;
    let b4 = ((frac_48 >> 8) & 0xff) as usize;
    let b5 = (frac_48 & 0xff) as usize;
    let mut rm = unsafe { *tab.get_unchecked(0).get_unchecked(b0) };
    let mut re = -47i32;
    macro_rules! step_exp2 {
        ($ch:expr, $b:expr) => {{
            let prod = (rm as u128) * (unsafe { *tab.get_unchecked($ch).get_unchecked($b) } as u128);
            let hi31 = (prod >> 95) as u32;
            rm = (prod >> (47 + hi31)) as u64;
            re += hi31 as i32;
        }};
    }
    step_exp2!(1, b1);
    step_exp2!(2, b2);
    step_exp2!(3, b3);
    step_exp2!(4, b4);
    step_exp2!(5, b5);
    (rm as i64, n as i32 + re)
}

/// Exact `silu_e(u)` on `dy64` using the compact 12 KB `exp2` table.
#[inline(always)]
fn silu_e_dy64_fast(tab: &[[u64; 256]; 6], tables: &ExactTables, um: i64, ue: i32) -> (i64, i32) {
    let (xm, xe) = mul_dy64(-um, ue, LOG2_E_DY.m as i64, LOG2_E_DY.e);
    let (em, ee) = exp2_dy64_compact(tab, tables, xm, xe);
    let (dm, de) = add_dy64(1, 0, em, ee);
    let (rm, re) = recip_dy64(tables, dm, de);
    mul_dy64(um, ue, rm, re)
}

/// Exact `silu2(u)` on `dy64` using the compact 12 KB `exp2` table.
#[inline(always)]
fn silu2_dy64_fast(tab: &[[u64; 256]; 6], tables: &ExactTables, um: i64, ue: i32) -> (i64, i32) {
    let (em, ee) = exp2_dy64_compact(tab, tables, -um, ue);
    let (dm, de) = add_dy64(1, 0, em, ee);
    let (rm, re) = recip_dy64(tables, dm, de);
    mul_dy64(um, ue, rm, re)
}

/// Exact branchless `ExactTables::exp2` for renormed `dy64` inputs (`|m| <= 2^DY_PREC`).
#[inline(always)]
fn exp2_dy64(tables: &ExactTables, xm: i64, xe: i32) -> (i64, i32) {
    let n = floor_int_dy64(xm, xe);
    if n < -120 {
        return (0, 0);
    }
    if n > DY64_LIM {
        let d = tables.exp2(Dy::raw(xm as i128, xe));
        return (d.m as i64, d.e);
    }
    let (fm, fe) = add_dy64(xm, xe, -(n as i64), 0);
    let mut rm = 1u64;
    let mut re = 0i32;
    if fm != 0 {
        let sh = fe + 48;
        let frac_48: u64 = if sh >= 0 {
            if sh < 64 {
                (fm as u64) << sh
            } else {
                0
            }
        } else {
            let rsh = (-sh) as u32;
            if rsh < 64 {
                (fm >> rsh) as u64
            } else {
                0
            }
        };
        let n_chunks = ((tables.w as usize) / 8).min(tables.exp2_bytes.len());
        let w = tables.w;
        for ch in 0..n_chunks {
            let shift = 40 - ch * 8;
            let byte = ((frac_48 >> shift) & 0xff) as usize;
            if byte != 0 {
                let tab = unsafe { *tables.exp2_bytes.get_unchecked(ch).get_unchecked(byte) };
                let (pm, pe) = mul_pos_dy64(rm, re, tab.m as u64, tab.e);
                let (tm, te) = trunc_dy64(pm as i64, pe, w);
                rm = tm as u64;
                re = te;
            }
        }
    }
    let out_e = if rm == 0 { 0 } else { re + n as i32 };
    (rm as i64, out_e)
}

/// Exact branchless `ExactTables::recip` for `dm > 0, dm <= 2^DY_PREC`.
#[inline(always)]
fn recip_dy64(tables: &ExactTables, dm: i64, de: i32) -> (i64, i32) {
    debug_assert!(dm > 0);
    let dmu = dm as u64;
    let e = (64 - dmu.leading_zeros()) as i32 - 1 + de;
    let dpe = de - e; // dp in [1, 2)
    let (sub_m, sub_e) = add_dy64(dm, dpe, -1, 0);
    let j = floor_int_dy64(sub_m, if sub_m == 0 { 0 } else { sub_e + 8 }).clamp(0, 255) as usize;
    let seed = unsafe { *tables.recip.get_unchecked(j) };
    let mut ym = seed.m as u64;
    let mut ye = seed.e;
    let w = tables.w;
    for _ in 0..2 {
        let (pm, pe) = mul_pos_dy64(dmu, dpe, ym, ye);
        let (tm, te) = trunc_dy64(pm as i64, pe, w);
        let (sm, se) = add_dy64(2, 0, -tm, te);
        let (nm, ne) = mul_pos_dy64(ym, ye, sm as u64, se);
        let (ym2, ye2) = trunc_dy64(nm as i64, ne, w);
        ym = ym2 as u64;
        ye = ye2;
    }
    let out_e = if ym == 0 { 0 } else { ye - e };
    (ym as i64, out_e)
}

/// Exact `silu_e(u)` on `dy64`, bit-identical to `ExactTables::silu_e`.
#[inline(always)]
fn silu_e_dy64(tables: &ExactTables, um: i64, ue: i32) -> (i64, i32) {
    let (xm, xe) = mul_dy64(-um, ue, LOG2_E_DY.m as i64, LOG2_E_DY.e);
    let (em, ee) = exp2_dy64(tables, xm, xe);
    let (dm, de) = add_dy64(1, 0, em, ee);
    let (rm, re) = recip_dy64(tables, dm, de);
    mul_dy64(um, ue, rm, re)
}

/// Exact `silu2(u)` on `dy64`, bit-identical to `ExactTables::silu2`.
#[inline(always)]
fn silu2_dy64(tables: &ExactTables, um: i64, ue: i32) -> (i64, i32) {
    let (em, ee) = exp2_dy64(tables, -um, ue);
    let (dm, de) = add_dy64(1, 0, em, ee);
    let (rm, re) = recip_dy64(tables, dm, de);
    mul_dy64(um, ue, rm, re)
}

/// Compute exact `inv_rms = rsqrt(mean(x^2) + eps)` in fast `dy64` (returns `None` if fallback needed).
#[inline]
fn rmsnorm_inv_rms_dy64(tables: &ExactTables, x: &[Dy], eps: Dy) -> Option<Dy> {
    let n = x.len();
    if !x.iter().all(|&d| fits_dy64(d)) {
        return None;
    }
    let mut stack_m = [0u64; 2048];
    let mut stack_e = [0i32; 2048];
    let mut heap_m;
    let mut heap_e;
    let (sq_m, sq_e): (&mut [u64], &mut [i32]) = if n <= 2048 {
        (&mut stack_m[..n], &mut stack_e[..n])
    } else {
        heap_m = vec![0u64; n];
        heap_e = vec![0i32; n];
        (&mut heap_m[..], &mut heap_e[..])
    };
    let mut has_nz = false;
    let mut mag = i32::MIN;
    for i in 0..n {
        let v = x[i];
        let a = (v.m as i64).unsigned_abs();
        let (vm, ve) = mul_pos_dy64(a, v.e, a, v.e);
        sq_m[i] = vm;
        sq_e[i] = ve;
        if vm != 0 {
            has_nz = true;
            let top = ve + (64 - vm.leading_zeros()) as i32;
            if top > mag {
                mag = top;
            }
        }
    }
    let sum_sq = if !has_nz {
        Dy::ZERO
    } else {
        let e0 = mag - (DY_PREC as i32 + 24);
        let mut acc = 0i128;
        for i in 0..n {
            let m = sq_m[i];
            if m != 0 {
                let sh = sq_e[i] - e0;
                let term = if sh >= 0 {
                    if sh < 127 { (m as i128) << (sh as u32) } else { 0 }
                } else {
                    let rsh = (-sh).min(63) as u32;
                    (m >> rsh) as i128
                };
                acc += term;
            }
        }
        let (sm, se) = renorm_i128_to_dy64(acc, e0);
        Dy::raw(sm as i128, se)
    };
    let inv_n = tables.recip(Dy::int(n as i64));
    let mean_sq = sum_sq.mul(inv_n).add(eps);
    Some(tables.rsqrt(mean_sq))
}

/// Emit one 128-element group directly from two 64-element `(bm, be)` arrays (with optional RHT64).
#[inline]
fn emit_128_from_dy64(
    bm0: &mut [i64; 64],
    be0: &mut [i32; 64],
    bm1: &mut [i64; 64],
    be1: &mut [i32; 64],
    rht64_mask: Option<u64>,
    rule: EmitRule,
) -> (EmittedVector, i32) {
    if let Some(mask) = rht64_mask {
        rht64_blk_dy64(bm0, be0, mask);
        rht64_blk_dy64(bm1, be1, mask);
    }
    let mut has_nz = false;
    let mut top = i32::MIN;
    for j in 0..64 {
        if bm0[j] != 0 {
            has_nz = true;
            let t = be0[j] + bits_i64(bm0[j]) as i32;
            if t > top {
                top = t;
            }
        }
        if bm1[j] != 0 {
            has_nz = true;
            let t = be1[j] + bits_i64(bm1[j]) as i32;
            if t > top {
                top = t;
            }
        }
    }
    let (em, base) = if !has_nz {
        let zeros = [0i64; 128];
        (emit_terms(&zeros, rule).unwrap(), 0)
    } else {
        let base_exp = top - 20;
        let mut sum = [0i64; 128];
        for j in 0..64 {
            let m = bm0[j];
            if m != 0 {
                let sh = be0[j] - base_exp;
                sum[j] = if sh >= 0 {
                    if sh < 64 { m << (sh as u32) } else { 0 }
                } else {
                    m >> ((-sh).min(63) as u32)
                };
            }
            let m = bm1[j];
            if m != 0 {
                let sh = be1[j] - base_exp;
                sum[64 + j] = if sh >= 0 {
                    if sh < 64 { m << (sh as u32) } else { 0 }
                } else {
                    m >> ((-sh).min(63) as u32)
                };
            }
        }
        (
            emit_terms(&sum, rule).expect("dy_slice_to_terms within EMIT_LIMIT"),
            base_exp,
        )
    };
    let shift = base + em.exponent;
    (em, shift)
}

/// Fused parallel `RMSNorm + RHT64 + emit_terms` (zero `h1`/`h2` 64 KB allocation, parallelizes
/// RMSNorm scaling across all workers in the existing `emit` barrier; 100% bit-exact!).
#[allow(clippy::too_many_arguments)]
fn rmsnorm_and_emit_par(
    tables: &ExactTables,
    x: &[Dy],
    gain: &[Dy],
    eps: Dy,
    group_chunks: usize,
    rht64_mask: Option<u64>,
    rule: EmitRule,
    threads: usize,
    mut timings: Option<&mut CodedStepTimings>,
) -> CodedInput {
    let group_size = group_chunks * 4;
    let n_groups = x.len() / group_size;
    if group_size == 128 && threads > 1 && n_groups > 2 && gain.iter().all(|&d| fits_dy64(d)) {
        let t_rn = timings.as_ref().map(|_| Instant::now());
        if let Some(inv_rms) = rmsnorm_inv_rms_dy64(tables, x, eps) {
            if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_rn) {
                tm.rmsnorm_us += st.elapsed().as_micros() as u64;
            }
            let t_em = timings.as_ref().map(|_| Instant::now());
            let irm = inv_rms.m as i64;
            let ire = inv_rms.e;
            let mut slots: Vec<Option<(EmittedVector, i32)>> = vec![None; n_groups];
            parallel_for_mut(&mut slots, 1, threads, |g0, g1, dst| {
                for (li, g) in (g0..g1).enumerate() {
                    let base = g * 128;
                    let mut bm0 = [0i64; 64];
                    let mut be0 = [0i32; 64];
                    let mut bm1 = [0i64; 64];
                    let mut be1 = [0i32; 64];
                    for j in 0..64 {
                        let v0 = x[base + j];
                        let g0_ = gain[base + j];
                        let (t0m, t0e) = mul_dy64(v0.m as i64, v0.e, irm, ire);
                        let (y0m, y0e) = mul_dy64(t0m, t0e, g0_.m as i64, g0_.e);
                        bm0[j] = y0m;
                        be0[j] = y0e;

                        let v1 = x[base + 64 + j];
                        let g1_ = gain[base + 64 + j];
                        let (t1m, t1e) = mul_dy64(v1.m as i64, v1.e, irm, ire);
                        let (y1m, y1e) = mul_dy64(t1m, t1e, g1_.m as i64, g1_.e);
                        bm1[j] = y1m;
                        be1[j] = y1e;
                    }
                    dst[li] = Some(emit_128_from_dy64(
                        &mut bm0, &mut be0, &mut bm1, &mut be1, rht64_mask, rule,
                    ));
                }
            });
            if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_em) {
                tm.emit_us += st.elapsed().as_micros() as u64;
            }
            let groups = slots.into_iter().map(|s| s.unwrap()).collect();
            return CodedInput {
                group_chunks,
                rht64_mask,
                groups,
            };
        }
    }
    let t = timings.as_ref().map(|_| Instant::now());
    let h = rmsnorm_exact_fast(tables, x, gain, eps);
    if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t) {
        tm.rmsnorm_us += st.elapsed().as_micros() as u64;
    }
    let t = timings.as_ref().map(|_| Instant::now());
    let inp = CodedInput::from_dy_par(&h, group_chunks, rht64_mask, rule, threads);
    if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t) {
        tm.emit_us += st.elapsed().as_micros() as u64;
    }
    inp
}

/// Exact fast `rmsnorm_exact` writing into `out` (supports `out` aliasing `x` via separate
/// `rmsnorm_inplace_fast`), 100% bit-for-bit identical to `ExactTables::rmsnorm_exact`.
fn rmsnorm_exact_into(tables: &ExactTables, x: &[Dy], gain: &[Dy], eps: Dy, out: &mut [Dy]) {
    let n = x.len();
    debug_assert_eq!(n, gain.len());
    debug_assert_eq!(n, out.len());
    if let Some(inv_rms) = rmsnorm_inv_rms_dy64(tables, x, eps) {
        if gain.iter().all(|&d| fits_dy64(d)) {
            let irm = inv_rms.m as i64;
            let ire = inv_rms.e;
            for i in 0..n {
                let v = x[i];
                let g = gain[i];
                let (tm, te) = mul_dy64(v.m as i64, v.e, irm, ire);
                let (ym, ye) = mul_dy64(tm, te, g.m as i64, g.e);
                out[i] = Dy::raw(ym as i128, ye);
            }
            return;
        }
    }
    let res = tables.rmsnorm_exact(x, gain, eps);
    out.copy_from_slice(&res);
}

fn rmsnorm_exact_fast(tables: &ExactTables, x: &[Dy], gain: &[Dy], eps: Dy) -> Vec<Dy> {
    let mut out = vec![Dy::ZERO; x.len()];
    rmsnorm_exact_into(tables, x, gain, eps, &mut out);
    out
}

fn rmsnorm_inplace_fast(tables: &ExactTables, x: &mut [Dy], gain: &[Dy], eps: Dy) {
    let n = x.len();
    if n <= 256 && x.iter().all(|&d| fits_dy64(d)) && gain.iter().all(|&d| fits_dy64(d)) {
        let mut sq_m = [0i64; 256];
        let mut sq_e = [0i32; 256];
        let mut has_nz = false;
        let mut mag = i32::MIN;
        for i in 0..n {
            let v = x[i];
            let (vm, ve) = mul_dy64(v.m as i64, v.e, v.m as i64, v.e);
            sq_m[i] = vm;
            sq_e[i] = ve;
            if vm != 0 {
                has_nz = true;
                let top = ve + bits_i64(vm) as i32;
                if top > mag {
                    mag = top;
                }
            }
        }
        let sum_sq = if !has_nz {
            Dy::ZERO
        } else {
            let e0 = mag - (DY_PREC as i32 + 24);
            let mut acc = 0i128;
            for i in 0..n {
                let m = sq_m[i];
                if m != 0 {
                    let sh = sq_e[i] - e0;
                    let term = if sh >= 0 {
                        if sh < 127 { (m as i128) << (sh as u32) } else { 0 }
                    } else {
                        let rsh = (-sh).min(63) as u32;
                        (m >> rsh) as i128
                    };
                    acc += term;
                }
            }
            let (sm, se) = renorm_i128_to_dy64(acc, e0);
            Dy::raw(sm as i128, se)
        };
        let inv_n = tables.recip(Dy::int(n as i64));
        let mean_sq = sum_sq.mul(inv_n).add(eps);
        let inv_rms = tables.rsqrt(mean_sq);
        let irm = inv_rms.m as i64;
        let ire = inv_rms.e;
        for i in 0..n {
            let v = x[i];
            let g = gain[i];
            let (tm, te) = mul_dy64(v.m as i64, v.e, irm, ire);
            let (ym, ye) = mul_dy64(tm, te, g.m as i64, g.e);
            x[i] = Dy::raw(ym as i128, ye);
        }
    } else {
        let res = tables.rmsnorm_exact(x, gain, eps);
        x.copy_from_slice(&res);
    }
}

/// Fast zero-alloc stack-buffered `dy_slice_to_terms` (bit-identical to `twindragon_core::dy_slice_to_terms`).
#[inline]
fn dy_slice_to_terms_fast(x: &[Dy], rule: EmitRule) -> (EmittedVector, i32) {
    let n = x.len();
    debug_assert_eq!(n % 4, 0);
    if n <= 128 && x.iter().all(|&d| fits_dy64(d)) {
        let mut has_nz = false;
        let mut top = i32::MIN;
        for &d in x {
            if d.m != 0 {
                has_nz = true;
                let t = d.e + bits_i64(d.m as i64) as i32;
                if t > top {
                    top = t;
                }
            }
        }
        if !has_nz {
            let zeros = [0i64; 128];
            let em = emit_terms(&zeros[..n], rule).unwrap();
            return (em, 0);
        }
        let base_exp = top - 20;
        let mut sum = [0i64; 128];
        for i in 0..n {
            let d = x[i];
            let m = d.m as i64;
            if m != 0 {
                let sh = d.e - base_exp;
                sum[i] = if sh >= 0 {
                    if sh < 64 { m << (sh as u32) } else { 0 }
                } else {
                    let rsh = (-sh).min(63) as u32;
                    m >> rsh
                };
            }
        }
        let em = emit_terms(&sum[..n], rule).expect("dy_slice_to_terms within EMIT_LIMIT");
        return (em, base_exp);
    }
    dy_slice_to_terms(x, rule)
}

/// Fast exact RHT64 on `[i64; 64]` + `[i32; 64]` (bit-identical to `apply_rht64_dy`).
#[inline]
fn rht64_blk_dy64(bm: &mut [i64; 64], be: &mut [i32; 64], mask: u64) {
    for j in 0..64 {
        if ((mask >> j) & 1) != 0 {
            bm[j] = -bm[j];
        }
    }
    let mut h = 1usize;
    while h < 64 {
        let mut i = 0usize;
        while i < 64 {
            for j in i..(i + h) {
                let ((sm, se), (dm, de)) = add_sub_dy64(bm[j], be[j], bm[j + h], be[j + h]);
                bm[j] = sm;
                be[j] = se;
                bm[j + h] = dm;
                be[j + h] = de;
            }
            i += 2 * h;
        }
        h <<= 1;
    }
    for j in 0..64 {
        if bm[j] != 0 {
            be[j] -= 3;
        }
    }
}
use twindragon_kernels::coded_kernels::{
    build_single_tile_plan_for_terms, run_raw_block_single_plan_overwrite,
    run_raw_block_t4_single_overwrite, run_raw_block_with_plans_overwrite,
    run_raw_half_block_single_plan_overwrite, run_raw_half_block_t4_single_overwrite,
};
use twindragon_kernels::htwist_coded::{
    htwist_coded_chunk_bytes, pack_htwist_coded_blocks, run_htwist_block_single_plan_overwrite,
    run_htwist_block_with_plans_overwrite, run_htwist_half_block_single_plan_overwrite,
};
use twindragon_kernels::etwist_coded::{
    etwist_coded_pair_bytes, pack_etwist_coded_blocks_from_symbols,
    run_etwist_block_single_plan_overwrite, run_etwist_block_with_plans_overwrite,
    run_etwist_half_block_single_plan_overwrite, ETwistCdpTable,
};
use twindragon_kernels::pool::parallel_for_mut;
use twindragon_kernels::{
    build_plans_for_terms_with_table, CdpTilePlan, CodedKeyStore, CodedPermuteMatrix,
    CodedValueStore,
};

/// Exact zero-float, zero-multiply in-place periodic 64-point Randomized Hadamard Transform
/// (`RHT64`) on `Dy` activations:
/// - Sign flip from `mask` (`bit j == 1 => neg()`)
/// - 6-stage Walsh-Hadamard butterfly (`add` / `sub`)
/// - Exact bit shift `shl(-3)` (`1 / sqrt(64) = 1/8 = 2^-3`, zero rounding!)
pub fn apply_rht64_dy(v: &mut [Dy], mask: u64) {
    assert_eq!(v.len() % 64, 0, "apply_rht64_dy requires length divisible by 64");
    for blk in v.chunks_exact_mut(64) {
        if blk.iter().all(|&d| fits_dy64(d)) {
            let mut bm = [0i64; 64];
            let mut be = [0i32; 64];
            for j in 0..64 {
                bm[j] = blk[j].m as i64;
                be[j] = blk[j].e;
            }
            rht64_blk_dy64(&mut bm, &mut be, mask);
            for j in 0..64 {
                blk[j] = Dy::raw(bm[j] as i128, be[j]);
            }
        } else {
            for (j, x) in blk.iter_mut().enumerate() {
                if ((mask >> j) & 1) != 0 {
                    *x = x.neg();
                }
            }
            let mut h = 1usize;
            while h < 64 {
                let mut i = 0usize;
                while i < 64 {
                    for j in i..(i + h) {
                        let a = blk[j];
                        let b = blk[j + h];
                        blk[j] = a.add(b);
                        blk[j + h] = a.sub(b);
                    }
                    i += 2 * h;
                }
                h <<= 1;
            }
            for x in blk.iter_mut() {
                *x = x.shl(-3);
            }
        }
    }
}

/// Pre-emitted per-group activation terms (with optional zero-mul `RHT64` already applied),
/// shared across sibling projections (`wq/wk/wv` and `w_gate/w_up`)!
pub struct CodedInput {
    pub group_chunks: usize,
    pub rht64_mask: Option<u64>,
    /// Per-group `(emitted_terms, act_shift)` where `x_group ≈ terms * 2^{act_shift - 1}`.
    pub groups: Vec<(EmittedVector, i32)>,
}

impl CodedInput {
    pub fn from_dy(
        x: &[Dy],
        group_chunks: usize,
        rht64_mask: Option<u64>,
        rule: EmitRule,
    ) -> Self {
        Self::from_dy_par(x, group_chunks, rht64_mask, rule, 1)
    }

    /// Parallel zero-float, zero-multiply `RHT64 + emit_terms` across all column groups.
    /// Bit-identical to `from_dy`.
    pub fn from_dy_par(
        x: &[Dy],
        group_chunks: usize,
        rht64_mask: Option<u64>,
        rule: EmitRule,
        threads: usize,
    ) -> Self {
        let group_size = group_chunks * 4;
        assert_eq!(x.len() % group_size, 0);
        let n_groups = x.len() / group_size;
        if threads <= 1 || n_groups <= 2 {
            let mut buf;
            let src: &[Dy] = if let Some(mask) = rht64_mask {
                buf = x.to_vec();
                apply_rht64_dy(&mut buf, mask);
                &buf
            } else {
                x
            };
            let mut groups = Vec::with_capacity(n_groups);
            for g in 0..n_groups {
                let (em, base) =
                    dy_slice_to_terms_fast(&src[g * group_size..(g + 1) * group_size], rule);
                let shift = base + em.exponent;
                groups.push((em, shift));
            }
            return Self {
                group_chunks,
                rht64_mask,
                groups,
            };
        }
        let mut slots: Vec<Option<(EmittedVector, i32)>> = vec![None; n_groups];
        parallel_for_mut(&mut slots, 1, threads, |g0, g1, dst| {
            let mut stack_buf = [Dy::ZERO; 128];
            let mut heap_buf = if rht64_mask.is_some() && group_size > 128 {
                vec![Dy::ZERO; group_size]
            } else {
                Vec::new()
            };
            for (li, g) in (g0..g1).enumerate() {
                let src = &x[g * group_size..(g + 1) * group_size];
                if let Some(mask) = rht64_mask {
                    if group_size == 128 && src.iter().all(|&d| fits_dy64(d)) {
                        // Fused RHT64 + emit directly in dy64 without touching Dy[128] twice!
                        let mut bm0 = [0i64; 64];
                        let mut be0 = [0i32; 64];
                        let mut bm1 = [0i64; 64];
                        let mut be1 = [0i32; 64];
                        for j in 0..64 {
                            bm0[j] = src[j].m as i64;
                            be0[j] = src[j].e;
                            bm1[j] = src[64 + j].m as i64;
                            be1[j] = src[64 + j].e;
                        }
                        rht64_blk_dy64(&mut bm0, &mut be0, mask);
                        rht64_blk_dy64(&mut bm1, &mut be1, mask);
                        let mut has_nz = false;
                        let mut top = i32::MIN;
                        for j in 0..64 {
                            if bm0[j] != 0 {
                                has_nz = true;
                                let t = be0[j] + bits_i64(bm0[j]) as i32;
                                if t > top {
                                    top = t;
                                }
                            }
                            if bm1[j] != 0 {
                                has_nz = true;
                                let t = be1[j] + bits_i64(bm1[j]) as i32;
                                if t > top {
                                    top = t;
                                }
                            }
                        }
                        let (em, base) = if !has_nz {
                            let zeros = [0i64; 128];
                            (emit_terms(&zeros, rule).unwrap(), 0)
                        } else {
                            let base_exp = top - 20;
                            let mut sum = [0i64; 128];
                            for j in 0..64 {
                                let m = bm0[j];
                                if m != 0 {
                                    let sh = be0[j] - base_exp;
                                    sum[j] = if sh >= 0 {
                                        if sh < 64 { m << (sh as u32) } else { 0 }
                                    } else {
                                        m >> ((-sh).min(63) as u32)
                                    };
                                }
                                let m = bm1[j];
                                if m != 0 {
                                    let sh = be1[j] - base_exp;
                                    sum[64 + j] = if sh >= 0 {
                                        if sh < 64 { m << (sh as u32) } else { 0 }
                                    } else {
                                        m >> ((-sh).min(63) as u32)
                                    };
                                }
                            }
                            (
                                emit_terms(&sum, rule).expect("dy_slice_to_terms within EMIT_LIMIT"),
                                base_exp,
                            )
                        };
                        let shift = base + em.exponent;
                        dst[li] = Some((em, shift));
                        continue;
                    }
                    let buf: &mut [Dy] = if group_size <= 128 {
                        &mut stack_buf[..group_size]
                    } else {
                        &mut heap_buf[..]
                    };
                    buf.copy_from_slice(src);
                    apply_rht64_dy(buf, mask);
                    let (em, base) = dy_slice_to_terms_fast(buf, rule);
                    let shift = base + em.exponent;
                    dst[li] = Some((em, shift));
                } else {
                    let (em, base) = dy_slice_to_terms_fast(src, rule);
                    let shift = base + em.exponent;
                    dst[li] = Some((em, shift));
                }
            }
        });
        let groups = slots.into_iter().map(|s| s.unwrap()).collect();
        Self {
            group_chunks,
            rht64_mask,
            groups,
        }
    }
}

/// Precomputed leading direction vectors `β^{t+2} * u` for all 48 `(twist, unit)` pairs
/// (used by pure-integer `T = 2` KV symbol encoding).
const LEAD_T2_48: [Quat2; 48] = {
    let mut tab = [Quat2::ZERO; 48];
    let mut t = 0usize;
    while t < 2 {
        let mut u = 0usize;
        while u < 24 {
            tab[t * 24 + u] = UNITS_24[u].mul_beta_pow((t + 2) as u32);
            u += 1;
        }
        t += 1;
    }
    tab
};

/// Positional encoding mode for [`CodedTransformerModel`].
#[derive(Clone)]
pub enum PositionMode {
    /// Native O(1) Hurwitz Codebook Rotor (`ROTOR_PERM`, 0 multiplies, 0 adds).
    /// `gens.len() == head_dim / 4`, each in `0..24`.
    HurwitzRotor { gens: Vec<u8> },
    /// Pre-trained HuggingFace NeoX half-split RoPE executed purely in exact `Dy` arithmetic
    /// (zero floating-point ops on the datapath; exact match to BF16 Llama / Qwen).
    ExactDyRope {
        cos: Vec<Dy>,
        sin: Vec<Dy>,
        head_dim: usize,
        max_seq: usize,
    },
}

impl PositionMode {
    /// Build an exact `Dy` NeoX RoPE table at model load time.
    pub fn build_exact_dy_rope(head_dim: usize, max_seq: usize, rope_theta: f64) -> Self {
        assert_eq!(head_dim % 2, 0);
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(max_seq * half);
        let mut sin = Vec::with_capacity(max_seq * half);
        for pos in 0..max_seq {
            for i in 0..half {
                let freq = 1.0 / rope_theta.powf((2 * i) as f64 / (head_dim as f64));
                let angle = (pos as f64) * freq;
                cos.push(Dy::from_f64(angle.cos()));
                sin.push(Dy::from_f64(angle.sin()));
            }
        }
        Self::ExactDyRope {
            cos,
            sin,
            head_dim,
            max_seq,
        }
    }
}

/// Apply exact `Dy` half-split NeoX RoPE in-place to one head (`head_dim` `Dy` values).
#[inline]
pub fn apply_rope_dy(x: &mut [Dy], cos: &[Dy], sin: &[Dy], head_dim: usize, pos: usize) {
    let half = head_dim / 2;
    let base = pos * half;
    debug_assert!(base + half <= cos.len());
    if x[..head_dim].iter().all(|&d| fits_dy64(d)) {
        for i in 0..half {
            let c = cos[base + i];
            let s = sin[base + i];
            let cm = c.m as i64;
            let ce = c.e;
            let sm = s.m as i64;
            let se = s.e;
            let x0m = x[i].m as i64;
            let x0e = x[i].e;
            let x1m = x[i + half].m as i64;
            let x1e = x[i + half].e;
            let (p0m, p0e) = mul_dy64(x0m, x0e, cm, ce);
            let (p1m, p1e) = mul_dy64(x1m, x1e, sm, se);
            let (r0m, r0e) = add_dy64(p0m, p0e, -p1m, p1e);
            let (q0m, q0e) = mul_dy64(x1m, x1e, cm, ce);
            let (q1m, q1e) = mul_dy64(x0m, x0e, sm, se);
            let (r1m, r1e) = add_dy64(q0m, q0e, q1m, q1e);
            x[i] = Dy::raw(r0m as i128, r0e);
            x[i + half] = Dy::raw(r1m as i128, r1e);
        }
    } else {
        for i in 0..half {
            let c = cos[base + i];
            let s = sin[base + i];
            let x0 = x[i];
            let x1 = x[i + half];
            x[i] = x0.mul(c).sub(x1.mul(s));
            x[i + half] = x1.mul(c).add(x0.mul(s));
        }
    }
}

/// Per-op wall-clock timing breakdown (accumulated in microseconds across tokens).
#[derive(Clone, Debug, Default)]
pub struct CodedStepTimings {
    pub tokens: usize,
    pub embed_us: u64,
    pub rmsnorm_us: u64,
    pub emit_us: u64,
    pub qkv_us: u64,
    pub rope_us: u64,
    pub kv_append_us: u64,
    pub attn_qk_us: u64,
    pub softmax_us: u64,
    pub attn_av_us: u64,
    pub o_proj_us: u64,
    pub mlp_gate_up_us: u64,
    pub swiglu_us: u64,
    pub mlp_down_us: u64,
    pub resid_us: u64,
    pub lm_head_us: u64,
}

impl CodedStepTimings {
    pub fn body_us(&self) -> u64 {
        self.embed_us
            + self.rmsnorm_us
            + self.emit_us
            + self.qkv_us
            + self.rope_us
            + self.kv_append_us
            + self.attn_qk_us
            + self.softmax_us
            + self.attn_av_us
            + self.o_proj_us
            + self.mlp_gate_up_us
            + self.swiglu_us
            + self.mlp_down_us
            + self.resid_us
    }

    pub fn total_us(&self) -> u64 {
        self.body_us() + self.lm_head_us
    }

    pub fn format_breakdown(&self) -> String {
        let n = self.tokens.max(1) as f64;
        let tot = self.total_us().max(1) as f64;
        let body = self.body_us().max(1) as f64;
        let ms = |us: u64| (us as f64) / (n * 1000.0);
        let pct_b = |us: u64| 100.0 * (us as f64) / body;
        let pct_t = |us: u64| 100.0 * (us as f64) / tot;
        format!(
            "  Body:  {:6.2} ms/tok ({:6.1} tok/s) | Total (+lm_head): {:6.2} ms/tok ({:6.1} tok/s)\n\
             \x20   embed      : {:6.3} ms ({:4.1}% body)\n\
             \x20   rmsnorm    : {:6.3} ms ({:4.1}% body)\n\
             \x20   emit       : {:6.3} ms ({:4.1}% body)\n\
             \x20   qkv        : {:6.3} ms ({:4.1}% body)\n\
             \x20   rope       : {:6.3} ms ({:4.1}% body)\n\
             \x20   kv_append  : {:6.3} ms ({:4.1}% body)\n\
             \x20   attn_qk    : {:6.3} ms ({:4.1}% body)\n\
             \x20   softmax    : {:6.3} ms ({:4.1}% body)\n\
             \x20   attn_av    : {:6.3} ms ({:4.1}% body)\n\
             \x20   o_proj     : {:6.3} ms ({:4.1}% body)\n\
             \x20   mlp_gate_up: {:6.3} ms ({:4.1}% body)\n\
             \x20   swiglu     : {:6.3} ms ({:4.1}% body)\n\
             \x20   mlp_down   : {:6.3} ms ({:4.1}% body)\n\
             \x20   resid      : {:6.3} ms ({:4.1}% body)\n\
             \x20   lm_head    : {:6.3} ms ({:4.1}% total)",
            ms(self.body_us()),
            1e6 * n / body,
            ms(self.total_us()),
            1e6 * n / tot,
            ms(self.embed_us),
            pct_b(self.embed_us),
            ms(self.rmsnorm_us),
            pct_b(self.rmsnorm_us),
            ms(self.emit_us),
            pct_b(self.emit_us),
            ms(self.qkv_us),
            pct_b(self.qkv_us),
            ms(self.rope_us),
            pct_b(self.rope_us),
            ms(self.kv_append_us),
            pct_b(self.kv_append_us),
            ms(self.attn_qk_us),
            pct_b(self.attn_qk_us),
            ms(self.softmax_us),
            pct_b(self.softmax_us),
            ms(self.attn_av_us),
            pct_b(self.attn_av_us),
            ms(self.o_proj_us),
            pct_b(self.o_proj_us),
            ms(self.mlp_gate_up_us),
            pct_b(self.mlp_gate_up_us),
            ms(self.swiglu_us),
            pct_b(self.swiglu_us),
            ms(self.mlp_down_us),
            pct_b(self.mlp_down_us),
            ms(self.resid_us),
            pct_b(self.resid_us),
            ms(self.lm_head_us),
            pct_t(self.lm_head_us),
        )
    }
}

#[inline(always)]
fn scale_acc_dy(acc: i64, shift: i32, gs: Dy) -> Dy {
    if acc == 0 || gs.m == 0 {
        return Dy::ZERO;
    }
    if gs.m == 1 {
        return Dy::raw(acc as i128, shift + gs.e).renorm();
    }
    Dy::raw((acc as i128) * gs.m, shift + gs.e).renorm()
}

/// Coded linear projection: contiguous block-major 0-mul coded byte planes (`T = 0..4`) +
/// contiguous block-major exact `Dy` scales + optional zero-mul `RHT64` sign mask.
///
/// Layout:
/// - `block_code` is `[n_blocks][num_groups][group_chunks * fields * 64]` so each worker
///   processing a 64-row block streams sequentially through RAM/L2 with zero pointer chasing.
/// - `block_scales` is `[n_blocks][num_groups][64]` so all 64 scales for `(b, g)` sit
///   contiguously in L1 right beside `(b, g+1)`.
#[derive(Clone)]
pub struct CodedLinear {
    pub rows: usize,
    pub chunks: usize,
    pub group_chunks: usize,
    pub num_groups: usize,
    pub n_blocks: usize,
    pub tail_len: u8,
    pub fields: usize,
    pub rht64_mask: Option<u64>,
    pub table: CdpTable,
    /// When `Some(k_bits)` (`k_bits ∈ {2, 3, 4}`), this layer stores bit-packed `H-Twist`
    /// blocks (`72 / 104 / 136 B` per 64-row chunk = exact `2.25 / 3.25 / 4.25 bpw`) and runs
    /// the 0-float NEON `vqtbl2q_s8` H-Twist kernel via `htwist_table`.
    pub htwist_k_bits: Option<u8>,
    pub htwist_table: Option<HTwistCdpTable>,
    /// When `Some(tail_len)` (`tail_len in {2, 3}`), this layer stores bit-packed `E-Twist`
    /// (`Td-e2` / `Td-e3`) E8-glued 64-row blocks (`160 / 192 B` per 64-row pair =
    /// exact `2.50 / 3.00 bpw` weight payload, `+0.125 bpw` G128 scales = `2.625 / 3.125 bpw`,
    /// 0% RAM expansion) and runs the zero-float `ETwistCdpTable` kernel.
    pub etwist_tail_len: Option<u8>,
    pub etwist_table: Option<&'static ETwistCdpTable>,
    /// Contiguous block-major code bytes: `[n_blocks][num_groups][group_block_stride()]`.
    pub block_code: Vec<u8>,
    /// Contiguous block-major exact `Dy` scales: `[n_blocks][num_groups][64]`.
    pub block_scales: Vec<Dy>,
    /// Compact SoA copy of `block_scales` (10 bytes/scale vs 32 bytes for `Dy`) when all scales
    /// satisfy `|m| <= 2^DY_PREC` and `e ∈ i16::MIN..=i16::MAX` (100% bit-exact!).
    scale_m: Vec<i64>,
    scale_e: Vec<i16>,
    use_compact_scales: bool,
}

fn build_compact_scales(block_scales: &[Dy]) -> (Vec<i64>, Vec<i16>, bool) {
    let ok = block_scales.iter().all(|&d| {
        fits_dy64(d) && d.e >= (i16::MIN as i32) && d.e <= (i16::MAX as i32)
    });
    if !ok {
        return (Vec::new(), Vec::new(), false);
    }
    let mut sm = Vec::with_capacity(block_scales.len());
    let mut se = Vec::with_capacity(block_scales.len());
    for &d in block_scales {
        sm.push(d.m as i64);
        se.push(d.e as i16);
    }
    (sm, se, true)
}

impl CodedLinear {
    /// Construct a single-group (`RowFloat`) `CodedLinear`.
    pub fn from_symbols(
        symbols: &[Symbol],
        rows: usize,
        chunks: usize,
        tail_len: u8,
        row_scale: Vec<Dy>,
    ) -> Self {
        Self::from_grouped_symbols(symbols, rows, chunks, chunks, tail_len, row_scale, None)
    }

    /// Construct a grouped (`RowFloat` or `G128+RHT64`) `CodedLinear` from row-major `symbols`
    /// (`[rows * chunks]`) and row-major `row_major_scales` (`[rows * num_groups]`).
    pub fn from_grouped_symbols(
        symbols: &[Symbol],
        rows: usize,
        chunks: usize,
        group_chunks: usize,
        tail_len: u8,
        row_major_scales: Vec<Dy>,
        rht64_mask: Option<u64>,
    ) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        assert_eq!(chunks % group_chunks, 0);
        let num_groups = chunks / group_chunks;
        assert_eq!(row_major_scales.len(), rows * num_groups);

        let n_blocks = (rows + 63) / 64;
        let fields = cdp_fields(tail_len);
        let g_blk_stride = group_chunks * fields * 64;
        let mut block_code = vec![0u8; n_blocks * num_groups * g_blk_stride];
        let mut block_scales = vec![Dy::ZERO; n_blocks * num_groups * 64];

        if num_groups == 1 {
            let mat = CodedPermuteMatrix::from_symbols(symbols, rows, chunks, tail_len);
            block_code.copy_from_slice(&mat.code);
            for r in 0..rows {
                let b = r / 64;
                let lane = r % 64;
                block_scales[b * 64 + lane] = row_major_scales[r];
            }
        } else {
            let mut g_syms = vec![Symbol::ZERO; rows * group_chunks];
            for g in 0..num_groups {
                let c0 = g * group_chunks;
                for r in 0..rows {
                    g_syms[r * group_chunks..(r + 1) * group_chunks]
                        .copy_from_slice(&symbols[r * chunks + c0..r * chunks + c0 + group_chunks]);
                    let b = r / 64;
                    let lane = r % 64;
                    block_scales[(b * num_groups + g) * 64 + lane] =
                        row_major_scales[r * num_groups + g];
                }
                let mat = CodedPermuteMatrix::from_symbols(&g_syms, rows, group_chunks, tail_len);
                for b in 0..n_blocks {
                    let src = &mat.code[b * g_blk_stride..(b + 1) * g_blk_stride];
                    let dst_off = (b * num_groups + g) * g_blk_stride;
                    block_code[dst_off..dst_off + g_blk_stride].copy_from_slice(src);
                }
            }
        }
        let (scale_m, scale_e, use_compact_scales) = build_compact_scales(&block_scales);
        Self {
            rows,
            chunks,
            group_chunks,
            num_groups,
            n_blocks,
            tail_len,
            fields,
            rht64_mask,
            table: CdpTable::build(tail_len),
            htwist_k_bits: None,
            htwist_table: None,
            etwist_tail_len: None,
            etwist_table: None,
            block_code,
            block_scales,
            scale_m,
            scale_e,
            use_compact_scales,
        }
    }

    /// Construct a grouped (`RowFloat` or `G128+RHT64`) 0-float `CodedLinear` directly from
    /// `E-Twist` `E8`-glued symbols (`Td-e2` at `tail_len = 2` or `Td-e3` at `tail_len = 3`)
    /// with exact native wire-rate bit-packed storage (`2.500 / 3.000 bpw` payload, `2.625 / 3.125 bpw`
    /// with G128 scales, 0% RAM expansion) and exact `Dy` scales.
    pub fn from_grouped_etwist_symbols(
        symbols: &[Symbol],
        rows: usize,
        chunks: usize,
        group_chunks: usize,
        tail_len: u8,
        row_major_scales: Vec<Dy>,
        rht64_mask: Option<u64>,
    ) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        assert_eq!(chunks % group_chunks, 0);
        assert!(
            tail_len == 2 || tail_len == 3,
            "E-Twist CodedLinear supports tail_len 2 or 3 (got {tail_len})"
        );
        let num_groups = chunks / group_chunks;
        assert_eq!(row_major_scales.len(), rows * num_groups);

        let n_blocks = (rows + 63) / 64;
        let n_pairs = (group_chunks + 1) / 2;
        let pbytes = etwist_coded_pair_bytes(tail_len);
        let g_blk_stride = n_pairs * pbytes;
        let mut block_code = vec![0u8; n_blocks * num_groups * g_blk_stride];
        let mut block_scales = vec![Dy::ZERO; n_blocks * num_groups * 64];

        if num_groups == 1 {
            let packed = pack_etwist_coded_blocks_from_symbols(symbols, rows, chunks, tail_len);
            block_code.copy_from_slice(&packed);
            for r in 0..rows {
                let b = r / 64;
                let lane = r % 64;
                block_scales[b * 64 + lane] = row_major_scales[r];
            }
        } else {
            let mut g_syms = vec![Symbol::ZERO; rows * group_chunks];
            for g in 0..num_groups {
                let c0 = g * group_chunks;
                for r in 0..rows {
                    g_syms[r * group_chunks..(r + 1) * group_chunks]
                        .copy_from_slice(&symbols[r * chunks + c0..r * chunks + c0 + group_chunks]);
                    let b = r / 64;
                    let lane = r % 64;
                    block_scales[(b * num_groups + g) * 64 + lane] =
                        row_major_scales[r * num_groups + g];
                }
                let packed = pack_etwist_coded_blocks_from_symbols(&g_syms, rows, group_chunks, tail_len);
                for b in 0..n_blocks {
                    let src = &packed[b * g_blk_stride..(b + 1) * g_blk_stride];
                    let dst_off = (b * num_groups + g) * g_blk_stride;
                    block_code[dst_off..dst_off + g_blk_stride].copy_from_slice(src);
                }
            }
        }
        let (scale_m, scale_e, use_compact_scales) = build_compact_scales(&block_scales);
        Self {
            rows,
            chunks,
            group_chunks,
            num_groups,
            n_blocks,
            tail_len,
            fields: 1,
            rht64_mask,
            table: CdpTable::build(tail_len),
            htwist_k_bits: None,
            htwist_table: None,
            etwist_tail_len: Some(tail_len),
            etwist_table: Some(ETwistCdpTable::shared(tail_len)),
            block_code,
            block_scales,
            scale_m,
            scale_e,
            use_compact_scales,
        }
    }

    /// Construct a bit-packed `E-Twist` `CodedLinear` from group-major raw code vectors (`.fsc3` v4
    /// zero-repack load), transposing into cache-contiguous block-major layout.
    pub fn from_raw_etwist_groups(
        rows: usize,
        chunks: usize,
        group_chunks: usize,
        tail_len: u8,
        rht64_mask: Option<u64>,
        group_codes: Vec<Vec<u8>>,
        group_scales: Vec<Dy>,
    ) -> Result<Self, String> {
        if tail_len != 2 && tail_len != 3 {
            return Err(format!("invalid E-Twist tail_len {tail_len} (expected 2 or 3)"));
        }
        let num_groups = chunks / group_chunks;
        if group_codes.len() != num_groups {
            return Err(format!(
                "E-Twist CodedLinear group_codes len {} != num_groups {num_groups}",
                group_codes.len()
            ));
        }
        if group_scales.len() != num_groups * rows {
            return Err(format!(
                "E-Twist CodedLinear group_scales len {} != {}",
                group_scales.len(),
                num_groups * rows
            ));
        }
        let n_blocks = (rows + 63) / 64;
        let g_blk_stride = ((group_chunks + 1) / 2) * etwist_coded_pair_bytes(tail_len);
        let expected = n_blocks * g_blk_stride;
        for (g, code) in group_codes.iter().enumerate() {
            if code.len() != expected {
                return Err(format!(
                    "E-Twist CodedLinear group {g} code len mismatch: got {}, expected {expected}",
                    code.len()
                ));
            }
        }
        let mut block_scales = vec![Dy::ZERO; n_blocks * num_groups * 64];
        for g in 0..num_groups {
            let src_s = &group_scales[g * rows..(g + 1) * rows];
            for b in 0..n_blocks {
                let first = b * 64;
                let hi = (rows - first).min(64);
                let dst = (b * num_groups + g) * 64;
                block_scales[dst..dst + hi].copy_from_slice(&src_s[first..first + hi]);
            }
        }
        let block_code = if num_groups == 1 {
            group_codes.into_iter().next().unwrap()
        } else {
            let mut bc = vec![0u8; n_blocks * num_groups * g_blk_stride];
            for b in 0..n_blocks {
                let src_off = b * g_blk_stride;
                let dst_b = b * num_groups * g_blk_stride;
                for g in 0..num_groups {
                    let dst_off = dst_b + g * g_blk_stride;
                    bc[dst_off..dst_off + g_blk_stride]
                        .copy_from_slice(&group_codes[g][src_off..src_off + g_blk_stride]);
                }
            }
            bc
        };
        let (scale_m, scale_e, use_compact_scales) = build_compact_scales(&block_scales);
        Ok(Self {
            rows,
            chunks,
            group_chunks,
            num_groups,
            n_blocks,
            tail_len,
            fields: 1,
            rht64_mask,
            table: CdpTable::build(tail_len),
            htwist_k_bits: None,
            htwist_table: None,
            etwist_tail_len: Some(tail_len),
            etwist_table: Some(ETwistCdpTable::shared(tail_len)),
            block_code,
            block_scales,
            scale_m,
            scale_e,
            use_compact_scales,
        })
    }

    /// Construct a grouped (`RowFloat` or `G128+RHT64`) 0-float `CodedLinear` directly from
    /// `H-Twist` symbols (`k_bits ∈ {2, 3, 4}`) with exact native bit-packed storage
    /// (`2.25 / 3.25 / 4.25 bpw`) and exact `Dy` scales.
    pub fn from_grouped_htwist_symbols(
        symbols: &[HTwistSymbol],
        rows: usize,
        chunks: usize,
        group_chunks: usize,
        k_bits: u8,
        row_major_scales: Vec<Dy>,
        rht64_mask: Option<u64>,
    ) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        assert_eq!(chunks % group_chunks, 0);
        assert!((2..=4).contains(&k_bits), "H-Twist CodedLinear supports k_bits in 2..=4");
        let num_groups = chunks / group_chunks;
        assert_eq!(row_major_scales.len(), rows * num_groups);

        let n_blocks = (rows + 63) / 64;
        let cbytes = htwist_coded_chunk_bytes(k_bits);
        let g_blk_stride = group_chunks * cbytes;
        let mut block_code = vec![0u8; n_blocks * num_groups * g_blk_stride];
        let mut block_scales = vec![Dy::ZERO; n_blocks * num_groups * 64];

        if num_groups == 1 {
            let packed = pack_htwist_coded_blocks(symbols, rows, chunks, k_bits);
            block_code.copy_from_slice(&packed);
            for r in 0..rows {
                let b = r / 64;
                let lane = r % 64;
                block_scales[b * 64 + lane] = row_major_scales[r];
            }
        } else {
            let mut g_syms = vec![HTwistSymbol::default(); rows * group_chunks];
            for g in 0..num_groups {
                let c0 = g * group_chunks;
                for r in 0..rows {
                    g_syms[r * group_chunks..(r + 1) * group_chunks]
                        .copy_from_slice(&symbols[r * chunks + c0..r * chunks + c0 + group_chunks]);
                    let b = r / 64;
                    let lane = r % 64;
                    block_scales[(b * num_groups + g) * 64 + lane] =
                        row_major_scales[r * num_groups + g];
                }
                let packed = pack_htwist_coded_blocks(&g_syms, rows, group_chunks, k_bits);
                for b in 0..n_blocks {
                    let src = &packed[b * g_blk_stride..(b + 1) * g_blk_stride];
                    let dst_off = (b * num_groups + g) * g_blk_stride;
                    block_code[dst_off..dst_off + g_blk_stride].copy_from_slice(src);
                }
            }
        }
        let (scale_m, scale_e, use_compact_scales) = build_compact_scales(&block_scales);
        Self {
            rows,
            chunks,
            group_chunks,
            num_groups,
            n_blocks,
            tail_len: 0,
            fields: 1,
            rht64_mask,
            table: CdpTable::build(0),
            htwist_k_bits: Some(k_bits),
            htwist_table: Some(HTwistCdpTable::build()),
            etwist_tail_len: None,
            etwist_table: None,
            block_code,
            block_scales,
            scale_m,
            scale_e,
            use_compact_scales,
        }
    }

    /// Construct a grouped 0-float `CodedLinear` directly from `Td-24` (`F24-6`) 6-bit indices
    /// (`0..64`), mapping every `F24_LUT[idx]` bit-for-bit into a `tail_len = 0` Hurwitz `Symbol`.
    pub fn from_grouped_f24_indices(
        indices: &[u8],
        rows: usize,
        chunks: usize,
        group_chunks: usize,
        row_major_scales: Vec<Dy>,
        rht64_mask: Option<u64>,
    ) -> Self {
        let syms: Vec<Symbol> = indices
            .iter()
            .map(|&idx| {
                CodedNumeral::from_f24_index(idx)
                    .to_symbol()
                    .expect("F24_LUT numeral always has octave < 4")
            })
            .collect();
        // Note: CodedNumeral::from_f24_index encodes `2 * F24_LUT[idx]`, whereas
        // `Symbol::decode_w` returns `2 * V`, so `sym.decode_w() == 2 * F24_LUT[idx]`.
        // Adjust scales by `2^-1` so `sym.decode_w() * scale_adj == F24_LUT[idx] * scale`!
        let adj_scales: Vec<Dy> = row_major_scales
            .into_iter()
            .map(|s| if s.is_zero() { Dy::ZERO } else { Dy::raw(s.m, s.e - 1) })
            .collect();
        Self::from_grouped_symbols(&syms, rows, chunks, group_chunks, 0, adj_scales, rht64_mask)
    }

    /// Convenience constructor from integer power-of-two exponents `W = decode_w * 2^{exp - 1}`.
    pub fn from_symbols_pow2(
        symbols: &[Symbol],
        rows: usize,
        chunks: usize,
        tail_len: u8,
        row_exp: Vec<i32>,
    ) -> Self {
        let row_scale = row_exp.into_iter().map(|e| Dy::raw(1, e - 1)).collect();
        Self::from_symbols(symbols, rows, chunks, tail_len, row_scale)
    }

    /// Construct from group-major raw code vectors (`.fsc3` v4 format), transposing into
    /// cache-contiguous block-major layout `[n_blocks][num_groups][group_chunks * fields * 64]`.
    pub fn from_raw_groups(
        rows: usize,
        chunks: usize,
        group_chunks: usize,
        tail_len: u8,
        rht64_mask: Option<u64>,
        group_codes: Vec<Vec<u8>>,
        group_scales: Vec<Dy>,
    ) -> Result<Self, String> {
        if tail_len > 4 {
            return Err(format!("invalid tail_len {tail_len} (expected 0..=4)"));
        }
        let num_groups = chunks / group_chunks;
        if group_codes.len() != num_groups {
            return Err(format!(
                "CodedLinear group_codes len {} != num_groups {num_groups}",
                group_codes.len()
            ));
        }
        if group_scales.len() != num_groups * rows {
            return Err(format!(
                "CodedLinear group_scales len {} != {}",
                group_scales.len(),
                num_groups * rows
            ));
        }
        let n_blocks = (rows + 63) / 64;
        let fields = cdp_fields(tail_len);
        let g_blk_stride = group_chunks * fields * 64;
        let expected = n_blocks * g_blk_stride;
        for (g, code) in group_codes.iter().enumerate() {
            if code.len() != expected {
                return Err(format!(
                    "CodedLinear group {g} code len mismatch: got {}, expected {expected}",
                    code.len()
                ));
            }
        }
        let mut block_scales = vec![Dy::ZERO; n_blocks * num_groups * 64];
        for g in 0..num_groups {
            let src_s = &group_scales[g * rows..(g + 1) * rows];
            for b in 0..n_blocks {
                let first = b * 64;
                let hi = (rows - first).min(64);
                let dst = (b * num_groups + g) * 64;
                block_scales[dst..dst + hi].copy_from_slice(&src_s[first..first + hi]);
            }
        }
        let block_code = if num_groups == 1 {
            group_codes.into_iter().next().unwrap()
        } else {
            let mut bc = vec![0u8; n_blocks * num_groups * g_blk_stride];
            for b in 0..n_blocks {
                let src_off = b * g_blk_stride;
                let dst_b = b * num_groups * g_blk_stride;
                for g in 0..num_groups {
                    let dst_off = dst_b + g * g_blk_stride;
                    bc[dst_off..dst_off + g_blk_stride]
                        .copy_from_slice(&group_codes[g][src_off..src_off + g_blk_stride]);
                }
            }
            bc
        };
        let (scale_m, scale_e, use_compact_scales) = build_compact_scales(&block_scales);
        Ok(Self {
            rows,
            chunks,
            group_chunks,
            num_groups,
            n_blocks,
            tail_len,
            fields,
            rht64_mask,
            table: CdpTable::build(tail_len),
            htwist_k_bits: None,
            htwist_table: None,
            etwist_tail_len: None,
            etwist_table: None,
            block_code,
            block_scales,
            scale_m,
            scale_e,
            use_compact_scales,
        })
    }

    #[inline]
    pub fn group_block_stride(&self) -> usize {
        if let Some(k) = self.htwist_k_bits {
            self.group_chunks * htwist_coded_chunk_bytes(k)
        } else if let Some(t) = self.etwist_tail_len {
            ((self.group_chunks + 1) / 2) * etwist_coded_pair_bytes(t)
        } else {
            self.group_chunks * self.fields * 64
        }
    }

    #[inline(always)]
    fn dispatch_block_single(&self, slice: &[u8], plan: &CdpTilePlan, acc: &mut [i64], hi: usize) {
        if let Some(k) = self.htwist_k_bits {
            let tbl = self.htwist_table.as_ref().unwrap();
            run_htwist_block_single_plan_overwrite(slice, k, plan, tbl, acc, hi);
        } else if let Some(tbl) = self.etwist_table {
            run_etwist_block_single_plan_overwrite(slice, plan, tbl, acc, hi);
        } else if self.tail_len == 4 {
            run_raw_block_t4_single_overwrite(slice, plan, &self.table, acc, hi);
        } else {
            run_raw_block_single_plan_overwrite(slice, plan, &self.table, acc, hi);
        }
    }

    #[inline(always)]
    fn dispatch_half_block_single(
        &self,
        slice: &[u8],
        half_idx: usize,
        plan: &CdpTilePlan,
        acc: &mut [i64],
        hi: usize,
    ) {
        if let Some(k) = self.htwist_k_bits {
            let tbl = self.htwist_table.as_ref().unwrap();
            run_htwist_half_block_single_plan_overwrite(slice, k, half_idx, plan, tbl, acc, hi);
        } else if let Some(tbl) = self.etwist_table {
            run_etwist_half_block_single_plan_overwrite(slice, half_idx, plan, tbl, acc, hi);
        } else if self.tail_len == 4 {
            run_raw_half_block_t4_single_overwrite(slice, half_idx, plan, &self.table, acc, hi);
        } else {
            run_raw_half_block_single_plan_overwrite(slice, half_idx, plan, &self.table, acc, hi);
        }
    }

    #[inline(always)]
    fn dispatch_block_plans(
        &self,
        slice: &[u8],
        plans: &[CdpTilePlan],
        acc: &mut [i64],
        hi: usize,
    ) {
        if let Some(k) = self.htwist_k_bits {
            let tbl = self.htwist_table.as_ref().unwrap();
            run_htwist_block_with_plans_overwrite(slice, k, plans, tbl, acc, hi);
        } else if let Some(tbl) = self.etwist_table {
            run_etwist_block_with_plans_overwrite(slice, plans, tbl, acc, hi);
        } else {
            run_raw_block_with_plans_overwrite(slice, plans, &self.table, acc, hi);
        }
    }

    /// Reconstruct group-major `group_scales[g * rows + r]` for `.fsc3` v4 serialization.
    pub fn export_group_scales(&self) -> Vec<Dy> {
        let mut out = vec![Dy::ZERO; self.num_groups * self.rows];
        for g in 0..self.num_groups {
            for b in 0..self.n_blocks {
                let first = b * 64;
                let hi = (self.rows - first).min(64);
                let src = (b * self.num_groups + g) * 64;
                out[g * self.rows + first..g * self.rows + first + hi]
                    .copy_from_slice(&self.block_scales[src..src + hi]);
            }
        }
        out
    }

    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.block_code.len()
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        self.weight_bytes() + self.num_groups * self.rows * 2
    }

    /// Build per-group `CdpTilePlan`s and shifts once for a [`CodedInput`].
    #[inline]
    pub fn build_input_plans(&self, inp: &CodedInput) -> (Vec<Vec<CdpTilePlan>>, Vec<i32>) {
        debug_assert_eq!(inp.group_chunks, self.group_chunks);
        debug_assert_eq!(inp.groups.len(), self.num_groups);
        debug_assert_eq!(inp.rht64_mask, self.rht64_mask);
        let mut group_plans = Vec::with_capacity(self.num_groups);
        let mut group_shifts = Vec::with_capacity(self.num_groups);
        for g in 0..self.num_groups {
            let (ref em, act_shift) = inp.groups[g];
            group_plans.push(
                build_plans_for_terms_with_table(&self.table, &em.terms, self.group_chunks)
                    .expect("CodedLinear::build_input_plans"),
            );
            group_shifts.push(act_shift - 1);
        }
        (group_plans, group_shifts)
    }

    /// Build flat per-group single-tile `CdpTilePlan`s (zero inner `Vec` allocs when `group_chunks <= 256`).
    #[inline]
    fn build_flat_input_plans(&self, inp: &CodedInput) -> (Vec<CdpTilePlan>, Vec<i32>) {
        debug_assert_eq!(inp.group_chunks, self.group_chunks);
        debug_assert_eq!(inp.groups.len(), self.num_groups);
        debug_assert!(self.group_chunks <= twindragon_core::CDP_TILE);
        let mut group_plans = Vec::with_capacity(self.num_groups);
        let mut group_shifts = Vec::with_capacity(self.num_groups);
        for g in 0..self.num_groups {
            let (ref em, act_shift) = inp.groups[g];
            group_plans.push(
                build_single_tile_plan_for_terms(&self.table, &em.terms, self.group_chunks)
                    .expect("CodedLinear::build_flat_input_plans"),
            );
            group_shifts.push(act_shift - 1);
        }
        (group_plans, group_shifts)
    }

    /// Evaluate a single 64-row block `b` against flat single-tile plans into `(out_m, out_e)`.
    #[inline]
    fn eval_block_flat_dy64(
        &self,
        b: usize,
        group_plans: &[CdpTilePlan],
        group_shifts: &[i32],
        acc: &mut [i64; 64],
        out_m: &mut [i64; 64],
        out_e: &mut [i32; 64],
        hi: usize,
    ) {
        let g_stride = self.group_block_stride();
        let blk_code_base = b * self.num_groups * g_stride;
        let blk_scale_base = b * self.num_groups * 64;
        self.dispatch_block_single(
            &self.block_code[blk_code_base..blk_code_base + g_stride],
            &group_plans[0],
            &mut acc[..hi],
            hi,
        );
        let shift0 = group_shifts[0];
        let sm0 = &self.scale_m[blk_scale_base..blk_scale_base + hi];
        let se0 = &self.scale_e[blk_scale_base..blk_scale_base + hi];
        for lane in 0..hi {
            let (m, e) = scale_acc_dy64_lt111(acc[lane], shift0, sm0[lane], se0[lane] as i32);
            out_m[lane] = m;
            out_e[lane] = e;
        }
        for g in 1..self.num_groups {
            let off = blk_code_base + g * g_stride;
            self.dispatch_block_single(
                &self.block_code[off..off + g_stride],
                &group_plans[g],
                &mut acc[..hi],
                hi,
            );
            let shift = group_shifts[g];
            let s_off = blk_scale_base + g * 64;
            let sm = &self.scale_m[s_off..s_off + hi];
            let se = &self.scale_e[s_off..s_off + hi];
            let mut lane = 0usize;
            while lane + 2 <= hi {
                let (tm0, te0) = scale_acc_dy64_lt111(acc[lane], shift, sm[lane], se[lane] as i32);
                let (tm1, te1) =
                    scale_acc_dy64_lt111(acc[lane + 1], shift, sm[lane + 1], se[lane + 1] as i32);
                let (nm0, ne0) = add_dy64(out_m[lane], out_e[lane], tm0, te0);
                let (nm1, ne1) = add_dy64(out_m[lane + 1], out_e[lane + 1], tm1, te1);
                out_m[lane] = nm0;
                out_e[lane] = ne0;
                out_m[lane + 1] = nm1;
                out_e[lane + 1] = ne1;
                lane += 2;
            }
            if lane < hi {
                let (tm, te) = scale_acc_dy64_lt111(acc[lane], shift, sm[lane], se[lane] as i32);
                let (nm, ne) = add_dy64(out_m[lane], out_e[lane], tm, te);
                out_m[lane] = nm;
                out_e[lane] = ne;
            }
        }
    }

    /// Evaluate a single 32-row half (`half_idx ∈ {0, 1}`) of block `b` into `(out_m, out_e)`.
    #[inline]
    fn eval_half_block_flat_dy64(
        &self,
        b: usize,
        half_idx: usize,
        group_plans: &[CdpTilePlan],
        group_shifts: &[i32],
        acc: &mut [i64; 32],
        out_m: &mut [i64; 32],
        out_e: &mut [i32; 32],
        hi: usize,
    ) {
        let g_stride = self.group_block_stride();
        let blk_code_base = b * self.num_groups * g_stride;
        let blk_scale_base = b * self.num_groups * 64 + half_idx * 32;
        self.dispatch_half_block_single(
            &self.block_code[blk_code_base..blk_code_base + g_stride],
            half_idx,
            &group_plans[0],
            &mut acc[..hi],
            hi,
        );
        let shift0 = group_shifts[0];
        let sm0 = &self.scale_m[blk_scale_base..blk_scale_base + hi];
        let se0 = &self.scale_e[blk_scale_base..blk_scale_base + hi];
        for lane in 0..hi {
            let (m, e) = scale_acc_dy64_lt111(acc[lane], shift0, sm0[lane], se0[lane] as i32);
            out_m[lane] = m;
            out_e[lane] = e;
        }
        for g in 1..self.num_groups {
            let off = blk_code_base + g * g_stride;
            self.dispatch_half_block_single(
                &self.block_code[off..off + g_stride],
                half_idx,
                &group_plans[g],
                &mut acc[..hi],
                hi,
            );
            let shift = group_shifts[g];
            let s_off = blk_scale_base + g * 64;
            let sm = &self.scale_m[s_off..s_off + hi];
            let se = &self.scale_e[s_off..s_off + hi];
            let mut lane = 0usize;
            while lane + 2 <= hi {
                let (tm0, te0) = scale_acc_dy64_lt111(acc[lane], shift, sm[lane], se[lane] as i32);
                let (tm1, te1) =
                    scale_acc_dy64_lt111(acc[lane + 1], shift, sm[lane + 1], se[lane + 1] as i32);
                let (nm0, ne0) = add_dy64(out_m[lane], out_e[lane], tm0, te0);
                let (nm1, ne1) = add_dy64(out_m[lane + 1], out_e[lane + 1], tm1, te1);
                out_m[lane] = nm0;
                out_e[lane] = ne0;
                out_m[lane + 1] = nm1;
                out_e[lane + 1] = ne1;
                lane += 2;
            }
            if lane < hi {
                let (tm, te) = scale_acc_dy64_lt111(acc[lane], shift, sm[lane], se[lane] as i32);
                let (nm, ne) = add_dy64(out_m[lane], out_e[lane], tm, te);
                out_m[lane] = nm;
                out_e[lane] = ne;
            }
        }
    }

    /// Evaluate a single 32-row half (`half_idx ∈ {0, 1}`) of block `b` against flat plans.
    #[inline]
    fn eval_half_block_flat_into(
        &self,
        b: usize,
        half_idx: usize,
        group_plans: &[CdpTilePlan],
        group_shifts: &[i32],
        acc: &mut [i64; 32],
        out_half: &mut [Dy],
        hi: usize,
    ) {
        if self.use_compact_scales {
            let mut out_m = [0i64; 32];
            let mut out_e = [0i32; 32];
            self.eval_half_block_flat_dy64(
                b,
                half_idx,
                group_plans,
                group_shifts,
                acc,
                &mut out_m,
                &mut out_e,
                hi,
            );
            for lane in 0..hi {
                out_half[lane] = Dy::raw(out_m[lane] as i128, out_e[lane]);
            }
            return;
        }
        let g_stride = self.group_block_stride();
        let blk_code_base = b * self.num_groups * g_stride;
        let blk_scale_base = b * self.num_groups * 64 + half_idx * 32;
        self.dispatch_half_block_single(
            &self.block_code[blk_code_base..blk_code_base + g_stride],
            half_idx,
            &group_plans[0],
            &mut acc[..hi],
            hi,
        );
        let shift0 = group_shifts[0];
        let gs0 = &self.block_scales[blk_scale_base..blk_scale_base + hi];
        for lane in 0..hi {
            out_half[lane] = scale_acc_dy(acc[lane], shift0, gs0[lane]);
        }
        for g in 1..self.num_groups {
            let off = blk_code_base + g * g_stride;
            self.dispatch_half_block_single(
                &self.block_code[off..off + g_stride],
                half_idx,
                &group_plans[g],
                &mut acc[..hi],
                hi,
            );
            let shift = group_shifts[g];
            let s_off = blk_scale_base + g * 64;
            let gs = &self.block_scales[s_off..s_off + hi];
            for lane in 0..hi {
                let term = scale_acc_dy(acc[lane], shift, gs[lane]);
                if !term.is_zero() {
                    out_half[lane] = out_half[lane].add(term);
                }
            }
        }
    }

    #[inline]
    fn eval_block_flat_into(
        &self,
        b: usize,
        group_plans: &[CdpTilePlan],
        group_shifts: &[i32],
        acc: &mut [i64; 64],
        out_blk: &mut [Dy],
        hi: usize,
    ) {
        if self.use_compact_scales {
            let mut out_m = [0i64; 64];
            let mut out_e = [0i32; 64];
            self.eval_block_flat_dy64(b, group_plans, group_shifts, acc, &mut out_m, &mut out_e, hi);
            for lane in 0..hi {
                out_blk[lane] = Dy::raw(out_m[lane] as i128, out_e[lane]);
            }
            return;
        }
        let g_stride = self.group_block_stride();
        let blk_code_base = b * self.num_groups * g_stride;
        let blk_scale_base = b * self.num_groups * 64;
        self.dispatch_block_single(
            &self.block_code[blk_code_base..blk_code_base + g_stride],
            &group_plans[0],
            &mut acc[..hi],
            hi,
        );
        let shift0 = group_shifts[0];
        let gs0 = &self.block_scales[blk_scale_base..blk_scale_base + hi];
        for lane in 0..hi {
            out_blk[lane] = scale_acc_dy(acc[lane], shift0, gs0[lane]);
        }
        for g in 1..self.num_groups {
            let off = blk_code_base + g * g_stride;
            self.dispatch_block_single(
                &self.block_code[off..off + g_stride],
                &group_plans[g],
                &mut acc[..hi],
                hi,
            );
            let shift = group_shifts[g];
            let s_off = blk_scale_base + g * 64;
            let gs = &self.block_scales[s_off..s_off + hi];
            for lane in 0..hi {
                let term = scale_acc_dy(acc[lane], shift, gs[lane]);
                if !term.is_zero() {
                    out_blk[lane] = out_blk[lane].add(term);
                }
            }
        }
    }

    /// Evaluate a single 64-row block `b` into compact `(out_m[..hi], out_e[..hi])` arrays
    /// (requires `self.use_compact_scales == true`, 100% bit-exact to `eval_block_into`).
    #[inline]
    fn eval_block_dy64(
        &self,
        b: usize,
        group_plans: &[Vec<CdpTilePlan>],
        group_shifts: &[i32],
        acc: &mut [i64; 64],
        out_m: &mut [i64; 64],
        out_e: &mut [i32; 64],
        hi: usize,
    ) {
        let g_stride = self.group_block_stride();
        let blk_code_base = b * self.num_groups * g_stride;
        let blk_scale_base = b * self.num_groups * 64;
        self.dispatch_block_plans(
            &self.block_code[blk_code_base..blk_code_base + g_stride],
            &group_plans[0],
            &mut acc[..hi],
            hi,
        );
        let shift0 = group_shifts[0];
        let sm0 = &self.scale_m[blk_scale_base..blk_scale_base + hi];
        let se0 = &self.scale_e[blk_scale_base..blk_scale_base + hi];
        for lane in 0..hi {
            let (m, e) = scale_acc_dy64(acc[lane], shift0, sm0[lane], se0[lane] as i32);
            out_m[lane] = m;
            out_e[lane] = e;
        }
        for g in 1..self.num_groups {
            let off = blk_code_base + g * g_stride;
            self.dispatch_block_plans(
                &self.block_code[off..off + g_stride],
                &group_plans[g],
                &mut acc[..hi],
                hi,
            );
            let shift = group_shifts[g];
            let s_off = blk_scale_base + g * 64;
            let sm = &self.scale_m[s_off..s_off + hi];
            let se = &self.scale_e[s_off..s_off + hi];
            for lane in 0..hi {
                let (tm, te) = scale_acc_dy64(acc[lane], shift, sm[lane], se[lane] as i32);
                let (nm, ne) = add_dy64(out_m[lane], out_e[lane], tm, te);
                out_m[lane] = nm;
                out_e[lane] = ne;
            }
        }
    }

    /// Evaluate a single 64-row block `b` (with `hi <= 64` live rows) into `out_blk[..hi]`
    /// (caller does NOT need to zero `out_blk`; it is overwritten).
    #[inline]
    fn eval_block_into(
        &self,
        b: usize,
        group_plans: &[Vec<CdpTilePlan>],
        group_shifts: &[i32],
        acc: &mut [i64; 64],
        out_blk: &mut [Dy],
        hi: usize,
    ) {
        if self.use_compact_scales {
            let mut out_m = [0i64; 64];
            let mut out_e = [0i32; 64];
            self.eval_block_dy64(b, group_plans, group_shifts, acc, &mut out_m, &mut out_e, hi);
            for lane in 0..hi {
                out_blk[lane] = Dy::raw(out_m[lane] as i128, out_e[lane]);
            }
            return;
        }
        let g_stride = self.group_block_stride();
        let blk_code_base = b * self.num_groups * g_stride;
        let blk_scale_base = b * self.num_groups * 64;
        self.dispatch_block_plans(
            &self.block_code[blk_code_base..blk_code_base + g_stride],
            &group_plans[0],
            &mut acc[..hi],
            hi,
        );
        let shift0 = group_shifts[0];
        let gs0 = &self.block_scales[blk_scale_base..blk_scale_base + hi];
        for lane in 0..hi {
            out_blk[lane] = scale_acc_dy(acc[lane], shift0, gs0[lane]);
        }
        for g in 1..self.num_groups {
            let off = blk_code_base + g * g_stride;
            self.dispatch_block_plans(
                &self.block_code[off..off + g_stride],
                &group_plans[g],
                &mut acc[..hi],
                hi,
            );
            let shift = group_shifts[g];
            let s_off = blk_scale_base + g * 64;
            let gs = &self.block_scales[s_off..s_off + hi];
            for lane in 0..hi {
                let term = scale_acc_dy(acc[lane], shift, gs[lane]);
                if !term.is_zero() {
                    out_blk[lane] = out_blk[lane].add(term);
                }
            }
        }
    }

    /// Single-group (`RowFloat`, `rht64_mask == None`) forward pass from pre-emitted `CodedTerm`s.
    pub fn forward_terms(&self, terms: &[CodedTerm], act_shift: i32) -> Vec<Dy> {
        self.forward_terms_par(terms, act_shift, 1)
    }

    /// Single-group (`RowFloat`) parallel forward pass from pre-emitted `CodedTerm`s.
    pub fn forward_terms_par(
        &self,
        terms: &[CodedTerm],
        act_shift: i32,
        threads: usize,
    ) -> Vec<Dy> {
        assert_eq!(self.num_groups, 1, "use forward_input_par for grouped CodedLinear");
        let plans = build_plans_for_terms_with_table(&self.table, terms, self.chunks)
            .expect("CodedLinear::forward_terms_par");
        let g_plans = [plans];
        let g_shifts = [act_shift - 1];
        let mut y = vec![Dy::ZERO; self.rows];
        let t = threads.max(1).min(self.n_blocks.max(1));
        if t == 1 || self.n_blocks <= 1 {
            let mut acc = [0i64; 64];
            for b in 0..self.n_blocks {
                let first = b * 64;
                let hi = (self.rows - first).min(64);
                self.eval_block_into(b, &g_plans, &g_shifts, &mut acc, &mut y[first..first + hi], hi);
            }
            return y;
        }
        parallel_for_mut(&mut y, 64, t, |r0, r1, y_chunk| {
            let b0 = r0 / 64;
            let b1 = (r1 + 63) / 64;
            let mut acc = [0i64; 64];
            for b in b0..b1 {
                let first = b * 64;
                let local_off = (b - b0) * 64;
                let hi = (r1 - first).min(64);
                self.eval_block_into(
                    b,
                    &g_plans,
                    &g_shifts,
                    &mut acc,
                    &mut y_chunk[local_off..local_off + hi],
                    hi,
                );
            }
        });
        y
    }

    /// General grouped (`RowFloat` OR `G128+RHT64`) parallel forward pass from a [`CodedInput`].
    pub fn forward_input_par(&self, inp: &CodedInput, threads: usize) -> Vec<Dy> {
        if self.num_groups == 1 {
            return self.forward_terms_par(&inp.groups[0].0.terms, inp.groups[0].1, threads);
        }
        let mut y = vec![Dy::ZERO; self.rows];
        if self.group_chunks <= twindragon_core::CDP_TILE {
            let (group_plans, group_shifts) = self.build_flat_input_plans(inp);
            let t = threads.max(1);
            if t == 1 || self.n_blocks <= 1 {
                let mut acc = [0i64; 64];
                for b in 0..self.n_blocks {
                    let first = b * 64;
                    let hi = (self.rows - first).min(64);
                    self.eval_block_flat_into(
                        b,
                        &group_plans,
                        &group_shifts,
                        &mut acc,
                        &mut y[first..first + hi],
                        hi,
                    );
                }
                return y;
            }
            // Use 32-row half-block granularity when 64-row blocks leave threads idle
            // (e.g., o_proj & mlp_down have 32 blocks: 64-row uses only 8/10 threads,
            // whereas 32-row uses all 10 threads and runs full 64-row blocks in the interior!).
            let use_half = self.rows % 32 == 0 && self.n_blocks < t * 5 && (self.n_blocks % t) != 0;
            if use_half {
                parallel_for_mut(&mut y, 32, t, |r0, r1, y_chunk| {
                    let mut acc64 = [0i64; 64];
                    let mut acc32 = [0i64; 32];
                    let mut r = r0;
                    while r < r1 {
                        let local = r - r0;
                        if (r & 63) == 0 && r + 64 <= r1 {
                            self.eval_block_flat_into(
                                r / 64,
                                &group_plans,
                                &group_shifts,
                                &mut acc64,
                                &mut y_chunk[local..local + 64],
                                64,
                            );
                            r += 64;
                        } else {
                            let hi = (r1 - r).min(32);
                            self.eval_half_block_flat_into(
                                r / 64,
                                (r / 32) & 1,
                                &group_plans,
                                &group_shifts,
                                &mut acc32,
                                &mut y_chunk[local..local + hi],
                                hi,
                            );
                            r += hi;
                        }
                    }
                });
            } else {
                let t_blk = t.min(self.n_blocks);
                parallel_for_mut(&mut y, 64, t_blk, |r0, r1, y_chunk| {
                    let b0 = r0 / 64;
                    let b1 = (r1 + 63) / 64;
                    let mut acc = [0i64; 64];
                    for b in b0..b1 {
                        let first = b * 64;
                        let local_off = (b - b0) * 64;
                        let hi = (r1 - first).min(64);
                        self.eval_block_flat_into(
                            b,
                            &group_plans,
                            &group_shifts,
                            &mut acc,
                            &mut y_chunk[local_off..local_off + hi],
                            hi,
                        );
                    }
                });
            }
            return y;
        }
        let (group_plans, group_shifts) = self.build_input_plans(inp);
        let t = threads.max(1).min(self.n_blocks.max(1));
        if t == 1 || self.n_blocks <= 1 {
            let mut acc = [0i64; 64];
            for b in 0..self.n_blocks {
                let first = b * 64;
                let hi = (self.rows - first).min(64);
                self.eval_block_into(
                    b,
                    &group_plans,
                    &group_shifts,
                    &mut acc,
                    &mut y[first..first + hi],
                    hi,
                );
            }
            return y;
        }
        parallel_for_mut(&mut y, 64, t, |r0, r1, y_chunk| {
            let b0 = r0 / 64;
            let b1 = (r1 + 63) / 64;
            let mut acc = [0i64; 64];
            for b in b0..b1 {
                let first = b * 64;
                let local_off = (b - b0) * 64;
                let hi = (r1 - first).min(64);
                self.eval_block_into(
                    b,
                    &group_plans,
                    &group_shifts,
                    &mut acc,
                    &mut y_chunk[local_off..local_off + hi],
                    hi,
                );
            }
        });
        y
    }

    /// Fused parallel linear projection + residual add: `x_resid[i] += (W * inp)[i] * resid_mult`
    /// in ONE dispatch with zero output heap allocation and 32-row half-block load balancing!
    pub fn forward_input_add_resid_par(
        &self,
        inp: &CodedInput,
        x_resid: &mut [Dy],
        resid_mult: Dy,
        threads: usize,
    ) {
        assert_eq!(x_resid.len(), self.rows);
        if self.num_groups > 1
            && self.group_chunks <= twindragon_core::CDP_TILE
            && self.use_compact_scales
            && fits_dy64(resid_mult)
        {
            let (group_plans, group_shifts) = self.build_flat_input_plans(inp);
            let is_one = resid_mult == Dy::ONE;
            let rmm = resid_mult.m as i64;
            let rme = resid_mult.e;
            let t = threads.max(1);
            let apply_slice = |dst: &mut [Dy], om: &[i64], oe: &[i32], hi: usize| {
                if is_one {
                    for lane in 0..hi {
                        let a = dst[lane];
                        if fits_dy64(a) {
                            let (nm, ne) = add_dy64(a.m as i64, a.e, om[lane], oe[lane]);
                            dst[lane] = Dy::raw(nm as i128, ne);
                        } else {
                            dst[lane] = a.add(Dy::raw(om[lane] as i128, oe[lane]));
                        }
                    }
                } else {
                    for lane in 0..hi {
                        let a = dst[lane];
                        let (pm, pe) = mul_dy64(om[lane], oe[lane], rmm, rme);
                        if fits_dy64(a) {
                            let (nm, ne) = add_dy64(a.m as i64, a.e, pm, pe);
                            dst[lane] = Dy::raw(nm as i128, ne);
                        } else {
                            dst[lane] = a.add(Dy::raw(pm as i128, pe));
                        }
                    }
                }
            };
            if t == 1 || self.n_blocks <= 1 {
                let mut acc = [0i64; 64];
                let mut om = [0i64; 64];
                let mut oe = [0i32; 64];
                for b in 0..self.n_blocks {
                    let first = b * 64;
                    let hi = (self.rows - first).min(64);
                    self.eval_block_flat_dy64(b, &group_plans, &group_shifts, &mut acc, &mut om, &mut oe, hi);
                    apply_slice(&mut x_resid[first..first + hi], &om, &oe, hi);
                }
                return;
            }
            let use_half = self.rows % 32 == 0 && self.n_blocks < t * 5 && (self.n_blocks % t) != 0;
            if use_half {
                parallel_for_mut(x_resid, 32, t, |r0, r1, dst_chunk| {
                    let mut acc64 = [0i64; 64];
                    let mut acc32 = [0i64; 32];
                    let mut om64 = [0i64; 64];
                    let mut oe64 = [0i32; 64];
                    let mut om32 = [0i64; 32];
                    let mut oe32 = [0i32; 32];
                    let mut r = r0;
                    while r < r1 {
                        let local = r - r0;
                        if (r & 63) == 0 && r + 64 <= r1 {
                            self.eval_block_flat_dy64(
                                r / 64,
                                &group_plans,
                                &group_shifts,
                                &mut acc64,
                                &mut om64,
                                &mut oe64,
                                64,
                            );
                            apply_slice(&mut dst_chunk[local..local + 64], &om64, &oe64, 64);
                            r += 64;
                        } else {
                            let hi = (r1 - r).min(32);
                            self.eval_half_block_flat_dy64(
                                r / 64,
                                (r / 32) & 1,
                                &group_plans,
                                &group_shifts,
                                &mut acc32,
                                &mut om32,
                                &mut oe32,
                                hi,
                            );
                            apply_slice(&mut dst_chunk[local..local + hi], &om32, &oe32, hi);
                            r += hi;
                        }
                    }
                });
            } else {
                let t_blk = t.min(self.n_blocks);
                parallel_for_mut(x_resid, 64, t_blk, |r0, r1, dst_chunk| {
                    let b0 = r0 / 64;
                    let b1 = (r1 + 63) / 64;
                    let mut acc = [0i64; 64];
                    let mut om = [0i64; 64];
                    let mut oe = [0i32; 64];
                    for b in b0..b1 {
                        let first = b * 64;
                        let local_off = (b - b0) * 64;
                        let hi = (r1 - first).min(64);
                        self.eval_block_flat_dy64(
                            b,
                            &group_plans,
                            &group_shifts,
                            &mut acc,
                            &mut om,
                            &mut oe,
                            hi,
                        );
                        apply_slice(&mut dst_chunk[local_off..local_off + hi], &om, &oe, hi);
                    }
                });
            }
            return;
        }
        let out = self.forward_input_par(inp, threads);
        if resid_mult == Dy::ONE {
            for i in 0..self.rows {
                let a = x_resid[i];
                let b = out[i];
                if fits_dy64(a) && fits_dy64(b) {
                    let (m, e) = add_dy64(a.m as i64, a.e, b.m as i64, b.e);
                    x_resid[i] = Dy::raw(m as i128, e);
                } else {
                    x_resid[i] = a.add(b);
                }
            }
        } else {
            for i in 0..self.rows {
                x_resid[i] = x_resid[i].add(out[i].mul(resid_mult));
            }
        }
    }

    /// Fused single-dispatch parallel forward pass for three sibling projections (`Q`, `K`, `V`)
    /// sharing the same [`CodedInput`] and `tail_len` (`1` plan build + `1` thread-pool barrier
    /// + balanced blocks across all cores!).
    pub fn forward_triple_input_par(
        a: &Self,
        b_mat: &Self,
        c: &Self,
        inp: &CodedInput,
        threads: usize,
    ) -> (Vec<Dy>, Vec<Dy>, Vec<Dy>) {
        if a.tail_len != b_mat.tail_len
            || a.tail_len != c.tail_len
            || a.rows % 64 != 0
            || b_mat.rows % 64 != 0
            || c.rows % 64 != 0
        {
            return (
                a.forward_input_par(inp, threads),
                b_mat.forward_input_par(inp, threads),
                c.forward_input_par(inp, threads),
            );
        }
        let ra = a.rows;
        let rb = b_mat.rows;
        let rc = c.rows;
        let total_rows = ra + rb + rc;
        let total_blocks = total_rows / 64;
        let mut combined = vec![Dy::ZERO; total_rows];
        let t = threads.max(1).min(total_blocks.max(1));
        if a.group_chunks <= twindragon_core::CDP_TILE {
            let (group_plans, group_shifts) = a.build_flat_input_plans(inp);
            if t == 1 || total_blocks <= 1 {
                let mut acc = [0i64; 64];
                for blk in 0..a.n_blocks {
                    let f = blk * 64;
                    a.eval_block_flat_into(blk, &group_plans, &group_shifts, &mut acc, &mut combined[f..f + 64], 64);
                }
                for blk in 0..b_mat.n_blocks {
                    let f = ra + blk * 64;
                    b_mat.eval_block_flat_into(blk, &group_plans, &group_shifts, &mut acc, &mut combined[f..f + 64], 64);
                }
                for blk in 0..c.n_blocks {
                    let f = ra + rb + blk * 64;
                    c.eval_block_flat_into(blk, &group_plans, &group_shifts, &mut acc, &mut combined[f..f + 64], 64);
                }
            } else {
                let ba = a.n_blocks;
                let bab = ba + b_mat.n_blocks;
                let use_half = total_blocks < t * 8 && (total_blocks % t) != 0;
                if use_half {
                    let ra_ = ra;
                    let rab_ = ra + rb;
                    parallel_for_mut(&mut combined, 32, t, |r0, r1, y_chunk| {
                        let mut acc64 = [0i64; 64];
                        let mut acc32 = [0i64; 32];
                        let mut r = r0;
                        while r < r1 {
                            let local = r - r0;
                            let (mat, local_r) = if r < ra_ {
                                (a, r)
                            } else if r < rab_ {
                                (b_mat, r - ra_)
                            } else {
                                (c, r - rab_)
                            };
                            if (r & 63) == 0 && r + 64 <= r1 {
                                mat.eval_block_flat_into(
                                    local_r / 64,
                                    &group_plans,
                                    &group_shifts,
                                    &mut acc64,
                                    &mut y_chunk[local..local + 64],
                                    64,
                                );
                                r += 64;
                            } else {
                                mat.eval_half_block_flat_into(
                                    local_r / 64,
                                    (local_r / 32) & 1,
                                    &group_plans,
                                    &group_shifts,
                                    &mut acc32,
                                    &mut y_chunk[local..local + 32],
                                    32,
                                );
                                r += 32;
                            }
                        }
                    });
                } else {
                    parallel_for_mut(&mut combined, 64, t, |r0, r1, y_chunk| {
                        let b0 = r0 / 64;
                        let b1 = r1 / 64;
                        let mut acc = [0i64; 64];
                        for gb in b0..b1 {
                            let local_off = (gb - b0) * 64;
                            let dst = &mut y_chunk[local_off..local_off + 64];
                            if gb < ba {
                                a.eval_block_flat_into(gb, &group_plans, &group_shifts, &mut acc, dst, 64);
                            } else if gb < bab {
                                b_mat.eval_block_flat_into(gb - ba, &group_plans, &group_shifts, &mut acc, dst, 64);
                            } else {
                                c.eval_block_flat_into(gb - bab, &group_plans, &group_shifts, &mut acc, dst, 64);
                            }
                        }
                    });
                }
            }
            let mut rest = combined.split_off(ra);
            let vc = rest.split_off(rb);
            return (combined, rest, vc);
        }
        let (group_plans, group_shifts) = a.build_input_plans(inp);
        if t == 1 || total_blocks <= 1 {
            let mut acc = [0i64; 64];
            for blk in 0..a.n_blocks {
                let f = blk * 64;
                a.eval_block_into(blk, &group_plans, &group_shifts, &mut acc, &mut combined[f..f + 64], 64);
            }
            for blk in 0..b_mat.n_blocks {
                let f = ra + blk * 64;
                b_mat.eval_block_into(blk, &group_plans, &group_shifts, &mut acc, &mut combined[f..f + 64], 64);
            }
            for blk in 0..c.n_blocks {
                let f = ra + rb + blk * 64;
                c.eval_block_into(blk, &group_plans, &group_shifts, &mut acc, &mut combined[f..f + 64], 64);
            }
        } else {
            let ba = a.n_blocks;
            let bab = ba + b_mat.n_blocks;
            parallel_for_mut(&mut combined, 64, t, |r0, r1, y_chunk| {
                let b0 = r0 / 64;
                let b1 = r1 / 64;
                let mut acc = [0i64; 64];
                for gb in b0..b1 {
                    let local_off = (gb - b0) * 64;
                    let dst = &mut y_chunk[local_off..local_off + 64];
                    if gb < ba {
                        a.eval_block_into(gb, &group_plans, &group_shifts, &mut acc, dst, 64);
                    } else if gb < bab {
                        b_mat.eval_block_into(gb - ba, &group_plans, &group_shifts, &mut acc, dst, 64);
                    } else {
                        c.eval_block_into(gb - bab, &group_plans, &group_shifts, &mut acc, dst, 64);
                    }
                }
            });
        }
        let mut rest = combined.split_off(ra);
        let vc = rest.split_off(rb);
        (combined, rest, vc)
    }

    /// Fused single-dispatch `w_gate + w_up + exact SwiGLU` forward pass:
    /// computes `gate_blk[0..64]` and `up_blk[0..64]` on the stack and immediately evaluates
    /// `silu(gate) * up` in L1 cache — zero heap allocation for `gate`/`up`, 1 plan build, and
    /// 1 thread-pool barrier instead of 3!
    pub fn forward_swiglu_input_par(
        w_gate: &Self,
        w_up: &Self,
        inp: &CodedInput,
        tables: &ExactTables,
        use_base_e: bool,
        threads: usize,
    ) -> Vec<Dy> {
        assert_eq!(w_gate.rows, w_up.rows);
        if w_gate.tail_len != w_up.tail_len {
            let gate = w_gate.forward_input_par(inp, threads);
            let up = w_up.forward_input_par(inp, threads);
            let mut act = vec![Dy::ZERO; gate.len()];
            for i in 0..gate.len() {
                let s = if use_base_e { tables.silu_e(gate[i]) } else { tables.silu2(gate[i]) };
                act[i] = s.mul(up[i]);
            }
            return act;
        }
        let rows = w_gate.rows;
        let n_blocks = w_gate.n_blocks;
        let mut act = vec![Dy::ZERO; rows];
        let t = threads.max(1).min(n_blocks.max(1));
        let both_compact = w_gate.use_compact_scales && w_up.use_compact_scales;
        if w_gate.group_chunks <= twindragon_core::CDP_TILE && both_compact {
            let (group_plans, group_shifts) = w_gate.build_flat_input_plans(inp);
            if t == 1 || n_blocks <= 1 {
                let mut acc = [0i64; 64];
                let mut gm = [0i64; 64];
                let mut ge = [0i32; 64];
                let mut um = [0i64; 64];
                let mut ue = [0i32; 64];
                for b in 0..n_blocks {
                    let first = b * 64;
                    let hi = (rows - first).min(64);
                    w_gate.eval_block_flat_dy64(b, &group_plans, &group_shifts, &mut acc, &mut gm, &mut ge, hi);
                    w_up.eval_block_flat_dy64(b, &group_plans, &group_shifts, &mut acc, &mut um, &mut ue, hi);
                    for lane in 0..hi {
                        let (sm, se) = if use_base_e {
                            silu_e_dy64(tables, gm[lane], ge[lane])
                        } else {
                            silu2_dy64(tables, gm[lane], ge[lane])
                        };
                        let (om, oe) = mul_dy64(sm, se, um[lane], ue[lane]);
                        act[first + lane] = Dy::raw(om as i128, oe);
                    }
                }
                return act;
            }
            parallel_for_mut(&mut act, 64, t, |r0, r1, act_chunk| {
                let b0 = r0 / 64;
                let b1 = (r1 + 63) / 64;
                let mut acc = [0i64; 64];
                let mut gm = [0i64; 64];
                let mut ge = [0i32; 64];
                let mut um = [0i64; 64];
                let mut ue = [0i32; 64];
                for b in b0..b1 {
                    let first = b * 64;
                    let local_off = (b - b0) * 64;
                    let hi = (r1 - first).min(64);
                    w_gate.eval_block_flat_dy64(b, &group_plans, &group_shifts, &mut acc, &mut gm, &mut ge, hi);
                    w_up.eval_block_flat_dy64(b, &group_plans, &group_shifts, &mut acc, &mut um, &mut ue, hi);
                    for lane in 0..hi {
                        let (sm, se) = if use_base_e {
                            silu_e_dy64(tables, gm[lane], ge[lane])
                        } else {
                            silu2_dy64(tables, gm[lane], ge[lane])
                        };
                        let (om, oe) = mul_dy64(sm, se, um[lane], ue[lane]);
                        act_chunk[local_off + lane] = Dy::raw(om as i128, oe);
                    }
                }
            });
            return act;
        }
        let (group_plans, group_shifts) = w_gate.build_input_plans(inp);
        if t == 1 || n_blocks <= 1 {
            let mut acc = [0i64; 64];
            if both_compact {
                let mut gm = [0i64; 64];
                let mut ge = [0i32; 64];
                let mut um = [0i64; 64];
                let mut ue = [0i32; 64];
                for b in 0..n_blocks {
                    let first = b * 64;
                    let hi = (rows - first).min(64);
                    w_gate.eval_block_dy64(b, &group_plans, &group_shifts, &mut acc, &mut gm, &mut ge, hi);
                    w_up.eval_block_dy64(b, &group_plans, &group_shifts, &mut acc, &mut um, &mut ue, hi);
                    for lane in 0..hi {
                        let (sm, se) = if use_base_e {
                            silu_e_dy64(tables, gm[lane], ge[lane])
                        } else {
                            silu2_dy64(tables, gm[lane], ge[lane])
                        };
                        let (om, oe) = mul_dy64(sm, se, um[lane], ue[lane]);
                        act[first + lane] = Dy::raw(om as i128, oe);
                    }
                }
            } else {
                let mut gate_blk = [Dy::ZERO; 64];
                let mut up_blk = [Dy::ZERO; 64];
                for b in 0..n_blocks {
                    let first = b * 64;
                    let hi = (rows - first).min(64);
                    w_gate.eval_block_into(b, &group_plans, &group_shifts, &mut acc, &mut gate_blk[..hi], hi);
                    w_up.eval_block_into(b, &group_plans, &group_shifts, &mut acc, &mut up_blk[..hi], hi);
                    for lane in 0..hi {
                        let s = if use_base_e {
                            tables.silu_e(gate_blk[lane])
                        } else {
                            tables.silu2(gate_blk[lane])
                        };
                        act[first + lane] = s.mul(up_blk[lane]);
                    }
                }
            }
            return act;
        }
        parallel_for_mut(&mut act, 64, t, |r0, r1, act_chunk| {
            let b0 = r0 / 64;
            let b1 = (r1 + 63) / 64;
            let mut acc = [0i64; 64];
            if both_compact {
                let mut gm = [0i64; 64];
                let mut ge = [0i32; 64];
                let mut um = [0i64; 64];
                let mut ue = [0i32; 64];
                for b in b0..b1 {
                    let first = b * 64;
                    let local_off = (b - b0) * 64;
                    let hi = (r1 - first).min(64);
                    w_gate.eval_block_dy64(b, &group_plans, &group_shifts, &mut acc, &mut gm, &mut ge, hi);
                    w_up.eval_block_dy64(b, &group_plans, &group_shifts, &mut acc, &mut um, &mut ue, hi);
                    for lane in 0..hi {
                        let (sm, se) = if use_base_e {
                            silu_e_dy64(tables, gm[lane], ge[lane])
                        } else {
                            silu2_dy64(tables, gm[lane], ge[lane])
                        };
                        let (om, oe) = mul_dy64(sm, se, um[lane], ue[lane]);
                        act_chunk[local_off + lane] = Dy::raw(om as i128, oe);
                    }
                }
            } else {
                let mut gate_blk = [Dy::ZERO; 64];
                let mut up_blk = [Dy::ZERO; 64];
                for b in b0..b1 {
                    let first = b * 64;
                    let local_off = (b - b0) * 64;
                    let hi = (r1 - first).min(64);
                    w_gate.eval_block_into(b, &group_plans, &group_shifts, &mut acc, &mut gate_blk[..hi], hi);
                    w_up.eval_block_into(b, &group_plans, &group_shifts, &mut acc, &mut up_blk[..hi], hi);
                    for lane in 0..hi {
                        let s = if use_base_e {
                            tables.silu_e(gate_blk[lane])
                        } else {
                            tables.silu2(gate_blk[lane])
                        };
                        act_chunk[local_off + lane] = s.mul(up_blk[lane]);
                    }
                }
            }
        });
        act
    }

    /// Fully fused `w_gate + w_up + exact SwiGLU + RHT64 + emit_terms` -> [`CodedInput`] for `w_down`!
    /// Eliminates the 196 KB `act: Vec<Dy>` heap allocation AND a full thread-pool barrier per layer.
    /// 100% bit-for-bit identical to `forward_swiglu_input_par` followed by `CodedInput::from_dy_par`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_swiglu_to_coded_input_par(
        w_gate: &Self,
        w_up: &Self,
        inp: &CodedInput,
        tables: &ExactTables,
        use_base_e: bool,
        down_group_chunks: usize,
        down_rht64_mask: Option<u64>,
        rule: EmitRule,
        threads: usize,
    ) -> CodedInput {
        let both_compact = w_gate.use_compact_scales && w_up.use_compact_scales;
        let exp2_tab = get_exp2_compact(tables);
        if w_gate.tail_len == w_up.tail_len
            && w_gate.group_chunks <= twindragon_core::CDP_TILE
            && both_compact
            && down_group_chunks == 32
            && w_gate.rows % 128 == 0
        {
            let n_out_groups = w_gate.rows / 128;
            let (group_plans, group_shifts) = w_gate.build_flat_input_plans(inp);
            let mut slots: Vec<Option<(EmittedVector, i32)>> = vec![None; n_out_groups];
            let t = threads.max(1).min(n_out_groups.max(1));
            let eval_group = |og: usize, acc: &mut [i64; 64]| -> (EmittedVector, i32) {
                let mut gm = [0i64; 64];
                let mut ge = [0i32; 64];
                let mut um = [0i64; 64];
                let mut ue = [0i32; 64];
                let mut bm0 = [0i64; 64];
                let mut be0 = [0i32; 64];
                let mut bm1 = [0i64; 64];
                let mut be1 = [0i32; 64];

                let apply_swiglu64 = |gm: &[i64; 64],
                                      ge: &[i32; 64],
                                      um: &[i64; 64],
                                      ue: &[i32; 64],
                                      bm: &mut [i64; 64],
                                      be: &mut [i32; 64]| {
                    if let Some(tab) = exp2_tab {
                        if use_base_e {
                            for lane in 0..64 {
                                let (sm, se) = silu_e_dy64_fast(tab, tables, gm[lane], ge[lane]);
                                let (om, oe) = mul_dy64(sm, se, um[lane], ue[lane]);
                                bm[lane] = om;
                                be[lane] = oe;
                            }
                        } else {
                            for lane in 0..64 {
                                let (sm, se) = silu2_dy64_fast(tab, tables, gm[lane], ge[lane]);
                                let (om, oe) = mul_dy64(sm, se, um[lane], ue[lane]);
                                bm[lane] = om;
                                be[lane] = oe;
                            }
                        }
                    } else {
                        for lane in 0..64 {
                            let (sm, se) = if use_base_e {
                                silu_e_dy64(tables, gm[lane], ge[lane])
                            } else {
                                silu2_dy64(tables, gm[lane], ge[lane])
                            };
                            let (om, oe) = mul_dy64(sm, se, um[lane], ue[lane]);
                            bm[lane] = om;
                            be[lane] = oe;
                        }
                    }
                };

                let b0 = 2 * og;
                w_gate.eval_block_flat_dy64(b0, &group_plans, &group_shifts, acc, &mut gm, &mut ge, 64);
                w_up.eval_block_flat_dy64(b0, &group_plans, &group_shifts, acc, &mut um, &mut ue, 64);
                apply_swiglu64(&gm, &ge, &um, &ue, &mut bm0, &mut be0);

                let b1 = b0 + 1;
                w_gate.eval_block_flat_dy64(b1, &group_plans, &group_shifts, acc, &mut gm, &mut ge, 64);
                w_up.eval_block_flat_dy64(b1, &group_plans, &group_shifts, acc, &mut um, &mut ue, 64);
                apply_swiglu64(&gm, &ge, &um, &ue, &mut bm1, &mut be1);

                emit_128_from_dy64(
                    &mut bm0,
                    &mut be0,
                    &mut bm1,
                    &mut be1,
                    down_rht64_mask,
                    rule,
                )
            };
            if t == 1 || n_out_groups <= 1 {
                let mut acc = [0i64; 64];
                for og in 0..n_out_groups {
                    slots[og] = Some(eval_group(og, &mut acc));
                }
            } else {
                parallel_for_mut(&mut slots, 1, t, |g0, g1, dst| {
                    let mut acc = [0i64; 64];
                    for (li, og) in (g0..g1).enumerate() {
                        dst[li] = Some(eval_group(og, &mut acc));
                    }
                });
            }
            let groups = slots.into_iter().map(|s| s.unwrap()).collect();
            return CodedInput {
                group_chunks: down_group_chunks,
                rht64_mask: down_rht64_mask,
                groups,
            };
        }
        let act = Self::forward_swiglu_input_par(w_gate, w_up, inp, tables, use_base_e, threads);
        CodedInput::from_dy_par(&act, down_group_chunks, down_rht64_mask, rule, threads)
    }
}

/// Pure-integer encoder converting a `Dy` slice (`4 * n_chunks`) into Hurwitz `Symbol`s of
/// tail length `tail_len ∈ {0, 2}` + one shared power-of-two exponent `exp` such that:
///
///   `x[4*c + k] ≈ sym[c].decode_w()[k] * 2^{exp - 1}`   (ZERO floating-point ops!).
///
/// - `tail_len == 0`: exact multiplier-free `emit_nearest` (~8 dB SNR, 2.0 bpw KV).
/// - `tail_len == 2`: exact integer leading unit via `emit_nearest` + 16-state integer tail
///   refinement `(d0, d1) ∈ {0..4}^2` (~15 dB SNR, 2 bytes/chunk KV).
pub fn dy_slice_to_symbols(x: &[Dy], tail_len: u8) -> (Vec<Symbol>, i32) {
    assert_eq!(x.len() % 4, 0);
    assert!(
        tail_len == 0 || tail_len == 2,
        "dy_slice_to_symbols supports tail_len 0 or 2 (got {tail_len})"
    );
    let n_chunks = x.len() / 4;
    let max_top = x
        .iter()
        .filter(|d| !d.is_zero())
        .map(|d| d.e + d.bits() as i32)
        .max();
    let Some(top) = max_top else {
        return (vec![Symbol::ZERO; n_chunks], 0);
    };
    let base_exp = top - 20;
    let mut best_e = vec![0u32; n_chunks];
    let mut best_num = Vec::with_capacity(n_chunks);
    let mut raw_r = Vec::with_capacity(n_chunks);
    let mut top_oct = 0i32;

    for c in 0..n_chunks {
        let mut r = [0i64; 4];
        for k in 0..4 {
            let d = x[4 * c + k];
            let sh = d.e - base_exp;
            let v = if d.is_zero() {
                0i64
            } else if sh >= 0 {
                if sh < 62 { (d.m << sh) as i64 } else { 0 }
            } else if (-sh) < 127 {
                (d.m >> (-sh)) as i64
            } else if d.m < 0 {
                -1
            } else {
                0
            };
            r[k] = v + v; // doubled Hurwitz lattice point: represents `2 * x / 2^base_exp`
        }
        raw_r.push(r);
        if let Some((num, e, _)) = emit_nearest(r) {
            if (e as i32) > top_oct {
                top_oct = e as i32;
            }
            best_e[c] = e;
            best_num.push(Some(num));
        } else {
            best_num.push(None);
        }
    }

    // Anchor top_oct to octave 3 (symbols have 4 octaves: 0..=3)
    let ex = (top_oct - 3).max(0);
    let mut syms = Vec::with_capacity(n_chunks);

    if tail_len == 0 {
        for c in 0..n_chunks {
            if let Some(num) = best_num[c] {
                let oct = (best_e[c] as i32) - ex;
                if oct >= 0 {
                    syms.push(Symbol::tail_free(num.unit, num.twist, oct.min(3) as u8));
                } else {
                    syms.push(Symbol::ZERO);
                }
            } else {
                syms.push(Symbol::ZERO);
            }
        }
        (syms, base_exp + ex)
    } else {
        // `tail_len == 2`:
        // Because `β^2 = 2i`, `decode_v2(u', t, 2, [0, 0]) == 2 * decode_v2(u, t, 0)` where
        // `u' = (-i) * u`. So `decode_w` is 2x larger than T=0 at the same octave:
        // target in `decode_w` units is `(2 * r) >> ex` = `4 * v / 2^ex`, and returning
        // `exp = base_exp + ex - 1` preserves `x ≈ decode_w * 2^{exp - 1}` identically!
        for c in 0..n_chunks {
            let r = raw_r[c];
            // Scaled target `t_vec = round((2 * r) / 2^ex)` in exact integer arithmetic
            let mut t_vec = [0i64; 4];
            for k in 0..4 {
                let val = r[k] << 1;
                t_vec[k] = if ex == 0 {
                    val
                } else {
                    let half = 1i64 << (ex - 1);
                    (val + if val >= 0 { half } else { -half }) >> ex
                };
            }
            let dist2 = |q: Quat2| -> i64 {
                let mut acc = 0i64;
                for k in 0..4 {
                    let d = t_vec[k] - (q.0[k] as i64);
                    acc += d * d;
                }
                acc
            };
            let mut best_sym = Symbol::ZERO;
            let mut best_err = dist2(Quat2::ZERO);

            if best_num[c].is_some() {
                let oct_raw = (best_e[c] as i32) - ex;
                let mut cand_octs = [0u8; 2];
                let mut n_octs = 0usize;
                if oct_raw >= 0 {
                    cand_octs[n_octs] = oct_raw.min(3) as u8;
                    n_octs += 1;
                    if (1..=3).contains(&oct_raw) {
                        cand_octs[n_octs] = (oct_raw - 1) as u8;
                        n_octs += 1;
                    }
                } else if oct_raw == -1 {
                    cand_octs[n_octs] = 0;
                    n_octs += 1;
                }
                // Pick the top-6 `(twist, unit)` leading directions by integer inner product
                // (normalized by `||lead||^2`: twist=0 has norm^2=16, twist=1 has norm^2=32,
                // so compare `2 * dot(t=0)` vs `dot(t=1)` against `||lead||`? Even simpler:
                // score by `dot(lead << oct, t_vec) - ||lead << oct||^2 / 2` in exact `i64`!).
                for &oct in &cand_octs[..n_octs] {
                    let mut top_idx = [0usize; 6];
                    let mut top_sc = [i64::MIN; 6];
                    for idx48 in 0..48usize {
                        let q = LEAD_T2_48[idx48].0;
                        let dot = ((q[0] as i64) * t_vec[0]
                            + (q[1] as i64) * t_vec[1]
                            + (q[2] as i64) * t_vec[2]
                            + (q[3] as i64) * t_vec[3])
                            << oct;
                        // `||q << oct||^2 / 2`: `||q||^2 = 16` for twist=0, `32` for twist=1
                        let half_n2 = (if idx48 < 24 { 8i64 } else { 16i64 }) << (2 * oct);
                        let sc = dot - half_n2;
                        if sc > top_sc[5] {
                            let mut pos = 5;
                            while pos > 0 && sc > top_sc[pos - 1] {
                                top_sc[pos] = top_sc[pos - 1];
                                top_idx[pos] = top_idx[pos - 1];
                                pos -= 1;
                            }
                            top_sc[pos] = sc;
                            top_idx[pos] = idx48;
                        }
                    }
                    for &idx48 in &top_idx {
                        let tw = (idx48 / 24) as u8;
                        let u = (idx48 % 24) as u8;
                        for d0 in 0..4u8 {
                            for d1 in 0..4u8 {
                                let s = Symbol::general(u, tw, oct, 2, [d0, d1, 0, 0]);
                                let e2 = dist2(s.decode_w());
                                if e2 < best_err {
                                    best_err = e2;
                                    best_sym = s;
                                }
                            }
                        }
                    }
                }
            }
            syms.push(best_sym);
        }
        (syms, base_exp + ex - 1)
    }
}

/// Pure-integer multi-layer residual `T = 0` encoder (0 floats, 0 multiplies!):
/// Decomposes a `Dy` vector into `n_layers` additive `T = 0` `Symbol` vectors (~8 dB/layer:
/// `L=3` -> ~25 dB at 6 bpw, `L=4` -> ~33 dB at 8 bpw) so high-cancellation QK-Norm heads
/// (like Qwen3's `k_norm` max=68) preserve exact `Q·K` dot products with zero multiplies!
pub fn dy_slice_to_residual_t0(x: &[Dy], n_layers: usize) -> Vec<(Vec<Symbol>, i32)> {
    assert_eq!(x.len() % 4, 0);
    let n_chunks = x.len() / 4;
    let mut rem = x.to_vec();
    let mut out = Vec::with_capacity(n_layers);
    let all_64 = rem.iter().all(|&d| fits_dy64(d));
    for _ in 0..n_layers {
        let (syms, exp) = dy_slice_to_symbols(&rem, 0);
        if all_64 {
            for c in 0..n_chunks {
                let w = syms[c].decode_w().0;
                for k in 0..4 {
                    let wk = w[k] as i64;
                    if wk != 0 {
                        let d = rem[4 * c + k];
                        let (nm, ne) = add_dy64(d.m as i64, d.e, -wk, exp - 1);
                        rem[4 * c + k] = Dy::raw(nm as i128, ne);
                    }
                }
            }
        } else {
            for c in 0..n_chunks {
                let w = syms[c].decode_w().0;
                for k in 0..4 {
                    if w[k] != 0 {
                        rem[4 * c + k] = rem[4 * c + k].sub(Dy::from_i64_pow2(w[k] as i64, exp - 1));
                    }
                }
            }
        }
        out.push((syms, exp));
    }
    out
}

/// Per-head append-only In-Codebook KV cache storing both `K` (`CodedKeyStore`) and `V`
/// (`CodedValueStore`, sealing every 4 non-sink tokens into transposed `Symbol` chunks + exact `Dy`
/// sink token 0 + exact `Dy` buffer for the 0..3 unsealed trailing tokens).
///
/// Modes via `kv_tail_len`:
/// - `0`: 1-layer `T = 0` (`2 bpw`, ~8 dB SNR)
/// - `2`: 1-layer `T = 2` (`4 bpw`, ~15 dB SNR)
/// - `3`: 3-layer residual `T = 0` (`6 bpw`, ~25 dB SNR, 0 muls, 10x faster encode)
/// - `4`: 4-layer residual `T = 0` (`8 bpw`, ~33 dB SNR, 0 muls, Qwen3 QK-norm exact)
#[derive(Clone)]
pub struct CodedHeadKvCache {
    pub head_dim: usize,
    pub kv_tail_len: u8,
    /// Number of additive KV symbol layers (`1` for `kv_tail_len ∈ {0, 2}`, or `kv_tail_len` for `3..=4`).
    pub kv_layers: usize,
    pub keys: Vec<CodedKeyStore>,
    pub key_exps: Vec<Vec<i32>>,
    pub values: Vec<CodedValueStore>,
    /// Optional exact `Dy` value vector for token 0 (attention sink protection).
    pub v_sink: Option<Vec<Dy>>,
    /// Per-layer, per-4-token-chunk value exponents (`v_chunk_exps[l][c]` applies to tokens `1+4c..4+4c`).
    pub v_chunk_exps: Vec<Vec<i32>>,
    /// Unsealed trailing 0..3 value vectors (sealed into `values` as soon as 4 accumulate).
    pub v_pending: Vec<Vec<Dy>>,
}

impl CodedHeadKvCache {
    pub fn new(head_dim: usize) -> Self {
        Self::new_with_tail(head_dim, 0)
    }

    pub fn new_with_tail(head_dim: usize, kv_tail_len: u8) -> Self {
        assert_eq!(head_dim % 4, 0);
        assert!(
            matches!(kv_tail_len, 0 | 2 | 3 | 4),
            "kv_tail_len must be 0, 2, 3, or 4 (got {kv_tail_len})"
        );
        let (kv_layers, store_t) = if kv_tail_len >= 3 {
            (kv_tail_len as usize, 0u8)
        } else {
            (1usize, kv_tail_len)
        };
        Self {
            head_dim,
            kv_tail_len,
            kv_layers,
            keys: (0..kv_layers)
                .map(|_| CodedKeyStore::new_with_tail(head_dim / 4, store_t))
                .collect(),
            key_exps: vec![Vec::new(); kv_layers],
            values: (0..kv_layers)
                .map(|_| CodedValueStore::new_with_tail(head_dim, store_t))
                .collect(),
            v_sink: None,
            v_chunk_exps: vec![Vec::new(); kv_layers],
            v_pending: Vec::with_capacity(4),
        }
    }

    pub fn seq_len(&self) -> usize {
        self.keys[0].len()
    }

    /// Append one key (`head_dim` `Dy` values) and value (`head_dim` `Dy` values) at `pos`.
    pub fn append(&mut self, k_dy: &[Dy], v_dy: &[Dy], pos_mode: &PositionMode, pos: usize) {
        if self.kv_layers > 1 {
            let rot = match pos_mode {
                PositionMode::HurwitzRotor { gens } => {
                    let mut out = vec![Dy::ZERO; self.head_dim];
                    for c in 0..(self.head_dim / 4) {
                        let chunk = [k_dy[4 * c], k_dy[4 * c + 1], k_dy[4 * c + 2], k_dy[4 * c + 3]];
                        let r = rotor_apply_dy(gens[c], pos, &chunk);
                        out[4 * c..4 * c + 4].copy_from_slice(&r);
                    }
                    out
                }
                PositionMode::ExactDyRope {
                    cos,
                    sin,
                    head_dim,
                    ..
                } => {
                    let mut r = k_dy.to_vec();
                    apply_rope_dy(&mut r, cos, sin, *head_dim, pos);
                    if *head_dim % 64 == 0 {
                        apply_rht64_dy(&mut r, TD_RHT64_SIGN_MASK);
                    }
                    r
                }
            };
            let layers = dy_slice_to_residual_t0(&rot, self.kv_layers);
            for (l, (syms, exp)) in layers.into_iter().enumerate() {
                self.keys[l].append_symbols(&syms).unwrap();
                self.key_exps[l].push(exp);
            }
        } else {
            let (mut k_syms, k_exp) = match pos_mode {
                PositionMode::HurwitzRotor { gens } => {
                    if self.kv_tail_len == 0 {
                        let (mut syms, exp) = dy_slice_to_symbols(k_dy, 0);
                        for (c, sym) in syms.iter_mut().enumerate() {
                            *sym = rotor_apply_symbol_tf(gens[c], pos, *sym);
                        }
                        (syms, exp)
                    } else {
                        let mut rot = vec![Dy::ZERO; self.head_dim];
                        for c in 0..(self.head_dim / 4) {
                            let chunk = [
                                k_dy[4 * c],
                                k_dy[4 * c + 1],
                                k_dy[4 * c + 2],
                                k_dy[4 * c + 3],
                            ];
                            let out = rotor_apply_dy(gens[c], pos, &chunk);
                            rot[4 * c..4 * c + 4].copy_from_slice(&out);
                        }
                        dy_slice_to_symbols(&rot, self.kv_tail_len)
                    }
                }
                PositionMode::ExactDyRope {
                    cos,
                    sin,
                    head_dim,
                    ..
                } => {
                    let mut rot = k_dy.to_vec();
                    apply_rope_dy(&mut rot, cos, sin, *head_dim, pos);
                    if *head_dim % 64 == 0 {
                        apply_rht64_dy(&mut rot, TD_RHT64_SIGN_MASK);
                    }
                    dy_slice_to_symbols(&rot, self.kv_tail_len)
                }
            };
            let _ = &mut k_syms;
            self.keys[0].append_symbols(&k_syms).unwrap();
            self.key_exps[0].push(k_exp);
        }

        if self.v_sink.is_none() {
            self.v_sink = Some(v_dy.to_vec());
            return;
        }
        self.v_pending.push(v_dy.to_vec());
        if self.v_pending.len() == 4 {
            let mut flat = vec![Dy::ZERO; self.head_dim * 4];
            for d in 0..self.head_dim {
                for t in 0..4 {
                    flat[4 * d + t] = self.v_pending[t][d];
                }
            }
            if self.kv_layers > 1 {
                let layers = dy_slice_to_residual_t0(&flat, self.kv_layers);
                for (l, (syms, exp)) in layers.into_iter().enumerate() {
                    self.values[l].append_seq_chunk(&syms).unwrap();
                    self.v_chunk_exps[l].push(exp);
                }
            } else {
                let (v_syms, v_exp) = dy_slice_to_symbols(&flat, self.kv_tail_len);
                self.values[0].append_seq_chunk(&v_syms).unwrap();
                self.v_chunk_exps[0].push(v_exp);
            }
            self.v_pending.clear();
        }
    }

    /// Compute exact in-codebook attention output for query `q_dy` at position `pos`:
    /// `Q·K` (NEON `vqtbl`, 0 muls) → exact softmax (`softmax_e` or `softmax2`) → `A·V` (NEON `vqtbl`, 0 muls).
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        q_dy: &[Dy],
        pos_mode: &PositionMode,
        pos: usize,
        attn_scale: Dy,
        use_base_e: bool,
        rule: EmitRule,
        tables: &ExactTables,
        mut timings: Option<&mut CodedStepTimings>,
    ) -> Vec<Dy> {
        let seq = self.keys[0].len();
        assert!(seq > 0);

        // 1. Apply positional encoding + emit query to CodedTerms
        let t0 = timings.as_ref().map(|_| Instant::now());
        let (em_q, q_base_exp) = match pos_mode {
            PositionMode::HurwitzRotor { gens } => {
                let (mut em, base) = dy_slice_to_terms(q_dy, rule);
                rotor_apply_terms(gens, pos, &mut em.terms);
                (em, base)
            }
            PositionMode::ExactDyRope {
                cos,
                sin,
                head_dim,
                ..
            } => {
                let mut rot = q_dy.to_vec();
                apply_rope_dy(&mut rot, cos, sin, *head_dim, pos);
                if *head_dim % 64 == 0 {
                    apply_rht64_dy(&mut rot, TD_RHT64_SIGN_MASK);
                }
                if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t0) {
                    tm.rope_us += st.elapsed().as_micros() as u64;
                }
                let t_em = timings.as_ref().map(|_| Instant::now());
                let res = dy_slice_to_terms_fast(&rot, rule);
                if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_em) {
                    tm.emit_us += st.elapsed().as_micros() as u64;
                }
                res
            }
        };
        if matches!(pos_mode, PositionMode::HurwitzRotor { .. }) {
            if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t0) {
                tm.emit_us += st.elapsed().as_micros() as u64;
            }
        }
        let q_shift = q_base_exp + em_q.exponent;

        // 2. Q·K via CodedKeyStore (0-mul NEON vqtbl! Build query plans ONCE across all kv_layers!)
        let t_qk = timings.as_ref().map(|_| Instant::now());
        let q_plans = build_plans_for_terms_with_table(
            &self.keys[0].table,
            &em_q.terms,
            self.keys[0].chunks,
        )
        .unwrap();
        let mut raw_scores = vec![0i64; seq];
        let mut logits = vec![Dy::ZERO; seq];
        let asc_ok = fits_dy64(attn_scale);
        let ascm = attn_scale.m as i64;
        let asce = attn_scale.e;
        for l in 0..self.kv_layers {
            self.keys[l].scores_with_plans(&q_plans, &mut raw_scores);
            let exps = &self.key_exps[l];
            if asc_ok {
                for t in 0..seq {
                    let (rm, re) = renorm_i128_to_dy64(raw_scores[t] as i128, exps[t] + q_shift - 2);
                    let (tm, te) = mul_dy64(rm, re, ascm, asce);
                    if l == 0 {
                        logits[t] = Dy::raw(tm as i128, te);
                    } else {
                        let (nm, ne) = add_dy64(logits[t].m as i64, logits[t].e, tm, te);
                        logits[t] = Dy::raw(nm as i128, ne);
                    }
                }
            } else {
                for t in 0..seq {
                    let term = Dy::from_i64_pow2(raw_scores[t], exps[t] + q_shift - 2).mul(attn_scale);
                    logits[t] = if l == 0 { term } else { logits[t].add(term) };
                }
            }
        }
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_qk) {
            tm.attn_qk_us += st.elapsed().as_micros() as u64;
        }

        // 3. Exact softmax (base-e for HF checkpoints, base-2 for native)
        let t_sm = timings.as_ref().map(|_| Instant::now());
        let probs = if use_base_e {
            tables.softmax_e(&logits)
        } else {
            tables.softmax2(&logits)
        };
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_sm) {
            tm.softmax_us += st.elapsed().as_micros() as u64;
        }

        // 4. A·V: exact token 0 (`v_sink`) + sealed 4-token chunks via CodedValueStore
        //    (0-mul NEON vqtbl!) + exact Dy accumulation for 0..3 unsealed trailing tokens.
        let t_av = timings.as_ref().map(|_| Instant::now());
        let sink_off = if self.v_sink.is_some() { 1usize } else { 0usize };
        let sealed_tokens = self.values[0].seq_chunks * 4;
        let mut out = vec![Dy::ZERO; self.head_dim];
        if let Some(vs0) = &self.v_sink {
            let p0 = probs[0];
            for d in 0..self.head_dim {
                out[d] = p0.mul(vs0[d]);
            }
        }
        if sealed_tokens > 0 {
            let mut scaled_p = vec![Dy::ZERO; sealed_tokens];
            let mut av_raw = vec![0i64; self.head_dim];
            for l in 0..self.kv_layers {
                let v_max_exp = self.v_chunk_exps[l].iter().copied().max().unwrap_or(0);
                for c in 0..self.values[l].seq_chunks {
                    let sh = self.v_chunk_exps[l][c] - v_max_exp;
                    for t in 0..4 {
                        scaled_p[4 * c + t] = probs[sink_off + 4 * c + t].shl(sh);
                    }
                }
                let (em_a, a_base_exp) = dy_slice_to_terms(&scaled_p, rule);
                let a_shift = a_base_exp + em_a.exponent;
                self.values[l].output_terms(&em_a.terms, &mut av_raw).unwrap();
                for d in 0..self.head_dim {
                    out[d] = out[d].add(Dy::from_i64_pow2(av_raw[d], v_max_exp + a_shift - 2));
                }
            }
        }
        for (p_idx, v_vec) in self.v_pending.iter().enumerate() {
            let p = probs[sink_off + sealed_tokens + p_idx];
            for d in 0..self.head_dim {
                out[d] = out[d].add(p.mul(v_vec[d]));
            }
        }
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_av) {
            tm.attn_av_us += st.elapsed().as_micros() as u64;
        }
        out
    }
}

/// Complete 100% end-to-end in-codebook Transformer Block (GQA/MHA + SwiGLU MLP).
#[derive(Clone)]
pub struct CodedTransformerBlock {
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ln1_gain: Vec<Dy>,
    pub ln2_gain: Vec<Dy>,
    /// Optional per-head QK-Norm weights (`len == head_dim`, used by Qwen3 / Qwen3-MoE).
    pub q_norm: Option<Vec<Dy>>,
    pub k_norm: Option<Vec<Dy>>,
    pub eps: Dy,
    pub wq: CodedLinear,
    pub wk: CodedLinear,
    pub wv: CodedLinear,
    pub wo: CodedLinear,
    pub w_gate: CodedLinear,
    pub w_up: CodedLinear,
    pub w_down: CodedLinear,
    pub attn_scale: Dy,
    /// Optional μP residual multiplier (`Dy::ONE` for Llama/Qwen, `0.263` for a μP-scaled model).
    pub resid_mult: Dy,
    pub use_base_e: bool,
    pub emit_rule: EmitRule,
}

impl CodedTransformerBlock {
    pub fn weight_bytes(&self) -> usize {
        self.wq.weight_bytes()
            + self.wk.weight_bytes()
            + self.wv.weight_bytes()
            + self.wo.weight_bytes()
            + self.w_gate.weight_bytes()
            + self.w_up.weight_bytes()
            + self.w_down.weight_bytes()
    }

    /// Advance one token at position `pos`, updating `x_resid` and `kv_caches` in-place
    /// with ZERO floating-point operations.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token(
        &self,
        x_resid: &mut [Dy],
        kv_caches: &mut [CodedHeadKvCache],
        pos_mode: &PositionMode,
        pos: usize,
        tables: &ExactTables,
        threads: usize,
        mut timings: Option<&mut CodedStepTimings>,
    ) {
        assert_eq!(x_resid.len(), self.hidden);
        assert_eq!(kv_caches.len(), self.n_kv_heads);

        // 1. Pre-attention RMSNorm -> Emit CodedInput (fused parallel RMSNorm + RHT64 + emit!)
        let inp_h1 = rmsnorm_and_emit_par(
            tables,
            x_resid,
            &self.ln1_gain,
            self.eps,
            self.wq.group_chunks,
            self.wq.rht64_mask,
            self.emit_rule,
            threads,
            timings.as_deref_mut(),
        );

        // 2. Q, K, V projections (fused single-dispatch 0-mul NEON vqtbl Code x Code!)
        let t = timings.as_ref().map(|_| Instant::now());
        let (q_all, k_all, v_all) =
            CodedLinear::forward_triple_input_par(&self.wq, &self.wk, &self.wv, &inp_h1, threads);
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t) {
            tm.qkv_us += st.elapsed().as_micros() as u64;
        }

        // 3. Fused per-head K-Norm + KV cache append (1 parallel barrier instead of 2!)
        let t = timings.as_ref().map(|_| Instant::now());
        let hd = self.head_dim;
        let eps = self.eps;
        let kn_opt = self.k_norm.as_deref();
        if threads <= 1 || self.n_kv_heads <= 1 {
            let mut k_tmp = [Dy::ZERO; 256];
            for kvh in 0..self.n_kv_heads {
                let ks = &k_all[kvh * hd..(kvh + 1) * hd];
                let vs = &v_all[kvh * hd..(kvh + 1) * hd];
                if let Some(kn) = kn_opt {
                    if hd <= 256 {
                        k_tmp[..hd].copy_from_slice(ks);
                        rmsnorm_inplace_fast(tables, &mut k_tmp[..hd], kn, eps);
                        kv_caches[kvh].append(&k_tmp[..hd], vs, pos_mode, pos);
                    } else {
                        let normed = rmsnorm_exact_fast(tables, ks, kn, eps);
                        kv_caches[kvh].append(&normed, vs, pos_mode, pos);
                    }
                } else {
                    kv_caches[kvh].append(ks, vs, pos_mode, pos);
                }
            }
        } else {
            parallel_for_mut(kv_caches, 1, threads, |h0, h1, slice| {
                let mut k_tmp = [Dy::ZERO; 256];
                for (li, kvh) in (h0..h1).enumerate() {
                    let ks = &k_all[kvh * hd..(kvh + 1) * hd];
                    let vs = &v_all[kvh * hd..(kvh + 1) * hd];
                    if let Some(kn) = kn_opt {
                        if hd <= 256 {
                            k_tmp[..hd].copy_from_slice(ks);
                            rmsnorm_inplace_fast(tables, &mut k_tmp[..hd], kn, eps);
                            slice[li].append(&k_tmp[..hd], vs, pos_mode, pos);
                        } else {
                            let normed = rmsnorm_exact_fast(tables, ks, kn, eps);
                            slice[li].append(&normed, vs, pos_mode, pos);
                        }
                    } else {
                        slice[li].append(ks, vs, pos_mode, pos);
                    }
                }
            });
        }
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t) {
            tm.kv_append_us += st.elapsed().as_micros() as u64;
        }

        // 4. Fused per-head Q-Norm + Multi-head / GQA in-codebook attention (1 barrier instead of 2!)
        let heads_per_kv = self.n_heads / self.n_kv_heads;
        let qn_opt = self.q_norm.as_deref();
        let mut attn_concat = vec![Dy::ZERO; self.n_heads * hd];
        if threads <= 1 || self.n_heads <= 1 {
            let mut q_tmp = [Dy::ZERO; 256];
            for h in 0..self.n_heads {
                let kvh = h / heads_per_kv;
                let qh_raw = &q_all[h * hd..(h + 1) * hd];
                let oh = if let Some(qn) = qn_opt {
                    if hd <= 256 {
                        q_tmp[..hd].copy_from_slice(qh_raw);
                        rmsnorm_inplace_fast(tables, &mut q_tmp[..hd], qn, eps);
                        kv_caches[kvh].attend(
                            &q_tmp[..hd],
                            pos_mode,
                            pos,
                            self.attn_scale,
                            self.use_base_e,
                            self.emit_rule,
                            tables,
                            timings.as_deref_mut(),
                        )
                    } else {
                        let normed = rmsnorm_exact_fast(tables, qh_raw, qn, eps);
                        kv_caches[kvh].attend(
                            &normed,
                            pos_mode,
                            pos,
                            self.attn_scale,
                            self.use_base_e,
                            self.emit_rule,
                            tables,
                            timings.as_deref_mut(),
                        )
                    }
                } else {
                    kv_caches[kvh].attend(
                        qh_raw,
                        pos_mode,
                        pos,
                        self.attn_scale,
                        self.use_base_e,
                        self.emit_rule,
                        tables,
                        timings.as_deref_mut(),
                    )
                };
                attn_concat[h * hd..(h + 1) * hd].copy_from_slice(&oh);
            }
        } else {
            let t_att = timings.as_ref().map(|_| Instant::now());
            let attn_scale = self.attn_scale;
            let use_base_e = self.use_base_e;
            let emit_rule = self.emit_rule;
            parallel_for_mut(&mut attn_concat, hd, threads, |off0, off1, dst| {
                let h0 = off0 / hd;
                let h1 = off1 / hd;
                let mut q_tmp = [Dy::ZERO; 256];
                for (li, h) in (h0..h1).enumerate() {
                    let kvh = h / heads_per_kv;
                    let qh_raw = &q_all[h * hd..(h + 1) * hd];
                    let oh = if let Some(qn) = qn_opt {
                        if hd <= 256 {
                            q_tmp[..hd].copy_from_slice(qh_raw);
                            rmsnorm_inplace_fast(tables, &mut q_tmp[..hd], qn, eps);
                            kv_caches[kvh].attend(
                                &q_tmp[..hd],
                                pos_mode,
                                pos,
                                attn_scale,
                                use_base_e,
                                emit_rule,
                                tables,
                                None,
                            )
                        } else {
                            let normed = rmsnorm_exact_fast(tables, qh_raw, qn, eps);
                            kv_caches[kvh].attend(
                                &normed,
                                pos_mode,
                                pos,
                                attn_scale,
                                use_base_e,
                                emit_rule,
                                tables,
                                None,
                            )
                        }
                    } else {
                        kv_caches[kvh].attend(
                            qh_raw,
                            pos_mode,
                            pos,
                            attn_scale,
                            use_base_e,
                            emit_rule,
                            tables,
                            None,
                        )
                    };
                    dst[li * hd..(li + 1) * hd].copy_from_slice(&oh);
                }
            });
            if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_att) {
                tm.attn_qk_us += st.elapsed().as_micros() as u64;
            }
        }

        // 5. O projection + fused parallel residual add (with optional μP resid_mult)
        let t = timings.as_ref().map(|_| Instant::now());
        let inp_a = CodedInput::from_dy_par(
            &attn_concat,
            self.wo.group_chunks,
            self.wo.rht64_mask,
            self.emit_rule,
            threads,
        );
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t) {
            tm.emit_us += st.elapsed().as_micros() as u64;
        }
        let t = timings.as_ref().map(|_| Instant::now());
        self.wo
            .forward_input_add_resid_par(&inp_a, x_resid, self.resid_mult, threads);
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t) {
            tm.o_proj_us += st.elapsed().as_micros() as u64;
        }

        // 6. Fused Pre-MLP RMSNorm+Emit -> Fused gate+up+SwiGLU+Emit -> Fused down+resid!
        let inp_h2 = rmsnorm_and_emit_par(
            tables,
            x_resid,
            &self.ln2_gain,
            self.eps,
            self.w_gate.group_chunks,
            self.w_gate.rht64_mask,
            self.emit_rule,
            threads,
            timings.as_deref_mut(),
        );
        let t = timings.as_ref().map(|_| Instant::now());
        let inp_act = CodedLinear::forward_swiglu_to_coded_input_par(
            &self.w_gate,
            &self.w_up,
            &inp_h2,
            tables,
            self.use_base_e,
            self.w_down.group_chunks,
            self.w_down.rht64_mask,
            self.emit_rule,
            threads,
        );
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t) {
            tm.mlp_gate_up_us += st.elapsed().as_micros() as u64;
        }
        let t = timings.as_ref().map(|_| Instant::now());
        self.w_down
            .forward_input_add_resid_par(&inp_act, x_resid, self.resid_mult, threads);
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t) {
            tm.mlp_down_us += st.elapsed().as_micros() as u64;
        }
    }
}

/// Complete 100% end-to-end in-codebook Transformer Model (coded embeddings -> N blocks -> lm_head).
#[derive(Clone)]
pub struct CodedTransformerModel {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub profile_name: String,
    /// Coded token embeddings: `[vocab * (hidden / 4)]` Hurwitz `Symbol`s + per-token `Dy` scale
    /// (`embed[tok, 4c+k] = decode_w(embed_syms[tok, c])[k] * embed_scales[tok] * embed_mult`).
    pub embed_syms: Vec<Symbol>,
    pub embed_scales: Vec<Dy>,
    /// Optional μP embedding multiplier (`Dy::ONE` for Llama/Qwen, `12` for a μP-scaled model).
    pub embed_mult: Dy,
    /// Optional μP inverse logits divisor (`Dy::ONE` for Llama/Qwen, `1/4 = 2^-2` for a μP-scaled model).
    pub logits_inv_scale: Dy,
    pub pos_mode: PositionMode,
    pub kv_tail_len: u8,
    pub blocks: Vec<CodedTransformerBlock>,
    pub final_norm_gain: Vec<Dy>,
    pub eps: Dy,
    pub lm_head: CodedLinear,
    pub emit_rule: EmitRule,
    pub tables: ExactTables,
}

/// Per-sequence autoregressive state for [`CodedTransformerModel`].
#[derive(Clone)]
pub struct CodedModelState {
    pub pos: usize,
    pub kv: Vec<Vec<CodedHeadKvCache>>,
}

impl CodedTransformerModel {
    pub fn new_state(&self) -> CodedModelState {
        let kv = self
            .blocks
            .iter()
            .map(|b| {
                (0..b.n_kv_heads)
                    .map(|_| CodedHeadKvCache::new_with_tail(b.head_dim, self.kv_tail_len))
                    .collect()
            })
            .collect();
        CodedModelState { pos: 0, kv }
    }

    /// Update the active `EmitRule` across the model and all blocks (e.g. to sweep `max_terms = 1..4`).
    pub fn set_emit_rule(&mut self, rule: EmitRule) {
        self.emit_rule = rule;
        for blk in &mut self.blocks {
            blk.emit_rule = rule;
        }
    }

    pub fn body_weight_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.weight_bytes()).sum()
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.body_weight_bytes() + self.lm_head.weight_bytes()
    }

    /// Run one autoregressive decode step strictly in-codebook + exact dyadics (ZERO float ops!).
    pub fn forward_token(&self, token_id: usize, state: &mut CodedModelState) -> Vec<Dy> {
        self.forward_token_par(token_id, state, 1, true, None)
    }

    /// Run one autoregressive decode step with `threads` workers, optional `lm_head`, and optional
    /// per-op timing profiler.
    pub fn forward_token_par(
        &self,
        token_id: usize,
        state: &mut CodedModelState,
        threads: usize,
        compute_logits: bool,
        mut timings: Option<&mut CodedStepTimings>,
    ) -> Vec<Dy> {
        assert!(token_id < self.vocab);
        let t_emb = timings.as_ref().map(|_| Instant::now());
        let chunks = self.hidden / 4;
        let row = &self.embed_syms[token_id * chunks..(token_id + 1) * chunks];
        let eff_scale = self.embed_scales[token_id].mul(self.embed_mult);
        let mut x = vec![Dy::ZERO; self.hidden];
        for c in 0..chunks {
            let w = row[c].decode_w().0;
            for k in 0..4 {
                x[4 * c + k] = Dy::int(w[k] as i64).mul(eff_scale);
            }
        }
        if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_emb) {
            tm.embed_us += st.elapsed().as_micros() as u64;
        }

        let pos = state.pos;
        for (li, blk) in self.blocks.iter().enumerate() {
            blk.forward_token(
                &mut x,
                &mut state.kv[li],
                &self.pos_mode,
                pos,
                &self.tables,
                threads,
                timings.as_deref_mut(),
            );
        }
        state.pos += 1;

        let logits = if compute_logits {
            let t_norm = timings.as_ref().map(|_| Instant::now());
            let norm_out = rmsnorm_exact_fast(&self.tables, &x, &self.final_norm_gain, self.eps);
            if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_norm) {
                tm.rmsnorm_us += st.elapsed().as_micros() as u64;
            }
            let t_em = timings.as_ref().map(|_| Instant::now());
            let inp_f = CodedInput::from_dy_par(
                &norm_out,
                self.lm_head.group_chunks,
                self.lm_head.rht64_mask,
                self.emit_rule,
                threads,
            );
            if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_em) {
                tm.emit_us += st.elapsed().as_micros() as u64;
            }
            let t_lm = timings.as_ref().map(|_| Instant::now());
            let mut raw = self.lm_head.forward_input_par(&inp_f, threads);
            if self.logits_inv_scale != Dy::ONE {
                for v in raw.iter_mut() {
                    *v = v.mul(self.logits_inv_scale);
                }
            }
            if let (Some(tm), Some(st)) = (timings.as_deref_mut(), t_lm) {
                tm.lm_head_us += st.elapsed().as_micros() as u64;
            }
            raw
        } else {
            Vec::new()
        };

        if let Some(tm) = timings {
            tm.tokens += 1;
        }
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use twindragon_core::enumerate_rate_class;

    fn rand_linear(rows: usize, cols: usize, tail_len: u8, seed: u64) -> CodedLinear {
        let chunks = cols / 4;
        let cb = enumerate_rate_class(tail_len);
        let mut s = seed;
        let mut syms = Vec::with_capacity(rows * chunks);
        for _ in 0..(rows * chunks) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            syms.push(cb[((s >> 32) as usize) % cb.len()]);
        }
        CodedLinear::from_symbols_pow2(&syms, rows, chunks, tail_len, vec![-6; rows])
    }

    #[test]
    fn verify_coded_dy64_bit_exact() {
        let tables = ExactTables::new();
        let mut s = 0xDEAD_BEEF_CAFE_1234u64;
        let mut next = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        let mut vals: Vec<Dy> = vec![
            Dy::ZERO,
            Dy::ONE,
            Dy::int(-1),
            Dy::raw(1i128 << 47, -20),
            Dy::raw(-(1i128 << 48), -20),
            Dy::raw((1i128 << 48) - 1, 15),
            Dy::raw(-((1i128 << 48) - 1), -80),
            Dy::from_f64(0.123456789),
            Dy::from_f64(-3.1415926535),
            Dy::from_f64(1e-18),
            Dy::from_f64(-1e12),
        ];
        for _ in 0..400 {
            let r = next();
            let bits = ((r >> 58) & 63) as u32;
            let raw = (next() as i64) >> (bits.min(62));
            let e = ((next() % 200) as i32) - 100;
            vals.push(Dy::raw(raw as i128, e).renorm());
        }
        // Exhaustive pairs for add_dy64 and mul_dy64
        for &a in vals.iter().take(120) {
            assert!(fits_dy64(a));
            for &b in vals.iter().take(120) {
                let ref_add = a.add(b);
                let (am, ae) = add_dy64(a.m as i64, a.e, b.m as i64, b.e);
                assert_eq!(Dy::raw(am as i128, ae), ref_add, "add_dy64 mismatch a={a:?} b={b:?}");

                let ref_mul = a.mul(b);
                let (mm, me) = mul_dy64(a.m as i64, a.e, b.m as i64, b.e);
                assert_eq!(Dy::raw(mm as i128, me), ref_mul, "mul_dy64 mismatch a={a:?} b={b:?}");
            }
            // scale_acc_dy64 across wide i64 acc values
            for &acc in &[0i64, 1, -1, 42, -999999, 1i64 << 40, -(1i64 << 45), i64::MAX, i64::MIN] {
                let ref_sc = scale_acc_dy(acc, -7, a);
                let (sm, se) = scale_acc_dy64(acc, -7, a.m as i64, a.e);
                assert_eq!(
                    Dy::raw(sm as i128, se),
                    ref_sc,
                    "scale_acc_dy64 mismatch acc={acc} a={a:?}"
                );
            }
        }
        // Test exp2_dy64, exp2_dy64_compact, recip_dy64, silu_e_dy64_fast, silu2_dy64_fast
        let compact_tab = get_exp2_compact(&tables).expect("compact exp2 table valid");
        for &extra in &[
            Dy::ZERO,
            Dy::ONE,
            Dy::int(-1),
            Dy::int(-120),
            Dy::int(-121),
            Dy::raw((1i128 << 48) - 1, -48), // frac_48 = 0xFFFF_FFFF_FFFF
            Dy::raw(1, -48),                  // only lowest byte nonzero
            Dy::raw(1, -40),                  // byte 4 nonzero
        ] {
            let ref_e = tables.exp2(extra);
            let (em, ee) = exp2_dy64_compact(compact_tab, &tables, extra.m as i64, extra.e);
            assert_eq!(Dy::raw(em as i128, ee), ref_e, "exp2_dy64_compact mismatch d={extra:?}");
        }
        for i in -120..=120 {
            let d = Dy::from_f64((i as f64) * 0.137);
            let ref_se = tables.silu_e(d);
            let (sm, se) = silu_e_dy64_fast(compact_tab, &tables, d.m as i64, d.e);
            assert_eq!(Dy::raw(sm as i128, se), ref_se, "silu_e_dy64_fast mismatch d={d:?}");

            let ref_s2 = tables.silu2(d);
            let (sm2, se2) = silu2_dy64_fast(compact_tab, &tables, d.m as i64, d.e);
            assert_eq!(Dy::raw(sm2 as i128, se2), ref_s2, "silu2_dy64_fast mismatch d={d:?}");
        }
        // Test rmsnorm_exact_fast bit-exactness
        let x: Vec<Dy> = (0..128).map(|i| Dy::from_f64(((i as f64) - 63.5) * 0.07)).collect();
        let gain: Vec<Dy> = (0..128).map(|i| Dy::from_f64(0.5 + (i as f64) * 0.01)).collect();
        let eps = Dy::raw(1, -20);
        let ref_rn = tables.rmsnorm_exact(&x, &gain, eps);
        let fast_rn = rmsnorm_exact_fast(&tables, &x, &gain, eps);
        assert_eq!(fast_rn, ref_rn, "rmsnorm_exact_fast mismatch");
    }

    #[test]
    fn verify_dy_slice_to_symbols_t0_and_t2_snr() {
        let mut s = 0x1234_5678u64;
        let mut vals = Vec::with_capacity(256);
        for _ in 0..256 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((s >> 33) as i64 - (1i64 << 30)) as f64) / ((1i64 << 30) as f64);
            vals.push(Dy::from_f64(f * 1.7));
        }
        let snr = |syms: &[Symbol], exp: i32| -> f64 {
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for (c, sym) in syms.iter().enumerate() {
                let w = sym.decode_w().0;
                for k in 0..4 {
                    let t = vals[4 * c + k].to_f64();
                    let r = (w[k] as f64) * 2.0f64.powi(exp - 1);
                    sig += t * t;
                    err += (t - r) * (t - r);
                }
            }
            10.0 * (sig / err.max(1e-30)).log10()
        };
        let (s0, e0) = dy_slice_to_symbols(&vals, 0);
        let (s2, e2) = dy_slice_to_symbols(&vals, 2);
        let snr0 = snr(&s0, e0);
        let snr2 = snr(&s2, e2);
        assert!(snr0 > 7.5, "T=0 SNR too low: {snr0:.2} dB");
        assert!(
            snr2 > snr0 + 3.5,
            "T=2 SNR gain too low: {snr2:.2} dB vs T=0 {snr0:.2} dB"
        );
    }

    #[test]
    fn verify_end_to_end_in_codebook_transformer_deterministic_across_tokens() {
        let vocab = 32usize;
        let hidden = 64usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 16usize;
        let ff = 128usize;
        let tables = ExactTables::new();
        let attn_scale = tables.rsqrt(Dy::int(head_dim as i64));
        let rule = EmitRule {
            max_terms: 3,
            window: 16,
        };

        for (use_rope, kv_tail) in [(false, 0u8), (true, 2u8)] {
            let make_block = |seed: u64| CodedTransformerBlock {
                hidden,
                n_heads,
                n_kv_heads,
                head_dim,
                ln1_gain: vec![Dy::ONE; hidden],
                ln2_gain: vec![Dy::ONE; hidden],
                q_norm: Some(vec![Dy::ONE; head_dim]),
                k_norm: Some(vec![Dy::ONE; head_dim]),
                eps: Dy::raw(1, -20),
                wq: rand_linear(hidden, hidden, 2, seed + 1),
                wk: rand_linear(n_kv_heads * head_dim, hidden, 2, seed + 2),
                wv: rand_linear(n_kv_heads * head_dim, hidden, 2, seed + 3),
                wo: rand_linear(hidden, hidden, 2, seed + 4),
                w_gate: rand_linear(ff, hidden, 2, seed + 5),
                w_up: rand_linear(ff, hidden, 2, seed + 6),
                w_down: rand_linear(hidden, ff, 2, seed + 7),
                attn_scale,
                resid_mult: Dy::from_f64(0.5),
                use_base_e: use_rope,
                emit_rule: rule,
            };

            let cb0 = enumerate_rate_class(0);
            let mut s = 0x5555u64;
            let mut embed_syms = Vec::with_capacity(vocab * (hidden / 4));
            for _ in 0..(vocab * (hidden / 4)) {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                embed_syms.push(cb0[((s >> 32) as usize) % cb0.len()]);
            }

            let pos_mode = if use_rope {
                PositionMode::build_exact_dy_rope(head_dim, 32, 10000.0)
            } else {
                PositionMode::HurwitzRotor {
                    gens: vec![4, 5, 1, 2],
                }
            };

            let model = CodedTransformerModel {
                vocab,
                hidden,
                intermediate: ff,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_theta: 10000.0,
                profile_name: "Td-e2w".to_string(),
                embed_syms,
                embed_scales: vec![Dy::raw(1, -4); vocab],
                embed_mult: Dy::int(2),
                logits_inv_scale: Dy::raw(1, -1),
                pos_mode,
                kv_tail_len: kv_tail,
                blocks: vec![make_block(100), make_block(200)],
                final_norm_gain: vec![Dy::ONE; hidden],
                eps: Dy::raw(1, -20),
                lm_head: rand_linear(vocab, hidden, 2, 300),
                emit_rule: rule,
                tables: tables.clone(),
            };

            // Run 6 tokens (crosses the 4-token CodedValueStore seal boundary + 2 pending tokens!)
            let prompt = [3usize, 11, 7, 29, 0, 18];
            let mut st1 = model.new_state();
            let mut st2 = model.new_state();
            let mut tm = CodedStepTimings::default();
            let mut logits1 = Vec::new();
            for &tok in &prompt {
                logits1 = model.forward_token_par(tok, &mut st1, 2, true, Some(&mut tm));
                let logits2 = model.forward_token(tok, &mut st2);
                assert_eq!(logits1, logits2, "non-deterministic exact Dy logits at tok={tok}");
            }
            assert_eq!(st1.pos, prompt.len());
            assert!(st1.kv[0][0].v_sink.is_some()); // token 0 kept as exact sink
            assert_eq!(st1.kv[0][0].values[0].seq_chunks, 1); // tokens 1..4 sealed into CodedValueStore
            assert_eq!(st1.kv[0][0].v_pending.len(), 1); // token 5 pending
            assert_eq!(tm.tokens, prompt.len());
            assert!(logits1.iter().any(|d| !d.is_zero()));
        }
    }
}
