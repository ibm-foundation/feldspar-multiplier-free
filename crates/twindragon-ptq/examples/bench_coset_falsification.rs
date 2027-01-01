// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Falsification benchmark comparing Hurwitz algebraic coset / Voronoi-boundary constraints
//! against the unrestricted H-Twist baseline on:
//!   1. Standard Gaussian weights (with both RTN and correlated-Hessian Block-4 LDLQ + RHT-64)
//!   2. Real Transformer BF16 weight blocks loaded from safetensors (RTN and Block-4 LDLQ + RHT-64)

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use twindragon_core::{apply_rht_forward_f64, apply_rht_inverse_f64, F24_LUT, F600_LUT};
use twindragon_ptq::{
    quantize_matrix_htwist_constrained_par, HTwistCosetConstraint, HTwistPreparedHessian,
    HTwistPtqConfig, IncoherenceMode, ScaleMode,
};

fn next_u64(st: &mut u64) -> u64 {
    *st = st
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *st
}

fn next_gauss(st: &mut u64) -> f64 {
    // Box-Muller
    let u1 = (((next_u64(st) >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
    let u2 = ((next_u64(st) >> 11) as f64) / ((1u64 << 53) as f64);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Build a realistic correlated non-isotropic activation Hessian `H = (1/N) X^T X`
/// with heavy-tailed channel energies and AR(1) + low-rank correlations.
fn build_correlated_hessian(cols: usize, seed: u64) -> Vec<f64> {
    let mut st = seed;
    let n_samples = cols * 2;
    // Per-channel scale with realistic heavy-tailed outlier channels (like LLM activations)
    let mut ch_scale = vec![1.0f64; cols];
    for j in 0..cols {
        ch_scale[j] = if j % 37 == 0 {
            4.5
        } else if j % 13 == 0 {
            2.2
        } else {
            0.7 + 0.6 * ((j % 11) as f64 / 10.0)
        };
    }
    let mut h = vec![0.0f64; cols * cols];
    let mut x = vec![0.0f64; cols];
    for _ in 0..n_samples {
        let mut prev = 0.0f64;
        let common = next_gauss(&mut st) * 0.35;
        for j in 0..cols {
            let z = 0.55 * prev + 0.835 * next_gauss(&mut st) + if j % 4 == 0 { common } else { -0.5 * common };
            prev = z;
            x[j] = z * ch_scale[j];
        }
        for i in 0..cols {
            let xi = x[i];
            let row = &mut h[i * cols..(i + 1) * cols];
            for j in 0..cols {
                row[j] += xi * x[j];
            }
        }
    }
    let inv_n = 1.0 / (n_samples as f64);
    for v in &mut h {
        *v *= inv_n;
    }
    h
}

/// Find the largest `max_norm_v` such that `NormShellBall { max_norm_v }.codebook_size(k_bits) <= target`.
fn iso_count_norm_ball(k_bits: u8, target: u64) -> i32 {
    let max_odd = (1i32 << k_bits) - 1;
    let mut lo = 1i32;
    let mut hi = 2 * max_odd * max_odd;
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if (HTwistCosetConstraint::NormShellBall { max_norm_v: mid }).codebook_size(k_bits) <= target
        {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Read a `[rows x cols]` BF16 sub-block from a safetensors file given exact header tensor name.
fn load_safetensors_bf16_block(
    path: &str,
    tensor_name: &str,
    max_rows: usize,
    max_cols: usize,
) -> Option<(Vec<f64>, usize, usize)> {
    let mut f = File::open(path).ok()?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes).ok()?;
    let hdr_str = String::from_utf8(hdr_bytes).ok()?;

    // Minimal targeted parser for `"tensor_name":{"dtype":"BF16","shape":[R,C],"data_offsets":[A,B]}`
    let needle = format!("\"{tensor_name}\"");
    let pos = hdr_str.find(&needle)?;
    let sub = &hdr_str[pos..];
    let sh_pos = sub.find("\"shape\":[")? + 9;
    let sh_end = sub[sh_pos..].find(']')? + sh_pos;
    let dims: Vec<usize> = sub[sh_pos..sh_end]
        .split(',')
        .map(|s| s.trim().parse().ok())
        .collect::<Option<Vec<_>>>()?;
    if dims.len() != 2 {
        return None;
    }
    let off_pos = sub.find("\"data_offsets\":[")? + 16;
    let off_end = sub[off_pos..].find(']')? + off_pos;
    let offs: Vec<u64> = sub[off_pos..off_end]
        .split(',')
        .map(|s| s.trim().parse().ok())
        .collect::<Option<Vec<_>>>()?;

    let full_rows = dims[0];
    let full_cols = dims[1];
    let rows = max_rows.min(full_rows);
    let cols = max_cols.min(full_cols);
    let data_start = 8 + hdr_len as u64 + offs[0];

    let mut out = vec![0.0f64; rows * cols];
    let mut row_bytes = vec![0u8; cols * 2];
    for r in 0..rows {
        let row_off = data_start + (r * full_cols * 2) as u64;
        f.seek(SeekFrom::Start(row_off)).ok()?;
        f.read_exact(&mut row_bytes).ok()?;
        for c in 0..cols {
            let b16 = u16::from_le_bytes([row_bytes[2 * c], row_bytes[2 * c + 1]]);
            let f32_bits = (b16 as u32) << 16;
            out[r * cols + c] = f32::from_bits(f32_bits) as f64;
        }
    }
    Some((out, rows, cols))
}

fn run_suite(
    label: &str,
    w: &[f64],
    rows: usize,
    cols: usize,
    h: &[f64],
    use_ldlq: bool,
    use_rht: bool,
) {
    println!("\n==================================================================================================================================");
    println!(
        "BENCHMARK: {label} [{rows}x{cols}] | LDLQ={} | RHT-64={} | G128 FP16 scales (+0.125 bpw)",
        use_ldlq, use_rht
    );
    println!("==================================================================================================================================");
    let incoh = if use_rht {
        IncoherenceMode::RightRht {
            block_size: 64,
            seed: 0xF31D_BEEF,
        }
    } else {
        IncoherenceMode::None
    };
    let prepared = if use_ldlq {
        Some(HTwistPreparedHessian::prepare(h, cols, incoh, 0.01, 4))
    } else {
        None
    };

    for k_bits in [2u8, 3u8, 4u8] {
        let target_k00 = 1u64 << (4 * k_bits as u32);
        let r_iso = iso_count_norm_ball(k_bits, target_k00);
        let max_odd = (1i32 << k_bits) - 1;
        let r_t0_corner = max_odd * max_odd; // clips only outer t=1 corners past t=0 circumsphere

        let cases: Vec<(&str, HTwistCosetConstraint)> = vec![
            ("Unrestricted (base)", HTwistCosetConstraint::Unrestricted),
            ("IdealCosetD4 (p0=0)", HTwistCosetConstraint::IdealCosetD4),
            ("NormMod4Even (p01=0)", HTwistCosetConstraint::NormMod4Even),
            ("PureUntwistedZ4 (t=0)", HTwistCosetConstraint::PureUntwistedZ4),
            ("D4NoTwist (t=0,p0=0)", HTwistCosetConstraint::IdealCosetD4NoTwist),
            ("NormBall(iso-K.00)", HTwistCosetConstraint::NormShellBall { max_norm_v: r_iso }),
            ("NormBall(t0-sphere)", HTwistCosetConstraint::NormShellBall { max_norm_v: r_t0_corner }),
        ];

        println!(
            "\n--- K = {k_bits} (iso-K.00 ball N_max={r_iso}, t0-sphere N_max={r_t0_corner}) ---"
        );
        println!(
            "{:<22} | {:>8} | {:>7} | {:>7} | {:>9} | {:>9} | {:>9} | {:>8} | {:>8} | {:>7}",
            "Variant", "|C|", "EffBPW", "EntBPW", "W-SQNR", "H-SQNR", "W-MSE", "RD-Eff*", "H-Eff*", "Max||w||1"
        );
        println!("{}", "-".repeat(126));

        let cfg = HTwistPtqConfig {
            k_bits,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: incoh,
            use_ldlq,
            hessian_damp: 0.01,
        };

        for (name, constraint) in cases {
            let layer = quantize_matrix_htwist_constrained_par(
                w,
                rows,
                cols,
                prepared.as_ref(),
                &cfg,
                constraint,
                4,
            );
            let m = layer.evaluate(w, Some(h));
            let w_hat = layer.dequantize_dense();
            let mse: f64 = w
                .iter()
                .zip(w_hat.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / (w.len() as f64);

            let eff_bpw = layer.effective_bits_per_weight(constraint);
            let ent_bpw = layer.empirical_entropy_bpw();
            // Rate-distortion efficiency relative to Gaussian RD slope 6.0206 dB/bit (higher = better Pareto!)
            // Compare using BASE bpw (excluding shared 0.125 scale overhead) or full eff_bpw: both differ by constant 0.75 dB.
            let rd_eff_w = m.weight_sqnr_db - 6.020599913279624 * eff_bpw;
            let rd_eff_h = m.hessian_sqnr_db - 6.020599913279624 * eff_bpw;

            let obs_max_l1 = layer
                .symbols
                .iter()
                .map(|s| {
                    let q = s.decode_w().0;
                    q[0].abs() + q[1].abs() + q[2].abs() + q[3].abs()
                })
                .max()
                .unwrap_or(0);
            let tw_frac = layer.symbols.iter().filter(|s| s.twist != 0).count() as f64
                / layer.symbols.len() as f64;
            let cb_sz = constraint.codebook_size(k_bits);

            println!(
                "{:<22} | {:>8} | {:>7.3} | {:>7.3} | {:>7.3}dB | {:>7.3}dB | {:>9.2e} | {:>+7.3} | {:>+7.3} | {:>3} (t1={:.0}%)",
                name,
                cb_sz,
                eff_bpw,
                ent_bpw,
                m.weight_sqnr_db,
                m.hessian_sqnr_db,
                mse,
                rd_eff_w,
                rd_eff_h,
                obs_max_l1,
                tw_frac * 100.0
            );
        }
    }
    println!("* RD-Eff = SQNR_dB - 6.0206 * EffBPW (dB relative to asymptotic Gaussian RD slope; higher is strictly better).");
}

fn round_f16(v: f64) -> f64 {
    let bits = (v as f32).to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    let h: u16 = if exp <= 0 {
        if exp < -10 {
            sign as u16
        } else {
            (sign | ((mant | 0x0080_0000) >> (14 - exp))) as u16
        }
    } else if exp >= 31 {
        (sign | 0x7C00) as u16
    } else {
        let r = (mant + 0x0000_1000) >> 13;
        if r == 0x0400 {
            (sign | (((exp + 1) as u32) << 10)) as u16
        } else {
            (sign | ((exp as u32) << 10) | r) as u16
        }
    };
    let s2 = ((h as u32) & 0x8000) << 16;
    let e2 = ((h >> 10) & 0x1F) as i32;
    let m2 = (h & 0x03FF) as u32;
    if e2 == 0 {
        if m2 == 0 {
            return f32::from_bits(s2) as f64;
        }
        let mut m = m2;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(s2 | (((e + 127) as u32) << 23) | (m << 13)) as f64
    } else if e2 == 31 {
        f32::from_bits(s2 | 0x7F80_0000 | (m2 << 13)) as f64
    } else {
        f32::from_bits(s2 | (((e2 - 15 + 127) as u32) << 23) | (m2 << 13)) as f64
    }
}

/// Evaluate a general 4D codebook (`F24_LUT` or `F600_LUT`, or a subset thereof) with G128 FP16
/// group scales, optional RHT-64, and optional exact Block-4 LDLQ (full 4x4 D_c metric search).
fn eval_polytope_codebook(
    name: &str,
    codebook: &[[i8; 4]],
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    h: &[f64],
    prepared: Option<&HTwistPreparedHessian>,
    use_ldlq: bool,
) {
    let chunks = cols / 4;
    let group_chunks = 32usize; // G128
    let group_elems = 128usize;
    let num_groups = chunks / group_chunks;

    let cb_f64: Vec<[f64; 4]> = codebook
        .iter()
        .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64, v[3] as f64])
        .collect();
    let cb_rms = (cb_f64
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) * 0.25)
        .sum::<f64>()
        / cb_f64.len() as f64)
        .sqrt();

    let quant_eucl = |v: [f64; 4]| -> (usize, [f64; 4]) {
        let mut bi = 0usize;
        let mut bd = f64::INFINITY;
        for (i, c) in cb_f64.iter().enumerate() {
            let d = (v[0] - c[0]).powi(2)
                + (v[1] - c[1]).powi(2)
                + (v[2] - c[2]).powi(2)
                + (v[3] - c[3]).powi(2);
            if d < bd {
                bd = d;
                bi = i;
            }
        }
        (bi, cb_f64[bi])
    };

    let quant_metric = |v: [f64; 4], dc: &[[f64; 4]; 4]| -> (usize, [f64; 4]) {
        let mut bi = 0usize;
        let mut bd = f64::INFINITY;
        for (i, c) in cb_f64.iter().enumerate() {
            let e = [v[0] - c[0], v[1] - c[1], v[2] - c[2], v[3] - c[3]];
            let mut d = 0.0;
            for r in 0..4 {
                d += e[r] * (dc[r][0] * e[0] + dc[r][1] * e[1] + dc[r][2] * e[2] + dc[r][3] * e[3]);
            }
            if d < bd {
                bd = d;
                bi = i;
            }
        }
        (bi, cb_f64[bi])
    };

    let calibrate_scale = |ws: &[f64], h_diag: Option<&[f64]>| -> f64 {
        let mut w_ss = 0.0;
        let mut h_sum = 0.0;
        for i in 0..ws.len() {
            let hi = h_diag.map(|d| d[i].max(1e-12)).unwrap_or(1.0);
            w_ss += hi * ws[i] * ws[i];
            h_sum += hi;
        }
        let rms = (w_ss / h_sum.max(1e-12)).sqrt();
        if rms < 1e-15 {
            return 0.0;
        }
        let s0 = rms / cb_rms;
        let mut best_s = s0;
        let mut best_e = f64::INFINITY;
        let mut qs = vec![[0.0f64; 4]; group_chunks];
        for &mult in &[0.55, 0.70, 0.85, 0.95, 1.05, 1.18, 1.35, 1.55, 1.80] {
            let s = s0 * mult;
            let inv_s = 1.0 / s;
            let mut num = 0.0;
            let mut den = 0.0;
            for c in 0..group_chunks {
                let v = [
                    ws[4 * c] * inv_s,
                    ws[4 * c + 1] * inv_s,
                    ws[4 * c + 2] * inv_s,
                    ws[4 * c + 3] * inv_s,
                ];
                let (_, q) = quant_eucl(v);
                qs[c] = q;
                for i in 0..4 {
                    let idx = 4 * c + i;
                    let hi = h_diag.map(|d| d[idx].max(1e-12)).unwrap_or(1.0);
                    num += hi * ws[idx] * q[i];
                    den += hi * q[i] * q[i];
                }
            }
            if den > 1e-12 && num > 0.0 {
                let s_opt = round_f16(num / den).max(1e-7);
                let mut err = 0.0;
                for c in 0..group_chunks {
                    for i in 0..4 {
                        let idx = 4 * c + i;
                        let hi = h_diag.map(|d| d[idx].max(1e-12)).unwrap_or(1.0);
                        let d = ws[idx] - qs[c][i] * s_opt;
                        err += hi * d * d;
                    }
                }
                if err < best_e {
                    best_e = err;
                    best_s = s_opt;
                }
            }
        }
        best_s
    };

    let signs = prepared
        .and_then(|p| p.in_signs.as_deref())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| twindragon_core::generate_rht_signs(cols, 0xF31D_BEEF));

    let mut w_hat = vec![0.0f64; rows * cols];
    let mut counts = vec![0usize; codebook.len()];

    for r in 0..rows {
        let mut w_rot = w_orig[r * cols..(r + 1) * cols].to_vec();
        apply_rht_forward_f64(&mut w_rot, &signs, 64);
        let mut w_work = w_rot.clone();
        let mut gscales = vec![1.0f64; num_groups];
        for g in 0..num_groups {
            gscales[g] = calibrate_scale(
                &w_rot[g * group_elems..(g + 1) * group_elems],
                prepared.map(|ph| &ph.h_diag[g * group_elems..(g + 1) * group_elems]),
            );
        }
        let mut idxs = vec![0usize; chunks];
        if use_ldlq {
            let ph = prepared.unwrap();
            let mut g_num = vec![0.0f64; num_groups];
            let mut g_den = vec![0.0f64; num_groups];
            for c in (0..chunks).rev() {
                let g = c / group_chunks;
                let s = gscales[g];
                let inv_s = if s > 1e-15 { 1.0 / s } else { 0.0 };
                let wt = [
                    w_work[4 * c],
                    w_work[4 * c + 1],
                    w_work[4 * c + 2],
                    w_work[4 * c + 3],
                ];
                let target = [wt[0] * inv_s, wt[1] * inv_s, wt[2] * inv_s, wt[3] * inv_s];
                let dc = &ph.ldl.d_blocks[c];
                let (idx, q) = quant_metric(target, dc);
                idxs[c] = idx;
                counts[idx] += 1;
                for i in 0..4 {
                    let dq = dc[i][0] * q[0] + dc[i][1] * q[1] + dc[i][2] * q[2] + dc[i][3] * q[3];
                    g_num[g] += wt[i] * dq;
                    g_den[g] += q[i] * dq;
                }
                let ec = [
                    w_rot[4 * c] - q[0] * s,
                    w_rot[4 * c + 1] - q[1] * s,
                    w_rot[4 * c + 2] - q[2] * s,
                    w_rot[4 * c + 3] - q[3] * s,
                ];
                for i in 0..c {
                    let lci = ph.ldl.l_block(c, i);
                    for m in 0..4 {
                        w_work[4 * i + m] += lci[0][m] * ec[0]
                            + lci[1][m] * ec[1]
                            + lci[2][m] * ec[2]
                            + lci[3][m] * ec[3];
                    }
                }
            }
            for g in 0..num_groups {
                if gscales[g] > 1e-15 && g_den[g] > 1e-12 && g_num[g] > 0.0 {
                    let s_opt = (g_num[g] / g_den[g]).clamp(gscales[g] * 0.80, gscales[g] * 1.25);
                    gscales[g] = round_f16(s_opt).max(1e-7);
                }
            }
        } else {
            for c in 0..chunks {
                let s = gscales[c / group_chunks];
                let inv_s = if s > 1e-15 { 1.0 / s } else { 0.0 };
                let v = [
                    w_rot[4 * c] * inv_s,
                    w_rot[4 * c + 1] * inv_s,
                    w_rot[4 * c + 2] * inv_s,
                    w_rot[4 * c + 3] * inv_s,
                ];
                let (idx, _) = quant_eucl(v);
                idxs[c] = idx;
                counts[idx] += 1;
            }
        }
        let dst = &mut w_hat[r * cols..(r + 1) * cols];
        for c in 0..chunks {
            let s = gscales[c / group_chunks];
            let q = cb_f64[idxs[c]];
            for i in 0..4 {
                dst[4 * c + i] = q[i] * s;
            }
        }
        apply_rht_inverse_f64(dst, &signs, 64);
    }

    let mut sig_w = 0.0;
    let mut err_w = 0.0;
    for (&a, &b) in w_orig.iter().zip(w_hat.iter()) {
        sig_w += a * a;
        err_w += (a - b) * (a - b);
    }
    let w_sqnr = 10.0 * (sig_w / err_w.max(1e-30)).log10();
    let mse = err_w / w_orig.len() as f64;

    let mut sig_h = 0.0;
    let mut err_h = 0.0;
    for r in 0..rows {
        let wr = &w_orig[r * cols..(r + 1) * cols];
        let wh = &w_hat[r * cols..(r + 1) * cols];
        for i in 0..cols {
            let hrow = &h[i * cols..(i + 1) * cols];
            let mut sv = 0.0;
            let mut se = 0.0;
            for j in 0..cols {
                sv += hrow[j] * wr[j];
                se += hrow[j] * (wr[j] - wh[j]);
            }
            sig_h += wr[i] * sv;
            err_h += (wr[i] - wh[i]) * se;
        }
    }
    let h_sqnr = 10.0 * (sig_h / err_h.max(1e-30)).log10();

    let eff_bpw = (codebook.len() as f64).log2() / 4.0 + 0.125;
    let tot = (rows * chunks) as f64;
    let mut h_sym = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / tot;
            h_sym -= p * p.log2();
        }
    }
    let ent_bpw = h_sym / 4.0 + 0.125;
    let max_l1 = codebook
        .iter()
        .map(|v| (v[0] as i32).abs() + (v[1] as i32).abs() + (v[2] as i32).abs() + (v[3] as i32).abs())
        .max()
        .unwrap_or(0);
    let rd_eff_w = w_sqnr - 6.020599913279624 * eff_bpw;
    let rd_eff_h = h_sqnr - 6.020599913279624 * eff_bpw;

    println!(
        "{:<22} | {:>8} | {:>7.3} | {:>7.3} | {:>7.3}dB | {:>7.3}dB | {:>9.2e} | {:>+7.3} | {:>+7.3} | {:>3}",
        name,
        codebook.len(),
        eff_bpw,
        ent_bpw,
        w_sqnr,
        h_sqnr,
        mse,
        rd_eff_w,
        rd_eff_h,
        max_l1
    );
}

fn main() {
    // 1. Gaussian test tensor [256 x 512] with correlated non-isotropic Hessian
    let g_rows = 256usize;
    let g_cols = 512usize;
    let mut st = 0x1234_5678_9ABC_DEF0u64;
    let w_gauss: Vec<f64> = (0..g_rows * g_cols).map(|_| next_gauss(&mut st) * 0.04).collect();
    let h_gauss = build_correlated_hessian(g_cols, 0xCAFE_BABE_0001);

    let incoh = IncoherenceMode::RightRht {
        block_size: 64,
        seed: 0xF31D_BEEF,
    };
    let prep_g = HTwistPreparedHessian::prepare(&h_gauss, g_cols, incoh, 0.01, 4);

    // Quick focused polytope comparison: Td-24 (1.625) & Td-600 (2.125) vs H-Twist K=1,2 & IdealCosetD4 K=2
    let st_path = "models/thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors";
    let (w_wq, r_wq, c_wq) =
        load_safetensors_bf16_block(st_path, "model.llm.layers.0.attn.wq_du.weight", 256, 512)
            .expect("load wq_du");
    let h_wq = build_correlated_hessian(c_wq, 0xDEAD_C0DE_0002);
    let prep_wq = HTwistPreparedHessian::prepare(&h_wq, c_wq, incoh, 0.01, 4);

    // Also test Td-24 5-bit (32 pts = 1.25 base / 1.375 G128: U_24 + 0.5*Q8) and Td-600 minus outer 16 corners (240 pts, max||w||1=48)
    let mut f24_5bit: Vec<[i8; 4]> = F24_LUT[0..12].to_vec();
    f24_5bit.extend_from_slice(&F24_LUT[32..44]); // 24 pts U_24
    for ax in 0..4 {
        let mut p = [0i8; 4]; p[ax] = 1; f24_5bit.push(p);
        let mut n = [0i8; 4]; n[ax] = -1; f24_5bit.push(n);
    }

    for (label, w, rows, cols, h, prep, use_ldlq) in [
        ("Gaussian RTN", &w_gauss[..], g_rows, g_cols, &h_gauss[..], &prep_g, false),
        ("Gaussian Block-4 LDLQ", &w_gauss[..], g_rows, g_cols, &h_gauss[..], &prep_g, true),
        ("Real wq_du RTN", &w_wq[..], r_wq, c_wq, &h_wq[..], &prep_wq, false),
        ("Real wq_du Block-4 LDLQ", &w_wq[..], r_wq, c_wq, &h_wq[..], &prep_wq, true),
    ] {
        println!("\n=============================================================================================================================");
        println!("POLYTOPE vs H-TWIST COMPARISON: {label} [{rows}x{cols}] | G128 FP16 (+0.125 bpw) | RHT-64");
        println!("=============================================================================================================================");
        println!(
            "{:<22} | {:>8} | {:>7} | {:>7} | {:>9} | {:>9} | {:>9} | {:>8} | {:>8} | {:>7}",
            "Profile", "|C|", "EffBPW", "EntBPW", "W-SQNR", "H-SQNR", "W-MSE", "RD-Eff*", "H-Eff*", "Max||w||1"
        );
        println!("{}", "-".repeat(125));
        eval_polytope_codebook("Td-24 (5-bit, 32pt)", &f24_5bit, w, rows, cols, h, Some(prep), use_ldlq);
        eval_polytope_codebook("Td-24 (6-bit, F24_LUT)", &F24_LUT, w, rows, cols, h, Some(prep), use_ldlq);
        eval_polytope_codebook("Td-600 (8-bit, F600)", &F600_LUT, w, rows, cols, h, Some(prep), use_ldlq);

        for (name, k_bits, constraint) in [
            ("H-Twist K=1 (base)", 1u8, HTwistCosetConstraint::Unrestricted),
            ("IdealCosetD4 K=2", 2u8, HTwistCosetConstraint::IdealCosetD4),
            ("H-Twist K=2 (base)", 2u8, HTwistCosetConstraint::Unrestricted),
        ] {
            let cfg = HTwistPtqConfig {
                k_bits,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                incoherence: incoh,
                use_ldlq,
                hessian_damp: 0.01,
            };
            let layer = quantize_matrix_htwist_constrained_par(
                w,
                rows,
                cols,
                if use_ldlq { Some(prep) } else { None },
                &cfg,
                constraint,
                4,
            );
            let m = layer.evaluate(w, Some(h));
            let w_hat = layer.dequantize_dense();
            let mse: f64 = w.iter().zip(w_hat.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / w.len() as f64;
            let eff_bpw = layer.effective_bits_per_weight(constraint);
            let ent_bpw = layer.empirical_entropy_bpw();
            let max_l1 = layer.symbols.iter().map(|s| {
                let q = s.decode_w().0;
                q[0].abs() + q[1].abs() + q[2].abs() + q[3].abs()
            }).max().unwrap_or(0);
            println!(
                "{:<22} | {:>8} | {:>7.3} | {:>7.3} | {:>7.3}dB | {:>7.3}dB | {:>9.2e} | {:>+7.3} | {:>+7.3} | {:>3}",
                name,
                constraint.codebook_size(k_bits),
                eff_bpw,
                ent_bpw,
                m.weight_sqnr_db,
                m.hessian_sqnr_db,
                mse,
                m.weight_sqnr_db - 6.020599913279624 * eff_bpw,
                m.hessian_sqnr_db - 6.020599913279624 * eff_bpw,
                max_l1
            );
        }
    }
    // Keep run_suite referenced so no dead_code warning
    if false {
        run_suite("", &w_gauss, g_rows, g_cols, &h_gauss, false, true);
    }
}
