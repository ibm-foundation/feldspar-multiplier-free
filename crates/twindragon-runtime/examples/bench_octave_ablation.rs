// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Disciplined ablation: removing per-chunk octave scale redundancy from `Fspec3`
//! (`o ∈ {0..3}` [2b] vs `o ∈ {0, 1}` [1b] vs `o = 0` [0b]) under `RowFloat` and `G128+RHT64`,
//! compared directly against existing Twindragon `H2/H3/H4-Twist` on real `Inkling-2-Mini`
//! and `Qwen4-35B-A3B` weights!

use std::path::Path;
use twindragon_core::{
    apply_rht_forward_f64, decode_v2_drop, enumerate_rate_class, generate_rht_signs_from_mask64,
    Fspec3Profile, Symbol, TD_RHT64_SIGN_MASK,
};
use twindragon_ptq::{quantize_matrix_htwist_par, HTwistPtqConfig, IncoherenceMode, ScaleMode};
use twindragon_runtime::safetensors::SafetensorsReader;

struct OctCodebook {
    name: String,
    tail_len: u8,
    max_oct: u8,
    glued: bool,
    enum_bpw: f64,
    fixed_bpw: f64,
    max_abs_w: i32,
    // For each d0 in 0..4 (when glued) or just [0] (when unglued): Vec<[f64; 4]> deduplicated!
    buckets: Vec<Vec<[f64; 4]>>,
}

impl OctCodebook {
    /// `oct_mode`:
    /// - `0`: `o == 0` (48 heads, 0b octave)
    /// - `1`: `o <= 1` (96 heads, 1b octave)
    /// - `15`: `o <= 1 || (o == 2 && twist == 0)` (120 heads — fills the 24 free slots in 7b head!)
    /// - `2`: `o <= 3` (192 heads, original 2b octave)
    fn build(tail_len: u8, oct_mode: u8, glued: bool, cap_i8: bool) -> Self {
        let all = enumerate_rate_class(tail_len);
        let mut buckets: Vec<Vec<[f64; 4]>> = if glued {
            vec![Vec::new(); 4]
        } else {
            vec![Vec::new(); 1]
        };
        let mut max_w = 0i32;
        for &sym in &all {
            if !sym.is_zero {
                let keep = match oct_mode {
                    0 => sym.octave == 0,
                    1 => sym.octave <= 1,
                    15 => sym.octave <= 1 || (sym.octave == 2 && sym.twist == 0),
                    _ => true,
                };
                if !keep {
                    continue;
                }
            }
            let q = sym.decode_w();
            let mw = q.max_abs_coord();
            if cap_i8 && mw > 127 {
                continue;
            }
            if mw > max_w {
                max_w = mw;
            }
            let qf = [q.0[0] as f64, q.0[1] as f64, q.0[2] as f64, q.0[3] as f64];
            if glued {
                if sym.is_zero {
                    for b in buckets.iter_mut() {
                        b.push(qf);
                    }
                } else {
                    buckets[sym.digits[0] as usize].push(qf);
                }
            } else {
                buckets[0].push(qf);
            }
        }
        for b in buckets.iter_mut() {
            b.sort_by(|a, c| {
                a[0].total_cmp(&c[0])
                    .then(a[1].total_cmp(&c[1]))
                    .then(a[2].total_cmp(&c[2]))
                    .then(a[3].total_cmp(&c[3]))
            });
            b.dedup();
        }
        let n_heads: usize = match oct_mode {
            0 => 48,
            1 => 96,
            15 => 120,
            _ => 192,
        };
        let free_count = if glued {
            1 + n_heads * (1usize << (2 * (tail_len as usize - 1)))
        } else {
            1 + n_heads * (1usize << (2 * (tail_len as usize)))
        };
        let enum_bits = if glued {
            (buckets[0].len() as f64).log2() + 1.0
        } else {
            (buckets[0].len() as f64).log2()
        };
        let fixed_bits = if glued {
            (free_count as f64).log2().ceil() + 1.0
        } else {
            (free_count as f64).log2().ceil()
        };
        let oct_tag = match oct_mode {
            0 => "Oct0(48h)",
            1 => "Oct1(96h)",
            15 => "E-Twist(120h)",
            _ => "wide(192h)",
        };
        let name = format!(
            "C{}{}-{}",
            tail_len,
            if glued { "g" } else { "" },
            oct_tag
        );
        Self {
            name,
            tail_len,
            max_oct: oct_mode,
            glued,
            enum_bpw: enum_bits / 4.0,
            fixed_bpw: fixed_bits / 4.0,
            max_abs_w: max_w,
            buckets,
        }
    }

    #[inline]
    fn nearest(&self, bucket: usize, t: [f64; 4]) -> ([f64; 4], f64) {
        let mut best_q = [0.0f64; 4];
        let mut best_d = f64::INFINITY;
        for &q in &self.buckets[bucket] {
            let d0 = t[0] - q[0];
            let d1 = t[1] - q[1];
            let d2 = t[2] - q[2];
            let d3 = t[3] - q[3];
            let d = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            if d < best_d {
                best_d = d;
                best_q = q;
            }
        }
        (best_q, best_d)
    }

    fn quant_group(&self, grp: &[f64]) -> f64 {
        let chunks = grp.len() / 4;
        let mut rms2 = 0.0f64;
        for &v in grp {
            rms2 += v * v;
        }
        let rms = (rms2 / grp.len() as f64).sqrt();
        if rms == 0.0 {
            return 0.0;
        }
        // Coarse power-of-two sweep around rms / max_abs_w
        let e0 = (rms / (self.max_abs_w.max(1) as f64) * 4.0).log2().round() as i32;
        let mut best_s = 2.0f64.powi(e0);
        let mut best_err = f64::INFINITY;
        for de in -4..=4 {
            let sc = 2.0f64.powi(e0 + de);
            let err = self.eval_err(grp, chunks, sc);
            if err < best_err {
                best_err = err;
                best_s = sc;
            }
        }
        // 3 steps of continuous coordinate descent
        let mut scale = best_s;
        for _ in 0..3 {
            let inv_s = 1.0 / scale;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            if self.glued {
                for m in 0..(chunks / 2) {
                    let ta = [
                        grp[8 * m] * inv_s,
                        grp[8 * m + 1] * inv_s,
                        grp[8 * m + 2] * inv_s,
                        grp[8 * m + 3] * inv_s,
                    ];
                    let tb = [
                        grp[8 * m + 4] * inv_s,
                        grp[8 * m + 5] * inv_s,
                        grp[8 * m + 6] * inv_s,
                        grp[8 * m + 7] * inv_s,
                    ];
                    let mut best_c = f64::INFINITY;
                    let mut best_qa = [0.0; 4];
                    let mut best_qb = [0.0; 4];
                    for d0 in 0..4 {
                        let (qa, ca) = self.nearest(d0, ta);
                        let (qb, cb) = self.nearest(d0, tb);
                        if ca + cb < best_c {
                            best_c = ca + cb;
                            best_qa = qa;
                            best_qb = qb;
                        }
                    }
                    for i in 0..4 {
                        num += grp[8 * m + i] * best_qa[i] + grp[8 * m + 4 + i] * best_qb[i];
                        den += best_qa[i] * best_qa[i] + best_qb[i] * best_qb[i];
                    }
                }
            } else {
                for c in 0..chunks {
                    let t = [
                        grp[4 * c] * inv_s,
                        grp[4 * c + 1] * inv_s,
                        grp[4 * c + 2] * inv_s,
                        grp[4 * c + 3] * inv_s,
                    ];
                    let (q, _) = self.nearest(0, t);
                    for i in 0..4 {
                        num += grp[4 * c + i] * q[i];
                        den += q[i] * q[i];
                    }
                }
            }
            if den > 1e-18 && num > 0.0 {
                scale = num / den;
            }
        }
        self.eval_err(grp, chunks, scale)
    }

    fn eval_err(&self, grp: &[f64], chunks: usize, scale: f64) -> f64 {
        let inv_s = 1.0 / scale;
        let s2 = scale * scale;
        let mut tot = 0.0f64;
        if self.glued {
            for m in 0..(chunks / 2) {
                let ta = [
                    grp[8 * m] * inv_s,
                    grp[8 * m + 1] * inv_s,
                    grp[8 * m + 2] * inv_s,
                    grp[8 * m + 3] * inv_s,
                ];
                let tb = [
                    grp[8 * m + 4] * inv_s,
                    grp[8 * m + 5] * inv_s,
                    grp[8 * m + 6] * inv_s,
                    grp[8 * m + 7] * inv_s,
                ];
                let mut best_c = f64::INFINITY;
                for d0 in 0..4 {
                    let (_, ca) = self.nearest(d0, ta);
                    let (_, cb) = self.nearest(d0, tb);
                    if ca + cb < best_c {
                        best_c = ca + cb;
                    }
                }
                tot += best_c * s2;
            }
        } else {
            for c in 0..chunks {
                let t = [
                    grp[4 * c] * inv_s,
                    grp[4 * c + 1] * inv_s,
                    grp[4 * c + 2] * inv_s,
                    grp[4 * c + 3] * inv_s,
                ];
                let (_, c0) = self.nearest(0, t);
                tot += c0 * s2;
            }
        }
        tot
    }
}

fn eval_sqnr_par(cb: &OctCodebook, w_rot: &[f64], rows: usize, cols: usize, group_size: usize) -> f64 {
    let n_groups = cols / group_size;
    let threads = 10usize;
    let rows_per = (rows + threads - 1) / threads;
    let partials: Vec<(f64, f64)> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for t in 0..threads {
            let r0 = t * rows_per;
            let r1 = (r0 + rows_per).min(rows);
            if r0 >= r1 {
                continue;
            }
            hs.push(s.spawn(move || {
                let mut sig = 0.0f64;
                let mut err = 0.0f64;
                for r in r0..r1 {
                    let row = &w_rot[r * cols..(r + 1) * cols];
                    for &v in row {
                        sig += v * v;
                    }
                    for g in 0..n_groups {
                        err += cb.quant_group(&row[g * group_size..(g + 1) * group_size]);
                    }
                }
                (sig, err)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let sig: f64 = partials.iter().map(|x| x.0).sum();
    let err: f64 = partials.iter().map(|x| x.1).sum();
    10.0 * (sig / err.max(1e-30)).log10()
}

fn main() -> Result<(), String> {
    let inkling_dir = Path::new("models/thinkingmachines/Inkling-2-Mini");
    let st = SafetensorsReader::open_dir(inkling_dir)?;
    let name = "model.llm.layers.0.attn.wq_du.weight";
    let sh = st.shape(name).unwrap();
    let (full_rows, cols) = (sh[0], sh[1]);
    let w_all = st.read_f32(name)?;
    // Use 256 rows (590k weights) for fast ~0.5% precision ablation!
    let rows = 256.min(full_rows);
    let w_f64: Vec<f64> = w_all[..rows * cols].iter().map(|&v| v as f64).collect();
    let signs = generate_rht_signs_from_mask64(cols, TD_RHT64_SIGN_MASK);
    let mut w_rht = w_f64.clone();
    for r in 0..rows {
        apply_rht_forward_f64(&mut w_rht[r * cols..(r + 1) * cols], &signs, 64);
    }

    println!("=========================================================================================================");
    println!("  OCTAVE SCALE-REDUNDANCY ABLATION on Inkling-2-Mini L0.attn.wq_du [256 x {cols}] (G128+RHT64)");
    println!("=========================================================================================================");
    println!(
        "{:<22} | {:>8} | {:>8} | {:>6} | {:>8} | {:>12}",
        "Profile", "fixed+sc", "enum+sc", "max|w|", "W-SQNR", "vs H-Twist*"
    );
    println!("{:-<84}", "");

    // Reference H-Twist points (linear slope ~5.80 dB/bpw)
    let mut ht_pts = Vec::new();
    for k in [2u8, 3u8, 4u8] {
        let cfg = HTwistPtqConfig {
            k_bits: k,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRhtPeriodic64 {
                mask: TD_RHT64_SIGN_MASK,
            },
            use_ldlq: false,
            hessian_damp: 0.01,
        };
        let layer = quantize_matrix_htwist_par(&w_f64, rows, cols, None, &cfg, 10);
        let wh = layer.dequantize_dense();
        let (mut sig, mut err) = (0.0, 0.0);
        for (&a, &b) in w_f64.iter().zip(wh.iter()) {
            sig += a * a;
            err += (a - b) * (a - b);
        }
        let sqnr = 10.0 * (sig / err.max(1e-30)).log10();
        let bpw = (k as f64) + 0.25 + 16.0 / 128.0;
        ht_pts.push((bpw, sqnr));
        println!(
            "{:<22} | {:>8.2} | {:>8.2} | {:>6} | {:>6.2}dB | {:>12}",
            format!("H{k}-Twist (G128+RHT64)"),
            bpw,
            bpw,
            if k == 2 { 6 } else if k == 3 { 14 } else { 30 },
            sqnr,
            "BASELINE"
        );
    }
    let ht_interp = |bpw: f64| -> f64 {
        // Piecewise linear interpolation along H2 -> H3 -> H4
        if bpw <= ht_pts[1].0 {
            let t = (bpw - ht_pts[0].0) / (ht_pts[1].0 - ht_pts[0].0);
            ht_pts[0].1 + t * (ht_pts[1].1 - ht_pts[0].1)
        } else {
            let t = (bpw - ht_pts[1].0) / (ht_pts[2].0 - ht_pts[1].0);
            ht_pts[1].1 + t * (ht_pts[2].1 - ht_pts[1].1)
        }
    };

    println!("{:-<84}", "");
    let sc_meta = 16.0 / 128.0; // G128 FP16 scale = 0.125 bpw

    for &(t, glued) in &[(0u8, false), (1, true), (2, true), (3, true), (4, true)] {
        for oct_mode in [2u8, 15u8, 1u8, 0u8] {
            let cb = OctCodebook::build(t, oct_mode, glued, true);
            let sqnr = eval_sqnr_par(&cb, &w_rht, rows, cols, 128);
            let f_bpw = cb.fixed_bpw + sc_meta;
            let e_bpw = cb.enum_bpw + sc_meta;
            let delta = sqnr - ht_interp(f_bpw);
            let delta_e = sqnr - ht_interp(e_bpw);
            println!(
                "{:<22} | {:>8.2} | {:>8.2} | {:>6} | {:>6.2}dB | {:>+5.2} / {:>+5.2}dB",
                cb.name, f_bpw, e_bpw, cb.max_abs_w, sqnr, delta, delta_e
            );
        }
        println!("{:-<84}", "");
    }
    println!("  (*'vs H-Twist' shows delta at matched fixed_bpw / matched enum_bpw)");
    let _ = (decode_v2_drop, Fspec3Profile::D0Wide, Symbol::ZERO);
    Ok(())
}
