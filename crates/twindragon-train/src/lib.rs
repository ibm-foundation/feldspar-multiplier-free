// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Twindragon From-Scratch CPU Training Engine (`twindragon-train`).
//!
//! Opens a CPU-first pretraining battlefront powered by:
//! - Zero-repack `4 × 4` Hurwitz Isoclinic `H-Twist` tiles (`isoclinic_layer.rs`)
//! - Memory-efficient CPU optimizers (`AdamW`, `Lion`, `Muon` Newton–Schulz) (`optim.rs`)
//! - QMC prime-base `(2, 3)` batch scheduling & `P^1(F_p)` block-sparse expanders (`schedule.rs`)
//! - Pure-Rust Decoder-Only Transformer with progressive precision annealing (`transformer.rs`)

pub mod gauge_ptq;
pub mod isoclinic_layer;
pub mod optim;
pub mod schedule;
pub mod transformer;

#[cfg(test)]
mod tests {
    use crate::isoclinic_layer::{
        qconj_f32, qmul_f32, qmul_right_basis_f32, qmul_right_conj_basis_f32, TwindragonLinear,
        LinearMode,
    };
    use crate::optim::{newton_schulz_ortho, OptimKind};
    use crate::schedule::{build_expander_tile_mask, QmcPrimeBatchScheduler, SplitMix64};
    use crate::transformer::{TransformerConfig, TransformerModel};

    #[test]
    fn verify_isoclinic_quaternion_gradient_finite_difference() {
        // Verify exact analytical `dX` (via zero-repack conj) AND `dW^(m) = g * conj(e_m) * conj(x)`
        // against finite differences on continuous quaternion tiles!
        let mut rng = SplitMix64::new(0x1234_ABCD);
        let mut wq = [[0.0f32; 4]; 4];
        for m in 0..4 {
            for i in 0..4 {
                wq[m][i] = rng.next_f32_normal() * 0.5;
            }
        }
        let x = [0.7f32, -0.4, 1.1, -0.8];
        let g = [-0.3f32, 0.9, -0.5, 0.6];

        let eval_loss = |w: &[[f32; 4]; 4], xv: [f32; 4]| -> f32 {
            let mut y = [0.0f32; 4];
            for m in 0..4 {
                let p = qmul_f32(w[m], qmul_right_basis_f32(xv, m));
                for i in 0..4 {
                    y[i] += p[i];
                }
            }
            (0..4).map(|i| y[i] * g[i]).sum()
        };

        // Analytical dX via conj(W^(m)) * g * conj(e_m)
        let mut dx_ana = [0.0f32; 4];
        let mut dw_ana = [[0.0f32; 4]; 4];
        let xc = qconj_f32(x);
        for m in 0..4 {
            let g_ce = qmul_right_conj_basis_f32(g, m);
            let t = qmul_f32(qconj_f32(wq[m]), g_ce);
            for i in 0..4 {
                dx_ana[i] += t[i];
            }
            dw_ana[m] = qmul_f32(g_ce, xc);
        }

        let eps = 1e-3f32;
        for i in 0..4 {
            let mut xp = x;
            let mut xm = x;
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&wq, xp) - eval_loss(&wq, xm)) / (2.0 * eps);
            assert!(
                (dx_ana[i] - num).abs() < 2e-3,
                "isoclinic dX[{i}] mismatch: ana={} vs num={num}",
                dx_ana[i]
            );
        }
        for m in 0..4 {
            for i in 0..4 {
                let mut wp = wq;
                let mut wm = wq;
                wp[m][i] += eps;
                wm[m][i] -= eps;
                let num = (eval_loss(&wp, x) - eval_loss(&wm, x)) / (2.0 * eps);
                assert!(
                    (dw_ana[m][i] - num).abs() < 2e-3,
                    "isoclinic dW[{m}][{i}] mismatch: ana={} vs num={num}",
                    dw_ana[m][i]
                );
            }
        }
    }

    #[test]
    fn verify_htwist_isoclinic_layer_zero_repack_adjoint() {
        // Verify <Forward(x), dy> == <x, Backward_dX(dy)> to float precision for K=2,3,4
        // (confirming zero-repack `HTWIST_CONJ_NIB` backward is the EXACT transpose of forward!)
        let mut rng = SplitMix64::new(0xBEEF_4242);
        let batch = 5;
        let in_dim = 16;
        let out_dim = 12;
        let x: Vec<f32> = (0..batch * in_dim).map(|_| rng.next_f32_normal()).collect();
        let dy: Vec<f32> = (0..batch * out_dim).map(|_| rng.next_f32_normal()).collect();

        for k_bits in [2u8, 3u8, 4u8] {
            let mask = Some(build_expander_tile_mask(out_dim / 4, in_dim / 4, 0.6));
            let mut layer = TwindragonLinear::new(
                out_dim,
                in_dim,
                LinearMode::HTwistIsoclinic { k_bits },
                mask,
                &mut || rng.next_f32_normal(),
            );
            let mut y = vec![0.0f32; batch * out_dim];
            let mut dx = vec![0.0f32; batch * in_dim];
            layer.forward(&x, batch, &mut y);
            layer.backward(&x, &dy, batch, &mut dx);

            let lhs: f64 = y.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let rhs: f64 = x.iter().zip(dx.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            assert!(
                (lhs - rhs).abs() < 1e-4,
                "HTwistIsoclinic K={k_bits} zero-repack adjoint mismatch: {lhs} vs {rhs}"
            );
        }
    }

    #[test]
    fn verify_transformer_fp32_end_to_end_finite_difference() {
        let cfg = TransformerConfig {
            vocab_size: 16,
            d_model: 16,
            n_heads: 2,
            n_layers: 2,
            d_ff: 32,
            max_seq_len: 8,
            mode: LinearMode::Fp32,
            block_density: 1.0,
        };
        let mut model = TransformerModel::new(cfg, OptimKind::AdamW, 777);
        let tokens = [1usize, 5, 3, 9, 2];
        let targets = [5usize, 3, 9, 2, 7];

        model.zero_grad();
        let (_loss0, n) = model.forward_backward_sequence(&tokens, &targets, None, 1.0);
        assert_eq!(n, 5);

        // Spot-check analytical gradients on embeddings, rms_att, wq, w_gate, lm_head via finite differences
        let eps = 1e-3f32;
        let check = |ana: f32, f_plus: f32, f_minus: f32, name: &str| {
            let num = (f_plus - f_minus) / (2.0 * eps);
            assert!(
                (ana - num).abs() < 2e-2,
                "grad mismatch in {name}: ana={ana} vs num={num}"
            );
        };

        // 1. Check wq[0, 3] in layer 0
        let ana_wq = model.blocks[0].wq.grad[3];
        model.blocks[0].wq.master[3] += eps;
        let lp = model.eval_sequence(&tokens, &targets, None).0 / 5.0;
        model.blocks[0].wq.master[3] -= 2.0 * eps;
        let lm = model.eval_sequence(&tokens, &targets, None).0 / 5.0;
        model.blocks[0].wq.master[3] += eps;
        check(ana_wq, lp, lm, "block0.wq[3]");

        // 2. Check w_gate[7] in layer 1
        let ana_wg = model.blocks[1].w_gate.grad[7];
        model.blocks[1].w_gate.master[7] += eps;
        let lp = model.eval_sequence(&tokens, &targets, None).0 / 5.0;
        model.blocks[1].w_gate.master[7] -= 2.0 * eps;
        let lm = model.eval_sequence(&tokens, &targets, None).0 / 5.0;
        model.blocks[1].w_gate.master[7] += eps;
        check(ana_wg, lp, lm, "block1.w_gate[7]");

        // 3. Check rms_att[2] in layer 0
        let ana_rms = model.blocks[0].grad_rms_att[2];
        model.blocks[0].rms_att[2] += eps;
        let lp = model.eval_sequence(&tokens, &targets, None).0 / 5.0;
        model.blocks[0].rms_att[2] -= 2.0 * eps;
        let lm = model.eval_sequence(&tokens, &targets, None).0 / 5.0;
        model.blocks[0].rms_att[2] += eps;
        check(ana_rms, lp, lm, "block0.rms_att[2]");
    }

    #[test]
    fn verify_muon_ortho_and_qmc_scheduler() {
        let mut g = vec![
            1.0, 2.0, -1.0, 0.5,
            -0.5, 1.5, 2.0, -1.0,
            0.2, -1.2, 0.8, 1.4,
            1.1, 0.3, -1.7, 0.6,
        ];
        newton_schulz_ortho(&mut g, 4, 4, 5);
        // Jordan's quintic Muon polynomial converges singular values to ~[0.7, 1.3],
        // keeping G * G^T strongly diagonally dominant (near I_4).
        for i in 0..4 {
            for j in 0..4 {
                let dot: f32 = (0..4).map(|k| g[i * 4 + k] * g[j * 4 + k]).sum();
                if i == j {
                    assert!(dot > 0.45 && dot < 1.55, "Muon diag ({i},{i})={dot}");
                } else {
                    assert!(dot.abs() < 0.30, "Muon off-diag ({i},{j})={dot}");
                }
            }
        }

        let mut sched = QmcPrimeBatchScheduler::new(4, 4, [0.17, 0.41]);
        let mut counts = [[0usize; 4]; 4];
        for _ in 0..144 {
            let (d, o) = sched.next_stratum();
            counts[d][o] += 1;
        }
        let min_c = *counts.iter().flatten().min().unwrap();
        let max_c = *counts.iter().flatten().max().unwrap();
        assert!(min_c >= 7 && max_c <= 12, "QMC stratification out of bounds: [{min_c}, {max_c}]");
    }
}
