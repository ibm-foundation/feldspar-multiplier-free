// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Multi-Threaded Decoder-Only Transformer (Llama/Qwen Architecture)
//! for From-Scratch CPU Pretraining with `H-Twist` `4 × 4` Hurwitz Isoclinic Tiles.
//!
//! Architecture:
//! - Token Embeddings + Pre-Norm `RMSNorm` + RoPE Causal Multi-Head Attention + SwiGLU MLP + `lm_head`
//! - Every body linear projection (`wq, wk, wv, wo, w_gate, w_up, w_down`) uses `TwindragonLinear`,
//!   supporting `Fp32`, `HTwistIsoclinic { k_bits }` (zero-repack `HTWIST_CONJ_NIB` backward pass!),
//!   optional `P^1(F_p)` block-sparse expanders, and mid-run precision annealing (`H4 -> H3 -> H2`).

use crate::isoclinic_layer::{TwindragonLinear, LinearMode};
use crate::optim::{optim_step, OptimKind, ParamState};
use crate::schedule::{build_expander_tile_mask, SplitMix64};

/// Transformer hyperparameters.
#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub mode: LinearMode,
    /// `1.0` = dense; `< 1.0` = `P^1(F_p)` Ramanujan block-sparse expander on body linear layers.
    pub block_density: f32,
}

impl TransformerConfig {
    pub fn head_dim(&self) -> usize {
        assert_eq!(self.d_model % self.n_heads, 0);
        let hd = self.d_model / self.n_heads;
        assert_eq!(hd % 2, 0, "head_dim must be even for RoPE");
        hd
    }
}

/// One Transformer block (Pre-RMSNorm Causal Attention + Pre-RMSNorm SwiGLU MLP).
#[derive(Clone)]
pub struct TransformerBlock {
    pub rms_att: Vec<f32>,
    pub grad_rms_att: Vec<f32>,
    pub wq: TwindragonLinear,
    pub wk: TwindragonLinear,
    pub wv: TwindragonLinear,
    pub wo: TwindragonLinear,

    pub rms_ffn: Vec<f32>,
    pub grad_rms_ffn: Vec<f32>,
    pub w_gate: TwindragonLinear,
    pub w_up: TwindragonLinear,
    pub w_down: TwindragonLinear,
}

/// Full trainable Decoder-Only Transformer + optimizer states.
pub struct TransformerModel {
    pub cfg: TransformerConfig,
    pub tok_emb: Vec<f32>,
    pub grad_tok_emb: Vec<f32>,
    pub blocks: Vec<TransformerBlock>,
    pub rms_final: Vec<f32>,
    pub grad_rms_final: Vec<f32>,
    pub lm_head: Vec<f32>, // [vocab_size * d_model]
    pub grad_lm_head: Vec<f32>,

    // Precomputed RoPE cos/sin tables [max_seq_len * (head_dim / 2)]
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,

    // Optimizer states (one per parameter tensor)
    pub optim_kind: OptimKind,
    opt_tok_emb: ParamState,
    opt_rms_final: ParamState,
    opt_lm_head: ParamState,
    opt_blocks: Vec<BlockOptState>,
}

struct BlockOptState {
    rms_att: ParamState,
    wq: ParamState,
    wk: ParamState,
    wv: ParamState,
    wo: ParamState,
    rms_ffn: ParamState,
    w_gate: ParamState,
    w_up: ParamState,
    w_down: ParamState,
}

/// Forward activation cache for one sequence (length `seq_len`).
struct BlockCache {
    x_in: Vec<f32>,
    inv_rms_att: Vec<f32>,
    x_norm_att: Vec<f32>,
    q_rope: Vec<f32>,
    k_rope: Vec<f32>,
    v: Vec<f32>,
    attn_probs: Vec<f32>, // [n_heads * seq_len * seq_len]
    attn_ctx: Vec<f32>,
    x_mid: Vec<f32>,
    inv_rms_ffn: Vec<f32>,
    x_norm_ffn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    silu_gate: Vec<f32>,
    ffn_hidden: Vec<f32>,
}

#[inline]
fn rmsnorm_forward(x: &[f32], w: &[f32], seq_len: usize, d: usize, out: &mut [f32], inv_rms: &mut [f32]) {
    const EPS: f32 = 1e-5;
    for t in 0..seq_len {
        let xt = &x[t * d..(t + 1) * d];
        let mut ss = 0.0f32;
        for &v in xt {
            ss += v * v;
        }
        let ir = 1.0 / (ss / (d as f32) + EPS).sqrt();
        inv_rms[t] = ir;
        let ot = &mut out[t * d..(t + 1) * d];
        for i in 0..d {
            ot[i] = xt[i] * ir * w[i];
        }
    }
}

#[inline]
fn rmsnorm_backward(
    x: &[f32],
    w: &[f32],
    inv_rms: &[f32],
    dy: &[f32],
    seq_len: usize,
    d: usize,
    dx: &mut [f32],
    dw: &mut [f32],
) {
    let inv_d = 1.0 / (d as f32);
    for t in 0..seq_len {
        let xt = &x[t * d..(t + 1) * d];
        let dyt = &dy[t * d..(t + 1) * d];
        let dxt = &mut dx[t * d..(t + 1) * d];
        let ir = inv_rms[t];
        let mut dot = 0.0f32;
        for i in 0..d {
            let g_w = dyt[i] * w[i];
            dot += g_w * xt[i];
            dw[i] += dyt[i] * xt[i] * ir;
        }
        let coeff = dot * ir * ir * ir * inv_d;
        for i in 0..d {
            dxt[i] += dyt[i] * w[i] * ir - xt[i] * coeff;
        }
    }
}

#[inline]
fn apply_rope_inplace(
    v: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    inverse: bool,
) {
    let half = head_dim / 2;
    let d = n_heads * head_dim;
    for t in 0..seq_len {
        let c_row = &cos[t * half..(t + 1) * half];
        let s_row = &sin[t * half..(t + 1) * half];
        for h in 0..n_heads {
            let base = t * d + h * head_dim;
            for i in 0..half {
                let x0 = v[base + 2 * i];
                let x1 = v[base + 2 * i + 1];
                let c = c_row[i];
                let s = if inverse { -s_row[i] } else { s_row[i] };
                v[base + 2 * i] = x0 * c - x1 * s;
                v[base + 2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl TransformerModel {
    pub fn new(cfg: TransformerConfig, optim_kind: OptimKind, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let d = cfg.d_model;
        let hd = cfg.head_dim();
        let half = hd / 2;

        // Precompute RoPE frequencies (base = 10,000)
        let mut rope_cos = vec![0.0f32; cfg.max_seq_len * half];
        let mut rope_sin = vec![0.0f32; cfg.max_seq_len * half];
        for t in 0..cfg.max_seq_len {
            for i in 0..half {
                let freq = 10000.0f32.powf(-(2.0 * (i as f32)) / (hd as f32));
                let ang = (t as f32) * freq;
                rope_cos[t * half + i] = ang.cos();
                rope_sin[t * half + i] = ang.sin();
            }
        }

        let emb_std = 0.02f32;
        let tok_emb: Vec<f32> = (0..cfg.vocab_size * d)
            .map(|_| rng.next_f32_normal() * emb_std)
            .collect();
        let lm_head: Vec<f32> = (0..cfg.vocab_size * d)
            .map(|_| rng.next_f32_normal() * (1.0 / (d as f32).sqrt()))
            .collect();

        let make_mask = |out_d: usize, in_d: usize| -> Option<Vec<bool>> {
            if cfg.block_density < 0.999 {
                Some(build_expander_tile_mask(out_d / 4, in_d / 4, cfg.block_density))
            } else {
                None
            }
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        let mut opt_blocks = Vec::with_capacity(cfg.n_layers);
        let mut next_norm = || rng.next_f32_normal();

        for _ in 0..cfg.n_layers {
            let wq = TwindragonLinear::new(d, d, cfg.mode, make_mask(d, d), &mut next_norm);
            let wk = TwindragonLinear::new(d, d, cfg.mode, make_mask(d, d), &mut next_norm);
            let wv = TwindragonLinear::new(d, d, cfg.mode, make_mask(d, d), &mut next_norm);
            let wo = TwindragonLinear::new(d, d, cfg.mode, make_mask(d, d), &mut next_norm);
            let w_gate = TwindragonLinear::new(cfg.d_ff, d, cfg.mode, make_mask(cfg.d_ff, d), &mut next_norm);
            let w_up = TwindragonLinear::new(cfg.d_ff, d, cfg.mode, make_mask(cfg.d_ff, d), &mut next_norm);
            let w_down = TwindragonLinear::new(d, cfg.d_ff, cfg.mode, make_mask(d, cfg.d_ff), &mut next_norm);

            opt_blocks.push(BlockOptState {
                rms_att: ParamState::new(d, optim_kind, None),
                wq: ParamState::new(d * d, optim_kind, Some((d, d))),
                wk: ParamState::new(d * d, optim_kind, Some((d, d))),
                wv: ParamState::new(d * d, optim_kind, Some((d, d))),
                wo: ParamState::new(d * d, optim_kind, Some((d, d))),
                rms_ffn: ParamState::new(d, optim_kind, None),
                w_gate: ParamState::new(cfg.d_ff * d, optim_kind, Some((cfg.d_ff, d))),
                w_up: ParamState::new(cfg.d_ff * d, optim_kind, Some((cfg.d_ff, d))),
                w_down: ParamState::new(d * cfg.d_ff, optim_kind, Some((d, cfg.d_ff))),
            });

            blocks.push(TransformerBlock {
                rms_att: vec![1.0f32; d],
                grad_rms_att: vec![0.0f32; d],
                wq,
                wk,
                wv,
                wo,
                rms_ffn: vec![1.0f32; d],
                grad_rms_ffn: vec![0.0f32; d],
                w_gate,
                w_up,
                w_down,
            });
        }

        Self {
            opt_tok_emb: ParamState::new(cfg.vocab_size * d, optim_kind, None),
            opt_rms_final: ParamState::new(d, optim_kind, None),
            opt_lm_head: ParamState::new(cfg.vocab_size * d, optim_kind, None),
            tok_emb,
            grad_tok_emb: vec![0.0f32; cfg.vocab_size * d],
            blocks,
            rms_final: vec![1.0f32; d],
            grad_rms_final: vec![0.0f32; d],
            lm_head,
            grad_lm_head: vec![0.0f32; cfg.vocab_size * d],
            rope_cos,
            rope_sin,
            optim_kind,
            opt_blocks,
            cfg,
        }
    }

    /// Progressive precision annealing: change `H-Twist` `k_bits` across all body layers mid-training!
    pub fn set_htwist_k_bits(&mut self, k_bits: u8) {
        if let LinearMode::HTwistIsoclinic { k_bits: ref mut k } = self.cfg.mode {
            *k = k_bits;
        }
        for blk in &mut self.blocks {
            blk.wq.set_htwist_k_bits(k_bits);
            blk.wk.set_htwist_k_bits(k_bits);
            blk.wv.set_htwist_k_bits(k_bits);
            blk.wo.set_htwist_k_bits(k_bits);
            blk.w_gate.set_htwist_k_bits(k_bits);
            blk.w_up.set_htwist_k_bits(k_bits);
            blk.w_down.set_htwist_k_bits(k_bits);
        }
    }

    /// Zero all parameter gradients.
    pub fn zero_grad(&mut self) {
        self.grad_tok_emb.fill(0.0);
        self.grad_rms_final.fill(0.0);
        self.grad_lm_head.fill(0.0);
        for blk in &mut self.blocks {
            blk.grad_rms_att.fill(0.0);
            blk.wq.zero_grad();
            blk.wk.zero_grad();
            blk.wv.zero_grad();
            blk.wo.zero_grad();
            blk.grad_rms_ffn.fill(0.0);
            blk.w_gate.zero_grad();
            blk.w_up.zero_grad();
            blk.w_down.zero_grad();
        }
    }

    /// Forward-only evaluation returning average Cross-Entropy loss and top-1 accuracy on `targets`.
    /// If `loss_mask` is `Some(mask)`, evaluates loss/accuracy only on positions where `mask[t] == true`.
    pub fn eval_sequence(&self, tokens: &[usize], targets: &[usize], loss_mask: Option<&[bool]>) -> (f32, usize, usize) {
        let seq_len = tokens.len();
        let d = self.cfg.d_model;
        let hd = self.cfg.head_dim();
        let n_heads = self.cfg.n_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut x = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            let tok = tokens[t];
            x[t * d..(t + 1) * d].copy_from_slice(&self.tok_emb[tok * d..(tok + 1) * d]);
        }

        let mut x_norm = vec![0.0f32; seq_len * d];
        let mut inv_rms = vec![0.0f32; seq_len];
        let mut q = vec![0.0f32; seq_len * d];
        let mut k = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut proj = vec![0.0f32; seq_len * d];
        let mut gate = vec![0.0f32; seq_len * self.cfg.d_ff];
        let mut up = vec![0.0f32; seq_len * self.cfg.d_ff];
        let mut ffn_h = vec![0.0f32; seq_len * self.cfg.d_ff];

        for blk in &self.blocks {
            rmsnorm_forward(&x, &blk.rms_att, seq_len, d, &mut x_norm, &mut inv_rms);
            blk.wq.forward(&x_norm, seq_len, &mut q);
            blk.wk.forward(&x_norm, seq_len, &mut k);
            blk.wv.forward(&x_norm, seq_len, &mut v);
            apply_rope_inplace(&mut q, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, false);
            apply_rope_inplace(&mut k, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, false);

            ctx.fill(0.0);
            let mut scores = vec![0.0f32; seq_len];
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let qt = &q[t * d + h * hd..t * d + (h + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let ks = &k[s * d + h * hd..s * d + (h + 1) * hd];
                        let mut dot = 0.0f32;
                        for i in 0..hd {
                            dot += qt[i] * ks[i];
                        }
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..=t {
                        scores[s] = (scores[s] - max_s).exp();
                        sum_e += scores[s];
                    }
                    let inv_sum = 1.0 / sum_e;
                    let ct = &mut ctx[t * d + h * hd..t * d + (h + 1) * hd];
                    for s in 0..=t {
                        let p = scores[s] * inv_sum;
                        let vs = &v[s * d + h * hd..s * d + (h + 1) * hd];
                        for i in 0..hd {
                            ct[i] += p * vs[i];
                        }
                    }
                }
            }
            blk.wo.forward(&ctx, seq_len, &mut proj);
            for i in 0..(seq_len * d) {
                x[i] += proj[i];
            }

            rmsnorm_forward(&x, &blk.rms_ffn, seq_len, d, &mut x_norm, &mut inv_rms);
            blk.w_gate.forward(&x_norm, seq_len, &mut gate);
            blk.w_up.forward(&x_norm, seq_len, &mut up);
            for i in 0..(seq_len * self.cfg.d_ff) {
                ffn_h[i] = (gate[i] * sigmoid(gate[i])) * up[i];
            }
            blk.w_down.forward(&ffn_h, seq_len, &mut proj);
            for i in 0..(seq_len * d) {
                x[i] += proj[i];
            }
        }

        rmsnorm_forward(&x, &self.rms_final, seq_len, d, &mut x_norm, &mut inv_rms);
        let vocab = self.cfg.vocab_size;
        let mut total_loss = 0.0f32;
        let mut correct = 0usize;
        let mut count = 0usize;
        let mut logits = vec![0.0f32; vocab];

        for t in 0..seq_len {
            if let Some(mask) = loss_mask {
                if !mask[t] {
                    continue;
                }
            }
            let xt = &x_norm[t * d..(t + 1) * d];
            let mut max_l = f32::NEG_INFINITY;
            let mut best_v = 0usize;
            for v_id in 0..vocab {
                let wr = &self.lm_head[v_id * d..(v_id + 1) * d];
                let mut s = 0.0f32;
                for i in 0..d {
                    s += wr[i] * xt[i];
                }
                logits[v_id] = s;
                if s > max_l {
                    max_l = s;
                    best_v = v_id;
                }
            }
            let mut sum_e = 0.0f32;
            for v_id in 0..vocab {
                sum_e += (logits[v_id] - max_l).exp();
            }
            let tgt = targets[t];
            total_loss += -(logits[tgt] - max_l - sum_e.ln());
            if best_v == tgt {
                correct += 1;
            }
            count += 1;
        }
        (total_loss, correct, count)
    }

    /// Forward + analytical backward pass on ONE sequence, accumulating gradients into `self`.
    /// Returns `(sum_loss, active_token_count)`.
    pub fn forward_backward_sequence(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        loss_mask: Option<&[bool]>,
        loss_weight: f32,
    ) -> (f32, usize) {
        let seq_len = tokens.len();
        let d = self.cfg.d_model;
        let hd = self.cfg.head_dim();
        let n_heads = self.cfg.n_heads;
        let d_ff = self.cfg.d_ff;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Forward pass with caches
        let mut x = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            let tok = tokens[t];
            x[t * d..(t + 1) * d].copy_from_slice(&self.tok_emb[tok * d..(tok + 1) * d]);
        }

        let mut caches = Vec::with_capacity(self.cfg.n_layers);
        let mut proj = vec![0.0f32; seq_len * d];

        for blk in &self.blocks {
            let x_in = x.clone();
            let mut x_norm_att = vec![0.0f32; seq_len * d];
            let mut inv_rms_att = vec![0.0f32; seq_len];
            rmsnorm_forward(&x_in, &blk.rms_att, seq_len, d, &mut x_norm_att, &mut inv_rms_att);

            let mut q = vec![0.0f32; seq_len * d];
            let mut k = vec![0.0f32; seq_len * d];
            let mut v = vec![0.0f32; seq_len * d];
            blk.wq.forward(&x_norm_att, seq_len, &mut q);
            blk.wk.forward(&x_norm_att, seq_len, &mut k);
            blk.wv.forward(&x_norm_att, seq_len, &mut v);
            apply_rope_inplace(&mut q, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, false);
            apply_rope_inplace(&mut k, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, false);

            let mut attn_probs = vec![0.0f32; n_heads * seq_len * seq_len];
            let mut attn_ctx = vec![0.0f32; seq_len * d];
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let qt = &q[t * d + h * hd..t * d + (h + 1) * hd];
                    let p_row = &mut attn_probs[(h * seq_len + t) * seq_len..(h * seq_len + t + 1) * seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let ks = &k[s * d + h * hd..s * d + (h + 1) * hd];
                        let mut dot = 0.0f32;
                        for i in 0..hd {
                            dot += qt[i] * ks[i];
                        }
                        let sc = dot * scale;
                        p_row[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..=t {
                        p_row[s] = (p_row[s] - max_s).exp();
                        sum_e += p_row[s];
                    }
                    let inv_sum = 1.0 / sum_e;
                    let ct = &mut attn_ctx[t * d + h * hd..t * d + (h + 1) * hd];
                    for s in 0..=t {
                        p_row[s] *= inv_sum;
                        let p = p_row[s];
                        let vs = &v[s * d + h * hd..s * d + (h + 1) * hd];
                        for i in 0..hd {
                            ct[i] += p * vs[i];
                        }
                    }
                }
            }

            blk.wo.forward(&attn_ctx, seq_len, &mut proj);
            let mut x_mid = vec![0.0f32; seq_len * d];
            for i in 0..(seq_len * d) {
                x_mid[i] = x_in[i] + proj[i];
            }

            let mut x_norm_ffn = vec![0.0f32; seq_len * d];
            let mut inv_rms_ffn = vec![0.0f32; seq_len];
            rmsnorm_forward(&x_mid, &blk.rms_ffn, seq_len, d, &mut x_norm_ffn, &mut inv_rms_ffn);

            let mut gate = vec![0.0f32; seq_len * d_ff];
            let mut up = vec![0.0f32; seq_len * d_ff];
            blk.w_gate.forward(&x_norm_ffn, seq_len, &mut gate);
            blk.w_up.forward(&x_norm_ffn, seq_len, &mut up);

            let mut silu_gate = vec![0.0f32; seq_len * d_ff];
            let mut ffn_hidden = vec![0.0f32; seq_len * d_ff];
            for i in 0..(seq_len * d_ff) {
                let sg = gate[i] * sigmoid(gate[i]);
                silu_gate[i] = sg;
                ffn_hidden[i] = sg * up[i];
            }
            blk.w_down.forward(&ffn_hidden, seq_len, &mut proj);
            for i in 0..(seq_len * d) {
                x[i] = x_mid[i] + proj[i];
            }

            caches.push(BlockCache {
                x_in,
                inv_rms_att,
                x_norm_att,
                q_rope: q,
                k_rope: k,
                v,
                attn_probs,
                attn_ctx,
                x_mid,
                inv_rms_ffn,
                x_norm_ffn,
                gate,
                up,
                silu_gate,
                ffn_hidden,
            });
        }

        let mut x_final = vec![0.0f32; seq_len * d];
        let mut inv_rms_final = vec![0.0f32; seq_len];
        rmsnorm_forward(&x, &self.rms_final, seq_len, d, &mut x_final, &mut inv_rms_final);

        // 2. Output logits + Cross-Entropy loss + gradient wrt x_final & lm_head
        let vocab = self.cfg.vocab_size;
        let mut active_count = 0usize;
        for t in 0..seq_len {
            if loss_mask.map_or(true, |m| m[t]) {
                active_count += 1;
            }
        }
        let inv_active = if active_count > 0 {
            loss_weight / (active_count as f32)
        } else {
            0.0
        };

        let mut total_loss = 0.0f32;
        let mut dx_final = vec![0.0f32; seq_len * d];
        let mut logits = vec![0.0f32; vocab];

        for t in 0..seq_len {
            if let Some(mask) = loss_mask {
                if !mask[t] {
                    continue;
                }
            }
            let xt = &x_final[t * d..(t + 1) * d];
            let mut max_l = f32::NEG_INFINITY;
            for v_id in 0..vocab {
                let wr = &self.lm_head[v_id * d..(v_id + 1) * d];
                let mut s = 0.0f32;
                for i in 0..d {
                    s += wr[i] * xt[i];
                }
                logits[v_id] = s;
                if s > max_l {
                    max_l = s;
                }
            }
            let mut sum_e = 0.0f32;
            for v_id in 0..vocab {
                logits[v_id] = (logits[v_id] - max_l).exp();
                sum_e += logits[v_id];
            }
            let inv_sum = 1.0 / sum_e;
            let tgt = targets[t];
            total_loss += -(logits[tgt] * inv_sum).max(1e-30).ln();

            let dxt = &mut dx_final[t * d..(t + 1) * d];
            for v_id in 0..vocab {
                let mut p = logits[v_id] * inv_sum;
                if v_id == tgt {
                    p -= 1.0;
                }
                let g = p * inv_active;
                let wr = &self.lm_head[v_id * d..(v_id + 1) * d];
                let gr = &mut self.grad_lm_head[v_id * d..(v_id + 1) * d];
                for i in 0..d {
                    dxt[i] += g * wr[i];
                    gr[i] += g * xt[i];
                }
            }
        }

        // 3. Backward through final RMSNorm
        let mut dx = vec![0.0f32; seq_len * d];
        rmsnorm_backward(
            &x,
            &self.rms_final,
            &inv_rms_final,
            &dx_final,
            seq_len,
            d,
            &mut dx,
            &mut self.grad_rms_final,
        );

        // 4. Backward through Transformer blocks in reverse
        let mut d_ffn_h = vec![0.0f32; seq_len * d_ff];
        let mut d_gate = vec![0.0f32; seq_len * d_ff];
        let mut d_up = vec![0.0f32; seq_len * d_ff];
        let mut dx_norm = vec![0.0f32; seq_len * d];
        let mut d_ctx = vec![0.0f32; seq_len * d];
        let mut dq = vec![0.0f32; seq_len * d];
        let mut dk = vec![0.0f32; seq_len * d];
        let mut dv = vec![0.0f32; seq_len * d];

        for l in (0..self.cfg.n_layers).rev() {
            let blk = &mut self.blocks[l];
            let cache = &caches[l];

            // MLP backward
            d_ffn_h.fill(0.0);
            blk.w_down.backward(&cache.ffn_hidden, &dx, seq_len, &mut d_ffn_h);
            for i in 0..(seq_len * d_ff) {
                let g = cache.gate[i];
                let sig = sigmoid(g);
                let d_silu = sig * (1.0 + g * (1.0 - sig));
                d_up[i] = d_ffn_h[i] * cache.silu_gate[i];
                d_gate[i] = d_ffn_h[i] * cache.up[i] * d_silu;
            }
            dx_norm.fill(0.0);
            blk.w_gate.backward(&cache.x_norm_ffn, &d_gate, seq_len, &mut dx_norm);
            blk.w_up.backward(&cache.x_norm_ffn, &d_up, seq_len, &mut dx_norm);

            // Residual connection + FFN RMSNorm backward
            let mut dx_mid = dx.clone();
            rmsnorm_backward(
                &cache.x_mid,
                &blk.rms_ffn,
                &cache.inv_rms_ffn,
                &dx_norm,
                seq_len,
                d,
                &mut dx_mid,
                &mut blk.grad_rms_ffn,
            );

            // Attention output projection backward
            d_ctx.fill(0.0);
            blk.wo.backward(&cache.attn_ctx, &dx_mid, seq_len, &mut d_ctx);

            // Causal Softmax Attention backward
            dq.fill(0.0);
            dk.fill(0.0);
            dv.fill(0.0);
            let mut dp = vec![0.0f32; seq_len];
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let dct = &d_ctx[t * d + h * hd..t * d + (h + 1) * hd];
                    let p_row = &cache.attn_probs[(h * seq_len + t) * seq_len..(h * seq_len + t + 1) * seq_len];

                    // dV += p * d_ctx, dp[s] = <d_ctx, v[s]>
                    let mut sum_p_dp = 0.0f32;
                    for s in 0..=t {
                        let p = p_row[s];
                        let vs = &cache.v[s * d + h * hd..s * d + (h + 1) * hd];
                        let dvs = &mut dv[s * d + h * hd..s * d + (h + 1) * hd];
                        let mut dot = 0.0f32;
                        for i in 0..hd {
                            dot += dct[i] * vs[i];
                            dvs[i] += p * dct[i];
                        }
                        dp[s] = dot;
                        sum_p_dp += p * dot;
                    }

                    // Softmax backward: d_score[s] = p[s] * (dp[s] - sum_p_dp) * scale
                    let qt = &cache.q_rope[t * d + h * hd..t * d + (h + 1) * hd];
                    let dqt = &mut dq[t * d + h * hd..t * d + (h + 1) * hd];
                    for s in 0..=t {
                        let d_sc = p_row[s] * (dp[s] - sum_p_dp) * scale;
                        let ks = &cache.k_rope[s * d + h * hd..s * d + (h + 1) * hd];
                        let dks = &mut dk[s * d + h * hd..s * d + (h + 1) * hd];
                        for i in 0..hd {
                            dqt[i] += d_sc * ks[i];
                            dks[i] += d_sc * qt[i];
                        }
                    }
                }
            }

            // Inverse RoPE on dq and dk
            apply_rope_inplace(&mut dq, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, true);
            apply_rope_inplace(&mut dk, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, true);

            // Q, K, V linear backward (using zero-repack conjugated tiles!)
            dx_norm.fill(0.0);
            blk.wq.backward(&cache.x_norm_att, &dq, seq_len, &mut dx_norm);
            blk.wk.backward(&cache.x_norm_att, &dk, seq_len, &mut dx_norm);
            blk.wv.backward(&cache.x_norm_att, &dv, seq_len, &mut dx_norm);

            // Residual connection + Attention RMSNorm backward
            dx = dx_mid;
            rmsnorm_backward(
                &cache.x_in,
                &blk.rms_att,
                &cache.inv_rms_att,
                &dx_norm,
                seq_len,
                d,
                &mut dx,
                &mut blk.grad_rms_att,
            );
        }

        // 5. Embedding backward
        for t in 0..seq_len {
            let tok = tokens[t];
            let g_emb = &mut self.grad_tok_emb[tok * d..(tok + 1) * d];
            let dxt = &dx[t * d..(t + 1) * d];
            for i in 0..d {
                g_emb[i] += dxt[i];
            }
        }

        (total_loss, active_count)
    }

    /// Global L2 gradient norm clipping + optimizer step + re-quantize `H-Twist` tiles.
    pub fn step(&mut self, step_1based: usize, lr: f32, weight_decay: f32, max_grad_norm: f32) {
        // Compute global gradient L2 norm
        let mut norm_sq = 0.0f64;
        let mut add_norm = |g: &[f32]| {
            for &v in g {
                norm_sq += (v as f64) * (v as f64);
            }
        };
        add_norm(&self.grad_tok_emb);
        add_norm(&self.grad_rms_final);
        add_norm(&self.grad_lm_head);
        for blk in &self.blocks {
            add_norm(&blk.grad_rms_att);
            add_norm(&blk.wq.grad);
            add_norm(&blk.wk.grad);
            add_norm(&blk.wv.grad);
            add_norm(&blk.wo.grad);
            add_norm(&blk.grad_rms_ffn);
            add_norm(&blk.w_gate.grad);
            add_norm(&blk.w_up.grad);
            add_norm(&blk.w_down.grad);
        }
        let norm = norm_sq.sqrt() as f32;
        let g_scale = if norm > max_grad_norm {
            max_grad_norm / (norm + 1e-6)
        } else {
            1.0
        };

        let kind = self.optim_kind;
        optim_step(kind, &mut self.tok_emb, &self.grad_tok_emb, &mut self.opt_tok_emb, step_1based, lr, 0.0, g_scale);
        optim_step(kind, &mut self.rms_final, &self.grad_rms_final, &mut self.opt_rms_final, step_1based, lr, 0.0, g_scale);
        optim_step(kind, &mut self.lm_head, &self.grad_lm_head, &mut self.opt_lm_head, step_1based, lr, weight_decay, g_scale);

        for (blk, opt) in self.blocks.iter_mut().zip(self.opt_blocks.iter_mut()) {
            optim_step(kind, &mut blk.rms_att, &blk.grad_rms_att, &mut opt.rms_att, step_1based, lr, 0.0, g_scale);
            optim_step(kind, &mut blk.wq.master, &blk.wq.grad, &mut opt.wq, step_1based, lr, weight_decay, g_scale);
            optim_step(kind, &mut blk.wk.master, &blk.wk.grad, &mut opt.wk, step_1based, lr, weight_decay, g_scale);
            optim_step(kind, &mut blk.wv.master, &blk.wv.grad, &mut opt.wv, step_1based, lr, weight_decay, g_scale);
            optim_step(kind, &mut blk.wo.master, &blk.wo.grad, &mut opt.wo, step_1based, lr, weight_decay, g_scale);

            optim_step(kind, &mut blk.rms_ffn, &blk.grad_rms_ffn, &mut opt.rms_ffn, step_1based, lr, 0.0, g_scale);
            optim_step(kind, &mut blk.w_gate.master, &blk.w_gate.grad, &mut opt.w_gate, step_1based, lr, weight_decay, g_scale);
            optim_step(kind, &mut blk.w_up.master, &blk.w_up.grad, &mut opt.w_up, step_1based, lr, weight_decay, g_scale);
            optim_step(kind, &mut blk.w_down.master, &blk.w_down.grad, &mut opt.w_down, step_1based, lr, weight_decay, g_scale);

            // Re-quantize H-Twist 4x4 isoclinic tiles from updated master weights
            blk.wq.sync_quantized();
            blk.wk.sync_quantized();
            blk.wv.sync_quantized();
            blk.wo.sync_quantized();
            blk.w_gate.sync_quantized();
            blk.w_up.sync_quantized();
            blk.w_down.sync_quantized();
        }
    }

    /// Total packed body weight bytes (inference deployment footprint).
    pub fn body_inference_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| {
                b.wq.inference_weight_bytes()
                    + b.wk.inference_weight_bytes()
                    + b.wv.inference_weight_bytes()
                    + b.wo.inference_weight_bytes()
                    + b.w_gate.inference_weight_bytes()
                    + b.w_up.inference_weight_bytes()
                    + b.w_down.inference_weight_bytes()
            })
            .sum()
    }

    /// Total optimizer state memory in bytes.
    pub fn optimizer_state_bytes(&self) -> usize {
        let mut s = self.opt_tok_emb.state_bytes()
            + self.opt_rms_final.state_bytes()
            + self.opt_lm_head.state_bytes();
        for ob in &self.opt_blocks {
            s += ob.rms_att.state_bytes()
                + ob.wq.state_bytes()
                + ob.wk.state_bytes()
                + ob.wv.state_bytes()
                + ob.wo.state_bytes()
                + ob.rms_ffn.state_bytes()
                + ob.w_gate.state_bytes()
                + ob.w_up.state_bytes()
                + ob.w_down.state_bytes();
        }
        s
    }

    /// Total active body parameter count.
    pub fn body_param_count(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| {
                b.wq.master.len()
                    + b.wk.master.len()
                    + b.wv.master.len()
                    + b.wo.master.len()
                    + b.w_gate.master.len()
                    + b.w_up.master.len()
                    + b.w_down.master.len()
            })
            .sum()
    }

    /// Deep-clone weights and config into a fresh `TransformerModel` (zeroed grads & optimizer).
    pub fn clone_weights(&self) -> Self {
        let mut out = Self::new(self.cfg.clone(), self.optim_kind, 1);
        out.tok_emb.copy_from_slice(&self.tok_emb);
        out.rms_final.copy_from_slice(&self.rms_final);
        out.lm_head.copy_from_slice(&self.lm_head);
        for (dst, src) in out.blocks.iter_mut().zip(self.blocks.iter()) {
            dst.rms_att.copy_from_slice(&src.rms_att);
            dst.rms_ffn.copy_from_slice(&src.rms_ffn);
            dst.wq = src.wq.clone();
            dst.wk = src.wk.clone();
            dst.wv = src.wv.clone();
            dst.wo = src.wo.clone();
            dst.w_gate = src.w_gate.clone();
            dst.w_up = src.w_up.clone();
            dst.w_down = src.w_down.clone();
        }
        out
    }

    /// Forward pass returning `[seq_len * vocab_size]` softmax probabilities and optionally
    /// accumulating per-layer input Hessians `(H_attn, H_o, H_ffn, H_down)` and token counts.
    pub fn forward_probs_and_hessians(
        &self,
        tokens: &[usize],
        mut hessians: Option<&mut [(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, usize)]>,
    ) -> Vec<f32> {
        let seq_len = tokens.len();
        let d = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;
        let n_heads = self.cfg.n_heads;
        let hd = self.cfg.head_dim();
        let scale = 1.0 / (hd as f32).sqrt();
        let vocab = self.cfg.vocab_size;

        let mut x = vec![0.0f32; seq_len * d];
        for (t, &tok) in tokens.iter().enumerate() {
            x[t * d..(t + 1) * d].copy_from_slice(&self.tok_emb[tok * d..(tok + 1) * d]);
        }

        let accum_h = |h: &mut [f64], act: &[f32], dim: usize| {
            for t in 0..seq_len {
                let row = &act[t * dim..(t + 1) * dim];
                for i in 0..dim {
                    let xi = row[i] as f64;
                    let hrow = &mut h[i * dim..(i + 1) * dim];
                    for j in 0..dim {
                        hrow[j] += xi * (row[j] as f64);
                    }
                }
            }
        };

        let mut x_norm = vec![0.0f32; seq_len * d];
        let mut inv_rms = vec![0.0f32; seq_len];
        let mut q = vec![0.0f32; seq_len * d];
        let mut k = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        let mut ctx = vec![0.0f32; seq_len * d];
        let mut attn_out = vec![0.0f32; seq_len * d];
        let mut gate = vec![0.0f32; seq_len * d_ff];
        let mut up = vec![0.0f32; seq_len * d_ff];
        let mut ffn_h = vec![0.0f32; seq_len * d_ff];
        let mut ffn_out = vec![0.0f32; seq_len * d];
        let mut scores = vec![0.0f32; seq_len];

        for (l, blk) in self.blocks.iter().enumerate() {
            rmsnorm_forward(&x, &blk.rms_att, seq_len, d, &mut x_norm, &mut inv_rms);
            if let Some(hs) = hessians.as_deref_mut() {
                accum_h(&mut hs[l].0, &x_norm, d);
            }
            blk.wq.forward(&x_norm, seq_len, &mut q);
            blk.wk.forward(&x_norm, seq_len, &mut k);
            blk.wv.forward(&x_norm, seq_len, &mut v);
            apply_rope_inplace(&mut q, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, false);
            apply_rope_inplace(&mut k, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, false);

            ctx.fill(0.0);
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let qt = &q[t * d + h * hd..t * d + (h + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let ks = &k[s * d + h * hd..s * d + (h + 1) * hd];
                        let mut dot = 0.0f32;
                        for i in 0..hd {
                            dot += qt[i] * ks[i];
                        }
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..=t {
                        scores[s] = (scores[s] - max_s).exp();
                        sum_e += scores[s];
                    }
                    let inv_s = 1.0 / sum_e;
                    let ct = &mut ctx[t * d + h * hd..t * d + (h + 1) * hd];
                    for s in 0..=t {
                        let p = scores[s] * inv_s;
                        let vs = &v[s * d + h * hd..s * d + (h + 1) * hd];
                        for i in 0..hd {
                            ct[i] += p * vs[i];
                        }
                    }
                }
            }
            if let Some(hs) = hessians.as_deref_mut() {
                accum_h(&mut hs[l].1, &ctx, d);
            }
            blk.wo.forward(&ctx, seq_len, &mut attn_out);
            for i in 0..(seq_len * d) {
                x[i] += attn_out[i];
            }

            rmsnorm_forward(&x, &blk.rms_ffn, seq_len, d, &mut x_norm, &mut inv_rms);
            if let Some(hs) = hessians.as_deref_mut() {
                accum_h(&mut hs[l].2, &x_norm, d);
            }
            blk.w_gate.forward(&x_norm, seq_len, &mut gate);
            blk.w_up.forward(&x_norm, seq_len, &mut up);
            for i in 0..(seq_len * d_ff) {
                let g = gate[i];
                ffn_h[i] = (g * sigmoid(g)) * up[i];
            }
            if let Some(hs) = hessians.as_deref_mut() {
                accum_h(&mut hs[l].3, &ffn_h, d_ff);
                hs[l].4 += seq_len;
            }
            blk.w_down.forward(&ffn_h, seq_len, &mut ffn_out);
            for i in 0..(seq_len * d) {
                x[i] += ffn_out[i];
            }
        }

        rmsnorm_forward(&x, &self.rms_final, seq_len, d, &mut x_norm, &mut inv_rms);
        let mut probs = vec![0.0f32; seq_len * vocab];
        for t in 0..seq_len {
            let xt = &x_norm[t * d..(t + 1) * d];
            let pr = &mut probs[t * vocab..(t + 1) * vocab];
            let mut max_l = f32::NEG_INFINITY;
            for v_id in 0..vocab {
                let wr = &self.lm_head[v_id * d..(v_id + 1) * d];
                let mut s = 0.0f32;
                for i in 0..d {
                    s += wr[i] * xt[i];
                }
                pr[v_id] = s;
                if s > max_l {
                    max_l = s;
                }
            }
            let mut sum_e = 0.0f32;
            for v_id in 0..vocab {
                pr[v_id] = (pr[v_id] - max_l).exp();
                sum_e += pr[v_id];
            }
            let inv_sum = 1.0 / sum_e;
            for v_id in 0..vocab {
                pr[v_id] *= inv_sum;
            }
        }
        probs
    }

    /// Forward + backward pass accumulating gradients of `KL(ref_probs || p_model)` into `self.grad_*`.
    /// Returns mean KL-divergence per token (in nats).
    pub fn forward_backward_kl(
        &mut self,
        tokens: &[usize],
        ref_probs: &[f32],
        loss_weight: f32,
    ) -> f32 {
        let seq_len = tokens.len();
        let d = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;
        let n_heads = self.cfg.n_heads;
        let hd = self.cfg.head_dim();
        let scale = 1.0 / (hd as f32).sqrt();
        let vocab = self.cfg.vocab_size;

        let mut x = vec![0.0f32; seq_len * d];
        for (t, &tok) in tokens.iter().enumerate() {
            x[t * d..(t + 1) * d].copy_from_slice(&self.tok_emb[tok * d..(tok + 1) * d]);
        }

        let mut caches = Vec::with_capacity(self.cfg.n_layers);
        for blk in &self.blocks {
            let x_in = x.clone();
            let mut x_norm_att = vec![0.0f32; seq_len * d];
            let mut inv_rms_att = vec![0.0f32; seq_len];
            rmsnorm_forward(&x_in, &blk.rms_att, seq_len, d, &mut x_norm_att, &mut inv_rms_att);

            let mut q_rope = vec![0.0f32; seq_len * d];
            let mut k_rope = vec![0.0f32; seq_len * d];
            let mut v = vec![0.0f32; seq_len * d];
            blk.wq.forward(&x_norm_att, seq_len, &mut q_rope);
            blk.wk.forward(&x_norm_att, seq_len, &mut k_rope);
            blk.wv.forward(&x_norm_att, seq_len, &mut v);
            apply_rope_inplace(&mut q_rope, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, false);
            apply_rope_inplace(&mut k_rope, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, false);

            let mut attn_probs = vec![0.0f32; n_heads * seq_len * seq_len];
            let mut attn_ctx = vec![0.0f32; seq_len * d];
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let qt = &q_rope[t * d + h * hd..t * d + (h + 1) * hd];
                    let p_row = &mut attn_probs[(h * seq_len + t) * seq_len..(h * seq_len + t + 1) * seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let ks = &k_rope[s * d + h * hd..s * d + (h + 1) * hd];
                        let mut dot = 0.0f32;
                        for i in 0..hd {
                            dot += qt[i] * ks[i];
                        }
                        let sc = dot * scale;
                        p_row[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..=t {
                        p_row[s] = (p_row[s] - max_s).exp();
                        sum_e += p_row[s];
                    }
                    let inv_s = 1.0 / sum_e;
                    let ct = &mut attn_ctx[t * d + h * hd..t * d + (h + 1) * hd];
                    for s in 0..=t {
                        let p = p_row[s] * inv_s;
                        p_row[s] = p;
                        let vs = &v[s * d + h * hd..s * d + (h + 1) * hd];
                        for i in 0..hd {
                            ct[i] += p * vs[i];
                        }
                    }
                }
            }

            let mut attn_out = vec![0.0f32; seq_len * d];
            blk.wo.forward(&attn_ctx, seq_len, &mut attn_out);
            let mut x_mid = vec![0.0f32; seq_len * d];
            for i in 0..(seq_len * d) {
                x_mid[i] = x_in[i] + attn_out[i];
            }

            let mut x_norm_ffn = vec![0.0f32; seq_len * d];
            let mut inv_rms_ffn = vec![0.0f32; seq_len];
            rmsnorm_forward(&x_mid, &blk.rms_ffn, seq_len, d, &mut x_norm_ffn, &mut inv_rms_ffn);

            let mut gate = vec![0.0f32; seq_len * d_ff];
            let mut up = vec![0.0f32; seq_len * d_ff];
            blk.w_gate.forward(&x_norm_ffn, seq_len, &mut gate);
            blk.w_up.forward(&x_norm_ffn, seq_len, &mut up);

            let mut silu_gate = vec![0.0f32; seq_len * d_ff];
            let mut ffn_hidden = vec![0.0f32; seq_len * d_ff];
            for i in 0..(seq_len * d_ff) {
                let g = gate[i];
                let sg = g * sigmoid(g);
                silu_gate[i] = sg;
                ffn_hidden[i] = sg * up[i];
            }

            let mut ffn_out = vec![0.0f32; seq_len * d];
            blk.w_down.forward(&ffn_hidden, seq_len, &mut ffn_out);
            for i in 0..(seq_len * d) {
                x[i] = x_mid[i] + ffn_out[i];
            }

            caches.push(BlockCache {
                x_in,
                inv_rms_att,
                x_norm_att,
                q_rope,
                k_rope,
                v,
                attn_probs,
                attn_ctx,
                x_mid,
                inv_rms_ffn,
                x_norm_ffn,
                gate,
                up,
                silu_gate,
                ffn_hidden,
            });
        }

        let mut x_final = vec![0.0f32; seq_len * d];
        let mut inv_rms_final = vec![0.0f32; seq_len];
        rmsnorm_forward(&x, &self.rms_final, seq_len, d, &mut x_final, &mut inv_rms_final);

        let inv_active = loss_weight / (seq_len.max(1) as f32);
        let mut total_kl = 0.0f64;
        let mut dx_final = vec![0.0f32; seq_len * d];
        let mut logits = vec![0.0f32; vocab];

        for t in 0..seq_len {
            let xt = &x_final[t * d..(t + 1) * d];
            let mut max_l = f32::NEG_INFINITY;
            for v_id in 0..vocab {
                let wr = &self.lm_head[v_id * d..(v_id + 1) * d];
                let mut s = 0.0f32;
                for i in 0..d {
                    s += wr[i] * xt[i];
                }
                logits[v_id] = s;
                if s > max_l {
                    max_l = s;
                }
            }
            let mut sum_e = 0.0f32;
            for v_id in 0..vocab {
                logits[v_id] = (logits[v_id] - max_l).exp();
                sum_e += logits[v_id];
            }
            let inv_sum = 1.0 / sum_e;
            let pr_ref = &ref_probs[t * vocab..(t + 1) * vocab];
            let dxt = &mut dx_final[t * d..(t + 1) * d];
            for v_id in 0..vocab {
                let p = logits[v_id] * inv_sum;
                let pr = pr_ref[v_id];
                if pr > 1e-12 {
                    total_kl += (pr as f64) * ((pr as f64).ln() - (p.max(1e-30) as f64).ln());
                }
                let g = (p - pr) * inv_active;
                let wr = &self.lm_head[v_id * d..(v_id + 1) * d];
                let gr = &mut self.grad_lm_head[v_id * d..(v_id + 1) * d];
                for i in 0..d {
                    dxt[i] += g * wr[i];
                    gr[i] += g * xt[i];
                }
            }
        }

        let mut dx = vec![0.0f32; seq_len * d];
        rmsnorm_backward(
            &x,
            &self.rms_final,
            &inv_rms_final,
            &dx_final,
            seq_len,
            d,
            &mut dx,
            &mut self.grad_rms_final,
        );

        let mut d_ffn_h = vec![0.0f32; seq_len * d_ff];
        let mut d_gate = vec![0.0f32; seq_len * d_ff];
        let mut d_up = vec![0.0f32; seq_len * d_ff];
        let mut dx_norm = vec![0.0f32; seq_len * d];
        let mut d_ctx = vec![0.0f32; seq_len * d];
        let mut dq = vec![0.0f32; seq_len * d];
        let mut dk = vec![0.0f32; seq_len * d];
        let mut dv = vec![0.0f32; seq_len * d];

        for l in (0..self.cfg.n_layers).rev() {
            let blk = &mut self.blocks[l];
            let cache = &caches[l];

            d_ffn_h.fill(0.0);
            blk.w_down.backward(&cache.ffn_hidden, &dx, seq_len, &mut d_ffn_h);
            for i in 0..(seq_len * d_ff) {
                let g = cache.gate[i];
                let sig = sigmoid(g);
                let d_silu = sig * (1.0 + g * (1.0 - sig));
                d_up[i] = d_ffn_h[i] * cache.silu_gate[i];
                d_gate[i] = d_ffn_h[i] * cache.up[i] * d_silu;
            }
            dx_norm.fill(0.0);
            blk.w_gate.backward(&cache.x_norm_ffn, &d_gate, seq_len, &mut dx_norm);
            blk.w_up.backward(&cache.x_norm_ffn, &d_up, seq_len, &mut dx_norm);

            let mut dx_mid = dx.clone();
            rmsnorm_backward(
                &cache.x_mid,
                &blk.rms_ffn,
                &cache.inv_rms_ffn,
                &dx_norm,
                seq_len,
                d,
                &mut dx_mid,
                &mut blk.grad_rms_ffn,
            );

            d_ctx.fill(0.0);
            blk.wo.backward(&cache.attn_ctx, &dx_mid, seq_len, &mut d_ctx);

            dq.fill(0.0);
            dk.fill(0.0);
            dv.fill(0.0);
            let mut dp = vec![0.0f32; seq_len];
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let dct = &d_ctx[t * d + h * hd..t * d + (h + 1) * hd];
                    let p_row = &cache.attn_probs[(h * seq_len + t) * seq_len..(h * seq_len + t + 1) * seq_len];
                    let mut sum_p_dp = 0.0f32;
                    for s in 0..=t {
                        let p = p_row[s];
                        let vs = &cache.v[s * d + h * hd..s * d + (h + 1) * hd];
                        let dvs = &mut dv[s * d + h * hd..s * d + (h + 1) * hd];
                        let mut dot = 0.0f32;
                        for i in 0..hd {
                            dot += dct[i] * vs[i];
                            dvs[i] += p * dct[i];
                        }
                        dp[s] = dot;
                        sum_p_dp += p * dot;
                    }
                    let qt = &cache.q_rope[t * d + h * hd..t * d + (h + 1) * hd];
                    let dqt = &mut dq[t * d + h * hd..t * d + (h + 1) * hd];
                    for s in 0..=t {
                        let d_sc = p_row[s] * (dp[s] - sum_p_dp) * scale;
                        let ks = &cache.k_rope[s * d + h * hd..s * d + (h + 1) * hd];
                        let dks = &mut dk[s * d + h * hd..s * d + (h + 1) * hd];
                        for i in 0..hd {
                            dqt[i] += d_sc * ks[i];
                            dks[i] += d_sc * qt[i];
                        }
                    }
                }
            }

            apply_rope_inplace(&mut dq, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, true);
            apply_rope_inplace(&mut dk, &self.rope_cos, &self.rope_sin, seq_len, n_heads, hd, true);

            dx_norm.fill(0.0);
            blk.wq.backward(&cache.x_norm_att, &dq, seq_len, &mut dx_norm);
            blk.wk.backward(&cache.x_norm_att, &dk, seq_len, &mut dx_norm);
            blk.wv.backward(&cache.x_norm_att, &dv, seq_len, &mut dx_norm);

            dx = dx_mid;
            rmsnorm_backward(
                &cache.x_in,
                &blk.rms_att,
                &cache.inv_rms_att,
                &dx_norm,
                seq_len,
                d,
                &mut dx,
                &mut blk.grad_rms_att,
            );
        }

        for t in 0..seq_len {
            let tok = tokens[t];
            let g_emb = &mut self.grad_tok_emb[tok * d..(tok + 1) * d];
            let dxt = &dx[t * d..(t + 1) * d];
            for i in 0..d {
                g_emb[i] += dxt[i];
            }
        }

        (total_kl / (seq_len.max(1) as f64)) as f32
    }
}
