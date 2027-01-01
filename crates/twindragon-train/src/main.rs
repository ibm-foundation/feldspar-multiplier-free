// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Twindragon From-Scratch CPU Pretraining Benchmark Suite (`twindragon-train`).
//!
//! Runs real, end-to-end from-scratch Decoder-Only Transformer training purely on CPU (zero GPU!):
//! 1. **Algorithmic Generalization Suite**: Multi-domain Associative Recall (in-context KV lookup)
//!    + Modular Arithmetic (`(a + b) mod 17`, `(a - b) mod 17`), comparing:
//!    - `FP32 Dense (AdamW)` vs `H4/H3/H2-Twist Isoclinic` (zero-repack `W^T` backward!)
//!    - `H4 -> H2 Progressive Annealing`
//!    - `P^1(F_p) 50% Block-Sparse H4-Twist`
//!    - `AdamW` vs `Muon` (Newton–Schulz) vs `Lion`
//!    - Standard PRNG vs `QMC (2, 3)` stratified batching
//! 2. **Real Text Language Modeling**: Char-level autoregressive LM on a real corpus (`--data <file>`,
//!    defaulting to `SPEC.md` + `README.md` or built-in technical prose), reporting held-out
//!    validation loss, perplexity, packed deployment size, optimizer RAM, and CPU tokens/sec!

use twindragon_train::gauge_ptq::run_gauge_ptq_suite;
use twindragon_train::isoclinic_layer::LinearMode;
use twindragon_train::optim::{cosine_lr, OptimKind};
use twindragon_train::schedule::{QmcPrimeBatchScheduler, SplitMix64};
use twindragon_train::transformer::{TransformerConfig, TransformerModel};
use std::time::Instant;

// =============================================================================
// Suite 1: Algorithmic Generalization (Associative Recall + Modular Arithmetic)
// =============================================================================
// Vocab layout (size 48):
//   0..17 : values / numbers 0..16
//  17..33 : keys K0..K15
//     33  : SEP_AR ('?')
//     34  : OP_ADD ('+')
//     35  : OP_SUB ('-')
//     36  : EQ     ('=')
//     37  : BOS
const VOCAB_ALGO: usize = 40;
const KEY_BASE: usize = 17;
const TOK_QUERY: usize = 33;
const TOK_ADD: usize = 34;
const TOK_SUB: usize = 35;
const TOK_EQ: usize = 36;
const TOK_BOS: usize = 37;

struct AlgoSample {
    tokens: Vec<usize>,
    targets: Vec<usize>,
    mask: Vec<bool>,
}

/// Generate an Associative Recall example:
/// `BOS k0 v0 k1 v1 k2 v2 k3 v3 ? k_q` -> predict `v_q` at the final position!
fn gen_assoc_recall(rng: &mut SplitMix64) -> AlgoSample {
    // Pick 4 distinct keys from 0..16
    let mut keys = [0usize; 4];
    for i in 0..4 {
        loop {
            let k = rng.next_usize(16);
            if !keys[..i].contains(&k) {
                keys[i] = k;
                break;
            }
        }
    }
    let mut vals = [0usize; 4];
    for i in 0..4 {
        vals[i] = rng.next_usize(17);
    }
    let q_idx = rng.next_usize(4);

    // Input length = 11: [BOS, k0, v0, k1, v1, k2, v2, k3, v3, ?, k_q]
    let tokens = vec![
        TOK_BOS,
        KEY_BASE + keys[0], vals[0],
        KEY_BASE + keys[1], vals[1],
        KEY_BASE + keys[2], vals[2],
        KEY_BASE + keys[3], vals[3],
        TOK_QUERY,
        KEY_BASE + keys[q_idx],
    ];
    let mut targets = vec![0usize; tokens.len()];
    for i in 0..(tokens.len() - 1) {
        targets[i] = tokens[i + 1];
    }
    targets[tokens.len() - 1] = vals[q_idx];

    let mut mask = vec![false; tokens.len()];
    mask[tokens.len() - 1] = true; // Supervise exact retrieval answer
    AlgoSample { tokens, targets, mask }
}

/// Generate a Modular Arithmetic example:
/// `BOS a (+|-) b =` -> predict `(a ± b) mod 17`!
fn gen_mod_arith(rng: &mut SplitMix64, is_sub: bool) -> AlgoSample {
    let a = rng.next_usize(17);
    let b = rng.next_usize(17);
    let ans = if is_sub { (a + 17 - b) % 17 } else { (a + b) % 17 };
    let op = if is_sub { TOK_SUB } else { TOK_ADD };
    // Pad with prefix context so sequence length is comparable
    let tokens = vec![TOK_BOS, a, op, b, TOK_EQ];
    let targets = vec![a, op, b, TOK_EQ, ans];
    let mask = vec![false, false, false, false, true];
    AlgoSample { tokens, targets, mask }
}

struct RunConfig {
    name: &'static str,
    mode: LinearMode,
    anneal_h4_to_h2: bool,
    block_density: f32,
    optim: OptimKind,
    use_qmc: bool,
    lr: f32,
}

fn run_algo_suite(steps: usize, batch_size: usize) {
    println!("=========================================================================================================");
    println!("  1. FROM-SCRATCH CPU PRETRAINING: Associative Recall + Modular Arithmetic (2L RoPE+SwiGLU, d=64, CPU)");
    println!("=========================================================================================================");
    println!(
        "{:<34} | {:>7} | {:>7} | {:>7} | {:>8} | {:>8} | {:>8}",
        "Configuration", "ValLoss", "AR Acc", "Mod Acc", "Body KB", "Opt KB", "Time (s)"
    );
    println!("{:-<105}", "");

    // Fixed held-out validation sets (unseen samples)
    let mut val_rng = SplitMix64::new(0x9999_AAAA_BBBB_CCCC);
    let val_ar: Vec<AlgoSample> = (0..120).map(|_| gen_assoc_recall(&mut val_rng)).collect();
    let val_mod: Vec<AlgoSample> = (0..120)
        .map(|i| gen_mod_arith(&mut val_rng, i % 2 == 1))
        .collect();

    let runs = [
        RunConfig {
            name: "FP32 Dense (AdamW)",
            mode: LinearMode::Fp32,
            anneal_h4_to_h2: false,
            block_density: 1.0,
            optim: OptimKind::AdamW,
            use_qmc: false,
            lr: 4e-3,
        },
        RunConfig {
            name: "H4-Twist Isoclinic 4.25b (AdamW)",
            mode: LinearMode::HTwistIsoclinic { k_bits: 4 },
            anneal_h4_to_h2: false,
            block_density: 1.0,
            optim: OptimKind::AdamW,
            use_qmc: false,
            lr: 4e-3,
        },
        RunConfig {
            name: "H3-Twist Isoclinic 3.25b (AdamW)",
            mode: LinearMode::HTwistIsoclinic { k_bits: 3 },
            anneal_h4_to_h2: false,
            block_density: 1.0,
            optim: OptimKind::AdamW,
            use_qmc: false,
            lr: 4e-3,
        },
        RunConfig {
            name: "H2-Twist Isoclinic 2.25b (AdamW)",
            mode: LinearMode::HTwistIsoclinic { k_bits: 2 },
            anneal_h4_to_h2: false,
            block_density: 1.0,
            optim: OptimKind::AdamW,
            use_qmc: false,
            lr: 4e-3,
        },
        RunConfig {
            name: "H4->H2 Annealed 2.25b (AdamW)",
            mode: LinearMode::HTwistIsoclinic { k_bits: 4 },
            anneal_h4_to_h2: true,
            block_density: 1.0,
            optim: OptimKind::AdamW,
            use_qmc: false,
            lr: 4e-3,
        },
        RunConfig {
            name: "H4-Twist P1(Fp) 50% Sparse (AdamW)",
            mode: LinearMode::HTwistIsoclinic { k_bits: 4 },
            anneal_h4_to_h2: false,
            block_density: 0.5,
            optim: OptimKind::AdamW,
            use_qmc: false,
            lr: 4e-3,
        },
        RunConfig {
            name: "H4-Twist Isoclinic 4.25b (Muon)",
            mode: LinearMode::HTwistIsoclinic { k_bits: 4 },
            anneal_h4_to_h2: false,
            block_density: 1.0,
            optim: OptimKind::Muon,
            use_qmc: false,
            lr: 4e-3,
        },
        RunConfig {
            name: "H4-Twist Isoclinic 4.25b (Lion)",
            mode: LinearMode::HTwistIsoclinic { k_bits: 4 },
            anneal_h4_to_h2: false,
            block_density: 1.0,
            optim: OptimKind::Lion,
            use_qmc: false,
            lr: 4e-3,
        },
        RunConfig {
            name: "H4-Twist + QMC(2,3) Batch (AdamW)",
            mode: LinearMode::HTwistIsoclinic { k_bits: 4 },
            anneal_h4_to_h2: false,
            block_density: 1.0,
            optim: OptimKind::AdamW,
            use_qmc: true,
            lr: 4e-3,
        },
    ];

    for rc in &runs {
        let cfg = TransformerConfig {
            vocab_size: VOCAB_ALGO,
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            d_ff: 128,
            max_seq_len: 16,
            mode: rc.mode,
            block_density: rc.block_density,
        };
        let mut model = TransformerModel::new(cfg, rc.optim, 0x2026_0001);
        let mut train_rng = SplitMix64::new(0x7777_8888);
        let mut qmc = QmcPrimeBatchScheduler::new(3, 1, [0.17, 0.41]);
        let inv_b = 1.0 / (batch_size as f32);

        let t0 = Instant::now();
        for step in 0..steps {
            // Progressive precision annealing: 60% H4 -> 20% H3 -> 20% H2
            if rc.anneal_h4_to_h2 {
                if step == (steps * 6) / 10 {
                    model.set_htwist_k_bits(3);
                } else if step == (steps * 8) / 10 {
                    model.set_htwist_k_bits(2);
                }
            }

            model.zero_grad();
            for _ in 0..batch_size {
                let domain = if rc.use_qmc {
                    qmc.next_stratum().0
                } else {
                    train_rng.next_usize(3)
                };
                let sample = match domain {
                    0 => gen_assoc_recall(&mut train_rng),
                    1 => gen_mod_arith(&mut train_rng, false),
                    _ => gen_mod_arith(&mut train_rng, true),
                };
                model.forward_backward_sequence(&sample.tokens, &sample.targets, Some(&sample.mask), inv_b);
            }
            let lr = cosine_lr(step, steps, steps / 10, rc.lr, rc.lr * 0.1);
            model.step(step + 1, lr, 0.01, 1.0);
        }
        let elapsed = t0.elapsed().as_secs_f64();

        // Evaluate on held-out AR and Mod Arithmetic sets
        let mut ar_loss = 0.0f32;
        let mut ar_ok = 0usize;
        let mut ar_n = 0usize;
        for s in &val_ar {
            let (l, ok, n) = model.eval_sequence(&s.tokens, &s.targets, Some(&s.mask));
            ar_loss += l;
            ar_ok += ok;
            ar_n += n;
        }
        let mut mod_loss = 0.0f32;
        let mut mod_ok = 0usize;
        let mut mod_n = 0usize;
        for s in &val_mod {
            let (l, ok, n) = model.eval_sequence(&s.tokens, &s.targets, Some(&s.mask));
            mod_loss += l;
            mod_ok += ok;
            mod_n += n;
        }

        let avg_val_loss = (ar_loss + mod_loss) / ((ar_n + mod_n) as f32);
        let ar_acc = 100.0 * (ar_ok as f64) / (ar_n as f64);
        let mod_acc = 100.0 * (mod_ok as f64) / (mod_n as f64);
        let body_kb = (model.body_inference_bytes() as f64) / 1024.0;
        let opt_kb = (model.optimizer_state_bytes() as f64) / 1024.0;

        println!(
            "{:<34} | {:>7.3} | {:>6.1}% | {:>6.1}% | {:>5.1} KB | {:>5.1} KB | {:>7.2}s",
            rc.name, avg_val_loss, ar_acc, mod_acc, body_kb, opt_kb, elapsed
        );
    }
}

// =============================================================================
// Suite 2: Real Text Char-Level Autoregressive Language Modeling
// =============================================================================
fn load_text_corpus(custom_path: Option<&str>) -> Vec<u8> {
    if let Some(p) = custom_path {
        if let Ok(bytes) = std::fs::read(p) {
            if bytes.len() >= 2048 {
                return bytes;
            }
        }
    }
    // Default: concatenate repository docs (`SPEC.md` + `README.md`) as a real technical corpus!
    let mut buf = Vec::new();
    for p in ["SPEC.md", "README.md", "crates/twindragon-core/src/htwist.rs"] {
        if let Ok(b) = std::fs::read(p) {
            buf.extend_from_slice(&b);
            buf.push(b'\n');
        }
    }
    if buf.len() < 4096 {
        let fallback = b"Twindragon is a Hurwitz quaternion neural network architecture using radix -(1+i) and D4* coset-dual quantization for zero-repack 4x4 isoclinic training and inference on CPU and Apple Silicon.\n";
        while buf.len() < 16384 {
            buf.extend_from_slice(fallback);
        }
    }
    buf
}

fn run_text_lm_suite(custom_path: Option<&str>, steps: usize, batch_size: usize, seq_len: usize) {
    let raw = load_text_corpus(custom_path);
    // Map unique bytes into compact vocabulary
    let mut byte_to_id = [usize::MAX; 256];
    let mut vocab_size = 0usize;
    let mut all_toks = Vec::with_capacity(raw.len());
    for &b in &raw {
        if byte_to_id[b as usize] == usize::MAX {
            byte_to_id[b as usize] = vocab_size;
            vocab_size += 1;
        }
        all_toks.push(byte_to_id[b as usize]);
    }
    let split = (all_toks.len() * 85) / 100;
    let train_toks = &all_toks[..split];
    let val_toks = &all_toks[split..];

    println!("\n=========================================================================================================");
    println!(
        "  2. REAL TEXT AUTOREGRESSIVE LM (corpus={} chars, vocab={}, seq_len={}, 2L RoPE+SwiGLU d=64, CPU)",
        all_toks.len(),
        vocab_size,
        seq_len
    );
    println!("=========================================================================================================");
    println!(
        "{:<34} | {:>8} | {:>8} | {:>8} | {:>8} | {:>10}",
        "Configuration", "ValLoss", "Val PPL", "Body KB", "Opt KB", "Train tok/s"
    );
    println!("{:-<105}", "");

    let runs = [
        ("FP32 Dense (AdamW)", LinearMode::Fp32, false, 1.0f32, OptimKind::AdamW),
        ("H4-Twist Isoclinic 4.25b (AdamW)", LinearMode::HTwistIsoclinic { k_bits: 4 }, false, 1.0, OptimKind::AdamW),
        ("H3-Twist Isoclinic 3.25b (AdamW)", LinearMode::HTwistIsoclinic { k_bits: 3 }, false, 1.0, OptimKind::AdamW),
        ("H4->H2 Annealed 2.25b (AdamW)", LinearMode::HTwistIsoclinic { k_bits: 4 }, true, 1.0, OptimKind::AdamW),
        ("H4-Twist P1(Fp) 50% Sparse (AdamW)", LinearMode::HTwistIsoclinic { k_bits: 4 }, false, 0.5, OptimKind::AdamW),
        ("H4-Twist Isoclinic 4.25b (Muon)", LinearMode::HTwistIsoclinic { k_bits: 4 }, false, 1.0, OptimKind::Muon),
    ];

    for &(name, mode, anneal, density, optim) in &runs {
        let cfg = TransformerConfig {
            vocab_size,
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            d_ff: 128,
            max_seq_len: seq_len + 1,
            mode,
            block_density: density,
        };
        let mut model = TransformerModel::new(cfg, optim, 0x2026_0002);
        let mut rng = SplitMix64::new(0x5555_6666);
        let inv_b = 1.0 / (batch_size as f32);
        let max_start = train_toks.len().saturating_sub(seq_len + 2).max(1);

        let t0 = Instant::now();
        for step in 0..steps {
            if anneal {
                if step == (steps * 6) / 10 {
                    model.set_htwist_k_bits(3);
                } else if step == (steps * 8) / 10 {
                    model.set_htwist_k_bits(2);
                }
            }
            model.zero_grad();
            for _ in 0..batch_size {
                let st = rng.next_usize(max_start);
                let inp = &train_toks[st..st + seq_len];
                let tgt = &train_toks[st + 1..st + seq_len + 1];
                model.forward_backward_sequence(inp, tgt, None, inv_b);
            }
            let lr = cosine_lr(step, steps, steps / 10, 4e-3, 4e-4);
            model.step(step + 1, lr, 0.01, 1.0);
        }
        let secs = t0.elapsed().as_secs_f64();
        let tok_s = ((steps * batch_size * seq_len) as f64) / secs;

        // Evaluate held-out validation chunks
        let mut v_loss = 0.0f32;
        let mut v_n = 0usize;
        let mut pos = 0usize;
        while pos + seq_len + 1 < val_toks.len() {
            let (l, _ok, n) = model.eval_sequence(
                &val_toks[pos..pos + seq_len],
                &val_toks[pos + 1..pos + seq_len + 1],
                None,
            );
            v_loss += l;
            v_n += n;
            pos += seq_len;
        }
        let avg_vl = v_loss / (v_n.max(1) as f32);
        let ppl = avg_vl.exp();
        let body_kb = (model.body_inference_bytes() as f64) / 1024.0;
        let opt_kb = (model.optimizer_state_bytes() as f64) / 1024.0;

        println!(
            "{:<34} | {:>8.3} | {:>8.2} | {:>5.1} KB | {:>5.1} KB | {:>8.0}/s",
            name, avg_vl, ppl, body_kb, opt_kb, tok_s
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut custom_data: Option<String> = None;
    let mut algo_steps = 300usize;
    let mut lm_steps = 250usize;
    let mut gauge_ptq = false;
    let mut gauge_steps = 50usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--data" if i + 1 < args.len() => {
                custom_data = Some(args[i + 1].clone());
                i += 2;
            }
            "--algo-steps" if i + 1 < args.len() => {
                algo_steps = args[i + 1].parse().unwrap_or(algo_steps);
                i += 2;
            }
            "--lm-steps" if i + 1 < args.len() => {
                lm_steps = args[i + 1].parse().unwrap_or(lm_steps);
                i += 2;
            }
            "--gauge-ptq" => {
                gauge_ptq = true;
                i += 1;
            }
            "--gauge-steps" if i + 1 < args.len() => {
                gauge_steps = args[i + 1].parse().unwrap_or(gauge_steps);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    if gauge_ptq {
        let raw = load_text_corpus(custom_data.as_deref());
        run_gauge_ptq_suite(&raw, lm_steps, gauge_steps);
        return;
    }

    run_algo_suite(algo_steps, 8);
    run_text_lm_suite(custom_data.as_deref(), lm_steps, 4, 32);
}
