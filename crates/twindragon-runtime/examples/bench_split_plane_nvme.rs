// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Real NVMe SSD Split-Plane (`s0_q2` in RAM + `s_lo2` on NVMe) MoE Benchmark.
//!
//! Measures end-to-end token throughput on Apple Silicon / x86-64 CPUs using:
//!   1. **Real NVMe SSD I/O** (`fcntl(F_NOCACHE, 1)` on macOS so the OS page cache CANNOT cheat!)
//!   2. **Real `HTwistNestedSoaMatrix` `2+2`-bit compute** (`s0_q2` resident in RAM, `s_lo2` evicted
//!      to a 4 KB-aligned `.slo2.bin` sidecar file and fetched asynchronously via POSIX `pread`)
//!   3. **Real per-layer Attention Q/K/V/O matvecs** so lookahead prefetching
//!      (`router_L(h_L)` + `router_{L+1}(h_L)`) overlaps the true microsecond compute window!
//!   4. **1-Barrier Expert-Parallel MoE execution** (matching `engine.rs`).
//!
//! Benchmarks three real-world ultra-sparse MoE architectures:
//!   - **Qwen3-Next-80B-A3B** (48L, d=2048, 512 experts, top-10, inter=512)
//!   - **Qwen3-30B-A3B**      (48L, d=2048, 128 experts, top-8,  inter=768)
//!   - **gpt-oss-120B shape** (36L, d=2816, 128 experts, top-4,  inter=2816)
//!
//! Usage:
//!   cargo run --release --example bench_split_plane_nvme -p twindragon-runtime -- [threads]

use twindragon_core::{generate_rht_signs_from_mask64, HTwistSymbol, TD_RHT64_SIGN_MASK};
use twindragon_kernels::{
    active_simd_backend, matvec_htwist_dot_grouped_par, parallel_run, HTwistGroupedDotMatrix,
    HTwistNestedSoaMatrix,
};
use twindragon_runtime::split_plane::{SplitPlaneNvmeStore, SplitPlaneSidecarWriter};
use std::sync::Arc;
use std::time::Instant;

struct ModelSpec {
    name: &'static str,
    full_layers: usize,
    sim_layers: usize,
    d: usize,
    q_dim: usize,
    kv_dim: usize,
    inter: usize,
    num_experts: usize,
    top_k: usize,
    hot_cache_frac: f64,
    full_h4_gb: f64,
    s0_q2_ram_gb: f64,
    hot_cache_ram_gb: f64,
}

fn make_h4_symbols(rows: usize, cols: usize, seed: u64) -> (Vec<HTwistSymbol>, Vec<f64>) {
    let chunks = cols / 4;
    let ng = cols / 128;
    let mut st = seed;
    let mut syms = Vec::with_capacity(rows * chunks);
    for _ in 0..rows * chunks {
        let mut q = [0i32; 4];
        for i in 0..4 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            q[i] = 2 * (((st >> 40) & 15) as i32) - 15;
        }
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        syms.push(HTwistSymbol::from_odd_coords(q, ((st >> 63) & 1) as u8, 4));
    }
    let scales = vec![0.005f64; rows * ng];
    (syms, scales)
}

fn make_nested_soa(rows: usize, cols: usize, seed: u64) -> HTwistNestedSoaMatrix {
    let (syms, scales) = make_h4_symbols(rows, cols, seed);
    let signs = Some(generate_rht_signs_from_mask64(cols, TD_RHT64_SIGN_MASK));
    HTwistNestedSoaMatrix::from_symbols(&syms, rows, cols / 4, &scales, signs, 64)
}

fn make_attn_dot(rows: usize, cols: usize, seed: u64) -> HTwistGroupedDotMatrix {
    let (syms, scales) = make_h4_symbols(rows, cols, seed);
    let signs = Some(generate_rht_signs_from_mask64(cols, TD_RHT64_SIGN_MASK));
    let mut m = HTwistGroupedDotMatrix::from_parts(&syms, rows, cols / 4, 4, 32, &scales, signs, 64);
    m.repack_r4_inplace();
    m
}

struct XorShift64(u64);
impl XorShift64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

fn sample_zipf_topk(
    rng: &mut XorShift64,
    cdf: &[f64],
    top_k: usize,
    out_ids: &mut Vec<usize>,
    out_probs: &mut Vec<f32>,
) {
    out_ids.clear();
    out_probs.clear();
    let n = cdf.len();
    while out_ids.len() < top_k {
        let u = rng.next_f64();
        let idx = cdf.partition_point(|&c| c < u).min(n - 1);
        if !out_ids.contains(&idx) {
            out_ids.push(idx);
        }
    }
    let mut sum = 0.0f32;
    for r in 0..top_k {
        let w = (-(r as f32) * 0.42).exp();
        out_probs.push(w);
        sum += w;
    }
    for w in out_probs.iter_mut() {
        *w /= sum;
    }
}

fn simulate_lookahead_prediction(
    rng: &mut XorShift64,
    cdf: &[f64],
    true_ids: &[usize],
    pred_k: usize,
    recall: f64,
    out_pred: &mut Vec<usize>,
) {
    out_pred.clear();
    let n = cdf.len();
    for &eid in true_ids.iter().take(pred_k) {
        if rng.next_f64() < recall {
            out_pred.push(eid);
        } else {
            let u = rng.next_f64();
            let miss = cdf.partition_point(|&c| c < u).min(n - 1);
            if !out_pred.contains(&miss) {
                out_pred.push(miss);
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum BenchMode {
    FullRamH4,
    FullRamProb65,
    NvmeSyncDemand,
    NvmeLookaheadDeadline { deadline_us: u64 },
    NvmeLookaheadZeroStall,
}

fn run_model_bench(spec: &ModelSpec, threads: usize, io_threads: usize) {
    let t_setup = Instant::now();
    // Cache-busting pool of real `HTwistNestedSoaMatrix` triplets (> M3 Max 48 MB SLC so DRAM streams!)
    let pool_len = if spec.inter >= 2048 { 12 } else { 48 };
    let mut full_pool: Vec<(HTwistNestedSoaMatrix, HTwistNestedSoaMatrix, HTwistNestedSoaMatrix)> =
        Vec::with_capacity(pool_len);
    for p in 0..pool_len {
        let base_seed = 0x51A0_0000 + (p as u64) * 31;
        let g = make_nested_soa(spec.inter, spec.d, base_seed + 1);
        let u = make_nested_soa(spec.inter, spec.d, base_seed + 2);
        let d = make_nested_soa(spec.d, spec.inter, base_seed + 3);
        full_pool.push((g, u, d));
    }

    // Real Attention Q/K/V/O matrices so the lookahead prefetcher overlaps the REAL microsecond
    // window of Attention + Router compute!
    let w_q = make_attn_dot(spec.q_dim, spec.d, 0xA101);
    let w_k = make_attn_dot(spec.kv_dim, spec.d, 0xA102);
    let w_v = make_attn_dot(spec.kv_dim, spec.d, 0xA103);
    let w_o = make_attn_dot(spec.d, spec.q_dim, 0xA104);

    // Build evicted `s0_q2`-only pool (exact Split-Plane RAM layout)
    let mut s0_pool = full_pool.clone();
    let sample_g_slo2 = s0_pool[0].0.s_lo2.clone();
    let sample_u_slo2 = s0_pool[0].1.s_lo2.clone();
    let sample_d_slo2 = s0_pool[0].2.s_lo2.clone();
    for (g, u, d) in &mut s0_pool {
        let _ = g.take_slo2();
        let _ = u.take_slo2();
        let _ = d.take_slo2();
    }
    let exp_slo2_bytes = sample_g_slo2.len() + sample_u_slo2.len() + sample_d_slo2.len();

    // Write a REAL ~1.1-1.5 GiB 4 KB-aligned `.slo2.bin` sidecar file on NVMe SSD!
    let sidecar_path = std::env::temp_dir().join(format!(
        "twindragon_bench_{}_{}.slo2.bin",
        spec.name.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
        std::process::id()
    ));
    let mut writer = SplitPlaneSidecarWriter::create(&sidecar_path, spec.sim_layers, spec.num_experts)
        .expect("create sidecar");
    for l in 0..spec.sim_layers {
        for e in 0..spec.num_experts {
            writer
                .write_expert(l, e, &sample_g_slo2, &sample_u_slo2, &sample_d_slo2)
                .expect("write_expert");
        }
    }
    let total_disk_bytes = writer.total_disk_bytes();
    let cache_slots = ((spec.sim_layers * spec.num_experts) as f64 * spec.hot_cache_frac)
        .round()
        .max(spec.top_k as f64 * 4.0) as usize;
    let cache_bytes = cache_slots * exp_slo2_bytes;

    // disable_os_cache = true (F_NOCACHE on macOS!) -> NO OS page-cache cheating!
    let store: Arc<SplitPlaneNvmeStore> = writer
        .finish(cache_bytes, io_threads, true, true)
        .expect("finish sidecar");

    // Precompute Zipf(alpha = 0.85) CDF over `num_experts` (heavier tail -> genuine cold NVMe misses!)
    let alpha = 0.85f64;
    let mut cdf = Vec::with_capacity(spec.num_experts);
    let mut acc = 0.0f64;
    for r in 1..=spec.num_experts {
        acc += 1.0 / (r as f64).powf(alpha);
        cdf.push(acc);
    }
    for c in &mut cdf {
        *c /= acc;
    }

    let warmup_toks = 48usize;
    let meas_toks = 96usize;
    let total_toks = warmup_toks + meas_toks;
    let mut rng = XorShift64(0xCAFE_BABE_1234_5678 ^ (spec.num_experts as u64));

    let prob_cum_thresh = 0.65f32;
    let pred_k = (spec.top_k / 2).max(2).min(4);
    let mut trace: Vec<Vec<(Vec<usize>, Vec<f32>, Vec<usize>)>> = Vec::with_capacity(total_toks);
    for _ in 0..total_toks {
        let mut layer_tr = Vec::with_capacity(spec.sim_layers);
        for _ in 0..spec.sim_layers {
            let mut ids = Vec::with_capacity(spec.top_k);
            let mut probs = Vec::with_capacity(spec.top_k);
            let mut pred = Vec::with_capacity(pred_k);
            sample_zipf_topk(&mut rng, &cdf, spec.top_k, &mut ids, &mut probs);
            simulate_lookahead_prediction(&mut rng, &cdf, &ids, pred_k, 0.85, &mut pred);
            layer_tr.push((ids, probs, pred));
        }
        trace.push(layer_tr);
    }

    println!();
    println!("==================================================================================================================");
    println!(
        "  {} ({}L, d={}, {} exp, top-{}, inter={})",
        spec.name, spec.full_layers, spec.d, spec.num_experts, spec.top_k, spec.inter
    );
    println!(
        "  Full H4: {:.1} GB | Split-Plane RAM: {:.1} GB s0_q2 + {:.1} GB hot cache = {:.1} GB (vs 36 GB laptop RAM)",
        spec.full_h4_gb,
        spec.s0_q2_ram_gb,
        spec.hot_cache_ram_gb,
        spec.s0_q2_ram_gb + spec.hot_cache_ram_gb
    );
    println!(
        "  Real NVMe Sidecar: {:.2} GiB ({}L x {} exp x {:.0} KB s_lo2, F_NOCACHE=ON, {} IO threads, cache={:.0}% = {} slots) [setup {:.1}s]",
        total_disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        spec.sim_layers,
        spec.num_experts,
        exp_slo2_bytes as f64 / 1024.0,
        io_threads,
        spec.hot_cache_frac * 100.0,
        cache_slots,
        t_setup.elapsed().as_secs_f64()
    );
    println!("==================================================================================================================");
    println!(
        "{:<42} | {:>9} | {:>9} | {:>8} | {:>10} | {:>10}",
        "Execution Mode", "ms / L", "Full tok/s", "H4 Hit%", "NVMe MB/t", "NVMe GB/s"
    );
    println!("{:-<114}", "");

    let x_in: Vec<f32> = (0..spec.d).map(|i| ((i as f32) * 0.037).sin()).collect();
    let mut q_buf = vec![0.0f32; spec.q_dim];
    let mut k_buf = vec![0.0f32; spec.kv_dim];
    let mut v_buf = vec![0.0f32; spec.kv_dim];
    let mut o_buf = vec![0.0f32; spec.d];
    let mut acc_buf = vec![0.0f32; spec.d];

    let mut x_work = Vec::new();
    let mut x_t0 = Vec::new();
    let mut x_t1 = Vec::new();
    let mut x_scales = Vec::new();
    let mut x_lut = Vec::new();

    // Per-expert scratch buffers for 1-barrier expert-parallel execution (matches engine.rs!)
    let mut exp_outs: Vec<Vec<f32>> = (0..spec.top_k).map(|_| vec![0.0f32; spec.d]).collect();
    let mut exp_gates: Vec<Vec<f32>> = (0..spec.top_k).map(|_| vec![0.0f32; spec.inter]).collect();
    let mut exp_ups: Vec<Vec<f32>> = (0..spec.top_k).map(|_| vec![0.0f32; spec.inter]).collect();
    let mut exp_gwork: Vec<Vec<f32>> = (0..spec.top_k).map(|_| Vec::new()).collect();
    let mut exp_gt0: Vec<Vec<i8>> = (0..spec.top_k).map(|_| Vec::new()).collect();
    let mut exp_gt1: Vec<Vec<i8>> = (0..spec.top_k).map(|_| Vec::new()).collect();
    let mut exp_gsc: Vec<Vec<f32>> = (0..spec.top_k).map(|_| Vec::new()).collect();
    let mut exp_glut: Vec<Vec<i8>> = (0..spec.top_k).map(|_| Vec::new()).collect();

    let modes: &[(&str, BenchMode)] = &[
        ("1. Full RAM H4 (ideal >36GB RAM)", BenchMode::FullRamH4),
        ("2. Full RAM Prob65 (ideal >36GB RAM)", BenchMode::FullRamProb65),
        ("3. NVMe Sync Demand (no lookahead, 50ms)", BenchMode::NvmeSyncDemand),
        (
            "4. Split-Plane Lookahead + 250us deadline",
            BenchMode::NvmeLookaheadDeadline { deadline_us: 250 },
        ),
        (
            "5. Split-Plane Lookahead + 0us Zero-Stall",
            BenchMode::NvmeLookaheadZeroStall,
        ),
    ];

    for &(label, mode) in modes {
        // Fresh cold cache before every mode (no cross-mode cache cheating!)
        store.clear_cache();
        let mut meas_elapsed_s = 0.0f64;

        for t in 0..total_toks {
            if t == warmup_toks {
                store.stats.reset();
            }
            let t0 = Instant::now();
            for l in 0..spec.sim_layers {
                let (ref ids, ref probs, ref pred_cur) = trace[t][l];

                // Step A: Pre-Attention Lookahead `router_L(h_L)` -> async prefetch top-prob experts
                match mode {
                    BenchMode::NvmeLookaheadDeadline { .. }
                    | BenchMode::NvmeLookaheadZeroStall => {
                        store.prefetch_experts(l, pred_cur);
                    }
                    _ => {}
                }

                // Step B: Real Attention Q/K/V/O matvecs (creates realistic compute overlap window!)
                matvec_htwist_dot_grouped_par(&w_q, &x_in, &mut q_buf, 63, threads);
                matvec_htwist_dot_grouped_par(&w_k, &x_in, &mut k_buf, 63, threads);
                matvec_htwist_dot_grouped_par(&w_v, &x_in, &mut v_buf, 63, threads);
                matvec_htwist_dot_grouped_par(&w_o, &q_buf, &mut o_buf, 63, threads);

                // Step C: Cross-Layer Lookahead `router_{L+1}(h_L_post_attn)` -> overlap with MoE!
                if l + 1 < spec.sim_layers {
                    match mode {
                        BenchMode::NvmeLookaheadDeadline { .. }
                        | BenchMode::NvmeLookaheadZeroStall => {
                            let (_, _, ref pred_next) = trace[t][l + 1];
                            store.prefetch_experts(l + 1, pred_next);
                        }
                        _ => {}
                    }
                }

                // Step D: MoE Top-K execution with real `HTwistNestedSoa` compute
                full_pool[0].0.prepare_activation(
                    &x_in,
                    63,
                    &mut x_work,
                    &mut x_t0,
                    &mut x_t1,
                    &mut x_scales,
                    &mut x_lut,
                );
                acc_buf.fill(0.0);

                let mut cum_p = 0.0f32;
                let mut need_h4 = [false; 16];
                for r in 0..spec.top_k {
                    need_h4[r] = match mode {
                        BenchMode::FullRamH4 => true,
                        _ => r == 0 || cum_p < prob_cum_thresh,
                    };
                    cum_p += probs[r];
                }

                let mut leases = Vec::with_capacity(spec.top_k);
                match mode {
                    BenchMode::FullRamH4 | BenchMode::FullRamProb65 => {
                        for _ in 0..spec.top_k {
                            leases.push(None);
                        }
                    }
                    BenchMode::NvmeSyncDemand => {
                        for r in 0..spec.top_k {
                            if need_h4[r] {
                                leases.push(store.try_acquire(l, ids[r], 50_000));
                            } else {
                                store.stats.tail_h2_skips.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                leases.push(None);
                            }
                        }
                    }
                    BenchMode::NvmeLookaheadDeadline { deadline_us } => {
                        let mut missed = [0usize; 16];
                        let mut n_miss = 0usize;
                        for r in 0..spec.top_k {
                            if need_h4[r] {
                                missed[n_miss] = ids[r];
                                n_miss += 1;
                            }
                        }
                        if n_miss > 0 {
                            store.prefetch_experts(l, &missed[..n_miss]);
                        }
                        for r in 0..spec.top_k {
                            if need_h4[r] {
                                leases.push(store.try_acquire(l, ids[r], deadline_us));
                            } else {
                                store.stats.tail_h2_skips.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                leases.push(None);
                            }
                        }
                    }
                    BenchMode::NvmeLookaheadZeroStall => {
                        for r in 0..spec.top_k {
                            if need_h4[r] {
                                let lease = store.try_acquire(l, ids[r], 0);
                                if lease.is_none() {
                                    store.prefetch_experts(l, &[ids[r]]);
                                }
                                leases.push(lease);
                            } else {
                                store.stats.tail_h2_skips.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                leases.push(None);
                            }
                        }
                    }
                }

                // 1-Barrier Expert-Parallel when top_k >= 8 (inner_t = 1, zero nesting),
                // or full-width row-parallel when top_k < 8 (e.g. gpt-oss-120B top-4 on 10 cores!)
                let x_t0_ref = x_t0.as_slice();
                let x_t1_ref = x_t1.as_slice();
                let x_lut_ref = x_lut.as_slice();
                let x_sc_ref = x_scales.as_slice();
                let leases_ref = leases.as_slice();
                let full_pool_ref = full_pool.as_slice();
                let s0_pool_ref = s0_pool.as_slice();
                let inter = spec.inter;
                let top_k = spec.top_k;
                let ids_ref = ids.as_slice();
                let out_ptrs = exp_outs.as_mut_ptr() as usize;
                let g_ptrs = exp_gates.as_mut_ptr() as usize;
                let u_ptrs = exp_ups.as_mut_ptr() as usize;
                let gw_ptrs = exp_gwork.as_mut_ptr() as usize;
                let gt0_ptrs = exp_gt0.as_mut_ptr() as usize;
                let gt1_ptrs = exp_gt1.as_mut_ptr() as usize;
                let gsc_ptrs = exp_gsc.as_mut_ptr() as usize;
                let glut_ptrs = exp_glut.as_mut_ptr() as usize;

                let run_one_expert = |r: usize, nt: usize| {
                    let out_r: &mut Vec<f32> = unsafe { &mut *(out_ptrs as *mut Vec<f32>).add(r) };
                    let g_r: &mut Vec<f32> = unsafe { &mut *(g_ptrs as *mut Vec<f32>).add(r) };
                    let u_r: &mut Vec<f32> = unsafe { &mut *(u_ptrs as *mut Vec<f32>).add(r) };
                    let gw_r: &mut Vec<f32> = unsafe { &mut *(gw_ptrs as *mut Vec<f32>).add(r) };
                    let gt0_r: &mut Vec<i8> = unsafe { &mut *(gt0_ptrs as *mut Vec<i8>).add(r) };
                    let gt1_r: &mut Vec<i8> = unsafe { &mut *(gt1_ptrs as *mut Vec<i8>).add(r) };
                    let gsc_r: &mut Vec<f32> = unsafe { &mut *(gsc_ptrs as *mut Vec<f32>).add(r) };
                    let glut_r: &mut Vec<i8> = unsafe { &mut *(glut_ptrs as *mut Vec<i8>).add(r) };

                    let eid = ids_ref[r];
                    let p_idx = (l * 7 + eid) % pool_len;
                    let is_h4 = need_h4[r];
                    match mode {
                        BenchMode::FullRamH4 | BenchMode::FullRamProb65 => {
                            let (ref mg, ref mu, ref md) = full_pool_ref[p_idx];
                            let rate = if is_h4 { 4 } else { 2 };
                            mg.matvec_at_rate_prequant(rate, x_t0_ref, x_t1_ref, x_lut_ref, x_sc_ref, g_r, nt);
                            mu.matvec_at_rate_prequant(rate, x_t0_ref, x_t1_ref, x_lut_ref, x_sc_ref, u_r, nt);
                            for j in 0..inter {
                                let g = g_r[j];
                                g_r[j] = (g / (1.0 + (-g).exp())) * u_r[j];
                            }
                            md.prepare_activation(g_r, 63, gw_r, gt0_r, gt1_r, gsc_r, glut_r);
                            md.matvec_at_rate_prequant(rate, gt0_r, gt1_r, glut_r, gsc_r, out_r, nt);
                        }
                        _ => {
                            let (ref mg, ref mu, ref md) = s0_pool_ref[p_idx];
                            if let Some(ref lease) = leases_ref[r] {
                                let (g_slo2, u_slo2, d_slo2) = lease.slices();
                                mg.matvec_at_rate_external_slo2_prequant(
                                    4,
                                    g_slo2,
                                    x_t0_ref,
                                    x_t1_ref,
                                    x_lut_ref,
                                    x_sc_ref,
                                    g_r,
                                    nt,
                                );
                                mu.matvec_at_rate_external_slo2_prequant(
                                    4,
                                    u_slo2,
                                    x_t0_ref,
                                    x_t1_ref,
                                    x_lut_ref,
                                    x_sc_ref,
                                    u_r,
                                    nt,
                                );
                                for j in 0..inter {
                                    let g = g_r[j];
                                    g_r[j] = (g / (1.0 + (-g).exp())) * u_r[j];
                                }
                                md.prepare_activation(g_r, 63, gw_r, gt0_r, gt1_r, gsc_r, glut_r);
                                md.matvec_at_rate_external_slo2_prequant(
                                    4,
                                    d_slo2,
                                    gt0_r,
                                    gt1_r,
                                    glut_r,
                                    gsc_r,
                                    out_r,
                                    nt,
                                );
                            } else {
                                mg.matvec_at_rate_external_slo2_prequant(
                                    2,
                                    &[],
                                    x_t0_ref,
                                    x_t1_ref,
                                    x_lut_ref,
                                    x_sc_ref,
                                    g_r,
                                    nt,
                                );
                                mu.matvec_at_rate_external_slo2_prequant(
                                    2,
                                    &[],
                                    x_t0_ref,
                                    x_t1_ref,
                                    x_lut_ref,
                                    x_sc_ref,
                                    u_r,
                                    nt,
                                );
                                for j in 0..inter {
                                    let g = g_r[j];
                                    g_r[j] = (g / (1.0 + (-g).exp())) * u_r[j];
                                }
                                md.prepare_activation(g_r, 63, gw_r, gt0_r, gt1_r, gsc_r, glut_r);
                                md.matvec_at_rate_external_slo2_prequant(
                                    2,
                                    &[],
                                    gt0_r,
                                    gt1_r,
                                    glut_r,
                                    gsc_r,
                                    out_r,
                                    nt,
                                );
                            }
                        }
                    }
                };

                if top_k >= 8 {
                    let n_workers = threads.min(top_k).max(1);
                    parallel_run(n_workers, |tid, n_t| {
                        let mut r = tid;
                        while r < top_k {
                            run_one_expert(r, 1);
                            r += n_t;
                        }
                    });
                } else {
                    for r in 0..top_k {
                        run_one_expert(r, threads);
                    }
                }
                for r in 0..spec.top_k {
                    let prob = probs[r];
                    let out_r = &exp_outs[r];
                    for j in 0..spec.d {
                        acc_buf[j] += prob * out_r[j];
                    }
                }
                drop(leases);
                std::hint::black_box(&acc_buf);
            }
            if t >= warmup_toks {
                meas_elapsed_s += t0.elapsed().as_secs_f64();
            }
        }

        let st = store.stats.snapshot();
        let ms_per_layer = (meas_elapsed_s / (meas_toks * spec.sim_layers) as f64) * 1e3;
        let full_tok_ms = ms_per_layer * (spec.full_layers as f64);
        let full_tps = 1000.0 / full_tok_ms;
        let scale_to_full = (spec.full_layers as f64) / (spec.sim_layers as f64);
        let nvme_mb_per_tok =
            (st.nvme_bytes_read as f64 / (1024.0 * 1024.0)) * scale_to_full / (meas_toks as f64);
        let nvme_gbs =
            (st.nvme_bytes_read as f64 / (1024.0 * 1024.0 * 1024.0)) / meas_elapsed_s.max(1e-9);
        let hit_str = match mode {
            BenchMode::FullRamH4 | BenchMode::FullRamProb65 => "100.0%".to_string(),
            _ => format!("{:5.1}%", st.h4_hit_rate() * 100.0),
        };
        println!(
            "{:<42} | {:>6.3} ms | {:>6.1} t/s | {:>8} | {:>7.1} MB | {:>6.2} GB/s",
            label, ms_per_layer, full_tps, hit_str, nvme_mb_per_tok, nvme_gbs
        );
    }
    drop(store);
}

fn main() {
    let threads: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().min(10))
                .unwrap_or(8)
        });
    let io_threads = 4usize;

    println!("==================================================================================================================");
    println!(
        "  TWINDRAGON REAL NVMe SSD SPLIT-PLANE BENCHMARK ({} | {} CPU threads | {} NVMe pread workers | F_NOCACHE=ON)",
        active_simd_backend(),
        threads,
        io_threads
    );
    println!("==================================================================================================================");

    let specs = [
        ModelSpec {
            name: "Qwen3-Next-80B-A3B",
            full_layers: 48,
            sim_layers: 3, // 3 x 512 x 768 KB = 1.125 GiB real sidecar on NVMe
            d: 2048,
            q_dim: 2048,
            kv_dim: 512,
            inter: 512,
            num_experts: 512,
            top_k: 10,
            hot_cache_frac: 0.15,
            full_h4_gb: 43.2,
            s0_q2_ram_gb: 24.4,
            hot_cache_ram_gb: 2.8,
        },
        ModelSpec {
            name: "Qwen3-30B-A3B",
            full_layers: 48,
            sim_layers: 8, // 8 x 128 x 1152 KB = 1.125 GiB real sidecar on NVMe
            d: 2048,
            q_dim: 4096,
            kv_dim: 512,
            inter: 768,
            num_experts: 128,
            top_k: 8,
            hot_cache_frac: 0.25,
            full_h4_gb: 16.5,
            s0_q2_ram_gb: 9.3,
            hot_cache_ram_gb: 1.8,
        },
        ModelSpec {
            name: "gpt-oss-120B (d=2816 shape)",
            full_layers: 36,
            sim_layers: 2, // 2 x 128 x 5.67 MB = 1.42 GiB real sidecar on NVMe
            d: 2816,
            q_dim: 4096,
            kv_dim: 512,
            inter: 2816,
            num_experts: 128,
            top_k: 4,
            hot_cache_frac: 0.20,
            full_h4_gb: 63.5,
            s0_q2_ram_gb: 34.8,
            hot_cache_ram_gb: 5.5,
        },
    ];

    for spec in &specs {
        run_model_bench(spec, threads, io_threads);
    }
}
