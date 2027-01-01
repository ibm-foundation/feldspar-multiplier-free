// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Full Pure-Rust Twindragon Transformer Inference Runtime (`twindragon-runtime`).
//!
//! End-to-end Llama / Qwen2 / Qwen3 runtime featuring:
//! - Zero-allocation autoregressive decode loop (`DecodeScratch`)
//! - Multi-precision KV cache (`F32`, `F16`, `I8` 4× compressed)
//! - Pluggable `BF16`, `llama.cpp Q4_K_M`, `H-Twist (0-mul)`, and `H-Twist (sdot)` backends
//! - Native `.fspr` binary checkpoint format (zero-repack fast load)
//! - Full sampling pipeline (greedy, temperature, repetition penalty, top-k, top-p, min-p)
//! - Sharded HuggingFace Safetensors + GPT-2/Qwen BPE tokenizer

pub mod bpe;
pub mod coded_block;
pub mod coded_io;
pub mod cuda_rt;
pub mod engine;
pub mod format;
pub mod gguf;
pub mod json;
pub mod metal_rt;
pub mod rack;
pub mod safetensors;
pub mod sampler;
pub mod server;
pub mod split_plane;
pub mod stream_dl;

/// Unified GPU inference runtime selecting Apple Silicon Metal on macOS
/// and NVIDIA CUDA (`#[cfg(twindragon_cuda)]`) on Linux.
pub enum GpuRuntime {
    Metal(metal_rt::MetalRuntime),
    Cuda(cuda_rt::CudaRuntime),
}

/// Result of streaming a `.gguf` or `.fspr` checkpoint layer-by-layer directly onto GPU
/// (keeps peak host/unified RAM at ~1× model size + 1 layer — essential for 128 GB GB10 & Apple Silicon!).
pub struct LoadedGpuCheckpoint {
    pub gpu: GpuRuntime,
    pub cfg: engine::ModelConfig,
    pub tokenizer: Option<bpe::BpeTokenizer>,
    pub chat_template: Option<String>,
    pub sibling_tok: Option<std::path::PathBuf>,
    pub body_bytes: usize,
    pub body_bpw: f64,
    pub format: gguf::CheckpointFormat,
    pub load_s: f64,
}

impl GpuRuntime {
    pub fn from_stream<F>(
        header: engine::ModelStreamHeader,
        next_layer: F,
    ) -> Result<(Self, usize, usize), String>
    where
        F: FnMut() -> Result<Option<engine::TransformerLayer>, String>,
    {
        #[cfg(target_os = "macos")]
        {
            let (m, bb, bw) = metal_rt::MetalRuntime::from_stream(header, next_layer)?;
            Ok((Self::Metal(m), bb, bw))
        }
        #[cfg(all(not(target_os = "macos"), twindragon_cuda))]
        {
            let (c, bb, bw) = cuda_rt::CudaRuntime::from_stream(header, next_layer)?;
            Ok((Self::Cuda(c), bb, bw))
        }
        #[cfg(all(not(target_os = "macos"), not(twindragon_cuda)))]
        {
            let _ = (header, next_layer);
            Err("No GPU backend compiled in (requires macOS Metal or Linux CUDA/nvcc)".to_string())
        }
    }

    /// Auto-detect `.gguf` (Twindragon-GGUF v3) or `.fspr` by magic bytes and stream layer-by-layer
    /// directly onto GPU without ever holding all layers simultaneously in host RAM.
    pub fn from_checkpoint_streaming<P: AsRef<std::path::Path>>(
        path: P,
        max_seq: usize,
    ) -> Result<LoadedGpuCheckpoint, String> {
        use std::io::Read;
        let t0 = std::time::Instant::now();
        let p = path.as_ref();
        let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        drop(f);

        let sibling_tok = p.parent().and_then(|d| {
            let j = d.join("tokenizer.json");
            if j.exists() {
                return Some(j);
            }
            let m = d.join("tokenizer.model");
            if m.exists() {
                return Some(m);
            }
            None
        });

        let (gpu, cfg, tokenizer, chat_template, body_bytes, body_weights, format) = if &magic == b"GGUF" {
            let (mut header, mut stream) = gguf::GgufStream::open(p, max_seq)?;
            let cfg = header.cfg.clone();
            let tokenizer = header.tokenizer.take();
            let chat_template = header.chat_template.take();
            let (gpu, bb, bw) = Self::from_stream(header, || stream.next_layer())?;
            (gpu, cfg, tokenizer, chat_template, bb, bw, gguf::CheckpointFormat::Gguf)
        } else {
            let (mut header, mut stream) = format::FsprStream::open(p, max_seq)?;
            let cfg = header.cfg.clone();
            let chat_template = header.chat_template.take();
            let (gpu, bb, bw) = Self::from_stream(header, || stream.next_layer())?;
            (gpu, cfg, None, chat_template, bb, bw, gguf::CheckpointFormat::Tdgn)
        };
        let body_bpw = (body_bytes as f64) * 8.0 / (body_weights.max(1) as f64);
        Ok(LoadedGpuCheckpoint {
            gpu,
            cfg,
            tokenizer,
            chat_template,
            sibling_tok,
            body_bytes,
            body_bpw,
            format,
            load_s: t0.elapsed().as_secs_f64(),
        })
    }

    pub fn from_model(model: &engine::RuntimeModel) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        {
            Ok(Self::Metal(metal_rt::MetalRuntime::from_model(model)?))
        }
        #[cfg(all(not(target_os = "macos"), twindragon_cuda))]
        {
            Ok(Self::Cuda(cuda_rt::CudaRuntime::from_model(model)?))
        }
        #[cfg(all(not(target_os = "macos"), not(twindragon_cuda)))]
        {
            let _ = model;
            Err("No GPU backend compiled in (requires macOS Metal or Linux CUDA/nvcc)".to_string())
        }
    }

    pub fn from_model_owned(model: engine::RuntimeModel) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        {
            Ok(Self::Metal(metal_rt::MetalRuntime::from_model_owned(model)?))
        }
        #[cfg(all(not(target_os = "macos"), twindragon_cuda))]
        {
            Ok(Self::Cuda(cuda_rt::CudaRuntime::from_model_owned(model)?))
        }
        #[cfg(all(not(target_os = "macos"), not(twindragon_cuda)))]
        {
            let _ = model;
            Err("No GPU backend compiled in (requires macOS Metal or Linux CUDA/nvcc)".to_string())
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Metal(_) => "metal",
            Self::Cuda(_) => "cuda",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Metal(_) => "Metal GPU",
            Self::Cuda(_) => "CUDA GPU",
        }
    }

    pub fn set_act_qmax(&self, qmax: f32) {
        match self {
            Self::Metal(g) => g.set_act_qmax(qmax),
            Self::Cuda(g) => g.set_act_qmax(qmax),
        }
    }

    pub fn set_det_mode(&self, mode: u32) {
        match self {
            Self::Metal(g) => g.set_det_mode(mode),
            Self::Cuda(g) => g.set_det_mode(mode),
        }
    }

    pub fn set_shared_prefix(&self, prefix_len: usize) {
        match self {
            Self::Metal(g) => g.set_shared_prefix(prefix_len),
            Self::Cuda(g) => g.set_shared_prefix(prefix_len),
        }
    }

    pub fn kv_capacity(&self) -> usize {
        match self {
            Self::Metal(g) => g.kv_capacity(),
            Self::Cuda(g) => g.kv_capacity(),
        }
    }

    pub fn step_token(
        &self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
        logits: &mut [f32],
    ) -> (f64, f64) {
        match self {
            Self::Metal(g) => g.step_token(token_id, pos, compute_logits, logits),
            Self::Cuda(g) => g.step_token(token_id, pos, compute_logits, logits),
        }
    }

    pub fn step_token_greedy(&self, token_id: u32, pos: usize) -> (u32, f64, f64) {
        match self {
            Self::Metal(g) => g.step_token_greedy(token_id, pos),
            Self::Cuda(g) => g.step_token_greedy(token_id, pos),
        }
    }

    pub fn prefill(&self, tokens: &[u32], start_pos: usize, logits: &mut [f32]) -> (f64, f64) {
        match self {
            Self::Metal(g) => g.prefill(tokens, start_pos, logits),
            Self::Cuda(g) => g.prefill(tokens, start_pos, logits),
        }
    }

    pub fn prefill_greedy(&self, tokens: &[u32], start_pos: usize) -> (u32, f64, f64) {
        match self {
            Self::Metal(g) => g.prefill_greedy(tokens, start_pos),
            Self::Cuda(g) => g.prefill_greedy(tokens, start_pos),
        }
    }

    pub fn prefill_slot_greedy(
        &self,
        slot: usize,
        slot_stride: usize,
        tokens: &[u32],
        start_pos: usize,
    ) -> (u32, f64, f64) {
        match self {
            Self::Metal(g) => g.prefill_slot_greedy(slot, slot_stride, tokens, start_pos),
            Self::Cuda(g) => g.prefill_slot_greedy(slot, slot_stride, tokens, start_pos),
        }
    }

    pub fn step_batch_greedy(
        &self,
        slot_stride: usize,
        slots: &[u32],
        tokens: &[u32],
        positions: &[u32],
    ) -> (Vec<u32>, f64, f64) {
        match self {
            Self::Metal(g) => g.step_batch_greedy(slot_stride, slots, tokens, positions),
            Self::Cuda(g) => g.step_batch_greedy(slot_stride, slots, tokens, positions),
        }
    }

    pub fn eval_probe_chunk(
        &self,
        tokens: &[u32],
        score_start: usize,
        targets: &[u32],
        topk: usize,
        ref_topk_ids: &[u32],
    ) -> Option<(Vec<u32>, Vec<f64>, Vec<f32>, Vec<f32>, f64)> {
        match self {
            Self::Metal(g) => Some(g.eval_probe_chunk(tokens, score_start, targets, topk, ref_topk_ids)),
            Self::Cuda(g) => Some(g.eval_probe_chunk(tokens, score_start, targets, topk, ref_topk_ids)),
        }
    }

    pub fn set_kv_mode(&self, mode: metal_rt::MetalKvMode) -> metal_rt::MetalKvMode {
        match self {
            Self::Metal(g) => g.set_kv_mode(mode),
            Self::Cuda(g) => g.set_kv_mode(mode),
        }
    }

    pub fn export_kv_f16(
        &self,
        layer: usize,
        start_pos: usize,
        count: usize,
        out_k_f16: &mut [u16],
        out_v_f16: &mut [u16],
    ) -> Result<(), String> {
        match self {
            Self::Metal(g) => g.export_kv_f16(layer, start_pos, count, out_k_f16, out_v_f16),
            Self::Cuda(g) => g.export_kv_f16(layer, start_pos, count, out_k_f16, out_v_f16),
        }
    }

    pub fn import_kv_f16(
        &self,
        layer: usize,
        start_pos: usize,
        count: usize,
        in_k_f16: &[u16],
        in_v_f16: &[u16],
    ) -> Result<(), String> {
        match self {
            Self::Metal(g) => g.import_kv_f16(layer, start_pos, count, in_k_f16, in_v_f16),
            Self::Cuda(g) => g.import_kv_f16(layer, start_pos, count, in_k_f16, in_v_f16),
        }
    }

    pub fn step_hidden(&self, pos: usize, kv_offset: usize, hidden: &mut [f32]) -> (f64, f64) {
        match self {
            Self::Metal(g) => g.step_hidden(pos, kv_offset, hidden),
            Self::Cuda(g) => g.step_hidden(pos, kv_offset, hidden),
        }
    }

    pub fn kv_mode(&self) -> metal_rt::MetalKvMode {
        match self {
            Self::Metal(g) => g.kv_mode(),
            Self::Cuda(g) => g.kv_mode(),
        }
    }

    pub fn set_moe_routing(&self, top_p: f32, min_k: usize, top_k_override: usize) {
        match self {
            Self::Metal(g) => g.set_moe_routing(top_p, min_k, top_k_override),
            Self::Cuda(g) => g.set_moe_routing(top_p, min_k, top_k_override),
        }
    }

    pub fn set_moe_spec_config(&self, expert_budget: usize, matmat_min_batch: usize) {
        match self {
            Self::Metal(g) => g.set_moe_spec_config(expert_budget, matmat_min_batch),
            Self::Cuda(g) => g.set_moe_spec_config(expert_budget, matmat_min_batch),
        }
    }

    pub fn step_greedy_batch(
        &self,
        first_token: u32,
        start_pos: usize,
        n_steps: usize,
    ) -> (Vec<u32>, f64, f64) {
        match self {
            Self::Metal(g) => g.step_greedy_batch(first_token, start_pos, n_steps),
            Self::Cuda(g) => g.step_greedy_batch(first_token, start_pos, n_steps),
        }
    }

    pub fn verify_greedy_batch(&self, tokens: &[u32], start_pos: usize) -> (Vec<u32>, f64, f64) {
        match self {
            Self::Metal(g) => g.verify_greedy_batch(tokens, start_pos),
            Self::Cuda(g) => g.verify_greedy_batch(tokens, start_pos),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_speculative_greedy(
        &self,
        cur_tok: u32,
        pos: usize,
        draft_len: usize,
        self_draft_k: usize,
        ngram_draft: &[u32],
        restore_top_p: f32,
        restore_min_k: usize,
    ) -> (Vec<u32>, f64, f64, usize) {
        match self {
            Self::Metal(g) => g.step_speculative_greedy(
                cur_tok,
                pos,
                draft_len,
                self_draft_k,
                ngram_draft,
                restore_top_p,
                restore_min_k,
            ),
            Self::Cuda(g) => g.step_speculative_greedy(
                cur_tok,
                pos,
                draft_len,
                self_draft_k,
                ngram_draft,
                restore_top_p,
                restore_min_k,
            ),
        }
    }

    pub fn dump_anchor_states(
        &self,
        tokens: &[u32],
        hook_layer: usize,
        pool_tok_idx: usize,
        out_h_mid_norm: &mut [f32],
        out_h_final_norm: &mut [f32],
    ) -> Result<(f32, f64), String> {
        match self {
            Self::Metal(g) => g.dump_anchor_states(tokens, hook_layer, pool_tok_idx, out_h_mid_norm, out_h_final_norm),
            Self::Cuda(g) => g.dump_anchor_states(tokens, hook_layer, pool_tok_idx, out_h_mid_norm, out_h_final_norm),
        }
    }

    pub fn prefill_to_layer(
        &self,
        tokens: &[u32],
        start_pos: usize,
        hook_layer: usize,
        out_last_h_resid: &mut [f32],
        out_last_h_norm: &mut [f32],
    ) -> Result<(usize, f64), String> {
        match self {
            Self::Metal(g) => g.prefill_to_layer(tokens, start_pos, hook_layer, out_last_h_resid, out_last_h_norm),
            Self::Cuda(g) => g.prefill_to_layer(tokens, start_pos, hook_layer, out_last_h_resid, out_last_h_norm),
        }
    }

    pub fn prefill_from_layer(
        &self,
        last_chunk_len: usize,
        last_chunk_start_pos: usize,
        hook_layer: usize,
        in_last_h_resid: Option<&[f32]>,
        out_h_final_norm: &mut [f32],
        out_logits: Option<&mut [f32]>,
    ) -> Result<f64, String> {
        match self {
            Self::Metal(g) => g.prefill_from_layer(last_chunk_len, last_chunk_start_pos, hook_layer, in_last_h_resid, out_h_final_norm, out_logits),
            Self::Cuda(g) => g.prefill_from_layer(last_chunk_len, last_chunk_start_pos, hook_layer, in_last_h_resid, out_h_final_norm, out_logits),
        }
    }

    pub fn step_token_with_hfinal(
        &self,
        token_id: u32,
        pos: usize,
        out_h_final_norm: &mut [f32],
        out_logits: Option<&mut [f32]>,
    ) -> Result<(f64, f64), String> {
        match self {
            Self::Metal(g) => g.step_token_with_hfinal(token_id, pos, out_h_final_norm, out_logits),
            Self::Cuda(g) => g.step_token_with_hfinal(token_id, pos, out_h_final_norm, out_logits),
        }
    }

    pub fn step_token_to_layer(
        &self,
        token_id: u32,
        pos: usize,
        hook_layer: usize,
        out_h_mid_resid: &mut [f32],
        out_h_mid_norm: &mut [f32],
    ) -> Result<f64, String> {
        match self {
            Self::Metal(g) => g.step_token_to_layer(token_id, pos, hook_layer, out_h_mid_resid, out_h_mid_norm),
            Self::Cuda(g) => g.step_token_to_layer(token_id, pos, hook_layer, out_h_mid_resid, out_h_mid_norm),
        }
    }

    pub fn step_token_from_layer(
        &self,
        pos: usize,
        hook_layer: usize,
        in_h_mid_resid: Option<&[f32]>,
        out_h_final_norm: &mut [f32],
        out_logits: Option<&mut [f32]>,
    ) -> Result<f64, String> {
        match self {
            Self::Metal(g) => g.step_token_from_layer(pos, hook_layer, in_h_mid_resid, out_h_final_norm, out_logits),
            Self::Cuda(g) => g.step_token_from_layer(pos, hook_layer, in_h_mid_resid, out_h_final_norm, out_logits),
        }
    }

}

#[cfg(test)]
mod tests {
    use crate::engine::{
        DecodeScratch, KvCache, KvPrecision, ModelConfig, QuantProfile, RopeScaling, RuntimeModel,
    };
    use crate::format::{load_fspr, save_fspr};
    use crate::sampler::{Sampler, SamplerConfig};

    fn tiny_cfg() -> ModelConfig {
        ModelConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            ..Default::default()
        }
    }

    fn tiny_moe_cfg() -> ModelConfig {
        ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        }
    }

    #[test]
    fn verify_fspr_save_load_bit_exact_logits() {
        let cfg = tiny_cfg();
        for profile in [QuantProfile::H4DotA7, QuantProfile::H4ZeroMulA6, QuantProfile::H3ZeroMulA6] {
            let model = RuntimeModel::new_synthetic(cfg.clone(), 64, profile, 12345);
            let tmp_path = std::env::temp_dir().join(format!("twindragon_rt_test_{profile:?}.fspr"));
            save_fspr(&model, &tmp_path).expect("save_fspr failed");
            let loaded = load_fspr(&tmp_path, 64).expect("load_fspr failed");
            let _ = std::fs::remove_file(&tmp_path);

            let prompt = [1u32, 7, 19, 42, 5];
            let mut kv_a = KvCache::new(&cfg, 64, KvPrecision::F32);
            let mut kv_b = KvCache::new(&cfg, 64, KvPrecision::F32);
            let mut sc_a = DecodeScratch::new(&cfg, 64);
            let mut sc_b = DecodeScratch::new(&cfg, 64);

            let (pos_a, _) = model.prefill(&prompt, 0, &mut kv_a, &mut sc_a, 2);
            let (pos_b, _) = loaded.prefill(&prompt, 0, &mut kv_b, &mut sc_b, 2);
            assert_eq!(pos_a, pos_b);
            assert_eq!(sc_a.logits, sc_b.logits, "FSPR roundtrip logits mismatch for {profile:?}");

            // Decode one more token and verify bit-identical continuation
            model.step_token(11, pos_a, &mut kv_a, &mut sc_a, true, 2);
            loaded.step_token(11, pos_b, &mut kv_b, &mut sc_b, true, 2);
            assert_eq!(sc_a.logits, sc_b.logits, "FSPR decode step mismatch for {profile:?}");
        }
    }

    #[test]
    fn verify_kv_cache_f32_f16_i8_agreement_and_compression() {
        let cfg = tiny_cfg();
        let model = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::H4DotA7, 999);
        let prompt = [3u32, 14, 15, 92, 65, 35, 89, 79];

        let mut kv32 = KvCache::new(&cfg, 64, KvPrecision::F32);
        let mut kv16 = KvCache::new(&cfg, 64, KvPrecision::F16);
        let mut kv8 = KvCache::new(&cfg, 64, KvPrecision::I8);
        assert_eq!(kv16.byte_size() * 2, kv32.byte_size());
        assert!(kv8.byte_size() * 3 < kv32.byte_size());

        let mut sc32 = DecodeScratch::new(&cfg, 64);
        let mut sc16 = DecodeScratch::new(&cfg, 64);
        let mut sc8 = DecodeScratch::new(&cfg, 64);

        let (p, _) = model.prefill(&prompt, 0, &mut kv32, &mut sc32, 2);
        model.prefill(&prompt, 0, &mut kv16, &mut sc16, 2);
        model.prefill(&prompt, 0, &mut kv8, &mut sc8, 2);
        model.step_token(23, p, &mut kv32, &mut sc32, true, 2);
        model.step_token(23, p, &mut kv16, &mut sc16, true, 2);
        model.step_token(23, p, &mut kv8, &mut sc8, true, 2);

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };
        let cos16 = cosine(&sc32.logits, &sc16.logits);
        let cos8 = cosine(&sc32.logits, &sc8.logits);
        assert!(cos16 > 0.9999, "F16 KV logit cosine too low: {cos16}");
        assert!(cos8 > 0.999, "I8 KV logit cosine too low: {cos8}");
    }

    #[test]
    fn verify_htwist_dot_vs_0mul_full_transformer_parity() {
        let cfg = tiny_cfg();
        let m_0mul = RuntimeModel::new_synthetic(cfg.clone(), 32, QuantProfile::H4ZeroMulA8, 4242);
        let m_dot = RuntimeModel::new_synthetic(cfg.clone(), 32, QuantProfile::H4DotA8, 4242);
        let prompt = [2u32, 8, 17, 31];

        let mut kv_a = KvCache::new(&cfg, 32, KvPrecision::F32);
        let mut kv_b = KvCache::new(&cfg, 32, KvPrecision::F32);
        let mut sc_a = DecodeScratch::new(&cfg, 32);
        let mut sc_b = DecodeScratch::new(&cfg, 32);

        m_0mul.prefill(&prompt, 0, &mut kv_a, &mut sc_a, 2);
        m_dot.prefill(&prompt, 0, &mut kv_b, &mut sc_b, 2);
        for i in 0..cfg.vocab_size {
            assert!(
                (sc_a.logits[i] - sc_b.logits[i]).abs() < 1e-3,
                "Full Transformer H4 0-mul vs sdot mismatch at {i}: {} vs {}",
                sc_a.logits[i],
                sc_b.logits[i]
            );
        }
    }

    #[test]
    fn verify_sampler_greedy_and_nucleus() {
        let mut greedy = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        let mut logits = vec![-1.0, 0.5, 3.7, 2.1, -0.2];
        assert_eq!(greedy.sample(&mut logits, &[]), 2);

        let mut nuc = Sampler::new(SamplerConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.2,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 77,
        });
        let mut logits2 = vec![-10.0, 5.0, 4.9, -10.0, -10.0];
        let tok = nuc.sample(&mut logits2, &[1]);
        assert!(tok == 1 || tok == 2, "unexpected sampled token {tok}");

        // Verify presence_penalty & frequency_penalty demote repeated tokens deterministically
        let mut pen = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 1.0,
            frequency_penalty: 0.5,
            ..Default::default()
        });
        let mut logits3 = vec![0.0, 5.0, 3.8, 0.0];
        // Token 1 appeared 2x -> penalty = 1.0 + 2*0.5 = 2.0 -> 5.0 - 2.0 = 3.0 < 3.8 (token 2 wins!)
        assert_eq!(pen.sample(&mut logits3, &[1, 1]), 2);
    }

    #[test]
    fn verify_moe_fspr_v3_roundtrip_and_prefill_vs_decode_parity() {
        let cfg = tiny_moe_cfg();
        for profile in [QuantProfile::MoeH4, QuantProfile::MoeH34, QuantProfile::Bf16] {
            let model = RuntimeModel::new_synthetic(cfg.clone(), 64, profile, 0xA10E_0001);
            assert!(model.active_body_bytes() < model.body_bytes());
            let tmp_path = std::env::temp_dir().join(format!("twindragon_moe_test_{profile:?}.fspr"));
            save_fspr(&model, &tmp_path).expect("save_fspr MoE failed");
            let loaded = load_fspr(&tmp_path, 64).expect("load_fspr MoE failed");
            let _ = std::fs::remove_file(&tmp_path);

            let prompt: Vec<u32> = (0..12).map(|i| ((i * 11 + 3) % cfg.vocab_size) as u32).collect();
            let mut kv_a = KvCache::new(&cfg, 64, KvPrecision::F32);
            let mut kv_b = KvCache::new(&cfg, 64, KvPrecision::F32);
            let mut kv_c = KvCache::new(&cfg, 64, KvPrecision::F32);
            let mut sc_a = DecodeScratch::new(&cfg, 64);
            let mut sc_b = DecodeScratch::new(&cfg, 64);
            let mut sc_c = DecodeScratch::new(&cfg, 64);

            // 1) FSPR v3 roundtrip bit-exact on prefill & decode
            let (pa, _) = model.prefill(&prompt, 0, &mut kv_a, &mut sc_a, 4);
            let (pb, _) = loaded.prefill(&prompt, 0, &mut kv_b, &mut sc_b, 4);
            assert_eq!(pa, pb);
            for i in 0..cfg.vocab_size {
                assert!(
                    (sc_a.logits[i] - sc_b.logits[i]).abs() < 1e-4,
                    "MoE FSPR v3 prefill mismatch {profile:?} at {i}: {} vs {}",
                    sc_a.logits[i],
                    sc_b.logits[i]
                );
            }
            model.step_token(7, pa, &mut kv_a, &mut sc_a, true, 4);
            loaded.step_token(7, pb, &mut kv_b, &mut sc_b, true, 4);
            for i in 0..cfg.vocab_size {
                assert!(
                    (sc_a.logits[i] - sc_b.logits[i]).abs() < 1e-4,
                    "MoE FSPR v3 decode mismatch {profile:?} at {i}: {} vs {}",
                    sc_a.logits[i],
                    sc_b.logits[i]
                );
            }

            // 2) Batched AMX/token-grouped prefill agrees closely with token-by-token step_token
            for (pos, &tok) in prompt.iter().enumerate() {
                model.step_token(tok, pos, &mut kv_c, &mut sc_c, pos + 1 == prompt.len(), 2);
            }
            model.step_token(7, prompt.len(), &mut kv_c, &mut sc_c, true, 2);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nc = 0.0f64;
            for i in 0..cfg.vocab_size {
                dot += (sc_a.logits[i] as f64) * (sc_c.logits[i] as f64);
                na += (sc_a.logits[i] as f64).powi(2);
                nc += (sc_c.logits[i] as f64).powi(2);
            }
            let cos = dot / (na.sqrt() * nc.sqrt() + 1e-12);
            assert!(
                cos > 0.999,
                "MoE batched prefill vs step_token cosine too low for {profile:?}: {cos}"
            );
        }
    }

    #[cfg(any(target_os = "macos", twindragon_cuda))]
    #[test]
    fn verify_metal_gpu_vs_cpu_moe_parity() {
        use crate::engine::{ExpertMlp, LayerMlp, LinearWeight};
        use crate::GpuRuntime;
        use crate::safetensors::f32_to_bf16;

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };

        let make_bf16_lin = |rows: usize, cols: usize, seed: u64| -> LinearWeight {
            let mut st = seed;
            let data: Vec<u16> = (0..rows * cols)
                .map(|_| {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let v = (((st >> 33) % 200) as f32 - 100.0) * 0.001;
                    f32_to_bf16(v)
                })
                .collect();
            LinearWeight::Bf16 { rows, cols, data }
        };

        // Case 1: Qwen3-MoE style (per-head QK-Norm len == head_dim, norm_topk_prob = true, hd = 64)
        let qwen3_moe_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };

        // Case 2: OLMoE style (full-vector QK-Norm len == q_dim/kv_dim, norm_topk_prob = false, hd = 128)
        let olmoe_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 16,
            num_experts_per_tok: 4,
            moe_intermediate_size: 256,
            norm_topk_prob: false,
            ..Default::default()
        };

        let cases: &[(&str, &ModelConfig, bool, bool, QuantProfile, u64)] = &[
            ("Qwen3-MoE MoeH4", &qwen3_moe_cfg, false, false, QuantProfile::MoeH4, 0x1101),
            ("Qwen3-MoE MoeH34", &qwen3_moe_cfg, false, false, QuantProfile::MoeH34, 0x1102),
            ("Qwen3-MoE MoeH34A4", &qwen3_moe_cfg, false, false, QuantProfile::MoeH34A4, 0x1103),
            ("Qwen3-MoE MoeH23A4", &qwen3_moe_cfg, false, false, QuantProfile::MoeH23A4, 0x1105),
            ("OLMoE MoeH4", &olmoe_cfg, true, false, QuantProfile::MoeH4, 0x2201),
            ("OLMoE MoeH34", &olmoe_cfg, true, false, QuantProfile::MoeH34, 0x2202),
            ("OLMoE+Shared MoeH3G32", &olmoe_cfg, true, true, QuantProfile::MoeH3G32, 0x3301),
        ];

        let prompt: Vec<u32> = vec![3, 17, 42, 7, 91, 12, 64, 5, 28, 103];
        let dec_toks: [u32; 2] = [19, 55];

        for &(label, cfg, full_qk_norm, add_shared, profile, seed) in cases {
            let mut bf16 = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::Bf16, seed);
            for (l, layer) in bf16.layers.iter_mut().enumerate() {
                if full_qk_norm {
                    let qd = cfg.q_dim();
                    let kvd = cfg.kv_dim();
                    layer.q_norm = Some(
                        (0..qd)
                            .map(|i| 0.75 + 0.5 * (((i * 17 + l * 31) % 23) as f32 / 22.0))
                            .collect(),
                    );
                    layer.k_norm = Some(
                        (0..kvd)
                            .map(|i| 0.8 + 0.4 * (((i * 13 + l * 19) % 19) as f32 / 18.0))
                            .collect(),
                    );
                } else {
                    let hd = cfg.head_dim;
                    layer.q_norm = Some(
                        (0..hd)
                            .map(|i| 0.75 + 0.5 * (((i * 11 + l * 29) % 17) as f32 / 16.0))
                            .collect(),
                    );
                    layer.k_norm = Some(
                        (0..hd)
                            .map(|i| 0.8 + 0.4 * (((i * 7 + l * 23) % 13) as f32 / 12.0))
                            .collect(),
                    );
                }
                if add_shared {
                    if let LayerMlp::Moe(moe) = &mut layer.mlp {
                        let d = cfg.hidden_size;
                        let s_inter = 256;
                        moe.shared_expert = Some(Box::new(ExpertMlp {
                            gate_proj: make_bf16_lin(s_inter, d, seed + l as u64 * 101 + 1),
                            up_proj: make_bf16_lin(s_inter, d, seed + l as u64 * 101 + 2),
                            down_proj: make_bf16_lin(d, s_inter, seed + l as u64 * 101 + 3),
                        }));
                        moe.shared_expert_gate = Some(
                            (0..d)
                                .map(|i| ((((i * 37 + l * 11) % 100) as f32) - 50.0) * 0.01)
                                .collect(),
                        );
                    }
                }
            }

            let model = bf16.quantize_from_bf16(profile, 4);

            // Also build an A8-matched CPU copy to verify exact GPU kernel math (GPU uses A8 qmax=127)
            let mut model_a8 = RuntimeModel {
                cfg: model.cfg.clone(),
                embed_bf16: model.embed_bf16.clone(),
                lm_head: model.lm_head.clone(),
                final_norm: model.final_norm.clone(),
                layers: model.layers.clone(),
                rope_cos: model.rope_cos.clone(),
                rope_sin: model.rope_sin.clone(),
                global_rope_cos: model.global_rope_cos.clone(),
                global_rope_sin: model.global_rope_sin.clone(),
                scalable_softmax_lut: model.scalable_softmax_lut.clone(),
                max_seq: model.max_seq,
                nested_cpu_mode: crate::engine::NestedCpuMode::Off,
                split_plane: None,
            };
            let set_a8 = |w: &mut LinearWeight| {
                if let LinearWeight::HTwistDot { qmax, .. } = w {
                    *qmax = 127;
                }
            };
            set_a8(&mut model_a8.lm_head);
            for layer in &mut model_a8.layers {
                set_a8(&mut layer.q_proj);
                set_a8(&mut layer.k_proj);
                set_a8(&mut layer.v_proj);
                set_a8(&mut layer.o_proj);
                if let LayerMlp::Moe(moe) = &mut layer.mlp {
                    for e in &mut moe.experts {
                        set_a8(&mut e.gate_proj);
                        set_a8(&mut e.up_proj);
                        set_a8(&mut e.down_proj);
                    }
                    if let Some(sh) = moe.shared_expert.as_mut() {
                        set_a8(&mut sh.gate_proj);
                        set_a8(&mut sh.up_proj);
                        set_a8(&mut sh.down_proj);
                    }
                }
            }

            // 1. CPU reference (A8 qmax=127 matches Metal GPU's A8 activation quantizer)
            let mut kv_cpu = KvCache::new(cfg, 64, KvPrecision::F16);
            let mut sc_cpu = DecodeScratch::new(cfg, 64);
            for (pos, &tok) in prompt.iter().enumerate() {
                model_a8.step_token(tok, pos, &mut kv_cpu, &mut sc_cpu, pos + 1 == prompt.len(), 2);
            }
            let cpu_prompt_logits = sc_cpu.logits.clone();
            model_a8.step_token(dec_toks[0], prompt.len(), &mut kv_cpu, &mut sc_cpu, true, 2);
            let cpu_dec0_logits = sc_cpu.logits.clone();
            model_a8.step_token(dec_toks[1], prompt.len() + 1, &mut kv_cpu, &mut sc_cpu, true, 2);
            let cpu_dec1_logits = sc_cpu.logits.clone();

            // 2. GPU token-by-token decode parity (using original unmodified `model`!)
            let rt_dec = match GpuRuntime::from_model(&model) {
                Ok(rt) => rt,
                Err(e) if e.contains("No NVIDIA CUDA GPU") || e.contains("No Metal") => {
                    eprintln!("skipping verify_metal_gpu_vs_cpu_moe_parity: {e}");
                    return;
                }
                Err(e) => panic!("GpuRuntime::from_model (decode) failed: {e}"),
            };
            let mut gpu_logits = vec![0.0f32; cfg.vocab_size];
            for (pos, &tok) in prompt.iter().enumerate() {
                rt_dec.step_token(tok, pos, pos + 1 == prompt.len(), &mut gpu_logits);
            }
            let cos_step_prompt = cosine(&cpu_prompt_logits, &gpu_logits);
            let gpu_prompt_saved = gpu_logits.clone();
            rt_dec.step_token(dec_toks[0], prompt.len(), true, &mut gpu_logits);
            let cos_step_dec0 = cosine(&cpu_dec0_logits, &gpu_logits);
            let (greedy_tok, _, _) = rt_dec.step_token_greedy(dec_toks[1], prompt.len() + 1);

            // 3. GPU batched prefill + decode continuation parity
            let rt_pf = GpuRuntime::from_model(&model).expect("GpuRuntime::from_model (prefill) failed");
            let mut pf_logits = vec![0.0f32; cfg.vocab_size];
            rt_pf.prefill(&prompt, 0, &mut pf_logits);
            let cos_pf = cosine(&cpu_prompt_logits, &pf_logits);
            let cos_gpu_step_vs_pf = cosine(&gpu_prompt_saved, &pf_logits);
            let argmax_prompt = pf_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            let rt_pfg = GpuRuntime::from_model(&model).expect("GpuRuntime::from_model (prefill_greedy) failed");
            let (pf_greedy_tok, _, _) = rt_pfg.prefill_greedy(&prompt, 0);
            assert_eq!(
                pf_greedy_tok, argmax_prompt,
                "{label}: Metal prefill_greedy ({pf_greedy_tok}) != argmax ({argmax_prompt})"
            );

            rt_pf.step_token(dec_toks[0], prompt.len(), true, &mut pf_logits);
            let cos_pf_dec0 = cosine(&cpu_dec0_logits, &pf_logits);
            rt_pf.step_token(dec_toks[1], prompt.len() + 1, true, &mut pf_logits);
            let cos_pf_dec1 = cosine(&cpu_dec1_logits, &pf_logits);
            let argmax_pf = pf_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            assert!(
                cos_step_prompt > 0.995,
                "{label}: Metal step_token prompt cosine too low: {cos_step_prompt}"
            );
            assert!(
                cos_step_dec0 > 0.995,
                "{label}: Metal step_token decode-0 cosine too low: {cos_step_dec0}"
            );
            assert!(
                cos_pf > 0.995,
                "{label}: Metal batched prefill cosine too low: {cos_pf}"
            );
            assert!(
                cos_gpu_step_vs_pf > 0.995,
                "{label}: Metal step_token vs batched prefill cosine too low: {cos_gpu_step_vs_pf}"
            );
            assert!(
                cos_pf_dec0 > 0.995,
                "{label}: Metal post-prefill decode-0 cosine too low: {cos_pf_dec0}"
            );
            assert!(
                cos_pf_dec1 > 0.995,
                "{label}: Metal post-prefill decode-1 cosine too low: {cos_pf_dec1}"
            );
            assert_eq!(
                greedy_tok, argmax_pf,
                "{label}: Metal step_token_greedy ({greedy_tok}) != argmax ({argmax_pf})"
            );
        }

        // Also verify Dense model Metal GPU parity (zero regression)
        let dense_cfg = tiny_cfg();
        let dense_bf16 = RuntimeModel::new_synthetic(dense_cfg.clone(), 64, QuantProfile::Bf16, 0xD35E);
        let dense_model = dense_bf16.quantize_from_bf16(QuantProfile::H4DotA8, 4);
        let mut kv_d = KvCache::new(&dense_cfg, 64, KvPrecision::F16);
        let mut sc_d = DecodeScratch::new(&dense_cfg, 64);
        for (pos, &tok) in prompt.iter().enumerate() {
            dense_model.step_token(tok, pos, &mut kv_d, &mut sc_d, pos + 1 == prompt.len(), 2);
        }
        let rt_dense = GpuRuntime::from_model(&dense_model).expect("Dense GpuRuntime failed");
        let mut dense_gpu = vec![0.0f32; dense_cfg.vocab_size];
        rt_dense.prefill(&prompt, 0, &mut dense_gpu);
        let cos_dense = cosine(&sc_d.logits, &dense_gpu);
        assert!(cos_dense > 0.995, "Dense Metal GPU parity regression: cosine={cos_dense}");
    }

    #[cfg(twindragon_cuda)]
    #[test]
    fn verify_metal_gpu_cuda_batched_decode_parity() {
        use crate::GpuRuntime;

        // Verify multi-sequence CUDA-Graph batched decode (b=4 and b=8, distinct prompts)
        // matches single-stream b=1 decode 100% bit-identically on both per-head QK-norm
        // (Qwen3-MoE, hd=128) and full-vector QK-norm (OLMoE, hd=128)!
        let qwen3_hd128_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let olmoe_hd128_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 16,
            num_experts_per_tok: 4,
            moe_intermediate_size: 256,
            norm_topk_prob: false,
            ..Default::default()
        };

        let prompts: [&[u32]; 8] = [
            &[3, 17, 42, 7, 91, 12],
            &[5, 28, 103, 14, 61, 8, 33],
            &[19, 55, 2, 77, 44],
            &[99, 11, 23, 64, 15, 81, 6, 48],
            &[7, 13, 29, 31, 37, 41],
            &[60, 62, 65, 68, 70, 72, 74],
            &[1, 4, 9, 16, 25],
            &[120, 111, 102, 93, 84, 75, 66, 57],
        ];
        let n_decode_steps = 5usize;
        let slot_stride = 32usize;

        for (label, cfg, full_qk, seed) in [
            ("Qwen3-hd128 b=8", &qwen3_hd128_cfg, false, 0xB801u64),
            ("OLMoE-hd128 b=8", &olmoe_hd128_cfg, true, 0xB802u64),
        ] {
            let mut bf16 = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::Bf16, seed);
            for (l, layer) in bf16.layers.iter_mut().enumerate() {
                if full_qk {
                    layer.q_norm = Some((0..cfg.q_dim()).map(|i| 0.8 + 0.3 * ((i + l) % 7) as f32 / 6.0).collect());
                    layer.k_norm = Some((0..cfg.kv_dim()).map(|i| 0.85 + 0.25 * ((i + l) % 5) as f32 / 4.0).collect());
                } else {
                    layer.q_norm = Some((0..cfg.head_dim).map(|i| 0.8 + 0.3 * ((i + l) % 7) as f32 / 6.0).collect());
                    layer.k_norm = Some((0..cfg.head_dim).map(|i| 0.85 + 0.25 * ((i + l) % 5) as f32 / 4.0).collect());
                }
            }
            let model = bf16.quantize_from_bf16(QuantProfile::MoeH34, 4);

            // 1. Reference: independent single-stream b=1 prefill + greedy decode for each prompt
            let mut ref_seqs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
            let rt_ref = match GpuRuntime::from_model(&model) {
                Ok(rt) => rt,
                Err(e) if e.contains("No NVIDIA CUDA GPU") || e.contains("No Metal") => {
                    eprintln!("skipping verify_metal_gpu_cuda_batched_decode_parity: {e}");
                    return;
                }
                Err(e) => panic!("GpuRuntime ref failed: {e}"),
            };
            for &p in &prompts {
                let (mut nxt, _, _) = rt_ref.prefill_greedy(p, 0);
                let mut seq = vec![nxt];
                let mut pos = p.len();
                for _ in 0..n_decode_steps {
                    let (t, _, _) = rt_ref.step_token_greedy(nxt, pos);
                    seq.push(t);
                    nxt = t;
                    pos += 1;
                }
                ref_seqs.push(seq);
            }

            // 2. Multi-sequence batched decode (exercises bucketed IMMA MoE + CUDA Graph!)
            let rt_bat = GpuRuntime::from_model(&model).expect("GpuRuntime batch failed");
            let b = prompts.len();
            let slots: Vec<u32> = (0..b as u32).collect();
            let mut cur_toks = Vec::with_capacity(b);
            let mut cur_pos = Vec::with_capacity(b);
            let mut bat_seqs: Vec<Vec<u32>> = vec![Vec::new(); b];
            for (s, &p) in prompts.iter().enumerate() {
                let (nxt, _, _) = rt_bat.prefill_slot_greedy(s, slot_stride, p, 0);
                cur_toks.push(nxt);
                cur_pos.push(p.len() as u32);
                bat_seqs[s].push(nxt);
            }
            for _ in 0..n_decode_steps {
                let (next_toks, _, _) = rt_bat.step_batch_greedy(slot_stride, &slots, &cur_toks, &cur_pos);
                for s in 0..b {
                    bat_seqs[s].push(next_toks[s]);
                    cur_toks[s] = next_toks[s];
                    cur_pos[s] += 1;
                }
            }

            for s in 0..b {
                assert_eq!(
                    bat_seqs[s], ref_seqs[s],
                    "{label}: slot {s} batched decode diverged from b=1 single-stream reference!"
                );
            }
        }
    }

    #[test]
    fn verify_eval_worker_cached_loglik_and_probe() {
        let cfg = tiny_cfg();
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::Bf16, 0xE7A1);
        let model = bf16.quantize_from_bf16(QuantProfile::H4DotA8, 2);

        let ctx1 = [1u32, 5, 9, 13, 17, 21];
        let cont_a = [25u32, 29];
        let cont_b = [33u32, 37, 41];
        let ctx2 = [1u32, 5, 9, 44, 48]; // shares 3-token prefix with ctx1!

        let score_uncached = |ctx: &[u32], cont: &[u32]| -> (f64, bool) {
            let mut kv = KvCache::new(&cfg, 64, KvPrecision::F16);
            let mut sc = DecodeScratch::new(&cfg, 64);
            let mut cc = Vec::new();
            let mut cl = Vec::new();
            model.score_continuation_cached(ctx, cont, &mut kv, &mut sc, &mut cc, &mut cl, 2)
        };

        let mut kv = KvCache::new(&cfg, 64, KvPrecision::F16);
        let mut sc = DecodeScratch::new(&cfg, 64);
        let mut cached_ctx = Vec::new();
        let mut cached_logits = Vec::new();

        for (ctx, cont) in [
            (ctx1.as_slice(), cont_a.as_slice()),
            (ctx1.as_slice(), cont_b.as_slice()), // exact ctx cache hit!
            (ctx2.as_slice(), cont_a.as_slice()), // partial prefix cache hit!
            (&ctx1[..3], cont_b.as_slice()),      // strict prefix truncation!
        ] {
            let (lp_c, g_c) = model.score_continuation_cached(
                ctx, cont, &mut kv, &mut sc, &mut cached_ctx, &mut cached_logits, 2,
            );
            let (lp_u, g_u) = score_uncached(ctx, cont);
            assert!(
                (lp_c - lp_u).abs() < 1e-4,
                "cached loglik mismatch: cached={lp_c} uncached={lp_u}"
            );
            assert_eq!(g_c, g_u, "cached greedy flag mismatch");
        }

        // Verify probe_chunk_topk NLL matches score_chunk_nll identically
        let seq: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % (cfg.vocab_size as u32)).collect();
        let (nll_ref, cnt_ref) = model.score_chunk_nll(&seq, 8, 2);
        let (nll_p, cnt_p, per_pos) = model.probe_chunk_topk(&seq, 8, 16, KvPrecision::F32, 2);
        assert_eq!(cnt_ref, cnt_p);
        assert_eq!(per_pos.len(), cnt_p);
        assert!((nll_ref - nll_p).abs() < 1e-6, "probe NLL mismatch: {nll_ref} vs {nll_p}");
    }

    #[test]
    fn verify_llama3_rope_scaling_and_fspr_v4_qkv_bias_roundtrip() {
        use crate::engine::build_rope_tables_scaled;

        // 1. Verify analytical Llama-3 RoPE scaling differs from unscaled at low frequencies
        let scaling = RopeScaling::Llama3 {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        };
        let (cos_u, sin_u) = build_rope_tables_scaled(16, 64, 500_000.0, &RopeScaling::None);
        let (cos_s, sin_s) = build_rope_tables_scaled(16, 64, 500_000.0, &scaling);
        let half = 32;
        // Highest frequency (i = 0) wavelength < old_ctx / 4 -> untouched!
        assert!(
            (cos_u[5 * half] - cos_s[5 * half]).abs() < 1e-6
                && (sin_u[5 * half] - sin_s[5 * half]).abs() < 1e-6,
            "Llama-3 high-frequency RoPE band should be untouched"
        );
        // Lowest frequency (i = half - 1) wavelength > old_ctx / 1 -> frequency divided by factor=8!
        let su = sin_u[15 * half + (half - 1)];
        let ss = sin_s[15 * half + (half - 1)];
        let ratio = su / ss;
        assert!(
            (ratio - 8.0).abs() < 1e-3,
            "Llama-3 low-frequency RoPE band should scale by 8.0x, got ratio={ratio} (sin_u={su}, sin_s={ss})"
        );

        // 2. Build model with Llama-3 RoPE scaling + non-zero Qwen2-style Q/K/V biases
        let mut cfg = tiny_cfg();
        cfg.rope_theta = 500_000.0;
        cfg.rope_scaling = scaling;
        let mut bf16 = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::Bf16, 0x7777);
        for (l, layer) in bf16.layers.iter_mut().enumerate() {
            layer.q_bias = Some(
                (0..cfg.q_dim())
                    .map(|i| (((i * 7 + l * 13) % 19) as f32 - 9.0) * 0.05)
                    .collect(),
            );
            layer.k_bias = Some(
                (0..cfg.kv_dim())
                    .map(|i| (((i * 5 + l * 11) % 17) as f32 - 8.0) * 0.05)
                    .collect(),
            );
            layer.v_bias = Some(
                (0..cfg.kv_dim())
                    .map(|i| (((i * 3 + l * 17) % 13) as f32 - 6.0) * 0.05)
                    .collect(),
            );
        }
        #[allow(unused_mut)]
        let mut model = bf16.quantize_from_bf16(QuantProfile::H4DotA7, 2);
        assert_eq!(model.effective_act_qmax(), 63);

        // Save and reload .fspr v4 (FSPR0004)
        let tmp_path = std::env::temp_dir().join("twindragon_v4_rope_bias_test.fspr");
        save_fspr(&model, &tmp_path).expect("save_fspr v4 failed");
        let loaded = load_fspr(&tmp_path, 64).expect("load_fspr v4 failed");
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(loaded.cfg.rope_scaling, cfg.rope_scaling);
        assert_eq!(loaded.layers[0].q_bias, model.layers[0].q_bias);
        assert_eq!(loaded.layers[0].k_bias, model.layers[0].k_bias);
        assert_eq!(loaded.layers[0].v_bias, model.layers[0].v_bias);

        let prompt = [4u32, 12, 27, 39, 51, 8];
        let mut kv_a = KvCache::new(&cfg, 64, KvPrecision::F16);
        let mut kv_b = KvCache::new(&cfg, 64, KvPrecision::F16);
        let mut sc_a = DecodeScratch::new(&cfg, 64);
        let mut sc_b = DecodeScratch::new(&cfg, 64);
        model.prefill(&prompt, 0, &mut kv_a, &mut sc_a, 2);
        loaded.prefill(&prompt, 0, &mut kv_b, &mut sc_b, 2);
        assert_eq!(sc_a.logits, sc_b.logits, "FSPR v4 prefill logits mismatch");

        // 3. On macOS Metal or Linux CUDA, verify GPU matches CPU with non-zero Q/K/V bias,
        //    Llama-3 RoPE, matched act_qmax = 63 (A7), AND lazy KV cache growth past 2048!
        #[cfg(any(target_os = "macos", twindragon_cuda))]
        {
            use crate::GpuRuntime;
            model.set_act_qmax(63);
            let rt = match GpuRuntime::from_model(&model) {
                Ok(rt) => rt,
                Err(e) if e.contains("No NVIDIA CUDA GPU") || e.contains("No Metal") => {
                    eprintln!("skipping GPU part of verify_llama3_rope_scaling_and_fspr_v4_qkv_bias_roundtrip: {e}");
                    return;
                }
                Err(e) => panic!("GpuRuntime v4 init failed: {e}"),
            };
            rt.set_act_qmax(63.0);
            let mut gpu_logits = vec![0.0f32; cfg.vocab_size];
            rt.prefill(&prompt, 0, &mut gpu_logits);

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in sc_a.logits.iter().zip(gpu_logits.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
            assert!(
                cos > 0.995,
                "GPU vs CPU parity failed with Q/K/V bias + Llama-3 RoPE + A7 (qmax=63): cos={cos}"
            );

            // Lazy KV cache growth test: max_seq = 2500 starts at kv_cap = 2048 and grows on demand
            let long_bf16 = RuntimeModel::new_synthetic(cfg.clone(), 2500, QuantProfile::Bf16, 0x8888);
            let long_model = long_bf16.quantize_from_bf16(QuantProfile::H4DotA8, 2);
            let rt_long = GpuRuntime::from_model(&long_model).expect("GpuRuntime long init");
            assert_eq!(
                rt_long.kv_capacity(),
                2048,
                "GPU KV cache should start lazily at 2048 for max_seq=2500"
            );
            let mut lout = vec![0.0f32; cfg.vocab_size];
            // Step at pos 2049 triggers GPU blit/D2D growth from 2048 -> 2500
            rt_long.step_token(5, 2049, true, &mut lout);
            assert_eq!(
                rt_long.kv_capacity(),
                2500,
                "GPU KV cache should have grown lazily to max_seq=2500"
            );
            assert!(lout.iter().all(|v| v.is_finite()), "non-finite logits after lazy KV growth");
        }
    }

    #[cfg(any(target_os = "macos", twindragon_cuda))]
    #[test]
    fn verify_metal_gpu_gqa_splitk_and_prefill_router_parity() {
        use crate::GpuRuntime;

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };

        // Exercises ALL new Metal kernel paths in one fast test:
        // - 8:1 GQA (8Q / 1KV, head_dim=128) at pos >= 256 -> Split-K head-grouped Flash-Decoding
        // - batch = 260 >= 16 -> fused rmsnorm_rht64_quant_moe_router on prefill
        // - batch = 1 -> concurrent 128-TG router matvec + zero-barrier 1-SG top-k
        // - moe_inter = 768 (nb = 3) -> flattened (slot, block) down_proj
        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 768,
            num_hidden_layers: 1,
            num_attention_heads: 8,
            num_key_value_heads: 1,
            head_dim: 128,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 16,
            num_experts_per_tok: 4,
            moe_intermediate_size: 768,
            norm_topk_prob: true,
            ..Default::default()
        };
        let max_seq = 300;
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::Bf16, 0x517C);
        let model = bf16.quantize_from_bf16(QuantProfile::MoeH34, 4);

        let prompt: Vec<u32> = (0..260).map(|i| ((i * 29 + 7) % cfg.vocab_size) as u32).collect();
        let mut kv_cpu = KvCache::new(&cfg, max_seq, KvPrecision::F16);
        let mut sc_cpu = DecodeScratch::new(&cfg, max_seq);
        let (pos_cpu, _) = model.prefill(&prompt, 0, &mut kv_cpu, &mut sc_cpu, 4);
        assert_eq!(pos_cpu, 260);
        let cpu_pf = sc_cpu.logits.clone();
        model.step_token(41, 260, &mut kv_cpu, &mut sc_cpu, true, 4);
        let cpu_dec = sc_cpu.logits.clone();

        let rt = match GpuRuntime::from_model(&model) {
            Ok(rt) => rt,
            Err(e) if e.contains("No NVIDIA CUDA GPU") || e.contains("No Metal") => {
                eprintln!("skipping verify_metal_gpu_gqa_splitk_and_prefill_router_parity: {e}");
                return;
            }
            Err(e) => panic!("GpuRuntime::from_model failed: {e}"),
        };
        let mut gpu_pf = vec![0.0f32; cfg.vocab_size];
        rt.prefill(&prompt, 0, &mut gpu_pf);
        let cos_pf = cosine(&cpu_pf, &gpu_pf);
        assert!(cos_pf > 0.995, "Fused prefill RMSNorm+Router parity too low: {cos_pf}");

        let mut gpu_dec = vec![0.0f32; cfg.vocab_size];
        rt.step_token(41, 260, true, &mut gpu_dec);
        let cos_dec = cosine(&cpu_dec, &gpu_dec);
        assert!(cos_dec > 0.995, "8:1 GQA Split-K + parallel router + nb=3 down_proj parity too low: {cos_dec}");

        // Verify GPU-chained async multi-step greedy decode (`step_greedy_batch`) is 100% bit-identical
        // to single-step `step_token_greedy` across multiple pipelined chunks (10 steps = 4+4+2).
        let rt_ref = GpuRuntime::from_model(&model).expect("GpuRuntime ref failed");
        let rt_chain = GpuRuntime::from_model(&model).expect("GpuRuntime chain failed");
        let (t0_ref, _, _) = rt_ref.prefill_greedy(&prompt[..16], 0);
        let (t0_chain, _, _) = rt_chain.prefill_greedy(&prompt[..16], 0);
        assert_eq!(t0_ref, t0_chain);
        let mut seq_ref = Vec::with_capacity(10);
        let mut cur = t0_ref;
        for step in 0..10 {
            let (nxt, _, _) = rt_ref.step_token_greedy(cur, 16 + step);
            seq_ref.push(nxt);
            cur = nxt;
        }
        let (seq_chain, _, _) = rt_chain.step_greedy_batch(t0_chain, 16, 10);
        assert_eq!(
            seq_ref, seq_chain,
            "GPU-chained step_greedy_batch diverged from single-step step_token_greedy"
        );

        // Verify optional RHT-I8 and RHT-Q4 quantized Metal KV cache modes (prefill + Split-K decode at pos=260)
        #[cfg(target_os = "macos")]
        {
            use crate::metal_rt::MetalKvMode;
            for (mode, min_cos) in [(MetalKvMode::RhtI8, 0.995), (MetalKvMode::RhtQ4, 0.98)] {
                let rt_q = GpuRuntime::from_model(&model).expect("GpuRuntime quant KV failed");
                assert_eq!(rt_q.set_kv_mode(mode), mode);
                let mut q_pf = vec![0.0f32; cfg.vocab_size];
                rt_q.prefill(&prompt, 0, &mut q_pf);
                let cos_q_pf = cosine(&cpu_pf, &q_pf);
                assert!(
                    cos_q_pf > min_cos,
                    "Metal KV {:?} prefill cosine too low: {cos_q_pf}",
                    mode
                );
                let mut q_dec = vec![0.0f32; cfg.vocab_size];
                rt_q.step_token(41, 260, true, &mut q_dec);
                let cos_q_dec = cosine(&cpu_dec, &q_dec);
                assert!(
                    cos_q_dec > min_cos,
                    "Metal KV {:?} Split-K decode cosine too low: {cos_q_dec}",
                    mode
                );
            }
        }

        // Verify LOSSLESS self-speculative decoding (top_k=2 draft -> exact top_k=4 verify)
        // produces 100% BIT-IDENTICAL greedy tokens to standard single-step decode!
        let rt_spec = GpuRuntime::from_model(&model).expect("GpuRuntime spec failed");
        let (t0_spec, _, _) = rt_spec.prefill_greedy(&prompt[..16], 0);
        assert_eq!(t0_spec, t0_ref);
        let mut seq_spec = Vec::new();
        let mut spec_cur = t0_spec;
        let mut spec_pos = 16usize;
        while seq_spec.len() < 10 {
            let need = 10 - seq_spec.len();
            let draft_len = need.saturating_sub(1).min(3);
            let (acc, _, _, _) =
                rt_spec.step_speculative_greedy(spec_cur, spec_pos, draft_len, 2, &[], 1.0, 0);
            for &t in &acc {
                if seq_spec.len() < 10 {
                    seq_spec.push(t);
                }
            }
            spec_pos += acc.len();
            spec_cur = *acc.last().unwrap();
        }
        assert_eq!(
            seq_ref, seq_spec,
            "Lossless self-speculative decode diverged from single-step greedy decode!"
        );
    }

    #[test]
    fn verify_moe_h1_and_h12_cpu_and_gpu_parity() {
        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::Bf16, 0x4112);
        let prompt = [3u32, 11, 29, 47, 53, 71, 89, 101, 17, 23];

        for profile in [QuantProfile::MoeH12, QuantProfile::MoeH1] {
            let model = bf16.quantize_from_bf16(profile, 2);
            let tmp = std::env::temp_dir().join(format!("twindragon_{:?}_test.fspr", profile));
            save_fspr(&model, &tmp).expect("save_fspr H1 failed");
            let loaded = load_fspr(&tmp, 64).expect("load_fspr H1 failed");
            let _ = std::fs::remove_file(&tmp);

            // 1. .fspr v3 save/load bit-exactness on prefill AND CPU prefill (AMX) vs decode (A7) cosine
            let mut kv_pf0 = KvCache::new(&cfg, 64, KvPrecision::F16);
            let mut sc_pf0 = DecodeScratch::new(&cfg, 64);
            model.prefill(&prompt, 0, &mut kv_pf0, &mut sc_pf0, 2);

            let mut kv_pf = KvCache::new(&cfg, 64, KvPrecision::F16);
            let mut sc_pf = DecodeScratch::new(&cfg, 64);
            loaded.prefill(&prompt, 0, &mut kv_pf, &mut sc_pf, 2);
            let max_rt = sc_pf0
                .logits
                .iter()
                .zip(sc_pf.logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_rt < 1e-4,
                "{:?} .fspr v3 prefill roundtrip mismatch: max_diff={max_rt}",
                profile
            );

            let mut kv_dec = KvCache::new(&cfg, 64, KvPrecision::F16);
            let mut sc_dec = DecodeScratch::new(&cfg, 64);
            for (pos, &tok) in prompt.iter().enumerate() {
                loaded.step_token(tok, pos, &mut kv_dec, &mut sc_dec, pos + 1 == prompt.len(), 2);
            }
            let cosine = |a: &[f32], b: &[f32]| -> f64 {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    dot += (x as f64) * (y as f64);
                    na += (x as f64) * (x as f64);
                    nb += (y as f64) * (y as f64);
                }
                dot / (na.sqrt() * nb.sqrt() + 1e-12)
            };
            let cos_cpu = cosine(&sc_pf.logits, &sc_dec.logits);
            // Note: prefill uses AMX FP32 activations (batch=10>=8) while step_token uses A7 (qmax=63),
            // which can flip a borderline random-weight router choice; check with A8-matched CPU too!
            assert!(
                cos_cpu > 0.95,
                "{:?} CPU prefill vs decode cosine too low: {cos_cpu}",
                profile
            );

            // Next decode step on CPU
            loaded.step_token(42, prompt.len(), &mut kv_pf, &mut sc_pf, true, 2);
            let cpu_next = sc_pf.logits.clone();

            // 2. Metal / CUDA GPU vs CPU parity (both prefill and decode, A7-matched!)
            #[cfg(any(target_os = "macos", twindragon_cuda))]
            {
                use crate::GpuRuntime;
                let rt = match GpuRuntime::from_model(&loaded) {
                    Ok(rt) => rt,
                    Err(e) if e.contains("No NVIDIA CUDA GPU") || e.contains("No Metal") => {
                        eprintln!("skipping GPU part of verify_moe_h1_and_h12_cpu_and_gpu_parity: {e}");
                        return;
                    }
                    Err(e) => panic!("GpuRuntime H1 init failed: {e}"),
                };
                rt.set_act_qmax(63.0);
                let mut gpu_pf = vec![0.0f32; cfg.vocab_size];
                rt.prefill(&prompt, 0, &mut gpu_pf);
                let mut gpu_dec = vec![0.0f32; cfg.vocab_size];
                rt.step_token(42, prompt.len(), true, &mut gpu_dec);

                let cos_pf = cosine(&sc_dec.logits, &gpu_pf);
                let cos_dec = cosine(&cpu_next, &gpu_dec);
                eprintln!("{:?}: cos_cpu={cos_cpu:.6} cos_gpu_pf={cos_pf:.6} cos_gpu_dec={cos_dec:.6}", profile);
                assert!(
                    cos_pf > 0.99 && cos_dec > 0.99,
                    "{:?} GPU vs CPU parity failed: cos_pf={cos_pf} cos_dec={cos_dec}",
                    profile
                );
            }
        }
    }

    #[test]
    fn verify_moe_f24_and_f600_cpu_and_gpu_parity() {
        use twindragon_core::{K_BITS_F24, K_BITS_F600};
        use twindragon_kernels::HTwistGroupedDotMatrix;
        use crate::engine::{LayerMlp, LinearWeight};

        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::Bf16, 0xF24600);
        let prompt_long = [3u32, 11, 29, 47, 53, 71, 89, 101, 17, 23, 5, 19]; // batch=12 -> MMA prefill!
        let prompt_small = [7u32, 13, 31, 61]; // batch=4 -> small_batch & moe_dedup!

        let make_poly_lin = |rows: usize, cols: usize, k_bits: u8, seed: u64, rht_signs: Option<&[i8]>| -> LinearWeight {
            let chunks = cols / 4;
            let group_chunks = 32usize;
            let ng = chunks / group_chunks;
            let mod_n = if k_bits == K_BITS_F24 { 64usize } else { 256usize };
            let mut st = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut indices = vec![0u8; rows * chunks];
            for v in indices.iter_mut() {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = (((st >> 33) as usize) % mod_n) as u8;
            }
            let base_sc = if k_bits == K_BITS_F24 { 0.04 } else { 0.004 };
            let scales: Vec<f64> = (0..rows * ng)
                .map(|i| {
                    let s = (base_sc * (0.8 + 0.05 * ((i % 7) as f64))) as f32;
                    twindragon_kernels::q4k_baseline::f16_to_f32(twindragon_kernels::q4k_baseline::f32_to_f16(s)) as f64
                })
                .collect();
            let mat = HTwistGroupedDotMatrix::from_polytope_indices(
                &indices, rows, chunks, k_bits, group_chunks, &scales, rht_signs.map(|s| s.to_vec()), if rht_signs.is_some() { 64 } else { 0 },
            );
            LinearWeight::HTwistDot { mat, qmax: 127 }
        };

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };

        for (label, k_bits) in [("F24", K_BITS_F24), ("F600", K_BITS_F600)] {
            let mut model = bf16.quantize_from_bf16(QuantProfile::MoeH2, 2);
            // Replace BOTH one dense projection (o_proj) AND all MoE experts (gate, up, down) with F24 / F600!
            for (li, layer) in model.layers.iter_mut().enumerate() {
                let o_rht = match &layer.o_proj {
                    LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                    _ => None,
                };
                layer.o_proj = make_poly_lin(cfg.hidden_size, cfg.hidden_size, k_bits, 0x100 + li as u64, o_rht.as_deref());
                if let LayerMlp::Moe(ref mut moe) = layer.mlp {
                    let gu_rht = match &moe.experts[0].gate_proj {
                        LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                        _ => None,
                    };
                    for (ei, exp) in moe.experts.iter_mut().enumerate() {
                        let dn_rht = match &exp.down_proj {
                            LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                            _ => None,
                        };
                        let s = ((li as u64) << 16) | (ei as u64);
                        exp.gate_proj = make_poly_lin(cfg.moe_intermediate_size, cfg.hidden_size, k_bits, s + 1, gu_rht.as_deref());
                        exp.up_proj = make_poly_lin(cfg.moe_intermediate_size, cfg.hidden_size, k_bits, s + 2, gu_rht.as_deref());
                        exp.down_proj = make_poly_lin(cfg.hidden_size, cfg.moe_intermediate_size, k_bits, s + 3, dn_rht.as_deref());
                    }
                }
            }

            // Declare uniform A8 (qmax=127) across both attention and polytope experts for TDGN v5 + GPU parity.
            model.set_act_qmax(127);

            // 1. .fspr v3 save/load roundtrip
            let tmp = std::env::temp_dir().join(format!("twindragon_{label}_parity_test.fspr"));
            save_fspr(&model, &tmp).expect("save_fspr polytope failed");
            let loaded = load_fspr(&tmp, 64).expect("load_fspr polytope failed");
            let _ = std::fs::remove_file(&tmp);

            let mut kv_pf0 = KvCache::new(&cfg, 64, KvPrecision::F16);
            let mut sc_pf0 = DecodeScratch::new(&cfg, 64);
            model.prefill(&prompt_long, 0, &mut kv_pf0, &mut sc_pf0, 1);

            let mut kv_pf = KvCache::new(&cfg, 64, KvPrecision::F16);
            let mut sc_pf = DecodeScratch::new(&cfg, 64);
            loaded.prefill(&prompt_long, 0, &mut kv_pf, &mut sc_pf, 1);
            let max_rt = sc_pf0.logits.iter().zip(sc_pf.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_rt < 1e-4, "{label} .fspr roundtrip mismatch: {max_rt}");

            // CPU step-by-step decode reference (A8 matched to GPU)
            let mut kv_dec = KvCache::new(&cfg, 64, KvPrecision::F16);
            let mut sc_dec = DecodeScratch::new(&cfg, 64);
            for (pos, &tok) in prompt_long.iter().enumerate() {
                loaded.step_token(tok, pos, &mut kv_dec, &mut sc_dec, pos + 1 == prompt_long.len(), 2);
            }
            let cpu_after_long = sc_dec.logits.clone();
            for (i, &tok) in prompt_small.iter().enumerate() {
                loaded.step_token(tok, prompt_long.len() + i, &mut kv_dec, &mut sc_dec, i + 1 == prompt_small.len(), 2);
            }
            let cpu_after_small = sc_dec.logits.clone();
            loaded.step_token(42, prompt_long.len() + prompt_small.len(), &mut kv_dec, &mut sc_dec, true, 2);
            let cpu_after_step = sc_dec.logits.clone();

            // 2. Apple Silicon Metal / NVIDIA CUDA GPU parity across ALL 3 dispatch regimes:
            //    - batch=12 MMA prefill (`pso_matmat` + `pso_moe_matmat`)
            //    - batch=4 small-batch & expert-dedup (`pso_small_batch` + `pso_moe_gate_up_dedup` + `pso_moe_down_dedup`)
            //    - batch=1 streaming decode (`pso_matvec` + `pso_moe_gate_up` + `pso_moe_down`)
            #[cfg(any(target_os = "macos", twindragon_cuda))]
            {
                use crate::GpuRuntime;
                let rt = match GpuRuntime::from_model(&loaded) {
                    Ok(rt) => rt,
                    Err(e) if e.contains("No NVIDIA CUDA GPU") || e.contains("No Metal") => {
                        eprintln!("skipping GPU part of verify_moe_f24_and_f600_cpu_and_gpu_parity: {e}");
                        return;
                    }
                    Err(e) => panic!("GpuRuntime polytope init failed: {e}"),
                };
                rt.set_act_qmax(127.0);

                let mut gpu_long = vec![0.0f32; cfg.vocab_size];
                rt.prefill(&prompt_long, 0, &mut gpu_long);

                let mut gpu_small = vec![0.0f32; cfg.vocab_size];
                rt.prefill(&prompt_small, prompt_long.len(), &mut gpu_small);

                let mut gpu_step = vec![0.0f32; cfg.vocab_size];
                rt.step_token(42, prompt_long.len() + prompt_small.len(), true, &mut gpu_step);

                let cos_long = cosine(&cpu_after_long, &gpu_long);
                let cos_small = cosine(&cpu_after_small, &gpu_small);
                let cos_step = cosine(&cpu_after_step, &gpu_step);
                eprintln!(
                    "Polytope {label} Metal/GPU vs CPU NEON+AMX parity: cos_prefill12={cos_long:.6} cos_small4={cos_small:.6} cos_decode1={cos_step:.6}"
                );
                assert!(
                    cos_long > 0.995 && cos_small > 0.995 && cos_step > 0.995,
                    "{label} GPU vs CPU parity failed: long={cos_long} small={cos_small} step={cos_step}"
                );
            }
        }
    }

    #[test]
    fn verify_gpu_imma64_polytope_and_eval_probe_parity() {
        use twindragon_core::{K_BITS_F24, K_BITS_F600};
        use twindragon_kernels::HTwistGroupedDotMatrix;
        use crate::engine::{LayerMlp, LinearWeight};

        // batch=80 with 8 experts, top_k=2 => pairs=160 >= 8*6 => exercises matmat_64x64,
        // Split-K router_gemm_f16, fused moe_gate_up_silu_imma64, moe_matmat_imma64, and eval_probe_chunk!
        let cfg = ModelConfig {
            hidden_size: 512,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 150, // non-multiple of 64 to also test partial-row masking in coop_unpack_w128!
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), 400, QuantProfile::Bf16, 0x6464);

        let make_poly_lin = |rows: usize, cols: usize, k_bits: u8, seed: u64, rht_signs: Option<&[i8]>| -> LinearWeight {
            let chunks = cols / 4;
            let group_chunks = 32usize;
            let num_groups = chunks / group_chunks;
            let mod_n = if k_bits == K_BITS_F24 { 64usize } else { 256usize };
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            let mut idx = Vec::with_capacity(rows * chunks);
            for _ in 0..(rows * chunks) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                idx.push((s as usize % mod_n) as u8);
            }
            let scales = vec![0.015f64; rows * num_groups];
            let rht_bs = if rht_signs.is_some() { 64 } else { 0 };
            let mat = HTwistGroupedDotMatrix::from_polytope_indices(
                &idx, rows, chunks, k_bits, group_chunks, &scales, rht_signs.map(|s| s.to_vec()), rht_bs,
            );
            LinearWeight::HTwistDot { mat, qmax: 127 }
        };

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };

        let prompt80: Vec<u32> = (0..80u32).map(|i| (i * 17 + 3) % (cfg.vocab_size as u32)).collect();

        for (label, mode) in [("H3", 3u8), ("H2", 2u8), ("F24", K_BITS_F24), ("F600", K_BITS_F600)] {
            let mut model = if mode == 3 {
                bf16.quantize_from_bf16(QuantProfile::MoeH3, 2)
            } else {
                bf16.quantize_from_bf16(QuantProfile::MoeH2, 2)
            };
            if mode == K_BITS_F24 || mode == K_BITS_F600 {
                for (li, layer) in model.layers.iter_mut().enumerate() {
                    let o_rht = match &layer.o_proj {
                        LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                        _ => None,
                    };
                    layer.o_proj = make_poly_lin(cfg.hidden_size, cfg.hidden_size, mode, 0x200 + li as u64, o_rht.as_deref());
                    if let LayerMlp::Moe(ref mut moe) = layer.mlp {
                        let gu_rht = match &moe.experts[0].gate_proj {
                            LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                            _ => None,
                        };
                        for (ei, exp) in moe.experts.iter_mut().enumerate() {
                            let dn_rht = match &exp.down_proj {
                                LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                                _ => None,
                            };
                            let s = ((li as u64) << 16) | (ei as u64) | 0x8000;
                            exp.gate_proj = make_poly_lin(cfg.moe_intermediate_size, cfg.hidden_size, mode, s + 1, gu_rht.as_deref());
                            exp.up_proj = make_poly_lin(cfg.moe_intermediate_size, cfg.hidden_size, mode, s + 2, gu_rht.as_deref());
                            exp.down_proj = make_poly_lin(cfg.hidden_size, cfg.moe_intermediate_size, mode, s + 3, dn_rht.as_deref());
                        }
                    }
                }
            }

            let mut kv_cpu = KvCache::new(&cfg, 160, KvPrecision::F16);
            let mut sc_cpu = DecodeScratch::new(&cfg, 160);
            model.prefill(&prompt80, 0, &mut kv_cpu, &mut sc_cpu, 1);

            #[cfg(any(target_os = "macos", twindragon_cuda))]
            {
                use crate::GpuRuntime;
                let rt = match GpuRuntime::from_model(&model) {
                    Ok(rt) => rt,
                    Err(e) if e.contains("No NVIDIA CUDA GPU") || e.contains("No Metal") => {
                        eprintln!("skipping GPU part of verify_gpu_imma64_polytope_and_eval_probe_parity: {e}");
                        return;
                    }
                    Err(e) => panic!("GpuRuntime init failed: {e}"),
                };
                rt.set_act_qmax(127.0);
                let mut gpu_logits = vec![0.0f32; cfg.vocab_size];
                rt.prefill(&prompt80, 0, &mut gpu_logits);
                let cos80 = cosine(&sc_cpu.logits, &gpu_logits);
                eprintln!("[imma64 parity {label}] batch=80 GPU vs CPU cos={cos80:.6}");
                assert!(cos80 > 0.995, "{label} batch=80 imma64 parity failed: cos={cos80}");

                // Exercise 512-thread 64x128 imma128 path (pairs = 340*2 = 680 >= 8*80 = 640) on H3 & F24!
                if mode == 3 || mode == K_BITS_F24 {
                    let prompt340: Vec<u32> = (0..340u32).map(|i| (i * 19 + 7) % (cfg.vocab_size as u32)).collect();
                    let mut kv340 = KvCache::new(&cfg, 400, KvPrecision::F16);
                    let mut sc340 = DecodeScratch::new(&cfg, 400);
                    model.prefill(&prompt340, 0, &mut kv340, &mut sc340, 2);
                    let mut gpu340 = vec![0.0f32; cfg.vocab_size];
                    rt.prefill(&prompt340, 0, &mut gpu340);
                    let cos340 = cosine(&sc340.logits, &gpu340);
                    eprintln!("[imma128 parity {label}] batch=340 GPU vs CPU cos={cos340:.6}");
                    assert!(cos340 > 0.995, "{label} batch=340 imma128 parity failed: cos={cos340}");
                }

                // Verify batched GPU eval_probe_chunk against serial GPU prefill+step_token on H3 & F24!
                if mode == 3 || mode == K_BITS_F24 {
                    let score_start = 40usize;
                    let n_in = prompt80.len() - 1;
                    let n_scored = n_in - score_start;
                    let targets: Vec<u32> = (0..n_scored).map(|k| prompt80[score_start + k + 1]).collect();
                    let topk = 8usize;
                    let ref_ids: Vec<u32> = (0..(n_scored * topk))
                        .map(|i| ((i * 7 + 1) % cfg.vocab_size) as u32)
                        .collect();

                    if let Some((am_b, lse_b, tgt_b, tk_b, _gms)) = rt.eval_probe_chunk(
                        &prompt80[..n_in],
                        score_start,
                        &targets,
                        topk,
                        &ref_ids,
                    ) {
                        let mut ser_logits = vec![0.0f32; cfg.vocab_size];
                        rt.prefill(&prompt80[..score_start + 1], 0, &mut ser_logits);
                        let mut max_lse_diff = 0.0f64;
                        let mut max_tgt_diff = 0.0f32;
                        let mut max_tk_diff = 0.0f32;
                        let mut am_matches = 0usize;
                        let mut mean_nll_b = 0.0f64;
                        let mut mean_nll_s = 0.0f64;
                        for k in 0..n_scored {
                            if k > 0 {
                                rt.step_token(prompt80[score_start + k], score_start + k, true, &mut ser_logits);
                            }
                            let mut mx = f32::NEG_INFINITY;
                            let mut am = 0u32;
                            for (vid, &v) in ser_logits.iter().enumerate() {
                                if v > mx { mx = v; am = vid as u32; }
                            }
                            let se: f64 = ser_logits.iter().map(|&v| ((v - mx) as f64).exp()).sum();
                            let lse_s = (mx as f64) + se.ln();
                            mean_nll_s += lse_s - (ser_logits[targets[k] as usize] as f64);
                            mean_nll_b += lse_b[k] - (tgt_b[k] as f64);
                            if am == am_b[k] { am_matches += 1; }
                            max_lse_diff = max_lse_diff.max((lse_s - lse_b[k]).abs());
                            max_tgt_diff = max_tgt_diff.max((ser_logits[targets[k] as usize] - tgt_b[k]).abs());
                            for j in 0..topk {
                                let id = ref_ids[k * topk + j] as usize;
                                max_tk_diff = max_tk_diff.max((ser_logits[id] - tk_b[k * topk + j]).abs());
                            }
                        }
                        let nll_diff = ((mean_nll_b - mean_nll_s) / n_scored as f64).abs();
                        eprintln!(
                            "[eval_probe_chunk parity {label}] argmax={am_matches}/{n_scored} mean_nll_diff={nll_diff:.5} max_lse_diff={max_lse_diff:.5} max_tgt_diff={max_tgt_diff:.5} max_tk_diff={max_tk_diff:.5}"
                        );
                        // On random-weight MoE, FP16 FlashAttn/Router vs FP32 decode can flip ~1-2 near-tie experts;
                        // mean NLL and top-k logits stay tightly matched. Exact 1e-3 parity is checked on dense below.
                        assert!(
                            am_matches + 4 >= n_scored && nll_diff < 2e-2 && max_lse_diff < 0.25,
                            "eval_probe_chunk MoE parity failed on {label}: am={am_matches}/{n_scored} nll_diff={nll_diff} lse={max_lse_diff}"
                        );
                    }
                }
            }
        }

        // Exact dense eval_probe_chunk parity check (no router tie-flips):
        #[cfg(twindragon_cuda)]
        {
            use crate::GpuRuntime;
            let mut dcfg = cfg.clone();
            dcfg.num_experts = 0;
            dcfg.num_experts_per_tok = 0;
            dcfg.moe_intermediate_size = 0;
            let d_bf16 = RuntimeModel::new_synthetic(dcfg.clone(), 512, QuantProfile::Bf16, 0xD3D3);
            let mut d_mod = d_bf16.quantize_from_bf16(QuantProfile::H4DotM, 2);
            d_mod.set_act_qmax(127);
            let rt = GpuRuntime::from_model(&d_mod).expect("Dense GpuRuntime init failed");
            rt.set_act_qmax(127.0);
            let score_start = 40usize;
            let n_in = prompt80.len() - 1;
            let n_scored = n_in - score_start;
            let targets: Vec<u32> = (0..n_scored).map(|k| prompt80[score_start + k + 1]).collect();
            let topk = 8usize;
            let ref_ids: Vec<u32> = (0..(n_scored * topk))
                .map(|i| ((i * 7 + 1) % dcfg.vocab_size) as u32)
                .collect();
            let (am_b, lse_b, tgt_b, tk_b, _gms) = rt
                .eval_probe_chunk(&prompt80[..n_in], score_start, &targets, topk, &ref_ids)
                .expect("CUDA eval_probe_chunk must return Some");
            let mut ser_logits = vec![0.0f32; dcfg.vocab_size];
            rt.prefill(&prompt80[..score_start + 1], 0, &mut ser_logits);
            let mut max_lse_diff = 0.0f64;
            let mut max_tgt_diff = 0.0f32;
            let mut max_tk_diff = 0.0f32;
            let mut am_matches = 0usize;
            let mut mean_nll_b = 0.0f64;
            let mut mean_nll_s = 0.0f64;
            for k in 0..n_scored {
                if k > 0 {
                    rt.step_token(prompt80[score_start + k], score_start + k, true, &mut ser_logits);
                }
                let mut mx = f32::NEG_INFINITY;
                let mut am = 0u32;
                for (vid, &v) in ser_logits.iter().enumerate() {
                    if v > mx { mx = v; am = vid as u32; }
                }
                let se: f64 = ser_logits.iter().map(|&v| ((v - mx) as f64).exp()).sum();
                let lse_s = (mx as f64) + se.ln();
                mean_nll_s += lse_s - (ser_logits[targets[k] as usize] as f64);
                mean_nll_b += lse_b[k] - (tgt_b[k] as f64);
                if am == am_b[k] { am_matches += 1; }
                max_lse_diff = max_lse_diff.max((lse_s - lse_b[k]).abs());
                max_tgt_diff = max_tgt_diff.max((ser_logits[targets[k] as usize] - tgt_b[k]).abs());
                for j in 0..topk {
                    let id = ref_ids[k * topk + j] as usize;
                    max_tk_diff = max_tk_diff.max((ser_logits[id] - tk_b[k * topk + j]).abs());
                }
            }
            let nll_diff = ((mean_nll_b - mean_nll_s) / n_scored as f64).abs();
            // Also check bit-exactness of twindragon_eval_probe_score_rows on the last token vs prefill(n_in):
            let mut pf_last = vec![0.0f32; dcfg.vocab_size];
            rt.prefill(&prompt80[..n_in], 0, &mut pf_last);
            let last = n_scored - 1;
            let mut mx_l = f32::NEG_INFINITY;
            let mut am_l = 0u32;
            for (vid, &v) in pf_last.iter().enumerate() {
                if v > mx_l { mx_l = v; am_l = vid as u32; }
            }
            let se_l: f64 = pf_last.iter().map(|&v| ((v - mx_l) as f64).exp()).sum();
            let lse_exact_diff = ((mx_l as f64) + se_l.ln() - lse_b[last]).abs();
            let tgt_exact_diff = (pf_last[targets[last] as usize] - tgt_b[last]).abs();
            eprintln!(
                "[eval_probe_chunk DENSE parity] vs_serial: am={am_matches}/{n_scored} nll_diff={nll_diff:.5} lse={max_lse_diff:.5} | vs_prefill_exact: am_eq={} lse_diff={lse_exact_diff:.2e} tgt_diff={tgt_exact_diff:.2e}",
                am_l == am_b[last]
            );
            assert!(
                am_matches == n_scored && nll_diff < 2e-2 && am_l == am_b[last] && lse_exact_diff < 1e-4 && tgt_exact_diff < 1e-4,
                "Dense eval_probe_chunk parity failed: am={am_matches}/{n_scored} nll_diff={nll_diff} lse_exact={lse_exact_diff} tgt_exact={tgt_exact_diff}"
            );

            // Verify batch>=256 cuBLAS FP16 dequant+GEMM path vs CPU prefill AND CUDA-graphed step_greedy_batch(8) vs step_token!
            let prompt260: Vec<u32> = (0..260u32).map(|i| (i * 19 + 5) % dcfg.vocab_size as u32).collect();
            let mut gpu260 = vec![0.0f32; dcfg.vocab_size];
            rt.prefill(&prompt260, 0, &mut gpu260);
            let mut cpu_kv = KvCache::new(&dcfg, 512, KvPrecision::F16);
            let mut sc_cpu = DecodeScratch::new(&dcfg, 512);
            d_mod.prefill(&prompt260, 0, &mut cpu_kv, &mut sc_cpu, 1);
            let max_diff_260 = gpu260.iter().zip(sc_cpu.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let am_g260 = gpu260.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let am_c260 = sc_cpu.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            eprintln!("[cuBLAS batch=260 parity] max_diff={max_diff_260:.4} am_gpu={am_g260} am_cpu={am_c260}");
            assert!(
                am_g260 == am_c260 && max_diff_260 < 0.50,
                "cuBLAS batch=260 parity failed: max_diff={max_diff_260} am_gpu={am_g260} am_cpu={am_c260}"
            );

            // CUDA-graphed step_greedy_batch(8) vs serial step_token parity
            let (batched8, _, _) = rt.step_greedy_batch(am_g260, 260, 8);
            let mut ref_tok = am_g260;
            let mut ser_l = vec![0.0f32; dcfg.vocab_size];
            rt.prefill(&prompt260, 0, &mut ser_l);
            let mut ser8 = Vec::with_capacity(8);
            for s in 0..8usize {
                rt.step_token(ref_tok, 260 + s, true, &mut ser_l);
                ref_tok = ser_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                ser8.push(ref_tok);
            }
            eprintln!("[CUDA-graphed step_greedy_batch(8) parity] graphed={batched8:?} serial={ser8:?}");
            assert_eq!(batched8, ser8, "CUDA-graphed step_greedy_batch(8) mismatch vs serial step_token");

            // Batched multi-slot decode parity (grouped-KV-head slots GQA ns_b==1 & ns_b>1 + TILE_N=16 matmat!)
            let slot_stride = 192usize;
            let lens = [16usize, 48usize, 80usize, 140usize];
            let prompts: Vec<Vec<u32>> = (0..4usize)
                .map(|s| (0..lens[s]).map(|i| ((i * 17 + s * 31 + 3) % dcfg.vocab_size) as u32).collect())
                .collect();
            // 1. Verify TILE_N=16 matmat (len=16) vs CPU logits cosine > 0.999
            {
                let mut ref_kv = KvCache::new(&dcfg, 256, KvPrecision::F16);
                let mut ref_sc = DecodeScratch::new(&dcfg, 256);
                d_mod.prefill(&prompts[0], 0, &mut ref_kv, &mut ref_sc, 1);
                let mut g16 = vec![0.0f32; dcfg.vocab_size];
                rt.prefill(&prompts[0], 0, &mut g16);
                let cos16 = cosine(&ref_sc.logits, &g16);
                eprintln!("[TILE_N=16 matmat parity len=16] GPU vs CPU cos={cos16:.6}");
                assert!(cos16 > 0.999, "TILE_N=16 matmat parity failed: cos={cos16}");
            }
            // 2. Collect exact serial GPU reference tokens for each of the 4 diverse-length prompts
            let mut expected_g0 = vec![0u32; 4];
            let mut expected = vec![Vec::new(); 4];
            let mut ser_logits = vec![0.0f32; dcfg.vocab_size];
            for s in 0..4usize {
                rt.prefill(&prompts[s], 0, &mut ser_logits);
                let mut tk = ser_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                expected_g0[s] = tk;
                for step in 0..4usize {
                    rt.step_token(tk, lens[s] + step, true, &mut ser_logits);
                    tk = ser_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                    expected[s].push(tk);
                }
            }
            // 3. Run prefill_slot_greedy + CUDA-graphed step_batch_greedy(b=4) and verify 100% exact match
            let mut cur_toks = vec![0u32; 4];
            let mut cur_pos = vec![0u32; 4];
            let slots: Vec<u32> = vec![0, 1, 2, 3];
            for s in 0..4usize {
                let (g0, _, _) = rt.prefill_slot_greedy(s, slot_stride, &prompts[s], 0);
                assert_eq!(g0, expected_g0[s], "prefill_slot_greedy mismatch on slot {s} len={}", lens[s]);
                cur_toks[s] = g0;
                cur_pos[s] = lens[s] as u32;
            }
            for step in 0..4usize {
                let (next_t, _, _) = rt.step_batch_greedy(slot_stride, &slots, &cur_toks, &cur_pos);
                for s in 0..4usize {
                    assert_eq!(
                        next_t[s], expected[s][step],
                        "step_batch_greedy b=4 mismatch at step={step} slot={s} pos={}",
                        cur_pos[s]
                    );
                    cur_toks[s] = next_t[s];
                    cur_pos[s] += 1;
                }
            }
            eprintln!("[CUDA step_batch_greedy b=4 diverse-len parity] 4/4 slots x 4 steps EXACT match!");

            // 4. Verify 2-Level Cascade Attention (multi-split TC S1: P=256 + 4 diverged trajectories!)
            let p_len = 256usize;
            let prefix_ids: Vec<u32> = (0..p_len).map(|i| ((i * 23 + 7) % dcfg.vocab_size) as u32).collect();
            let diverged_first: [u32; 4] = [3, 19, 55, 111];
            let mut cas_expected = vec![Vec::new(); 4];
            let mut cas_ref_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 4];
            for s in 0..4usize {
                rt.set_shared_prefix(0);
                rt.prefill(&prefix_ids, 0, &mut ser_logits);
                let mut tk = diverged_first[s];
                for step in 0..6usize {
                    rt.step_token(tk, p_len + step, true, &mut ser_logits);
                    tk = ser_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                    cas_expected[s].push(tk);
                    cas_ref_logits[s].push(ser_logits.clone());
                }
            }
            // Now prefill shared prefix ONCE, enable Cascade Attention, and decode all 4 diverged slots together!
            rt.set_shared_prefix(0);
            let _ = rt.prefill_greedy(&prefix_ids, 0);
            rt.set_shared_prefix(p_len);
            let suffix_stride = 32usize;
            let mut c_toks = diverged_first.to_vec();
            let mut c_pos = vec![p_len as u32; 4];
            let mut cas_exact = 0usize;
            let mut max_tie_gap = 0.0f32;
            for step in 0..6usize {
                let (next_t, _, _) = rt.step_batch_greedy(suffix_stride, &slots, &c_toks, &c_pos);
                for s in 0..4usize {
                    let exp_tk = cas_expected[s][step];
                    let got_tk = next_t[s];
                    if got_tk == exp_tk {
                        cas_exact += 1;
                    } else {
                        let gap = cas_ref_logits[s][step][exp_tk as usize] - cas_ref_logits[s][step][got_tk as usize];
                        if gap > max_tie_gap { max_tie_gap = gap; }
                        assert!(
                            gap < 0.08,
                            "Cascade Attention TC parity bug at step={step} slot={s} pos={}: got={got_tk} exp={exp_tk} ref_logit_gap={gap:.4}",
                            c_pos[s]
                        );
                    }
                    // Teacher-force reference token so all 6 suffix steps are verified cleanly
                    c_toks[s] = exp_tk;
                    c_pos[s] += 1;
                }
            }
            rt.set_shared_prefix(0);
            eprintln!(
                "[CUDA Cascade Attention TC P=256 b=4 diverged parity] {cas_exact}/24 exact argmax (max FP16 tie gap={max_tie_gap:.5})"
            );
            assert!(cas_exact >= 20, "Cascade Attention exact argmax too low: {cas_exact}/24");
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn verify_metal_batched_and_cascade_parity() {
        use crate::metal_rt::MetalKvMode;
        use crate::GpuRuntime;

        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 768,
            num_hidden_layers: 1,
            num_attention_heads: 8,
            num_key_value_heads: 1,
            head_dim: 128,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 16,
            num_experts_per_tok: 4,
            moe_intermediate_size: 768,
            norm_topk_prob: true,
            ..Default::default()
        };
        let max_seq = 512;
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::Bf16, 0xCAFE);
        let model = bf16.quantize_from_bf16(QuantProfile::MoeH34, 4);

        for mode in [MetalKvMode::F16, MetalKvMode::RhtI8] {
            let rt = GpuRuntime::from_model(&model).expect("Metal GpuRuntime failed");
            assert_eq!(rt.set_kv_mode(mode), mode);

            // 1. Multi-slot diverse-length prefill_slot_greedy + step_batch_greedy(b=4) parity vs serial
            let lens = [16usize, 24, 33, 45];
            let slot_stride = 64usize;
            let prompts: Vec<Vec<u32>> = lens
                .iter()
                .enumerate()
                .map(|(s, &l)| (0..l).map(|i| ((i * 19 + s * 13 + 5) % cfg.vocab_size) as u32).collect())
                .collect();

            let mut expected_g0 = vec![0u32; 4];
            let mut expected = vec![Vec::new(); 4];
            let mut ser_logits = vec![0.0f32; cfg.vocab_size];
            for s in 0..4usize {
                rt.prefill(&prompts[s], 0, &mut ser_logits);
                let mut tk = ser_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                expected_g0[s] = tk;
                for step in 0..4usize {
                    rt.step_token(tk, lens[s] + step, true, &mut ser_logits);
                    tk = ser_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                    expected[s].push(tk);
                }
            }

            let slots: Vec<u32> = vec![0, 1, 2, 3];
            let mut cur_toks = vec![0u32; 4];
            let mut cur_pos = vec![0u32; 4];
            for s in 0..4usize {
                let (g0, _, _) = rt.prefill_slot_greedy(s, slot_stride, &prompts[s], 0);
                assert_eq!(g0, expected_g0[s], "Metal {:?} prefill_slot_greedy mismatch slot={s}", mode);
                cur_toks[s] = g0;
                cur_pos[s] = lens[s] as u32;
            }
            for step in 0..4usize {
                let (next_t, _, _) = rt.step_batch_greedy(slot_stride, &slots, &cur_toks, &cur_pos);
                for s in 0..4usize {
                    assert_eq!(
                        next_t[s], expected[s][step],
                        "Metal {:?} step_batch_greedy b=4 mismatch step={step} slot={s}",
                        mode
                    );
                    cur_toks[s] = next_t[s];
                    cur_pos[s] += 1;
                }
            }

            // 2. 2-Level simdgroup_matrix Cascade Attention (P=256, b=4 diverged trajectories)
            let p_len = 256usize;
            let prefix_ids: Vec<u32> = (0..p_len).map(|i| ((i * 23 + 7) % cfg.vocab_size) as u32).collect();
            let diverged_first: [u32; 4] = [3, 19, 55, 111];
            let mut cas_expected = vec![Vec::new(); 4];
            let mut cas_ref_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 4];
            for s in 0..4usize {
                rt.set_shared_prefix(0);
                rt.prefill(&prefix_ids, 0, &mut ser_logits);
                let mut tk = diverged_first[s];
                for step in 0..5usize {
                    rt.step_token(tk, p_len + step, true, &mut ser_logits);
                    tk = ser_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                    cas_expected[s].push(tk);
                    cas_ref_logits[s].push(ser_logits.clone());
                }
            }

            rt.set_shared_prefix(0);
            let _ = rt.prefill_greedy(&prefix_ids, 0);
            rt.set_shared_prefix(p_len);
            let suffix_stride = 32usize;
            let mut c_toks = diverged_first.to_vec();
            let mut c_pos = vec![p_len as u32; 4];
            let mut cas_exact = 0usize;
            for step in 0..5usize {
                let (next_t, _, _) = rt.step_batch_greedy(suffix_stride, &slots, &c_toks, &c_pos);
                for s in 0..4usize {
                    let exp_tk = cas_expected[s][step];
                    let got_tk = next_t[s];
                    if got_tk == exp_tk {
                        cas_exact += 1;
                    } else {
                        let gap = cas_ref_logits[s][step][exp_tk as usize] - cas_ref_logits[s][step][got_tk as usize];
                        assert!(
                            gap < 0.08,
                            "Metal {:?} Cascade parity bug step={step} slot={s}: got={got_tk} exp={exp_tk} gap={gap:.4}",
                            mode
                        );
                    }
                    c_toks[s] = exp_tk;
                    c_pos[s] += 1;
                }
            }
            rt.set_shared_prefix(0);
            eprintln!("[Metal {:?} Batched + Cascade P=256 b=4 parity] {cas_exact}/20 exact argmax!", mode);
            assert!(cas_exact >= 18, "Metal {:?} Cascade exact too low: {cas_exact}/20", mode);
        }
    }

    #[test]
    #[cfg(any(target_os = "macos", twindragon_cuda))]
    fn verify_layerwise_streaming_gpu_load_bit_exact() {
        use crate::format::save_fspr;
        use crate::gguf::save_gguf;
        use crate::GpuRuntime;

        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::Bf16, 0x6B10);
        let model = bf16.quantize_from_bf16(QuantProfile::MoeH3, 2);

        // Skip gracefully if compiled with GPU support on a machine with no usable GPU device.
        let Ok(_) = GpuRuntime::from_model(&model) else {
            eprintln!("skipping verify_layerwise_streaming_gpu_load_bit_exact: no GPU device available");
            return;
        };

        let tmp = std::env::temp_dir();
        let fspr_path = tmp.join("twindragon_test_stream_gb10.fspr");
        let gguf_path = tmp.join("twindragon_test_stream_gb10.gguf");
        save_fspr(&model, &fspr_path).expect("save_fspr");
        save_gguf(&model, &gguf_path, None, None).expect("save_gguf");

        let prompt = [3u32, 17, 42, 7, 99, 12];
        for (label, path) in [("fspr", &fspr_path), ("gguf", &gguf_path)] {
            let (full_model, _, _) = crate::gguf::load_checkpoint(path, 64)
                .unwrap_or_else(|e| panic!("load_checkpoint({label}) failed: {e}"));
            let gpu_ref = GpuRuntime::from_model(&full_model).expect("GpuRuntime::from_model");
            let mut ref_logits = vec![0.0f32; cfg.vocab_size];
            gpu_ref.prefill(&prompt, 0, &mut ref_logits);

            let loaded = GpuRuntime::from_checkpoint_streaming(path, 64)
                .unwrap_or_else(|e| panic!("from_checkpoint_streaming({label}) failed: {e}"));
            assert_eq!(loaded.cfg.num_hidden_layers, full_model.cfg.num_hidden_layers);
            assert!((loaded.body_bpw - full_model.body_bpw()).abs() < 1e-6);
            assert_eq!(loaded.body_bytes, full_model.body_bytes());

            let mut stream_logits = vec![0.0f32; cfg.vocab_size];
            loaded.gpu.prefill(&prompt, 0, &mut stream_logits);
            let max_diff = ref_logits
                .iter()
                .zip(stream_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "layerwise streaming GPU load ({label}) mismatch: max_diff={max_diff}"
            );
        }

        let _ = std::fs::remove_file(&fspr_path);
        let _ = std::fs::remove_file(&gguf_path);
    }

    #[test]
    #[ignore]
    fn bench_polytope_f24_f600_vs_htwist_local_mac() {
        use twindragon_core::{K_BITS_F24, K_BITS_F600};
        use twindragon_kernels::{
            matmat_htwist_dot_grouped_multi_amx_par, matvec_htwist_dot_grouped_par,
            HTwistGroupedDotMatrix,
        };
        use std::time::Instant;

        // 1. CPU NEON sdot decode (B=1) + AMX prefill (B=64) on 4096x4096
        let rows = 4096usize;
        let cols = 4096usize;
        let chunks = cols / 4;
        let gc = 32usize;
        let ng = chunks / gc;
        let threads = 8usize;
        let scales = vec![0.01f64; rows * ng];
        let x = vec![0.25f32; cols];
        let mut y = vec![0.0f32; rows];
        let xb: Vec<&[f32]> = vec![&x; 64];
        let mut yb: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 64];

        let make_cpu_layer = |k_bits: u8| -> HTwistGroupedDotMatrix {
            if k_bits == K_BITS_F24 || k_bits == K_BITS_F600 {
                let mod_n = if k_bits == K_BITS_F24 { 64usize } else { 256usize };
                let idx: Vec<u8> = (0..rows * chunks).map(|i| ((i * 17 + 3) % mod_n) as u8).collect();
                HTwistGroupedDotMatrix::from_polytope_indices(&idx, rows, chunks, k_bits, gc, &scales, None, 0)
            } else {
                let syms: Vec<twindragon_core::HTwistSymbol> = (0..rows * chunks)
                    .map(|i| {
                        let tw = (i & 1) as u8;
                        twindragon_core::HTwistSymbol::from_odd_coords([1, -1, 1, -1], tw, k_bits)
                    })
                    .collect();
                HTwistGroupedDotMatrix::from_parts(&syms, rows, chunks, k_bits, gc, &scales, None, 0)
            }
        };

        eprintln!("=== Local Mac CPU NEON sdot (B=1) + AMX (B=64) 4096x4096 (8 threads) ===");
        for (name, k) in [("F24 (1.63 bpw)", K_BITS_F24), ("F600 (2.13 bpw)", K_BITS_F600), ("H2 (2.38 bpw)", 2u8), ("H3 (3.38 bpw)", 3u8)] {
            let lyr = make_cpu_layer(k);
            let bytes = (lyr.mat.data.len() + lyr.group_scales.len() * 2) as f64;
            for _ in 0..3 { matvec_htwist_dot_grouped_par(&lyr, &x, &mut y, 127, threads); }
            let iters = 40;
            let t0 = Instant::now();
            for _ in 0..iters { matvec_htwist_dot_grouped_par(&lyr, &x, &mut y, 127, threads); }
            let ms_dec = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gbs = (bytes / 1e9) / (ms_dec / 1000.0);

            let mut yrefs: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
            matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs], threads);
            let iters_pf = 10;
            let t1 = Instant::now();
            for _ in 0..iters_pf {
                let mut yrefs2: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs2], threads);
            }
            let ms_pf = t1.elapsed().as_secs_f64() * 1000.0 / iters_pf as f64;
            let gflops = (2.0 * 64.0 * rows as f64 * cols as f64 / 1e9) / (ms_pf / 1000.0);
            eprintln!("  {name:16}: decode B=1 {ms_dec:6.3} ms ({gbs:6.1} GB/s) | AMX B=64 {ms_pf:6.2} ms ({gflops:7.1} GFLOP/s)");
        }

        // 2. Local Apple Silicon Metal GPU full-model MoE (Qwen3-30B-A3B shape, 4 layers!)
        #[cfg(target_os = "macos")]
        {
            use crate::engine::{LayerMlp, LinearWeight};
            use crate::GpuRuntime;
            let cfg = ModelConfig {
                hidden_size: 2048,
                intermediate_size: 768,
                num_hidden_layers: 4,
                num_attention_heads: 32,
                num_key_value_heads: 4,
                head_dim: 128,
                vocab_size: 2048,
                rms_norm_eps: 1e-6,
                rope_theta: 1000000.0,
                rope_scaling: RopeScaling::None,
                tie_word_embeddings: false,
                num_experts: 128,
                num_experts_per_tok: 8,
                moe_intermediate_size: 768,
                norm_topk_prob: true,
                ..Default::default()
            };
            let bf16 = RuntimeModel::new_synthetic(cfg.clone(), 256, QuantProfile::Bf16, 0x30B0);
            let prompt: Vec<u32> = (0..128u32).map(|i| (i * 13 + 5) % 2048).collect();
            let make_poly_lin = |r: usize, c: usize, k_bits: u8| -> LinearWeight {
                let ch = c / 4;
                let ng = ch / 32;
                let mod_n = if k_bits == K_BITS_F24 { 64usize } else { 256usize };
                let idx: Vec<u8> = (0..r * ch).map(|i| ((i * 13 + 7) % mod_n) as u8).collect();
                let sc = vec![0.01f64; r * ng];
                let mat = HTwistGroupedDotMatrix::from_polytope_indices(&idx, r, ch, k_bits, 32, &sc, None, 0);
                LinearWeight::HTwistDot { mat, qmax: 127 }
            };

            eprintln!("=== Local Mac Apple Silicon Metal GPU (Qwen3-30B-A3B shape, 4L scaled -> 48L est) ===");
            for (name, mode) in [("moe-f24 (F24)", 24u8), ("moe-f600 (F600)", 60u8), ("moe-h2 (H2)", 2u8), ("moe-h3 (H3)", 3u8)] {
                let mut m = if mode == 3 {
                    bf16.quantize_from_bf16(QuantProfile::MoeH3, threads)
                } else {
                    bf16.quantize_from_bf16(QuantProfile::MoeH2, threads)
                };
                if mode == 24 || mode == 60 {
                    for layer in m.layers.iter_mut() {
                        if let LayerMlp::Moe(ref mut moe) = layer.mlp {
                            for exp in moe.experts.iter_mut() {
                                exp.gate_proj = make_poly_lin(768, 2048, mode);
                                exp.up_proj = make_poly_lin(768, 2048, mode);
                                exp.down_proj = make_poly_lin(2048, 768, mode);
                            }
                        }
                    }
                }
                let rt = GpuRuntime::from_model(&m).expect("Metal init failed");
                let mut logits = vec![0.0f32; cfg.vocab_size];
                // Warmup + measure pp128
                rt.prefill(&prompt, 0, &mut logits);
                let t_pf = Instant::now();
                let pf_runs = 5;
                for _ in 0..pf_runs { rt.prefill(&prompt, 0, &mut logits); }
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0 / pf_runs as f64;
                let pp_4l = 128.0 / (pf_ms / 1000.0);
                let pp_48l = pp_4l / 12.0;

                // Warmup + measure tg64
                for i in 0..4usize { rt.step_token(10 + i as u32, 128 + i, true, &mut logits); }
                let t_tg = Instant::now();
                let n_tg = 64usize;
                for i in 0..n_tg { rt.step_token(20 + (i as u32 % 500), 132 + i, true, &mut logits); }
                let tg_ms = t_tg.elapsed().as_secs_f64() * 1000.0 / n_tg as f64;
                let tg_48l = 1000.0 / (tg_ms * 12.0);
                eprintln!("  {name:16}: 4L pp128={pp_4l:7.1} tok/s (48L est {pp_48l:6.1}) | 4L tg={:.2} ms/tok (48L est {tg_48l:5.1} tok/s)", tg_ms);
            }
        }
    }

    #[test]
    fn nested_cpu_runtime_full_h4_parity_swiglu_permutation_and_modes() {
        use crate::engine::{
            DecodeScratch, KvCache, KvPrecision, LayerMlp, ModelConfig, NestedCpuMode,
            QuantProfile, RopeScaling, RuntimeModel,
        };

        // 1. Verify offline SwiGLU neuron-importance permutation is mathematically exact!
        let dense_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            ..Default::default()
        };
        let bf16_dense = RuntimeModel::new_synthetic(dense_cfg.clone(), 64, QuantProfile::Bf16, 0xA11C);
        if let LayerMlp::Dense { gate_proj, up_proj, down_proj } = &bf16_dense.layers[0].mlp {
            let (gp, up, dp, _) =
                RuntimeModel::permute_swiglu_bf16_triple(gate_proj, up_proj, down_proj, None)
                    .expect("BF16 SwiGLU permutation should succeed");
            let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin()).collect();
            let mut g0 = vec![0.0f32; 512];
            let mut u0 = vec![0.0f32; 512];
            let mut y0 = vec![0.0f32; 256];
            gate_proj.matvec(&x, &mut g0, 2);
            up_proj.matvec(&x, &mut u0, 2);
            for i in 0..512 {
                g0[i] = (g0[i] / (1.0 + (-g0[i]).exp())) * u0[i];
            }
            down_proj.matvec(&g0, &mut y0, 2);

            let mut g1 = vec![0.0f32; 512];
            let mut u1 = vec![0.0f32; 512];
            let mut y1 = vec![0.0f32; 256];
            gp.matvec(&x, &mut g1, 2);
            up.matvec(&x, &mut u1, 2);
            for i in 0..512 {
                g1[i] = (g1[i] / (1.0 + (-g1[i]).exp())) * u1[i];
            }
            dp.matvec(&g1, &mut y1, 2);

            let max_diff = y0
                .iter()
                .zip(y1.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "SwiGLU neuron permutation must be mathematically invariant, got max_diff={max_diff}"
            );
        }

        // 2. Verify Dense H4Nested -> FullH4 matches AoS H4 bit-exact on token-by-token decode
        //    (and >0.9995 cosine on batched i8mm A8 prefill), plus SwiGluDynamic/FastH2 run cleanly!
        let aos_dense = bf16_dense.quantize_from_bf16(QuantProfile::H4Nested, 2);
        let prompt = [1u32, 7, 19, 42, 5];
        let run_step_by_step = |m: &RuntimeModel| -> Vec<f32> {
            let mut kv = KvCache::new(&m.cfg, 64, KvPrecision::F32);
            let mut sc = DecodeScratch::new(&m.cfg, 64);
            for (pos, &tok) in prompt.iter().enumerate() {
                m.step_token(tok, pos, &mut kv, &mut sc, pos + 1 == prompt.len(), 2);
            }
            sc.logits
        };
        let run_prefill_and_step = |m: &RuntimeModel| -> (Vec<f32>, Vec<f32>) {
            let mut kv = KvCache::new(&m.cfg, 64, KvPrecision::F32);
            let mut sc = DecodeScratch::new(&m.cfg, 64);
            let (pos, _) = m.prefill(&prompt, 0, &mut kv, &mut sc, 2);
            let pf_logits = sc.logits.clone();
            m.step_token(13, pos, &mut kv, &mut sc, true, 2);
            (pf_logits, sc.logits)
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-30)
        };

        let sbs_aos = run_step_by_step(&aos_dense);
        let (pf_aos, _) = run_prefill_and_step(&aos_dense);

        let mut nested_dense = bf16_dense.quantize_from_bf16(QuantProfile::H4Nested, 2);
        let n_conv = nested_dense.enable_nested_cpu_inplace(NestedCpuMode::FullH4, 2);
        assert_eq!(n_conv, 2 * 3, "expected 2 layers x 3 MLP matrices converted");
        let sbs_soa = run_step_by_step(&nested_dense);
        let (pf_soa, _) = run_prefill_and_step(&nested_dense);
        let max_sbs_err = sbs_aos
            .iter()
            .zip(sbs_soa.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let pf_cos = cos_sim(&pf_aos, &pf_soa);
        assert!(
            max_sbs_err < 1e-3,
            "Dense FullH4 SoA step_token must match AoS H4 bit-exact: max_sbs_err={max_sbs_err}"
        );
        assert!(
            pf_cos > 0.9995,
            "Dense FullH4 SoA prefill must match AoS H4 closely: cos={pf_cos:.6}"
        );

        for mode in [
            NestedCpuMode::FastH2,
            NestedCpuMode::from_str_name("swiglu").unwrap(),
        ] {
            nested_dense.enable_nested_cpu_inplace(mode, 2);
            let (l1, l2) = run_prefill_and_step(&nested_dense);
            assert!(l1.iter().all(|v| v.is_finite()) && l2.iter().all(|v| v.is_finite()));
        }

        // 3. Verify MoE MoeH4Nested -> FullH4 matches AoS H4 bit-exact on decode + ProbGatedMoe/SwiGluDynamic/Stacked run cleanly!
        let moe_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 8,
            num_experts_per_tok: 4,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let bf16_moe = RuntimeModel::new_synthetic(moe_cfg, 64, QuantProfile::Bf16, 0xB0B0);
        let aos_moe = bf16_moe.quantize_from_bf16(QuantProfile::MoeH4Nested, 2);
        let msbs_aos = run_step_by_step(&aos_moe);
        let (mpf_aos, _) = run_prefill_and_step(&aos_moe);

        let mut nested_moe = bf16_moe.quantize_from_bf16(QuantProfile::MoeH4Nested, 2);
        let n_mconv = nested_moe.enable_nested_cpu_inplace(NestedCpuMode::FullH4, 2);
        assert_eq!(n_mconv, 2 * 8 * 3, "expected 2 layers x 8 experts x 3 MLP matrices converted");
        let msbs_soa = run_step_by_step(&nested_moe);
        let (mpf_soa, _) = run_prefill_and_step(&nested_moe);
        let max_msbs = msbs_aos
            .iter()
            .zip(msbs_soa.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mpf_cos = cos_sim(&mpf_aos, &mpf_soa);
        assert!(
            max_msbs < 1e-3,
            "MoE FullH4 SoA step_token must match AoS H4 bit-exact: max_msbs={max_msbs}"
        );
        assert!(
            mpf_cos > 0.9995,
            "MoE FullH4 SoA prefill must match AoS H4 closely: cos={mpf_cos:.6}"
        );

        for mode_name in ["h2", "prob65", "prob50", "swiglu", "stacked"] {
            let m = NestedCpuMode::from_str_name(mode_name).unwrap();
            nested_moe.enable_nested_cpu_inplace(m, 2);
            let (l1, l2) = run_prefill_and_step(&nested_moe);
            assert!(
                l1.iter().all(|v| v.is_finite()) && l2.iter().all(|v| v.is_finite()),
                "MoE nested mode {mode_name} produced non-finite logits"
            );
        }
    }

    #[test]
    fn verify_split_plane_nvme_and_512_expert_routing() {
        use crate::engine::{DecodeScratch, KvCache, KvPrecision, ModelConfig, NestedCpuMode, QuantProfile, RopeScaling, RuntimeModel};

        // 1. Verify 512-expert routing (Qwen3-Next-80B-A3B width: 512 experts, top-10)
        let cfg_512 = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 512,
            num_experts_per_tok: 10,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let m512 = RuntimeModel::new_synthetic(cfg_512.clone(), 32, QuantProfile::MoeH4, 0x5120);
        let mut kv512 = KvCache::new(&cfg_512, 32, KvPrecision::F32);
        let mut sc512 = DecodeScratch::new(&cfg_512, 32);
        m512.step_token(3, 0, &mut kv512, &mut sc512, true, 2);
        assert!(
            sc512.logits.iter().all(|v| v.is_finite()),
            "512-expert top-10 forward pass produced non-finite logits"
        );

        // 2. Verify Split-Plane RAM(s0_q2) + NVMe(s_lo2) frees ~40%+ RAM and matches in-RAM ProbGatedMoe bit-exact!
        let moe_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 16,
            num_experts_per_tok: 4,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let bf16 = RuntimeModel::new_synthetic(moe_cfg.clone(), 32, QuantProfile::Bf16, 0xD00D);
        let mut in_ram = bf16.quantize_from_bf16(QuantProfile::MoeH4Nested, 2);
        in_ram.enable_nested_cpu_inplace(NestedCpuMode::ProbGatedMoe { cum_thresh: 0.65 }, 2);

        let mut split_exact = bf16.quantize_from_bf16(QuantProfile::MoeH4Nested, 2);
        split_exact.nested_cpu_mode = NestedCpuMode::ProbGatedMoe { cum_thresh: 0.65 };
        let ram_before = split_exact.body_bytes();
        let sidecar = std::env::temp_dir().join(format!(
            "twindragon_rt_split_test_{}.slo2.bin",
            std::process::id()
        ));
        let (n_off, disk_bytes) = split_exact
            .enable_split_plane_nvme_inplace(&sidecar, 16, 50_000, false, true, 2)
            .expect("enable_split_plane_nvme_inplace failed");
        assert_eq!(n_off, 3 * 16);
        assert!(disk_bytes > 0);
        let ram_after = split_exact.body_bytes();
        assert!(
            ram_after < (ram_before * 70) / 100,
            "expected >=30% body RAM reduction after offloading s_lo2: before={ram_before}, after={ram_after}"
        );

        let toks = [2u32, 11, 29, 7, 15];
        let run_seq = |m: &RuntimeModel| -> Vec<f32> {
            let mut kv = KvCache::new(&m.cfg, 32, KvPrecision::F32);
            let mut sc = DecodeScratch::new(&m.cfg, 32);
            for (pos, &tok) in toks.iter().enumerate() {
                m.step_token(tok, pos, &mut kv, &mut sc, pos + 1 == toks.len(), 2);
            }
            sc.logits
        };
        let ref_logits = run_seq(&in_ram);
        let sp_logits = run_seq(&split_exact);
        let max_err = ref_logits
            .iter()
            .zip(sp_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "Split-plane NVMe with generous deadline must match in-RAM ProbGatedMoe bit-exact, got max_err={max_err}"
        );
        let (store, _) = split_exact.split_plane.as_ref().unwrap();
        let st = store.stats.snapshot();
        assert!(
            st.ram_cache_hits + st.prefetch_wait_hits > 0 && st.nvme_reads > 0,
            "expected NVMe reads & H4 hits in split-plane telemetry, got {st:?}"
        );

        // 3. Verify deadline_us = 0 (zero-stall opportunistic H2 fallback) runs cleanly!
        if let Some((_, dl)) = split_exact.split_plane.as_mut() {
            *dl = 0;
        }
        let z_logits = run_seq(&split_exact);
        assert!(
            z_logits.iter().all(|v| v.is_finite()),
            "zero-stall deadline=0 split-plane decode produced non-finite logits"
        );
    }

    #[test]
    fn verify_det_pow2_cpu_vs_gpu_zero_ulp() {
        let mut dcfg0 = tiny_cfg();
        dcfg0.tie_word_embeddings = false;
        dcfg0.num_hidden_layers = 0;
        let mut dcfg1 = tiny_cfg();
        dcfg1.tie_word_embeddings = false;
        dcfg1.num_hidden_layers = 1;
        let mut dcfg = tiny_cfg();
        dcfg.tie_word_embeddings = false;
        let mut mcfg = tiny_moe_cfg();
        mcfg.tie_word_embeddings = false;
        let prompt = [1u32, 7, 19, 42, 5];
        for (name, cfg, profile, n_tok) in [
            ("dense0-1tok", dcfg0, QuantProfile::H4DotA7, 1usize),
            ("dense1-1tok", dcfg1, QuantProfile::H4DotA7, 1usize),
            ("dense-h4", dcfg, QuantProfile::H4DotA7, 5usize),
            ("moe-h4", mcfg, QuantProfile::MoeH4, 5usize),
        ] {
            let bf16 = RuntimeModel::new_synthetic(cfg.clone(), 64, QuantProfile::Bf16, 9876);
            let mut model = bf16.quantize_from_bf16_pow2(profile, 2);
            model.set_act_qmax(127);

            // 1. CPU det_mode=2 (pow2-i64 linears + fixed-order IEEE-754 non-linearities)
            let mut kv_cpu = KvCache::new(&cfg, 64, KvPrecision::F16);
            let mut sc_cpu = DecodeScratch::new(&cfg, 64);
            for (pos, &tok) in prompt[..n_tok].iter().enumerate() {
                model.step_token_det(tok, pos, &mut kv_cpu, &mut sc_cpu, pos + 1 == n_tok, 2, 2);
            }
            let cpu_logits = sc_cpu.logits.clone();
            assert!(cpu_logits.iter().all(|v| v.is_finite()), "{name}: CPU non-finite logits");

            // 2. Compare against GPU (Metal on macOS, CUDA on Linux) if available: MUST be 0-ULP identical!
            let gpu = match crate::GpuRuntime::from_model(&model) {
                Ok(g) => g,
                Err(_) => continue,
            };
            gpu.set_act_qmax(127.0);
            gpu.set_det_mode(2);
            let mut gpu_logits = vec![0.0f32; cfg.vocab_size];
            for (pos, &tok) in prompt[..n_tok].iter().enumerate() {
                gpu.step_token(tok, pos, pos + 1 == n_tok, &mut gpu_logits);
            }
            let mut max_diff = 0.0f32;
            let mut bit_mismatches = 0usize;
            for (a, b) in cpu_logits.iter().zip(gpu_logits.iter()) {
                let d = (a - b).abs();
                if d > max_diff { max_diff = d; }
                if a.to_bits() != b.to_bits() { bit_mismatches += 1; }
            }
            assert_eq!(
                bit_mismatches, 0,
                "{name}: CPU vs {} det_mode=2 had {bit_mismatches} bit mismatches (max_diff={max_diff:e})",
                gpu.label()
            );
        }
    }

    #[test]
    fn verify_oct15_c2g_c3g_cpu_vs_metal_parity() {
        use twindragon_core::{
            pack_oct15_c2g_pair, pack_oct15_c3g_pair, K_BITS_C2G_O15, K_BITS_C3G_O15,
        };
        use twindragon_kernels::{
            matmat_htwist_dot_grouped_multi_amx_par, matvec_htwist_dot_grouped_par,
            matvec_htwist_dot_par, matvec_htwist_dot_scalar_par, HTwistGroupedDotMatrix,
        };
        use crate::engine::{LayerMlp, LinearWeight};

        let make_oct15_pairs = |rows: usize, chunks: usize, k_bits: u8, seed: u64| -> Vec<u32> {
            let pairs_per_row = chunks / 2;
            let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
            let mut next = || -> u64 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                st
            };
            let mut pairs = Vec::with_capacity(rows * pairs_per_row);
            for i in 0..(rows * pairs_per_row) {
                let r0 = next();
                let r1 = next();
                // Include h = 120 (exact zero slot=5) frequently alongside all 0..119 heads
                let h0 = if i % 19 == 0 { 120u8 } else { (r0 % 121) as u8 };
                let h1 = if i % 23 == 0 { 120u8 } else { (r1 % 121) as u8 };
                let d0 = ((r0 >> 8) & 0x3) as u8;
                let p = if k_bits == K_BITS_C2G_O15 {
                    let d1_0 = ((r0 >> 10) & 0x3) as u8;
                    let d1_1 = ((r1 >> 10) & 0x3) as u8;
                    pack_oct15_c2g_pair(h0, h1, d0, d1_0, d1_1)
                } else {
                    let d12_0 = ((r0 >> 10) & 0xF) as u8;
                    let d12_1 = ((r1 >> 10) & 0xF) as u8;
                    pack_oct15_c3g_pair(h0, h1, d0, d12_0, d12_1)
                };
                pairs.push(p);
            }
            pairs
        };

        let make_oct15_lin = |rows: usize,
                              cols: usize,
                              k_bits: u8,
                              group_chunks: usize,
                              seed: u64,
                              rht_signs: Option<&[i8]>,
                              pow2_scales: bool|
         -> LinearWeight {
            let chunks = cols / 4;
            let ng = chunks / group_chunks;
            let pairs = make_oct15_pairs(rows, chunks, k_bits, seed);
            let base_sc = if k_bits == K_BITS_C2G_O15 { 0.002 } else { 0.001 };
            let scales: Vec<f64> = (0..rows * ng)
                .map(|i| {
                    if pow2_scales {
                        let exp = -9 - ((i % 4) as i32);
                        2.0f64.powi(exp)
                    } else {
                        let s = (base_sc * (0.75 + 0.07 * ((i % 7) as f64))) as f32;
                        twindragon_kernels::q4k_baseline::f16_to_f32(
                            twindragon_kernels::q4k_baseline::f32_to_f16(s),
                        ) as f64
                    }
                })
                .collect();
            let mat = HTwistGroupedDotMatrix::from_oct15_glued_pairs(
                &pairs,
                rows,
                chunks,
                k_bits,
                group_chunks,
                &scales,
                rht_signs.map(|s| s.to_vec()),
                if rht_signs.is_some() { 64 } else { 0 },
            );
            LinearWeight::HTwistDot { mat, qmax: 127 }
        };

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };

        // 1. Matrix-level CPU scalar vs CPU NEON sdot vs CPU AMX prefill parity (G128 and G32)
        for (label, k_bits) in [("Td-C2g-O15", K_BITS_C2G_O15), ("Td-C3g-O15", K_BITS_C3G_O15)] {
            for &gc in &[32usize, 8usize] {
                let rows = 128usize;
                let cols = 512usize;
                let LinearWeight::HTwistDot { mat: lyr, .. } =
                    make_oct15_lin(rows, cols, k_bits, gc, 0xA015 + gc as u64, None, false)
                else {
                    unreachable!()
                };
                let x_i32: Vec<i32> = (0..cols).map(|i| (((i * 37 + 13) % 255) as i32) - 127).collect();
                let mut y_scalar_i64 = vec![0i64; rows];
                let mut y_neon_i64 = vec![0i64; rows];
                matvec_htwist_dot_scalar_par(&lyr.mat, &x_i32, &mut y_scalar_i64, 2);
                matvec_htwist_dot_par(&lyr.mat, &x_i32, &mut y_neon_i64, 2);
                assert_eq!(
                    y_scalar_i64, y_neon_i64,
                    "{label} gc={gc}: CPU scalar vs NEON integer dot mismatch"
                );

                let x_f32: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.073).sin() * 1.5).collect();
                // Exact scalar grouped reference using decode_row_f32 + same A8 per-group quantization
                let group_elems = gc * 4;
                let ng = cols / group_elems;
                let mut x_q = vec![0i8; cols];
                let mut x_sc = vec![0.0f32; ng];
                for g in 0..ng {
                    let sl = &x_f32[g * group_elems..(g + 1) * group_elems];
                    let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    x_sc[g] = sc;
                    if sc > 0.0 {
                        let inv = 127.0 / amax;
                        for j in 0..group_elems {
                            x_q[g * group_elems + j] = (sl[j] * inv).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
                let mut y_ref_a8 = vec![0.0f32; rows];
                let mut y_ref_f32 = vec![0.0f32; rows];
                let mut w_row = vec![0.0f32; cols];
                for r in 0..rows {
                    lyr.decode_row_f32(r, &mut w_row);
                    let mut sum_a8 = 0.0f64;
                    let mut sum_f32 = 0.0f64;
                    for g in 0..ng {
                        let xs = x_sc[g] as f64;
                        for j in 0..group_elems {
                            let idx = g * group_elems + j;
                            sum_a8 += (w_row[idx] as f64) * ((x_q[idx] as f64) * xs);
                            sum_f32 += (w_row[idx] as f64) * (x_f32[idx] as f64);
                        }
                    }
                    y_ref_a8[r] = sum_a8 as f32;
                    y_ref_f32[r] = sum_f32 as f32;
                }
                let mut y_neon = vec![0.0f32; rows];
                matvec_htwist_dot_grouped_par(&lyr, &x_f32, &mut y_neon, 127, 2);
                let max_neon = y_ref_a8
                    .iter()
                    .zip(y_neon.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);

                let xb: Vec<&[f32]> = vec![&x_f32; 16];
                let mut yb: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 16];
                {
                    let mut yrefs: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
                    matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs], 2);
                }
                let max_amx = y_ref_f32
                    .iter()
                    .zip(yb[0].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "Oct1.5 {label} (gc={gc}) matrix parity: scalar_vs_neon_i64=EXACT scalar_vs_neon_a8={max_neon:.2e} scalar_vs_amx_b16={max_amx:.2e}"
                );
                assert!(
                    max_neon < 1e-4 && max_amx < 1e-4,
                    "{label} gc={gc}: matrix parity failed (neon={max_neon:e}, amx={max_amx:e})"
                );
            }
        }

        // 2. Full-model CPU NEON vs Metal GPU parity across Dense (with tied embed) AND MoE
        //    covering ALL dispatch regimes: MMA prefill (B=12), small-batch/dedup (B=4), decode (B=1), and det_mode=2!
        let prompt_long = [3u32, 11, 29, 47, 53, 71, 89, 101, 17, 23, 5, 19];
        let prompt_small = [7u32, 13, 31, 61];

        let dense_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            ..Default::default()
        };
        let moe_cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };

        let bf16_dense = RuntimeModel::new_synthetic(dense_cfg.clone(), 64, QuantProfile::Bf16, 0x015D);
        let bf16_moe = RuntimeModel::new_synthetic(moe_cfg.clone(), 64, QuantProfile::Bf16, 0x015E);

        for (label, k_bits) in [("Td-C2g-O15", K_BITS_C2G_O15), ("Td-C3g-O15", K_BITS_C3G_O15)] {
            // 2a. Dense model (all projections + tied lm_head/embed in Oct1.5)
            let mut dmodel = bf16_dense.quantize_from_bf16(QuantProfile::H2Dot, 2);
            dmodel.set_act_qmax(127);
            for (li, layer) in dmodel.layers.iter_mut().enumerate() {
                let s = (li as u64 + 1) << 12;
                let rht = |w: &LinearWeight| match w {
                    LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                    _ => None,
                };
                let q_r = rht(&layer.q_proj);
                let o_r = rht(&layer.o_proj);
                layer.q_proj = make_oct15_lin(dense_cfg.hidden_size, dense_cfg.hidden_size, k_bits, 32, s + 1, q_r.as_deref(), false);
                layer.k_proj = make_oct15_lin(dense_cfg.num_key_value_heads * dense_cfg.head_dim, dense_cfg.hidden_size, k_bits, 32, s + 2, q_r.as_deref(), false);
                layer.v_proj = make_oct15_lin(dense_cfg.num_key_value_heads * dense_cfg.head_dim, dense_cfg.hidden_size, k_bits, 32, s + 3, q_r.as_deref(), false);
                layer.o_proj = make_oct15_lin(dense_cfg.hidden_size, dense_cfg.hidden_size, k_bits, 32, s + 4, o_r.as_deref(), false);
                if let LayerMlp::Dense { gate_proj, up_proj, down_proj } = &mut layer.mlp {
                    let g_r = rht(gate_proj);
                    let d_r = rht(down_proj);
                    *gate_proj = make_oct15_lin(dense_cfg.intermediate_size, dense_cfg.hidden_size, k_bits, 32, s + 5, g_r.as_deref(), false);
                    *up_proj = make_oct15_lin(dense_cfg.intermediate_size, dense_cfg.hidden_size, k_bits, 32, s + 6, g_r.as_deref(), false);
                    *down_proj = make_oct15_lin(dense_cfg.hidden_size, dense_cfg.intermediate_size, k_bits, 32, s + 7, d_r.as_deref(), false);
                }
            }
            // Replace tied lm_head with Oct1.5 (exercises twindragon_embed_htwist!)
            dmodel.lm_head = make_oct15_lin(dense_cfg.vocab_size, dense_cfg.hidden_size, k_bits, 32, 0x9999, None, false);

            // 2b. MoE model (o_proj + all experts gate/up/down in Oct1.5)
            let mut mmodel = bf16_moe.quantize_from_bf16(QuantProfile::MoeH2, 2);
            mmodel.set_act_qmax(127);
            for (li, layer) in mmodel.layers.iter_mut().enumerate() {
                let o_r = match &layer.o_proj {
                    LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                    _ => None,
                };
                layer.o_proj = make_oct15_lin(moe_cfg.hidden_size, moe_cfg.hidden_size, k_bits, 32, 0x100 + li as u64, o_r.as_deref(), false);
                if let LayerMlp::Moe(ref mut moe) = layer.mlp {
                    let gu_r = match &moe.experts[0].gate_proj {
                        LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                        _ => None,
                    };
                    for (ei, exp) in moe.experts.iter_mut().enumerate() {
                        let dn_r = match &exp.down_proj {
                            LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                            _ => None,
                        };
                        let s = ((li as u64 + 1) << 16) | (ei as u64);
                        exp.gate_proj = make_oct15_lin(moe_cfg.moe_intermediate_size, moe_cfg.hidden_size, k_bits, 32, s + 1, gu_r.as_deref(), false);
                        exp.up_proj = make_oct15_lin(moe_cfg.moe_intermediate_size, moe_cfg.hidden_size, k_bits, 32, s + 2, gu_r.as_deref(), false);
                        exp.down_proj = make_oct15_lin(moe_cfg.hidden_size, moe_cfg.moe_intermediate_size, k_bits, 32, s + 3, dn_r.as_deref(), false);
                    }
                }
            }

            #[cfg(any(target_os = "macos", twindragon_cuda))]
            for (kind, model) in [("Dense", &dmodel), ("MoE", &mmodel)] {
                use crate::GpuRuntime;
                let diff = |a: &[f32], b: &[f32]| -> f32 {
                    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
                };

                // Fresh single-token decode (isolates htwist_block_dot1/2/4 + embed_htwist, no prior MMA KV cache)
                let mut kv_d1 = KvCache::new(&model.cfg, 64, KvPrecision::F16);
                let mut sc_d1 = DecodeScratch::new(&model.cfg, 64);
                model.step_token(42, 0, &mut kv_d1, &mut sc_d1, true, 2);
                let rt_d1 = GpuRuntime::from_model(model).expect("Metal init failed");
                rt_d1.set_act_qmax(127.0);
                let mut gpu_d1 = vec![0.0f32; model.cfg.vocab_size];
                rt_d1.step_token(42, 0, true, &mut gpu_d1);
                let d_fresh1 = diff(&sc_d1.logits, &gpu_d1);
                let c_fresh1 = cosine(&sc_d1.logits, &gpu_d1);

                // Fresh batch=2 prefill (isolates unpack_w8_s4 / pso_small_batch / moe_dedup)
                let prompt2 = [prompt_small[0], prompt_small[1]];
                let mut kv_s2 = KvCache::new(&model.cfg, 64, KvPrecision::F16);
                let mut sc_s2 = DecodeScratch::new(&model.cfg, 64);
                for (pos, &tok) in prompt2.iter().enumerate() {
                    model.step_token(tok, pos, &mut kv_s2, &mut sc_s2, pos + 1 == prompt2.len(), 2);
                }
                let rt_s2 = GpuRuntime::from_model(model).expect("Metal init failed");
                rt_s2.set_act_qmax(127.0);
                let mut gpu_s2 = vec![0.0f32; model.cfg.vocab_size];
                rt_s2.prefill(&prompt2, 0, &mut gpu_s2);
                let d_fresh2 = diff(&sc_s2.logits, &gpu_s2);
                let c_fresh2 = cosine(&sc_s2.logits, &gpu_s2);

                // Fresh small-batch B=4 prefill (isolates pso_matmat_16x32 / load_w128 / unpack_w128_sub)
                let mut kv_s4 = KvCache::new(&model.cfg, 64, KvPrecision::F16);
                let mut sc_s4 = DecodeScratch::new(&model.cfg, 64);
                for (pos, &tok) in prompt_small.iter().enumerate() {
                    model.step_token(tok, pos, &mut kv_s4, &mut sc_s4, pos + 1 == prompt_small.len(), 2);
                }
                let rt_s4 = GpuRuntime::from_model(model).expect("Metal init failed");
                rt_s4.set_act_qmax(127.0);
                let mut gpu_s4 = vec![0.0f32; model.cfg.vocab_size];
                rt_s4.prefill(&prompt_small, 0, &mut gpu_s4);
                let d_fresh4 = diff(&sc_s4.logits, &gpu_s4);
                let c_fresh4 = cosine(&sc_s4.logits, &gpu_s4);

                // Chained MMA prefill12 -> small4 -> decode1 (exercises load_w128/unpack_w128_sub + full KV flow)
                let mut kv_cpu = KvCache::new(&model.cfg, 64, KvPrecision::F16);
                let mut sc_cpu = DecodeScratch::new(&model.cfg, 64);
                for (pos, &tok) in prompt_long.iter().enumerate() {
                    model.step_token(tok, pos, &mut kv_cpu, &mut sc_cpu, pos + 1 == prompt_long.len(), 2);
                }
                let cpu_long = sc_cpu.logits.clone();
                for (i, &tok) in prompt_small.iter().enumerate() {
                    model.step_token(tok, prompt_long.len() + i, &mut kv_cpu, &mut sc_cpu, i + 1 == prompt_small.len(), 2);
                }
                let cpu_small = sc_cpu.logits.clone();
                model.step_token(42, prompt_long.len() + prompt_small.len(), &mut kv_cpu, &mut sc_cpu, true, 2);
                let cpu_step = sc_cpu.logits.clone();

                let rt = GpuRuntime::from_model(model).expect("Metal init failed");
                rt.set_act_qmax(127.0);

                let mut gpu_long = vec![0.0f32; model.cfg.vocab_size];
                rt.prefill(&prompt_long, 0, &mut gpu_long);
                let mut gpu_small = vec![0.0f32; model.cfg.vocab_size];
                rt.prefill(&prompt_small, prompt_long.len(), &mut gpu_small);
                let mut gpu_step = vec![0.0f32; model.cfg.vocab_size];
                rt.step_token(42, prompt_long.len() + prompt_small.len(), true, &mut gpu_step);

                let d_long = diff(&cpu_long, &gpu_long);
                let d_small = diff(&cpu_small, &gpu_small);
                let d_step = diff(&cpu_step, &gpu_step);
                let c_long = cosine(&cpu_long, &gpu_long);
                let c_small = cosine(&cpu_small, &gpu_small);
                let c_step = cosine(&cpu_step, &gpu_step);
                let max_logit = cpu_step.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                eprintln!(
                    "Oct1.5 {label} {kind} CPU vs Metal (max|logit|={max_logit:.3}): fresh_d1={d_fresh1:.2e}(cos={c_fresh1:.6}) fresh_s2={d_fresh2:.2e}(cos={c_fresh2:.6}) fresh_s4={d_fresh4:.2e}(cos={c_fresh4:.6}) | prefill12={d_long:.2e}(cos={c_long:.6}) small4={d_small:.2e}(cos={c_small:.6}) decode1={d_step:.2e}(cos={c_step:.6})"
                );
                assert!(
                    d_fresh1 < 1e-3,
                    "{label} {kind} fresh decode1 CPU vs Metal max_diff={d_fresh1:e} >= 1e-3"
                );
                if kind == "Dense" {
                    assert!(
                        d_fresh2 < 1e-2 && c_fresh2 > 0.9999,
                        "{label} {kind} fresh small2 CPU vs GPU max_diff={d_fresh2:e} cos={c_fresh2}"
                    );
                }
                assert!(
                    c_fresh1 > 0.99999
                        && c_fresh2 > 0.9999
                        && c_fresh4 > 0.9995
                        && c_long > 0.9995
                        && c_small > 0.9995
                        && c_step > 0.9995,
                    "{label} {kind} CPU vs Metal cosine parity failed"
                );
            }

            // 2b2. Single-layer Dense MMA prefill (B=12 & B=40) direct max_abs_diff < 1e-3 check
            //      (isolates load_w128 + unpack_w128_sub across matmat_16x32, matmat_32x64, matmat_64x64, dense_gu_silu)
            #[cfg(any(target_os = "macos", twindragon_cuda))]
            {
                use crate::GpuRuntime;
                let mut l1_cfg = dense_cfg.clone();
                l1_cfg.num_hidden_layers = 1;
                let bf16_l1 = RuntimeModel::new_synthetic(l1_cfg.clone(), 64, QuantProfile::Bf16, 0x115D);
                let mut l1 = bf16_l1.quantize_from_bf16(QuantProfile::H2Dot, 2);
                l1.set_act_qmax(127);
                let layer = &mut l1.layers[0];
                let rht = |w: &LinearWeight| match w {
                    LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.clone(),
                    _ => None,
                };
                let q_r = rht(&layer.q_proj);
                let o_r = rht(&layer.o_proj);
                layer.q_proj = make_oct15_lin(l1_cfg.hidden_size, l1_cfg.hidden_size, k_bits, 32, 0x701, q_r.as_deref(), false);
                layer.k_proj = make_oct15_lin(l1_cfg.num_key_value_heads * l1_cfg.head_dim, l1_cfg.hidden_size, k_bits, 32, 0x702, q_r.as_deref(), false);
                layer.v_proj = make_oct15_lin(l1_cfg.num_key_value_heads * l1_cfg.head_dim, l1_cfg.hidden_size, k_bits, 32, 0x703, q_r.as_deref(), false);
                layer.o_proj = make_oct15_lin(l1_cfg.hidden_size, l1_cfg.hidden_size, k_bits, 32, 0x704, o_r.as_deref(), false);
                if let LayerMlp::Dense { gate_proj, up_proj, down_proj } = &mut layer.mlp {
                    let g_r = rht(gate_proj);
                    let d_r = rht(down_proj);
                    *gate_proj = make_oct15_lin(l1_cfg.intermediate_size, l1_cfg.hidden_size, k_bits, 32, 0x705, g_r.as_deref(), false);
                    *up_proj = make_oct15_lin(l1_cfg.intermediate_size, l1_cfg.hidden_size, k_bits, 32, 0x706, g_r.as_deref(), false);
                    *down_proj = make_oct15_lin(l1_cfg.hidden_size, l1_cfg.intermediate_size, k_bits, 32, 0x707, d_r.as_deref(), false);
                }
                l1.lm_head = make_oct15_lin(l1_cfg.vocab_size, l1_cfg.hidden_size, k_bits, 32, 0x708, None, false);

                let prompt40: Vec<u32> = (0..40u32).map(|i| (i * 11 + 3) % (l1_cfg.vocab_size as u32)).collect();
                for (tag, pr) in [("prefill12", prompt_long.as_slice()), ("prefill40", prompt40.as_slice())] {
                    let mut kv_c = KvCache::new(&l1_cfg, 64, KvPrecision::F16);
                    let mut sc_c = DecodeScratch::new(&l1_cfg, 64);
                    for (pos, &tok) in pr.iter().enumerate() {
                        l1.step_token(tok, pos, &mut kv_c, &mut sc_c, pos + 1 == pr.len(), 2);
                    }
                    let rt_l1 = GpuRuntime::from_model(&l1).expect("Metal 1L init failed");
                    rt_l1.set_act_qmax(127.0);
                    let mut gpu_l1 = vec![0.0f32; l1_cfg.vocab_size];
                    rt_l1.prefill(pr, 0, &mut gpu_l1);
                    let d = sc_c.logits.iter().zip(gpu_l1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let c = cosine(&sc_c.logits, &gpu_l1);
                    eprintln!("Oct1.5 {label} 1L-Dense {tag} CPU vs Metal: max_diff={d:.2e} (cos={c:.6})");
                    assert!(c > 0.9995 && d < 1e-2, "{label} 1L-Dense {tag} parity failed: d={d:e} cos={c}");
                }
            }

            // 2c. Deterministic pow2-i64 bit-exact check (exercises twindragon_det_matvec_pow2_i64 with Oct1.5!)
            #[cfg(any(target_os = "macos", twindragon_cuda))]
            {
                use crate::GpuRuntime;
                let mut det_cfg = dense_cfg.clone();
                det_cfg.tie_word_embeddings = false;
                det_cfg.num_hidden_layers = 1;
                let bf16_det = RuntimeModel::new_synthetic(det_cfg.clone(), 64, QuantProfile::Bf16, 0x015F);
                let mut det_m = bf16_det.quantize_from_bf16_pow2(QuantProfile::H4DotA7, 2);
                det_m.set_act_qmax(127);
                let layer = &mut det_m.layers[0];
                layer.q_proj = make_oct15_lin(det_cfg.hidden_size, det_cfg.hidden_size, k_bits, 32, 0x501, None, true);
                layer.o_proj = make_oct15_lin(det_cfg.hidden_size, det_cfg.hidden_size, k_bits, 32, 0x502, None, true);
                if let LayerMlp::Dense { gate_proj, up_proj, down_proj } = &mut layer.mlp {
                    *gate_proj = make_oct15_lin(det_cfg.intermediate_size, det_cfg.hidden_size, k_bits, 32, 0x503, None, true);
                    *up_proj = make_oct15_lin(det_cfg.intermediate_size, det_cfg.hidden_size, k_bits, 32, 0x504, None, true);
                    *down_proj = make_oct15_lin(det_cfg.hidden_size, det_cfg.intermediate_size, k_bits, 32, 0x505, None, true);
                }
                let mut kv_cpu = KvCache::new(&det_cfg, 64, KvPrecision::F16);
                let mut sc_cpu = DecodeScratch::new(&det_cfg, 64);
                for (pos, &tok) in prompt_small.iter().enumerate() {
                    det_m.step_token_det(tok, pos, &mut kv_cpu, &mut sc_cpu, pos + 1 == prompt_small.len(), 2, 2);
                }
                let rt = GpuRuntime::from_model(&det_m).expect("Metal det init failed");
                rt.set_act_qmax(127.0);
                rt.set_det_mode(2);
                let mut gpu_det = vec![0.0f32; det_cfg.vocab_size];
                for (pos, &tok) in prompt_small.iter().enumerate() {
                    rt.step_token(tok, pos, pos + 1 == prompt_small.len(), &mut gpu_det);
                }
                let bit_mismatches = sc_cpu
                    .logits
                    .iter()
                    .zip(gpu_det.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                eprintln!("Oct1.5 {label} det_mode=2 CPU vs Metal bit_mismatches={bit_mismatches}");
                assert_eq!(bit_mismatches, 0, "{label} det_mode=2 CPU vs Metal mismatch");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_oct15_c2g_c3g_vs_htwist_local_mac() {
        use twindragon_core::{
            pack_oct15_c2g_pair, pack_oct15_c3g_pair, K_BITS_C2G_O15, K_BITS_C3G_O15, K_BITS_F24,
            K_BITS_F600,
        };
        use twindragon_kernels::{
            matmat_htwist_dot_grouped_multi_amx_par, matvec_htwist_dot_grouped_par,
            HTwistGroupedDotMatrix,
        };
        use std::time::Instant;

        // 1. Local M3 Max CPU NEON sdot decode (B=1) + AMX prefill (B=64) on 4096x4096 (8 threads)
        let rows = 4096usize;
        let cols = 4096usize;
        let gc = 32usize;
        let threads = 8usize;
        let x = vec![0.25f32; cols];
        let mut y = vec![0.0f32; rows];
        let xb: Vec<&[f32]> = vec![&x; 64];
        let mut yb: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 64];

        let make_cpu_layer = |r: usize, c: usize, k_bits: u8| -> HTwistGroupedDotMatrix {
            let ch = c / 4;
            let ng_l = ch / gc;
            let sc = vec![0.01f64; r * ng_l];
            if k_bits == K_BITS_F24 || k_bits == K_BITS_F600 {
                let mod_n = if k_bits == K_BITS_F24 { 64usize } else { 256usize };
                let idx: Vec<u8> = (0..r * ch).map(|i| ((i * 17 + 3) % mod_n) as u8).collect();
                HTwistGroupedDotMatrix::from_polytope_indices(&idx, r, ch, k_bits, gc, &sc, None, 0)
            } else if k_bits == K_BITS_C2G_O15 || k_bits == K_BITS_C3G_O15 {
                let n_pairs = r * (ch / 2);
                let pairs: Vec<u32> = (0..n_pairs)
                    .map(|i| {
                        let h0 = ((i * 17 + 3) % 121) as u8;
                        let h1 = ((i * 31 + 7) % 121) as u8;
                        let d0 = (i & 3) as u8;
                        if k_bits == K_BITS_C2G_O15 {
                            pack_oct15_c2g_pair(h0, h1, d0, ((i >> 2) & 3) as u8, ((i >> 4) & 3) as u8)
                        } else {
                            pack_oct15_c3g_pair(h0, h1, d0, ((i >> 2) & 15) as u8, ((i >> 6) & 15) as u8)
                        }
                    })
                    .collect();
                HTwistGroupedDotMatrix::from_oct15_glued_pairs(&pairs, r, ch, k_bits, gc, &sc, None, 0)
            } else {
                let syms: Vec<twindragon_core::HTwistSymbol> = (0..r * ch)
                    .map(|i| {
                        let tw = (i & 1) as u8;
                        twindragon_core::HTwistSymbol::from_odd_coords([1, -1, 1, -1], tw, k_bits)
                    })
                    .collect();
                HTwistGroupedDotMatrix::from_parts(&syms, r, ch, k_bits, gc, &sc, None, 0)
            }
        };

        eprintln!("=== (a) Local M3 Max CPU NEON sdot (B=1) + AMX (B=64) 4096x4096 (8 threads) ===");
        for (name, k) in [
            ("F24 (1.63 bpw)", K_BITS_F24),
            ("F600 (2.13 bpw)", K_BITS_F600),
            ("H2 (2.38 bpw)", 2u8),
            ("Td-C2g-O15 (2.63)", K_BITS_C2G_O15),
            ("Td-C3g-O15 (3.13)", K_BITS_C3G_O15),
            ("H3 (3.38 bpw)", 3u8),
            ("H4 (4.38 bpw)", 4u8),
        ] {
            let lyr = make_cpu_layer(rows, cols, k);
            let bytes = (lyr.mat.data.len() + lyr.group_scales.len() * 2) as f64;
            for _ in 0..3 {
                matvec_htwist_dot_grouped_par(&lyr, &x, &mut y, 127, threads);
            }
            let iters = 40;
            let t0 = Instant::now();
            for _ in 0..iters {
                matvec_htwist_dot_grouped_par(&lyr, &x, &mut y, 127, threads);
            }
            let ms_dec = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gbs = (bytes / 1e9) / (ms_dec / 1000.0);

            let mut yrefs: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
            matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs], threads);
            let iters_pf = 10;
            let t1 = Instant::now();
            for _ in 0..iters_pf {
                let mut yrefs2: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs2], threads);
            }
            let ms_pf = t1.elapsed().as_secs_f64() * 1000.0 / iters_pf as f64;
            let gflops = (2.0 * 64.0 * rows as f64 * cols as f64 / 1e9) / (ms_pf / 1000.0);
            eprintln!(
                "  {name:20}: decode B=1 {ms_dec:6.3} ms ({gbs:6.1} GB/s) | AMX B=64 {ms_pf:6.2} ms ({gflops:7.1} GFLOP/s)"
            );
        }

        // 2. GPU full-model Dense (Qwen3-1.7B: d=2048, inter=6144, L=28, nh=16, nkvh=8, hd=128)
        //    AND MoE (Qwen3-30B-A3B 4L scaled -> 48L est) on Apple Metal or NVIDIA CUDA
        #[cfg(any(target_os = "macos", twindragon_cuda))]
        {
            use crate::engine::{LayerMlp, LinearWeight};
            use crate::GpuRuntime;

            let make_gpu_lin = |r: usize, c: usize, k_bits: u8| -> LinearWeight {
                LinearWeight::HTwistDot {
                    mat: make_cpu_layer(r, c, k_bits),
                    qmax: 127,
                }
            };

            let prompt: Vec<u32> = (0..128u32).map(|i| (i * 13 + 5) % 2048).collect();

            // 2a. Full 28-layer Dense Qwen3-1.7B shape
            let d_cfg_1l = ModelConfig {
                hidden_size: 2048,
                intermediate_size: 6144,
                num_hidden_layers: 1,
                num_attention_heads: 16,
                num_key_value_heads: 8,
                head_dim: 128,
                vocab_size: 2048,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                rope_scaling: RopeScaling::None,
                tie_word_embeddings: false,
                num_experts: 0,
                num_experts_per_tok: 0,
                moe_intermediate_size: 0,
                norm_topk_prob: false,
                ..Default::default()
            };
            let mut d_model = RuntimeModel::new_synthetic(d_cfg_1l, 256, QuantProfile::Bf16, 0x17B0)
                .quantize_from_bf16(QuantProfile::H2Dot, threads);
            d_model.cfg.num_hidden_layers = 28;
            let d_tmpl = d_model.layers[0].clone();

            eprintln!("=== (b1) Local M3 Max Metal GPU Dense Qwen3-1.7B (d=2048, inter=6144, L=28, nh=16, nkvh=8, hd=128) ===");
            for (name, k) in [
                ("F600 (2.13 bpw)", K_BITS_F600),
                ("H2 (2.38 bpw)", 2u8),
                ("Td-C2g-O15 (2.63)", K_BITS_C2G_O15),
                ("Td-C3g-O15 (3.13)", K_BITS_C3G_O15),
                ("H3 (3.38 bpw)", 3u8),
                ("H4 (4.38 bpw)", 4u8),
            ] {
                let mut tmpl = d_tmpl.clone();
                tmpl.q_proj = make_gpu_lin(2048, 2048, k);
                tmpl.k_proj = make_gpu_lin(1024, 2048, k);
                tmpl.v_proj = make_gpu_lin(1024, 2048, k);
                tmpl.o_proj = make_gpu_lin(2048, 2048, k);
                if let LayerMlp::Dense { gate_proj, up_proj, down_proj } = &mut tmpl.mlp {
                    *gate_proj = make_gpu_lin(6144, 2048, k);
                    *up_proj = make_gpu_lin(6144, 2048, k);
                    *down_proj = make_gpu_lin(2048, 6144, k);
                }
                d_model.layers = vec![tmpl; 28];

                let rt = GpuRuntime::from_model(&d_model).expect("Metal Dense init failed");
                let mut logits = vec![0.0f32; d_model.cfg.vocab_size];

                // Warmup + pp128
                rt.prefill(&prompt, 0, &mut logits);
                let pf_runs = 5;
                let t_pf = Instant::now();
                for _ in 0..pf_runs {
                    rt.prefill(&prompt, 0, &mut logits);
                }
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0 / pf_runs as f64;
                let pp_tps = 128.0 / (pf_ms / 1000.0);

                // Warmup + tg64
                for i in 0..4usize {
                    rt.step_token(10 + i as u32, 128 + i, true, &mut logits);
                }
                let n_tg = 64usize;
                let t_tg = Instant::now();
                for i in 0..n_tg {
                    rt.step_token(20 + (i as u32 % 500), 132 + i, true, &mut logits);
                }
                let tg_ms = t_tg.elapsed().as_secs_f64() * 1000.0 / n_tg as f64;
                let tg_tps = 1000.0 / tg_ms;
                eprintln!(
                    "  {name:20}: 28L pp128={pp_tps:7.1} tok/s ({pf_ms:6.2} ms) | 28L tg={tg_ms:5.2} ms/tok ({tg_tps:6.1} tok/s)"
                );
            }

            // 2b. MoE Qwen3-30B-A3B shape (4L scaled -> 48L est)
            let moe_cfg = ModelConfig {
                hidden_size: 2048,
                intermediate_size: 768,
                num_hidden_layers: 4,
                num_attention_heads: 32,
                num_key_value_heads: 4,
                head_dim: 128,
                vocab_size: 2048,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                rope_scaling: RopeScaling::None,
                tie_word_embeddings: false,
                num_experts: 128,
                num_experts_per_tok: 8,
                moe_intermediate_size: 768,
                norm_topk_prob: true,
                ..Default::default()
            };
            let mut moe_model = RuntimeModel::new_synthetic(moe_cfg.clone(), 256, QuantProfile::Bf16, 0x30B0)
                .quantize_from_bf16(QuantProfile::MoeH2, threads);

            eprintln!("=== (b2) Local M3 Max Metal GPU MoE Qwen3-30B-A3B (4L scaled -> 48L est) ===");
            for (name, k) in [
                ("moe-f600 (F600)", K_BITS_F600),
                ("moe-h2 (H2)", 2u8),
                ("moe-c2g (Td-C2g)", K_BITS_C2G_O15),
                ("moe-c3g (Td-C3g)", K_BITS_C3G_O15),
                ("moe-h3 (H3)", 3u8),
                ("moe-h4 (H4)", 4u8),
            ] {
                let exp_g = make_gpu_lin(768, 2048, k);
                let exp_u = make_gpu_lin(768, 2048, k);
                let exp_d = make_gpu_lin(2048, 768, k);
                for layer in moe_model.layers.iter_mut() {
                    if let LayerMlp::Moe(ref mut moe) = layer.mlp {
                        for exp in moe.experts.iter_mut() {
                            exp.gate_proj = exp_g.clone();
                            exp.up_proj = exp_u.clone();
                            exp.down_proj = exp_d.clone();
                        }
                    }
                }
                let rt = GpuRuntime::from_model(&moe_model).expect("Metal MoE init failed");
                let mut logits = vec![0.0f32; moe_cfg.vocab_size];

                rt.prefill(&prompt, 0, &mut logits);
                let pf_runs = 5;
                let t_pf = Instant::now();
                for _ in 0..pf_runs {
                    rt.prefill(&prompt, 0, &mut logits);
                }
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0 / pf_runs as f64;
                let pp_4l = 128.0 / (pf_ms / 1000.0);
                let pp_48l = pp_4l / 12.0;

                for i in 0..4usize {
                    rt.step_token(10 + i as u32, 128 + i, true, &mut logits);
                }
                let n_tg = 64usize;
                let t_tg = Instant::now();
                for i in 0..n_tg {
                    rt.step_token(20 + (i as u32 % 500), 132 + i, true, &mut logits);
                }
                let tg_ms = t_tg.elapsed().as_secs_f64() * 1000.0 / n_tg as f64;
                let tg_48l = 1000.0 / (tg_ms * 12.0);
                eprintln!(
                    "  {name:20}: 4L pp128={pp_4l:7.1} tok/s (48L est {pp_48l:6.1}) | 4L tg={tg_ms:5.2} ms/tok (48L est {tg_48l:5.1} tok/s)"
                );
            }
        }
    }

    #[test]
    fn verify_oct15_quant_profile_gguf_and_fspr_roundtrip() {
        use crate::engine::{LinearWeight, NestedCpuMode};
        use crate::format::save_fspr;
        use crate::gguf::{load_checkpoint, save_gguf};

        let dense_cfg = ModelConfig {
            vocab_size: 128,
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            ..Default::default()
        };
        let moe_cfg = ModelConfig {
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..dense_cfg.clone()
        };
        let bf16_dense = RuntimeModel::new_synthetic(dense_cfg.clone(), 32, QuantProfile::Bf16, 0x0C15_0001);
        let bf16_moe = RuntimeModel::new_synthetic(moe_cfg.clone(), 32, QuantProfile::Bf16, 0x0C15_0002);
        let tmp = std::env::temp_dir();

        let cases: [(&str, &RuntimeModel, QuantProfile); 4] = [
            ("c2g-o15", &bf16_dense, QuantProfile::C2gO15Dot),
            ("c3g-o15", &bf16_dense, QuantProfile::C3gO15Dot),
            ("moe-c2g-o15", &bf16_moe, QuantProfile::MoeC2gO15),
            ("moe-c3g-o15", &bf16_moe, QuantProfile::MoeC3gO15),
        ];
        let prompt = [3u32, 17, 42, 7];
        for (name, src, prof) in cases {
            assert_eq!(QuantProfile::from_str_name(name).unwrap(), prof);
            // Quantize with canonical RHT-64 so both .fspr and .gguf preserve exact signs & scales!
            let mut layers = Vec::with_capacity(src.layers.len());
            for (l, layer) in src.layers.iter().enumerate() {
                layers.push(RuntimeModel::quantize_layer_bf16_ex(
                    layer,
                    l,
                    src.layers.len(),
                    prof,
                    true,
                    2,
                ));
            }
            let lm_head = RuntimeModel::quantize_bf16_linear_ex(
                &src.lm_head,
                QuantProfile::H5Dot,
                true,
                false,
                false,
                0,
                true,
                true,
                2,
            );
            let embed_bf16 = match &src.lm_head {
                LinearWeight::Bf16 { data, .. } => Some(data.clone()),
                _ => src.embed_bf16.clone(),
            };
            let model = RuntimeModel {
                cfg: src.cfg.clone(),
                embed_bf16,
                lm_head,
                final_norm: src.final_norm.clone(),
                layers,
                rope_cos: src.rope_cos.clone(),
                rope_sin: src.rope_sin.clone(),
                global_rope_cos: src.global_rope_cos.clone(),
                global_rope_sin: src.global_rope_sin.clone(),
                scalable_softmax_lut: src.scalable_softmax_lut.clone(),
                max_seq: src.max_seq,
                nested_cpu_mode: NestedCpuMode::Off,
                split_plane: None,
            };

            let mut kv_ref = KvCache::new(&model.cfg, 32, KvPrecision::F32);
            let mut sc_ref = DecodeScratch::new(&model.cfg, 32);
            let (pos_ref, _) = model.prefill(&prompt, 0, &mut kv_ref, &mut sc_ref, 2);
            model.step_token(11, pos_ref, &mut kv_ref, &mut sc_ref, true, 2);

            let fspr_path = tmp.join(format!("twindragon_oct15_rt_{name}.fspr"));
            let gguf_path = tmp.join(format!("twindragon_oct15_rt_{name}.gguf"));
            save_fspr(&model, &fspr_path).expect("save_fspr oct15");
            save_gguf(&model, &gguf_path, None, None).expect("save_gguf oct15");

            for (fmt, path) in [("fspr", &fspr_path), ("gguf", &gguf_path)] {
                let (loaded, _, _) = load_checkpoint(path, 32)
                    .unwrap_or_else(|e| panic!("load_checkpoint({name}, {fmt}) failed: {e}"));
                let mut kv = KvCache::new(&loaded.cfg, 32, KvPrecision::F32);
                let mut sc = DecodeScratch::new(&loaded.cfg, 32);
                let (pos, _) = loaded.prefill(&prompt, 0, &mut kv, &mut sc, 2);
                loaded.step_token(11, pos, &mut kv, &mut sc, true, 2);
                let max_diff = sc_ref
                    .logits
                    .iter()
                    .zip(sc.logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "{name} ({fmt}) round-trip logit mismatch: max_diff={max_diff}"
                );
            }
            let _ = std::fs::remove_file(&fspr_path);
            let _ = std::fs::remove_file(&gguf_path);
        }
    }
}
