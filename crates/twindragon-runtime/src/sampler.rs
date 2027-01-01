// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Autoregressive Token Sampler: Greedy, Temperature, Repetition / Presence / Frequency Penalty,
//! Top-K, Top-P, Min-P.

#[derive(Clone, Debug)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

impl SamplerConfig {
    /// Returns true if no history-dependent logit penalties are active.
    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.repeat_penalty > 1.0
            || self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
    }
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    rng_state: u64,
    candidates: Vec<(u32, f32)>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self {
            cfg,
            rng_state: seed,
            candidates: Vec::new(),
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / 16_777_216.0
    }

    /// Sample the next token ID from `logits` (modifying `logits` in place for penalties/scaling).
    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        // 1. Repetition, presence, and frequency penalties over recent history
        if self.cfg.has_penalties() && !history.is_empty() {
            let rp = self.cfg.repeat_penalty;
            let pp = self.cfg.presence_penalty;
            let fp = self.cfg.frequency_penalty;

            if rp > 1.0 {
                // Deduplicated recent 64-token repetition penalty
                let start = history.len().saturating_sub(64);
                let mut seen: Vec<u32> = history[start..].to_vec();
                seen.sort_unstable();
                seen.dedup();
                for tok in seen {
                    let id = tok as usize;
                    if id < logits.len() {
                        if logits[id] > 0.0 {
                            logits[id] /= rp;
                        } else {
                            logits[id] *= rp;
                        }
                    }
                }
            }

            if pp.abs() > 1e-6 || fp.abs() > 1e-6 {
                // OpenAI presence & frequency penalty across the full history window:
                // logit[id] -= freq[id] * frequency_penalty + (freq[id] > 0) * presence_penalty
                let mut counts: Vec<(u32, u32)> = Vec::new();
                let mut sorted: Vec<u32> = history.to_vec();
                sorted.sort_unstable();
                for tok in sorted {
                    if let Some(last) = counts.last_mut() {
                        if last.0 == tok {
                            last.1 += 1;
                            continue;
                        }
                    }
                    counts.push((tok, 1));
                }
                for (tok, cnt) in counts {
                    let id = tok as usize;
                    if id < logits.len() {
                        logits[id] -= (cnt as f32) * fp + pp;
                    }
                }
            }
        }

        // 2. Greedy fast path
        if self.cfg.temperature <= 1e-6 {
            let mut best_id = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = i;
                }
            }
            return best_id as u32;
        }

        // 3. Temperature scale + Top-K / Min-P / Top-P filtering
        let inv_t = 1.0 / self.cfg.temperature;
        self.candidates.clear();
        self.candidates.reserve(logits.len());
        let mut max_l = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            let sv = v * inv_t;
            if sv > max_l {
                max_l = sv;
            }
            self.candidates.push((i as u32, sv));
        }

        let k = if self.cfg.top_k > 0 && self.cfg.top_k < self.candidates.len() {
            self.cfg.top_k
        } else {
            self.candidates.len()
        };
        if k < self.candidates.len() {
            self.candidates
                .select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            self.candidates.truncate(k);
        }
        self.candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // Softmax over top-k candidates
        let mut sum_p = 0.0f32;
        for (_, v) in &mut self.candidates {
            *v = (*v - max_l).exp();
            sum_p += *v;
        }
        let inv_sum = 1.0 / sum_p.max(1e-30);
        for (_, v) in &mut self.candidates {
            *v *= inv_sum;
        }

        // Min-P filter relative to top probability
        if self.cfg.min_p > 0.0 && !self.candidates.is_empty() {
            let thresh = self.candidates[0].1 * self.cfg.min_p;
            let mut keep = 1usize;
            while keep < self.candidates.len() && self.candidates[keep].1 >= thresh {
                keep += 1;
            }
            self.candidates.truncate(keep);
        }

        // Top-P (nucleus) truncation
        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &self.candidates {
                cum += p;
                keep += 1;
                if cum >= self.cfg.top_p {
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
        }

        // Draw from remaining distribution
        let total: f32 = self.candidates.iter().map(|&(_, p)| p).sum();
        let mut r = self.next_f32() * total;
        for &(id, p) in &self.candidates {
            r -= p;
            if r <= 0.0 {
                return id;
            }
        }
        self.candidates[0].0
    }
}
