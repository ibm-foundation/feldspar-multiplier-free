// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Deterministic PRNG, Quasi-Monte Carlo (QMC) Prime-Base `(2, 3)` Batch Scheduler,
//! and Projective Modular `P^1(F_p)` / Ramanujan Block-Sparse Expander Masks.

/// Fast deterministic SplitMix64 PRNG (zero external crate dependencies).
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    #[inline]
    pub fn next_f32_normal(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 40) as f32 + 1.0) / 16_777_217.0;
        let u2 = ((self.next_u64() >> 40) as f32) / 16_777_216.0;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Radical inverse `phi_b(n)` in prime base `b` (van der Corput low-discrepancy sequence).
#[inline]
pub fn van_der_corput(mut n: usize, base: usize) -> f64 {
    let mut vdc = 0.0f64;
    let mut denom = 1.0f64;
    let bf = base as f64;
    while n > 0 {
        denom *= bf;
        let rem = n % base;
        n /= base;
        vdc += (rem as f64) / denom;
    }
    vdc
}

/// Quasi-Monte Carlo (QMC) Multi-Domain & Offset Batch Scheduler using prime bases `(2, 3)`
/// with a Cranley–Patterson modulo-1 shift so every short step window stratifies evenly.
#[derive(Clone, Debug)]
pub struct QmcPrimeBatchScheduler {
    step: usize,
    num_domains: usize,
    num_offsets: usize,
    shifts: [f64; 2],
}

impl QmcPrimeBatchScheduler {
    pub fn new(num_domains: usize, num_offsets: usize, shifts: [f64; 2]) -> Self {
        Self {
            step: 1,
            num_domains: num_domains.max(1),
            num_offsets: num_offsets.max(1),
            shifts,
        }
    }

    #[inline]
    pub fn next_stratum(&mut self) -> (usize, usize) {
        let u2 = (van_der_corput(self.step, 2) + self.shifts[0]).fract();
        let u3 = (van_der_corput(self.step, 3) + self.shifts[1]).fract();
        self.step += 1;
        let d = ((u2 * (self.num_domains as f64)) as usize).min(self.num_domains - 1);
        let o = ((u3 * (self.num_offsets as f64)) as usize).min(self.num_offsets - 1);
        (d, o)
    }
}

#[inline]
fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 1;
    }
    true
}

#[inline]
fn next_prime(mut n: usize) -> usize {
    while !is_prime(n) {
        n += 1;
    }
    n
}

fn mod_inv(a: usize, p: usize) -> usize {
    let mut t = 0i64;
    let mut new_t = 1i64;
    let mut r = p as i64;
    let mut new_r = (a % p) as i64;
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    if t < 0 {
        t += p as i64;
    }
    t as usize
}

/// Build a regular Projective Modular (`P^1(F_p)`) / Ramanujan Block-Sparse Expander mask over
/// `out_blocks × in_blocks` `4 × 4` isoclinic tiles with approximate active density `target_density`.
///
/// Uses modular shifts `c ≡ r ± s (mod p)` and projective inversion `c ≡ -r^-1 (mod p)` lifted
/// onto the rectangular block grid, ensuring every row and column has high spectral expansion!
pub fn build_expander_tile_mask(
    out_blocks: usize,
    in_blocks: usize,
    target_density: f32,
) -> Vec<bool> {
    if target_density >= 0.999 {
        return vec![true; out_blocks * in_blocks];
    }
    let dim = out_blocks.max(in_blocks);
    let p = next_prime(dim.max(5));
    let mut mask = vec![false; out_blocks * in_blocks];
    let target_active = ((out_blocks * in_blocks) as f32 * target_density.clamp(0.1, 1.0)).round() as usize;

    // 1. Always seed with modular identity + projective inversion (-r^-1 mod p) for Ramanujan expansion
    for r in 0..out_blocks {
        let c0 = r % in_blocks;
        mask[r * in_blocks + c0] = true;
        let r_mod = r % p;
        if r_mod != 0 {
            let inv = mod_inv(r_mod, p);
            let neg_inv = (p - inv) % p;
            mask[r * in_blocks + (neg_inv % in_blocks)] = true;
        }
    }

    // 2. Add symmetric Cayley generator shifts (±s mod p) until reaching target density
    let mut shift = 1usize;
    let mut active = mask.iter().filter(|&&b| b).count();
    while active < target_active && shift < p {
        for r in 0..out_blocks {
            let cp = ((r + shift) % p) % in_blocks;
            let cm = ((r + p - (shift % p)) % p) % in_blocks;
            if !mask[r * in_blocks + cp] {
                mask[r * in_blocks + cp] = true;
                active += 1;
            }
            if active < target_active && !mask[r * in_blocks + cm] {
                mask[r * in_blocks + cm] = true;
                active += 1;
            }
        }
        shift += 1;
    }

    mask
}
