//! Spec v4.5 EXACT inference profile — the pinned procedures, production
//! form (pinned-width dyadics in i128; integer multipliers are allowed because the
//! criterion is bit-exactness to the definition, §1). Generating reference:
//! `reference/v3/fspec3/profile.py`; this module MUST reproduce it bit for
//! bit (tests/profile_goldens.tsv, generated there: the Appendix B
//! constants and procedure outputs). The select/add fabric realization of
//! the same values is `gosper.rs`.
//!
//! Definitions (mirroring profile.py exactly):
//!   exp2(x)  = 2^n · Π_{b_k=1} c_k over the exact fractional bits of x, the
//!              running product trunc_W after each factor (the op's width)
//!              (c_k = round(2^{2^-k}·2^W_C)/2^W_C; bits deeper than K use c_K)
//!   recip(d) = seed RECIP_SEED[j] (j = 8 bits after the leading 1 of d' ∈ [1,2)),
//!              two Newton steps y ← trunc_W(y·(2 − trunc_W(d'·y))), × 2^-e
//!   rsqrt(v) = seed RSQRT_SEED[j] (j = floor(v'·64), v' ∈ [1,4)),
//!              two Newton steps y ← trunc_W(y·(3 − trunc_W(v'·trunc_W(y·y))))/2, × 2^-k
//!   softmax2 = exp2(s − max) exact, Z exact, recip(Z), products exact
//!   silu2(u) = u · recip(1 + exp2(−u))
//! trunc_W = floor to W fractional bits — the op's declared width, part of
//! its definition; activations are never truncated.


pub const W_ACC: u32 = 48;
pub const SEED_WIDTH: u32 = 16;
pub const EXP2_WIDTH: u32 = 40;
pub const EXP2_K: u32 = 64;

/// A PINNED-WIDTH dyadic m·2^e: mantissa in i128, |m| < 2^P after every
/// operation (P = `val_width()`, declared per checkpoint — arch.json
/// `val_width`, absent → 62; spec v4.6 §12 five-field vector). It is
/// NOT the
/// arch.json `acc_width` (that is the pinned procedures' trunc_W, an
/// absolute floor to W fractional bits; renorm is a relative floor to P
/// significant bits). This is the
/// in-codebook format at machine width — bounded by construction, so the
/// whole forward is fixed-width integer arithmetic (no bignum, no
/// allocation). The renormalization to P bits is an ARITHMETIC SHIFT
/// RIGHT (floor toward −∞), pinned, part of every operation's
/// definition exactly as the Newton procedures' `trunc_W` is: the model
/// is (P, W, the pinned procedures), and it is bit-reproducible.
///
/// History (2026-08-18): this was BigInt when "no truncation anywhere"
/// was read literally; widths then grew ~200 bits/layer (8 kbit by layer
/// 40 of a 3B model → ~1000x too slow, 47 GB). David: "why is there
/// BigInt anywhere in this? that seems obviously wrong". Correct: the
/// format is bounded; the emission width is the pin.
pub const PREC_MAX: u32 = 62;      // capacity cap: i128 mul needs 2P < 127, and the
                                   // engine wide path pins P + 32-bit guard <= 95
pub const VAL_WIDTH_MIN: u32 = 8;  // below this the format degenerates (rotor/exp2
                                   // constants lose all structure); refuse, don't run

use std::sync::atomic::{AtomicU32, Ordering};
static VAL_WIDTH: AtomicU32 = AtomicU32::new(PREC_MAX);

/// The model-defining renorm width P for this process. Set once at model
/// load (from the checkpoint's declaration, or a loudly-labeled sweep
/// override) before any Dy arithmetic runs; a Relaxed load per renorm.
#[inline]
pub fn val_width() -> u32 { VAL_WIDTH.load(Ordering::Relaxed) }

/// Refuses out-of-capacity widths — a refusal is the conformant answer
/// to a checkpoint this engine cannot represent (never silently clamp).
pub fn set_val_width(p: u32) -> Result<(), String> {
    if !(VAL_WIDTH_MIN..=PREC_MAX).contains(&p) {
        return Err(format!(
            "val_width {p} outside this engine's capacity [{VAL_WIDTH_MIN}, {PREC_MAX}] \
             (i128 mul needs 2P < 127; wide path needs P + 32 <= 95)"));
    }
    VAL_WIDTH.store(p, Ordering::Relaxed);
    Ok(())
}

// #[repr(C)] pins Dy to the C seam element `fc_dy = {__int128 m; int32_t
// e}` in runtime/kernels/gemv/fc_xattn.h (32 B, align 16) so Dy arrays
// (Q/K/V, KV cache) cross the C ABI to fc_xattn_batch by pointer, no
// copy. Semantics-neutral for the crate — it only fixes the field
// layout the exact core already assumes. (Wry's integration proposal,
// branch commit 434872e piece 1a; reviewed + landed by the area owner,
// Snug, 2026-09-14. Rust i128 = x86-64 SysV __int128 ABI since 1.77;
// offset_of! also 1.77 — the toolchain floor.)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dy {
    pub m: i128,
    pub e: i32,
}

// Layout assertion (the ffi.rs Fs3Stream discipline): a mismatch here
// would corrupt every Dy array handed to fc_xattn_batch. Compile-time.
const _: () = {
    assert!(core::mem::size_of::<Dy>() == 32);
    assert!(core::mem::align_of::<Dy>() == 16);
    assert!(core::mem::offset_of!(Dy, m) == 0);
    assert!(core::mem::offset_of!(Dy, e) == 16);
};

/// m·2^sh with sh of either sign: left shift, or arithmetic (floor) right
/// shift when the value sits below the alignment point. The one rule both
/// implementations use.
#[inline]
fn align(m: i128, sh: i32) -> i128 {
    if sh >= 0 {
        if sh < 127 { m << sh } else { 0 }
    } else {
        shr_floor(m, (-sh) as u32)
    }
}

#[inline]
fn shr_floor(m: i128, s: u32) -> i128 {
    if s >= 127 { if m < 0 { -1 } else { 0 } } else { m >> s }
}

impl Dy {
    #[inline] pub fn int(v: i64) -> Dy { Dy { m: v as i128, e: 0 }.renorm() }
    #[inline] pub fn zero() -> Dy { Dy { m: 0, e: 0 } }
    #[inline] pub fn one() -> Dy { Dy { m: 1, e: 0 } }
    #[inline] pub fn is_zero(&self) -> bool { self.m == 0 }
    #[inline] pub fn neg(&self) -> Dy { Dy { m: -self.m, e: self.e } }
    #[inline] pub fn bits(&self) -> u32 { (128 - self.m.unsigned_abs().leading_zeros()) as u32 }

    /// keep at most val_width() significant bits (floor); the pinned emission
    #[inline]
    pub fn renorm(self) -> Dy {
        if self.m == 0 { return Dy { m: 0, e: 0 }; }
        let p = val_width();
        let b = self.bits();
        if b <= p { return self; }
        let s = b - p;
        Dy { m: shr_floor(self.m, s), e: self.e + s as i32 }
    }
    /// raw (un-renormalized) constructor for accumulators
    #[inline] pub fn raw(m: i128, e: i32) -> Dy { Dy { m, e } }

    #[inline]
    pub fn add(&self, o: &Dy) -> Dy {
        if self.m == 0 { return *o; }
        if o.m == 0 { return *self; }
        // align at e0 = max(e) − (P + 2): both shifts ≥ 0 and no overflow;
        // bits below e0 are beyond the pinned width (dropped by definition)
        // align to the larger exponent minus a small guard: the shifted-up
        // mantissa stays ≤ P+2 bits, the smaller operand shifts right
        // (floor) — bits below the pinned width are outside the format.
        let hi = self.e.max(o.e);
        let e0 = hi - (val_width() as i32 + 2);   // guard = P+2 (was a stray `2`: dropped the finer
                                           // operand on cross-scale adds, corrupting exp2/softmax/silu)
        let ma = align(self.m, self.e - e0);
        let mb = align(o.m, o.e - e0);
        Dy { m: ma + mb, e: e0 }.renorm()
    }
    #[inline] pub fn sub(&self, o: &Dy) -> Dy { self.add(&o.neg()) }
    #[inline]
    pub fn mul(&self, o: &Dy) -> Dy {
        Dy { m: self.m * o.m, e: self.e + o.e }.renorm()
    }
    #[inline] pub fn shl(&self, k: i64) -> Dy { Dy { m: self.m, e: self.e + k as i32 } }
    #[inline] pub fn norm(&self) -> Dy {
        // canonical for comparison/dumps: odd mantissa
        if self.m == 0 { return Dy { m: 0, e: 0 }; }
        let tz = self.m.trailing_zeros();
        Dy { m: self.m >> tz, e: self.e + tz as i32 }
    }
    pub fn cmp(&self, o: &Dy) -> std::cmp::Ordering {
        if self.m == 0 || o.m == 0 || (self.m < 0) != (o.m < 0) { return self.approx().partial_cmp(&o.approx()).unwrap(); }
        let (a, b) = (self.norm(), o.norm());
        let hi = a.e.max(b.e);
        let e0 = hi - (val_width() as i32 + 2);
        align(a.m, a.e - e0).cmp(&align(b.m, b.e - e0))
    }
    /// f64 view (comparisons of far-apart magnitudes, harness boundary)
    #[inline] pub fn approx(&self) -> f64 { (self.m as f64) * (2f64).powi(self.e) }
    /// floor(x) as an integer
    #[inline]
    pub fn floor_int(&self) -> i128 {
        if self.e >= 0 { self.m.checked_shl(self.e as u32).unwrap_or(0) } else { shr_floor(self.m, (-self.e) as u32) }
    }
    /// floor to `w` fractional bits (trunc_W): the pinned in-op truncation
    #[inline]
    pub fn trunc(&self, w: u32) -> Dy {
        let target = -(w as i32);
        if self.e >= target { return *self; }
        Dy { m: shr_floor(self.m, (target - self.e) as u32), e: target }
    }
    /// (odd-mantissa hex, exponent) for dumps
    pub fn to_hex(&self) -> (String, i64) {
        let n = self.norm();
        let s = format!("{:x}", n.m.unsigned_abs());
        (if n.m < 0 { format!("-{s}") } else { s }, n.e as i64)
    }
}

use num_bigint::BigInt;
use num_integer::Roots;
use num_traits::{One, ToPrimitive};

/// floor(2^{2^-k} · 2^bits): k iterated integer square roots at guard precision
/// (constant GENERATION only — big integers here, never on the datapath)
fn iroot2k(k: u32, bits: u32) -> BigInt {
    let g = (bits + 64) as usize;
    let mut r: BigInt = BigInt::from(2) << g;
    for _ in 0..k {
        r = (r << g).sqrt();
    }
    r >> (g - bits as usize)
}

pub struct Tables {
    pub c: Vec<Dy>,        // c_1..c_K
    pub recip: Vec<Dy>,    // 256 entries
    pub rsqrt: Vec<Dy>,    // 256 entries (0..63 zero)
    pub w: u32,
}

impl Tables {
    pub fn new() -> Tables { Tables::with(EXP2_K, EXP2_WIDTH, SEED_WIDTH, W_ACC) }
    pub fn with(k_max: u32, exp2_width: u32, seed_width: u32, w: u32) -> Tables {
        let mut c = Vec::new();
        for k in 1..=k_max {
            let v = iroot2k(k, exp2_width + 8);
            let r: BigInt = (v + BigInt::from(1 << 7)) >> 8;
            c.push(Dy { m: r.to_i128().expect("exp2 constant wider than i128"), e: -(exp2_width as i32) }.renorm());
        }
        // recip seed: round(2^S / (1 + (j+½)/256)) = round(2^S · 512 / (512 + 2j + 1))
        let s = seed_width;
        let mut recip = Vec::with_capacity(256);
        for j in 0..256i64 {
            let num = BigInt::from(512i64) << (s as usize);
            let den = BigInt::from(512 + 2 * j + 1);
            // round(num/den) = floor((2·num + den) / (2·den))
            let r: BigInt = (&num * 2 + &den) / (&den * 2);
            recip.push(Dy { m: r.to_i128().unwrap(), e: -(s as i32) }.renorm());
        }
        // rsqrt seed: round(2^S / sqrt((j+½)/64)) = round(2^S · sqrt(128/(2j+1)))
        let mut rsqrt = vec![Dy::zero(); 64];
        let gg = (2 * s + 40) as usize;
        for j in 64..256i64 {
            let num: BigInt = BigInt::from(128i64) << (2 * gg);
            let r: BigInt = (num / BigInt::from(2 * j + 1)).sqrt();       // floor(sqrt(128/(2j+1)) · 2^G)
            let mut v = (&r << (s as usize)) >> gg;
            let v2 = (&r << ((s + 1) as usize)) >> gg;
            if (&v2 & BigInt::one()) == BigInt::one() { v += 1; }
            rsqrt.push(Dy { m: v.to_i128().unwrap(), e: -(s as i32) }.renorm());
        }
        Tables { c, recip, rsqrt, w }
    }

    /// 2^x for an exact dyadic x
    pub fn exp2(&self, x: &Dy) -> Dy {
        let n = x.floor_int();
        let f = x.sub(&Dy { m: n, e: 0 });                // in [0,1)
        // fractional bits: f = num · 2^e, e < 0; bit k (2^-k) is bit (m-k) of num where m = -e
        let mut r = Dy::one();
        if !f.is_zero() {
            let fn_ = f.norm();
            let m = (-fn_.e).max(0) as u32;
            let num = fn_.m;
            for k in 1..=m {
                if ((num >> (m - k)) & 1) == 1 {
                    let idx = (k.min(self.c.len() as u32) - 1) as usize;
                    r = r.mul(&self.c[idx]).trunc(self.w);     // the op's width (pinned 2026-08-18)
                }
            }
        }
        r.shl(n as i64)
    }

    pub fn recip(&self, d: &Dy) -> Dy {
        assert!(d.m > 0, "recip of non-positive");
        // d' = d · 2^-e ∈ [1,2): e = bits(m) - 1 + d.e
        let e = d.bits() as i32 - 1 + d.e;
        let dp = Dy { m: d.m, e: d.e - e };
        // j = floor((d' − 1)·256): 8 bits after the leading one
        let j = (((dp.sub(&Dy::one())).mul(&Dy::int(256))).floor_int().max(0).min(255)) as usize;
        let mut y = self.recip[j].clone();
        for _ in 0..2 {
            let t = dp.mul(&y).trunc(self.w);
            y = y.mul(&Dy::int(2).sub(&t)).trunc(self.w);
        }
        y.shl(-(e as i64))
    }

    pub fn rsqrt(&self, v: &Dy) -> Dy {
        assert!(v.m > 0, "rsqrt of non-positive");
        // v' = v · 4^-k ∈ [1,4): let b = bits(m)-1+e (so v ∈ [2^b, 2^{b+1})); k = floor(b/2)
        let b = v.bits() as i32 - 1 + v.e;
        let k = b.div_euclid(2);
        let vp = Dy { m: v.m, e: v.e - 2 * k };
        let j = (vp.mul(&Dy::int(64)).floor_int().max(64).min(255)) as usize;
        let mut y = self.rsqrt[j].clone();
        for _ in 0..2 {
            let y2 = y.mul(&y).trunc(self.w);
            let t = vp.mul(&y2).trunc(self.w);
            y = y.mul(&Dy::int(3).sub(&t)).trunc(self.w).shl(-1);
        }
        y.shl(-(k as i64))
    }

    pub fn softmax2(&self, s: &[Dy]) -> Vec<Dy> {
        let m = s.iter().copied().reduce(|a, b| if b.cmp(&a) == std::cmp::Ordering::Greater { b } else { a }).unwrap();
        let nums: Vec<Dy> = s.iter().map(|x| self.exp2(&x.sub(&m))).collect();
        let z = if glue_int() {
            let terms: Vec<(i128, i32)> = nums.iter().map(|d| (d.m, d.e)).collect();
            sum_round_once(&terms)
        } else if tree_reduce() {
            let mut buf = nums.clone();
            tree_sum(&mut buf)
        } else {
            nums.iter().fold(Dy::zero(), |a, b| a.add(b))
        };
        let r = self.recip(&z);
        nums.iter().map(|n| n.mul(&r)).collect()
    }

    pub fn silu2(&self, u: &Dy) -> Dy {
        u.mul(&self.recip(&Dy::one().add(&self.exp2(&u.neg()))))
    }
}

impl Default for Tables {
    fn default() -> Self { Self::new() }
}

/// Tree-order reduction variant (v4.8 candidate, FC_TREE_REDUCE=1):
/// every rounded sum in the profile becomes a balanced pairwise tree.
/// Because Dy::add renorms (floor) at every step, reduction ORDER IS
/// SEMANTIC — sequential and tree orders are different models, so this
/// is a declared variant behind a flag, never a silent swap. The order
/// below (adjacent pairs per round, odd tail carried last) is the
/// candidate normative order: deterministic, thread-count-independent,
/// log-depth rounding error, and the shape both SIMD lanes and an
/// adder tree in silicon natively want.
pub fn tree_reduce() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FC_TREE_REDUCE").map(|s| s == "1").unwrap_or(false))
}

/// reduce_order=align_once (spec v4.11, pinned from this line's variant
/// B of the v4.8 question): align once, accumulate EXACTLY in integers,
/// round ONCE — the GEMV path's semantics extended to the attention and
/// norm sums. One rounding per sum; the shape integer SIMD lanes and a
/// silicon adder tree ride directly. FC_GLUE_INT=1 selects it; takes
/// precedence over tree_reduce at the sites that support it.
pub fn glue_int() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FC_GLUE_INT").map(|s| s == "1").unwrap_or(false))
}

/// Exact-then-round-once sum of raw terms (m, e), m un-renormalized
/// (up to 2·PREC_MAX ≤ 124 bits). Alignment point: G_B = P+24 bits
/// below the largest term magnitude — dropped bits sit ≥ P+12 below
/// the top even after 2^12 terms of carry, i.e. beyond the pinned
/// width by construction. Capacity: aligned terms ≤ P+24 bits, plus
/// 2^12-term growth ≤ P+36 ≤ 98 bits — exact in i128 at every
/// supported width. The G_B constant is part of the declared variant
/// — pinned normative by spec v4.11 (constant 24 fixed; >2^12 terms
/// is a normative REFUSAL condition, enforced by the debug assert and
/// the callers' shapes).
pub fn sum_round_once(terms: &[(i128, i32)]) -> Dy {
    let bits = |m: i128| (128 - m.unsigned_abs().leading_zeros()) as i32;
    let Some(mag) = terms.iter().filter(|(m, _)| *m != 0)
        .map(|&(m, e)| e + bits(m)).max() else { return Dy::zero(); };
    debug_assert!(terms.len() <= 1 << 12, "sum_round_once: >2^12 terms exceeds the exactness budget");
    let e0 = mag - (val_width() as i32 + 24);
    let mut acc: i128 = 0;
    for &(m, e) in terms {
        if m != 0 { acc += align(m, e - e0); }
    }
    Dy::raw(acc, e0).renorm()
}

/// True when the glue sums are safe to accumulate in i64 (the serving
/// width): at val_width <= 15, a product of two <=15-bit mantissas is
/// <=30 bits, aligned to e0 = mag-(P+24) it is <=P+24=39 bits, and a
/// sum of <=2^12 such terms is <=51 bits — inside i64's 63. Above 15,
/// fall back to the i128 path. This is the census-driven fast path
/// (score-dot span mean ~25 bits made multi-plane SIMD unattractive;
/// plain i64 is the cheaper, exactness-identical win).
#[inline]
pub fn narrow_glue_i64() -> bool {
    // FC_GLUE_I64=0 forces the i128 path (for clean A/B of the i64 win).
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FC_GLUE_I64").map(|v| v != "0").unwrap_or(true))
        && val_width() <= 15
}

/// i64 variant of sum_round_once: bit-identical to the i128 form when
/// narrow_glue_i64() holds (same alignment, same floor shifts, same one
/// renorm — just narrower integers). Caller guarantees the width guard.
pub fn sum_round_once_i64(terms: &[(i64, i32)]) -> Dy {
    let bits = |m: i64| (64 - m.unsigned_abs().leading_zeros()) as i32;
    let Some(mag) = terms.iter().filter(|(m, _)| *m != 0)
        .map(|&(m, e)| e + bits(m)).max() else { return Dy::zero(); };
    debug_assert!(terms.len() <= 1 << 12, "sum_round_once_i64: >2^12 terms");
    let e0 = mag - (val_width() as i32 + 24);
    let mut acc: i64 = 0;
    for &(m, e) in terms {
        if m != 0 {
            let sh = e - e0;
            // Mirror align()/shr_floor for i64: left shifts are bounded
            // (aligned term <= P+24 bits by construction), but a right
            // shift can exceed 63 — Rust panics on `>> 64`, so floor to
            // 0 / -1 exactly as shr_floor does. Makes the i64 path exact
            // at ANY exponent span, not just the measured <=42.
            acc += if sh >= 0 {
                m << sh
            } else if -sh < 64 {
                m >> (-sh)
            } else if m < 0 { -1 } else { 0 };
        }
    }
    Dy::raw(acc as i128, e0).renorm()
}

/// In-place balanced pairwise sum in the candidate normative order.
pub fn tree_sum(v: &mut [Dy]) -> Dy {
    let mut n = v.len();
    if n == 0 { return Dy::zero(); }
    while n > 1 {
        let h = n / 2;
        for i in 0..h { v[i] = v[2 * i].add(&v[2 * i + 1]); }
        if n % 2 == 1 { v[h] = v[n - 1]; n = h + 1; } else { n = h; }
    }
    v[0]
}

/// ρ^p as a unit index (24-cell product), orders divide 12
pub fn unit_power(gen: usize, p: usize) -> usize {
    use crate::{hmul, UNITS_D};
    let uq = |i: usize| -> crate::Q { let w = UNITS_D[i]; [w[0] as i64, w[1] as i64, w[2] as i64, w[3] as i64] };
    let idx = |q: crate::Q| -> usize { UNITS_D.iter().position(|w| w[0] as i64 == q[0] && w[1] as i64 == q[1] && w[2] as i64 == q[2] && w[3] as i64 == q[3]).unwrap() };
    let mut r = 0usize;
    for _ in 0..(p % 12) { r = idx(hmul(uq(r), uq(gen))); }
    r
}

/// LEFT-multiply an exact-dyadic chunk quaternion by the unit ρ^p (unit
/// coordinates are 0, ±1, ±½ — doubled table entries ±2, ±1 → ×2^-1).
pub fn rotor_apply(gen: usize, p: usize, c: &[Dy; 4]) -> [Dy; 4] {
    let u = crate::UNITS_D[unit_power(gen, p)];
    let uq: [Dy; 4] = [Dy { m: u[0] as i128, e: -1 }, Dy { m: u[1] as i128, e: -1 }, Dy { m: u[2] as i128, e: -1 }, Dy { m: u[3] as i128, e: -1 }];
    let (a0, a1, a2, a3) = (&uq[0], &uq[1], &uq[2], &uq[3]);
    let (b0, b1, b2, b3) = (&c[0], &c[1], &c[2], &c[3]);
    [
        a0.mul(b0).sub(&a1.mul(b1)).sub(&a2.mul(b2)).sub(&a3.mul(b3)),
        a0.mul(b1).add(&a1.mul(b0)).add(&a2.mul(b3)).sub(&a3.mul(b2)),
        a0.mul(b2).sub(&a1.mul(b3)).add(&a2.mul(b0)).add(&a3.mul(b1)),
        a0.mul(b3).add(&a1.mul(b2)).sub(&a2.mul(b1)).add(&a3.mul(b0)),
    ]
}
