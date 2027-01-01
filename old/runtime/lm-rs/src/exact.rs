//! The EXACT core — no floating point anywhere in the model.
//!
//! Port of tools/exact/exact_forward.py (the generating implementation)
//! into the serving engine. Every value is a VALUE CERTIFICATE (spec v4.4
//! §11 G13, output (a)): a closed interval [lo, hi]·2^e of dyadic rationals
//! with big-integer mantissas. Coded weights are decoded exactly from the
//! .fs3 symbols; fp32 sidecars are read as the exact dyadics they are; the
//! arch record's decimal constants are parsed as exact rationals (0.22 is
//! 11/50, not an f32); linear algebra is exact with one outward rounding
//! to the working precision P (a certified truncation, ball kept);
//! rsqrt / exp / ln / cos / sin / pi are rigorous integer enclosures;
//! MoE top-k and argmax are decided only when intervals separate, else the
//! whole sequence is replayed at 2P. The residual and the KV cache are
//! exact dyadic Hurwitz 4-vectors = finite beta-adic strings.
//!
//! The ONLY float in this file is at the harness boundary: `to_f32_mid`
//! hands the certified interval's midpoint to the C harness's `float
//! *logits`, and that conversion is declared where it happens. The exact
//! nll (lm_eval under FC_EXACT=1) never touches it.
//!
//! Selected by FC_EXACT=1. Not fast: it is the model the fp32 core
//! approximates, and `runtime/lm/test_exact.sh` measures that.

use crate::ffi::Fs3Sym;
use crate::model::{CMat, Model};
use fcs_coded_attn as coded;
use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};

pub struct NeedPrecision(pub String);
type R<T> = Result<T, NeedPrecision>;

/* ------------------------------------------------------------ integers */

pub(crate) fn floor_div(a: &BigInt, b: &BigInt) -> BigInt {
    // b > 0 in every use here
    let (q, r) = (a / b, a % b);
    if r.is_negative() { q - 1 } else { q }
}

pub(crate) fn ceil_div(a: &BigInt, b: &BigInt) -> BigInt {
    -floor_div(&(-a), b)
}

fn pow2(s: i64) -> BigInt {
    BigInt::one() << (s as usize)
}

/// floor(x / 2^s) for s >= 0
pub(crate) fn shr_floor(x: &BigInt, s: i64) -> BigInt {
    if s <= 0 {
        return x << ((-s) as usize);
    }
    if !x.is_negative() {
        x >> (s as usize)
    } else {
        let t: BigInt = (-x) + pow2(s) - 1;
        -(t >> (s as usize))
    }
}

pub(crate) fn shr_ceil(x: &BigInt, s: i64) -> BigInt {
    -shr_floor(&(-x), s)
}

/// (floor, ceil) of num * 2^sh / den, den > 0
pub(crate) fn divsh(num: &BigInt, den: &BigInt, sh: i64) -> (BigInt, BigInt) {
    if sh >= 0 {
        let n = num << (sh as usize);
        (floor_div(&n, den), ceil_div(&n, den))
    } else {
        let d = den << ((-sh) as usize);
        (floor_div(num, &d), ceil_div(num, &d))
    }
}

fn bits(x: &BigInt) -> i64 {
    x.bits() as i64
}

/* ---------------------------------------------------- interval vectors */

#[derive(Clone)]
pub struct IV {
    pub lo: Vec<BigInt>,
    pub hi: Vec<BigInt>,
    pub e: i64,
}

impl IV {
    pub fn exact(ms: Vec<BigInt>, e: i64) -> IV {
        IV { lo: ms.clone(), hi: ms, e }
    }
    pub fn scalar(lo: BigInt, hi: BigInt, e: i64) -> IV {
        IV { lo: vec![lo], hi: vec![hi], e }
    }
    pub fn zeros(n: usize) -> IV {
        IV { lo: vec![BigInt::zero(); n], hi: vec![BigInt::zero(); n], e: 0 }
    }
    pub fn len(&self) -> usize {
        self.lo.len()
    }
    /// Outward rounding of both endpoints to P mantissa bits: the one
    /// certified truncation; the ball is kept.
    pub fn rounded(mut self, p: i64) -> IV {
        let mut mx = 0i64;
        for (a, b) in self.lo.iter().zip(&self.hi) {
            mx = mx.max(bits(a)).max(bits(b));
        }
        let s = mx - p;
        if s <= 0 {
            return self;
        }
        for a in self.lo.iter_mut() {
            *a = shr_floor(a, s);
        }
        for b in self.hi.iter_mut() {
            *b = shr_ceil(b, s);
        }
        self.e += s;
        self
    }
    fn align(&self, e: i64) -> IV {
        let s = self.e - e;
        debug_assert!(s >= 0);
        if s == 0 {
            return self.clone();
        }
        IV {
            lo: self.lo.iter().map(|a| a << (s as usize)).collect(),
            hi: self.hi.iter().map(|b| b << (s as usize)).collect(),
            e,
        }
    }
    pub fn add(&self, o: &IV, p: i64) -> IV {
        let e = self.e.min(o.e);
        let (a, b) = (self.align(e), o.align(e));
        IV {
            lo: a.lo.iter().zip(&b.lo).map(|(x, y)| x + y).collect(),
            hi: a.hi.iter().zip(&b.hi).map(|(x, y)| x + y).collect(),
            e,
        }
        .rounded(p)
    }
    /// times the exact dyadic m·2^e
    pub fn scale_exact(&self, m: &BigInt, e: i64, p: i64) -> IV {
        if !m.is_negative() {
            IV { lo: self.lo.iter().map(|a| a * m).collect(), hi: self.hi.iter().map(|b| b * m).collect(), e: self.e + e }
        } else {
            IV { lo: self.hi.iter().map(|b| b * m).collect(), hi: self.lo.iter().map(|a| a * m).collect(), e: self.e + e }
        }
        .rounded(p)
    }
    /// times a scalar interval (broadcast)
    pub fn scale_iv(&self, s: &IV, p: i64) -> IV {
        let (sl, sh) = (&s.lo[0], &s.hi[0]);
        let mut lo = Vec::with_capacity(self.len());
        let mut hi = Vec::with_capacity(self.len());
        for (a, b) in self.lo.iter().zip(&self.hi) {
            let c = [a * sl, a * sh, b * sl, b * sh];
            lo.push(c.iter().min().unwrap().clone());
            hi.push(c.iter().max().unwrap().clone());
        }
        IV { lo, hi, e: self.e + s.e }.rounded(p)
    }
    pub fn mul(&self, o: &IV, p: i64) -> IV {
        let mut lo = Vec::with_capacity(self.len());
        let mut hi = Vec::with_capacity(self.len());
        for i in 0..self.len() {
            let (a, b, c, d) = (&self.lo[i], &self.hi[i], &o.lo[i], &o.hi[i]);
            let pr = [a * c, a * d, b * c, b * d];
            lo.push(pr.iter().min().unwrap().clone());
            hi.push(pr.iter().max().unwrap().clone());
        }
        IV { lo, hi, e: self.e + o.e }.rounded(p)
    }
    pub fn slice(&self, i: usize, j: usize) -> IV {
        IV { lo: self.lo[i..j].to_vec(), hi: self.hi[i..j].to_vec(), e: self.e }
    }
    pub fn concat(&self, o: &IV) -> IV {
        let e = self.e.min(o.e);
        let (mut a, b) = (self.align(e), o.align(e));
        a.lo.extend(b.lo);
        a.hi.extend(b.hi);
        a
    }
    pub fn sq_sum(&self, p: i64) -> IV {
        let (mut lo, mut hi) = (BigInt::zero(), BigInt::zero());
        for (a, b) in self.lo.iter().zip(&self.hi) {
            if !a.is_negative() {
                lo += a * a; hi += b * b;
            } else if !b.is_positive() {
                lo += b * b; hi += a * a;
            } else {
                hi += (a * a).max(b * b);
            }
        }
        IV::scalar(lo, hi, 2 * self.e).rounded(p)
    }
    pub fn dot(&self, o: &IV, p: i64) -> IV {
        let m = self.mul(o, i64::MAX / 4);
        IV::scalar(m.lo.iter().sum(), m.hi.iter().sum(), m.e).rounded(p)
    }
    pub fn width_bits(&self) -> i64 {
        let mut w = BigInt::zero();
        for (a, b) in self.lo.iter().zip(&self.hi) {
            w = w.max(b - a);
        }
        if w.is_zero() { i64::MIN / 2 } else { bits(&w) + self.e }
    }
    pub fn el(&self, i: usize) -> IV {
        IV::scalar(self.lo[i].clone(), self.hi[i].clone(), self.e)
    }
}

/* ------------------------------------------------- rigorous scalars */
// Fixed point at scale 2^-Q on BigInts; return (lo, hi).

pub(crate) fn exp_fixed(m: &BigInt, e: i64, q: i64) -> (BigInt, BigInt) {
    if m.is_zero() {
        return (pow2(q), pow2(q));
    }
    let xbits = e + bits(m);
    let k = (xbits + 1).max(0);
    let te = e - k;
    let qq = q + 2 * k + 48;
    let mut lo = pow2(qq);
    let mut hi = pow2(qq);
    let mut tp = BigInt::one();
    let mut tp_e = 0i64;
    let mut fact = BigInt::one();
    let mut n = 0i64;
    loop {
        n += 1;
        tp *= m; tp_e += te; fact *= n;
        let (f, c) = divsh(&tp, &fact, qq + tp_e);
        lo += &f; hi += &c;
        if (f.abs().max(c.abs())) < BigInt::from(4) || n > 400 {
            break;
        }
    }
    tp *= m; tp_e += te; fact *= n + 1;
    let rem = divsh(&tp.abs(), &fact, qq + tp_e).1 * 2 + 2;
    lo -= &rem; hi += &rem;
    for _ in 0..k {
        lo = shr_floor(&(&lo * &lo), qq);
        hi = shr_ceil(&(&hi * &hi), qq);
    }
    (shr_floor(&lo, qq - q), shr_ceil(&hi, qq - q))
}

fn sqrt_fixed(m: &BigInt, e: i64, q: i64) -> (BigInt, BigInt) {
    let mut m = m.clone();
    let mut ee = e + 2 * q;
    if ee % 2 != 0 {
        m <<= 1usize; ee -= 1;
    }
    if ee >= 0 {
        let r = (m << (ee as usize)).sqrt();
        (r.clone(), r + 1)
    } else {
        let r = m.sqrt();
        let s = (-ee) / 2;
        (shr_floor(&r, s), shr_ceil(&(r + 1), s))
    }
}

fn recip_fixed(lo: &BigInt, hi: &BigInt, e: i64, q: i64) -> R<(BigInt, BigInt)> {
    if !lo.is_positive() {
        return Err(NeedPrecision("reciprocal of an interval touching 0".into()));
    }
    let sh = q - e;
    Ok(if sh >= 0 {
        (floor_div(&pow2(sh), hi), ceil_div(&pow2(sh), lo))
    } else {
        (floor_div(&BigInt::one(), &(hi << ((-sh) as usize))), ceil_div(&BigInt::one(), &(lo << ((-sh) as usize))))
    })
}

fn atanh2_fixed(ulo: &BigInt, uhi: &BigInt, q: i64) -> (BigInt, BigInt) {
    let (mut lo, mut hi) = (BigInt::zero(), BigInt::zero());
    let (mut pl, mut ph) = (ulo.clone(), uhi.clone());
    let mut n = 0i64;
    loop {
        lo += floor_div(&pl, &BigInt::from(2 * n + 1));
        hi += ceil_div(&ph, &BigInt::from(2 * n + 1));
        pl = shr_floor(&(&pl * ulo * ulo), 2 * q);
        ph = shr_ceil(&(&ph * uhi * uhi), 2 * q);
        n += 1;
        if ph < BigInt::from(2 * (2 * n + 1)) || n > 4 * q {
            break;
        }
    }
    hi += &ph * 2 + 1;
    (lo * 2, hi * 2)
}

pub(crate) fn ln2_fixed(q: i64) -> (BigInt, BigInt) {
    let three = BigInt::from(3);
    atanh2_fixed(&floor_div(&pow2(q), &three), &ceil_div(&pow2(q), &three), q)
}

pub(crate) fn ln_fixed(m: &BigInt, e: i64, q: i64) -> (BigInt, BigInt) {
    let b = bits(m);
    let t = e + b - 1;
    let half = pow2(b - 1);
    let num = m - &half;
    let den = m + &half;
    let ulo = floor_div(&(&num << (q as usize)), &den);
    let uhi = ceil_div(&(&num << (q as usize)), &den);
    let (fl, fh) = atanh2_fixed(&ulo, &uhi, q);
    let (l2l, l2h) = ln2_fixed(q);
    if t >= 0 {
        (fl + &l2l * t, fh + &l2h * t)
    } else {
        (fl + &l2h * t, fh + &l2l * t)
    }
}

fn pi_fixed(q: i64) -> (BigInt, BigInt) {
    let qq = q + 16;
    let atan_inv = |n: i64| -> (BigInt, BigInt) {
        let (mut lo, mut hi) = (BigInt::zero(), BigInt::zero());
        let nn = BigInt::from(n);
        let mut p = floor_div(&pow2(qq), &nn);
        let mut k = 0i64;
        while !p.is_zero() {
            let t = floor_div(&p, &BigInt::from(2 * k + 1));
            if k % 2 == 0 {
                lo += &t; hi += &t + 1;
            } else {
                lo -= &t + 1; hi -= &t;
            }
            p = floor_div(&p, &(&nn * &nn));
            k += 1;
        }
        (lo - 1, hi + 1)
    };
    let (a5l, a5h) = atan_inv(5);
    let (a239l, a239h) = atan_inv(239);
    let lo = &a5l * 16 - &a239h * 4;
    let hi = &a5h * 16 - &a239l * 4;
    (shr_floor(&lo, qq - q), shr_ceil(&hi, qq - q))
}

pub(crate) fn cos_sin_fixed(m: &BigInt, e: i64, q: i64) -> ((BigInt, BigInt), (BigInt, BigInt)) {
    let qq = q + 32;
    let (xl, xh) = if qq + e >= 0 {
        let x = m << ((qq + e) as usize);
        (x.clone(), x)
    } else {
        let x = shr_floor(m, -(qq + e));
        (x.clone(), x + 1)
    };
    let (pl, ph) = pi_fixed(qq);
    let k = floor_div(&(&xl + &pl), &(&pl * 2));
    let (rl, rh) = if !k.is_negative() {
        (&xl - &k * &ph * 2, &xh - &k * &pl * 2)
    } else {
        (&xl - &k * &pl * 2, &xh - &k * &ph * 2)
    };
    let taylor = |r: &BigInt| -> (BigInt, BigInt, BigInt, BigInt) {
        let one = pow2(qq);
        let (mut cl, mut ch) = (one.clone(), one);
        let (mut sl, mut sh) = (r.clone(), r.clone());
        let mut pw = r.clone();
        let mut fact = BigInt::one();
        let mut n = 1i64;
        loop {
            n += 1;
            pw *= r; fact *= n;
            let (f, c) = divsh(&pw, &fact, -qq * (n - 1));
            let neg = (n / 2) % 2 == 1;
            let (tl, th) = if neg { (-&c, -&f) } else { (f.clone(), c.clone()) };
            if n % 2 == 0 {
                cl += &tl; ch += &th;
            } else {
                sl += &tl; sh += &th;
            }
            if f.abs().max(c.abs()) < BigInt::from(2) && n > 8 {
                break;
            }
        }
        let rem = divsh(&(&pw * r).abs(), &(&fact * (n + 1)), -qq * n).1 + 2;
        (cl - &rem, ch + &rem, sl - &rem, sh + &rem)
    };
    let a = taylor(&rl);
    let b = taylor(&rh);
    let w = &rh - &rl;
    let cl = a.0.min(b.0) - &w;
    let ch = a.1.max(b.1) + &w;
    let sl = a.2.min(b.2) - &w;
    let sh = a.3.max(b.3) + &w;
    let s = qq - q;
    ((shr_floor(&cl, s), shr_ceil(&ch, s)), (shr_floor(&sl, s), shr_ceil(&sh, s)))
}

fn iv_exp(x: &IV, q: i64, p: i64) -> IV {
    let mut lo = Vec::with_capacity(x.len());
    let mut hi = Vec::with_capacity(x.len());
    for (a, b) in x.lo.iter().zip(&x.hi) {
        let ra = exp_fixed(a, x.e, q);
        let rb = exp_fixed(b, x.e, q);
        lo.push(ra.0.min(rb.0));
        hi.push(ra.1.max(rb.1));
    }
    IV { lo, hi, e: -q }.rounded(p)
}

fn iv_recip(x: &IV, q: i64, p: i64) -> R<IV> {
    let mut lo = Vec::with_capacity(x.len());
    let mut hi = Vec::with_capacity(x.len());
    for (a, b) in x.lo.iter().zip(&x.hi) {
        let r = recip_fixed(a, b, x.e, q)?;
        lo.push(r.0);
        hi.push(r.1);
    }
    Ok(IV { lo, hi, e: -q }.rounded(p))
}

fn iv_rsqrt_scalar(x: &IV, q: i64, p: i64) -> R<IV> {
    let (a, b) = (&x.lo[0], &x.hi[0]);
    if !a.is_positive() {
        return Err(NeedPrecision("rsqrt of an interval touching 0".into()));
    }
    let s_lo = sqrt_fixed(a, x.e, q).0;
    let s_hi = sqrt_fixed(b, x.e, q).1;
    let r = recip_fixed(&s_lo, &s_hi, -q, q)?;
    Ok(IV::scalar(r.0, r.1, -q).rounded(p))
}

fn iv_ln_scalar(x: &IV, q: i64, p: i64) -> R<IV> {
    if !x.lo[0].is_positive() {
        return Err(NeedPrecision("ln of an interval touching 0".into()));
    }
    let lo = ln_fixed(&x.lo[0], x.e, q).0;
    let hi = ln_fixed(&x.hi[0], x.e, q).1;
    Ok(IV::scalar(lo, hi, -q).rounded(p))
}

fn iv_silu(x: &IV, q: i64, p: i64) -> R<IV> {
    let ex = iv_exp(&x.scale_exact(&BigInt::from(-1), 0, p), q, p);
    let ones = IV::exact(vec![BigInt::one(); x.len()], 0);
    let den = ex.add(&ones, p);
    Ok(x.mul(&iv_recip(&den, q, p)?, p))
}

/// a > b certified → true; a < b certified → false; overlap → NeedPrecision
fn cmp_gt(a: &IV, b: &IV) -> R<bool> {
    let e = a.e.min(b.e);
    let (aa, bb) = (a.align(e), b.align(e));
    if aa.lo[0] > bb.hi[0] {
        Ok(true)
    } else if aa.hi[0] < bb.lo[0] {
        Ok(false)
    } else {
        Err(NeedPrecision("comparison not separable".into()))
    }
}

/// softmax over a scalar vector: (weights, den, shift c) — any dyadic
/// shift is exact and cancels; we use the max upper bound.
fn softmax_iv(s: &IV, q: i64, p: i64) -> R<(IV, IV, BigInt)> {
    let c = s.hi.iter().max().unwrap().clone();
    let sh = IV { lo: s.lo.iter().map(|a| a - &c).collect(), hi: s.hi.iter().map(|b| b - &c).collect(), e: s.e };
    let ex = iv_exp(&sh, q, p);
    let den = IV::scalar(ex.lo.iter().sum(), ex.hi.iter().sum(), ex.e).rounded(p);
    let rd = iv_recip(&den, q, p)?;
    let w = IV { lo: ex.lo.iter().map(|a| a * &rd.lo[0]).collect(), hi: ex.hi.iter().map(|b| b * &rd.hi[0]).collect(), e: ex.e + rd.e }.rounded(p);
    Ok((w, den, c))
}

/* ------------------------------------------------------ exact weights */

/// An exact integer matrix W·2^e in MODEL column order.
pub struct XMat {
    pub w: Vec<i64>,
    pub rows: usize,
    pub cols: usize,
    pub e: i64,
}

impl XMat {
    /// Decode a coded matrix EXACTLY from its .fs3 symbols.
    pub fn from_cmat(c: &CMat) -> XMat {
        XMat::from_stream(&c.stream, c.perm.as_deref(), c.rows, c.cols)
    }
    /// One row as an exact IV (embedding lookup = a row decode).
    pub fn row_iv(&self, r: usize) -> IV {
        IV::exact(self.w[r * self.cols..(r + 1) * self.cols].iter().map(|&w| BigInt::from(w)).collect(), self.e)
    }
    /// The same decode from a bare stream (+ optional column permutation):
    /// used for the coded EMBEDDING / HEAD tables, which the exact core reads
    /// from the artifact itself rather than through the fp core's f32 copy.
    pub fn from_stream(stream: &crate::ffi::Fs3Stream, perm: Option<&[i32]>, rows: usize, cols: usize) -> XMat {
        let nch = cols / 4;
        let mut vals: Vec<(i64, i64)> = Vec::with_capacity(rows * cols);
        let mut emin = i64::MAX;
        if stream.ternary != 0 {
            // Ternary tensor-class profile (spec v4.7 sec 6.1): the weight
            // is EXACTLY (2 t1 + t2) * 2^(e-1) — the same doubled-value
            // convention as the Hurwitz path below, so the (m, ex) pairs
            // compose identically. No approximation anywhere.
            for r in 0..rows {
                let e_r = unsafe { *stream.e.add(r) } as i64;
                let p1 = crate::trit_row(stream, r, 0).expect("plane 1 on every row");
                let p2 = crate::trit_row(stream, r, 1);
                for j in 0..cols {
                    let m = crate::trit_value2(stream, p1, p2, j) as i64;
                    if m != 0 {
                        vals.push((m, e_r - 1));
                        emin = emin.min(e_r - 1);
                    } else {
                        vals.push((0, 0));
                    }
                }
            }
            if emin == i64::MAX {
                emin = 0;
            }
            let mut w = vec![0i64; rows * cols];
            for r in 0..rows {
                for j in 0..cols {
                    let (m, ex) = vals[r * cols + j];
                    let col = match perm { Some(p) => p[j] as usize, None => j };
                    w[r * cols + col] = if m != 0 { m << (ex - emin) } else { 0 };
                }
            }
            return XMat { w, rows, cols, e: emin };
        }
        for r in 0..rows {
            let e_r = unsafe { *stream.e.add(r) } as i64;
            for ch in 0..nch {
                let s: Fs3Sym = unsafe { *stream.syms.add(r * nch + ch) };
                let sym = coded::Sym { zero: s.zero, o: s.o, t: s.t, u: s.u, tt: s.big_t, d: s.d };
                let v = coded::value_d(&sym);
                let ex = e_r + s.o as i64 - 1;
                for i in 0..4 {
                    if v[i] != 0 && s.zero == 0 {
                        vals.push((v[i], ex));
                        emin = emin.min(ex);
                    } else {
                        vals.push((0, 0));
                    }
                }
            }
        }
        if emin == i64::MAX {
            emin = 0;
        }
        let mut w = vec![0i64; rows * cols];
        for r in 0..rows {
            for j in 0..cols {
                let (m, ex) = vals[r * cols + j];
                let col = match perm { Some(p) => p[j] as usize, None => j };
                w[r * cols + col] = if m != 0 { m << (ex - emin) } else { 0 };
            }
        }
        XMat { w, rows, cols, e: emin }
    }
    pub fn gemv(&self, x: &IV, p: i64) -> IV {
        let mut lo = Vec::with_capacity(self.rows);
        let mut hi = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let (mut sl, mut sh) = (BigInt::zero(), BigInt::zero());
            let row = &self.w[r * self.cols..(r + 1) * self.cols];
            for (j, &w) in row.iter().enumerate() {
                if w > 0 {
                    sl += &x.lo[j] * w; sh += &x.hi[j] * w;
                } else if w < 0 {
                    sl += &x.hi[j] * w; sh += &x.lo[j] * w;
                }
            }
            lo.push(sl); hi.push(sh);
        }
        IV { lo, hi, e: self.e + x.e }.rounded(p)
    }
}

/// f32 values → exact dyadic IV (an f32 IS a dyadic; no arithmetic).
pub fn f32_exact(v: &[f32]) -> IV {
    let mut ms = Vec::with_capacity(v.len());
    let mut emin = i64::MAX;
    for &x in v {
        if x == 0.0 {
            ms.push((BigInt::zero(), 0i64));
            continue;
        }
        let b = x.to_bits();
        let sign = if b >> 31 != 0 { -1i64 } else { 1 };
        let ex = ((b >> 23) & 0xff) as i64;
        let frac = (b & 0x7fffff) as i64;
        let (m, e) = if ex == 0 { (frac, -149) } else { (frac | 0x800000, ex - 150) };
        ms.push((BigInt::from(sign * m), e));
        emin = emin.min(e);
    }
    if emin == i64::MAX {
        emin = 0;
    }
    IV::exact(ms.into_iter().map(|(m, e)| if m.is_zero() { m } else { m << ((e - emin) as usize) }).collect(), emin)
}

/// Container kind `dyad` (fsc 2) → exact IV: element m*2^e, aligned to a
/// common exponent by exact left shifts. No arithmetic, no float.
pub fn dyad_exact(d: &crate::Dyad) -> IV {
    let mut emin = i64::MAX;
    for (&m, &e) in d.m.iter().zip(d.e.iter()) {
        if m != 0 {
            emin = emin.min(e as i64);
        }
    }
    if emin == i64::MAX {
        emin = 0;
    }
    IV::exact(
        d.m.iter().zip(d.e.iter()).map(|(&m, &e)| if m == 0 { BigInt::zero() } else { BigInt::from(m) << ((e as i64 - emin) as usize) }).collect(),
        emin,
    )
}

/// A side tensor read EXACTLY from the artifact: kind `dyad`, or (LEGACY
/// fs3c 1 only, declared) an fp32 sidecar via f32_exact.
fn side_exact(dir: &str, man: &crate::Manifest, name: &str, expect: usize) -> Result<IV, String> {
    let e = crate::find(&man.ents, name).ok_or_else(|| format!("exact core: container has no {name}"))?;
    let n = crate::entry_len(e);
    if expect != 0 && n != expect {
        return Err(format!("exact core: {name}: {n} elements, expected {expect}"));
    }
    match e.kind.as_str() {
        "dyad" => crate::load_dyad(dir, &e.rel, n).map(|d| dyad_exact(&d)).ok_or_else(|| format!("exact core: cannot read {}", e.rel)),
        "fp32" if man.legacy => {
            let raw = std::fs::read(format!("{dir}/{}", e.rel)).map_err(|_| format!("exact core: cannot read {}", e.rel))?;
            let v: Vec<f32> = (0..n).map(|i| f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])).collect();
            Ok(f32_exact(&v))
        }
        k => Err(format!("exact core: {name} has kind {k}, not a side tensor")),
    }
}

/// A table read by INDEX (embedding, head, router), EXACTLY from the
/// artifact: a coded tensor decoded from its symbols (+ i32 perm), else a
/// dyad side tensor, else (legacy) fp32.
fn table_exact(dir: &str, man: &crate::Manifest, name: &str, rows: usize, cols: usize) -> Result<Option<XMatB>, String> {
    let e = match crate::find(&man.ents, name) {
        Some(e) => e,
        None => return Ok(None),
    };
    if e.kind == "coded" {
        let mut st = crate::read_stream(dir, &e.rel)?;
        let (r, c) = (st.n_rows as usize, st.n_chunks as usize * 4);
        if r != rows || c != cols {
            unsafe { crate::ffi::fcs_stream_free(&mut st) };
            return Err(format!("exact core: coded {name} is {r}x{c}, expected {rows}x{cols}"));
        }
        let perm = crate::sidecar_i32(dir, man, &format!("{name}.perm"), cols);
        let xm = XMat::from_stream(&st, perm.as_deref(), rows, cols);
        unsafe { crate::ffi::fcs_stream_free(&mut st) };
        return Ok(Some(XMatB { w: xm.w.iter().map(|&w| BigInt::from(w)).collect(), rows, cols, e: xm.e }));
    }
    let iv = side_exact(dir, man, name, rows * cols)?;
    Ok(Some(XMatB { w: iv.lo, rows, cols, e: iv.e }))
}

/// Exact rational n/d as a scalar interval at 2^-Q.
fn rat_iv(n: &BigInt, d: &BigInt, q: i64) -> IV {
    let (f, c) = divsh(n, d, q);
    IV::scalar(f, c, -q)
}

/// Parse a JSON number literal EXACTLY as (numerator, denominator).
pub(crate) fn parse_decimal_pub(s: &str) -> Option<(BigInt, BigInt)> { parse_decimal(s) }
fn parse_decimal(s: &str) -> Option<(BigInt, BigInt)> {
    let s = s.trim();
    let (mant, exp10) = match s.find(|c| c == 'e' || c == 'E') {
        Some(i) => (&s[..i], s[i + 1..].parse::<i64>().ok()?),
        None => (s, 0),
    };
    let neg = mant.starts_with('-');
    let mant = mant.trim_start_matches(['-', '+']);
    let (ip, fp) = match mant.find('.') {
        Some(i) => (&mant[..i], &mant[i + 1..]),
        None => (mant, ""),
    };
    let digits = format!("{ip}{fp}");
    let mut num: BigInt = digits.parse().ok()?;
    if neg {
        num = -num;
    }
    let mut den = BigInt::one();
    let scale = exp10 - fp.len() as i64;
    let ten = BigInt::from(10);
    if scale >= 0 {
        num *= ten.pow(scale as u32);
    } else {
        den *= ten.pow((-scale) as u32);
    }
    Some((num, den))
}

/// The arch record's decimal constants, read from the JSON TEXT so 0.22
/// is 11/50 and not the f32 the C parser produced.
pub(crate) fn json_number(text: &str, key: &str) -> Option<(BigInt, BigInt)> {
    let pat = format!("\"{key}\"");
    let i = text.find(&pat)? + pat.len();
    let rest = text[i..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest.find(|c: char| c == ',' || c == '}' || c == '\n' || c == ' ').unwrap_or(rest.len());
    parse_decimal(&rest[..end])
}

/* --------------------------------------------------------- the state */

pub struct XLayer {
    pub q: XMat, pub k: XMat, pub v: XMat, pub o: XMat,
    pub gate: Option<XMat>, pub up: Option<XMat>, pub down: Option<XMat>,
    pub experts: Vec<(XMat, XMat, XMat)>,
    pub shared: Option<(XMat, XMat, XMat)>,
    /// side tensors read EXACTLY from the artifact (kind dyad; legacy fp32 declared)
    pub ln1: IV, pub ln2: IV,
    pub sinks: Option<IV>,
    pub router: Option<XMatB>,
}

pub struct ExactState {
    pub p: i64,
    pub q: i64,
    pub layers: Vec<XLayer>,
    /// embedding table + head, decoded EXACTLY from the coded streams
    /// (fsc 2: embeddings ARE coded tensors); head None => tied
    pub emb: XMatB,
    pub head: Option<XMatB>,
    pub norm_f: IV,
    /// arch constants as exact rationals (n, d); attn_mult may be 1/sqrt(dh)
    pub eps: (BigInt, BigInt),
    pub theta: (BigInt, BigInt),
    pub emb_m: (BigInt, BigInt),
    pub res_m: (BigInt, BigInt),
    pub log_s: (BigInt, BigInt),
    pub attn_m: Option<(BigInt, BigInt)>,
    /// tokens seen since reset (replayed on refinement)
    pub tokens: Vec<usize>,
    /// exact KV cache: [layer][pos] (k, v) — the coded KV
    pub kc: Vec<Vec<Option<(IV, IV)>>>,
    /// last certified logits
    pub logits: Option<IV>,
    pub width_bits: i64,
    pub refinements: u32,
}

pub fn build(m: &Model, dir: &str) -> Result<ExactState, String> {
    let text = std::fs::read_to_string(format!("{dir}/arch.json")).map_err(|_| "exact core needs arch.json (decimal constants are parsed exactly from its text)".to_string())?;
    let num = |k: &str, dflt: Option<(i64, i64)>| -> Result<Option<(BigInt, BigInt)>, String> {
        match json_number(&text, k) {
            Some(v) => Ok(Some(v)),
            None => Ok(dflt.map(|(n, d)| (BigInt::from(n), BigInt::from(d)))),
        }
    };
    let one = Some((1, 1));
    // The exact core reads every non-coded number from the ARTIFACT itself
    // (kind dyad — the exact dyadic each f32 was; i32 perms), never through
    // the fp core's f32 copies. Legacy fs3c 1 fp32 sidecars are read via
    // f32_exact and the manifest reader has already declared them legacy.
    let man = crate::read_manifest(dir)?;
    let a = &m.arch;
    let (d, vsz) = (a.d as usize, a.v as usize);
    let emb = table_exact(dir, &man, "embed_tokens", vsz, d)?.ok_or("exact core: no embed_tokens")?;
    let head = table_exact(dir, &man, "lm_head", vsz, d)?;
    let norm_f = side_exact(dir, &man, "norm.weight", d)?;
    let mut layers = Vec::new();
    for (li, l) in m.layers.iter().enumerate() {
        let ffn = |f: &crate::model::Ffn| -> Option<(XMat, XMat, XMat)> {
            Some((XMat::from_cmat(f.gate.as_ref()?), XMat::from_cmat(f.up.as_ref()?), XMat::from_cmat(f.down.as_ref()?)))
        };
        let dense = ffn(&l.mlp);
        let pfx = format!("layers.{li}");
        let sinks = if l.sinks.is_some() { Some(side_exact(dir, &man, &format!("{pfx}.self_attn.sinks"), a.h as usize)?) } else { None };
        let router = if l.router.is_some() {
            Some(table_exact(dir, &man, &format!("{pfx}.block_sparse_moe.router"), a.n_experts as usize, d)?.ok_or(format!("exact core: layer {li}: no router"))?)
        } else { None };
        layers.push(XLayer {
            q: XMat::from_cmat(&l.q), k: XMat::from_cmat(&l.k), v: XMat::from_cmat(&l.v), o: XMat::from_cmat(&l.o),
            gate: dense.as_ref().map(|_| XMat::from_cmat(l.mlp.gate.as_ref().unwrap())),
            up: dense.as_ref().map(|_| XMat::from_cmat(l.mlp.up.as_ref().unwrap())),
            down: dense.as_ref().map(|_| XMat::from_cmat(l.mlp.down.as_ref().unwrap())),
            experts: l.experts.iter().filter_map(ffn).collect(),
            shared: ffn(&l.shared),
            ln1: side_exact(dir, &man, &format!("{pfx}.input_layernorm.weight"), d)?,
            ln2: side_exact(dir, &man, &format!("{pfx}.post_attention_layernorm.weight"), d)?,
            sinks,
            router,
        });
    }
    let p0 = std::env::var("FC_EXACT_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(96);
    Ok(ExactState {
        p: p0,
        q: p0 + 32,
        layers,
        emb,
        head,
        norm_f,
        eps: num("rms_norm_eps", Some((1, 100000)))?.unwrap(),
        theta: num("rope_theta", Some((10000, 1)))?.unwrap(),
        emb_m: num("embedding_multiplier", one)?.unwrap(),
        res_m: num("residual_multiplier", one)?.unwrap(),
        log_s: num("logits_scaling", one)?.unwrap(),
        attn_m: num("attention_multiplier", None)?,
        tokens: Vec::new(),
        kc: (0..m.layers.len()).map(|_| Vec::new()).collect(),
        logits: None,
        width_bits: 0,
        refinements: 0,
    })
}

impl ExactState {
    pub fn reset(&mut self) {
        self.tokens.clear();
        for c in self.kc.iter_mut() {
            c.clear();
        }
        self.logits = None;
    }
}

/// One position of the exact forward. `layers_fp` gives the fp32 sidecars
/// (norm gains, sinks, router) which are read EXACTLY. Returns the
/// certified logits (or NeedPrecision).
fn step(m: &Model, st: &mut ExactState, pos: usize) -> R<IV> {
    let a = &m.arch;
    let (p, q) = (st.p, st.q);
    let (d, h, kvh, dh) = (a.d as usize, a.h as usize, a.kvh as usize, a.dh as usize);
    let l_n = a.l as usize;
    let grp = h / kvh;
    let tok = st.tokens[pos];
    let one_iv = |n: usize| IV::exact(vec![BigInt::one(); n], 0);
    let cst = |r: &(BigInt, BigInt)| rat_iv(&r.0, &r.1, q);
    let eps_iv = cst(&st.eps);
    let emb_m = cst(&st.emb_m);
    let res_m = cst(&st.res_m);
    let attn_m = match &st.attn_m {
        Some(r) => cst(r),
        None => iv_rsqrt_scalar(&IV::exact(vec![BigInt::from(dh as i64)], 0), q, p)?,
    };

    // embedding row: a row decode of the coded table, exact
    let mut hres = st.emb.row_iv(tok).scale_iv(&emb_m, p);

    // RoPE enclosures for this position: theta_i = exp(-(2i/dh) ln theta)
    let half = dh / 2;
    let (thm, thd) = (&st.theta.0, &st.theta.1);
    let ln_th = {
        // ln(n/d) = ln n - ln d, both exact integers
        let (nl, nh) = ln_fixed(thm, 0, q);
        let (dl, dh_) = ln_fixed(thd, 0, q);
        (nl - dh_, nh - dl)
    };
    let (mut cl, mut ch, mut sl, mut sh) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..half {
        let num = BigInt::from(-2 * i as i64);
        let dhb = BigInt::from(dh as i64);
        let c0 = floor_div(&(&num * &ln_th.0), &dhb).min(floor_div(&(&num * &ln_th.1), &dhb));
        let c1 = ceil_div(&(&num * &ln_th.0), &dhb).max(ceil_div(&(&num * &ln_th.1), &dhb));
        let f = iv_exp(&IV::scalar(c0, c1, -q), q, p);
        let ang = f.scale_exact(&BigInt::from(pos as i64), 0, p);
        let ra = cos_sin_fixed(&ang.lo[0], ang.e, q);
        let rb = cos_sin_fixed(&ang.hi[0], ang.e, q);
        let dw = &ang.hi[0] - &ang.lo[0];
        let s_ = ang.e + q;
        let w = if s_ >= 0 { dw << (s_ as usize) } else { shr_floor(&dw, -s_) + 1 };
        cl.push((ra.0 .0).min(rb.0 .0) - &w); ch.push((ra.0 .1).max(rb.0 .1) + &w);
        sl.push((ra.1 .0).min(rb.1 .0) - &w); sh.push((ra.1 .1).max(rb.1 .1) + &w);
    }
    let cos_iv = IV { lo: cl, hi: ch, e: -q }.rounded(p);
    let sin_iv = IV { lo: sl, hi: sh, e: -q }.rounded(p);
    let rope = |v: &IV, nheads: usize, p: i64| -> IV {
        let mut out: Option<IV> = None;
        for hh in 0..nheads {
            let a_ = v.slice(hh * dh, hh * dh + half);
            let b_ = v.slice(hh * dh + half, (hh + 1) * dh);
            let first = a_.mul(&cos_iv, p).add(&b_.mul(&sin_iv, p).scale_exact(&BigInt::from(-1), 0, p), p);
            let second = b_.mul(&cos_iv, p).add(&a_.mul(&sin_iv, p), p);
            let blk = first.concat(&second);
            out = Some(match out { None => blk, Some(o) => o.concat(&blk) });
        }
        out.unwrap()
    };
    let rms = |x: &IV, g: &IV| -> R<IV> {
        let n = x.len();
        let ms = x.sq_sum(p);
        let nb = BigInt::from(n as i64);
        let ms = IV::scalar(floor_div(&(&ms.lo[0] << (q as usize)), &nb), ceil_div(&(&ms.hi[0] << (q as usize)), &nb), ms.e - q).rounded(p);
        let ms = ms.add(&eps_iv, p);
        let r = iv_rsqrt_scalar(&ms, q, p)?;
        Ok(x.scale_iv(&r, p).mul(g, p))
    };
    let silu_mlp = |gate: &XMat, up: &XMat, down: &XMat, xn: &IV| -> R<IV> {
        let a_ = iv_silu(&gate.gemv(xn, p), q, p)?;
        let b_ = up.gemv(xn, p);
        Ok(down.gemv(&a_.mul(&b_, p), p))
    };

    for li in 0..l_n {
        let xl: &XLayer = &st.layers[li];
        let xn = rms(&hres, &xl.ln1)?;
        let qv = rope(&xl.q.gemv(&xn, p), h, p);
        let kv_ = rope(&xl.k.gemv(&xn, p), kvh, p);
        let vv = xl.v.gemv(&xn, p);
        if st.kc[li].len() <= pos {
            st.kc[li].resize(pos + 1, None);
        }
        st.kc[li][pos] = Some((kv_, vv));
        let window = a.sliding_window as usize;
        let lo_t = if window > 0 && a.sliding(li) { (pos + 1).saturating_sub(window) } else { 0 };
        let mut att: Option<IV> = None;
        for hh in 0..h {
            let kvi = hh / grp;
            let qh = qv.slice(hh * dh, (hh + 1) * dh);
            let mut svals: Vec<IV> = Vec::new();
            for t in lo_t..=pos {
                let (kt, _) = st.kc[li][t].as_ref().unwrap();
                let kh = kt.slice(kvi * dh, (kvi + 1) * dh);
                svals.push(qh.dot(&kh, p).scale_iv(&attn_m, p));
            }
            let e = svals.iter().map(|s| s.e).min().unwrap();
            let s_iv = IV { lo: svals.iter().map(|s| s.align(e).lo[0].clone()).collect(), hi: svals.iter().map(|s| s.align(e).hi[0].clone()).collect(), e };
            let (w, den, c) = softmax_iv(&s_iv, q, p)?;
            let mut o = IV::zeros(dh);
            for (j, t) in (lo_t..=pos).enumerate() {
                let (_, vt) = st.kc[li][t].as_ref().unwrap();
                let vh = vt.slice(kvi * dh, (kvi + 1) * dh);
                o = o.add(&vh.scale_iv(&w.el(j), p), p);
            }
            if let Some(sk) = &xl.sinks {
                // gate = den / (den + exp(sink - c)); no ln needed
                let sink = sk.slice(hh, hh + 1);
                let sc = sink.add(&IV::scalar(-&c, -&c, s_iv.e), p);
                let es = iv_exp(&sc, q, p);
                let g = den.mul(&iv_recip(&den.add(&es, p), q, p)?, p);
                o = o.scale_iv(&g, p);
            }
            att = Some(match att { None => o, Some(x) => x.concat(&o) });
        }
        let ao = xl.o.gemv(&att.unwrap(), p);
        hres = hres.add(&ao.scale_iv(&res_m, p), p);

        let xn = rms(&hres, &xl.ln2)?;
        let mlp = if let Some(rmat) = &xl.router {
            let n_exp = a.n_experts as usize;
            let rl = rmat.gemv(&xn, p);
            let mut rem: Vec<usize> = (0..n_exp).collect();
            let mut sel = Vec::new();
            for _ in 0..a.top_k as usize {
                let mut best = rem[0];
                for &c_ in &rem[1..] {
                    if cmp_gt(&rl.el(c_), &rl.el(best))? {
                        best = c_;
                    }
                }
                sel.push(best);
                rem.retain(|&x| x != best);
            }
            let s_iv = IV { lo: sel.iter().map(|&i| rl.lo[i].clone()).collect(), hi: sel.iter().map(|&i| rl.hi[i].clone()).collect(), e: rl.e };
            let (g, _, _) = softmax_iv(&s_iv, q, p)?;
            let mut acc = IV::zeros(d);
            for (gi, &ei) in sel.iter().enumerate() {
                let (ga, up, dn) = &xl.experts[ei];
                acc = acc.add(&silu_mlp(ga, up, dn, &xn)?.scale_iv(&g.el(gi), p), p);
            }
            if let Some((ga, up, dn)) = &xl.shared {
                acc = acc.add(&silu_mlp(ga, up, dn, &xn)?, p);
            }
            acc
        } else {
            silu_mlp(xl.gate.as_ref().unwrap(), xl.up.as_ref().unwrap(), xl.down.as_ref().unwrap(), &xn)?
        };
        hres = hres.add(&mlp.scale_iv(&res_m, p), p);
        let _ = one_iv;
    }
    let xf = rms(&hres, &st.norm_f)?;
    // head: the coded table (tied => the embedding table), exact rows
    let hm: &XMatB = st.head.as_ref().unwrap_or(&st.emb);
    let lg = hm.gemv(&xf, p);
    // divide by logits_scaling exactly (rational): times d/n
    let inv = rat_iv(&st.log_s.1, &st.log_s.0, q);
    Ok(lg.scale_iv(&inv, p))
}

/// BigInt-weight matrix (index-read tables: embedding, head, router), same gemv.
pub struct XMatB {
    pub w: Vec<BigInt>,
    pub rows: usize,
    pub cols: usize,
    pub e: i64,
}
impl XMatB {
    /// One row as an exact IV (embedding lookup = a row decode).
    pub fn row_iv(&self, r: usize) -> IV {
        IV::exact(self.w[r * self.cols..(r + 1) * self.cols].to_vec(), self.e)
    }
    fn gemv(&self, x: &IV, p: i64) -> IV {
        let mut lo = Vec::with_capacity(self.rows);
        let mut hi = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let (mut sl, mut sh) = (BigInt::zero(), BigInt::zero());
            for j in 0..self.cols {
                let w = &self.w[r * self.cols + j];
                if w.is_positive() {
                    sl += &x.lo[j] * w; sh += &x.hi[j] * w;
                } else if w.is_negative() {
                    sl += &x.hi[j] * w; sh += &x.lo[j] * w;
                }
            }
            lo.push(sl); hi.push(sh);
        }
        IV { lo, hi, e: self.e + x.e }.rounded(p)
    }
}

fn certified_argmax(lg: &IV) -> R<usize> {
    let mut best = 0usize;
    for i in 1..lg.len() {
        if cmp_gt(&lg.el(i), &lg.el(best))? {
            best = i;
        }
    }
    for i in 0..lg.len() {
        if i != best && !(lg.lo[best] > lg.hi[i]) {
            return Err(NeedPrecision("argmax not certified".into()));
        }
    }
    Ok(best)
}

/// Run position `pos` for `token`, replaying from 0 at higher precision
/// whenever a decision cannot be certified. Certification for the harness
/// boundary: argmax separable and logit width < 2^-FC_EXACT_WIDTH (default 40).
pub fn forward(m: &Model, st: &mut ExactState, token: usize, pos: usize) -> Result<IV, String> {
    if st.tokens.len() != pos {
        // out-of-order use: treat as a fresh sequence from this position's history
        st.tokens.truncate(pos);
    }
    st.tokens.push(token);
    let want = -(std::env::var("FC_EXACT_WIDTH").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(40));
    loop {
        // replay from the first position lacking a cache entry
        let start = st.kc[0].iter().position(|c| c.is_none()).unwrap_or(st.kc[0].len()).min(pos);
        let mut res: R<IV> = Err(NeedPrecision("no positions".into()));
        for pp in start..=pos {
            res = step(m, st, pp);
            if res.is_err() {
                break;
            }
        }
        let outcome = res.and_then(|lg| {
            certified_argmax(&lg)?;
            if lg.width_bits() > want {
                return Err(NeedPrecision(format!("logit width 2^{} > 2^{want}", lg.width_bits())));
            }
            Ok(lg)
        });
        match outcome {
            Ok(lg) => {
                st.width_bits = lg.width_bits();
                st.logits = Some(lg.clone());
                return Ok(lg);
            }
            Err(NeedPrecision(why)) => {
                st.refinements += 1;
                let np = st.p * 2;
                eprintln!("lm-rs exact: P={} : {why} — replaying {} positions at P={np}", st.p, pos + 1);
                if np > 4096 {
                    return Err("exact core: precision cap 4096 bits reached without a certificate".into());
                }
                st.p = np;
                st.q = np + 32;
                for c in st.kc.iter_mut() {
                    c.clear();
                }
            }
        }
    }
}

/// -log softmax(lg)[target] as an interval (lo, hi, e).
pub fn nll(lg: &IV, target: usize, q: i64, p: i64) -> Result<IV, String> {
    let (_, den, c) = softmax_iv(lg, q, p).map_err(|e| e.0)?;
    let lt = IV::scalar(&lg.lo[target] - &c, &lg.hi[target] - &c, lg.e);
    let ln_den = iv_ln_scalar(&den, q, p).map_err(|e| e.0)?;
    Ok(ln_den.add(&lt.scale_exact(&BigInt::from(-1), 0, p), p))
}

/// Decimal rendering of a dyadic m·2^e with `digits` fractional digits,
/// exact integer arithmetic (floor for lo, ceil for hi is the caller's job
/// via `up`).
pub fn dyadic_decimal(m: &BigInt, e: i64, digits: u32, up: bool) -> String {
    let ten = BigInt::from(10).pow(digits);
    let scaled = m * &ten;
    let v = if up { shr_ceil(&scaled, -e) } else { shr_floor(&scaled, -e) };
    let (v, neg) = if v.is_negative() { (-v, true) } else { (v, false) };
    let s = v.to_string();
    let s = if s.len() <= digits as usize { format!("{}{}", "0".repeat(digits as usize + 1 - s.len()), s) } else { s };
    let (ip, fp) = s.split_at(s.len() - digits as usize);
    format!("{}{ip}.{fp}", if neg { "-" } else { "" })
}

/// THE ONLY FLOAT CONVERSION: midpoint of the certified interval to f32,
/// for the C harness's `float *logits`. Declared at the boundary.
pub fn to_f32_mid(lg: &IV, out: &mut [f32]) {
    for i in 0..lg.len() {
        let mid = &lg.lo[i] + &lg.hi[i];  // 2*mid at 2^e
        // convert exactly-as-possible: take top 64 bits
        let b = bits(&mid);
        let sh = (b - 62).max(0);
        let t = shr_floor(&mid, sh).to_i64().unwrap_or(0);
        out[i] = (t as f64 * (2f64).powi((lg.e - 1 + sh) as i32)) as f32;
    }
}
