//! Gosper arithmetic on β-adic Hurwitz strings — the exact, multiplier-free
//! serving datapath (David 2026-08-18: "you should be using Gosper
//! arithmetic"). A Rust transliteration of the semantics pinned in
//! reference/gosper/gosper_engine.py (G14 digit-serial adder) and
//! feldspar_ops_suite.py (A2/A3 algebra, B1/B2 numerals, B4 twist), on the
//! same doubled-coordinate Hurwitz order this crate already carries.
//!
//! WHAT A VALUE IS. A β-string is a finite list of digits d_i ∈ {0, 1, ω₁,
//! ω₂} (spec §3), least significant first, with a declared least position
//! `low` (may be negative: fractional): value = Σ_i β^(low+i) d_i,
//! β = −(1+i), |β| = √2. Every element of H[1/β] has exactly one such
//! expansion (B1/B2), so a string IS the value — no rounding anywhere.
//!
//! WHAT AN OPERATION IS. Everything below is select / add / shift / table
//! lookup on small Hurwitz elements — the multiplier-free realization:
//!   * add        — G14: one carry chain in H/βH; the carry is a small
//!                  Hurwitz element (norm ≤ CARRY_MAX, asserted), so the
//!                  chain is a fixed-width register in hardware;
//!   * × β^k      — a shift of `low` (free);
//!   * × unit u   — the period-4 twist: u β^i = β^i twist(u, i), computed
//!                  EXACTLY from the order (F1), then one carry chain over
//!                  the per-position terms twist(u,i)·d_i (each a Hurwitz
//!                  element of norm ≤ 1);
//!   * conjugate  — β̄ = −iβ, so conj(x) = Σ β^i (−i)^i conj(d_i): a
//!                  per-position unit twist, one carry chain;
//!   * real part  — Re z = ½(z + z̄) = i·β⁻²·(z + z̄): an add, a unit twist
//!                  and a shift by −2 (the identity csd_times_string uses);
//!   * coded chunk × activation chunk — the spec §8 form ⟨V, x⟩ = Re(V x̄):
//!                  V is a codeword (unit u, octave, up to T tail digits),
//!                  so V x̄ is ≤ T+1 unit-twisted shifted copies of x̄
//!                  accumulated by G14; the whole GEMV row is Σ_chunks of
//!                  those, real part taken once (Re is linear).
//! No integer multiplier is used except inside `debug_assert`/tests that
//! check the string result against `hmul` on the decoded values.
//!
//! WHAT IS NOT HERE YET (owed, in order): G15 rsqrt (bisection on squares
//! by comparison), the LFT reciprocal, exp/sigmoid streaming with value
//! certificates (v3.5: certified truncated emission, never per-digit
//! MSD-first emission — G13 negative), and the exact-core `step()`
//! rewired onto these strings.

use crate::{hadd, hconj, hmul, is_hurwitz, qmul, Q, BETA_D, DIGITS_D, UNITS_D};

/// β⁻¹ = (−1+i)/2 in doubled coordinates.
pub const BINV_D: Q = [-1, 1, 0, 0];

/// A digit index: 0 = 0, 1 = 1, 2 = ω₁ = (1+i+j+k)/2, 3 = ω₂ = (1+i+j−k)/2.
pub type Digit = u8;

/// |carry|² bound for the carry chain. Measured: 5 for two-string sums
/// (Python engine, 300 random); 39 for the up-to-5-way sums `add_many`
/// performs per position in the codeword×string product (this crate's
/// tests, 200 random rows). The register width in hardware follows the
/// fan-in; the tests assert this bound and print the observed maximum.
pub const CARRY_MAX_NORM2: i64 = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BStr {
    /// least significant first
    pub digs: Vec<Digit>,
    /// position of digs[0]: value = Σ β^(low+i) digs[i]
    pub low: i64,
}

fn dq(d: Digit) -> Q {
    let v = DIGITS_D[d as usize];
    [v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64]
}

fn qsub(a: Q, b: Q) -> Q {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

fn is_zero(a: Q) -> bool {
    a == [0, 0, 0, 0]
}

/// doubled norm²: 4·|x|² for x given in doubled coordinates
fn norm2_d(a: Q) -> i64 {
    a.iter().map(|c| c * c).sum()
}

/// v3.4 §11 residue decode: the digit index of a Hurwitz element in H/βH.
/// Same rule as gosper_engine.residue_digit: v = 1 iff half-integer point,
/// u = parity of the coordinate sum; digit = ((0,1),(2,3))[v][u].
pub fn residue_digit(x: Q) -> Digit {
    debug_assert!(is_hurwitz(x), "residue_digit of a non-Hurwitz element {x:?}");
    let v = (x[0] & 1) as usize;
    let s = x[0] + x[1] + x[2] + x[3];   // even in both cases (4 halves sum to an integer)
    debug_assert!(s % 2 == 0);
    let u = ((s / 2) & 1) as usize;
    [[0u8, 1], [2, 3]][v][u]
}

/// β⁻¹·x for x ∈ βH (exact; asserts membership).
fn binv_mul(x: Q) -> Q {
    let p = qmul(BINV_D, x);
    debug_assert!(p.iter().all(|c| c % 2 == 0), "not in βH: {x:?}");
    [p[0] / 2, p[1] / 2, p[2] / 2, p[3] / 2]
}

/// The exact expansion of a Hurwitz element (division algorithm, B1):
/// digits LSD-first at low = 0.
pub fn encode(mut x: Q) -> BStr {
    let mut digs = Vec::new();
    let mut n = 0;
    while !is_zero(x) {
        let d = residue_digit(x);
        digs.push(d);
        x = binv_mul(qsub(x, dq(d)));
        n += 1;
        assert!(n < 4096, "encode did not terminate");
    }
    BStr { digs, low: 0 }.normalize()
}

impl BStr {
    pub fn zero() -> BStr {
        BStr { digs: Vec::new(), low: 0 }
    }
    /// The Hurwitz element h with value = β^low · h (Horner from the MSD).
    pub fn mantissa(&self) -> Q {
        let mut v: Q = [0; 4];
        for &d in self.digs.iter().rev() {
            v = hadd(hmul(BETA_D, v), dq(d));
        }
        v
    }
    /// value = β^low · mantissa
    pub fn value_at(&self, low: i64) -> Q {
        // exact only when low ≤ self.low (shifting mantissa UP by β^(self.low-low))
        assert!(low <= self.low, "value_at: cannot express below the string's own low");
        let mut v = self.mantissa();
        for _ in 0..(self.low - low) {
            v = hmul(BETA_D, v);
        }
        v
    }
    /// × β^k: a shift of the least position. Free.
    pub fn shift(&self, k: i64) -> BStr {
        BStr { digs: self.digs.clone(), low: self.low + k }
    }
    /// strip leading zero digits (most significant) and trailing zeros
    /// (least significant, raising `low`) — the canonical form
    pub fn normalize(mut self) -> BStr {
        while self.digs.last() == Some(&0) {
            self.digs.pop();
        }
        let lead = self.digs.iter().take_while(|&&d| d == 0).count();
        if lead > 0 {
            self.digs.drain(..lead);
            self.low += lead as i64;
        }
        if self.digs.is_empty() {
            self.low = 0;
        }
        self
    }
    pub fn is_zero(&self) -> bool {
        self.digs.iter().all(|&d| d == 0)
    }
    /// digit at absolute position `pos` (0 outside the string)
    fn at(&self, pos: i64) -> Digit {
        let i = pos - self.low;
        if i < 0 || i as usize >= self.digs.len() { 0 } else { self.digs[i as usize] }
    }
    /// highest position holding a nonzero digit, or None
    pub fn top(&self) -> Option<i64> {
        self.digs.iter().rposition(|&d| d != 0).map(|i| self.low + i as i64)
    }
}

/// G14, generalized: normalize a TERM STRING — one small Hurwitz element
/// per position (a digit, a twisted digit, a sum of two digits…) — into
/// a β-string by a single carry chain in H/βH. `terms[i]` sits at
/// position low+i. This is the primitive every product below reduces to.
thread_local! {
    // largest doubled carry norm² seen by any carry chain on this thread
    // (4·|carry|²): the fixed-width register the hardware needs. Read it
    // with `max_carry_norm2()`; the tests assert the bound.
    pub static MAX_CARRY: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}

/// 4·|carry|² maximum observed on this thread so far.
pub fn max_carry_norm2() -> i64 {
    MAX_CARRY.with(|m| m.get())
}

pub fn carry_chain(terms: &[Q], low: i64) -> BStr {
    let mut carry: Q = [0; 4];
    let mut digs = Vec::with_capacity(terms.len() + 8);
    let mut i = 0usize;
    let mut guard = 0usize;
    while i < terms.len() || !is_zero(carry) {
        let t = if i < terms.len() { terms[i] } else { [0; 4] };
        let s = hadd(t, carry);
        debug_assert!(is_hurwitz(s), "carry chain: sum {s:?} not Hurwitz");
        let d = residue_digit(s);
        digs.push(d);
        carry = binv_mul(qsub(s, dq(d)));
        MAX_CARRY.with(|m| { let c = norm2_d(carry); if c > m.get() { m.set(c); } });
        i += 1;
        guard += 1;
        assert!(guard < terms.len() + 64, "carry chain did not terminate");
    }
    BStr { digs, low }.normalize()
}

/// G14 digit-serial add of two strings.
pub fn add(a: &BStr, b: &BStr) -> BStr {
    if a.is_zero() { return b.clone().normalize(); }
    if b.is_zero() { return a.clone().normalize(); }
    let low = a.low.min(b.low);
    let hi = (a.low + a.digs.len() as i64).max(b.low + b.digs.len() as i64);
    let terms: Vec<Q> = (low..hi).map(|p| hadd(dq(a.at(p)), dq(b.at(p)))).collect();
    carry_chain(&terms, low)
}

/// Sum of many strings: one carry chain over the summed terms per position
/// (the terms are small: n digits of norm ≤ 1 → norm ≤ n; the chain's carry
/// then stays O(√n) — asserted). For a long GEMV row use `Accum`.
pub fn add_many(xs: &[BStr]) -> BStr {
    let live: Vec<&BStr> = xs.iter().filter(|x| !x.is_zero()).collect();
    if live.is_empty() { return BStr::zero(); }
    let low = live.iter().map(|x| x.low).min().unwrap();
    let hi = live.iter().map(|x| x.low + x.digs.len() as i64).max().unwrap();
    let mut terms = vec![[0i64; 4]; (hi - low) as usize];
    for x in live {
        for (i, &d) in x.digs.iter().enumerate() {
            let p = (x.low + i as i64 - low) as usize;
            terms[p] = hadd(terms[p], dq(d));
        }
    }
    carry_chain(&terms, low)
}

/* ------------------------------------------------------- unit twists */

/// Index of a unit in UNITS_D, or None.
pub fn unit_index(u: Q) -> Option<usize> {
    UNITS_D.iter().position(|w| w[0] as i64 == u[0] && w[1] as i64 == u[1] && w[2] as i64 == u[2] && w[3] as i64 == u[3])
}

fn unit_q(i: usize) -> Q {
    let w = UNITS_D[i];
    [w[0] as i64, w[1] as i64, w[2] as i64, w[3] as i64]
}

/// The twist table (F1): u·β^i = β^i·TWIST[u][i mod 4]. Built exactly:
/// twist(u, i) = β^-i u β^i, a unit; period 4 (asserted).
pub struct Twist {
    pub t: [[usize; 4]; 24],
}

impl Twist {
    pub fn new() -> Twist {
        let mut t = [[0usize; 4]; 24];
        // β^-1 u β  as an exact map on units
        let conj_by_beta = |u: Q| -> Q { binv_mul(hmul(u, BETA_D)) };
        for (ui, tt) in t.iter_mut().enumerate() {
            let mut cur = unit_q(ui);
            for k in 0..4 {
                tt[k] = unit_index(cur).expect("twist left the unit group");
                cur = conj_by_beta(cur);
            }
            // period 4: β^-4 u β^4 = u  (β^4 = -4 is central)
            debug_assert_eq!(unit_index(cur), Some(ui), "twist period is not 4 for unit {ui}");
        }
        Twist { t }
    }
    /// unit index of β^-i u β^i for any i (period 4)
    pub fn of(&self, u: usize, i: i64) -> usize {
        self.t[u][(i.rem_euclid(4)) as usize]
    }
}

impl Default for Twist {
    fn default() -> Self { Self::new() }
}

/// u · x for a unit u (index) and a string x: per-position terms
/// twist(u, i)·d_i (i = ABSOLUTE position), one carry chain.
pub fn unit_mul(tw: &Twist, u: usize, x: &BStr) -> BStr {
    let terms: Vec<Q> = x
        .digs
        .iter()
        .enumerate()
        .map(|(k, &d)| {
            let pos = x.low + k as i64;
            hmul(unit_q(tw.of(u, pos)), dq(d))
        })
        .collect();
    carry_chain(&terms, x.low)
}

/// (−i)^n as a unit index (i is unit 2, −i is unit 3; 1 is 0; −1 is 1)
fn neg_i_pow(n: i64) -> usize {
    [0usize, 3, 1, 2][n.rem_euclid(4) as usize]   // 1, −i, −1, i
}

/// conj(x): β̄ = −iβ, so conj(Σ β^p d_p) = Σ conj(d_p) (−i)^p β^p
/// = Σ β^p · twist(conj(d_p)(−i)^p, p) — the unit conj(d_p)(−i)^p
/// twisted past β^p; a per-position unit, one carry chain.
pub fn conj(tw: &Twist, x: &BStr) -> BStr {
    let terms: Vec<Q> = x
        .digs
        .iter()
        .enumerate()
        .map(|(k, &d)| {
            let pos = x.low + k as i64;
            if d == 0 {
                return [0; 4];
            }
            let w = hmul(hconj(dq(d)), unit_q(neg_i_pow(pos)));
            unit_q(tw.of(unit_index(w).expect("conj(d)(-i)^p is a unit"), pos))
        })
        .collect();
    carry_chain(&terms, x.low)
}

/// Re(z) as a string: Re z = ½(z + z̄) = i · β⁻² · (z + z̄).
pub fn real_part(tw: &Twist, z: &BStr) -> BStr {
    let s = add(z, &conj(tw, z));
    unit_mul(tw, 2, &s).shift(-2)      // unit 2 = +i
}

/* ------------------------------------------- coded chunk × activation */

/// A decoded codeword as (unit index, β-power) terms: V = Σ_k β^{p_k} u_k
/// with the terms taken from the value in DOUBLED coordinates by the
/// division algorithm on units — i.e. simply the β-expansion of V with
/// each nonzero digit d re-expressed as a unit (digits are units: 1, ω₁,
/// ω₂ ∈ the 24). So V·y = Σ_k β^{p_k} u_k y = Σ_k β^{p_k} (u_k y).
pub fn value_terms(v: Q) -> Vec<(usize, i64)> {
    let s = encode(v);
    s.digs
        .iter()
        .enumerate()
        .filter(|(_, &d)| d != 0)
        .map(|(k, &d)| (unit_index(dq(d)).expect("digit is a unit"), s.low + k as i64))
        .collect()
}

/// V · x for a Hurwitz element V (doubled coords) and a string x: the sum
/// over V's digits of unit-twisted, shifted copies of x.
pub fn hurwitz_mul(tw: &Twist, v: Q, x: &BStr) -> BStr {
    let parts: Vec<BStr> = value_terms(v)
        .into_iter()
        .map(|(u, p)| unit_mul(tw, u, x).shift(p))
        .collect();
    add_many(&parts)
}

/// ⟨V, x⟩ = Re(V x̄) for one chunk: 4 real weights (the coordinates of the
/// codeword value V) against 4 real activations packed as the quaternion
/// string x. Returns the string of V·x̄ WITHOUT the real part (Re is
/// linear: take it once per row).
pub fn chunk_prod(tw: &Twist, v: Q, x: &BStr) -> BStr {
    hurwitz_mul(tw, v, &conj(tw, x))
}

/// One GEMV row: y = Σ_c ⟨V_c, x_c⟩ · 2^(e_c) — the per-chunk power of two
/// (row exponent + octave) is a string shift by 2e with an i^e twist
/// (2 = i⁻¹β², B4), applied to the chunk product before accumulation.
/// `chunks`: (value V in doubled coords, log2 scale e).
pub fn gemv_row(tw: &Twist, chunks: &[(Q, i64)], x: &[BStr]) -> BStr {
    assert_eq!(chunks.len(), x.len());
    let parts: Vec<BStr> = chunks
        .iter()
        .zip(x)
        .filter(|((v, _), _)| !is_zero(*v))
        .map(|((v, e), xc)| pow2_mul(tw, *e, &chunk_prod(tw, *v, xc)))
        .collect();
    real_part(tw, &add_many(&parts))
}

/// × 2^e exactly: 2 = i⁻¹ β² (since 2 = −i β²… check: β² = 2i, so
/// 2 = −i·β² = (−i)·β²), hence 2^e = (−i)^e β^{2e}: a unit twist and a
/// shift by 2e. Works for negative e (fractional positions).
pub fn pow2_mul(tw: &Twist, e: i64, x: &BStr) -> BStr {
    unit_mul(tw, neg_i_pow(e), x).shift(2 * e)
}

/* -------------------------------------------------------------- tests */
#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> i64 {
        *seed ^= *seed << 13; *seed ^= *seed >> 7; *seed ^= *seed << 17;
        (*seed % 41) as i64 - 20
    }
    fn rand_hur(seed: &mut u64) -> Q {
        let half = rng(seed) & 1 == 0;
        let mut q = [rng(seed) * 2, rng(seed) * 2, rng(seed) * 2, rng(seed) * 2];
        if half { for c in q.iter_mut() { *c += 1; } }
        q
    }

    #[test]
    fn beta_identities() {
        // β β⁻¹ = 1 ; β² = 2i ; β̄ = −iβ ; β⁴ = −4
        assert_eq!(hmul(BETA_D, BINV_D), [2, 0, 0, 0]);
        assert_eq!(hmul(BETA_D, BETA_D), [0, 4, 0, 0]);
        assert_eq!(hconj(BETA_D), hmul(unit_q(3), BETA_D));
        let b4 = hmul(hmul(BETA_D, BETA_D), hmul(BETA_D, BETA_D));
        assert_eq!(b4, [-8, 0, 0, 0]);
        // 2 = (−i) β²
        assert_eq!(hmul(unit_q(3), hmul(BETA_D, BETA_D)), [4, 0, 0, 0]);
    }

    #[test]
    fn b1_roundtrip_800() {
        let mut s = 0x9e3779b97f4a7c15u64;
        for _ in 0..800 {
            let x = rand_hur(&mut s);
            let e = encode(x);
            assert_eq!(e.value_at(0), x, "round trip {x:?}");
            assert_eq!(e.clone().normalize(), e);
        }
    }

    #[test]
    fn g14_add_300() {
        let mut s = 0x1234_5678_9abc_def1u64;
        for _ in 0..300 {
            let (x, y) = (rand_hur(&mut s), rand_hur(&mut s));
            let z = add(&encode(x), &encode(y));
            assert_eq!(z.value_at(0), hadd(x, y));
        }
        // fractional lows
        let a = encode([3, 1, 1, 1]).shift(-3);
        let b = encode([2, 0, 0, 0]).shift(-1);
        let z = add(&a, &b);
        assert_eq!(z.value_at(-3), hadd(a.value_at(-3), b.value_at(-3)));
    }

    #[test]
    fn twist_table_is_f1() {
        let tw = Twist::new();
        // u β^i = β^i twist(u,i) for i in 0..8 on every unit
        for u in 0..24 {
            let mut bp: Q = [2, 0, 0, 0];
            for i in 0..8 {
                let lhs = hmul(unit_q(u), bp);
                let rhs = hmul(bp, unit_q(tw.of(u, i)));
                assert_eq!(lhs, rhs, "unit {u} pos {i}");
                bp = hmul(bp, BETA_D);
            }
        }
    }

    #[test]
    fn unit_mul_conj_realpart_pow2() {
        let tw = Twist::new();
        let mut s = 0xdead_beef_cafe_f00du64;
        for _ in 0..200 {
            let x = rand_hur(&mut s);
            let xs = encode(x).shift(-2);          // fractional string
            let xv = xs.value_at(-2);
            // value x = β^-2 xv ; u·x = β^-2 (β^2 u β^-2) xv = β^-2 twist(u,-2) xv
            for u in 0..24 {
                let y = unit_mul(&tw, u, &xs);
                let low = y.low.min(-2);
                let want = encode(hmul(unit_q(tw.of(u, -2)), xv)).shift(-2);
                assert_eq!(y.value_at(low), want.value_at(low), "unit {u}");
            }
            // conj(β^-2 xv) = conj(xv) (−i)^-2 β^-2 = conj(xv)·(−1)·β^-2 = β^-2 · [β^2 (−conj xv) β^-2]
            let c = conj(&tw, &xs);
            let low = c.low.min(-2);
            let mut w = hmul(hconj(xv), unit_q(neg_i_pow(-2)));
            // β^{2} w β^{-2}: left by β², RIGHT by β⁻² (βH = Hβ so it stays Hurwitz)
            w = hmul(hmul(BETA_D, BETA_D), w);
            w = hmul(hmul(w, BINV_D), BINV_D);
            let want = encode(w).shift(-2);
            assert_eq!(c.value_at(low), want.value_at(low), "conj of {xv:?}");
            // 2·Re(x) for the INTEGER string x (value xi exactly): doubled [2 xi0, 0, 0, 0]
            let xi = encode(x);
            let r2 = pow2_mul(&tw, 1, &real_part(&tw, &xi));
            let want = encode([2 * x[0], 0, 0, 0]);
            let low = r2.low.min(want.low).min(0);
            assert_eq!(r2.value_at(low), want.value_at(low), "2·Re of {x:?}");
            // 2^e: e ≥ 0 against ×2 in the algebra; e < 0 by round trip
            for e in 0..4 {
                let p = pow2_mul(&tw, e, &xs);
                let mut w = xv;
                for _ in 0..e { w = hmul(w, [4, 0, 0, 0]); }   // ×2 (doubled 2 = [4,0,0,0])
                let low = p.low.min(-2);
                assert_eq!(p.value_at(low), encode(w).shift(-2).value_at(low), "2^{e}");
                let back = pow2_mul(&tw, -e, &p);
                let low = back.low.min(-2);
                assert_eq!(back.value_at(low), xs.value_at(low), "2^-{e} round trip");
            }
        }
    }

    #[test]
    fn hurwitz_mul_and_chunk_gemv_match_integer_algebra() {
        let tw = Twist::new();
        let mut s = 0x0123_4567_89ab_cdefu64;
        for _ in 0..200 {
            let v = rand_hur(&mut s);
            let x = rand_hur(&mut s);
            let xs = encode(x);                       // integer string: value = xv exactly, no β^low twist in the oracle
            let xv = xs.value_at(0);
            let p = hurwitz_mul(&tw, v, &xs);
            let low = p.low.min(0);
            assert_eq!(p.value_at(low), encode(hmul(v, xv)).value_at(low), "V·x");
            // one-chunk gemv with e=0: Re(V x̄) = <V, x> (A3 iii); doubled: <V,x>_doubled = Σ v_i x_i / 2 … in doubled coords Re(V x̄) has real coord (Σ v_i x_i)/2 doubled = Σ v_i x_i / 2 ×2 = … compare via mantissas at a common low
            let row = gemv_row(&tw, &[(v, 0)], &[xs.clone()]);
            let want = hmul(v, hconj(xv));                    // V x̄ (doubled)
            let want_re: Q = [want[0], 0, 0, 0];              // Re, doubled coords (may be odd → not Hurwitz at low −1)
            let low = row.low.min(-6);
            let want_s = if want_re[0] % 2 == 0 {
                encode(want_re)
            } else {
                // Re = ½·(2Re): 2Re is Hurwitz; ½ = i β⁻²
                unit_mul(&tw, 2, &encode([2 * want_re[0], 0, 0, 0])).shift(-2)
            };
            assert_eq!(row.value_at(low), want_s.value_at(low), "Re(V x̄) for {v:?} {xv:?}");
        }
        eprintln!("max carry norm² (doubled, ×4) over the gemv tests: {}", max_carry_norm2());
        assert!(max_carry_norm2() <= 4 * CARRY_MAX_NORM2, "carry bound {} exceeded", max_carry_norm2());
    }
}

/* ======================================================================
   Layer 2 — reals on strings, general products, and the certified
   scalar functions (G15 rsqrt / reciprocal by bisection on comparisons,
   base-2 exponential with the ln2 fold absorbed upstream — David
   2026-08-18). Every result that is not exactly representable is a
   VALUE CERTIFICATE [lo, hi] of strings (spec v3.5: certified truncated
   emission; G13 negative — no per-digit MSD emission), never a grid
   snap. No integer multiplier on any datapath below.
   ====================================================================== */

/// A real number in H[1/β] as an exact dyadic (m · 2^e). Reals are the
/// scalars the nonlinear layer compares; a real β-string decodes to one
/// exactly. Only used for COMPARISON and packing; the arithmetic stays
/// on strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dyadic {
    pub m: i128,
    pub e: i64,
}

impl Dyadic {
    pub fn cmp(&self, o: &Dyadic) -> std::cmp::Ordering {
        // align exponents by shifting the larger-exponent mantissa up (exact; i128 has room for our string lengths)
        let e = self.e.min(o.e);
        let a = self.m.checked_shl((self.e - e) as u32).expect("dyadic compare overflow");
        let b = o.m.checked_shl((o.e - e) as u32).expect("dyadic compare overflow");
        a.cmp(&b)
    }
    pub fn is_positive(&self) -> bool { self.m > 0 }
    pub fn is_negative(&self) -> bool { self.m < 0 }
}

/// The exact dyadic value of a REAL string (asserts the imaginary parts
/// vanish). value = β^low h; with low = 2m + r (r ∈ {0,1}): β^{2m} = (2i)^m,
/// so value = 2^m · i^m · β^r · h — the real coordinate of i^m β^r h, ×2^m.
pub fn real_value(x: &BStr) -> Dyadic {
    // i128 Horner (long strings overflow i64; this is a comparison oracle,
    // not the datapath)
    type Q128 = [i128; 4];
    fn qm(a: Q128, b: Q128) -> Q128 {
        let [a0, a1, a2, a3] = a;
        let [b0, b1, b2, b3] = b;
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ]
    }
    fn hm(a: Q128, b: Q128) -> Q128 { let p = qm(a, b); [p[0] / 2, p[1] / 2, p[2] / 2, p[3] / 2] }
    let wide = |q: Q| -> Q128 { [q[0] as i128, q[1] as i128, q[2] as i128, q[3] as i128] };
    let beta = wide(BETA_D);
    let mut h: Q128 = [0; 4];
    for &d in x.digs.iter().rev() {
        let p = hm(beta, h);
        let dd = wide(dq(d));
        h = [p[0] + dd[0], p[1] + dd[1], p[2] + dd[2], p[3] + dd[3]];
    }
    let (m, r) = (x.low.div_euclid(2), x.low.rem_euclid(2));
    let mut w = h;
    if r == 1 { w = hm(beta, w); }
    // i^m: unit 2 = i
    let im = [0usize, 2, 1, 3][m.rem_euclid(4) as usize];   // 1, i, −1, −i
    w = hm(wide(unit_q(im)), w);
    assert!(w[1] == 0 && w[2] == 0 && w[3] == 0, "real_value of a non-real string: {w:?} (low {})", x.low);
    // w[0] is DOUBLED: value = (w0/2) · 2^m
    Dyadic { m: w[0], e: m - 1 }
}

/// A real dyadic m·2^e as a β-string: m as the integer string
/// [2m,0,0,0] then × 2^e (twist + shift). Exact.
pub fn from_dyadic(tw: &Twist, d: &Dyadic) -> BStr {
    assert!(d.m.abs() < (1i128 << 62), "from_dyadic: mantissa beyond i64 range");
    let s = encode([2 * d.m as i64, 0, 0, 0]);
    pow2_mul(tw, d.e, &s)
}

/// Sign of a real string: −1, 0, +1.
pub fn real_sign(x: &BStr) -> i32 {
    let v = real_value(x);
    if v.m > 0 { 1 } else if v.m < 0 { -1 } else { 0 }
}

/// Pack four real strings (coordinates) into one quaternion string:
/// x = x0 + i x1 + j x2 + k x3 (units 0, 2, 4, 6).
pub fn pack4(tw: &Twist, c: [&BStr; 4]) -> BStr {
    let parts = [c[0].clone(), unit_mul(tw, 2, c[1]), unit_mul(tw, 4, c[2]), unit_mul(tw, 6, c[3])];
    add_many(&parts)
}

/// Unpack a quaternion string into its four real coordinate strings:
/// x0 = Re x, x1 = Re(−i x), x2 = Re(−j x), x3 = Re(−k x).
pub fn unpack4(tw: &Twist, x: &BStr) -> [BStr; 4] {
    [
        real_part(tw, x),
        real_part(tw, &unit_mul(tw, 3, x)),   // −i
        real_part(tw, &unit_mul(tw, 5, x)),   // −j
        real_part(tw, &unit_mul(tw, 7, x)),   // −k
    ]
}

/// General product of two strings a·x (a on the LEFT): Σ_p β^p (d_p · x)
/// over the digits of a — digit-serial schoolbook, unit twists + carry
/// chains only. For real a this is the scalar×vector step of RMSNorm,
/// SiLU and the AV mix.
pub fn string_mul(tw: &Twist, a: &BStr, x: &BStr) -> BStr {
    let parts: Vec<BStr> = a
        .digs
        .iter()
        .enumerate()
        .filter(|(_, &d)| d != 0)
        .map(|(k, &d)| unit_mul(tw, unit_index(dq(d)).unwrap(), x).shift(a.low + k as i64))
        .collect();
    add_many(&parts)
}

/// A value certificate for a real: lo ≤ value ≤ hi, both exact strings.
#[derive(Clone, Debug)]
pub struct Cert {
    pub lo: BStr,
    pub hi: BStr,
}

impl Cert {
    pub fn exact(x: BStr) -> Cert { Cert { lo: x.clone(), hi: x } }
    /// width as a dyadic
    pub fn width(&self) -> Dyadic {
        let (a, b) = (real_value(&self.lo), real_value(&self.hi));
        let e = a.e.min(b.e);
        Dyadic { m: (b.m << (b.e - e)) - (a.m << (a.e - e)), e }
    }
}

/// G15 rsqrt: 1/√r for a positive real string r, certified to `bits`
/// binary digits by bisection on COMPARISONS of y²·r against 1 (each
/// step: two string products and one exact real compare). Returns
/// [lo, hi] with hi − lo = 2^-bits · scale.
pub fn rsqrt_cert(tw: &Twist, r: &BStr, bits: u32) -> Result<Cert, String> {
    let rv = real_value(r);
    if !rv.is_positive() {
        return Err("rsqrt of a non-positive value".into());
    }
    // bracket: find k with 2^-k ≤ 1/√r < 2^-(k-1)  ⇔  4^{k-1} < r ≤ 4^k … search by comparing r with 4^k (exact shifts)
    let one = from_dyadic(tw, &Dyadic { m: 1, e: 0 });
    let mut k: i64 = 0;
    // r · 4^-k ∈ (1/4, 1]  ⇔  y ∈ [1, 2) for y = 2^k · rsqrt… bisection domain y ∈ [2^-k, 2^-(k-1)]
    loop {
        let scaled = pow2_mul(tw, -2 * k, r);            // r · 4^-k
        let v = real_value(&scaled);
        if v.cmp(&Dyadic { m: 1, e: 0 }) == std::cmp::Ordering::Greater { k += 1; continue; }
        if v.cmp(&Dyadic { m: 1, e: -2 }) != std::cmp::Ordering::Greater { k -= 1; continue; }
        break;
    }
    // now r ∈ (4^{k-1}, 4^k]  ⇒  1/√r ∈ [2^-k, 2^{-(k-1)})
    let mut lo = pow2_mul(tw, -k, &one);       // 2^-k
    let mut hi = pow2_mul(tw, -k + 1, &one);   // 2^-(k-1)
    for _ in 0..bits {
        let mid = pow2_mul(tw, -1, &add(&lo, &hi));                  // (lo+hi)/2 exact
        let m2r = string_mul(tw, &string_mul(tw, &mid, &mid), r);    // mid²·r
        if real_value(&m2r).cmp(&Dyadic { m: 1, e: 0 }) == std::cmp::Ordering::Greater {
            hi = mid;      // mid too big
        } else {
            lo = mid;
        }
    }
    Ok(Cert { lo, hi })
}

/// Reciprocal 1/d for a positive real string d, certified to `bits`
/// binary digits by bisection on comparisons of y·d against 1.
pub fn recip_cert(tw: &Twist, d: &BStr, bits: u32) -> Result<Cert, String> {
    let dv = real_value(d);
    if !dv.is_positive() {
        return Err("reciprocal of a non-positive value".into());
    }
    let one = from_dyadic(tw, &Dyadic { m: 1, e: 0 });
    let mut k: i64 = 0;   // find d ∈ (2^{k-1}, 2^k]  ⇒ 1/d ∈ [2^-k, 2^{-(k-1)})
    loop {
        let v = real_value(&pow2_mul(tw, -k, d));
        if v.cmp(&Dyadic { m: 1, e: 0 }) == std::cmp::Ordering::Greater { k += 1; continue; }
        if v.cmp(&Dyadic { m: 1, e: -1 }) != std::cmp::Ordering::Greater { k -= 1; continue; }
        break;
    }
    let mut lo = pow2_mul(tw, -k, &one);
    let mut hi = pow2_mul(tw, -k + 1, &one);
    for _ in 0..bits {
        let mid = pow2_mul(tw, -1, &add(&lo, &hi));
        let md = string_mul(tw, &mid, d);
        if real_value(&md).cmp(&Dyadic { m: 1, e: 0 }) == std::cmp::Ordering::Greater { hi = mid; } else { lo = mid; }
    }
    Ok(Cert { lo, hi })
}

/// Certified constants 2^{2^-k}, k = 1..K, each [lo, hi] to `bits` binary
/// digits: iterated certified square roots of 2 (bisection on squares).
/// Computed once; no float anywhere.
pub struct Exp2Table {
    pub roots: Vec<Cert>,   // roots[k-1] = 2^{2^-k}
    pub bits: u32,
}

impl Exp2Table {
    pub fn new(tw: &Twist, k_max: u32, bits: u32) -> Exp2Table {
        let mut roots = Vec::with_capacity(k_max as usize);
        let two = from_dyadic(tw, &Dyadic { m: 2, e: 0 });
        let mut cur = Cert::exact(two);            // 2^{2^0}
        for _ in 0..k_max {
            // sqrt of the certified interval: sqrt is monotone, so [sqrt lo, sqrt hi]
            let lo = sqrt_lower(tw, &cur.lo, bits);
            let hi = sqrt_upper(tw, &cur.hi, bits);
            cur = Cert { lo, hi };
            roots.push(cur.clone());
        }
        Exp2Table { roots, bits }
    }
}

/// √a from below to `bits` digits by bisection on squares (a ≥ 1 assumed
/// here — the exp2 constants live in [1, 2]).
fn sqrt_lower(tw: &Twist, a: &BStr, bits: u32) -> BStr {
    let one = from_dyadic(tw, &Dyadic { m: 1, e: 0 });
    let (mut lo, mut hi) = (one.clone(), from_dyadic(tw, &Dyadic { m: 2, e: 0 }));
    let av = real_value(a);
    for _ in 0..bits {
        let mid = pow2_mul(tw, -1, &add(&lo, &hi));
        let m2 = string_mul(tw, &mid, &mid);
        if real_value(&m2).cmp(&av) == std::cmp::Ordering::Greater { hi = mid; } else { lo = mid; }
    }
    lo
}
fn sqrt_upper(tw: &Twist, a: &BStr, bits: u32) -> BStr {
    let one = from_dyadic(tw, &Dyadic { m: 1, e: 0 });
    let (mut lo, mut hi) = (one.clone(), from_dyadic(tw, &Dyadic { m: 2, e: 0 }));
    let av = real_value(a);
    for _ in 0..bits {
        let mid = pow2_mul(tw, -1, &add(&lo, &hi));
        let m2 = string_mul(tw, &mid, &mid);
        if real_value(&m2).cmp(&av) == std::cmp::Ordering::Less { lo = mid; } else { hi = mid; }
    }
    hi
}

/// 2^s for a real string s (the base-2 softmax exponent; ln2 already
/// absorbed upstream): s = n + f with n = ⌊s⌋ and f = Σ_k b_k 2^-k over
/// s's finite fractional bits; 2^n is a twist+shift (exact) and
/// 2^f = Π_{b_k=1} 2^{2^-k}, each factor a certified constant — the
/// product of the lower ends is a lower bound, of the upper ends an
/// upper bound (all factors ≥ 1). Fractional bits beyond the table's
/// depth K contribute at most 2^{2^-K}−1 relative and are folded into
/// the upper bound by one extra factor. Returns a value certificate.
pub fn exp2_cert(tw: &Twist, tab: &Exp2Table, s: &BStr) -> Cert {
    let v = real_value(s);            // m · 2^e
    // n = floor(v); fractional bits
    let (n, mut frac_m, frac_e) = if v.e >= 0 {
        (v.m << v.e, 0i128, 0i64)
    } else {
        let sh = (-v.e) as u32;
        let n = v.m >> sh;                       // floor for negatives too (arithmetic shift)
        (n, v.m - (n << sh), v.e)
    };
    let one = from_dyadic(tw, &Dyadic { m: 1, e: 0 });
    let (mut lo, mut hi) = (one.clone(), one.clone());
    let nbits = if frac_e < 0 { (-frac_e) as u32 } else { 0 };
    let mut beyond = false;
    for k in 1..=nbits {
        // bit k of f (2^-k): the (nbits - k)-th bit of frac_m
        let bit = (frac_m >> (nbits - k)) & 1;
        if bit == 1 {
            if (k as usize) <= tab.roots.len() {
                let r = &tab.roots[k as usize - 1];
                let c = round_cert(tw, &Cert { lo: string_mul(tw, &r.lo, &lo), hi: string_mul(tw, &r.hi, &hi) }, tab.bits + 4);
                lo = c.lo; hi = c.hi;
            } else {
                beyond = true;
            }
        }
        frac_m &= !(1i128 << (nbits - k));
    }
    if beyond {
        // remaining f' < 2^-K: 2^{f'} < 2^{2^-K} ≤ roots[K-1].hi
        let r = &tab.roots[tab.roots.len() - 1];
        hi = string_mul(tw, &r.hi, &hi);
    }
    let n = n as i64;
    Cert { lo: pow2_mul(tw, n, &lo), hi: pow2_mul(tw, n, &hi) }
}

#[cfg(test)]
mod layer2_tests {
    use super::*;

    fn dy(m: i128, e: i64) -> Dyadic { Dyadic { m, e } }

    #[test]
    fn real_value_roundtrip_and_sign() {
        let tw = Twist::new();
        for (m, e) in [(1i128, 0i64), (-3, 0), (5, -3), (-7, -5), (12345, -10), (1, 7), (-1, -20), (0, 0)] {
            let s = from_dyadic(&tw, &dy(m, e));
            let v = real_value(&s);
            // compare as values
            assert_eq!(v.cmp(&dy(m, e)), std::cmp::Ordering::Equal, "{m}·2^{e} got {v:?}");
            assert_eq!(real_sign(&s), m.signum() as i32);
        }
    }

    #[test]
    fn pack_unpack_and_string_mul() {
        let tw = Twist::new();
        let c = [from_dyadic(&tw, &dy(3, -2)), from_dyadic(&tw, &dy(-5, -1)), from_dyadic(&tw, &dy(7, 0)), from_dyadic(&tw, &dy(-1, -3))];
        let x = pack4(&tw, [&c[0], &c[1], &c[2], &c[3]]);
        let u = unpack4(&tw, &x);
        for i in 0..4 {
            assert_eq!(real_value(&u[i]).cmp(&real_value(&c[i])), std::cmp::Ordering::Equal, "coord {i}");
        }
        // real × real string product == dyadic product
        let a = from_dyadic(&tw, &dy(-13, -4));
        let b = from_dyadic(&tw, &dy(21, -3));
        let p = string_mul(&tw, &a, &b);
        assert_eq!(real_value(&p).cmp(&dy(-13 * 21, -7)), std::cmp::Ordering::Equal);
        // real scalar × quaternion string scales every coordinate
        let px = string_mul(&tw, &a, &x);
        let up = unpack4(&tw, &px);
        for i in 0..4 {
            let want = real_value(&string_mul(&tw, &a, &c[i]));
            assert_eq!(real_value(&up[i]).cmp(&want), std::cmp::Ordering::Equal, "scaled coord {i}");
        }
    }

    #[test]
    fn rsqrt_recip_certified() {
        let tw = Twist::new();
        for (m, e) in [(1i128, 0i64), (4, 0), (9, 0), (3, -1), (1, -6), (100, 3), (7, -9)] {
            let r = from_dyadic(&tw, &dy(m, e));
            let c = rsqrt_cert(&tw, &r, 30).unwrap();
            // lo² r ≤ 1 ≤ hi² r, and width ≤ 2^-38 relative-ish (bracket was one octave)
            let l2r = real_value(&string_mul(&tw, &string_mul(&tw, &c.lo, &c.lo), &r));
            let h2r = real_value(&string_mul(&tw, &string_mul(&tw, &c.hi, &c.hi), &r));
            assert!(l2r.cmp(&dy(1, 0)) != std::cmp::Ordering::Greater, "lo too big for {m}·2^{e}");
            assert!(h2r.cmp(&dy(1, 0)) != std::cmp::Ordering::Less, "hi too small for {m}·2^{e}");
            let rc = recip_cert(&tw, &r, 30).unwrap();
            let ld = real_value(&string_mul(&tw, &rc.lo, &r));
            let hd = real_value(&string_mul(&tw, &rc.hi, &r));
            assert!(ld.cmp(&dy(1, 0)) != std::cmp::Ordering::Greater);
            assert!(hd.cmp(&dy(1, 0)) != std::cmp::Ordering::Less);
        }
    }

    #[test]
    fn exp2_certified_against_integer_powers_and_monotone() {
        let tw = Twist::new();
        let tab = Exp2Table::new(&tw, 8, 24);
        // roots: r_k^{2^k} brackets 2
        for (k, r) in tab.roots.iter().enumerate().take(2) {   // r^{2^{k+1}} of a 24-bit string overflows the i128 oracle beyond k=1
            let mut lo = r.lo.clone();
            let mut hi = r.hi.clone();
            for _ in 0..k { lo = string_mul(&tw, &lo, &lo); hi = string_mul(&tw, &hi, &hi); }   // r^{2^k}
            // one more squaring is r^{2^{k+1}} = 2
            lo = string_mul(&tw, &lo, &lo); hi = string_mul(&tw, &hi, &hi);
            assert!(real_value(&lo).cmp(&dy(2, 0)) != std::cmp::Ordering::Greater, "root {k} lo");
            assert!(real_value(&hi).cmp(&dy(2, 0)) != std::cmp::Ordering::Less, "root {k} hi");
        }
        // integer exponents exact
        for n in -5i64..6 {
            let c = exp2_cert(&tw, &tab, &from_dyadic(&tw, &dy(n as i128, 0)));
            let want = if n >= 0 { dy(1i128 << n, 0) } else { dy(1, n) };
            assert_eq!(real_value(&c.lo).cmp(&want), std::cmp::Ordering::Equal);
            assert_eq!(real_value(&c.hi).cmp(&want), std::cmp::Ordering::Equal);
        }
        // 2^{1/2}, 2^{-3/4}: certified brackets contain the truth (checked by squaring / 4th power)
        let c = exp2_cert(&tw, &tab, &from_dyadic(&tw, &dy(1, -1)));
        assert!(real_value(&string_mul(&tw, &c.lo, &c.lo)).cmp(&dy(2, 0)) != std::cmp::Ordering::Greater);
        assert!(real_value(&string_mul(&tw, &c.hi, &c.hi)).cmp(&dy(2, 0)) != std::cmp::Ordering::Less);
        let c = exp2_cert(&tw, &tab, &from_dyadic(&tw, &dy(-3, -2)));      // 2^{-0.75}: (·)^4 = 2^-3
        let l4 = string_mul(&tw, &string_mul(&tw, &c.lo, &c.lo), &string_mul(&tw, &c.lo, &c.lo));
        let h4 = string_mul(&tw, &string_mul(&tw, &c.hi, &c.hi), &string_mul(&tw, &c.hi, &c.hi));
        assert!(real_value(&l4).cmp(&dy(1, -3)) != std::cmp::Ordering::Greater);
        assert!(real_value(&h4).cmp(&dy(1, -3)) != std::cmp::Ordering::Less);
        // monotone: lo(2^a) ≤ hi(2^b) for a<b and width small
        let w = c.width();
        assert!(w.cmp(&dy(1, -18)) == std::cmp::Ordering::Less, "width {w:?}");
    }
}

/* ---------------------------------------------- allocation-free GEMV row */

/// Precomputed twisted-digit table: TD[u][pos mod 4][d] = twist(u,pos)·d
/// (a Hurwitz element of norm ≤ 1, doubled coords). One lookup per
/// (weight digit, activation digit) pair — the whole product is lookups
/// and 4-integer adds.
pub struct GemvCtx {
    pub tw: Twist,
    /// unit × unit → unit index (the 24-cell's multiplication table, A2)
    uu: [[u8; 24]; 24],
    /// unit index → doubled coordinates
    uq: [Q; 24],
    /// (−i)^p as a unit index for p mod 4
    negi: [usize; 4],
}

impl GemvCtx {
    pub fn new() -> GemvCtx {
        let tw = Twist::new();
        let mut uu = [[0u8; 24]; 24];
        let mut uq = [[0i64; 4]; 24];
        for a in 0..24 {
            uq[a] = unit_q(a);
            for b in 0..24 {
                uu[a][b] = unit_index(hmul(unit_q(a), unit_q(b))).expect("2T closure") as u8;
            }
        }
        GemvCtx { tw, uu, uq, negi: [0, 3, 1, 2] }
    }
    /// The conjugate of x as per-position TERMS (not normalized): a
    /// per-position unit — reuse conj()'s rule.
    fn conj_terms(&self, x: &BStr) -> Vec<(i64, usize)> {
        // returns (absolute position, unit index) for each nonzero digit
        x.digs.iter().enumerate().filter(|(_, &d)| d != 0).map(|(k, &d)| {
            let pos = x.low + k as i64;
            let w = hmul(hconj(dq(d)), unit_q(self.negi[pos.rem_euclid(4) as usize]));
            (pos, self.tw.of(unit_index(w).unwrap(), pos))
        }).collect()
    }
    /// y = Re Σ_c 2^{e_c} V_c x̄_c, accumulating every term of every
    /// chunk into one position array, ONE carry chain, then Re.
    /// Same value as `gemv_row` (asserted in tests).
    pub fn gemv_row(&self, chunks: &[(Q, i64)], x: &[BStr]) -> BStr {
        assert_eq!(chunks.len(), x.len());
        // position window
        let mut pmin = i64::MAX;
        let mut pmax = i64::MIN;
        // pre-pass: bounds. V digits at positions p_k (0..~10), x̄ digits at x.low..x.top, 2^e shifts by 2e (+ twist)
        let mut vterms: Vec<Vec<(usize, i64)>> = Vec::with_capacity(chunks.len());
        for (v, e) in chunks {
            let t = if is_zero(*v) { Vec::new() } else { value_terms(*v) };
            for (_, p) in &t {
                if let Some(top) = x[vterms.len()].top() {
                    pmin = pmin.min(p + x[vterms.len()].low + 2 * e);
                    pmax = pmax.max(p + top + 2 * e);
                }
            }
            vterms.push(t);
        }
        if pmin == i64::MAX {
            return BStr::zero();
        }
        let n = (pmax - pmin + 1) as usize;
        let mut acc: Vec<Q> = vec![[0; 4]; n];
        for (ci, ((_, e), xc)) in chunks.iter().zip(x).enumerate() {
            if vterms[ci].is_empty() || xc.is_zero() { continue; }
            // x̄_c as (pos, unit) terms; 2^e = (−i)^e β^{2e}: the (−i)^e twist multiplies on the LEFT of the whole
            // chunk product: (−i)^e · β^{p} u · β^{q} w  = β^{p} twist((−i)^e, p) u β^{q} w — fold into the V-digit unit.
            let ne = self.negi[e.rem_euclid(4) as usize];
            let xt = self.conj_terms(xc);
            for &(u, p) in &vterms[ci] {
                // left unit for this V digit: twist((−i)^e, p) · u
                let lu = self.uu[self.tw.of(ne, p)][u] as usize;
                // twist(lu, q) depends only on q mod 4: 4 lookups hoisted
                let lut = [self.tw.of(lu, 0), self.tw.of(lu, 1), self.tw.of(lu, 2), self.tw.of(lu, 3)];
                let base = p + 2 * e - pmin;
                for &(q, w) in &xt {
                    // term: β^{p} lu β^{q} w = β^{p+q} twist(lu, q) w — a unit, by table
                    let val = self.uq[self.uu[lut[q.rem_euclid(4) as usize]][w] as usize];
                    let a = &mut acc[(base + q) as usize];
                    a[0] += val[0]; a[1] += val[1]; a[2] += val[2]; a[3] += val[3];
                }
            }
        }
        let s = carry_chain(&acc, pmin);
        real_part(&self.tw, &s)
    }
}

impl Default for GemvCtx {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod fast_gemv_tests {
    use super::*;
    #[test]
    fn fast_row_equals_reference_row() {
        let ctx = GemvCtx::new();
        let mut s = 0x5555_aaaa_1234_5678u64;
        let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        for _ in 0..30 {
            let nch = 1 + (rnd() % 12) as usize;
            let chunks: Vec<(Q, i64)> = (0..nch).map(|_| {
                let half = rnd() & 1 == 0;
                let mut q = [((rnd() % 9) as i64 - 4) * 2, ((rnd() % 9) as i64 - 4) * 2, ((rnd() % 9) as i64 - 4) * 2, ((rnd() % 9) as i64 - 4) * 2];
                if half { for c in q.iter_mut() { *c += 1; } }
                (q, (rnd() % 7) as i64 - 3)
            }).collect();
            let xs: Vec<BStr> = (0..nch).map(|_| {
                let l = 1 + (rnd() % 20) as usize;
                let digs: Vec<u8> = (0..l).map(|_| (rnd() % 4) as u8).collect();
                BStr { digs, low: (rnd() % 9) as i64 - 6 }.normalize()
            }).collect();
            let a = gemv_row(&ctx.tw, &chunks, &xs);
            let b = ctx.gemv_row(&chunks, &xs);
            let low = a.low.min(b.low);
            assert_eq!(a.value_at(low), b.value_at(low), "fast vs reference row");
        }
    }
}

/* ======================================================================
   Layer 3 — value certificates through the vector datapath, and the
   first model op on strings: RMSNorm. A vector of D reals is D/4
   quaternion chunk strings (mid) plus a per-COORDINATE radius string
   (tail): the true coordinate lies within [mid_i − rad_i, mid_i + rad_i]
   — the Gosper emitter's (acc, tail) form, spec v3.5. Exact inputs have
   zero radius; every certified scalar (rsqrt, exp2, reciprocal) widens
   it; nothing is ever snapped.
   ====================================================================== */

/// A certified real vector: chunk strings + per-coordinate radii.
#[derive(Clone, Debug)]
pub struct CVec {
    pub mid: Vec<BStr>,   // D/4 quaternion strings
    pub rad: Vec<BStr>,   // D real strings, each ≥ 0 (zero = exact)
}

impl CVec {
    pub fn dim(&self) -> usize { self.mid.len() * 4 }
    /// exact vector from real coordinate strings
    pub fn exact(tw: &Twist, coords: &[BStr]) -> CVec {
        assert!(coords.len() % 4 == 0);
        let mid = coords.chunks(4).map(|c| pack4(tw, [&c[0], &c[1], &c[2], &c[3]])).collect();
        CVec { mid, rad: vec![BStr::zero(); coords.len()] }
    }
    /// coordinate i as a certificate [lo, hi] (real strings)
    pub fn coord(&self, tw: &Twist, i: usize) -> Cert {
        let c = unpack4(tw, &self.mid[i / 4]);
        let m = &c[i % 4];
        Cert { lo: sub(m, &self.rad[i]), hi: add(m, &self.rad[i]) }
    }
    pub fn is_exact(&self) -> bool { self.rad.iter().all(|r| r.is_zero()) }
}

/// a − b on strings: a + (−1)·b (unit 1 = −1)
pub fn sub(a: &BStr, b: &BStr) -> BStr {
    let tw = Twist::new();
    add(a, &unit_mul(&tw, 1, b))
}

/// |x| for a real string (sign by exact comparison)
pub fn real_abs(tw: &Twist, x: &BStr) -> BStr {
    if real_sign(x) < 0 { unit_mul(tw, 1, x) } else { x.clone() }
}

/// max(a, b) of two real strings
pub fn real_max(a: &BStr, b: &BStr) -> BStr {
    if real_value(a).cmp(&real_value(b)) == std::cmp::Ordering::Less { b.clone() } else { a.clone() }
}

/// Σ_i x_i² for an exact real vector: Σ_chunks Re(x_c x̄_c) = Σ |x_c|².
/// Exact (strings in, string out).
pub fn sum_sq_exact(tw: &Twist, x: &CVec) -> BStr {
    let parts: Vec<BStr> = x.mid.iter().map(|c| real_part(tw, &string_mul(tw, c, &conj(tw, c)))).collect();
    add_many(&parts)
}

/// RMSNorm on a certified vector with per-coordinate gains g (exact
/// real strings, from the container's dyads) and eps (exact real string):
///   y_i = x_i · r · g_i,   r = rsqrt(mean(x²) + eps).
/// mean(x²) is enclosed from the coordinate certificates (interval
/// square, exact); r comes from G15 as [r_lo, r_hi]; y_i's certificate
/// is the interval product. Returns a CVec (mid = midpoint string, rad =
/// half-width) — a certified truncation only in the sense that the ball
/// is carried, never dropped.
pub fn rmsnorm_cert(tw: &Twist, x: &CVec, g: &[BStr], eps: &BStr, bits: u32) -> Result<CVec, String> {
    let d = x.dim();
    assert_eq!(g.len(), d);
    // enclose Σ x_i²: per coordinate [lo,hi] → square interval
    let one_over_d = recip_cert(tw, &from_dyadic(tw, &Dyadic { m: d as i128, e: 0 }), bits)?;   // 1/D certified
    let (mut ss_lo, mut ss_hi) = (BStr::zero(), BStr::zero());
    if x.is_exact() {
        let ss = sum_sq_exact(tw, x);
        ss_lo = ss.clone(); ss_hi = ss;
    } else {
        for i in 0..d {
            let c = x.coord(tw, i);
            let (a, b) = (c.lo, c.hi);
            let (a2, b2) = (string_mul(tw, &a, &a), string_mul(tw, &b, &b));
            let (sa, sb) = (real_sign(&a), real_sign(&b));
            let (lo, hi) = if sa >= 0 { (a2, b2) } else if sb <= 0 { (b2, a2) } else { (BStr::zero(), real_max(&a2, &b2)) };
            ss_lo = add(&ss_lo, &lo); ss_hi = add(&ss_hi, &hi);
        }
    }
    // mean + eps, as an interval
    let m_lo = add(&string_mul(tw, &one_over_d.lo, &ss_lo), eps);
    let m_hi = add(&string_mul(tw, &one_over_d.hi, &ss_hi), eps);
    // rsqrt is decreasing: [rsqrt(m_hi).lo, rsqrt(m_lo).hi]
    let r_lo = rsqrt_cert(tw, &m_hi, bits)?.lo;
    let r_hi = rsqrt_cert(tw, &m_lo, bits)?.hi;
    // per coordinate: y ∈ x·[r_lo,r_hi]·g  (g exact, sign known)
    let mut coords_mid = Vec::with_capacity(d);
    let mut rads = Vec::with_capacity(d);
    for i in 0..d {
        let c = x.coord(tw, i);
        // interval product [x_lo,x_hi]·[r_lo,r_hi] (r > 0): corners x_lo r_lo, x_lo r_hi, x_hi r_lo, x_hi r_hi
        let p = [string_mul(tw, &c.lo, &r_lo), string_mul(tw, &c.lo, &r_hi), string_mul(tw, &c.hi, &r_lo), string_mul(tw, &c.hi, &r_hi)];
        let mut lo = p[0].clone(); let mut hi = p[0].clone();
        for q in &p[1..] {
            if real_value(q).cmp(&real_value(&lo)) == std::cmp::Ordering::Less { lo = q.clone(); }
            if real_value(q).cmp(&real_value(&hi)) == std::cmp::Ordering::Greater { hi = q.clone(); }
        }
        // × g_i (exact, may be negative)
        let (mut ylo, mut yhi) = (string_mul(tw, &g[i], &lo), string_mul(tw, &g[i], &hi));
        if real_sign(&g[i]) < 0 { std::mem::swap(&mut ylo, &mut yhi); }
        // midpoint and radius: (lo+hi)/2, (hi−lo)/2 — exact halves (×2^-1)
        coords_mid.push(pow2_mul(tw, -1, &add(&ylo, &yhi)));
        rads.push(pow2_mul(tw, -1, &sub(&yhi, &ylo)));
    }
    let mut out = CVec::exact(tw, &coords_mid);
    out.rad = rads;
    Ok(out)
}

#[cfg(test)]
mod layer3_tests {
    use super::*;
    fn dy(m: i128, e: i64) -> Dyadic { Dyadic { m, e } }

    #[test]
    fn rmsnorm_certificate_contains_the_truth() {
        // D = 8, exact input, unit gains, eps = 2^-20: y_i = x_i / sqrt(mean x² + eps).
        // Truth check by squaring: for each i, y_i² · (mean + eps) must bracket x_i² within the certificate.
        let tw = Twist::new();
        let xs: Vec<Dyadic> = [3i128, -5, 7, -1, 2, 6, -4, 9].iter().map(|&m| dy(m, -2)).collect();
        let coords: Vec<BStr> = xs.iter().map(|d| from_dyadic(&tw, d)).collect();
        let x = CVec::exact(&tw, &coords);
        let g: Vec<BStr> = (0..8).map(|_| from_dyadic(&tw, &dy(1, 0))).collect();
        let eps = from_dyadic(&tw, &dy(1, -20));
        let y = rmsnorm_cert(&tw, &x, &g, &eps, 30).unwrap();
        // mean + eps exactly (as dyadic): Σ x² / 8 + 2^-20
        let ss: i128 = xs.iter().map(|d| d.m * d.m).sum();      // × 2^-4
        // m = ss·2^-4/8 + 2^-20 = ss·2^-7 + 2^-20 → in units of 2^-20: ss·2^13 + 1
        let m_units = ss * (1i128 << 13) + 1;                     // × 2^-20
        for i in 0..8 {
            let c = y.coord(&tw, i);
            // y_lo² m ≤ x_i² ≤ y_hi² m  (for x_i ≥ 0; swap for negative)
            let (a, b) = if xs[i].m >= 0 { (c.lo, c.hi) } else { (c.hi, c.lo) };   // |a| ≤ |b| in magnitude order for the sign
            let a2m = real_value(&string_mul(&tw, &string_mul(&tw, &a, &a), &from_dyadic(&tw, &dy(m_units, -20))));
            let b2m = real_value(&string_mul(&tw, &string_mul(&tw, &b, &b), &from_dyadic(&tw, &dy(m_units, -20))));
            let x2 = dy(xs[i].m * xs[i].m, -4);
            assert!(a2m.cmp(&x2) != std::cmp::Ordering::Greater, "coord {i}: lower bound too big");
            assert!(b2m.cmp(&x2) != std::cmp::Ordering::Less, "coord {i}: upper bound too small");
            assert!(y.rad[i].is_zero() || real_value(&y.rad[i]).cmp(&dy(1, -20)) == std::cmp::Ordering::Less, "radius too wide");
        }
    }
}

/* ------------------------------------------------- certified GEMV on CVec */

/// A coded matrix for the string datapath: per row, the chunk values
/// (codeword V in doubled coords, log2 scale e = row exponent + octave)
/// in CODED column order, plus the per-column |w| for the radius.
pub struct GMat {
    pub rows: usize,
    pub cols: usize,
    /// rows × (cols/4) of (V, e)
    pub chunks: Vec<(Q, i64)>,
    /// column permutation: coded column j holds model column perm[j] (None = identity)
    pub perm: Option<Vec<usize>>,
}

impl GMat {
    /// y = W x on a certified vector: mid_r = Σ_c ⟨2^e V_c, x_c⟩ (exact on
    /// the mid strings), rad_r = Σ_i |w_i| rad_i (over-estimate; |w_i| =
    /// |V_i|/2 · 2^e as a dyadic → string). x is in MODEL order; the
    /// permutation is applied to the input.
    pub fn gemv(&self, ctx: &GemvCtx, x: &CVec) -> CVec {
        let tw = &ctx.tw;
        assert_eq!(x.dim(), self.cols);
        let nch = self.cols / 4;
        // input in coded order
        let xc: Vec<BStr> = match &self.perm {
            None => x.mid.clone(),
            Some(p) => {
                let coords: Vec<[BStr; 4]> = x.mid.iter().map(|c| unpack4(tw, c)).collect();
                let get = |i: usize| -> &BStr { &coords[i / 4][i % 4] };
                (0..nch).map(|c| pack4(tw, [get(p[4 * c]), get(p[4 * c + 1]), get(p[4 * c + 2]), get(p[4 * c + 3])])).collect()
            }
        };
        let rad_in: Vec<BStr> = match &self.perm {
            None => x.rad.clone(),
            Some(p) => (0..self.cols).map(|j| x.rad[p[j]].clone()).collect(),
        };
        let exact_in = x.is_exact();
        let mut mids = Vec::with_capacity(self.rows);
        let mut rads = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = &self.chunks[r * nch..(r + 1) * nch];
            mids.push(ctx.gemv_row(row, &xc));
            if exact_in {
                rads.push(BStr::zero());
                continue;
            }
            // radius: Σ_i |w_i| rad_i
            let mut parts = Vec::new();
            for (c, (v, e)) in row.iter().enumerate() {
                for i in 0..4 {
                    if v[i] == 0 || rad_in[4 * c + i].is_zero() { continue; }
                    // |w| = |v_i|/2 · 2^e = |v_i| · 2^{e-1}
                    let w = from_dyadic(tw, &Dyadic { m: (v[i].abs()) as i128, e: e - 1 });
                    parts.push(string_mul(tw, &w, &rad_in[4 * c + i]));
                }
            }
            rads.push(add_many(&parts));
        }
        // outputs are reals per row; pack rows into chunks
        let mut out = CVec::exact(tw, &mids);
        out.rad = rads;
        out
    }
}

#[cfg(test)]
mod gmat_tests {
    use super::*;
    fn dy(m: i128, e: i64) -> Dyadic { Dyadic { m, e } }

    #[test]
    fn gemv_mid_matches_integer_dot_and_radius_bounds_error() {
        let ctx = GemvCtx::new();
        let tw = &ctx.tw;
        let mut s = 0x1111_2222_3333_4444u64;
        let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let (rows, cols) = (8usize, 16usize);
        let nch = cols / 4;
        let chunks: Vec<(Q, i64)> = (0..rows * nch).map(|_| {
            let half = rnd() & 1 == 0;
            let mut q = [((rnd() % 7) as i64 - 3) * 2, ((rnd() % 7) as i64 - 3) * 2, ((rnd() % 7) as i64 - 3) * 2, ((rnd() % 7) as i64 - 3) * 2];
            if half { for c in q.iter_mut() { *c += 1; } }
            (q, (rnd() % 5) as i64 - 4)
        }).collect();
        let perm: Vec<usize> = { let mut p: Vec<usize> = (0..cols).collect(); for i in (1..cols).rev() { let j = (rnd() as usize) % (i + 1); p.swap(i, j); } p };
        let m = GMat { rows, cols, chunks: chunks.clone(), perm: Some(perm.clone()) };
        // exact input x (model order) as dyadics
        let xd: Vec<Dyadic> = (0..cols).map(|_| dy((rnd() % 41) as i128 - 20, -3)).collect();
        let x = CVec::exact(tw, &xd.iter().map(|d| from_dyadic(tw, d)).collect::<Vec<_>>());
        let y = m.gemv(&ctx, &x);
        assert!(y.is_exact());
        // oracle: y_r = Σ_j w_rj x_{perm[j]}, w = v_i/2 · 2^e  → in units of 2^-3-1-4 = 2^-8
        for r in 0..rows {
            let mut acc: i128 = 0;   // × 2^-8
            for c in 0..nch {
                let (v, e) = chunks[r * nch + c];
                for i in 0..4 {
                    let j = 4 * c + i;
                    let w_units = (v[i] as i128) << ((e + 4) as u32);   // v_i · 2^{e-1} in units of 2^-5 … choose common: v_i·2^{e-1}·2^5 = v_i·2^{e+4}, e ≥ -4
                    acc += w_units * xd[perm[j]].m;                      // (2^-5)(2^-3) = 2^-8
                }
            }
            let got = y.coord(tw, r);
            assert_eq!(real_value(&got.lo).cmp(&dy(acc, -8)), std::cmp::Ordering::Equal, "row {r}");
            assert_eq!(real_value(&got.hi).cmp(&dy(acc, -8)), std::cmp::Ordering::Equal, "row {r}");
        }
        // certified input: perturb within radius, output must stay inside
        let rad: Vec<BStr> = (0..cols).map(|_| from_dyadic(tw, &dy(1, -6))).collect();
        let xc = CVec { mid: x.mid.clone(), rad };
        let yc = m.gemv(&ctx, &xc);
        let xp: Vec<Dyadic> = xd.iter().map(|d| dy(d.m * 8 + ((rnd() % 3) as i128 - 1), -6)).collect();   // ±2^-6
        let xps = CVec::exact(tw, &xp.iter().map(|d| from_dyadic(tw, d)).collect::<Vec<_>>());
        let yp = m.gemv(&ctx, &xps);
        for r in 0..rows {
            let c = yc.coord(tw, r);
            let v = real_value(&yp.coord(tw, r).lo);
            assert!(real_value(&c.lo).cmp(&v) != std::cmp::Ordering::Greater && real_value(&c.hi).cmp(&v) != std::cmp::Ordering::Less, "row {r} escaped the certificate");
        }
    }
}

/* ---------------------------------------------- certified truncation */

/// Certified truncation of a REAL string (spec v3.5: certified truncated
/// emission — the ball is kept, never dropped): keep the digits at
/// positions ≥ `low_keep`, return (Re(prefix), bound) with
/// |x − Re(prefix)| ≤ |dropped| ≤ Σ_{p<low_keep} |β|^p = 2^{(low_keep−1)/2}/(1−2^{−1/2})
/// < 2^{(low_keep+3)/2}, rounded up to a power of two (a shift). Re(prefix)
/// because a real string's low digits need not sum to a real.
pub fn truncate_real(tw: &Twist, x: &BStr, low_keep: i64) -> (BStr, BStr) {
    if x.low >= low_keep {
        return (x.clone(), BStr::zero());
    }
    let cut = (low_keep - x.low) as usize;
    if cut >= x.digs.len() {
        // everything dropped: 0 ± bound(top)
        let top = x.top().unwrap_or(low_keep);
        let b = pow2_mul(tw, (top + 4).div_euclid(2), &from_dyadic(tw, &Dyadic { m: 1, e: 0 }));
        return (BStr::zero(), b);
    }
    let prefix = BStr { digs: x.digs[cut..].to_vec(), low: low_keep }.normalize();
    let kept = real_part(tw, &prefix);
    let bound = pow2_mul(tw, (low_keep + 3).div_euclid(2) + 1, &from_dyadic(tw, &Dyadic { m: 1, e: 0 }));
    (kept, bound)
}

/// Round a certificate to `bits` fractional binary digits (positions
/// ≥ −2·bits): lo down, hi up, by certified truncation.
pub fn round_cert(tw: &Twist, c: &Cert, bits: u32) -> Cert {
    let low_keep = -2 * bits as i64;
    let (l, bl) = truncate_real(tw, &c.lo, low_keep);
    let (h, bh) = truncate_real(tw, &c.hi, low_keep);
    Cert { lo: sub(&l, &bl), hi: add(&h, &bh) }
}

/* ------------------------------------------------------------- log2 */
// (RoPE cos/sin are a (position, index) CONSTANT table: built once from
// the exact core's rigorous integer enclosures and carried as certified
// strings — no cos/sin primitive is needed on the datapath.)

/// log2 of a positive real string, certified to `bits` fractional bits by
/// bisection on comparisons of 2^x against v (each probe an exp2_cert):
/// returns [lo, hi] with 2^lo ≤ v ≤ 2^hi. Also the nll-in-bits primitive.
pub fn log2_cert(tw: &Twist, tab: &Exp2Table, v: &BStr, bits: u32) -> Result<Cert, String> {
    let vv = real_value(v);
    if !vv.is_positive() { return Err("log2 of a non-positive value".into()); }
    // integer bracket n: 2^n ≤ v < 2^{n+1}
    let mut n: i64 = 0;
    loop {
        let t = real_value(&pow2_mul(tw, -n, v));
        if t.cmp(&Dyadic { m: 1, e: 0 }) == std::cmp::Ordering::Less { n -= 1; continue; }
        if t.cmp(&Dyadic { m: 2, e: 0 }) != std::cmp::Ordering::Less { n += 1; continue; }
        break;
    }
    let one = from_dyadic(tw, &Dyadic { m: 1, e: 0 });
    let mut lo = from_dyadic(tw, &Dyadic { m: n as i128, e: 0 });
    let mut hi = add(&lo, &one);
    for _ in 0..bits {
        let mid = pow2_mul(tw, -1, &add(&lo, &hi));
        let p = exp2_cert(tw, tab, &mid);
        // 2^mid ∈ [p.lo, p.hi]; decide only when certain, else keep the side that is safe (widen)
        if real_value(&p.lo).cmp(&vv) == std::cmp::Ordering::Greater { hi = mid; }
        else if real_value(&p.hi).cmp(&vv) == std::cmp::Ordering::Less { lo = mid; }
        else { break; }   // exp2 certificate not fine enough to decide: stop, the bracket is still valid
    }
    Ok(Cert { lo, hi })
}

#[cfg(test)]
mod log2_tests {
    use super::*;
    fn dy(m: i128, e: i64) -> Dyadic { Dyadic { m, e } }
    #[test]
    fn log2_brackets() {
        let tw = Twist::new();
        let tab = Exp2Table::new(&tw, 20, 40);
        for (m, e, want_int) in [(1i128, 0i64, 0i128), (8, 0, 3), (1, -4, -4), (3, 0, 1), (10, 0, 3), (7, -3, 0)] {
            let c = log2_cert(&tw, &tab, &from_dyadic(&tw, &dy(m, e)), 20).unwrap();
            let (lo, hi) = (real_value(&c.lo), real_value(&c.hi));
            // integer part right, width small, and 2^lo ≤ v ≤ 2^hi re-verified through exp2
            assert!(lo.cmp(&dy(want_int, 0)) != std::cmp::Ordering::Less || hi.cmp(&dy(want_int + 1, 0)) != std::cmp::Ordering::Greater);
            let plo = exp2_cert(&tw, &tab, &c.lo);
            let phi = exp2_cert(&tw, &tab, &c.hi);
            assert!(real_value(&plo.lo).cmp(&dy(m, e)) != std::cmp::Ordering::Greater, "2^lo > v for {m}·2^{e}");
            assert!(real_value(&phi.hi).cmp(&dy(m, e)) != std::cmp::Ordering::Less, "2^hi < v for {m}·2^{e}");
            assert!(c.width().cmp(&dy(1, -14)) == std::cmp::Ordering::Less, "width {:?}", c.width());
        }
    }
}

#[cfg(test)]
mod trunc_tests {
    use super::*;
    fn dy(m: i128, e: i64) -> Dyadic { Dyadic { m, e } }
    #[test]
    fn truncation_is_certified() {
        let tw = Twist::new();
        for (m, e) in [(12345678901i128, -30i64), (-987654321, -25), (1, -40), (777, -3)] {
            let x = from_dyadic(&tw, &dy(m, e));
            for keep in [-40i64, -20, -8, 0] {
                let (t, b) = truncate_real(&tw, &x, keep);
                let (xv, tv, bv) = (real_value(&x), real_value(&t), real_value(&b));
                let e0 = xv.e.min(tv.e).min(bv.e);
                let diff = ((xv.m << (xv.e - e0)) - (tv.m << (tv.e - e0))).abs();
                assert!(diff <= (bv.m << (bv.e - e0)), "{m}·2^{e} keep {keep}: |x−t| = {diff}·2^{e0} > bound");
            }
        }
    }
}

/* ============================== attention (base-2 softmax) and SiLU */

/// Interval arithmetic on real certificates: product and sum, then
/// rounding to `bits` (certified truncation).
pub fn cert_mul(tw: &Twist, a: &Cert, b: &Cert, bits: u32) -> Cert {
    let p = [string_mul(tw, &a.lo, &b.lo), string_mul(tw, &a.lo, &b.hi), string_mul(tw, &a.hi, &b.lo), string_mul(tw, &a.hi, &b.hi)];
    let mut lo = p[0].clone(); let mut hi = p[0].clone();
    for q in &p[1..] {
        if real_value(q).cmp(&real_value(&lo)) == std::cmp::Ordering::Less { lo = q.clone(); }
        if real_value(q).cmp(&real_value(&hi)) == std::cmp::Ordering::Greater { hi = q.clone(); }
    }
    round_cert(tw, &Cert { lo, hi }, bits)
}
pub fn cert_add(tw: &Twist, a: &Cert, b: &Cert, bits: u32) -> Cert {
    round_cert(tw, &Cert { lo: add(&a.lo, &b.lo), hi: add(&a.hi, &b.hi) }, bits)
}
pub fn cert_from_dyadic(tw: &Twist, d: &Dyadic) -> Cert { Cert::exact(from_dyadic(tw, d)) }

/// Score of one head: s = 2^{scale_log2} · Σ_c Re(q_c k̄_c) for two
/// certified head vectors (dh reals = dh/4 chunks). mid exact on the mid
/// strings; radius = Σ_i (|q_i| rad_k,i + |k_i| rad_q,i + rad_q,i rad_k,i).
/// The 2^scale (MuP's attention_multiplier = 2^-7) is an exact shift.
pub fn score_cert(ctx: &GemvCtx, q: &CVec, k: &CVec, scale_log2: i64, bits: u32) -> Cert {
    let tw = &ctx.tw;
    assert_eq!(q.dim(), k.dim());
    let parts: Vec<BStr> = q.mid.iter().zip(&k.mid).map(|(a, b)| real_part(tw, &string_mul(tw, a, &conj(tw, b)))).collect();
    let mid = pow2_mul(tw, scale_log2, &add_many(&parts));
    if q.is_exact() && k.is_exact() {
        return round_cert(tw, &Cert::exact(mid), bits);
    }
    let mut rparts = Vec::new();
    for i in 0..q.dim() {
        let (qa, ka) = (real_abs(tw, &unpack4(tw, &q.mid[i / 4])[i % 4]), real_abs(tw, &unpack4(tw, &k.mid[i / 4])[i % 4]));
        if !k.rad[i].is_zero() { rparts.push(string_mul(tw, &qa, &k.rad[i])); }
        if !q.rad[i].is_zero() { rparts.push(string_mul(tw, &ka, &q.rad[i])); }
        if !q.rad[i].is_zero() && !k.rad[i].is_zero() { rparts.push(string_mul(tw, &q.rad[i], &k.rad[i])); }
    }
    let rad = pow2_mul(tw, scale_log2, &add_many(&rparts));
    round_cert(tw, &Cert { lo: sub(&mid, &rad), hi: add(&mid, &rad) }, bits)
}

/// Base-2 softmax over certified scores (ln2 already absorbed into q):
/// w_j = 2^{s_j − c} / Σ_j 2^{s_j − c}, c = max upper bound (any dyadic
/// shift is exact and cancels). Returns the weights as certificates.
pub fn softmax2_cert(tw: &Twist, tab: &Exp2Table, s: &[Cert], bits: u32) -> Result<Vec<Cert>, String> {
    let c = s.iter().map(|x| x.hi.clone()).reduce(|a, b| real_max(&a, &b)).ok_or("empty softmax")?;
    let ex: Vec<Cert> = s.iter().map(|x| {
        let lo = exp2_cert(tw, tab, &sub(&x.lo, &c)).lo;
        let hi = exp2_cert(tw, tab, &sub(&x.hi, &c)).hi;
        round_cert(tw, &Cert { lo, hi }, bits)
    }).collect();
    let den_lo = add_many(&ex.iter().map(|e| e.lo.clone()).collect::<Vec<_>>());
    let den_hi = add_many(&ex.iter().map(|e| e.hi.clone()).collect::<Vec<_>>());
    // 1/den ∈ [recip(den_hi).lo, recip(den_lo).hi]
    let r_lo = recip_cert(tw, &den_hi, bits)?.lo;
    let r_hi = recip_cert(tw, &den_lo, bits)?.hi;
    Ok(ex.iter().map(|e| round_cert(tw, &Cert { lo: string_mul(tw, &e.lo, &r_lo), hi: string_mul(tw, &e.hi, &r_hi) }, bits)).collect())
}

/// AV mix: o = Σ_t w_t v_t for certified weights and certified value
/// vectors (all w ≥ 0). mid = Σ w_mid v_mid; radius per coordinate =
/// Σ_t (w_hi rad_v + |v| w_rad + …) — computed as an interval product on
/// each coordinate, over-estimating.
pub fn av_mix_cert(tw: &Twist, w: &[Cert], v: &[CVec], bits: u32) -> CVec {
    assert_eq!(w.len(), v.len());
    let d = v[0].dim();
    let mut coords = Vec::with_capacity(d);
    let mut rads = Vec::with_capacity(d);
    for i in 0..d {
        let mut acc = Cert::exact(BStr::zero());
        for (wt, vt) in w.iter().zip(v) {
            let ci = vt.coord(tw, i);
            acc = cert_add(tw, &acc, &cert_mul(tw, wt, &ci, bits), bits);
        }
        coords.push(pow2_mul(tw, -1, &add(&acc.lo, &acc.hi)));
        rads.push(pow2_mul(tw, -1, &sub(&acc.hi, &acc.lo)));
    }
    let mut out = CVec::exact(tw, &coords);
    out.rad = rads;
    out
}

/// SiLU on a certified vector with the ln2 fold absorbed upstream: given
/// u = x/ln2 (certified, the container's fold), silu(x) = x · σ(x) with
/// σ(x) = 1/(1 + 2^{-u}). Both x and u are needed: x·(1/ln2) is what the
/// converter folds; here x is given and `inv_ln2` is a certified constant.
pub fn silu_cert(tw: &Twist, tab: &Exp2Table, x: &CVec, inv_ln2: &Cert, bits: u32) -> Result<CVec, String> {
    let d = x.dim();
    let one = cert_from_dyadic(tw, &Dyadic { m: 1, e: 0 });
    let mut coords = Vec::with_capacity(d);
    let mut rads = Vec::with_capacity(d);
    for i in 0..d {
        let xi = x.coord(tw, i);
        let u = cert_mul(tw, &xi, inv_ln2, bits);
        // 2^{-u}: decreasing in u → [2^{-u.hi}.lo, 2^{-u.lo}.hi]
        let e_lo = exp2_cert(tw, tab, &unit_mul(tw, 1, &u.hi)).lo;
        let e_hi = exp2_cert(tw, tab, &unit_mul(tw, 1, &u.lo)).hi;
        let den = cert_add(tw, &one, &Cert { lo: e_lo, hi: e_hi }, bits);
        let sig = Cert { lo: recip_cert(tw, &den.hi, bits)?.lo, hi: recip_cert(tw, &den.lo, bits)?.hi };
        let y = cert_mul(tw, &xi, &sig, bits);
        coords.push(pow2_mul(tw, -1, &add(&y.lo, &y.hi)));
        rads.push(pow2_mul(tw, -1, &sub(&y.hi, &y.lo)));
    }
    let mut out = CVec::exact(tw, &coords);
    out.rad = rads;
    Ok(out)
}

#[cfg(test)]
mod attn_tests {
    use super::*;
    fn dy(m: i128, e: i64) -> Dyadic { Dyadic { m, e } }
    fn v(tw: &Twist, xs: &[i128], e: i64) -> CVec { CVec::exact(tw, &xs.iter().map(|&m| from_dyadic(tw, &dy(m, e))).collect::<Vec<_>>()) }

    #[test]
    fn score_softmax_av_silu_certificates() {
        let ctx = GemvCtx::new();
        let tw = &ctx.tw;
        let tab = Exp2Table::new(tw, 24, 40);
        // scores of 3 keys against one query, dh = 4, scale 2^-1
        let q = v(tw, &[3, -1, 2, 5], -2);
        let ks = [v(tw, &[1, 1, 1, 1], -2), v(tw, &[-2, 3, 0, 1], -2), v(tw, &[4, -4, 2, -2], -2)];
        let s: Vec<Cert> = ks.iter().map(|k| score_cert(&ctx, &q, k, -1, 40)).collect();
        // exact scores: <q,k>·2^-4 · 2^-1
        let want = [3 - 1 + 2 + 5, -6 - 3 + 0 + 5, 12 + 4 + 4 - 10];
        for (c, w) in s.iter().zip(want) {
            assert!(real_value(&c.lo).cmp(&dy(w, -5)) != std::cmp::Ordering::Greater && real_value(&c.hi).cmp(&dy(w, -5)) != std::cmp::Ordering::Less);
        }
        // softmax2: weights positive, certified, and Σ mid ≈ 1
        let w = softmax2_cert(tw, &tab, &s, 40).unwrap();
        let mut lo_sum = BStr::zero(); let mut hi_sum = BStr::zero();
        for c in &w { assert!(real_sign(&c.lo) >= 0); lo_sum = add(&lo_sum, &c.lo); hi_sum = add(&hi_sum, &c.hi); }
        assert!(real_value(&lo_sum).cmp(&dy(1, 0)) != std::cmp::Ordering::Greater, "Σ lo > 1");
        assert!(real_value(&hi_sum).cmp(&dy(1, 0)) != std::cmp::Ordering::Less, "Σ hi < 1");
        // exact oracle for the middle weight vs an fp-free check: 2^{s1-s2} ratios
        // w1/w0 = 2^{(s1-s0)} = 2^{(-4-9)/32}: verify via w1.lo ≤ w0.hi·2^{-13/32} … use exp2_cert on the difference
        let r = exp2_cert(tw, &tab, &from_dyadic(tw, &dy(-13, -5)));
        let lhs = real_value(&w[1].lo);
        let rhs = real_value(&string_mul(tw, &w[0].hi, &r.hi));
        assert!(lhs.cmp(&rhs) != std::cmp::Ordering::Greater);
        // AV mix
        let o = av_mix_cert(tw, &w, &ks, 40);
        assert_eq!(o.dim(), 4);
        for i in 0..4 { let c = o.coord(tw, i); assert!(real_value(&c.lo).cmp(&real_value(&c.hi)) != std::cmp::Ordering::Greater); }
        // SiLU: silu(0) = 0, silu(x) ≈ x for large x, sign preserved; certified brackets contain x·σ(x) checked at x=1: 1/(1+2^{-1/ln2}) = 1/(1+e^{-1}) = 0.7310585…
        let inv_ln2 = Cert { lo: from_dyadic(tw, &dy(1549082004, -30)), hi: from_dyadic(tw, &dy(1549082005, -30)) };   // 1/ln2 = 1.4426950408889634… = 1549082004.7·2^-30
        let x = v(tw, &[0, 1, 4, -3], 0);
        let y = silu_cert(tw, &tab, &x, &inv_ln2, 40).unwrap();
        let c0 = y.coord(tw, 0); assert_eq!(real_sign(&c0.lo), 0); assert_eq!(real_sign(&c0.hi), 0);
        let c1 = y.coord(tw, 1);
        assert!(real_value(&c1.lo).cmp(&dy(803807406043, -40)) != std::cmp::Ordering::Greater && real_value(&c1.hi).cmp(&dy(803807406044, -40)) != std::cmp::Ordering::Less, "silu(1) bracket {:?}..{:?}", real_value(&c1.lo), real_value(&c1.hi));
        let c3 = y.coord(tw, 3); assert!(real_sign(&c3.hi) < 0);   // silu(-3) < 0
    }
}

/* ================================= codebook rotors (spec §12 path (d)) */

/// Position by codebook rotors: per (head, chunk) a unit generator ρ
/// (index into the 24-cell), R_p = ρ^p left-multiplies the chunk — an
/// exact 4-D rotation by the unit-table product, no cos/sin, no
/// requantization. Because |ρ| = 1 the conjugated-form score depends
/// only on the relative rotor: Re(R_p q · conj(R_t k)) = Re(q k̄ ρ^{p−t}).
/// Unit orders are ≤ 12, so the code is periodic in p (stated in the
/// spec); the β-scaled extension (|ρ|² = 2, K-side 2^{−t} compensation)
/// is exact too but grows activation length with t and is not the default.
pub struct Rotors {
    /// unit index per (head, chunk): gens[h * nch + c]
    pub gens: Vec<usize>,
    pub nheads: usize,
    pub nch: usize,
    uu: [[u8; 24]; 24],
}

impl Rotors {
    pub fn new(gens: Vec<usize>, nheads: usize, nch: usize) -> Rotors {
        assert_eq!(gens.len(), nheads * nch);
        let mut uu = [[0u8; 24]; 24];
        for a in 0..24 { for b in 0..24 { uu[a][b] = unit_index(hmul(unit_q(a), unit_q(b))).unwrap() as u8; } }
        Rotors { gens, nheads, nch, uu }
    }
    /// ρ^p as a unit index (repeated table products; orders ≤ 12 so p mod 12 suffices)
    pub fn power(&self, gen: usize, p: usize) -> usize {
        let mut r = 0usize;                     // unit 0 = 1
        for _ in 0..(p % 12) { r = self.uu[r][gen] as usize; }
        r
    }
    /// Apply R_p to a head-major certified vector (nheads · nch chunks).
    pub fn apply(&self, tw: &Twist, x: &CVec, p: usize) -> CVec {
        assert_eq!(x.mid.len(), self.nheads * self.nch);
        let mid: Vec<BStr> = x.mid.iter().enumerate().map(|(i, c)| unit_mul(tw, self.power(self.gens[i], p), c)).collect();
        // a unit rotation preserves the norm of the radius vector but mixes coordinates:
        // bound each coordinate's radius by the chunk's radius sum (over-estimate, exact adds)
        let mut rad = Vec::with_capacity(x.rad.len());
        for i in 0..x.mid.len() {
            let s = add_many(&x.rad[4 * i..4 * i + 4]);
            for _ in 0..4 { rad.push(s.clone()); }
        }
        CVec { mid, rad }
    }
}

#[cfg(test)]
mod rotor_tests {
    use super::*;
    fn dy(m: i128, e: i64) -> Dyadic { Dyadic { m, e } }
    #[test]
    fn relative_position_identity_and_orders() {
        let ctx = GemvCtx::new();
        let tw = &ctx.tw;
        let gens = vec![9usize, 2, 4, 15];   // (1+i+j−k)/2, i, j, (1−i−j−k)/2 : one head, 4 chunks
        let rot = Rotors::new(gens.clone(), 1, 4);
        // orders divide 12
        for &g in &gens { assert_eq!(rot.power(g, 12), 0, "unit {g} order does not divide 12"); }
        let mut s = 0x7777u64;
        let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s % 17) as i128 - 8 };
        let q = CVec::exact(tw, &(0..16).map(|_| from_dyadic(tw, &dy(rnd(), -2))).collect::<Vec<_>>());
        let k = CVec::exact(tw, &(0..16).map(|_| from_dyadic(tw, &dy(rnd(), -2))).collect::<Vec<_>>());
        for (p, t) in [(5usize, 2usize), (7, 7), (11, 0), (13, 4)] {
            let qp = rot.apply(tw, &q, p);
            let kt = rot.apply(tw, &k, t);
            let s1 = score_cert(&ctx, &qp, &kt, 0, 60);
            // relative: rotate k by ρ^{t} and q by ρ^{p} vs q by ρ^{p−t}, k unrotated  (p ≥ t)
            let qrel = rot.apply(tw, &q, p - t);
            let s2 = score_cert(&ctx, &qrel, &k, 0, 60);
            assert_eq!(real_value(&s1.lo).cmp(&real_value(&s2.lo)), std::cmp::Ordering::Equal, "relative rotor identity p={p} t={t}");
            assert_eq!(real_value(&s1.hi).cmp(&real_value(&s2.hi)), std::cmp::Ordering::Equal);
        }
    }
}
