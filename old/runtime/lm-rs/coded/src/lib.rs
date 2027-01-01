//! Spec §8 coded attention: the arithmetic, and nothing else.
//!
//! SPEC OF RECORD: the current tex in spec/ (v4.5 at this writing; see spec/conformance.map) — §2 constants
//! (Hurwitz order, beta = -(1+i)), §3 codeword form, §4 denotation
//! 2^(e+o) V and the canonical scale split, §6 rate classes, §8 datapath
//! asymmetry + conjugated-form score, §8.1 operand encoding, §8.2 KV
//! cache, §8.3 pow2 attention weights, §8.4 softmax exclusion.
//!
//! GENERATING REFERENCES (what each piece is checked against):
//!   * algebra — reference/gosper/feldspar_ops_suite.py A2/A3/F1 (unit-group
//!     closure, Re(p q̄) = <p,q>, twist-table identity). Ported here as
//!     tests::gosper_a3_conjugated_form, exhaustively.
//!   * encoder — reference/v3/fspec3/encode.py `encode_rows`: the exact
//!     weighted argmin over the enumerated codebook, row exponent searched
//!     over round(log2 rms) + [-4, 1], canonical split (min live o = 0).
//!     Same enumeration order, same tie-breaks (first index), f64 like the
//!     reference. Cross-checked codeword-for-codeword by
//!     runtime/lm-rs/coded/xcheck_fspec3.py.
//!   * codeword values — reference/v3/fspec3/codeword.py `value_d`
//!     (doubled Hurwitz coordinates), the same table runtime/codec uses.
//!
//! WHAT IS DELIBERATELY NOT HERE: softmax (fp, §8.4 says the claim never
//! covers it), the KV cache container (owned by the attention variant in
//! runtime/lm-rs/src/ops.rs), any C dependency (so `cargo test` proves the
//! identities standalone).
//!
//! CLAIM CLASS. Every operand is on the codebook (QK both coded, K and V
//! stored as codewords, AV by pow2 shift-add), so the three attention
//! axes declare ON_CODEBOOK. The score is the conjugated-form VALUE
//! Re(p q̄) = <p,q>, realized as an integer 4-vector dot on the decoded
//! codeword coordinates: bit-exact, and it uses small-integer multiplies,
//! so it is the dequant-and-multiply realization of §1 / CLAUDE.md rule
//! 4 — conformant, forfeiting only the multiplier-free claim over the
//! score, which §8.4 forfeits anyway while the softmax is floating point.
//! The unit-table (multiplier-free) realization is what the gosper A3
//! port checks the value against; making it the datapath is an
//! optimization, not a correctness change.

#![forbid(unsafe_code)]

pub mod gosper;
pub mod profile;

/* ------------------------------------------------------------ algebra */

/// Doubled Hurwitz coordinates: x = (a0 + a1 i + a2 j + a3 k)/2, all four
/// even (integer point) or all four odd (half-integer point). Exact.
pub type Q = [i64; 4];

/// beta = -(1+i), Nrd 2 (spec §2), doubled.
pub const BETA_D: Q = [-2, -2, 0, 0];

/// Canonical 24-unit table, spec Appendix A order (doubled coordinates):
/// 0..7 = +1,-1,+i,-i,+j,-j,+k,-k; 8..23 = (±1±i±j±k)/2 lexicographic in
/// sign, (++++) first. Identical to fspec3.units.UNITS_D and to the
/// HALF_NEG table in runtime/codec/fcs_kernel.c.
pub const UNITS_D: [[i8; 4]; 24] = [
    [2, 0, 0, 0], [-2, 0, 0, 0], [0, 2, 0, 0], [0, -2, 0, 0],
    [0, 0, 2, 0], [0, 0, -2, 0], [0, 0, 0, 2], [0, 0, 0, -2],
    [1, 1, 1, 1], [1, 1, 1, -1], [1, 1, -1, 1], [1, 1, -1, -1],
    [1, -1, 1, 1], [1, -1, 1, -1], [1, -1, -1, 1], [1, -1, -1, -1],
    [-1, 1, 1, 1], [-1, 1, 1, -1], [-1, 1, -1, 1], [-1, 1, -1, -1],
    [-1, -1, 1, 1], [-1, -1, 1, -1], [-1, -1, -1, 1], [-1, -1, -1, -1],
];

/// Tail digit set (spec §3), doubled: 0, 1, (1+i+j+k)/2, (1+i+j-k)/2.
pub const DIGITS_D: [[i8; 4]; 4] = [[0, 0, 0, 0], [2, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, -1]];

/// Plain quaternion product of two 4-tuples (no halving).
pub fn qmul(a: Q, b: Q) -> Q {
    let [a0, a1, a2, a3] = a;
    let [b0, b1, b2, b3] = b;
    [
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    ]
}

/// Product in doubled coordinates: doubled(xy) from doubled(x), doubled(y).
pub fn hmul(a: Q, b: Q) -> Q {
    let p = qmul(a, b);
    debug_assert!(p.iter().all(|c| c % 2 == 0), "not Hurwitz-closed: {a:?} {b:?}");
    [p[0] / 2, p[1] / 2, p[2] / 2, p[3] / 2]
}

pub fn hconj(a: Q) -> Q {
    [a[0], -a[1], -a[2], -a[3]]
}

pub fn hadd(a: Q, b: Q) -> Q {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

/// Doubled tuple denotes an element of the Hurwitz order.
pub fn is_hurwitz(a: Q) -> bool {
    let p = a[0] & 1;
    (a[1] & 1) == p && (a[2] & 1) == p && (a[3] & 1) == p
}

fn widen(v: [i8; 4]) -> Q {
    [v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64]
}

/* ----------------------------------------------------------- codewords */

pub const MAX_T: usize = 4;

/// One chunk symbol in reference (unpacked) form — the same fields as
/// `fcs_sym` in runtime/codec/fcs_kernel.h. `d` is finest-first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sym {
    pub zero: u8,
    pub o: u8,
    pub t: u8,
    pub u: u8,
    pub tt: u8,
    pub d: [u8; MAX_T],
}

impl Sym {
    pub const ZERO: Sym = Sym { zero: 1, o: 0, t: 0, u: 0, tt: 0, d: [0; MAX_T] };
}

/// Doubled-coordinate value of a codeword WITHOUT its octave; ZERO -> 0.
/// V(t,u,d) = beta^t (beta^T u + sum_k beta^k d_k)  (spec §3, finest-first).
pub fn value_d(s: &Sym) -> Q {
    if s.zero != 0 {
        return [0; 4];
    }
    let mut acc = widen(UNITS_D[s.u as usize]);
    for k in (0..s.tt as usize).rev() {
        acc = hmul(BETA_D, acc);
        acc = hadd(acc, widen(DIGITS_D[s.d[k] as usize]));
    }
    for _ in 0..s.t {
        acc = hmul(BETA_D, acc);
    }
    acc
}

/* --------------------------------------------------------- rate classes */

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateClass {
    pub name: &'static str,
    pub twist_free: bool,
    pub tail: u8,
    pub glue: bool,
}

/// Spec §6 table (fspec3.rateclass.CLASSES). Glue classes are listed so a
/// request for one gets a precise refusal rather than "unknown".
pub const CLASSES: [RateClass; 10] = [
    RateClass { name: "C0-", twist_free: false, tail: 0, glue: false },
    RateClass { name: "C0", twist_free: true, tail: 0, glue: false },
    RateClass { name: "C1g", twist_free: true, tail: 1, glue: true },
    RateClass { name: "C1", twist_free: true, tail: 1, glue: false },
    RateClass { name: "C2g", twist_free: true, tail: 2, glue: true },
    RateClass { name: "C2", twist_free: true, tail: 2, glue: false },
    RateClass { name: "C3g", twist_free: true, tail: 3, glue: true },
    RateClass { name: "C3", twist_free: true, tail: 3, glue: false },
    RateClass { name: "C4g", twist_free: true, tail: 4, glue: true },
    RateClass { name: "C4", twist_free: true, tail: 4, glue: false },
];

pub fn rate_class(name: &str) -> Option<RateClass> {
    CLASSES.iter().copied().find(|c| c.name == name)
}

pub const N_OCTAVES: u8 = 4;

/* ------------------------------------------------------------ codebook */

/// A chunk as the cache holds it: the symbol (the truth) plus its decoded
/// doubled coordinates (a pure function of the symbol, kept so a read
/// does not re-decode; the octave is NOT folded in — it is applied as a
/// shift at use, exactly as the codec datapath does).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chunk {
    pub sym: Sym,
    pub vd: [i8; 4],
}

impl Chunk {
    pub const ZERO: Chunk = Chunk { sym: Sym::ZERO, vd: [0; 4] };
    pub fn from_sym(sym: Sym) -> Chunk {
        let v = value_d(&sym);
        let vd = [v[0] as i8, v[1] as i8, v[2] as i8, v[3] as i8];
        debug_assert!((0..4).all(|i| vd[i] as i64 == v[i]));
        Chunk { sym, vd }
    }
}

/// The enumerated per-chunk codebook of a rate class under menu 0
/// (full 24 units + ZERO), in EXACTLY fspec3.encode.enumerate_codebook's
/// order: ZERO first, then (o, t, u, tail) with the tail as
/// itertools.product((0,1,2,3), repeat=T) — so an argmin tie resolves to
/// the same symbol as the reference.
pub struct Codebook {
    pub rc: RateClass,
    pub syms: Vec<Sym>,
    /// true (un-doubled) f64 value with the octave folded in: 2^o V.
    pub vals: Vec<[f64; 4]>,
}

impl Codebook {
    pub fn new(rc: RateClass) -> Result<Codebook, String> {
        if rc.glue {
            return Err(format!(
                "rate class {} has E8 glue, a joint choice over chunk PAIRS of a \
                 weight row; attention operands are encoded per head vector at \
                 inference time and this crate implements the non-glue classes \
                 only (C0-, C0, C1, C2, C3, C4). Pick one of those.",
                rc.name
            ));
        }
        let mut syms = vec![Sym::ZERO];
        let ntail = 1usize << (2 * rc.tail as usize);
        let twists: &[u8] = if rc.twist_free { &[0, 1] } else { &[0] };
        for o in 0..N_OCTAVES {
            for &t in twists {
                for u in 0..24u8 {
                    for i in 0..ntail {
                        let mut d = [0u8; MAX_T];
                        for k in 0..rc.tail as usize {
                            d[k] = ((i >> (2 * (rc.tail as usize - 1 - k))) & 3) as u8;
                        }
                        syms.push(Sym { zero: 0, o, t, u, tt: rc.tail, d });
                    }
                }
            }
        }
        let vals = syms
            .iter()
            .map(|s| {
                let v = value_d(s);
                let sc = (2.0f64).powi(s.o as i32) * 0.5;
                [v[0] as f64 * sc, v[1] as f64 * sc, v[2] as f64 * sc, v[3] as f64 * sc]
            })
            .collect();
        Ok(Codebook { rc, syms, vals })
    }

    pub fn len(&self) -> usize {
        self.syms.len()
    }
    pub fn is_empty(&self) -> bool {
        self.syms.is_empty()
    }
}

/* ------------------------------------------------------------- encoder */

/// numpy.round: half to even.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// The exact weighted argmin encoder of §8.1 ("ordinary rate-class
/// object", exact — so no approximation declaration is owed), a port of
/// fspec3.encode.encode_rows for one row (= one head vector).
pub struct Encoder {
    pub cb: Codebook,
    /// Row-exponent search offsets around round(log2 rms); the reference
    /// uses range(-4, 2).
    pub e_search: std::ops::Range<i32>,
}

impl Encoder {
    pub fn new(rc: RateClass) -> Result<Encoder, String> {
        Ok(Encoder { cb: Codebook::new(rc)?, e_search: -4..2 })
    }

    /// Encode `x` (length 4·N) into `out` (length N). Returns the row
    /// exponent e; chunk denotation is 2^(e + o) V, in the canonical scale
    /// split (min live octave 0; an all-ZERO row carries e = 0).
    pub fn encode(&self, x: &[f32], out: &mut [Chunk]) -> i32 {
        let n = out.len();
        assert_eq!(x.len(), 4 * n, "operand length must be 4 x chunk count");
        let xs: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let ms: f64 = xs.iter().map(|v| v * v).sum::<f64>() / (4 * n) as f64;
        let rms = ms.sqrt().max(1e-30);
        let e0 = round_half_even(rms.log2()) as i32;

        let mut best_cost = f64::INFINITY;
        let mut best_e = 0i32;
        let mut best_idx = vec![0usize; n];
        let mut idx = vec![0usize; n];
        for de in self.e_search.clone() {
            let e = e0 + de;
            let scale = (2.0f64).powi(e);
            let mut cost = 0.0f64;
            for c in 0..n {
                let xc = &xs[4 * c..4 * c + 4];
                let mut bi = 0usize;
                let mut bs = f64::INFINITY;
                for (i, v) in self.cb.vals.iter().enumerate() {
                    let d0 = xc[0] - scale * v[0];
                    let d1 = xc[1] - scale * v[1];
                    let d2 = xc[2] - scale * v[2];
                    let d3 = xc[3] - scale * v[3];
                    let s = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    if s < bs {
                        bs = s;
                        bi = i;
                    }
                }
                idx[c] = bi;
                cost += bs;
            }
            if cost < best_cost {
                best_cost = cost;
                best_e = e;
                best_idx.copy_from_slice(&idx);
            }
        }
        // canonical scale split (spec §4)
        let mut dmin = u8::MAX;
        for &i in &best_idx {
            let s = &self.cb.syms[i];
            if s.zero == 0 && s.o < dmin {
                dmin = s.o;
            }
        }
        if dmin == u8::MAX {
            // all ZERO: e is unobservable, emit 0
            for o in out.iter_mut() {
                *o = Chunk::ZERO;
            }
            return 0;
        }
        for (c, &i) in best_idx.iter().enumerate() {
            let mut s = self.cb.syms[i];
            if s.zero == 0 {
                s.o -= dmin;
            }
            out[c] = Chunk::from_sym(s);
        }
        best_e + dmin as i32
    }
}

/* --------------------------------------------------------------- score */

/// Conjugated-form QK score over two coded head vectors (spec §8):
/// returns the integer R with  <q, k> = R · 2^(e_q + e_k − 2)  exactly.
/// Per 4-block: one product read Re(V_q V̄_k) = <V_q, V_k> (the A3
/// identity) on the doubled coordinates, one octave sum, one shift.
pub fn score_r(q: &[Chunk], k: &[Chunk]) -> i64 {
    debug_assert_eq!(q.len(), k.len());
    let mut r: i64 = 0;
    for (a, b) in q.iter().zip(k) {
        if a.sym.zero != 0 || b.sym.zero != 0 {
            continue;
        }
        let dot = (a.vd[0] as i64) * (b.vd[0] as i64)
            + (a.vd[1] as i64) * (b.vd[1] as i64)
            + (a.vd[2] as i64) * (b.vd[2] as i64)
            + (a.vd[3] as i64) * (b.vd[3] as i64);
        r += dot << (a.sym.o + b.sym.o);
    }
    r
}

/// The score as a float, exact: R < 2^24 for any head dim <= 256, so the
/// f64 (and f32) conversion is lossless before the fp softmax.
pub fn score_f64(r: i64, e_q: i32, e_k: i32) -> f64 {
    (r as f64) * (2.0f64).powi(e_q + e_k - 2)
}

/* ------------------------------------------------------- pow2 weights */

/// §8.3: the attention weight rounded to a power of two — nearest in
/// log2 (the pinned VALUE), weights below 2^floor are exactly zero, NO
/// renormalization. Returns m with weight = 2^m, or None for zero. This
/// is the rounding rule the spec's measured §8.3 note was produced under
/// (arm a3: round(log2 w), floor 2^-16, no renorm); it is a decision and
/// it is declared with the variant.
pub fn pow2_exp(p: f64, floor_log2: i32) -> Option<i32> {
    if !(p > 0.0) {
        return None;
    }
    let l = p.log2();
    if l < floor_log2 as f64 {
        return None;
    }
    Some(l.round() as i32)
}

/* ------------------------------------------------------------------ AV */

/// §8.3 AV mix by shift-add over the coded V window, exact:
///   out_i = Σ_t 2^{m_t} · 2^{e_t + o_{t,c(i)}} · vd_{t,i} / 2
/// Exponent reconciliation happens HERE, at read, against the reading
/// window (spec §8.2): the common floor E = min over live terms of
/// (e_t + o_tc + m_t) is taken over exactly the positions being read, so
/// every term is a LEFT shift (exact) into an i128 accumulator, and the
/// cache itself is never touched. `terms` = (e_t, m_t, slot) for every
/// position with a nonzero weight; `chunks(slot)` returns that position's
/// dh/4 coded chunks for the head. Returns E; `out` receives acc·2^(E−1).
pub fn av_mix<'a, F>(terms: &[(i32, i32, usize)], chunks: F, dh: usize, out: &mut [f32]) -> i32
where
    F: Fn(usize) -> &'a [Chunk],
{
    let nch = dh / 4;
    let mut floor = i32::MAX;
    for &(e, m, slot) in terms {
        for ch in chunks(slot).iter().take(nch) {
            if ch.sym.zero == 0 {
                let x = e + m + ch.sym.o as i32;
                if x < floor {
                    floor = x;
                }
            }
        }
    }
    if floor == i32::MAX {
        for v in out.iter_mut().take(dh) {
            *v = 0.0;
        }
        return 0;
    }
    let mut acc = vec![0i128; dh];
    for &(e, m, slot) in terms {
        let cs = chunks(slot);
        for (c, ch) in cs.iter().enumerate().take(nch) {
            if ch.sym.zero != 0 {
                continue;
            }
            let sh = (e + m + ch.sym.o as i32 - floor) as u32;
            debug_assert!(sh < 120, "AV shift {sh} exceeds the i128 budget");
            for i in 0..4 {
                acc[4 * c + i] += (ch.vd[i] as i128) << sh;
            }
        }
    }
    let sc = (2.0f64).powi(floor - 1);
    for i in 0..dh {
        out[i] = (acc[i] as f64 * sc) as f32;
    }
    floor
}

/* -------------------------------------------------------------- tests */

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*: deterministic, dependency-free.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn bpow(k: i32) -> Q {
        // beta^k for k >= 0 in doubled coords; k < 0 not needed here.
        let mut v: Q = [2, 0, 0, 0];
        for _ in 0..k {
            v = hmul(BETA_D, v);
        }
        v
    }

    fn unit_index(q: Q) -> Option<usize> {
        UNITS_D.iter().position(|u| widen(*u) == q)
    }

    /// Divide a doubled Hurwitz value by beta^n exactly (multiply by
    /// conj(beta)^n, divide by 2^n); None if not divisible.
    fn div_beta_pow(x: Q, n: i32) -> Option<Q> {
        let mut v = x;
        for _ in 0..n {
            v = hmul(hconj(BETA_D), v); // beta_bar * v (doubled)
            if v.iter().any(|c| c % 2 != 0) {
                return None;
            }
            v = [v[0] / 2, v[1] / 2, v[2] / 2, v[3] / 2];
        }
        Some(v)
    }

    #[test]
    fn unit_table_is_the_24_cell() {
        // every unit has reduced norm 1, and the table is closed under
        // products and conjugation (gosper A2)
        for u in UNITS_D {
            let q = widen(u);
            assert_eq!(q.iter().map(|c| c * c).sum::<i64>(), 4);
        }
        for a in UNITS_D {
            for b in UNITS_D {
                assert!(unit_index(hmul(widen(a), widen(b))).is_some());
            }
            assert!(unit_index(hconj(widen(a))).is_some());
        }
    }

    /// PORT OF reference/gosper/feldspar_ops_suite.py A3, exhaustive:
    /// for p = beta^a u, q = beta^b v, u,v units, a,b in 0..4:
    ///   (i)   beta^-(a+b) (p q̄) is a unit        [QK conjugated form]
    ///   (ii)  beta^-(a+b) (p q)  is a unit        [W x A form]
    ///   (iii) Re(p q̄) == <p,q>                   [the score identity]
    /// plus the twist-table period (F1): c(u) = beta^-1 u beta has period
    /// <= 4, so the census range covers a full period.
    #[test]
    fn gosper_a3_conjugated_form() {
        let mut tot = 0;
        for a in 0..5 {
            for b in 0..5 {
                for u in UNITS_D {
                    let p = hmul(bpow(a), widen(u));
                    for v in UNITS_D {
                        let q = hmul(bpow(b), widen(v));
                        tot += 1;
                        let pqc = hmul(p, hconj(q));
                        // (iii) on doubled coords: qmul(p, q̄)[0] = 4·Re(p q̄),
                        // Σ p_i q_i = 4·<p,q>
                        let dot: i64 = (0..4).map(|i| p[i] * q[i]).sum();
                        assert_eq!(qmul(p, hconj(q))[0], dot);
                        let w = div_beta_pow(pqc, a + b).expect("beta divides p q̄");
                        assert!(unit_index(w).is_some(), "conj form not a unit");
                        let w2 = div_beta_pow(hmul(p, q), a + b).expect("beta divides p q");
                        assert!(unit_index(w2).is_some(), "plain form not a unit");
                    }
                }
            }
        }
        assert_eq!(tot, 14400);
        // twist-table period
        let mut per = 0;
        for u in UNITS_D {
            let mut v = widen(u);
            let mut p = 0;
            loop {
                v = div_beta_pow(hmul(v, BETA_D), 1).unwrap(); // beta^-1 v beta
                p += 1;
                if v == widen(u) {
                    break;
                }
                assert!(p < 16);
            }
            per = per.max(p);
        }
        assert!(per <= 4, "twist period {per}");
    }

    #[test]
    fn codebook_counts_match_spec_section_6() {
        // §6: C0 = 193 = 48 x 4 octaves + ZERO; C0- = 97; C2 = 3073
        assert_eq!(Codebook::new(rate_class("C0-").unwrap()).unwrap().len(), 97);
        assert_eq!(Codebook::new(rate_class("C0").unwrap()).unwrap().len(), 193);
        assert_eq!(Codebook::new(rate_class("C1").unwrap()).unwrap().len(), 769);
        assert_eq!(Codebook::new(rate_class("C2").unwrap()).unwrap().len(), 3073);
        assert!(Codebook::new(rate_class("C2g").unwrap()).is_err());
        // every codeword's doubled value is Hurwitz and fits the i8 cache
        for rc in ["C0-", "C0", "C1", "C2", "C3", "C4"] {
            let cb = Codebook::new(rate_class(rc).unwrap()).unwrap();
            for s in &cb.syms {
                let v = value_d(s);
                assert!(is_hurwitz(v));
                assert!(v.iter().all(|c| c.abs() <= 127), "{rc}: {v:?}");
                let _ = Chunk::from_sym(*s);
            }
        }
    }

    /// Dequantize a coded head vector to exact f64 (dyadic, lossless
    /// here): x_i = 2^(e+o) · vd_i / 2.
    fn dequant(e: i32, ch: &[Chunk]) -> Vec<f64> {
        let mut v = Vec::with_capacity(4 * ch.len());
        for c in ch {
            let sc = (2.0f64).powi(e + c.sym.o as i32 - 1);
            for i in 0..4 {
                v.push(c.vd[i] as f64 * sc);
            }
        }
        v
    }

    fn random_grid_vec(rng: &mut Rng, n: usize, bits: u32, ex: i32) -> Vec<f32> {
        let cap = (1i64 << bits) - 1;
        let sc = (2.0f64).powi(ex);
        (0..n)
            .map(|_| {
                let r = rng.next();
                if r & 15 == 0 {
                    0.0
                } else {
                    (((r >> 4) % (2 * cap as u64 + 1)) as i64 - cap) as f64 * sc
                }
            })
            .map(|v| v as f32)
            .collect()
    }

    /// THE ACCEPTANCE TEST (modelled on runtime/tests/test_qk_exact.c):
    /// for random grid vectors q, k, encoded exactly, the integer datapath
    /// score satisfies  R · 2^(e_q+e_k−2) == <dequant(q), dequant(k)>
    /// EXACTLY, across head dims, classes, exponents and sparsity — an
    /// independent floating dequant-and-multiply path (exact in f64 at
    /// these magnitudes) against the shift-add integer form. Plus the A3
    /// identity per chunk on the actual codewords.
    #[test]
    fn exact_qk_identity() {
        let classes = ["C0-", "C0", "C1", "C2", "C3", "C4"];
        let encs: Vec<Encoder> = classes
            .iter()
            .map(|c| Encoder::new(rate_class(c).unwrap()).unwrap())
            .collect();
        let mut rng = Rng(0xB10C0DED_5EED_1234);
        let trials = 20000;
        let mut checked = 0;
        for trial in 0..trials {
            let ei = (trial % 6) as usize; // every class equally, C4 is slow
            let enc = &encs[if ei == 5 && trial % 24 != 5 { 3 } else { ei }];
            let nch = 1 + rng.below(16) as usize;
            let bits = 3 + rng.below(10) as u32;
            let eq = rng.below(21) as i32 - 14;
            let ek = rng.below(21) as i32 - 14;
            let mut q = random_grid_vec(&mut rng, 4 * nch, bits, eq);
            let mut k = random_grid_vec(&mut rng, 4 * nch, bits, ek);
            if rng.below(32) == 0 {
                q.iter_mut().for_each(|v| *v = 0.0);
            }
            if rng.below(32) == 0 {
                k.iter_mut().for_each(|v| *v = 0.0);
            }
            let mut cq = vec![Chunk::ZERO; nch];
            let mut ck = vec![Chunk::ZERO; nch];
            let e_q = enc.encode(&q, &mut cq);
            let e_k = enc.encode(&k, &mut ck);
            // canonical split held
            let live_min = cq.iter().filter(|c| c.sym.zero == 0).map(|c| c.sym.o).min();
            assert!(live_min.is_none() || live_min == Some(0));
            if live_min.is_none() {
                assert_eq!(e_q, 0);
            }
            // per-chunk A3 (iii) on the real codewords
            for (a, b) in cq.iter().zip(&ck) {
                let pa = widen(a.vd);
                let pb = widen(b.vd);
                let dot: i64 = (0..4).map(|i| pa[i] * pb[i]).sum();
                assert_eq!(qmul(pa, hconj(pb))[0], dot);
            }
            let r = score_r(&cq, &ck);
            let got = score_f64(r, e_q, e_k);
            let dq = dequant(e_q, &cq);
            let dk = dequant(e_k, &ck);
            let want: f64 = dq.iter().zip(&dk).map(|(a, b)| a * b).sum();
            assert_eq!(got, want, "trial {trial}: class {} nch {nch}", enc.cb.rc.name);
            checked += 1;
        }
        assert_eq!(checked, trials);
    }

    /// The pow2 AV mix by shift-add equals Σ_t 2^{m_t} · dequant(V_t)
    /// exactly, over random windows with per-position exponents.
    #[test]
    fn pow2_av_identity() {
        let enc = Encoder::new(rate_class("C2").unwrap()).unwrap();
        let mut rng = Rng(0xA5A5_1234_9876_0001);
        for trial in 0..400 {
            let nch = 1 + rng.below(8) as usize;
            let dh = 4 * nch;
            let t = 1 + rng.below(12) as usize;
            let mut cache: Vec<Vec<Chunk>> = Vec::new();
            let mut es = Vec::new();
            for _ in 0..t {
                let ex = rng.below(17) as i32 - 10;
                let bits = 3 + rng.below(8) as u32;
                let v = random_grid_vec(&mut rng, dh, bits, ex);
                let mut c = vec![Chunk::ZERO; nch];
                es.push(enc.encode(&v, &mut c));
                cache.push(c);
            }
            // random softmax-like weights, pow2 rounded
            let raw: Vec<f64> = (0..t).map(|_| (rng.below(1000) as f64 / 1000.0).powi(3)).collect();
            let den: f64 = raw.iter().sum::<f64>().max(1e-9);
            let mut terms = Vec::new();
            let mut want = vec![0.0f64; dh];
            for (i, p) in raw.iter().enumerate() {
                if let Some(m) = pow2_exp(p / den, -16) {
                    terms.push((es[i], m, i));
                    let dv = dequant(es[i], &cache[i]);
                    let w = (2.0f64).powi(m);
                    for j in 0..dh {
                        want[j] += w * dv[j];
                    }
                }
            }
            let mut out = vec![0.0f32; dh];
            av_mix(&terms, |s| &cache[s][..], dh, &mut out);
            for j in 0..dh {
                assert_eq!(out[j], want[j] as f32, "trial {trial} elem {j}");
            }
        }
    }

    #[test]
    fn pow2_rounding_rule() {
        assert_eq!(pow2_exp(1.0, -16), Some(0));
        assert_eq!(pow2_exp(0.5, -16), Some(-1));
        assert_eq!(pow2_exp(0.7, -16), Some(-1)); // log2 0.7 = -0.51 -> -1
        assert_eq!(pow2_exp(0.71, -16), Some(0)); // log2 0.71 = -0.49 -> 0
        assert_eq!(pow2_exp(1e-6, -16), None);
        assert_eq!(pow2_exp(0.0, -16), None);
    }

    #[test]
    fn round_half_even_is_numpy() {
        assert_eq!(round_half_even(0.5), 0.0);
        assert_eq!(round_half_even(1.5), 2.0);
        assert_eq!(round_half_even(-0.5), 0.0);
        assert_eq!(round_half_even(-1.5), -2.0);
        assert_eq!(round_half_even(2.3), 2.0);
        assert_eq!(round_half_even(-2.7), -3.0);
    }
}
