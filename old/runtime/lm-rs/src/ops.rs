//! The four operator families as traits.
//!
//! In C this had to be a hand-rolled table of function pointers plus a
//! `void *state` per variant, with the lifetime of that state maintained
//! by convention. Here it is a trait and an owned value, so "the KV cache
//! belongs to the attention variant" is enforced rather than documented —
//! which matters, because the C model layer's two worst bugs were a
//! use-after-free on state owned by the wrong party and two live mutable
//! aliases of one buffer.
//!
//! DECLARATION RULE. Each attention variant carries its own typed
//! `AttnConf`, and the engine reads it from the variants actually
//! selected. The C engines held a `static const fcs_attn_conformance`
//! asserting fp32 on all three axes, which would have gone on saying fp32
//! after a coded-attention variant was dropped in — the same defect the
//! kernel layer fixed, one level up.

use crate::ffi::LmArch;
use fcs_coded_attn as coded;
use std::sync::{Arc, OnceLock};

/// Mirrors the closed vocabulary in runtime/codec/fcs_conformance.h.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AttnPath {
    None = 0,
    OnCodebook = 1,
    Dequant = 2,
    Int8 = 3,
    Fp16 = 4,
    Fp32 = 5,
    Snapped = 6,
    /// The exact model: certified dyadic intervals, beta-string values,
    /// no placement and no snap. Strongest correctness class; forfeits
    /// the multiplier-free claim (big-integer multiplies everywhere).
    Exact = 7,
}

#[derive(Clone, Copy)]
pub struct AttnConf {
    pub qk: AttnPath,
    pub av: AttnPath,
    pub kv: AttnPath,
    /// The softmax (exp + reciprocal) evaluates in floating point. Spec
    /// §8.4: while it does, a multiplier-free claim MUST NOT cover
    /// attention EVEN WHEN all three axes are on the codebook; only the
    /// integer profile (§12–§16) lifts this.
    pub softmax_fp: bool,
    pub note: &'static str,
}

impl AttnConf {
    /// `mf_covers_attn` is DERIVED, never asserted: true only when all
    /// three axes are on the codebook AND the softmax is not floating
    /// point (§8.4). In C this was an independently settable field that
    /// a lint had to police — and the lint only knew the first half.
    pub fn mf_covers_attn(&self) -> bool {
        self.qk == AttnPath::OnCodebook
            && self.av == AttnPath::OnCodebook
            && self.kv == AttnPath::OnCodebook
            && !self.softmax_fp
    }

    /// Combine per-layer declarations conservatively: a model is only as
    /// covered as its least-covered layer, so one fp32 layer stops the
    /// whole model claiming its attention is on the codebook.
    pub fn merge(items: &[AttnConf]) -> AttnConf {
        let worst = |a: AttnPath, b: AttnPath| if (a as i32) >= (b as i32) { a } else { b };
        let mut out = items.first().copied().unwrap_or(AttnConf {
            qk: AttnPath::None,
            av: AttnPath::None,
            kv: AttnPath::None,
            softmax_fp: true,
            note: "",
        });
        for it in items.iter().skip(1) {
            out.qk = worst(out.qk, it.qk);
            out.av = worst(out.av, it.av);
            out.kv = worst(out.kv, it.kv);
            out.softmax_fp |= it.softmax_fp;
        }
        out
    }
}

/* ------------------------------------------------------------ position */

pub trait PosOp {
    fn name(&self) -> &'static str;
    fn apply(&self, a: &LmArch, vec: &mut [f32], nheads: usize, pos: usize);
}

pub struct Rope;
impl PosOp for Rope {
    fn name(&self) -> &'static str {
        "rope"
    }
    fn apply(&self, a: &LmArch, vec: &mut [f32], nheads: usize, pos: usize) {
        let dh = a.dh as usize;
        let half = dh / 2;
        for h in 0..nheads {
            let base = h * dh;
            for i in 0..half {
                // f32 throughout, matching the C core's powf/cosf/sinf
                // exactly. Not fussiness: it makes a BITWISE C-vs-Rust
                // comparison possible, which is a far stronger statement
                // about the port than "agrees to a tolerance".
                let inv = a.rope_theta.powf(-2.0 * i as f32 / dh as f32);
                let ang = pos as f32 * inv;
                let (s, c) = (ang.sin(), ang.cos());
                let (x, y) = (vec[base + i], vec[base + i + half]);
                vec[base + i] = x * c - y * s;
                vec[base + i + half] = y * c + x * s;
            }
        }
    }
}

/// No positional encoding. A real variant (NoPE), not a placeholder: it is
/// what a healed checkpoint served under the profile class would use.
pub struct NoPos;
impl PosOp for NoPos {
    fn name(&self) -> &'static str {
        "none"
    }
    fn apply(&self, _a: &LmArch, _v: &mut [f32], _n: usize, _p: usize) {}
}

/* ------------------------------------------------------- normalisation */

pub trait NormOp {
    fn name(&self) -> &'static str;
    fn apply(&self, a: &LmArch, x: &[f32], g: &[f32], o: &mut [f32]);
}

pub struct RmsNorm;
impl NormOp for RmsNorm {
    fn name(&self) -> &'static str {
        "rmsnorm"
    }
    fn apply(&self, a: &LmArch, x: &[f32], g: &[f32], o: &mut [f32]) {
        let n = o.len();
        let ss: f64 = x[..n].iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let inv = 1.0f32 / ((ss / n as f64) as f32 + a.eps).sqrt();
        for i in 0..n {
            o[i] = x[i] * inv * g[i];
        }
    }
}

/* ----------------------------------------------------------- attention */

/// The cache is an owned object of the variant's own type. A full
/// attention cache is `[ctx][KVH][DH]`; a windowed one needs only
/// `[W][KVH][DH]`; a §8 coded one would hold codewords. None of those can
/// be reached by parameterising a single fixed layout, which is why the C
/// version could not accommodate the spec's own next claim class.
pub trait AttnCache {
    fn reset(&mut self);
    fn bytes(&self) -> usize;
    fn store(&mut self, a: &LmArch, pos: usize, k: &[f32], v: &[f32]);
    fn apply(
        &self,
        a: &LmArch,
        pos: usize,
        q: &[f32],
        sinks: Option<&[f32]>,
        scratch: &mut [f32],
        out: &mut [f32],
    );
}

pub trait AttnOp {
    fn name(&self) -> &'static str;
    fn conf(&self) -> AttnConf;
    fn cache_new(&self, a: &LmArch, layer: usize) -> Box<dyn AttnCache>;
}

/// Shared scoring, used by both fp32 variants so the two differ ONLY in
/// how the cache is indexed — the difference the interface exists for.
/// `at` maps an absolute position to its slot in the caller's storage.
#[allow(clippy::too_many_arguments)]
fn score_and_mix(
    a: &LmArch,
    kbuf: &[f32],
    vbuf: &[f32],
    at: impl Fn(usize) -> usize,
    lo: usize,
    pos: usize,
    q: &[f32],
    sinks: Option<&[f32]>,
    scratch: &mut [f32],
    out: &mut [f32],
) {
    let (dh, h, kvh) = (a.dh as usize, a.h as usize, a.kvh as usize);
    let grp = h / kvh;
    for hh in 0..h {
        let qh = &q[hh * dh..hh * dh + dh];
        let kv = hh / grp;
        let mut mx = f32::NEG_INFINITY;
        for t in lo..=pos {
            let off = (at(t) * kvh + kv) * dh;
            let mut s = 0.0f32;
            for i in 0..dh {
                s += qh[i] * kbuf[off + i];
            }
            s *= a.attn_mult;
            scratch[t - lo] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut den = 0.0f32;
        for t in lo..=pos {
            let e = (scratch[t - lo] - mx).exp();
            scratch[t - lo] = e;
            den += e;
        }
        let idn = 1.0f32 / den;
        let o = &mut out[hh * dh..hh * dh + dh];
        o.fill(0.0);
        for t in lo..=pos {
            let off = (at(t) * kvh + kv) * dh;
            let p = scratch[t - lo] * idn;
            for i in 0..dh {
                o[i] += p * vbuf[off + i];
            }
        }
        if let Some(sk) = sinks {
            // out *= sigmoid(lse - sink_h), lse over the MASKED scores.
            let lse = mx + den.ln();
            let g = 1.0f32 / (1.0f32 + (-(lse - sk[hh])).exp());
            for v in o.iter_mut() {
                *v *= g;
            }
        }
    }
}

/// Full causal attention: the whole prefix, `ctx` slots.
pub struct AttnFp32Full;

struct FullCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl AttnCache for FullCache {
    fn reset(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
    }
    fn bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 4
    }
    fn store(&mut self, a: &LmArch, pos: usize, k: &[f32], v: &[f32]) {
        let n = (a.kvh * a.dh) as usize;
        self.k[pos * n..pos * n + n].copy_from_slice(&k[..n]);
        self.v[pos * n..pos * n + n].copy_from_slice(&v[..n]);
    }
    fn apply(
        &self,
        a: &LmArch,
        pos: usize,
        q: &[f32],
        sinks: Option<&[f32]>,
        scratch: &mut [f32],
        out: &mut [f32],
    ) {
        score_and_mix(a, &self.k, &self.v, |t| t, 0, pos, q, sinks, scratch, out);
    }
}

impl AttnOp for AttnFp32Full {
    fn name(&self) -> &'static str {
        "fp32-full"
    }
    fn conf(&self) -> AttnConf {
        AttnConf {
            qk: AttnPath::Fp32,
            av: AttnPath::Fp32,
            kv: AttnPath::Fp32,
            softmax_fp: true,
            note: FP32_DECLINES,
        }
    }
    fn cache_new(&self, a: &LmArch, _layer: usize) -> Box<dyn AttnCache> {
        let n = (a.ctx * a.kvh * a.dh) as usize;
        Box::new(FullCache {
            k: vec![0.0; n],
            v: vec![0.0; n],
        })
    }
}

/// Sliding window, with the cache sized to the WINDOW rather than the
/// context. The C version allocated `ctx` slots for every layer even when
/// a layer could only ever read `W` of them; for sliding-window at long context
/// that was most of the KV memory, and it was unfixable without the cache
/// belonging to the variant. Positions wrap modulo W.
pub struct AttnFp32Window;

struct WindowCache {
    k: Vec<f32>,
    v: Vec<f32>,
    w: usize,
}

impl AttnCache for WindowCache {
    fn reset(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
    }
    fn bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 4
    }
    fn store(&mut self, a: &LmArch, pos: usize, k: &[f32], v: &[f32]) {
        let n = (a.kvh * a.dh) as usize;
        let slot = pos % self.w;
        self.k[slot * n..slot * n + n].copy_from_slice(&k[..n]);
        self.v[slot * n..slot * n + n].copy_from_slice(&v[..n]);
    }
    fn apply(
        &self,
        a: &LmArch,
        pos: usize,
        q: &[f32],
        sinks: Option<&[f32]>,
        scratch: &mut [f32],
        out: &mut [f32],
    ) {
        let lo = (pos + 1).saturating_sub(self.w);
        let w = self.w;
        score_and_mix(a, &self.k, &self.v, |t| t % w, lo, pos, q, sinks, scratch, out);
    }
}

impl AttnOp for AttnFp32Window {
    fn name(&self) -> &'static str {
        "fp32-window"
    }
    fn conf(&self) -> AttnConf {
        AttnConf {
            qk: AttnPath::Fp32,
            av: AttnPath::Fp32,
            kv: AttnPath::Fp32,
            softmax_fp: true,
            note: FP32_DECLINES,
        }
    }
    fn cache_new(&self, a: &LmArch, _layer: usize) -> Box<dyn AttnCache> {
        let w = a.sliding_window.max(1) as usize;
        let n = w * (a.kvh * a.dh) as usize;
        Box::new(WindowCache {
            k: vec![0.0; n],
            v: vec![0.0; n],
            w,
        })
    }
}


/// What an fp32 variant is DECLINING (repo lint rule: a non-on-codebook
/// axis must name the coded implementation it does not use).
const FP32_DECLINES: &str = "fp32 by choice, not by absence: the §8 coded \
variant runtime/lm-rs/src/ops.rs AttnCoded (FC_ATTN=coded) over \
runtime/lm-rs/coded serves QK/AV/KV on the codebook in this same core.";

/* ------------------------------------------------- §8 coded attention */

/// Knobs of the coded variant, read once. Every one is printed in the
/// declaration: they change the VALUE computed, so they are part of the
/// claim, not a tuning detail.
pub struct CodedCfg {
    pub enc: coded::Encoder,
    /// weights below 2^floor are exactly zero (§8.3 rounding rule)
    pub pow2_floor: i32,
    pub note: &'static str,
}

fn env_str(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.is_empty())
}

static CODED_CFG: OnceLock<Result<Arc<CodedCfg>, String>> = OnceLock::new();

pub fn coded_cfg() -> Result<Arc<CodedCfg>, String> {
    CODED_CFG
        .get_or_init(|| {
            let cls = env_str("FC_ATTN_CLASS").unwrap_or_else(|| "C2".into());
            let rc = coded::rate_class(&cls).ok_or_else(|| {
                format!(
                    "FC_ATTN_CLASS='{cls}' is not a spec §6 rate class; known: {}",
                    coded::CLASSES.iter().map(|c| c.name).collect::<Vec<_>>().join(", ")
                )
            })?;
            let enc = coded::Encoder::new(rc)?;
            let pow2_floor: i32 = match env_str("FC_ATTN_POW2_FLOOR") {
                Some(v) => v
                    .parse()
                    .map_err(|_| format!("FC_ATTN_POW2_FLOOR='{v}' is not an integer log2"))?,
                None => -16,
            };
            let note = format!(
                "§8 coded attention (spec v4.4): Q, K, V each encoded per head vector \
                 at inference time as an ordinary rate-class object, class {cls} \
                 ({} codes/chunk incl. ZERO), by the EXACT weighted argmin \
                 (fspec3.encode port, canonical scale split; no approximation to \
                 declare); KV cache holds codewords + one exponent per position \
                 per head, never rewritten, exponents reconciled at read against \
                 the reading window; QK = conjugated-form value Re(V_q V̄_k) as an \
                 exact integer 4-block dot with a static exponent (dequant-and-\
                 multiply realization: bit-exact, forfeits the multiplier-free \
                 claim over the score); softmax fp64 on exact scores (§8.4: the \
                 mf claim does not cover attention while this is fp); attention \
                 weights rounded to the nearest power of two in log2, floor \
                 2^{pow2_floor} -> 0, NOT renormalized (the §8.3 measured note's \
                 rule); AV by shift-add on the coded V window (i128), exact; muP \
                 attention_multiplier applied to the score in fp64 (declared); \
                 attention-sink gate sigmoid(lse - sink) applied to the mixed \
                 output in fp32 (declared, outside the AV mix). Identity proofs: \
                 runtime/lm-rs/coded `cargo test` (gosper A3 port exhaustive; \
                 exact-QK identity 20k trials; pow2-AV identity).",
                enc.cb.len()
            );
            Ok(Arc::new(CodedCfg { enc, pow2_floor, note: Box::leak(note.into_boxed_str()) }))
        })
        .clone()
}

/// The coded variant. Full causal (`windowed == false`, ctx slots) or a
/// sliding window (arch `sliding_window` slots, ring-indexed). One type
/// for both because the cache logic differs only in the slot map, exactly
/// as for the fp32 pair.
pub struct AttnCoded {
    cfg: Arc<CodedCfg>,
    windowed: bool,
}

/// Per slot: for each KV head, one exponent for K and one for V, then the
/// dh/4 chunks of K and of V. Bytes per slot per head: 2 + 2·(dh/4)·12.
struct CodedCache {
    cfg: Arc<CodedCfg>,
    slots: usize,
    nch: usize,
    kvh: usize,
    ek: Vec<i8>,             // [slots][kvh]
    ev: Vec<i8>,             // [slots][kvh]
    kc: Vec<coded::Chunk>,   // [slots][kvh][nch]
    vc: Vec<coded::Chunk>,   // [slots][kvh][nch]
    written: Vec<bool>,      // [slots] — a slot never written is not readable
}

impl CodedCache {
    fn slot_of(&self, pos: usize) -> usize {
        pos % self.slots
    }
    fn k_at(&self, slot: usize, kv: usize) -> &[coded::Chunk] {
        let o = (slot * self.kvh + kv) * self.nch;
        &self.kc[o..o + self.nch]
    }
    fn v_at(&self, slot: usize, kv: usize) -> &[coded::Chunk] {
        let o = (slot * self.kvh + kv) * self.nch;
        &self.vc[o..o + self.nch]
    }
}

impl AttnCache for CodedCache {
    fn reset(&mut self) {
        self.written.fill(false);
    }
    fn bytes(&self) -> usize {
        self.ek.len() + self.ev.len()
            + (self.kc.len() + self.vc.len()) * std::mem::size_of::<coded::Chunk>()
            + self.written.len()
    }
    fn store(&mut self, a: &LmArch, pos: usize, k: &[f32], v: &[f32]) {
        let dh = a.dh as usize;
        let slot = self.slot_of(pos);
        // Encode ONCE at write; the cache MUST NOT be re-clamped, re-scaled
        // or rewritten after (§8.2). A ring slot being reused for a later
        // position is a new write of a new position, not a rewrite.
        for kv in 0..self.kvh {
            let o = (slot * self.kvh + kv) * self.nch;
            let ek = self.cfg.enc.encode(&k[kv * dh..kv * dh + dh], &mut self.kc[o..o + self.nch]);
            let ev = self.cfg.enc.encode(&v[kv * dh..kv * dh + dh], &mut self.vc[o..o + self.nch]);
            debug_assert!(ek as i8 as i32 == ek && ev as i8 as i32 == ev);
            self.ek[slot * self.kvh + kv] = ek as i8;
            self.ev[slot * self.kvh + kv] = ev as i8;
        }
        self.written[slot] = true;
    }
    fn apply(
        &self,
        a: &LmArch,
        pos: usize,
        q: &[f32],
        sinks: Option<&[f32]>,
        scratch: &mut [f32],
        out: &mut [f32],
    ) {
        let (dh, h, kvh) = (a.dh as usize, a.h as usize, a.kvh as usize);
        let grp = h / kvh;
        let lo = if self.slots >= pos + 1 { 0 } else { pos + 1 - self.slots };
        let n = pos + 1 - lo;
        let mut qc = vec![coded::Chunk::ZERO; self.nch];
        let mut sc = vec![0.0f64; n];
        let mut terms: Vec<(i32, i32, usize)> = Vec::with_capacity(n);
        for hh in 0..h {
            let kv = hh / grp;
            // Q on the codebook: the same encoder as K (§8 asymmetry
            // rule — the activation operand is placed on the codebook,
            // declared; both operands coded here).
            let eq = self.cfg.enc.encode(&q[hh * dh..hh * dh + dh], &mut qc);
            let mut mx = f64::NEG_INFINITY;
            for t in lo..=pos {
                let slot = self.slot_of(t);
                debug_assert!(self.written[slot]);
                let r = coded::score_r(&qc, self.k_at(slot, kv));
                let s = coded::score_f64(r, eq, self.ek[slot * kvh + kv] as i32)
                    * a.attn_mult as f64;
                sc[t - lo] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut den = 0.0f64;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                den += *s;
            }
            terms.clear();
            for t in lo..=pos {
                let p = sc[t - lo] / den;
                if let Some(m) = coded::pow2_exp(p, self.cfg.pow2_floor) {
                    let slot = self.slot_of(t);
                    terms.push((self.ev[slot * kvh + kv] as i32, m, slot));
                }
            }
            let o = &mut out[hh * dh..hh * dh + dh];
            coded::av_mix(&terms, |slot| self.v_at(slot, kv), dh, o);
            if let Some(sk) = sinks {
                // out *= sigmoid(lse - sink_h): fp32 on the mixed output,
                // declared; the sink is not a V and never enters the mix.
                let lse = (mx + den.ln()) as f32;
                let g = 1.0f32 / (1.0f32 + (-(lse - sk[hh])).exp());
                for v in o.iter_mut() {
                    *v *= g;
                }
            }
        }
        let _ = scratch;
    }
}

impl AttnOp for AttnCoded {
    fn name(&self) -> &'static str {
        if self.windowed { "coded-window" } else { "coded-full" }
    }
    fn conf(&self) -> AttnConf {
        AttnConf {
            qk: AttnPath::OnCodebook,
            av: AttnPath::OnCodebook,
            kv: AttnPath::OnCodebook,
            softmax_fp: true,
            note: self.cfg.note,
        }
    }
    fn cache_new(&self, a: &LmArch, _layer: usize) -> Box<dyn AttnCache> {
        let slots = if self.windowed { a.sliding_window.max(1) as usize } else { a.ctx as usize };
        let (kvh, nch) = (a.kvh as usize, (a.dh / 4) as usize);
        assert!(a.dh % 4 == 0, "head dim must be a multiple of 4 for §8 4-blocks");
        Box::new(CodedCache {
            cfg: self.cfg.clone(),
            slots,
            nch,
            kvh,
            ek: vec![0; slots * kvh],
            ev: vec![0; slots * kvh],
            kc: vec![coded::Chunk::ZERO; slots * kvh * nch],
            vc: vec![coded::Chunk::ZERO; slots * kvh * nch],
            written: vec![false; slots],
        })
    }
}

/* ----------------------------------------------------------- selection */

pub fn pos_select(name: Option<&str>) -> Result<Box<dyn PosOp>, String> {
    match name.unwrap_or("rope") {
        "rope" => Ok(Box::new(Rope)),
        "none" => Ok(Box::new(NoPos)),
        o => Err(format!("unknown position op '{o}'; known: rope, none")),
    }
}

pub fn norm_select(name: Option<&str>) -> Result<Box<dyn NormOp>, String> {
    match name.unwrap_or("rmsnorm") {
        "rmsnorm" => Ok(Box::new(RmsNorm)),
        o => Err(format!("unknown norm op '{o}'; known: rmsnorm")),
    }
}

pub fn attn_select(name: Option<&str>, a: &LmArch, layer: usize) -> Result<Box<dyn AttnOp>, String> {
    // "fp32" / "coded" pick full-or-window per layer from the arch record;
    // the explicit -full / -window names force it.
    let fam = name.unwrap_or("fp32");
    let want = match fam {
        "fp32" | "coded" => {
            format!("{fam}-{}", if a.sliding(layer) { "window" } else { "full" })
        }
        o => o.to_string(),
    };
    match want.as_str() {
        "fp32-full" => Ok(Box::new(AttnFp32Full)),
        "fp32-window" => Ok(Box::new(AttnFp32Window)),
        "coded-full" => Ok(Box::new(AttnCoded { cfg: coded_cfg()?, windowed: false })),
        "coded-window" => Ok(Box::new(AttnCoded { cfg: coded_cfg()?, windowed: true })),
        o => Err(format!(
            "unknown attention op '{o}'; known: fp32, fp32-full, fp32-window, \
             coded, coded-full, coded-window"
        )),
    }
}
