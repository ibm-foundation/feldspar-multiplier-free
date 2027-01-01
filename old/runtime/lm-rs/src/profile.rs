//! Spec v4.5 EXACT inference profile — the PRODUCTION forward
//! (`FC_EXACT=profile`): pinned-width dyadics (i128 mantissa) everywhere, integer
//! multiplies (allowed: bit-exactness is the criterion), coded weights
//! decoded exactly, side tensors as the container's dyads, the pinned
//! procedures from `fcs_coded_attn::profile` (shared with the string fabric
//! for the G10 agreement), codebook rotors for position, base-2 softmax,
//! exact SiLU on the folded pre-activation, coded embedding + head. NO
//! floating point, NO requantization of any activation: bit-reproducible
//! from the token ids. Generating reference: tools/exact/profile_forward.py
//! (must agree bit for bit — `FC_PROFILE_DUMP` writes the same normalized
//! dyadic format for the comparison).
//!
//! Boundary: the harness's `float *logits` gets the nearest f32 of each
//! exact logit (declared, the only float; the exact values are the model).
//! Scope tonight: dense families with an arch.json `profile` block
//! (tools/ptq/make_test_container.py --profile). MoE / sinks refuse.

use crate::exact::XMat;
use crate::ffi::Fs3Sym;
use crate::model::Model;
use crate::{load_dyad, read_manifest, read_stream, sidecar_i32, Manifest};
use fcs_coded_attn::profile::{rotor_apply, Dy, Tables};

/// A coded matrix for the profile datapath: per-row exponent + i16 weights.
/// The stream gives each row an exponent e_r and each chunk an octave o with
/// 4 codeword coordinates; the value of a coordinate is `m · 2^(e_r+o-1)`, so
/// storing `w = m·2^o` (|w| ≤ 640 over every rate class — measured) with the
/// row exponent E_r = e_r−1 is exact and costs 2 bytes per weight instead of
/// the 8 of a globally aligned i64 array (3B model: 7.3 GB, not 29 GB) — and
/// the row loop is a 16-bit load, an integer multiply and an add.
pub struct PMat {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<i16>,
    pub row_e: Vec<i32>,
    /// kernel-layer context for the wide fast path (FC_PROFILE_GEMV)
    pub fc: Option<FcWide>,
}

pub struct PLayer {
    pub q: PMat, pub k: PMat, pub v: PMat, pub o: PMat,
    pub gate: PMat, pub up: PMat, pub down: PMat,
    /// exact dyad biases per matmul (e.g. the producer's centering correction), or empty
    pub qb: Vec<Dy>, pub kb: Vec<Dy>, pub vb: Vec<Dy>, pub ob: Vec<Dy>, pub gb: Vec<Dy>, pub ub: Vec<Dy>, pub db: Vec<Dy>,
    pub ln1: Vec<Dy>, pub ln2: Vec<Dy>,
}

pub struct PState {
    pub tab: Tables,
    pub layers: Vec<PLayer>,
    pub emb: PMat,
    pub head: Option<PMat>,
    pub norm_f: Vec<Dy>,
    pub eps_d: Dy,
    pub emb_m: Dy,
    pub attn_log2: i64,
    pub logits_log2: i64,
    pub gens: Vec<Vec<usize>>,      // [head][chunk] (rotors)
    /// §12 path (c): pinned (c, s) per (position, pair) — exact dyads from the container's rope_cs
    pub rope: Option<(Vec<Dy>, usize)>,   // (flat [pos][pair][c,s], npos)
    pub tokens: Vec<usize>,
    pub kc: Vec<Vec<(Vec<Dy>, Vec<Dy>)>>,
    pub logits: Option<Vec<Dy>>,
}

fn json_get<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let k = format!("\"{key}\"");
    let i = text.find(&k)? + k.len();
    let rest = &text[i..];
    let j = rest.find(':')? + 1;
    Some(rest[j..].trim_start())
}
fn json_int(text: &str, key: &str) -> Option<i64> {
    let v = json_get(text, key)?;
    let end = v.find(|c: char| !(c.is_ascii_digit() || c == '-')).unwrap_or(v.len());
    v[..end].parse().ok()
}
fn dyads(dir: &str, man: &Manifest, name: &str, n: usize) -> Result<Vec<Dy>, String> {
    let e = crate::find(&man.ents, name).ok_or_else(|| format!("profile: missing {name}"))?;
    if e.kind != "dyad" { return Err(format!("profile: {name} kind {} — the profile reads fsc 2 dyads only", e.kind)); }
    let d = load_dyad(dir, &e.rel, n).ok_or_else(|| format!("profile: cannot read {name}"))?;
    Ok(d.m.iter().zip(&d.e).map(|(&m, &ex)| Dy { m: m as i128, e: ex as i32 }.renorm()).collect())
}

fn pmat(dir: &str, man: &Manifest, name: &str, rows: usize, cols: usize, perm: bool) -> Result<PMat, String> {
    let e = crate::find(&man.ents, name).ok_or_else(|| format!("profile: missing coded {name}"))?;
    if e.kind != "coded" { return Err(format!("profile: {name} not coded")); }
    let mut st = read_stream(dir, &e.rel)?;
    let (r, c) = (st.n_rows as usize, st.n_chunks as usize * 4);
    if r != rows || c != cols { unsafe { crate::ffi::fcs_stream_free(&mut st) }; return Err(format!("profile: {name} is {r}x{c}, expected {rows}x{cols}")); }
    let p = if perm { sidecar_i32(dir, man, &format!("{name}.perm"), cols) } else { None };
    let nch = cols / 4;
    let mut w = vec![0i16; rows * cols];
    let mut row_e = vec![0i32; rows];
    for row in 0..rows {
        let e_r = unsafe { *st.e.add(row) } as i32;
        row_e[row] = e_r - 1;
        for ch in 0..nch {
            let sym: Fs3Sym = unsafe { *st.syms.add(row * nch + ch) };
            if sym.zero != 0 { continue; }
            let sy = fcs_coded_attn::Sym { zero: sym.zero, o: sym.o, t: sym.t, u: sym.u, tt: sym.big_t, d: sym.d };
            let v = fcs_coded_attn::value_d(&sy);
            for i in 0..4 {
                let j = 4 * ch + i;
                let col = match &p { Some(pp) => pp[j] as usize, None => j };
                let val = (v[i] as i64) << sym.o;                 // coordinate × 2^octave
                w[row * cols + col] = i16::try_from(val).map_err(|_| format!("profile: {name} weight {val} exceeds i16"))?;
            }
        }
    }
    let fc = if profile_gemv_mode() != 0 {
        let nch = cols / 4;
        let syms: Vec<crate::ffi::Fs3Sym> =
            (0..rows * nch).map(|i| unsafe { *st.syms.add(i) }).collect();
        let mut err = [0u8; 256];
        let k = unsafe { crate::ffi::fc_kernel_select(std::ptr::null(),
                    err.as_mut_ptr() as *mut _, err.len()) };
        if k.is_null() { None } else {
            let kc = unsafe { crate::ffi::fc_kctx_new(k, syms.as_ptr(),
                        rows as u32, nch as u32,
                        err.as_mut_ptr() as *mut _, err.len()) };
            if kc.is_null() { None }
            else { Some(FcWide { kctx: kc, _syms: syms, perm: p.clone() }) }
        }
    } else { None };
    unsafe { crate::ffi::fcs_stream_free(&mut st) };   // main's codec naming
    Ok(PMat { rows, cols, w, row_e, fc })
}

fn xmat(dir: &str, man: &Manifest, name: &str, rows: usize, cols: usize, perm: bool) -> Result<XMat, String> {
    let e = crate::find(&man.ents, name).ok_or_else(|| format!("profile: missing coded {name}"))?;
    if e.kind != "coded" { return Err(format!("profile: {name} not coded")); }
    let mut s = read_stream(dir, &e.rel)?;
    let (r, c) = (s.n_rows as usize, s.n_chunks as usize * 4);
    if r != rows || c != cols { unsafe { crate::ffi::fcs_stream_free(&mut s) }; return Err(format!("profile: {name} is {r}x{c}, expected {rows}x{cols}")); }
    let p = if perm { sidecar_i32(dir, man, &format!("{name}.perm"), cols) } else { None };
    let m = XMat::from_stream(&s, p.as_deref(), rows, cols);
    unsafe { crate::ffi::fcs_stream_free(&mut s) };
    Ok(m)
}

fn bias(dir: &str, man: &Manifest, name: &str, rows: usize) -> Result<Vec<Dy>, String> {
    if crate::find(&man.ents, &format!("{name}.bias")).is_none() { return Ok(Vec::new()); }
    dyads(dir, man, &format!("{name}.bias"), rows)
}

fn xmatb(dir: &str, man: &Manifest, name: &str, rows: usize, cols: usize) -> Result<PMat, String> {
    pmat(dir, man, name, rows, cols, false)      // index-read tables: same store
}

pub fn build(m: &Model, dir: &str) -> Result<PState, String> {
    let a = &m.arch;
    if a.mlp == crate::LM_MLP_MOE || a.has_sinks != 0 {
        return Err("profile: MoE / attention sinks not built yet — dense families only".into());
    }
    let text = std::fs::read_to_string(format!("{dir}/arch.json")).map_err(|_| "profile needs arch.json".to_string())?;
    let pi = text.find("\"profile\"").ok_or("profile: arch.json has no \"profile\" block — not an EXACT-PROFILE checkpoint (make_test_container --profile)")?;
    let ptext = &text[pi..];
    let w = json_int(ptext, "acc_width").unwrap_or(48) as u32;
    let k = json_int(ptext, "exp2_k").unwrap_or(64) as u32;
    let ew = json_int(ptext, "exp2_width").unwrap_or(40) as u32;
    let sw = json_int(ptext, "seed_width").unwrap_or(16) as u32;
    // val_width: the dyadic renorm width P (spec v4.6 §12 five-field
    // vector). Absent field NORMATIVELY declares 62 (banked containers).
    // FC_VAL_WIDTH is a sweep-instrument override — it evaluates a
    // CANDIDATE narrow model sharing this checkpoint's weights, never a
    // serving mode; it prints loudly and results must label it per row.
    let declared_p = json_int(ptext, "val_width").unwrap_or(62) as u32;
    let p = match std::env::var("FC_VAL_WIDTH") {
        Ok(s) => {
            let ov: u32 = s.parse().map_err(|_| format!("FC_VAL_WIDTH not an integer: {s}"))?;
            eprintln!("== SWEEP OVERRIDE: val_width={ov} (checkpoint declares {declared_p}) — \
                       candidate narrow model, NOT the declared checkpoint ==");
            ov
        }
        Err(_) => declared_p,
    };
    fcs_coded_attn::profile::set_val_width(p)?;
    let tab = Tables::with(k, ew, sw, w);
    let man = read_manifest(dir)?;
    let (d, ff, vsz, nl, dh, h, kvh) = (a.d as usize, a.ff as usize, a.v as usize, a.l as usize, a.dh as usize, a.h as usize, a.kvh as usize);
    let emb = xmatb(dir, &man, "embed_tokens", vsz, d)?;
    let head = if crate::find(&man.ents, "lm_head").is_some() { Some(xmatb(dir, &man, "lm_head", vsz, d)?) } else { None };
    let norm_f = dyads(dir, &man, "norm.weight", d)?;
    let mut layers = Vec::new();
    for li in 0..nl {
        let p = format!("layers.{li}");
        layers.push(PLayer {
            q: pmat(dir, &man, &format!("{p}.self_attn.q_proj"), h * dh, d, true)?,
            k: pmat(dir, &man, &format!("{p}.self_attn.k_proj"), kvh * dh, d, true)?,
            v: pmat(dir, &man, &format!("{p}.self_attn.v_proj"), kvh * dh, d, true)?,
            o: pmat(dir, &man, &format!("{p}.self_attn.o_proj"), d, h * dh, true)?,
            gate: pmat(dir, &man, &format!("{p}.mlp.gate_proj"), ff, d, true)?,
            up: pmat(dir, &man, &format!("{p}.mlp.up_proj"), ff, d, true)?,
            down: pmat(dir, &man, &format!("{p}.mlp.down_proj"), d, ff, true)?,
            qb: bias(dir, &man, &format!("{p}.self_attn.q_proj"), h * dh)?,
            kb: bias(dir, &man, &format!("{p}.self_attn.k_proj"), kvh * dh)?,
            vb: bias(dir, &man, &format!("{p}.self_attn.v_proj"), kvh * dh)?,
            ob: bias(dir, &man, &format!("{p}.self_attn.o_proj"), d)?,
            gb: bias(dir, &man, &format!("{p}.mlp.gate_proj"), ff)?,
            ub: bias(dir, &man, &format!("{p}.mlp.up_proj"), ff)?,
            db: bias(dir, &man, &format!("{p}.mlp.down_proj"), d)?,
            ln1: dyads(dir, &man, &format!("{p}.input_layernorm.weight"), d)?,
            ln2: dyads(dir, &man, &format!("{p}.post_attention_layernorm.weight"), d)?,
        });
    }
    let position = json_get(ptext, "position").map(|v| v.trim_start_matches('"').split('"').next().unwrap_or("").to_string()).unwrap_or_default();
    let mut rope = None;
    if position == "rope" {
        let npos = json_int(ptext, "rope_positions").ok_or("profile: rope_positions")? as usize;
        let cs = dyads(dir, &man, "rope_cs", npos * (dh / 2) * 2)?;
        rope = Some((cs, npos));
    } else if position != "rotors" {
        return Err(format!("profile: unknown position treatment {position:?}"));
    }
    // rotor generators: "rotor_generators": [[...],[...]]  (rotors only)
    let gtxt = if position == "rotors" { json_get(ptext, "rotor_generators").ok_or("profile: no rotor_generators")? } else { "[[]]" };
    // walk the bracket structure (whitespace-agnostic): depth 1 = outer list, depth 2 = a row
    let mut gens: Vec<Vec<usize>> = Vec::new();
    let mut depth = 0i32;
    let mut cur: Vec<usize> = Vec::new();
    let mut num = String::new();
    for ch in gtxt.chars() {
        match ch {
            '[' => { depth += 1; if depth == 2 { cur = Vec::new(); } }
            ']' => {
                if !num.is_empty() { cur.push(num.parse().map_err(|_| "profile: bad rotor generator")?); num.clear(); }
                if depth == 2 { gens.push(std::mem::take(&mut cur)); }
                depth -= 1;
                if depth == 0 { break; }
            }
            c if c.is_ascii_digit() => num.push(c),
            _ => { if !num.is_empty() { cur.push(num.parse().map_err(|_| "profile: bad rotor generator")?); num.clear(); } }
        }
    }
    if position == "rotors" && (gens.len() != h || gens.iter().any(|g| g.len() != dh / 4)) { return Err(format!("profile: rotor_generators shape {}x{:?} != {h}x{}", gens.len(), gens.first().map(|g| g.len()), dh / 4)); }
    Ok(PState {
        tab, layers, emb, head, norm_f,
        eps_d: Dy { m: json_int(ptext, "eps_d_m").ok_or("profile: eps_d_m missing")? as i128, e: json_int(ptext, "eps_d_e").ok_or("profile: eps_d_e missing")? as i32 }.renorm(),
        emb_m: Dy::int(json_int(ptext, "embedding_multiplier").unwrap_or(1)),
        attn_log2: json_int(ptext, "attention_scale_log2").unwrap_or(0),
        logits_log2: json_int(ptext, "logits_scale_log2").unwrap_or(0),
        gens, rope,
        tokens: Vec::new(),
        kc: (0..nl).map(|_| Vec::new()).collect(),
        logits: None,
    })
}

/// Kernel-layer context for the wide (4-limb) fast path. The syms copy
/// keeps the C context's borrow alive; the perm is applied to the limb
/// planes (the kernel sees stream column order, exactly like the fp
/// engine's x-side permutation). Sync: fc_gemv_wide is only called from
/// one thread at a time here, and GPU contexts carry their own mutex.
pub struct FcWide {
    kctx: *mut crate::ffi::FcKctx,
    _syms: Vec<crate::ffi::Fs3Sym>,
    perm: Option<Vec<i32>>,
}
unsafe impl Send for FcWide {}
unsafe impl Sync for FcWide {}
impl Drop for FcWide {
    fn drop(&mut self) { unsafe { crate::ffi::fc_kctx_free(self.kctx) } }
}

/// FC_PROFILE_GEMV: unset/"scalar" = the i128 loop (the definition);
/// "fc" = kernel-layer wide path (bit-identical by construction);
/// "verify" = both, asserting equality row by row.
fn profile_gemv_mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("FC_PROFILE_GEMV").as_deref() {
        Ok("fc") => 1,
        Ok("verify") => 2,
        _ => 0,
    })
}

/// Phase timers (FC_PROFILE_PHASES=1): cumulative wall per phase,
/// printed each position so the breakdown is greppable even on kills.
/// ~5k Instant reads per position — noise against seconds-scale steps.
pub mod phases {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static GEMV: AtomicU64 = AtomicU64::new(0);
    pub static NORM: AtomicU64 = AtomicU64::new(0);
    pub static ROTOR: AtomicU64 = AtomicU64::new(0);
    pub static SCORE: AtomicU64 = AtomicU64::new(0);
    pub static SMAX: AtomicU64 = AtomicU64::new(0);
    pub static AV: AtomicU64 = AtomicU64::new(0);
    pub static SILU: AtomicU64 = AtomicU64::new(0);
    pub fn on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("FC_PROFILE_PHASES").is_ok())
    }
    #[inline]
    pub fn add(c: &AtomicU64, t0: std::time::Instant) {
        c.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    pub fn line() -> String {
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64 / 1e9;
        format!(
            "PHASES cum: gemv {:.1}s norm {:.1}s rotor {:.1}s score {:.1}s softmax {:.1}s av {:.1}s silu {:.1}s",
            g(&GEMV), g(&NORM), g(&ROTOR), g(&SCORE), g(&SMAX), g(&AV), g(&SILU))
    }
}

/// Exponent-spread census (FC_GLUE_CENSUS=1): the deciding probe for
/// whether an int-plane SIMD glue dot is worth building. For each score
/// dot it records the bit-span of the aligned q and k mantissas
/// (max(e+bits) - min(e)); plane count for a SIMD dot = ceil(span/15).
/// Small span (1-2 planes) => SIMD is a clean win; large => messy.
pub mod glue_census {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    pub static MAX_SPAN: AtomicU32 = AtomicU32::new(0);
    pub static SUM_SPAN: AtomicU64 = AtomicU64::new(0);
    pub static COUNT: AtomicU64 = AtomicU64::new(0);
    pub fn on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("FC_GLUE_CENSUS").is_ok())
    }
    pub fn record(v: &[super::Dy]) {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for d in v {
            if d.m == 0 { continue; }
            let b = (128 - d.m.unsigned_abs().leading_zeros()) as i32;
            if d.e < lo { lo = d.e; }
            if d.e + b > hi { hi = d.e + b; }
        }
        if lo > hi { return; }
        let span = (hi - lo) as u32;
        MAX_SPAN.fetch_max(span, Ordering::Relaxed);
        SUM_SPAN.fetch_add(span as u64, Ordering::Relaxed);
        COUNT.fetch_add(1, Ordering::Relaxed);
    }
    pub fn report() -> String {
        let c = COUNT.load(Ordering::Relaxed).max(1);
        format!("GLUE-CENSUS: score-dot mantissa span (bits): max {} mean {:.1} over {} dots -> SIMD planes: max {} typical {}",
            MAX_SPAN.load(Ordering::Relaxed),
            SUM_SPAN.load(Ordering::Relaxed) as f64 / c as f64,
            COUNT.load(Ordering::Relaxed),
            (MAX_SPAN.load(Ordering::Relaxed) + 14) / 15,
            ((SUM_SPAN.load(Ordering::Relaxed) / c) as u32 + 14) / 15)
    }
}

thread_local! {
    /// Reusable product-term buffer for the attention glue. Killing the
    /// per-dot heap allocation (dot_dy previously collected a fresh Vec
    /// every call — ~800k allocs/token across heads x positions x layers).
    /// Thread-local so it works unchanged in the head-parallel path,
    /// each worker its own buffer. Exactness untouched: same terms, same
    /// sum_round_once.
    static GLUE_TERMS: std::cell::RefCell<Vec<(i128, i32)>> =
        std::cell::RefCell::new(Vec::with_capacity(1024));
    /// i64 sibling for the narrow-width fast path.
    static GLUE_TERMS64: std::cell::RefCell<Vec<(i64, i32)>> =
        std::cell::RefCell::new(Vec::with_capacity(1024));
}

/// Rounded dot in the declared reduction order: sequential fold by
/// default; balanced tree under FC_TREE_REDUCE=1 (v4.8 candidate —
/// order is semantic because every add renorms).
fn dot_dy(a: &[Dy], b: &[Dy]) -> Dy {
    if fcs_coded_attn::profile::glue_int() {
        if glue_census::on() { glue_census::record(a); glue_census::record(b); }
        // variant B: raw exact products, one rounding, thread-local buffer.
        // Narrow-width fast path: i64 products+accumulation (products are
        // <=30 bits at width 15), exactness-identical to the i128 path.
        if fcs_coded_attn::profile::narrow_glue_i64() {
            return GLUE_TERMS64.with(|tl| {
                let mut terms = tl.borrow_mut();
                terms.clear();
                terms.extend(a.iter().zip(b)
                    .map(|(x, y)| ((x.m as i64) * (y.m as i64), x.e + y.e)));
                fcs_coded_attn::profile::sum_round_once_i64(&terms)
            });
        }
        return GLUE_TERMS.with(|tl| {
            let mut terms = tl.borrow_mut();
            terms.clear();
            terms.extend(a.iter().zip(b).map(|(x, y)| (x.m * y.m, x.e + y.e)));
            fcs_coded_attn::profile::sum_round_once(&terms)
        });
    }
    if fcs_coded_attn::profile::tree_reduce() {
        let mut buf: Vec<Dy> = a.iter().zip(b).map(|(x, y)| x.mul(y)).collect();
        fcs_coded_attn::profile::tree_sum(&mut buf)
    } else {
        a.iter().zip(b).fold(Dy::zero(), |acc, (x, y)| acc.add(&x.mul(y)))
    }
}

/// Softmax-weighted value sum for one head, in the declared order.
fn av_sum(w: &[Dy], kc: &[(Vec<Dy>, Vec<Dy>)], kvi: usize, dh: usize,
          pos: usize, out: &mut [Dy]) {
    if fcs_coded_attn::profile::glue_int() {
        if fcs_coded_attn::profile::narrow_glue_i64() {
            GLUE_TERMS64.with(|tl| {
                let mut terms = tl.borrow_mut();
                for i in 0..dh {
                    terms.clear();
                    for t in 0..=pos {
                        let v = &kc[t].1[kvi * dh + i];
                        terms.push(((w[t].m as i64) * (v.m as i64), w[t].e + v.e));
                    }
                    out[i] = fcs_coded_attn::profile::sum_round_once_i64(&terms);
                }
            });
        } else {
            GLUE_TERMS.with(|tl| {
                let mut terms = tl.borrow_mut();
                for i in 0..dh {
                    terms.clear();
                    for t in 0..=pos {
                        let v = &kc[t].1[kvi * dh + i];
                        terms.push((w[t].m * v.m, w[t].e + v.e));
                    }
                    out[i] = fcs_coded_attn::profile::sum_round_once(&terms);
                }
            });
        }
    } else if fcs_coded_attn::profile::tree_reduce() {
        let mut buf: Vec<Dy> = Vec::with_capacity(pos + 1);
        for i in 0..dh {
            buf.clear();
            for t in 0..=pos {
                buf.push(w[t].mul(&kc[t].1[kvi * dh + i]));
            }
            out[i] = fcs_coded_attn::profile::tree_sum(&mut buf);
        }
    } else {
        for t in 0..=pos {
            let vh = &kc[t].1[kvi * dh..(kvi + 1) * dh];
            for i in 0..dh { out[i] = out[i].add(&w[t].mul(&vh[i])); }
        }
    }
}

fn gemv_i(w: &PMat, x: &[Dy]) -> Vec<Dy> { gemv_ib(w, x, &[]) }

/// y_r = Σ_j w_rj 2^e x_j (+ b_r) at PINNED WIDTH: activations are ≤ PREC-bit
/// mantissas aligned to one exponent, weights small exact integers, so every
/// product is ≤ PREC+~10 bits and a whole row accumulates EXACTLY in i128 (row
/// length adds ≤ 12 bits). The result is emitted at PREC bits — the pinned
/// width, part of the operation's definition. No bignum, no allocation.
fn gemv_ib(w: &PMat, x: &[Dy], b: &[Dy]) -> Vec<Dy> {
    if !phases::on() { return gemv_ib_u(w, x, b); }
    let t0 = std::time::Instant::now();
    let r = gemv_ib_u(w, x, b);
    phases::add(&phases::GEMV, t0);
    r
}

fn gemv_ib_u(w: &PMat, x: &[Dy], b: &[Dy]) -> Vec<Dy> {
    // align to the largest exponent minus GUARD: aligned mantissas stay
    // ≤ PREC+GUARD bits, so a whole row (≤ 12 bits of length, ≤ 8-bit weights)
    // accumulates EXACTLY inside i128. Terms below that are outside the pinned
    // width by definition — the same rule the reference uses.
    const GUARD: i32 = 32;
    // The limb recombination (a3 << 93) is i128-safe ONLY because
    // |xm| < 2^(PREC+GUARD) keeps the top limb tiny (|l3| <= ~3, so
    // |a3| stays ~2^23, and the recombined sum tops out near 2^116).
    // Pin the constants together: if PREC or GUARD ever grows past
    // this, the wide path must move to 5 limbs, not silently overflow.
    const _WIDE_LIMB_SAFETY: () =
        assert!(fcs_coded_attn::profile::PREC_MAX as i32 + 32 <= 95);
    let hi = x.iter().filter(|d| d.m != 0).map(|d| d.e).max().unwrap_or(0);
    let e0 = hi - GUARD;
    let xm: Vec<i128> = x.iter().map(|d| {
        let sh = d.e - e0;
        if sh >= 0 { if sh < 127 { d.m << sh } else { 0 } }
        else { let s = (-sh) as u32; if s >= 127 { if d.m < 0 { -1 } else { 0 } } else { d.m >> s } }
    }).collect();
    let row = |r: usize| -> Dy {
        let mut acc: i128 = 0;
        for (j, &wij) in w.w[r * w.cols..(r + 1) * w.cols].iter().enumerate() {
            if wij != 0 { acc += xm[j] * wij as i128; }
        }
        let y = Dy::raw(acc, e0 + w.row_e[r]).renorm();
        if b.is_empty() { y } else { y.add(&b[r]) }
    };
    let mode = profile_gemv_mode();
    if mode != 0 {
        if let Some(ctx) = &w.fc {
            let wide16 = {
                static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *V.get_or_init(|| std::env::var("FC_WIDE16").map(|s| s == "1").unwrap_or(false))
            };
            if wide16 {
                // 15-bit balanced limb planes feeding the kernel layer's
                // int16 SIMD wide path. Same integers as the scalar loop:
                // Σ_p limb_p·2^15p == xm exactly (balanced split), per-
                // plane dots exact in int64 (products < 2^23, rows
                // < 2^25 elements), recombination exact in i128 (top
                // shift 15·(np−1) ≤ 90, |acc_p| < 2^48 → < 2^123).
                let n = w.cols;
                let np = ((fcs_coded_attn::profile::val_width() as usize + 34) + 14) / 15;
                let mut planes = vec![0i16; np * n];
                for j in 0..n {
                    let src = match &ctx.perm { Some(p) => p[j] as usize, None => j };
                    let mut t = xm[src];
                    for p in 0..np - 1 {
                        let l = ((t + (1i128 << 14)) & ((1i128 << 15) - 1))
                                - (1i128 << 14);
                        planes[p * n + j] = l as i16;
                        t = (t - l) >> 15;
                    }
                    debug_assert!(t >= -(1i128 << 14) && t < (1i128 << 14),
                        "wide16 top limb overflow: raise np");
                    planes[(np - 1) * n + j] = t as i16;
                }
                let mut acc16 = vec![0i64; np * w.rows];
                let mut out: Vec<Dy> = vec![Dy::zero(); w.rows];
                struct Sh16(*mut i64, *mut Dy);
                unsafe impl Sync for Sh16 {}
                impl Sh16 {
                    #[inline] fn acc(&self) -> *mut i64 { self.0 }
                    #[inline] fn out(&self) -> *mut Dy { self.1 }
                }
                let sh = Sh16(acc16.as_mut_ptr(), out.as_mut_ptr());
                let rows = w.rows;
                let row_e = &w.row_e;
                let work = |_ti: usize, r0: u32, r1: u32| {
                    let rc = unsafe {
                        crate::ffi::fc_gemv_wide16_rows(
                            ctx.kctx, planes.as_ptr(), np as u32,
                            sh.acc(), r0, r1)
                    };
                    assert!(rc == 0,
                        "FC_WIDE16=1 but the selected kernel has no int16 \
                         wide path — refuse, never silently fall back");
                    let (r0, r1) = (r0 as usize, r1 as usize);
                    unsafe {
                        for r in r0..r1 {
                            let mut acc: i128 = 0;
                            for p in 0..np {
                                acc += (*sh.acc().add(p * rows + r) as i128)
                                       << (15 * p);
                            }
                            let y = Dy::raw(acc, e0 + row_e[r]).renorm();
                            *sh.out().add(r) = if b.is_empty() { y }
                                               else { y.add(&b[r]) };
                        }
                    }
                };
                if !profile_pool().lock().unwrap()
                    .run_custom(rows as u32, &work)
                {
                    let nt = threads().min(rows).max(1);
                    let chunk = (rows + nt - 1) / nt;
                    std::thread::scope(|sc| {
                        for ti in 0..nt {
                            let r0 = ti * chunk;
                            if r0 >= rows { break; }
                            let r1 = (r0 + chunk).min(rows);
                            let work = &work;
                            sc.spawn(move || work(ti, r0 as u32, r1 as u32));
                        }
                    });
                }
                drop(sh);
                let _ = &acc16;
                if mode == 2 {
                    for r in 0..w.rows {
                        let want = row(r);
                        assert!(out[r].m == want.m && out[r].e == want.e,
                            "profile wide16 mismatch row {r}: fc ({},{}) scalar ({},{})",
                            out[r].m, out[r].e, want.m, want.e);
                    }
                }
                return out;
            }
            // Split each aligned mantissa into 4 balanced base-2^31 limbs
            // (|limb| <= 2^30; xm is <= ~95 bits so limb 3 is tiny), with
            // the column permutation applied plane-side. The per-plane
            // int64 sums are exact (kernel-layer T8), and the i128
            // recombination below is the same integer as the scalar loop
            // term by term — bit-identical by construction.
            let n = w.cols;
            let mut planes = vec![0i32; 4 * n];
            for j in 0..n {
                let src = match &ctx.perm { Some(p) => p[j] as usize, None => j };
                let mut t = xm[src];
                for k in 0..3 {
                    let l = ((t + (1i128 << 30)) & ((1i128 << 31) - 1))
                            - (1i128 << 30);
                    planes[k * n + j] = l as i32;
                    t = (t - l) >> 31;
                }
                debug_assert!(t >= -(1i128 << 30) && t < (1i128 << 30));
                planes[3 * n + j] = t as i32;
            }
            // Threaded over disjoint row ranges — the same scheme (and
            // the same bit-identity argument) as the scalar path: each
            // row is computed by exactly one thread with exactly the
            // same arithmetic. acc4 is plane-major over ALL rows; each
            // thread writes only its rows in each plane, so the shared
            // buffer has one writer per index.
            struct Shared(*mut i64, *mut Dy);
            unsafe impl Sync for Shared {}
            // Field access through methods on purpose: 2021 precise
            // closure capture would otherwise capture the raw-pointer
            // FIELDS individually, bypassing the Sync assertion above
            // (job 1100139's compile failure).
            impl Shared {
                #[inline] fn acc(&self) -> *mut i64 { self.0 }
                #[inline] fn out(&self) -> *mut Dy { self.1 }
            }
            let mut acc4 = vec![0i64; 4 * w.rows];
            let mut out: Vec<Dy> = vec![Dy::zero(); w.rows];
            let sh = Shared(acc4.as_mut_ptr(), out.as_mut_ptr());
            let rows = w.rows;
            let row_e = &w.row_e;
            // Ranged work item shared by the resident pool and the
            // no-pool fallback: kernel call + recombination for r0..r1.
            let work = |_ti: usize, r0: u32, r1: u32| {
                let (r0, r1) = (r0 as usize, r1 as usize);
                unsafe {
                    crate::ffi::fc_gemv_wide_rows(
                        ctx.kctx, planes.as_ptr(), sh.acc(),
                        r0 as u32, r1 as u32);
                    for r in r0..r1 {
                        let a = |p: usize|
                            *sh.acc().add(p * rows + r) as i128;
                        let acc = a(0) + (a(1) << 31)
                                + (a(2) << 62) + (a(3) << 93);
                        let y = Dy::raw(acc, e0 + row_e[r]).renorm();
                        *sh.out().add(r) = if b.is_empty() { y }
                                           else { y.add(&b[r]) };
                    }
                }
            };
            if !profile_pool().lock().unwrap()
                .run_custom(rows as u32, &work)
            {
                let nt = threads().min(rows).max(1);
                let chunk = (rows + nt - 1) / nt;
                std::thread::scope(|sc| {
                    for ti in 0..nt {
                        let r0 = ti * chunk;
                        if r0 >= rows { break; }
                        let r1 = (r0 + chunk).min(rows);
                        let work = &work;
                        sc.spawn(move || work(ti, r0 as u32, r1 as u32));
                    }
                });
            }
            drop(sh);
            let _ = &acc4;
            if mode == 2 {
                for r in 0..w.rows {
                    let want = row(r);
                    assert!(out[r].m == want.m && out[r].e == want.e,
                        "profile fc-gemv mismatch row {r}: fc ({},{}) scalar ({},{})",
                        out[r].m, out[r].e, want.m, want.e);
                }
            }
            return out;
        }
    }
    // rows are independent: split them across threads (FC_THREADS, default = the
    // machine's parallelism); each row is computed by exactly one thread with
    // exactly the same arithmetic, so the result is bit-identical to 1 thread.
    // Row execution goes through the RESIDENT pool (2026-08-23): the old
    // per-call std::thread::scope spawned ~4.5k threads per scored token.
    let nt = threads().min(w.rows).max(1);
    if nt <= 1 || w.rows < 64 {
        return (0..w.rows).map(row).collect();
    }
    let mut out: Vec<Dy> = vec![Dy::zero(); w.rows];
    struct OutPtr(*mut Dy);
    unsafe impl Sync for OutPtr {}
    impl OutPtr {
        // Method, not field, so the closure captures the whole struct
        // (2021 precise capture would bypass the Sync assertion).
        #[inline] fn get(&self) -> *mut Dy { self.0 }
    }
    let op = OutPtr(out.as_mut_ptr());
    let work = |_ti: usize, r0: u32, r1: u32| {
        for r in r0 as usize..r1 as usize {
            // SAFETY: disjoint row ranges, one writer per index.
            unsafe { *op.get().add(r) = row(r); }
        }
    };
    if !profile_pool().lock().unwrap().run_custom(w.rows as u32, &work) {
        let chunk = (w.rows + nt - 1) / nt;
        std::thread::scope(|sc| {
            for ti in 0..nt {
                let r0 = ti * chunk;
                if r0 >= w.rows { break; }
                let r1 = (r0 + chunk).min(w.rows);
                let work = &work;
                sc.spawn(move || work(ti, r0 as u32, r1 as u32));
            }
        });
    }
    out
}

/// The profile paths' resident worker pool (scalar and wide row
/// splitting). Built once at first use, replacing per-call scoped
/// spawning. No scratch: profile jobs carry their own buffers.
fn profile_pool() -> &'static std::sync::Mutex<crate::pool::Pool> {
    static P: std::sync::OnceLock<std::sync::Mutex<crate::pool::Pool>> =
        std::sync::OnceLock::new();
    P.get_or_init(|| {
        // want_threads (capped 16), NOT raw available_parallelism: on the
        // cluster nodes the latter reports the HOST's 96 cores while the
        // job cgroup has ~7 slots — a 96-thread pool oversubscribed every
        // GEMV 14x AND made run_custom decline every 40-row attention
        // job (rows < threads), silently sequentializing the very phase
        // it was built to parallelize (job 1135199, found by the pool's
        // own init banner). Measured before assumed, per the usual rule.
        let n = crate::pool::want_threads();
        eprintln!("lm-rs: profile pool {n} threads (row-split, resident)");
        std::sync::Mutex::new(crate::pool::Pool::new(n, 0))
    })
}

fn threads() -> usize {
    // Same policy as the pool (want_threads, capped 16): raw
    // available_parallelism reports host cores, not cgroup slots.
    crate::pool::want_threads()
}

/// FC_POOL_BENCH: isolate the pure per-dispatch fork-join barrier cost of
/// the SAME resident pool the decode path uses — no model, no kernel, no
/// phase timers. Dispatches N no-op run_custom jobs at a few row counts
/// (40 = attention heads, 4096 = a weight-GEMV row count) and prints
/// ns/dispatch. The decision this informs: decode issues ~360 dispatches/
/// token; if barrier_cost x 360 is a large slice of the ~139 ms/token
/// wall, fusing dispatches / a lock-free barrier is the lever; if small,
/// the non-scaling bucket is compute/bandwidth, not the barrier.
pub fn pool_bench() {
    let n: u64 = std::env::var("FC_POOL_BENCH")
        .ok().and_then(|s| s.parse().ok()).filter(|&v| v > 0).unwrap_or(100_000);
    let thr = crate::pool::want_threads();
    eprintln!("POOL-BENCH: {n} no-op dispatches/config, pool {thr} threads (same pool as decode)");
    // Warm the pool (spawn/park the workers) with one dispatch.
    let noop = |_ti: usize, _r0: u32, _r1: u32| {};
    let _ = profile_pool().lock().unwrap().run_custom(40, &noop);
    for &rows in &[40u32, 4096u32] {
        let t0 = std::time::Instant::now();
        let mut declined = 0u64;
        {
            let mut p = profile_pool().lock().unwrap();
            for _ in 0..n {
                if !p.run_custom(rows, &noop) { declined += 1; }
            }
        }
        let el = t0.elapsed();
        let per = el.as_nanos() as f64 / n as f64;
        eprintln!(
            "POOL-BENCH rows={rows}: {n} dispatches in {:.3}s = {per:.0} ns/dispatch \
             ({} declined); at 360 dispatches/token that is {:.2} ms/token barrier",
            el.as_secs_f64(), declined, per * 360.0 / 1e6
        );
    }
    eprintln!("POOL-BENCH-DONE");
}
fn gemv_b(w: &PMat, x: &[Dy]) -> Vec<Dy> { gemv_ib(w, x, &[]) }

fn rmsnorm(st: &PState, x: &[Dy], g: &[Dy]) -> Vec<Dy> {
    let t0 = phases::on().then(std::time::Instant::now);
    let v = if fcs_coded_attn::profile::glue_int() {
        let terms: Vec<(i128, i32)> = x.iter()
            .map(|xi| (xi.m * xi.m, xi.e + xi.e)).collect();
        fcs_coded_attn::profile::sum_round_once(&terms)
    } else if fcs_coded_attn::profile::tree_reduce() {
        let mut buf: Vec<Dy> = x.iter().map(|xi| xi.mul(xi)).collect();
        fcs_coded_attn::profile::tree_sum(&mut buf)
    } else {
        x.iter().fold(Dy::zero(), |a, xi| a.add(&xi.mul(xi)))
    };
    let alpha = st.tab.rsqrt(&v.add(&st.eps_d));
    let r: Vec<Dy> = x.iter().zip(g).map(|(xi, gi)| xi.mul(&alpha).mul(gi)).collect();
    if let Some(t0) = t0 { phases::add(&phases::NORM, t0); }
    r
}

fn rotors(st: &PState, x: &[Dy], nheads: usize, dh: usize, pos: usize) -> Vec<Dy> {
    let t0 = phases::on().then(std::time::Instant::now);
    let r = rotors_u(st, x, nheads, dh, pos);
    if let Some(t0) = t0 { phases::add(&phases::ROTOR, t0); }
    r
}

fn rotors_u(st: &PState, x: &[Dy], nheads: usize, dh: usize, pos: usize) -> Vec<Dy> {
    if let Some((cs, npos)) = &st.rope {
        // §12 path (c): pinned (c,s), rotate-half pairs, exact products
        assert!(pos < *npos, "profile: position {pos} beyond the rope table ({npos})");
        let half = dh / 2;
        let mut out: Vec<Dy> = x.to_vec();
        for hh in 0..nheads {
            for i in 0..half {
                let c = &cs[(pos * half + i) * 2];
                let s = &cs[(pos * half + i) * 2 + 1];
                let (a, b) = (&x[hh * dh + i], &x[hh * dh + half + i]);
                out[hh * dh + i] = a.mul(c).sub(&b.mul(s));
                out[hh * dh + half + i] = b.mul(c).add(&a.mul(s));
            }
        }
        return out;
    }
    let mut out = Vec::with_capacity(x.len());
    for hh in 0..nheads {
        for c in 0..dh / 4 {
            let b = hh * dh + 4 * c;
            let r = rotor_apply(st.gens[hh][c], pos, &[x[b].clone(), x[b + 1].clone(), x[b + 2].clone(), x[b + 3].clone()]);
            out.extend(r);
        }
    }
    out
}

fn step(m: &Model, st: &mut PState, pos: usize) -> Vec<Dy> {
    let a = &m.arch;
    let (d, h, kvh, dh, l_n) = (a.d as usize, a.h as usize, a.kvh as usize, a.dh as usize, a.l as usize);
    let grp = h / kvh;
    let tok = st.tokens[pos];
    let er = st.emb.row_e[tok];
    let mut hres: Vec<Dy> = st.emb.w[tok * d..(tok + 1) * d].iter().map(|&w| Dy { m: w as i128, e: er }.renorm().mul(&st.emb_m)).collect();
    for li in 0..l_n {
        let lay = &st.layers[li];
        let xn = rmsnorm(st, &hres, &lay.ln1);
        let q_pre = gemv_ib(&lay.q, &xn, &lay.qb);
        if std::env::var("FC_PROFILE_TRACE").is_ok() {
            let (a, ae) = xn[0].to_hex(); let (b, be) = q_pre[0].to_hex();
            eprintln!("TRACE pos {pos} layer {li}: tok {tok} xn0 {}·2^{ae} qpre0 {}·2^{be} gen00 {} pow {}", &a[..a.len().min(16)], &b[..b.len().min(16)], st.gens[0][0], fcs_coded_attn::profile::unit_power(st.gens[0][0], pos));
        }
        let q = rotors(st, &q_pre, h, dh, pos);
        let k = rotors(st, &gemv_ib(&lay.k, &xn, &lay.kb), kvh, dh, pos);
        let v = gemv_ib(&lay.v, &xn, &lay.vb);
        if st.kc[li].len() <= pos { st.kc[li].resize(pos + 1, (Vec::new(), Vec::new())); }
        st.kc[li][pos] = (k, v);
        // Attention glue, parallel ACROSS HEADS (2026-08-25): heads share
        // no sums, so head-splitting is pure scheduling — bit-identical
        // to the sequential loop by construction (each head's chain is
        // the same code on the same values in the same order). At ctx
        // 512 this block is ~52M sequential dyadic ops/position when
        // serial — the measured dominant phase. FC_ATTN_PAR=0 restores
        // the sequential loop (also the phase-attribution baseline).
        let mut att: Vec<Dy> = vec![Dy::zero(); h * dh];
        {
            let kc = &st.kc[li];
            let tab = &st.tab;
            let alog = st.attn_log2;
            let qr = &q;
            let head_body = |hh: usize, out: &mut [Dy]| {
                let kvi = hh / grp;
                let qh = &qr[hh * dh..(hh + 1) * dh];
                let mut scores = Vec::with_capacity(pos + 1);
                for t in 0..=pos {
                    let kh = &kc[t].0[kvi * dh..(kvi + 1) * dh];
                    scores.push(dot_dy(qh, kh).shl(alog));
                }
                let w = tab.softmax2(&scores);
                av_sum(&w, kc, kvi, dh, pos, out);
            };
            let attn_par = {
                static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *V.get_or_init(|| std::env::var("FC_ATTN_PAR").map(|s| s != "0").unwrap_or(true))
            };
            let tblk = if phases::on() { Some(std::time::Instant::now()) } else { None };
            struct AttPtr(*mut Dy);
            unsafe impl Sync for AttPtr {}
            impl AttPtr { #[inline] fn get(&self) -> *mut Dy { self.0 } }
            let ap = AttPtr(att.as_mut_ptr());
            let work = |_ti: usize, h0: u32, h1: u32| {
                for hh in h0 as usize..h1 as usize {
                    // SAFETY: disjoint per-head output slices, one writer each.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(ap.get().add(hh * dh), dh)
                    };
                    head_body(hh, out);
                }
            };
            let pooled = attn_par
                && profile_pool().lock().unwrap().run_custom(h as u32, &work);
            if !pooled {
                if phases::on() {
                    // sequential attribution path: per-phase timers
                    for hh in 0..h {
                        let kvi = hh / grp;
                        let qh = &qr[hh * dh..(hh + 1) * dh];
                        let t0 = std::time::Instant::now();
                        let mut scores = Vec::with_capacity(pos + 1);
                        for t in 0..=pos {
                            let kh = &kc[t].0[kvi * dh..(kvi + 1) * dh];
                            scores.push(dot_dy(qh, kh).shl(alog));
                        }
                        phases::add(&phases::SCORE, t0);
                        let t0 = std::time::Instant::now();
                        let w = tab.softmax2(&scores);
                        phases::add(&phases::SMAX, t0);
                        let t0 = std::time::Instant::now();
                        let out = &mut att[hh * dh..(hh + 1) * dh];
                        av_sum(&w, kc, kvi, dh, pos, out);
                        phases::add(&phases::AV, t0);
                    }
                } else {
                    for hh in 0..h {
                        head_body(hh, &mut att[hh * dh..(hh + 1) * dh]);
                    }
                }
            } else if let Some(t0) = tblk {
                // parallel mode: whole-block wall lands in AV (aggregate)
                phases::add(&phases::AV, t0);
            }
        }
        let ao = gemv_ib(&lay.o, &att, &lay.ob);
        hres = hres.iter().zip(&ao).map(|(a_, b_)| a_.add(b_)).collect();
        if std::env::var("FC_PROFILE_TRACE").is_ok() {
            let (hx, e) = hres[0].to_hex(); let (qx, qe) = q[0].to_hex(); let (kx, ke) = st.kc[li][pos].0[0].to_hex(); let (ax, ae) = att[0].to_hex();
            eprintln!("TRACE pos {pos} layer {li}: q0 {}·2^{qe} k0 {}·2^{ke} att0 {}·2^{ae} h0 {}·2^{e}", &qx[..qx.len().min(16)], &kx[..kx.len().min(16)], &ax[..ax.len().min(16)], &hx[..hx.len().min(16)]);
        }
        let xn2 = rmsnorm(st, &hres, &lay.ln2);
        let g = gemv_ib(&lay.gate, &xn2, &lay.gb);
        let u = gemv_ib(&lay.up, &xn2, &lay.ub);
        // Elementwise nonlinearity, parallel across dims: silu2 is a
        // recip+exp2 Newton chain per element (~273k calls/token at 3B)
        // — the phase the timers never saw. Bit-identical: elementwise,
        // no reduction order involved.
        let t0 = phases::on().then(std::time::Instant::now);
        let mut mm: Vec<Dy> = vec![Dy::zero(); g.len()];
        {
            let tab = &st.tab;
            let gr = &g;
            let ur = &u;
            struct MmPtr(*mut Dy);
            unsafe impl Sync for MmPtr {}
            impl MmPtr { #[inline] fn get(&self) -> *mut Dy { self.0 } }
            let mp = MmPtr(mm.as_mut_ptr());
            let work = |_ti: usize, i0: u32, i1: u32| {
                for i in i0 as usize..i1 as usize {
                    // SAFETY: disjoint per-index writes, one writer each.
                    unsafe { *mp.get().add(i) = tab.silu2(&gr[i]).mul(&ur[i]); }
                }
            };
            if !profile_pool().lock().unwrap().run_custom(g.len() as u32, &work) {
                for i in 0..g.len() { mm[i] = st.tab.silu2(&g[i]).mul(&u[i]); }
            }
        }
        if let Some(t0) = t0 { phases::add(&phases::SILU, t0); }
        let dn = gemv_ib(&lay.down, &mm, &lay.db);
        hres = hres.iter().zip(&dn).map(|(a_, b_)| a_.add(b_)).collect();
    }
    let xf = rmsnorm(st, &hres, &st.norm_f);
    let hm = st.head.as_ref().unwrap_or(&st.emb);
    gemv_b(hm, &xf).into_iter().map(|x| x.shl(-st.logits_log2)).collect()
}

/// Batched exact GEMV via the AMX tile path: B sequences share the
/// weight; each activation aligned to its own e0 and split into np int16
/// planes; the B*np planes stacked as the kernel's token dimension
/// (M = B*np). Kernel does the per-plane weight×activation limb math
/// (bit-exact); we recombine np planes per sequence with 2^15p shifts +
/// per-sequence e0. `None` if the kernel has no batch path.
fn gemv_batch_amx(w: &PMat, xs: &[Vec<Dy>], b: &[Dy]) -> Option<Vec<Vec<Dy>>> {
    let ctx = w.fc.as_ref()?;
    let nb = xs.len();
    let n = w.cols;
    let np = ((fcs_coded_attn::profile::val_width() as usize + 34) + 14) / 15;
    // per-sequence alignment exponent e0_b
    let mut e0s = vec![0i32; nb];
    // token-major planes: token (bi*np + p), element j
    let mut xb = vec![0i32; nb * np * n];
    for (bi, x) in xs.iter().enumerate() {
        const GUARD: i32 = 32;
        let hi = x.iter().filter(|d| d.m != 0).map(|d| d.e).max().unwrap_or(0);
        let e0 = hi - GUARD;
        e0s[bi] = e0;
        for j in 0..n {
            let src = match &ctx.perm { Some(pp) => pp[j] as usize, None => j };
            let d = x[src];
            let sh = d.e - e0;
            let mut t: i128 = if sh >= 0 { if sh < 127 { d.m << sh } else { 0 } }
                else { let z = (-sh) as u32; if z >= 127 { if d.m < 0 { -1 } else { 0 } } else { d.m >> z } };
            for pp in 0..np - 1 {
                let l = ((t + (1i128 << 14)) & ((1i128 << 15) - 1)) - (1i128 << 14);
                xb[((bi * np + pp) * n) + j] = l as i32;
                t = (t - l) >> 15;
            }
            xb[((bi * np + (np - 1)) * n) + j] = t as i32;
        }
    }
    let ntok = (nb * np) as u32;
    let mut acc = vec![0i64; nb * np * w.rows];
    let rc = unsafe {
        crate::ffi::fc_gemv_batch_rows(ctx.kctx, xb.as_ptr(), ntok,
                                       acc.as_mut_ptr(), 0, w.rows as u32)
    };
    if rc != 0 { return None; }
    let mut out = Vec::with_capacity(nb);
    for bi in 0..nb {
        let mut yb = vec![Dy::zero(); w.rows];
        for r in 0..w.rows {
            let mut v: i128 = 0;
            for pp in 0..np {
                v += (acc[((bi * np + pp) * w.rows) + r] as i128) << (15 * pp);
            }
            let y = Dy::raw(v, e0s[bi] + w.row_e[r]).renorm();
            yb[r] = if b.is_empty() { y } else { y.add(&b[r]) };
        }
        out.push(yb);
    }
    Some(out)
}

/// Batched GEMV over N sequences: the AMX batch path (M = N·np, where
/// AMX wins at prefill's large N) when available, else per-token wide16
/// — bit-identical either way (gemv_batch_amx == per-token gemv_ib_u,
/// proven). The exact-line prefill's weight-matmul primitive.
fn gemv_batch(w: &PMat, xs: &[Vec<Dy>], b: &[Dy]) -> Vec<Vec<Dy>> {
    if xs.len() >= 2 {
        if let Some(out) = gemv_batch_amx(w, xs, b) { return out; }
    }
    xs.iter().map(|x| gemv_ib_u(w, x, b)).collect()
}

/// EXACT-LINE PREFILL (role: exact-line prefill owner, David 2026-09-06):
/// process the whole prompt in a batched layer-major pass. The weight
/// matmuls (Q/K/V/O/gate/up/down/head) batch over the N prompt tokens
/// through gemv_batch (AMX at large N); attention is exact per-token and
/// causal (token i attends t<=i — the AMX attention arm is a separate,
/// unstarted pickup); rmsnorm/rotors/silu are per-token. Bit-identical
/// to running forward() token-by-token over the same prompt (the parity
/// gate). Returns per-token logits. Rebuilds st.tokens/st.kc for the
/// prompt (like a fresh forward from position 0).
pub fn prefill(m: &Model, st: &mut PState, tokens: &[usize]) -> Vec<Vec<Dy>> {
    let a = &m.arch;
    let (d, h, kvh, dh, l_n) = (a.d as usize, a.h as usize, a.kvh as usize, a.dh as usize, a.l as usize);
    let grp = h / kvh;
    let n = tokens.len();
    let mut hres: Vec<Vec<Dy>> = tokens.iter().map(|&tok| {
        let er = st.emb.row_e[tok];
        st.emb.w[tok * d..(tok + 1) * d].iter()
            .map(|&w| Dy { m: w as i128, e: er }.renorm().mul(&st.emb_m)).collect()
    }).collect();
    st.tokens = tokens.to_vec();
    for c in st.kc.iter_mut() { c.clear(); c.resize(n, (Vec::new(), Vec::new())); }
    for li in 0..l_n {
        // --- attention block: batched Q/K/V, per-token rotors+cache, exact causal attn ---
        let (q_pre, k_raw, v_all) = {
            let lay = &st.layers[li];
            let xn: Vec<Vec<Dy>> = hres.iter().map(|hr| rmsnorm(st, hr, &lay.ln1)).collect();
            (gemv_batch(&lay.q, &xn, &lay.qb),
             gemv_batch(&lay.k, &xn, &lay.kb),
             gemv_batch(&lay.v, &xn, &lay.vb))
        };
        let mut qs: Vec<Vec<Dy>> = Vec::with_capacity(n);
        for i in 0..n {
            qs.push(rotors(st, &q_pre[i], h, dh, i));
            let k = rotors(st, &k_raw[i], kvh, dh, i);
            st.kc[li][i] = (k, v_all[i].clone());
        }
        let mut att: Vec<Vec<Dy>> = vec![vec![Dy::zero(); h * dh]; n];
        {
            let kc = &st.kc[li];
            let tab = &st.tab;
            let alog = st.attn_log2;
            for i in 0..n {
                let out_i = &mut att[i];
                for hh in 0..h {
                    let kvi = hh / grp;
                    let qh = &qs[i][hh * dh..(hh + 1) * dh];
                    let mut scores = Vec::with_capacity(i + 1);
                    for t in 0..=i {
                        let kh = &kc[t].0[kvi * dh..(kvi + 1) * dh];
                        scores.push(dot_dy(qh, kh).shl(alog));
                    }
                    let w = tab.softmax2(&scores);
                    av_sum(&w, kc, kvi, dh, i, &mut out_i[hh * dh..(hh + 1) * dh]);
                }
            }
        }
        let ao = { let lay = &st.layers[li]; gemv_batch(&lay.o, &att, &lay.ob) };
        for i in 0..n { hres[i] = hres[i].iter().zip(&ao[i]).map(|(x, y)| x.add(y)).collect(); }
        // --- MLP block: batched gate/up/down, per-token silu ---
        let (g, u) = {
            let lay = &st.layers[li];
            let xn2: Vec<Vec<Dy>> = hres.iter().map(|hr| rmsnorm(st, hr, &lay.ln2)).collect();
            (gemv_batch(&lay.gate, &xn2, &lay.gb), gemv_batch(&lay.up, &xn2, &lay.ub))
        };
        let mm: Vec<Vec<Dy>> = (0..n).map(|i|
            g[i].iter().zip(&u[i]).map(|(gi, ui)| st.tab.silu2(gi).mul(ui)).collect()
        ).collect();
        let dn = { let lay = &st.layers[li]; gemv_batch(&lay.down, &mm, &lay.db) };
        for i in 0..n { hres[i] = hres[i].iter().zip(&dn[i]).map(|(x, y)| x.add(y)).collect(); }
    }
    let xf: Vec<Vec<Dy>> = hres.iter().map(|hr| rmsnorm(st, hr, &st.norm_f)).collect();
    let hm = st.head.as_ref().unwrap_or(&st.emb);
    let logits = gemv_batch(hm, &xf, &[]);
    logits.into_iter()
        .map(|l| l.into_iter().map(|x| x.shl(-st.logits_log2)).collect())
        .collect()
}

/// Prefill parity gate (the referee for the exact-line prefill role):
/// prefill(prompt) must produce logits bit-identical to running the
/// per-token forward over the same prompt — same exact math, only the
/// GEMV batching differs. Returns (ok, first_mismatch_token) so a
/// failure localizes. Rebuilds st between the two runs.
pub fn prefill_parity(m: &Model, st: &mut PState, tokens: &[usize]) -> (bool, isize) {
    let n = tokens.len();
    // per-token reference (fresh state)
    st.tokens.clear();
    for c in st.kc.iter_mut() { c.clear(); }
    let mut refl: Vec<Vec<Dy>> = Vec::with_capacity(n);
    for i in 0..n { refl.push(forward(m, st, tokens[i], i)); }
    // Capture the reference KV cache BEFORE prefill overwrites it. The
    // written kc is an OUTPUT, not scratch: decode replays FROM it, so a
    // KV cell that is wrong but logit-invisible (e.g. a softmax weight
    // that floors to zero) would pass a logits-only gate and then poison
    // decode. So the gate must sweep the written KV too (Wry's review,
    // 2026-09-14; the C-core referee lm_prefill_bench already does this).
    let refkc: Vec<Vec<(Vec<Dy>, Vec<Dy>)>> = st.kc.clone();
    // batched prefill (rebuilds kc/tokens itself)
    let pf = prefill(m, st, tokens);
    // (a) all-position logits parity
    for i in 0..n {
        if pf[i].len() != refl[i].len() { return (false, i as isize); }
        for j in 0..pf[i].len() {
            if pf[i][j].norm() != refl[i][j].norm() { return (false, i as isize); }
        }
    }
    // (b) written-KV parity: every k and v Dy exact, across layers x positions
    if st.kc.len() != refkc.len() { return (false, -2); }
    for li in 0..refkc.len() {
        if st.kc[li].len() != refkc[li].len() { return (false, -2); }
        for p in 0..refkc[li].len() {
            let (rk, rv) = &refkc[li][p];
            let (pk, pv) = &st.kc[li][p];
            if pk.len() != rk.len() || pv.len() != rv.len() { return (false, p as isize); }
            for j in 0..rk.len() { if pk[j].norm() != rk[j].norm() { return (false, p as isize); } }
            for j in 0..rv.len() { if pv[j].norm() != rv[j].norm() { return (false, p as isize); } }
        }
    }
    (true, -1)
}

/// exact logits for (token, pos); replays from the first uncached position
pub fn forward(m: &Model, st: &mut PState, token: usize, pos: usize) -> Vec<Dy> {
    if st.tokens.len() != pos { st.tokens.truncate(pos); for c in st.kc.iter_mut() { c.truncate(pos); } }
    st.tokens.push(token);
    let start = st.kc[0].len().min(pos);
    let mut lg = Vec::new();
    let progress = std::env::var("FC_PROFILE_PROGRESS").is_ok();
    for pp in start..=pos {
        let t0 = std::time::Instant::now();
        lg = step(m, st, pp);
        if progress {
            let mx = lg.iter().map(|d| d.bits()).max().unwrap_or(0);
            eprintln!("profile: pos {pp} done in {:.2}s (max logit mantissa {mx} bits)", t0.elapsed().as_secs_f64());
        }
        if phases::on() {
            eprintln!("profile: pos {pp} {:.2}s | {}", t0.elapsed().as_secs_f64(), phases::line());
        }
    }
    st.logits = Some(lg.clone());
    lg
}

/// nearest f32 of an exact dyadic (the declared harness boundary)
pub fn to_f32(d: &Dy) -> f32 { d.approx() as f32 }
