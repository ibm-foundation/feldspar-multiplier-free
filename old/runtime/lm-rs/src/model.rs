//! Container loading, the forward pass, and the run modes.
//!
//! This is the file that replaces lm_model.c — the one where every memory
//! bug of the session lived. Two of them are now unrepresentable rather
//! than merely fixed:
//!
//!   * the KV cache is owned by the attention variant (`Box<dyn
//!     AttnCache>`), so it cannot outlive or alias anything else;
//!   * `MlpOp::apply` takes `out` and its scratch as separate `&mut`
//!     slices, so the MoE accumulator CANNOT be the same buffer as the
//!     per-expert output. In C that was `out[j] += gate * out[j]`, silent
//!     under every kernel, and only the independent reference caught it.
//!
//! And the arch record's `layer_sliding` is owned here as a `Vec<u8>`
//! rather than aliased from the caller's struct — the C use-after-free.

use std::os::raw::c_char;

use crate::ffi::*;
use crate::ops::*;
use crate::pool::Pool;

pub struct CMat {
    pub stream: Fs3Stream,
    pub kctx: *mut FcKctx,
    pub perm: Option<Vec<i32>>,
    pub bias: Option<Vec<f32>>,
    pub rscale: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Drop for CMat {
    fn drop(&mut self) {
        unsafe {
            if !self.kctx.is_null() {
                fc_kctx_free(self.kctx);
            }
            fcs_stream_free(&mut self.stream);
        }
    }
}

#[derive(Default)]
pub struct Ffn {
    pub gate: Option<CMat>,
    pub up: Option<CMat>,
    pub down: Option<CMat>,
}

pub struct Layer {
    pub ln1: Vec<f32>,
    pub ln2: Vec<f32>,
    pub q: CMat,
    pub k: CMat,
    pub v: CMat,
    pub o: CMat,
    pub sinks: Option<Vec<f32>>,
    pub mlp: Ffn,
    pub router: Option<Vec<f32>>,
    pub experts: Vec<Ffn>,
    pub shared: Ffn,
    pub attn: Box<dyn AttnOp>,
    pub cache: Box<dyn AttnCache>,
}

/// Everything the coded GEMV needs, passed explicitly so no operator has
/// to borrow the whole model (which is what forced the C aliasing).
pub struct GemvCtx {
    pub agrid: i32,
    pub xq: Vec<i32>,
    pub acc: Vec<i64>,
    pub clips: i64,
    /// None => single-threaded. Row splitting is bit-identical either
    /// way (kernel test T4), so this is purely a speed decision.
    pub pool: Option<Pool>,
    /// Below this many rows the fork-join barrier costs more than the
    /// rows it saves, so small GEMVs stay on the calling thread.
    pub par_min_rows: u32,
}

impl GemvCtx {
    /// Per-vector power-of-two grid quantisation. DECLARED (spec §10).
    fn grid_quant(&mut self, x: &[f32], n: usize) -> Option<f32> {
        let mut amax = 0.0f32;
        for v in &x[..n] {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            return None;
        }
        let cap = self.agrid as f32;
        let e = (amax / cap).log2().ceil() as i32;
        let inv = (2.0f32).powi(-e);
        for i in 0..n {
            let q = (x[i] * inv).round_ties_even() as i64;
            let c = self.agrid as i64;
            let q = if q > c {
                self.clips += 1;
                c
            } else if q < -c {
                self.clips += 1;
                -c
            } else {
                q
            };
            self.xq[i] = q as i32;
        }
        Some((2.0f32).powi(e))
    }

    pub fn gemv(&mut self, cm: &CMat, x: &[f32], out: &mut [f32]) {
        let n = cm.cols;
        let xs = match self.grid_quant(x, n) {
            Some(s) => s,
            None => {
                for r in 0..cm.rows {
                    out[r] = cm.bias.as_ref().map_or(0.0, |b| b[r]);
                }
                return;
            }
        };
        // Read the activation THROUGH the column permutation so the coded
        // frame is honoured exactly; the kernel sees a plain vector.
        let src: *const i32 = if let Some(p) = &cm.perm {
            for j in 0..n {
                self.xq[n + j] = self.xq[p[j] as usize];
            }
            unsafe { self.xq.as_ptr().add(n) }
        } else {
            self.xq.as_ptr()
        };
        let rows = cm.rows as u32;
        let ran = match self.pool.as_mut() {
            Some(p) if rows >= self.par_min_rows => {
                let xs: &[i32] = unsafe { std::slice::from_raw_parts(src, n) };
                p.gemv(cm.kctx, xs, &mut self.acc, rows)
            }
            _ => false,
        };
        if !ran {
            unsafe { fc_gemv(cm.kctx, src, self.acc.as_mut_ptr()) };
        }
        for r in 0..cm.rows {
            let v = self.acc[r] as f32 * cm.rscale[r] * xs;
            out[r] = match &cm.bias {
                Some(b) => v + b[r],
                None => v,
            };
        }
    }
}

/// Scratch for the MLP families. Separate from `out` by construction.
pub struct MlpScratch {
    pub g: Vec<f32>,
    pub u: Vec<f32>,
    pub ff: Vec<f32>,
    pub expert_out: Vec<f32>,
    pub rlogits: Vec<f32>,
}

pub trait MlpOp {
    fn name(&self) -> &'static str;
    fn apply(
        &self,
        gc: &mut GemvCtx,
        s: &mut MlpScratch,
        a: &LmArch,
        l: &Layer,
        x: &[f32],
        out: &mut [f32],
    );
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn ffn_apply(
    gc: &mut GemvCtx,
    s: &mut MlpScratch,
    f: &Ffn,
    x: &[f32],
    ffdim: usize,
    out: &mut [f32],
) {
    let (gate, up, down) = match (&f.gate, &f.up, &f.down) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return,
    };
    gc.gemv(gate, x, &mut s.g);
    gc.gemv(up, x, &mut s.u);
    for i in 0..ffdim {
        s.ff[i] = silu(s.g[i]) * s.u[i];
    }
    let ff = std::mem::take(&mut s.ff);
    gc.gemv(down, &ff, out);
    s.ff = ff;
}

pub struct MlpDense;
impl MlpOp for MlpDense {
    fn name(&self) -> &'static str {
        "dense"
    }
    fn apply(
        &self,
        gc: &mut GemvCtx,
        s: &mut MlpScratch,
        a: &LmArch,
        l: &Layer,
        x: &[f32],
        out: &mut [f32],
    ) {
        ffn_apply(gc, s, &l.mlp, x, a.ff as usize, out);
    }
}

pub struct MlpMoe;
impl MlpOp for MlpMoe {
    fn name(&self) -> &'static str {
        "moe"
    }
    fn apply(
        &self,
        gc: &mut GemvCtx,
        s: &mut MlpScratch,
        a: &LmArch,
        l: &Layer,
        x: &[f32],
        out: &mut [f32],
    ) {
        let (d, e_n, k) = (a.d as usize, a.n_experts as usize, a.top_k as usize);
        let router = match &l.router {
            Some(r) => r,
            None => return,
        };
        for e in 0..e_n {
            let w = &router[e * d..e * d + d];
            s.rlogits[e] = (0..d).map(|i| w[i] * x[i]).sum();
        }
        // top-k FIRST, then softmax over the selected logits only — the
        // MuPMoe order. Softmaxing over all experts and truncating
        // gives different weights.
        let mut idx: Vec<usize> = (0..e_n).collect();
        idx.sort_by(|p, q| s.rlogits[*q].partial_cmp(&s.rlogits[*p]).unwrap());
        idx.truncate(k);
        let mx = idx.iter().fold(f32::NEG_INFINITY, |m, i| m.max(s.rlogits[*i]));
        let mut gates: Vec<f32> = idx.iter().map(|i| (s.rlogits[*i] - mx).exp()).collect();
        let den: f32 = gates.iter().sum();
        for g in gates.iter_mut() {
            *g /= den;
        }

        out[..d].fill(0.0);
        for (gi, e) in gates.iter().zip(idx.iter()) {
            // `expert_out` is a distinct buffer from `out`, and the type
            // system will not let it be otherwise. This is the C bug that
            // made every expert rescale the running sum.
            let mut eo = std::mem::take(&mut s.expert_out);
            ffn_apply(gc, s, &l.experts[*e], x, a.ff as usize, &mut eo);
            for j in 0..d {
                out[j] += gi * eo[j];
            }
            s.expert_out = eo;
        }
        if a.shared_ff > 0 && l.shared.gate.is_some() {
            let mut eo = std::mem::take(&mut s.expert_out);
            ffn_apply(gc, s, &l.shared, x, a.shared_ff as usize, &mut eo);
            for j in 0..d {
                out[j] += eo[j];
            }
            s.expert_out = eo;
        }
    }
}

pub fn mlp_select(name: Option<&str>, a: &LmArch) -> Result<Box<dyn MlpOp>, String> {
    let want = name.unwrap_or(if a.mlp == LM_MLP_MOE { "moe" } else { "dense" });
    match want {
        "dense" => Ok(Box::new(MlpDense)),
        "moe" => Ok(Box::new(MlpMoe)),
        o => Err(format!("unknown mlp op '{o}'; known: dense, moe")),
    }
}

/* ---------------------------------------------------------------- model */

pub struct Model {
    pub arch: LmArch,
    /// Owns the buffer `arch.layer_sliding` points at. The C version
    /// aliased the caller's, which every engine freed straight after
    /// lm_open — a use-after-free reachable only on the sliding-window family, and
    /// it presented as a nondeterministic kernel-parity failure.
    pub(crate) _slide: Vec<u8>,
    pub kernel: *const FcKernel,
    /// Ternary tensor-class profile (spec v4.7 sec 6.1): the kernel bound
    /// to the container's T1/T2 tensors, null if it has none; and how
    /// many. The engine's conformance record names both datapaths.
    pub kernel_trit: *const FcKernel,
    pub n_ternary: i32,
    pub kernel_bytes: usize,

    pub emb: Vec<f32>,
    pub head: Option<Vec<f32>>, // None => tied to emb
    pub norm_f: Vec<f32>,
    pub layers: Vec<Layer>,

    pub pos_op: Box<dyn PosOp>,
    pub norm_op: Box<dyn NormOp>,
    pub mlp_op: Box<dyn MlpOp>,

    pub gc: GemvCtx,
    pub ms: MlpScratch,
    pub h: Vec<f32>,
    pub xn: Vec<f32>,
    pub qv: Vec<f32>,
    pub kv: Vec<f32>,
    pub vv: Vec<f32>,
    pub att: Vec<f32>,
    pub sc: Vec<f32>,
    pub mlp_out: Vec<f32>,
    pub logits: Vec<f32>,

    pub tok: *mut LmTok,
    /// The merged attention declaration's note, C-string, owned here so
    /// lm_attn_declaration can hand out a pointer valid until lm_close.
    pub attn_note: std::ffi::CString,
    /// FC_EXACT=1: the exact core (src/exact.rs) — every value a certified
    /// dyadic interval; the fp path below is not run at all.
    pub exact: Option<crate::exact::ExactState>,
    /// FC_EXACT=profile: the spec v4.5 exact profile core (src/profile.rs)
    pub profile: Option<crate::profile::PState>,
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe {
            if !self.tok.is_null() {
                lm_tok_free(self.tok);
            }
        }
    }
}

impl Model {
    pub fn head_matrix(&self) -> &[f32] {
        self.head.as_deref().unwrap_or(&self.emb)
    }

    pub fn reset(&mut self) {
        for l in self.layers.iter_mut() {
            l.cache.reset();
        }
        if let Some(x) = self.exact.as_mut() {
            x.reset();
        }
    }

    pub fn forward(&mut self, token: usize, pos: usize, want_logits: bool) {
        if self.profile.is_some() {
            let mut st = self.profile.take().unwrap();
            let lg = crate::profile::forward(self, &mut st, token, pos);
            for (i, d) in lg.iter().enumerate() { self.logits[i] = crate::profile::to_f32(d); }
            if let Ok(path) = std::env::var("FC_PROFILE_DUMP") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                    for (i, d) in lg.iter().enumerate() {
                        let (hx, e) = d.to_hex();
                        let _ = writeln!(f, "{pos}\t{i}\t{hx}\t{e}");
                    }
                }
            }
            self.profile = Some(st);
            let _ = want_logits;
            return;
        }
        if self.exact.is_some() {
            // The exact core owns the whole forward; the fp path is not run.
            let mut st = self.exact.take().unwrap();
            let r = crate::exact::forward(self, &mut st, token, pos);
            match r {
                Ok(lg) => {
                    // harness boundary: certified midpoint -> f32 (declared)
                    crate::exact::to_f32_mid(&lg, &mut self.logits);
                    // exact-vs-exact channel: the certified intervals as
                    // exact decimals (floor lo, ceil hi), no float anywhere
                    if let Ok(path) = std::env::var("FC_EXACT_DUMP") {
                        use std::io::Write;
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                            for i in 0..lg.len() {
                                let _ = writeln!(f, "{pos}\t{i}\t{}\t{}",
                                    crate::exact::dyadic_decimal(&lg.lo[i], lg.e, 40, false),
                                    crate::exact::dyadic_decimal(&lg.hi[i], lg.e, 40, true));
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("lm-rs exact: {e}");
                    std::process::abort();
                }
            }
            self.exact = Some(st);
            let _ = want_logits;
            return;
        }
        let a = &self.arch;
        let (d, dh, h, kvh) = (
            a.d as usize,
            a.dh as usize,
            a.h as usize,
            a.kvh as usize,
        );
        for i in 0..d {
            self.h[i] = self.emb[token * d + i] * a.emb_mult;
        }

        for li in 0..self.layers.len() {
            // Split the borrow: the layer is read, the scratch is written.
            let (layers, gc, ms) = (&mut self.layers, &mut self.gc, &mut self.ms);
            let l = &mut layers[li];

            self.norm_op.apply(&self.arch, &self.h, &l.ln1, &mut self.xn[..d]);
            gc.gemv(&l.q, &self.xn, &mut self.qv);
            gc.gemv(&l.k, &self.xn, &mut self.kv);
            gc.gemv(&l.v, &self.xn, &mut self.vv);
            self.pos_op.apply(&self.arch, &mut self.qv, h, pos);
            self.pos_op.apply(&self.arch, &mut self.kv, kvh, pos);
            l.cache.store(&self.arch, pos, &self.kv, &self.vv);
            l.cache.apply(
                &self.arch,
                pos,
                &self.qv,
                l.sinks.as_deref(),
                &mut self.sc,
                &mut self.att,
            );
            gc.gemv(&l.o, &self.att, &mut self.xn);
            for i in 0..d {
                self.h[i] += self.arch.res_mult * self.xn[i];
            }

            self.norm_op.apply(&self.arch, &self.h, &l.ln2, &mut self.xn[..d]);
            let xn = std::mem::take(&mut self.xn);
            self.mlp_op
                .apply(gc, ms, &self.arch, l, &xn, &mut self.mlp_out);
            self.xn = xn;
            for i in 0..d {
                self.h[i] += self.arch.res_mult * self.mlp_out[i];
            }
        }
        let _ = (dh, kvh);
        if !want_logits {
            return;
        }
        let nf = std::mem::take(&mut self.norm_f);
        self.norm_op.apply(&self.arch, &self.h, &nf, &mut self.xn[..d]);
        self.norm_f = nf;
        let inv = 1.0f32 / self.arch.logit_scale;
        let head = self.head.as_deref().unwrap_or(&self.emb);
        for t in 0..self.arch.v as usize {
            let w = &head[t * d..t * d + d];
            let mut s = 0.0f32;
            for i in 0..d {
                s += w[i] * self.xn[i];
            }
            self.logits[t] = s * inv;
        }
    }
}

/// Describe the selected operators, for the load banner and the record.
pub fn describe_ops(m: &Model) -> String {
    let attn: Vec<&str> = m.layers.iter().map(|l| l.attn.name()).collect();
    let mut uniq: Vec<&str> = attn.clone();
    uniq.sort_unstable();
    uniq.dedup();
    if m.exact.is_some() {
        return "core=EXACT (certified dyadic intervals; fp operators NOT run)".to_string();
    }
    if m.profile.is_some() {
        return "core=EXACT-PROFILE (spec v4.5: exact dyadics, pinned procedures, rotors, base-2 softmax; no fp, no requant)".to_string();
    }
    format!(
        "pos={} norm={} mlp={} attn={}",
        m.pos_op.name(),
        m.norm_op.name(),
        m.mlp_op.name(),
        uniq.join("+")
    )
}

pub fn err_to_c(e: &str, dst: *mut c_char, cap: usize) {
    write_cstr(dst, cap, e);
}
