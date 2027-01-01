//! C ABI for the Rust transformer core.
//!
//! Exports exactly the surface of runtime/lm/lm.h that lm_model.c
//! provided, so mup.c and llama.c link against this instead with no
//! source change. That is what makes this a PARALLEL implementation
//! rather than a fork: same engines, same harness, and the same three
//! verification suites (kernel parity, independent numpy reference,
//! tokenizer goldens) judge both.
//!
//! Still C, on purpose: the codec reader, the coded-GEMV kernels, the
//! architecture-record parser, and the tokenizer. See ffi.rs.

mod exact;
mod profile;
mod ffi;
mod model;
mod ops;
mod pool;

use std::os::raw::{c_char, c_int, c_long, c_void};

use ffi::*;
use model::*;
use ops::*;

type EmitFn = Option<unsafe extern "C" fn(*const c_char, *mut c_void)>;

fn emit(e: EmitFn, ud: *mut c_void, s: &str) {
    if let Some(f) = e {
        let c = std::ffi::CString::new(s).unwrap_or_default();
        unsafe { f(c.as_ptr(), ud) };
    }
}

fn eprint_str(s: &str) {
    eprintln!("{s}");
}

fn env_str(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.is_empty())
}

/* ------------------------------------------------------------ manifest */

pub(crate) struct Entry {
    pub(crate) kind: String,
    pub(crate) name: String,
    pub(crate) rel: String,
    pub(crate) d0: i64,
    pub(crate) d1: i64,
}

/// The parsed manifest: entries plus the container format it declared.
/// `fsc 2` (2026-08-17: kinds coded/dyad/i32/attn/prov — NO floating
/// point in artifacts) is the format; `fs3c 1` (fp32 sidecars) is LEGACY,
/// accepted read-only and reported. Any other header is refused.
pub(crate) struct Manifest {
    pub(crate) ents: Vec<Entry>,
    pub(crate) legacy: bool,
}

pub(crate) fn read_manifest(dir: &str) -> Result<Manifest, String> {
    let txt = std::fs::read_to_string(format!("{dir}/manifest.tsv"))
        .map_err(|_| format!("no manifest at {dir}/manifest.tsv"))?;
    let mut out = Vec::new();
    let mut have_prov = false;
    let mut lines = txt.lines();
    let head = lines.next().unwrap_or("");
    let legacy = match head.split('\t').collect::<Vec<_>>().as_slice() {
        ["fsc", "2"] => false,
        ["fs3c", "1"] => {
            eprint_str(
                "lm-rs: LEGACY container (fs3c 1, fp32 sidecars) — read-only support; \
                 new artifacts are fsc 2 with no fp32",
            );
            true
        }
        _ => {
            return Err(format!(
                "unknown container header {head:?} (want fsc\t2; fs3c\t1 is the legacy read-only format)"
            ))
        }
    };
    for line in lines {
        let f: Vec<&str> = line.split('\t').collect();
        // audit item 33: `prov\t<sha256 of provenance.tsv>` — a loader
        // reports it or says UNATTRIBUTED, never nothing.
        if f.len() >= 2 && f[0] == "prov" {
            have_prov = true;
            eprint_str(&format!("lm-rs: container provenance.tsv sha256 {}", f[1]));
            continue;
        }
        if f.len() < 4 || f[0] == "attn" {
            continue;
        }
        let known = matches!(f[0], "coded" | "dyad" | "i32") || (legacy && f[0] == "fp32");
        if !known {
            return Err(format!(
                "manifest kind {:?} is not allowed in this container ({}); allowed: coded dyad i32{}",
                f[0], if legacy { "fs3c 1 legacy" } else { "fsc 2" }, if legacy { " fp32" } else { "" }
            ));
        }
        out.push(Entry {
            kind: f[0].into(),
            name: f[1].into(),
            rel: f[2].into(),
            d0: f[3].parse().unwrap_or(0),
            d1: f.get(4).and_then(|s| s.parse().ok()).unwrap_or(0),
        });
    }
    if !have_prov {
        eprint_str(
            "lm-rs: container carries no provenance record — UNATTRIBUTED \
             (synthetic fixture or pre-2026-08-17 producer)",
        );
    }
    Ok(Manifest { ents: out, legacy })
}

pub(crate) fn find<'a>(ents: &'a [Entry], name: &str) -> Option<&'a Entry> {
    ents.iter().find(|e| e.name == name)
}

pub(crate) fn entry_len(e: &Entry) -> usize {
    (e.d0 as usize) * if e.d1 != 0 { e.d1 as usize } else { 1 }
}

fn load_f32(dir: &str, rel: &str, n: usize) -> Option<Vec<f32>> {
    let raw = std::fs::read(format!("{dir}/{rel}")).ok()?;
    if raw.len() < n * 4 {
        return None;
    }
    let mut v = vec![0.0f32; n];
    for i in 0..n {
        v[i] = f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
    }
    Some(v)
}

/// Kind `dyad`: N little-endian int32 mantissas then N int8 exponents;
/// element = m * 2^e. The exact dyadic each f32 already was.
pub(crate) struct Dyad {
    pub(crate) m: Vec<i32>,
    pub(crate) e: Vec<i8>,
}

pub(crate) fn load_dyad(dir: &str, rel: &str, n: usize) -> Option<Dyad> {
    let raw = std::fs::read(format!("{dir}/{rel}")).ok()?;
    if raw.len() < n * 5 {
        eprint_str(&format!("lm-rs: {rel}: short dyad read ({} of {} bytes)", raw.len(), n * 5));
        return None;
    }
    let mut m = vec![0i32; n];
    let mut e = vec![0i8; n];
    for i in 0..n {
        m[i] = i32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
        e[i] = raw[4 * n + i] as i8;
    }
    Some(Dyad { m, e })
}

/// A dyad as f32: EXACT whenever the value is f32-representable — every
/// dyad a producer wrote from an f32 is — so the fp core computes on the
/// same numbers it read from the fp32 sidecar. Rounds (RNE, via f64) only
/// if a mantissa exceeds 24 bits; that is reported, never silent.
fn dyad_to_f32(d: &Dyad, rel: &str) -> Vec<f32> {
    let mut inexact = false;
    let out: Vec<f32> = d
        .m
        .iter()
        .zip(d.e.iter())
        .map(|(&m, &e)| {
            if m.abs() > (1 << 24) {
                inexact = true;
            }
            ((m as f64) * (2.0f64).powi(e as i32)) as f32
        })
        .collect();
    if inexact {
        eprint_str(&format!(
            "lm-rs: {rel}: dyad mantissa beyond 24 bits — the fp core's f32 read of it is ROUNDED (declared)"
        ));
    }
    out
}

pub(crate) fn load_i32(dir: &str, rel: &str, n: usize) -> Option<Vec<i32>> {
    let raw = std::fs::read(format!("{dir}/{rel}")).ok()?;
    if raw.len() < n * 4 {
        return None;
    }
    Some((0..n).map(|i| i32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])).collect())
}

/// A side tensor as f32: kind `dyad` (exact), or — LEGACY fs3c 1 only —
/// kind `fp32`. Never a coded tensor (see `table`).
fn sidecar(dir: &str, man: &Manifest, name: &str, expect: usize) -> Option<Vec<f32>> {
    let e = find(&man.ents, name)?;
    let n = entry_len(e);
    if expect != 0 && n != expect {
        eprint_str(&format!("lm-rs: {name}: {n} elements, expected {expect}"));
        return None;
    }
    match e.kind.as_str() {
        "dyad" => load_dyad(dir, &e.rel, n).map(|d| dyad_to_f32(&d, &e.rel)),
        "fp32" if man.legacy => load_f32(dir, &e.rel, n),
        _ => None,
    }
}

/// Integer bookkeeping (column permutations): kind `i32`, or a LEGACY
/// fp32 array of integers, cast. The length is checked, not trusted.
pub(crate) fn sidecar_i32(dir: &str, man: &Manifest, name: &str, expect: usize) -> Option<Vec<i32>> {
    let e = find(&man.ents, name)?;
    let n = entry_len(e);
    if n != expect {
        eprint_str(&format!("lm-rs: {name}: {n} elements, expected {expect}"));
        return None;
    }
    match e.kind.as_str() {
        "i32" => load_i32(dir, &e.rel, n),
        "fp32" if man.legacy => load_f32(dir, &e.rel, n).map(|p| p.iter().map(|v| *v as i32).collect()),
        _ => None,
    }
}

pub(crate) fn read_stream(dir: &str, rel: &str) -> Result<Fs3Stream, String> {
    let buf = std::fs::read(format!("{dir}/{rel}")).map_err(|_| format!("cannot read {rel}"))?;
    let mut s = Fs3Stream::default();
    let mut err = [0i8; 256];
    let rc = unsafe {
        fcs_read_stream(
            buf.as_ptr(),
            buf.len(),
            &mut s,
            err.as_mut_ptr() as *mut c_char,
            err.len(),
        )
    };
    if rc != 0 {
        return Err(unsafe { cstr(err.as_ptr() as *const c_char) });
    }
    Ok(s)
}

/// Ternary tensor-class profile (spec v4.7 sec 6.1) load state: the trit
/// kernel is selected ONCE per model, on the first ternary tensor
/// (FC_KERNEL_TRIT or auto-within-the-code; a Hurwitz name is refused by
/// the registry, never substituted), exactly as in the C core.
pub(crate) struct TritSel {
    pub k: *const FcKernel,
    pub n: i32,
}

/// One trit of a packed run: five per byte, byte = sum (t_i + 1) 3^i.
#[inline]
fn trit_at(run: *const u8, i: usize) -> i32 {
    const POW3: [u32; 5] = [1, 3, 9, 27, 81];
    let b = unsafe { *run.add(i / 5) } as u32;
    (b / POW3[i % 5] % 3) as i32 - 1
}

/// Row r's packed run in plane k of a ternary stream, or None (absent =
/// the row's depth <= k). Mirrors fcs_trit_row (fcs_read.h).
fn trit_row(s: &Fs3Stream, r: usize, k: usize) -> Option<*const u8> {
    if s.ternary == 0 || k >= s.trit_dmax as usize {
        return None;
    }
    let ord = unsafe { *s.trit_ord[k].add(r) };
    if ord == FC_TRIT_ABSENT {
        return None;
    }
    Some(unsafe { s.trit_plane[k].add(ord as usize * s.trit_row_bytes as usize) })
}

/// The doubled integer value 2*t1 + t2 of weight j in row r (t2 = 0 on a
/// depth-1 row). With the shared rscale = 2^(e-1) epilogue this is the
/// exact weight, same convention as the Hurwitz fc_decode_w path.
fn trit_value2(s: &Fs3Stream, p1: *const u8, p2: Option<*const u8>, j: usize) -> i32 {
    let _ = s;
    2 * trit_at(p1, j) + p2.map_or(0, |p| trit_at(p, j))
}

#[allow(clippy::too_many_arguments)]
fn load_cmat(
    dir: &str,
    man: &Manifest,
    name: &str,
    rows: usize,
    cols: usize,
    kernel: *const FcKernel,
    trit: &mut TritSel,
    bytes: &mut usize,
) -> Result<CMat, String> {
    let e = find(&man.ents, name).ok_or_else(|| format!("missing coded tensor {name}"))?;
    if e.kind != "coded" {
        return Err(format!("{name} is not a coded tensor"));
    }
    let stream = read_stream(dir, &e.rel)?;
    let (r, c) = (stream.n_rows as usize, stream.n_chunks as usize * 4);
    if r != rows || c != cols {
        return Err(format!(
            "{name} is {r}x{c}, the arch record says {rows}x{cols}"
        ));
    }
    let perm = sidecar_i32(dir, man, &format!("{name}.perm"), cols);
    let bias = sidecar(dir, man, &format!("{name}.bias"), rows);
    let mut rscale = vec![0.0f32; r];
    for i in 0..r {
        let e_i = unsafe { *stream.e.add(i) };
        rscale[i] = 0.5f32 * (2.0f32).powi(e_i as i32);
    }
    let mut err = [0i8; 256];
    let kctx = if stream.ternary != 0 {
        // Ternary tensor-class profile (spec v4.7 sec 6.1): bound to the
        // FC_CODE_TRIT kernel, selected once per model; the trit matrix
        // borrows the stream's planes (the kctx copies the descriptor,
        // the stream owns the bytes — CMat keeps the stream alive).
        if trit.k.is_null() {
            trit.k = unsafe {
                fc_kernel_select_code(
                    FC_CODE_TRIT,
                    std::ptr::null(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            if trit.k.is_null() {
                return Err(format!("{name}: {}", unsafe {
                    cstr(err.as_ptr() as *const c_char)
                }));
            }
        }
        let mut tm = FcTritMat::default();
        if unsafe { fc_trit_mat_from_stream(&stream, &mut tm) } != 0 {
            return Err(format!("{name}: not a ternary stream (reader/kernel disagree)"));
        }
        trit.n += 1;
        unsafe {
            fc_kctx_new_trit(trit.k, &tm, err.as_mut_ptr() as *mut c_char, err.len())
        }
    } else {
        unsafe {
            fc_kctx_new(
                kernel,
                stream.syms,
                stream.n_rows,
                stream.n_chunks,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        }
    };
    if kctx.is_null() {
        return Err(format!("{name}: {}", unsafe {
            cstr(err.as_ptr() as *const c_char)
        }));
    }
    *bytes += unsafe { fc_kctx_bytes(kctx) };
    // CUMULATIVE budget. The per-matrix guard in the kernel layer cannot
    // see this: on an 8B model no single matrix is alarming (o_proj is
    // ~32 MiB) but the ~200 of them together are ~16 GiB, allocated at
    // load, because `auto` picks the dequant family for speed. Only the
    // engine knows the total, so the total is checked here.
    let cap_mb: usize = std::env::var("FC_MAX_PRECOMPUTE_MB")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    if cap_mb > 0 && *bytes > cap_mb * 1024 * 1024 {
        return Err(format!(
            "decoded-weight cache for kernel '{}' has reached {:.1} GiB \
loading {name}, over the {cap_mb} MiB budget. This kernel costs ~2 bytes \
per weight and auto-selection prefers it for speed. Use FC_KERNEL=lut \
(multiplier-free, ZERO precompute), or raise FC_MAX_PRECOMPUTE_MB if you \
really have the memory.",
            unsafe { cstr(fc_kernel_name(kernel)) },
            *bytes as f64 / 1073741824.0));
    }
    Ok(CMat {
        stream,
        kctx,
        perm,
        bias,
        rscale,
        rows: r,
        cols: c,
    })
}

/// A table read by INDEX (embedding, untied head, MoE router): a coded
/// tensor decoded exactly (fsc 2: embeddings ARE coded tensors), else a
/// dyad side tensor (the router), else — legacy fs3c 1 — an fp32 sidecar.
fn table(dir: &str, man: &Manifest, name: &str, rows: usize, cols: usize) -> Option<Vec<f32>> {
    let e = find(&man.ents, name)?;
    if e.kind != "coded" {
        return sidecar(dir, man, name, rows * cols);
    }
    let mut s = read_stream(dir, &e.rel).ok()?;
    let (r, c) = (s.n_rows as usize, s.n_chunks as usize * 4);
    if r != rows || c != cols {
        unsafe { fcs_stream_free(&mut s) };
        return None;
    }
    let perm = sidecar_i32(dir, man, &format!("{name}.perm"), cols);
    let mut out = vec![0.0f32; rows * cols];
    if s.ternary != 0 {
        // ternary table: w = (2 t1 + t2) * 2^(e-1), exact in f32
        for row in 0..r {
            let rs = 0.5f32 * (2.0f32).powi(unsafe { *s.e.add(row) } as i32);
            let p1 = trit_row(&s, row, 0).expect("plane 1 present on every row");
            let p2 = trit_row(&s, row, 1);
            for j in 0..cols {
                let col = perm.as_ref().map_or(j, |p| p[j] as usize);
                out[row * cols + col] = trit_value2(&s, p1, p2, j) as f32 * rs;
            }
        }
        unsafe { fcs_stream_free(&mut s) };
        return Some(out);
    }
    for row in 0..r {
        let rs = 0.5f32 * (2.0f32).powi(unsafe { *s.e.add(row) } as i32);
        for ch in 0..s.n_chunks as usize {
            let sym = unsafe { &*s.syms.add(row * s.n_chunks as usize + ch) };
            let mut w = [0i32; 4];
            unsafe { fc_decode_w(sym, w.as_mut_ptr()) };
            for i in 0..4 {
                let j = 4 * ch + i;
                let col = perm.as_ref().map_or(j, |p| p[j] as usize);
                out[row * cols + col] = w[i] as f32 * rs;
            }
        }
    }
    unsafe { fcs_stream_free(&mut s) };
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn load_ffn(
    dir: &str,
    man: &Manifest,
    prefix: &str,
    ffdim: usize,
    d: usize,
    kernel: *const FcKernel,
    trit: &mut TritSel,
    bytes: &mut usize,
) -> Result<Ffn, String> {
    Ok(Ffn {
        gate: Some(load_cmat(
            dir,
            man,
            &format!("{prefix}.gate_proj"),
            ffdim,
            d,
            kernel,
            trit,
            bytes,
        )?),
        up: Some(load_cmat(
            dir,
            man,
            &format!("{prefix}.up_proj"),
            ffdim,
            d,
            kernel,
            trit,
            bytes,
        )?),
        down: Some(load_cmat(
            dir,
            man,
            &format!("{prefix}.down_proj"),
            d,
            ffdim,
            kernel,
            trit,
            bytes,
        )?),
    })
}

/* ---------------------------------------------------------------- open */

fn open_model(dir: &str, a: &LmArch) -> Result<Box<Model>, String> {
    let mut err = [0i8; 256];
    let kname = env_str("FC_KERNEL");
    let kn = kname
        .as_ref()
        .map(|s| std::ffi::CString::new(s.as_str()).unwrap());
    let kernel = unsafe {
        fc_kernel_select(
            kn.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            err.as_mut_ptr() as *mut c_char,
            err.len(),
        )
    };
    if kernel.is_null() {
        return Err(unsafe { cstr(err.as_ptr() as *const c_char) });
    }

    let mut trit = TritSel { k: std::ptr::null(), n: 0 };
    let man = read_manifest(dir)?;
    let (d, ff, vsz, nl) = (
        a.d as usize,
        a.ff as usize,
        a.v as usize,
        a.l as usize,
    );
    let mut bytes = 0usize;

    let emb = table(dir, &man, "embed_tokens", vsz, d).ok_or("no embed_tokens")?;
    let head = table(dir, &man, "lm_head", vsz, d);
    if head.is_none() && a.tied == 0 {
        return Err("arch record says the head is untied but the container has no lm_head".into());
    }
    let norm_f = sidecar(dir, &man, "norm.weight", d).ok_or("no norm.weight")?;

    // Own the sliding pattern rather than aliasing the caller's.
    let slide: Vec<u8> = if a.layer_sliding.is_null() {
        Vec::new()
    } else {
        (0..nl)
            .map(|i| unsafe { *a.layer_sliding.add(i) })
            .collect()
    };

    let pos_op = pos_select(env_str("FC_POS").as_deref())?;
    let norm_op = norm_select(env_str("FC_NORM").as_deref())?;
    let mlp_op = mlp_select(env_str("FC_MLP").as_deref(), a)?;
    let attn_name = env_str("FC_ATTN");

    let mut layers = Vec::with_capacity(nl);
    for li in 0..nl {
        let p = format!("layers.{li}");
        let ln1 = sidecar(dir, &man, &format!("{p}.input_layernorm.weight"), d)
            .ok_or(format!("norms missing at layer {li}"))?;
        let ln2 = sidecar(dir, &man, &format!("{p}.post_attention_layernorm.weight"), d)
            .ok_or(format!("norms missing at layer {li}"))?;
        let q = load_cmat(dir, &man, &format!("{p}.self_attn.q_proj"), (a.h * a.dh) as usize, d, kernel, &mut trit, &mut bytes)?;
        let k = load_cmat(dir, &man, &format!("{p}.self_attn.k_proj"), (a.kvh * a.dh) as usize, d, kernel, &mut trit, &mut bytes)?;
        let v = load_cmat(dir, &man, &format!("{p}.self_attn.v_proj"), (a.kvh * a.dh) as usize, d, kernel, &mut trit, &mut bytes)?;
        let o = load_cmat(dir, &man, &format!("{p}.self_attn.o_proj"), d, (a.h * a.dh) as usize, kernel, &mut trit, &mut bytes)?;

        let sinks = if a.has_sinks != 0 {
            Some(
                sidecar(dir, &man, &format!("{p}.self_attn.sinks"), a.h as usize).ok_or(
                    format!(
                        "arch declares attention sinks but layer {li} has no self_attn.sinks — \
                         refusing to serve without them, the output scale would be silently wrong"
                    ),
                )?,
            )
        } else {
            None
        };

        let (mut mlp, mut router, mut experts, mut shared) =
            (Ffn::default(), None, Vec::new(), Ffn::default());
        if a.mlp == LM_MLP_MOE {
            router = Some(
                table(dir, &man, &format!("{p}.block_sparse_moe.router"), a.n_experts as usize, d)
                    .ok_or(format!("layer {li}: no MoE router"))?,
            );
            for e in 0..a.n_experts as usize {
                experts.push(load_ffn(dir, &man, &format!("{p}.block_sparse_moe.experts.{e}"),
                    ff, d, kernel, &mut trit, &mut bytes,
                )?);
            }
            if a.shared_ff > 0 {
                shared = load_ffn(dir, &man, &format!("{p}.shared_mlp"), a.shared_ff as usize, d, kernel, &mut trit, &mut bytes)?;
            }
        } else {
            mlp = load_ffn(dir, &man, &format!("{p}.mlp"), ff, d, kernel, &mut trit, &mut bytes)?;
        }

        // Per-layer attention variant: sliding-window alternates sliding and full,
        // and each owns a cache of its own shape and size.
        let attn = attn_select(attn_name.as_deref(), a, li)?;
        let cache = attn.cache_new(a, li);
        layers.push(Layer { ln1, ln2, q, k, v, o, sinks, mlp, router, experts, shared, attn, cache });
    }

    let maxdim = d.max(ff).max((a.h * a.dh) as usize).max(a.shared_ff.max(0) as usize);
    let mut m = Box::new(Model {
        arch: unsafe { std::ptr::read(a) },
        _slide: slide,
        kernel,
        kernel_trit: trit.k,
        n_ternary: trit.n,
        kernel_bytes: bytes,
        emb,
        head,
        norm_f,
        layers,
        pos_op,
        norm_op,
        mlp_op,
        gc: GemvCtx {
            agrid: unsafe {
                let k = std::ffi::CString::new("FC_AGRID").unwrap();
                let l = std::ffi::CString::new("FS_AGRID").unwrap();
                lm_env_i(k.as_ptr(), l.as_ptr(), 32767)
            },
            xq: vec![0i32; maxdim * 2],
            acc: vec![0i64; maxdim],
            clips: 0,
            pool: None,
            par_min_rows: {
                // FC_PAR_MIN_ROWS lets the thread test force every GEMV
                // through the parallel path; without it a small fixture
                // would "pass" with no thread ever running.
                std::env::var("FC_PAR_MIN_ROWS")
                    .ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(64)
            },
        },
        ms: MlpScratch {
            g: vec![0.0; maxdim],
            u: vec![0.0; maxdim],
            ff: vec![0.0; maxdim],
            expert_out: vec![0.0; maxdim],
            rlogits: vec![0.0; a.n_experts.max(1) as usize],
        },
        h: vec![0.0; d],
        xn: vec![0.0; maxdim],
        qv: vec![0.0; (a.h * a.dh) as usize],
        kv: vec![0.0; (a.kvh * a.dh) as usize],
        vv: vec![0.0; (a.kvh * a.dh) as usize],
        att: vec![0.0; (a.h * a.dh) as usize],
        sc: vec![0.0; a.ctx as usize],
        mlp_out: vec![0.0; maxdim],
        logits: vec![0.0; vsz],
        tok: std::ptr::null_mut(),
        attn_note: std::ffi::CString::default(),
        exact: None,
        profile: None,
    });
    if env_str("FC_EXACT").as_deref() == Some("profile") {
        match profile::build(&m, dir) {
            Ok(mut st) => {
                eprint_str(
                    "lm-rs: EXACT PROFILE core selected (FC_EXACT=profile, spec v4.5): every value an exact \
dyadic, coded weights decoded exactly, pinned Newton reciprocal/rsqrt, exact base-2 exponential \
from pinned constants, exact SiLU on the folded pre-activation, codebook rotors, base-2 softmax; \
NO floating point, NO requantization — bit-reproducible. Only float: the nearest-f32 logits handed \
to the harness.",
                );
                // Exact-line prefill parity gate (FC_PREFILL_PARITY=1): prefill
                // vs per-token forward on the first FC_PREFILL_N prompt tokens,
                // bit-exact; prints PASS/FAIL and exits. The role's referee.
                if std::env::var("FC_PREFILL_PARITY").is_ok() {
                    let n: usize = std::env::var("FC_PREFILL_N").ok()
                        .and_then(|s| s.parse().ok()).unwrap_or(16);
                    let toks: Vec<usize> = std::env::var("FC_EVAL_IDS").ok()
                        .and_then(|p| std::fs::read(p).ok())
                        .map(|raw| raw.chunks_exact(4).take(n)
                            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
                            .collect())
                        .unwrap_or_default();
                    let code = if toks.is_empty() {
                        eprint_str("PREFILL-PARITY: no FC_EVAL_IDS tokens\n"); 2
                    } else {
                        let (ok, bad) = profile::prefill_parity(&m, &mut st, &toks);
                        eprint_str(&format!(
                            "PREFILL-PARITY: {} (n={}, first_mismatch={})\n",
                            if ok { "PASS" } else { "FAIL" }, toks.len(), bad));
                        // Exit NONZERO on FAIL so rc-grepping job scripts can't
                        // read a FAIL as success (Wry's review, 2026-09-14).
                        if ok { 0 } else { 1 }
                    };
                    std::process::exit(code);
                }
                // Exact-line prefill bench (FC_PREFILL_BENCH=1): times prefill
                // vs the per-token forward on FC_PREFILL_N prompt tokens; the
                // headline tok/s is HELD for David (charter carve-out), never
                // the leaderboard.
                if std::env::var("FC_PREFILL_BENCH").is_ok() {
                    let n: usize = std::env::var("FC_PREFILL_N").ok()
                        .and_then(|s| s.parse().ok()).unwrap_or(256);
                    let toks: Vec<usize> = std::env::var("FC_EVAL_IDS").ok()
                        .and_then(|p| std::fs::read(p).ok())
                        .map(|raw| raw.chunks_exact(4).take(n)
                            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
                            .collect())
                        .unwrap_or_default();
                    if !toks.is_empty() {
                        // GATE FIRST: a rate never comes from a wrong answer
                        // (project rule; the C referee encodes it — Wry's
                        // review 2026-09-14). Refuse the speed line on FAIL.
                        let (ok, bad) = profile::prefill_parity(&m, &mut st, &toks);
                        if !ok {
                            eprint_str(&format!(
                                "PREFILL-BENCH: REFUSED — prefill parity FAIL (n={}, first_mismatch={}); no speed line from a wrong answer\n",
                                toks.len(), bad));
                            std::process::exit(1);
                        }
                        // per-token baseline
                        st.tokens.clear();
                        for c in st.kc.iter_mut() { c.clear(); }
                        let t0 = std::time::Instant::now();
                        for i in 0..toks.len() { let _ = profile::forward(&m, &mut st, toks[i], i); }
                        let per_tok_s = t0.elapsed().as_secs_f64();
                        // batched prefill (warm + timed)
                        let _ = profile::prefill(&m, &mut st, &toks);
                        let t1 = std::time::Instant::now();
                        let _ = profile::prefill(&m, &mut st, &toks);
                        let pf_s = t1.elapsed().as_secs_f64();
                        eprint_str(&format!(
                            "PREFILL-BENCH [HELD, not for leaderboard]: {} tokens | per-token forward {:.2} s ({:.2} tok/s) | batched prefill {:.2} s ({:.2} tok/s) | prefill speedup {:.2}x\n",
                            toks.len(), per_tok_s, toks.len() as f64 / per_tok_s,
                            pf_s, toks.len() as f64 / pf_s, per_tok_s / pf_s));
                    }
                    std::process::exit(0);
                }
                m.profile = Some(st);
            }
            Err(e) => return Err(e),
        }
    } else if env_str("FC_EXACT").as_deref() == Some("1") {
        match exact::build(&m, dir) {
            Ok(st) => {
                eprint_str(&format!(
                    "lm-rs: EXACT core selected (FC_EXACT=1): every value a certified dyadic \
interval, coded weights decoded exactly, arch constants parsed as exact rationals, \
rsqrt/exp/ln/cos/sin/pi as rigorous integer enclosures, decisions certified or the \
sequence is replayed at higher precision; start P={} bits. The fp core is NOT run. \
Only float: the certified midpoint handed to the harness's float logits.",
                    st.p));
                m.exact = Some(st);
            }
            Err(e) => return Err(format!("exact core: {e}")),
        }
    }
    // The effective attention declaration: merged over the layers'
    // selected variants (a model is only as covered as its least-covered
    // layer), notes deduplicated. Computed once, here, from what was
    // actually selected — never asserted.
    {
        let confs: Vec<crate::ops::AttnConf> = m.layers.iter().map(|l| l.attn.conf()).collect();
        let mut notes: Vec<&str> = confs.iter().map(|c| c.note).collect();
        notes.sort_unstable();
        notes.dedup();
        let names: Vec<&str> = {
            let mut v: Vec<&str> = m.layers.iter().map(|l| l.attn.name()).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let text = format!("variants [{}]: {}", names.join(", "), notes.join(" | "));
        m.attn_note = std::ffi::CString::new(text).unwrap_or_default();
    }
    // Build the thread pool once, sized to the LARGEST scratch any matrix
    // in this model needs, so a single set of buffers serves every GEMV.
    // Per-(matrix, thread) scratch would be correct too and would cost
    // hundreds of MiB on a real model.
    {
        let maxscratch = max_scratch(&m);
        let n = pool::want_threads();
        if n > 1 && maxscratch > 0 {
            m.gc.pool = Some(pool::Pool::new(n, maxscratch));
            eprint_str(&format!(
                "lm-rs: {n} threads, {} KiB scratch each (row-split GEMV; \
bit-identical to single-threaded by construction)",
                maxscratch / 1024
            ));
        } else {
            eprint_str("lm-rs: single-threaded");
        }
    }

    // Re-point the arch's sliding pattern at OUR copy.
    m.arch.layer_sliding = if m._slide.is_empty() {
        std::ptr::null_mut()
    } else {
        m._slide.as_ptr() as *mut u8
    };

    // Tokenizer is optional; its absence is reported, never disguised.
    let cdir = std::ffi::CString::new(dir).unwrap();
    let mut terr = [0i8; 256];
    let t = unsafe {
        lm_tok_open(cdir.as_ptr(), terr.as_mut_ptr() as *mut c_char, terr.len())
    };
    if t.is_null() {
        eprint_str(&format!(
            "lm-rs: no tokenizer ({}); prompts are token ids",
            unsafe { cstr(terr.as_ptr() as *const c_char) }
        ));
    } else {
        let tv = unsafe { lm_tok_vocab(t) };
        eprint_str(&format!(
            "lm-rs: tokenizer {}, vocab {}{}",
            unsafe { cstr(lm_tok_pattern(t)) },
            tv,
            if unsafe { lm_tok_missing_bytes(t) } != 0 {
                " (some byte tokens absent; encoding fails loudly if one is hit)"
            } else {
                ""
            }
        ));
        if tv != a.v {
            eprint_str(&format!(
                "lm-rs: WARNING tokenizer vocab {tv} != model vocab {} - ids will not line up",
                a.v
            ));
        }
    }
    m.tok = t;

    eprint_str(&format!("lm-rs: ops {}", describe_ops(&m)));
    Ok(m)
}

/// Largest per-call scratch any matrix needs UNDER THE CURRENTLY BOUND
/// KERNEL. This is kernel-dependent — `lut` wants ~21 KiB of tile tables
/// where `dq` wants a fraction of that — so it must be recomputed after
/// any rebind. Sizing the pool once at load and then rebinding to a
/// hungrier kernel overflowed every thread's scratch slice: silent heap
/// corruption that showed up as "rebinding TO lut fails, FROM lut passes".
fn max_scratch(m: &Model) -> usize {
    let mut mx = 0usize;
    for l in m.layers.iter() {
        let mut visit = |c: &CMat| {
            let s = unsafe { fc_kctx_scratch_bytes(c.kctx) };
            if s > mx { mx = s; }
        };
        visit(&l.q); visit(&l.k); visit(&l.v); visit(&l.o);
        for f in std::iter::once(&l.mlp)
            .chain(std::iter::once(&l.shared))
            .chain(l.experts.iter())
        {
            for c in [&f.gate, &f.up, &f.down].into_iter().flatten() {
                visit(c);
            }
        }
    }
    mx
}

/* ------------------------------------------------------------ C ABI */

/// # Safety
/// `dir` NUL-terminated; `a` a valid `lm_arch`; `err` has `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn lm_open(
    dir: *const c_char,
    a: *const LmArch,
    kernel: *const c_char,
    err: *mut c_char,
    errlen: usize,
) -> *mut Model {
    let _ = kernel; // kernel selection reads FC_KERNEL, as in the C core
    let d = cstr(dir);
    match open_model(&d, &*a) {
        Ok(m) => Box::into_raw(m),
        Err(e) => {
            err_to_c(&e, err, errlen);
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `m` from `lm_open`, or null.
#[no_mangle]
pub unsafe extern "C" fn lm_close(m: *mut Model) {
    if !m.is_null() {
        drop(Box::from_raw(m));
    }
}

/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_kernel(m: *const Model) -> *const FcKernel {
    (*m).kernel
}

/// Which exact core is ACTIVE: 0 fp, 1 certified-interval, 2 profile.
/// Typed from constructed state — the claim gate's source of truth.
/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_exact_active(m: *const Model) -> c_int {
    if (*m).profile.is_some() { 2 } else if (*m).exact.is_some() { 1 } else { 0 }
}

/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_kernel_trit(m: *const Model) -> *const FcKernel {
    (*m).kernel_trit
}

/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_n_ternary(m: *const Model) -> c_int {
    (*m).n_ternary
}

/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_kernel_bytes(m: *const Model) -> usize {
    let mm = &*m;
    mm.kernel_bytes + mm.layers.iter().map(|l| l.cache.bytes()).sum::<usize>()
}

/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_grid_clips(m: *const Model) -> c_long {
    (*m).gc.clips as c_long
}

/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_model_arch(m: *const Model) -> *const LmArch {
    &(*m).arch
}

static EXACT_NOTE: &[u8] = b"EXACT core (FC_EXACT=1, runtime/lm-rs/src/exact.rs): the whole model - residual, RMSNorm, RoPE, QK, softmax, AV, KV cache, MLP/MoE, logits - as certified dyadic intervals (exact accumulator + exact tail bound; beta-adic Hurwitz strings), no placement, no snap, no floating point; irrational functions as rigorous integer enclosures; decisions certified or replayed at higher precision. Forfeits the multiplier-free claim (big-integer multiplies). Generating implementation: tools/exact/exact_forward.py.\0";

/// Mirrors `lm_attn_decl` in lm.h.
#[repr(C)]
pub struct LmAttnDecl {
    pub qk: c_int,
    pub av: c_int,
    pub kv: c_int,
    pub softmax_fp: c_int,
    pub mf_covers_attn: c_int,
    pub note: *const c_char,
}

/// The EFFECTIVE attention declaration (lm.h): merged over the selected
/// variants, mf derived (all three on-codebook and softmax not fp, §8.4).
/// # Safety
/// `m` from `lm_open`; `out` writable.
#[no_mangle]
pub unsafe extern "C" fn lm_attn_declaration(m: *const Model, out: *mut LmAttnDecl) {
    let mm = &*m;
    let confs: Vec<crate::ops::AttnConf> = mm.layers.iter().map(|l| l.attn.conf()).collect();
    let mut c = crate::ops::AttnConf::merge(&confs);
    if mm.exact.is_some() {
        c = crate::ops::AttnConf {
            qk: crate::ops::AttnPath::Exact,
            av: crate::ops::AttnPath::Exact,
            kv: crate::ops::AttnPath::Exact,
            softmax_fp: false,
            note: "",
        };
    }
    (*out).qk = c.qk as c_int;
    (*out).av = c.av as c_int;
    (*out).kv = c.kv as c_int;
    (*out).softmax_fp = c.softmax_fp as c_int;
    (*out).mf_covers_attn = c.mf_covers_attn() as c_int;
    (*out).note = if mm.exact.is_some() { EXACT_NOTE.as_ptr() as *const c_char } else { mm.attn_note.as_ptr() };
}

/// # Safety
/// `m` from `lm_open`; `logits` has vocab floats or is null.
#[no_mangle]
pub unsafe extern "C" fn lm_forward(m: *mut Model, token: c_int, pos: c_int, logits: *mut f32) {
    let mm = &mut *m;
    mm.forward(token as usize, pos as usize, !logits.is_null());
    if !logits.is_null() {
        std::ptr::copy_nonoverlapping(mm.logits.as_ptr(), logits, mm.logits.len());
    }
}

/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_reset(m: *mut Model) {
    (*m).reset();
}

/// # Safety
/// `m` from `lm_open`.
#[no_mangle]
pub unsafe extern "C" fn lm_rebind(
    m: *mut Model,
    k: *const FcKernel,
    err: *mut c_char,
    errlen: usize,
) -> c_int {
    let mm = &mut *m;
    let mut e = [0i8; 256];
    let mut total = 0usize;
    for l in mm.layers.iter_mut() {
        let mut mats: Vec<&mut CMat> = vec![&mut l.q, &mut l.k, &mut l.v, &mut l.o];
        for f in std::iter::once(&mut l.mlp)
            .chain(std::iter::once(&mut l.shared))
            .chain(l.experts.iter_mut())
        {
            for c in [&mut f.gate, &mut f.up, &mut f.down] {
                if let Some(cm) = c.as_mut() {
                    mats.push(cm);
                }
            }
        }
        for cm in mats {
            // a rebind applies to the tensors of the kernel's weight code;
            // the other code's tensors keep their kernel (C core parity)
            let k_is_trit = fc_kernel_code_of(k) == FC_CODE_TRIT;
            if k_is_trit != (cm.stream.ternary != 0) {
                total += fc_kctx_bytes(cm.kctx);
                continue;
            }
            fc_kctx_free(cm.kctx);
            cm.kctx = if cm.stream.ternary != 0 {
                let mut tm = FcTritMat::default();
                if fc_trit_mat_from_stream(&cm.stream, &mut tm) != 0 {
                    err_to_c("rebind: stream/kernel code disagree", err, errlen);
                    return -1;
                }
                fc_kctx_new_trit(k, &tm, e.as_mut_ptr() as *mut c_char, e.len())
            } else {
                fc_kctx_new(
                    k,
                    cm.stream.syms,
                    cm.stream.n_rows,
                    cm.stream.n_chunks,
                    e.as_mut_ptr() as *mut c_char,
                    e.len(),
                )
            };
            if cm.kctx.is_null() {
                err_to_c(&cstr(e.as_ptr() as *const c_char), err, errlen);
                return -1;
            }
            total += fc_kctx_bytes(cm.kctx);
        }
    }
    if fc_kernel_code_of(k) == FC_CODE_TRIT {
        mm.kernel_trit = k;
    } else {
        mm.kernel = k;
    }
    mm.kernel_bytes = total;
    // The new kernel may need MORE scratch than the pool was built for.
    let need = max_scratch(mm);
    if let Some(p) = mm.gc.pool.as_ref() {
        if need > p.stride() {
            let n = p.threads();
            mm.gc.pool = Some(pool::Pool::new(n, need));
        }
    }
    0
}

/// # Safety
/// `m` from `lm_open`; `path` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn lm_dump_logits(
    m: *mut Model,
    ntok: c_int,
    path: *const c_char,
    e: EmitFn,
    ud: *mut c_void,
) -> c_int {
    let mm = &mut *m;
    let p = cstr(path);
    let mut buf: Vec<u8> = Vec::new();
    mm.reset();
    let v = mm.arch.v as usize;
    for i in 0..ntok as usize {
        mm.forward(i % v, i, true);
        for x in &mm.logits {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    if std::fs::write(&p, &buf).is_err() {
        eprint_str(&format!("lm-rs: cannot write {p}"));
        return -1;
    }
    let msg = format!("DUMPED {ntok} positions x {v} logits (float32) to {p}; core lm-rs\n");
    emit(e, ud, &msg);
    eprint!("{msg}");
    0
}

/// # Safety
/// `m` from `lm_open`; `other` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn lm_kernel_parity(
    m: *mut Model,
    other: *const c_char,
    ntok: c_int,
    e: EmitFn,
    ud: *mut c_void,
) -> c_long {
    let mm = &mut *m;
    let first = mm.kernel;
    let name = cstr(other);
    let cn = std::ffi::CString::new(name.clone()).unwrap();
    let mut err = [0i8; 256];
    let mut k2 = fc_kernel_select(cn.as_ptr(), err.as_mut_ptr() as *mut c_char, err.len());
    if k2.is_null() && mm.n_ternary > 0 {
        // a ternary kernel name: parity of the ternary tensors' datapath
        // while the Hurwitz side stays fixed (C core parity)
        let mut e2 = [0i8; 256];
        let kt = fc_kernel_select_code(
            FC_CODE_TRIT, cn.as_ptr(), e2.as_mut_ptr() as *mut c_char, e2.len());
        if !kt.is_null() {
            k2 = kt;
        }
    }
    if k2.is_null() {
        eprint_str(&format!("lm-rs: parity: {}", cstr(err.as_ptr() as *const c_char)));
        return -1;
    }
    let v = mm.arch.v as usize;
    mm.reset();
    for p in 0..ntok as usize {
        mm.forward(p % v, p, true);
    }
    let refl = mm.logits.clone();

    if lm_rebind(m, k2, err.as_mut_ptr() as *mut c_char, err.len()) != 0 {
        return -1;
    }
    let mm = &mut *m;
    mm.reset();
    for p in 0..ntok as usize {
        mm.forward(p % v, p, true);
    }
    let bad = refl
        .iter()
        .zip(mm.logits.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let _ = first;
    let msg = format!(
        "KERNEL PARITY {} vs {} over {} tokens: {}/{} logits differ — {}\n",
        env_str("FC_KERNEL").unwrap_or_else(|| "auto".into()),
        name,
        ntok,
        bad,
        v,
        if bad == 0 { "bit-identical" } else { "FAIL" }
    );
    emit(e, ud, &msg);
    eprint!("{msg}");
    bad as c_long
}

/// # Safety
/// `m` from `lm_open`; `path` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn lm_eval(
    m: *mut Model,
    path: *const c_char,
    e: EmitFn,
    ud: *mut c_void,
) -> c_int {
    let mm = &mut *m;
    // FC_POOL_BENCH: isolate the pure fork-join barrier cost (no model
    // work) and exit. Decides whether dispatch-count is the decode lever.
    if env_str("FC_POOL_BENCH").is_some() {
        crate::profile::pool_bench();
        return 0;
    }
    let p = cstr(path);
    let raw = match std::fs::read(&p) {
        Ok(r) => r,
        Err(_) => {
            eprint_str(&format!("lm-rs: cannot open {p}"));
            return -1;
        }
    };
    let ids: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ctx = mm.arch.ctx as usize;
    let nwin = ids.len() / ctx;
    let (mut sh_i, mut sh_n) = (0usize, 1usize);
    if let Some(s) = env_str("FC_EVAL_SHARD").or_else(|| env_str("FS_EVAL_SHARD")) {
        let parts: Vec<&str> = s.split('/').collect();
        if parts.len() == 2 {
            sh_i = parts[0].parse().unwrap_or(0);
            sh_n = parts[1].parse().unwrap_or(1).max(1);
        }
    }
    let (mut tot, mut cnt, mut done) = (0f64, 0u64, 0u64);
    // exact-core nll: an interval, accumulated as exact dyadics
    let mut xlo = num_bigint::BigInt::from(0);
    let mut xhi = num_bigint::BigInt::from(0);
    let mut xe: i64 = 0;
    let v = mm.arch.v as usize;
    let mut w = sh_i;
    let decode_t0 = std::time::Instant::now();   // steady-state clock: load excluded
    while w < nwin {
        let s = w * ctx;
        mm.reset();
        for p in 0..ctx {
            mm.forward(ids[s + p] as usize, p, p + 1 < ctx);
            if p + 1 < ctx && mm.exact.is_some() {
                let st = mm.exact.as_ref().unwrap();
                let lg = st.logits.as_ref().unwrap();
                match exact::nll(lg, ids[s + p + 1] as usize, st.q, st.p) {
                    Ok(n) => {
                        // align and add
                        let e = xe.min(n.e);
                        let sa = (xe - e) as usize; let sb = (n.e - e) as usize;
                        xlo = (&xlo << sa) + (&n.lo[0] << sb);
                        xhi = (&xhi << sa) + (&n.hi[0] << sb);
                        xe = e;
                        cnt += 1;
                    }
                    Err(er) => { eprint_str(&format!("lm-rs exact: nll: {er}")); return -1; }
                }
                continue;
            }
            if p + 1 < ctx {
                let mx = mm.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let den: f64 = mm.logits.iter().map(|l| ((*l - mx) as f64).exp()).sum();
                tot -= (mm.logits[ids[s + p + 1] as usize] - mx) as f64 - den.ln();
                cnt += 1;
            }
        }
        done += 1;
        eprintln!(
            "[shard {sh_i}/{sh_n} window {}/{} running nll {:.4}]",
            w + 1,
            nwin,
            tot / cnt as f64
        );
        w += sh_n;
    }
    let msg = if mm.exact.is_some() {
        // mean = sum / cnt, exact rational -> decimal enclosure
        let cntb = num_bigint::BigInt::from(cnt.max(1));
        let ten = num_bigint::BigInt::from(10u32).pow(12);
        let lo = { let n = &xlo * &ten; let n = if xe >= 0 { n << (xe as usize) } else { n >> ((-xe) as usize) }; n / &cntb }; // floor-ish (positive)
        let hi = { let n = &xhi * &ten; let n = if xe >= 0 { n << (xe as usize) } else { (n >> ((-xe) as usize)) + 1 }; (n + &cntb - 1) / &cntb };
        let fmt = |v: num_bigint::BigInt| { let s = v.to_string(); let s = if s.len() <= 12 { format!("{}{}", "0".repeat(13 - s.len()), s) } else { s }; let (a, b) = s.split_at(s.len() - 12); format!("{a}.{b}") };
        format!(
            "EVAL nll/tok in [{}, {}] EXACT (certified interval) over {} tokens (ctx {}, {} windows{}); core lm-rs EXACT (P={} bits, {} refinements)\n",
            fmt(lo), fmt(hi), cnt, ctx, done, if sh_n > 1 { ", SHARD" } else { "" },
            mm.exact.as_ref().unwrap().p, mm.exact.as_ref().unwrap().refinements
        )
    } else {
        format!(
            "EVAL nll/tok = {:.4} over {} tokens (ctx {}, {} windows{}); grid clips {}; core lm-rs\n",
            if cnt > 0 { tot / cnt as f64 } else { 0.0 },
            cnt,
            ctx,
            done,
            if sh_n > 1 { ", SHARD" } else { "" },
            mm.gc.clips
        )
    };
    let dsec = decode_t0.elapsed().as_secs_f64();
    // The serving figure, printed BY the harness so no one ever derives
    // it from wall clocks that include model load again (2026-08-27).
    eprint_str(&format!(
        "EVAL rate: {cnt} tokens in {dsec:.1} s decode = {:.2} tok/s steady-state (load excluded)\n",
        if dsec > 0.0 { cnt as f64 / dsec } else { 0.0 }
    ));
    if crate::profile::glue_census::on() {
        eprint_str(&format!("{}\n", crate::profile::glue_census::report()));
    }
    let _ = v;
    emit(e, ud, &msg);
    eprint!("{msg}");
    0
}

/// # Safety
/// `m` from `lm_open`; `prompt` NUL-terminated or null.
#[no_mangle]
pub unsafe extern "C" fn lm_generate(
    m: *mut Model,
    prompt: *const c_char,
    max_tokens: c_long,
    e: EmitFn,
    ud: *mut c_void,
) -> c_int {
    let mm = &mut *m;
    let ctx = mm.arch.ctx as usize;
    let v = mm.arch.v as usize;
    let as_text = !mm.tok.is_null();
    let mut ids: Vec<c_int> = vec![0; ctx];
    let mut n: usize;

    if as_text {
        let got = lm_tok_encode(mm.tok, prompt, ids.as_mut_ptr(), ctx as c_int);
        if got < 0 {
            eprint_str("lm-rs: could not encode the prompt");
            return -1;
        }
        n = got as usize;
    } else {
        let p = cstr(prompt);
        n = 0;
        for t in p.split_whitespace() {
            if n >= ctx {
                break;
            }
            match t.parse::<i32>() {
                Ok(x) => {
                    ids[n] = x;
                    n += 1;
                }
                Err(_) => break,
            }
        }
    }
    if n == 0 {
        ids[0] = 0;
        n = 1;
    }
    mm.reset();
    for i in 0..n {
        mm.forward(ids[i] as usize, i, i + 1 == n);
    }
    let mut pos = n;
    for _ in 0..max_tokens {
        if pos >= ctx {
            break;
        }
        let mut best = 0usize;
        for t in 1..v {
            if mm.logits[t] > mm.logits[best] {
                best = t;
            }
        }
        if as_text {
            let mut len: c_int = 0;
            let p = lm_tok_piece(mm.tok, best as c_int, &mut len);
            if !p.is_null() && len > 0 {
                let bytes = std::slice::from_raw_parts(p as *const u8, len as usize);
                if let Ok(cs) = std::ffi::CString::new(bytes.to_vec()) {
                    if let Some(f) = e {
                        f(cs.as_ptr(), ud);
                    }
                }
            }
        } else {
            emit(e, ud, &format!("{best} "));
        }
        mm.forward(best, pos, true);
        pos += 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one place a silent corruption could hide: the repr(C) mirror of
    /// lm_arch. C still owns parsing, so a field-order or size mismatch
    /// would not be a compile error — it would be garbage shapes.
    #[test]
    fn arch_layout_is_plausible() {
        assert_eq!(std::mem::size_of::<Fs3Sym>(), 9);
        assert!(std::mem::size_of::<LmArch>() >= 40 + 7 * 4);
    }
}
