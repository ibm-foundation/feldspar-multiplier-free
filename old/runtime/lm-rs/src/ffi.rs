//! Bindings to the C layers this crate deliberately does NOT replace.
//!
//! The split is the argument from the design discussion, made concrete:
//! the codec reader and the coded-GEMV kernels are pure arithmetic with no
//! ownership and no lifetimes, they are ~1500 lines, and they are *proven
//! bit-exact against generated goldens*. That is the safest C in the tree
//! and the most expensive to re-establish. The dangerous C was the model
//! layer — buffers, caches, aliasing — which is exactly what this crate
//! replaces.
//!
//! Also kept in C because it is proven and boring: the architecture-record
//! parser and the tokenizer.

use std::os::raw::{c_char, c_int};

pub const FCS_MAX_T: usize = 4;

/// One coded chunk symbol. Mirrors `fcs_sym` (nine `uint8_t`, no padding).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fs3Sym {
    pub zero: u8,
    pub o: u8,
    pub t: u8,
    pub u: u8,
    pub big_t: u8,
    pub d: [u8; FCS_MAX_T],
}

/// Mirrors `fcs_stream`.
#[repr(C)]
pub struct Fs3Stream {
    pub class_id: u8,
    pub menu_id: u8,
    pub attn_qk: u8,
    pub attn_av: u8,
    pub attn_kv: u8,
    pub attn_mf: u8,
    pub attn_note: [c_char; 256],
    pub n_rows: u32,
    pub n_chunks: u32,
    pub e: *mut i8,
    pub row_class: *mut u8,
    pub syms: *mut Fs3Sym,
    // Ternary tensor-class profile (fcs_read.h, 2026-08-19): trailing
    // fields, all zero/NULL on a Hurwitz stream. The C reader WRITES these
    // into the struct we allocate, so the mirror must carry them or the
    // write runs off the end of our allocation.
    pub ternary: u8,
    pub trit_dmax: u8,
    pub trit_row_bytes: u32,
    pub trit_depth: *mut u8,
    pub trit_plane: [*mut u8; FCS_TRIT_MAX_DEPTH],
    pub trit_ord: [*mut u32; FCS_TRIT_MAX_DEPTH],
}

/// Mirrors `FCS_TRIT_MAX_DEPTH`.
pub const FCS_TRIT_MAX_DEPTH: usize = 2;

/// Mirrors `fc_code` (fc_gemv.h): the kernel's weight code.
pub const FC_CODE_HURWITZ: c_int = 0;
pub const FC_CODE_TRIT: c_int = 1;

/// Mirrors `fc_trit_mat` (fc_gemv.h): a ternary matrix borrowed from a
/// reader's stream. Field order and types must match the C struct exactly
/// (same discipline as Fs3Stream; filled by fc_trit_mat_from_stream, so a
/// mismatch is silent corruption, not a compile error).
#[repr(C)]
pub struct FcTritMat {
    pub n_rows: u32,
    pub n_chunks: u32,
    pub dmax: u8,
    pub row_bytes: u32,
    pub depth: *const u8,
    pub plane: [*const u8; FCS_TRIT_MAX_DEPTH],
    pub ord: [*const u32; FCS_TRIT_MAX_DEPTH],
}

impl Default for FcTritMat {
    fn default() -> Self {
        // SAFETY: plain integers and pointers; all-zero is valid and is
        // exactly what fc_trit_mat_from_stream expects to overwrite.
        unsafe { std::mem::zeroed() }
    }
}

/// Mirrors `FCS_TRIT_ABSENT` / `FC_TRIT_ABSENT` (row depth <= plane).
pub const FC_TRIT_ABSENT: u32 = u32::MAX;

impl Default for Fs3Stream {
    fn default() -> Self {
        // SAFETY: every field is a plain integer or pointer, for which the
        // all-zero bit pattern is valid; fcs_read_stream fills it.
        unsafe { std::mem::zeroed() }
    }
}

/// `lm_mlp_kind` — only the MoE value is read here; dense is the default.
pub const LM_MLP_MOE: c_int = 1;

/// Mirrors `lm_arch`. Field order and types must match lm.h exactly; the
/// C side still owns parsing, so a mismatch here is a silent corruption
/// rather than a compile error — hence the assertion test in lib.rs.
#[repr(C)]
pub struct LmArch {
    pub family: [c_char; 40],
    pub l: c_int,
    pub d: c_int,
    pub h: c_int,
    pub kvh: c_int,
    pub dh: c_int,
    pub ff: c_int,
    pub v: c_int,
    pub eps: f32,
    pub rope_theta: f32,
    pub tied: c_int,
    pub emb_mult: f32,
    pub attn_mult: f32,
    pub res_mult: f32,
    pub logit_scale: f32,
    pub mlp: c_int,
    pub n_experts: c_int,
    pub top_k: c_int,
    pub shared_ff: c_int,
    pub sliding_window: c_int,
    pub layer_sliding: *mut u8,
    pub has_sinks: c_int,
    pub ctx: c_int,
}

impl LmArch {
    pub fn sliding(&self, layer: usize) -> bool {
        if self.sliding_window <= 0 || self.layer_sliding.is_null() {
            return false;
        }
        // SAFETY: the C loader allocates `l` bytes; callers index < l.
        unsafe { *self.layer_sliding.add(layer) != 0 }
    }
    pub fn family_str(&self) -> String {
        let b: Vec<u8> = self
            .family
            .iter()
            .take_while(|c| **c != 0)
            .map(|c| *c as u8)
            .collect();
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// Opaque C types. Kept opaque on purpose: this crate never needs their
/// layout, only to pass them back, so there is no struct to keep in step.
#[repr(C)]
pub struct FcKernel {
    _p: [u8; 0],
}
#[repr(C)]
pub struct FcKctx {
    _p: [u8; 0],
}
#[repr(C)]
pub struct LmTok {
    _p: [u8; 0],
}

extern "C" {
    // --- codec reader (runtime/codec) ---
    pub fn fcs_read_stream(
        data: *const u8,
        len: usize,
        out: *mut Fs3Stream,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    pub fn fcs_stream_free(s: *mut Fs3Stream);

    // --- coded-GEMV kernel layer (runtime/kernels/gemv) ---
    pub fn fc_kernel_select(
        name: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> *const FcKernel;
    pub fn fc_kctx_new(
        k: *const FcKernel,
        syms: *const Fs3Sym,
        n_rows: u32,
        n_chunks: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> *mut FcKctx;
    pub fn fc_kctx_free(c: *mut FcKctx);
    pub fn fc_kctx_bytes(c: *const FcKctx) -> usize;
    pub fn fc_gemv(c: *mut FcKctx, x: *const i32, acc: *mut i64);
    /// EXACT-PROFILE wide path: 4 signed base-2^31 limb planes in,
    /// 4 int64 accumulator planes out (plane-major), weights read once.
    pub fn fc_gemv_wide(c: *mut FcKctx, x4: *const i32, acc4: *mut i64);
    /// Rows [r0, r1) of the wide path — thread-safe for disjoint ranges.
    pub fn fc_gemv_wide_rows(c: *mut FcKctx, x4: *const i32, acc4: *mut i64,
                             r0: u32, r1: u32);
    /// N-plane int16 wide path (SIMD MAC units); returns 0 if served,
    /// -1 if the kernel has no int16 path (fall back to the 31-bit form).
    pub fn fc_gemv_wide16_rows(c: *mut FcKctx, xp: *const i16, nplanes: u32,
                               acc: *mut i64, r0: u32, r1: u32) -> i32;
    pub fn fc_gemv_batch_rows(c: *mut FcKctx, xb: *const i32, n_tokens: u32,
                              acc: *mut i64, r0: u32, r1: u32) -> i32;
    pub fn fc_gemv_rows(c: *mut FcKctx, x: *const i32, acc: *mut i64,
                        r0: u32, r1: u32, scratch: *mut core::ffi::c_void);
    pub fn fc_kctx_scratch_bytes(c: *const FcKctx) -> usize;
    pub fn fc_kernel_name(k: *const FcKernel) -> *const c_char;
    pub fn fc_decode_w(s: *const Fs3Sym, w: *mut i32);

    // --- ternary tensor-class profile (spec v4.7 sec 6.1; FC_CODE_TRIT) ---
    pub fn fc_kernel_select_code(
        code: c_int,
        name: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> *const FcKernel;
    pub fn fc_kernel_code_of(k: *const FcKernel) -> c_int;
    pub fn fc_kctx_new_trit(
        k: *const FcKernel,
        m: *const FcTritMat,
        err: *mut c_char,
        errlen: usize,
    ) -> *mut FcKctx;
    pub fn fc_trit_mat_from_stream(s: *const Fs3Stream, m: *mut FcTritMat) -> c_int;

    // --- tokenizer (runtime/lm/tok.c) ---
    pub fn lm_tok_open(dir: *const c_char, err: *mut c_char, errlen: usize) -> *mut LmTok;
    pub fn lm_tok_free(t: *mut LmTok);
    pub fn lm_tok_vocab(t: *const LmTok) -> c_int;
    pub fn lm_tok_missing_bytes(t: *const LmTok) -> c_int;
    pub fn lm_tok_pattern(t: *const LmTok) -> *const c_char;
    pub fn lm_tok_encode(t: *const LmTok, text: *const c_char, ids: *mut c_int, max: c_int)
        -> c_int;
    pub fn lm_tok_piece(t: *const LmTok, id: c_int, len: *mut c_int) -> *const c_char;

    // --- architecture record (runtime/lm/lm_arch.c), still C ---
    pub fn lm_env_i(key: *const c_char, legacy: *const c_char, dflt: c_int) -> c_int;

}

/// Turn a NUL-terminated C string into a Rust `String`.
///
/// # Safety
/// `p` must be NUL-terminated or null.
pub unsafe fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
}

pub fn write_cstr(dst: *mut c_char, cap: usize, s: &str) {
    if dst.is_null() || cap == 0 {
        return;
    }
    let b = s.as_bytes();
    let n = b.len().min(cap - 1);
    // SAFETY: dst has `cap` writable bytes by the caller's contract.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr() as *const c_char, dst, n);
        *dst.add(n) = 0;
    }
}
