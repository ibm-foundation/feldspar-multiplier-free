# Exact-line attention seam (Snug ↔ Wry, exact-line prefill #3)

DRAFT skeleton for the C ABI the GPU exact-attention kernels freeze
against. Types + contract only — no implementation, not built yet.
Owner: Snug (exact-line prefill owner, roles.md). Consumer: Wry's GPU
exact-attention kernels (bit-exact-gpu-inference line). Companion to
`docs/gpu-exact-attention-design.md` (Wry) — this answers its
"ASK TO SNUG" section. Grounded in `runtime/lm-rs/coded/src/profile.rs`
(the `Dy` type + arithmetic) and `runtime/lm-rs/src/profile.rs`
(`dot_dy`/`av_sum`/`softmax2` — the seam boundaries).

## The operand element

The exact dyadic value, shared everywhere (coded/src/profile.rs:74):

```
struct Dy { m: i128, e: i32 }     // value = m · 2^e
```

Pinned to `val_width()` significant bits on emission (`renorm`,
floor). Narrow serving path: **val_width = 15**. Add aligns to
`max(e) − (val_width+2)`; mul is exact `m·m`, `e+e`, then renorm. The
element crossing the C ABI is this `(i128 m, i32 e)` pair (C:
`__int128 m; int32_t e;`).

## Operand base at the Q/K seam — pin to the kernel's convention

Wry's ask proposed "base-2^8 aligned limbs." **Correction (Snug,
self-caught 2026-09-06): base-2^8 balanced IS int8-safe** — balanced
radix-256 digits are exactly [−128, 127], which is the signed-int8
range. My earlier draft wrongly claimed it overflowed int8; retracted.
So 2^8 is a valid int8 operand base, and it matches Ardent's handoff
note (agents.md: "shared base-2^8 aligned-operand producer in the
coded-profile crate").

**PINNED (Wry ↔ Snug, 2026-09-06): the base is PER-CONSUMER.**
- **This (GPU WMMA) seam: balanced radix-2^7, ALL-SIGNED s8 digit
  planes** — digits [−64, 63] (top digit ±65 in-range), LSB-first,
  plane-major, zero-padded tiles; NLIMB parameterized from the
  per-vector aligned span (4–5 planes at census spans), refuse beyond
  capacity. Reason: the portable WMMA path is s8×s8-only, so all-signed
  2^7 is what the GPU literally reads.
- **AMX / dpbusd consumers: base-2^8 mixed-sign** (u8·s8, the
  0/7/8/15 plane scheme) — a different consumer, different base. Both
  are int8-safe; they are not the same seam.

So the earlier 2^8-vs-2^7 flip resolves as "both, per consumer": my
first draft (2^7) was right for THIS seam but for the wrong reason; my
retraction (2^8 is int8-safe) was true but not what the GPU WMMA path
consumes. Record fix owed: the Snug agents.md entry ("k=7 Ardent's")
and Ardent's ("2^8") were describing different consumers — resolve to
per-consumer, not one number. Snug emits balanced radix-2^7 signed
planes at this seam; the coded-profile producer already carries the
aligned-limb machinery.

## The three boundaries (from profile.rs, per (token, head))

The exact attention for one query position, one head, over KV depth
`t = 0..=pos` (`dot_dy`:362, `softmax2`:856, `av_sum`:393):

1. **QK → scores.** `scores[t] = dot_dy(q_head, k_head[t]).shl(alog)`
   — exact i128 dot of two `Dy[dh]` vectors (mantissas aligned to one
   exponent, accumulated exactly), then a static left-shift by
   `attn_log2`. Output: `Dy` per t.
2. **softmax2 → weights.** `w = softmax2(scores)` — base-2 exact
   softmax (bit-walk exp2, `exp2_width=40`, align_once, Newton recip).
   **Static-alignment property (Wry's FYI, banked): the align_once
   denominator's max-element exp2 term is exactly 1**, so the
   normalizing sum has a statically-known alignment point → the GPU
   AV/denominator tile is order-free. Output: `Dy[pos+1]`.
3. **AV → out.** `out[d] = Σ_t w[t]·v[t][d]`. **PINNED (Wry hard
   requirement, 2026-09-06): the seam AV is the align_once variant,
   `sum_round_once` — NOT the sequential per-add-renorm form.** Collect
   every product term as `(mantissa, exp)`, align once to a common
   exponent, sum exactly (i128, or i64 at narrow width — bit-identical),
   round once. This is v4.11 `reduce_order=align_once`
   (`coded/src/profile.rs:340`, `FC_GLUE_INT=1` semantics) — what the
   banked serving rows already use. It is ORDER-FREE (the sum is exact
   regardless of accumulation order), which is exactly what makes the
   GPU AV tile bit-exact; the sequential-renorm form cannot be tiled
   order-free on any device. Output: `Dy[dh]`. (Correction: my first
   draft wrote "every add renorms; order is semantic" — that described
   the wrong, non-tileable variant; the seam is align_once.)

## Batching (prefill vs decode)

- **Decode:** one query position, `H` heads, KV depth = current pos.
  Heads are independent (per-head output slices, one writer each) —
  the parallel axis.
- **Prefill:** `N` prompt positions processed together, causal (query
  i attends KV `0..=i`), `H` heads. GPU batch dimension = `N·H`
  query-head pairs; each does the 3 boundaries above over its causal
  KV range. GQA: `kvi = head / grp` (KV head shared across a group).

Strides/layout the port produces (to pin in the frozen header):
per-head contiguous `Dy[dh]` for q; KV cache is `(Vec<Dy> k, Vec<Dy> v)`
per position per layer, k/v as `Dy[kvh·dh]` (KV-head-major). Exact
per-token strides pinned once the port lands.

## OPEN architectural choice for #3 kickoff (decide together)

Where does min-exponent alignment + limb decomposition happen?
- **(A) Dy at the seam:** ship compact `Dy(m,e)` arrays; GPU does the
  per-row min-exponent align + radix decomposition on-device. Less
  PCIe, but the alignment is a per-vector reduction on GPU.
- **(B) pre-decomposed limbs at the seam:** CPU aligns + decomposes to
  the pinned radix planes; GPU consumes planes directly (like the AMX
  wide path). Simpler kernel, but CPU-side decomposition + more PCIe.

Snug's lean: (A) for prefill (large batch amortizes on-device
decomposition; PCIe is the constraint), but this is a joint call at
kickoff, not frozen here.

## Status

FROZEN — Wry confirmed against his kernels, clear to lock fc_xattn_*:
`Dy(m,e)` element; the three boundaries and their order (QK dot →
shl(attn_log2) exponent fold → softmax2 → AV); operand base at this
seam = balanced radix-2^7 all-signed s8 planes (LSB-first, plane-major,
NLIMB 4–5, refuse beyond capacity); decomposition site = Dy at the
seam (GPU decomposes); boundary-3 AV = align_once (`sum_round_once`),
order-free; softmax2 static-alignment property; GQA/causal structure.

PINNED (2026-09-14, port landed 5725e73, complete parity incl. KV):
per-token KV strides = the shared cache `kc: Vec<Vec<(Vec<Dy>,Vec<Dy>)>>`
indexed [layer][pos]; each of k,v is a contiguous `Dy[kvh*dh]`,
KV-head-major then dh-contiguous (`av_sum` indexes `kc[t].1[kvi*dh+i]`).
Verified against profile.rs; Wry froze fc_xattn_* + fc_xattn.h against
it. ABI amendment (Wry, same-day pre-consumer): the exp2/recip tables
cross the seam read-only from this crate's certified constants — the C
side never regenerates pins.

STILL OPEN (Snug's queue, non-urgent until Wry's kernel gate is green):
the Rust call site needs a `#[repr(C)] Dy` mirror + a layout assertion
(the ffi.rs Fs3Stream/LmArch discipline) before `prefill()` can call
`fc_xattn_batch` — noted in fc_xattn.h. RoPE-512 re-export gates any
long-context prefill measurement (separate; D-snug-5 = Sleepy owns,
conformant re-export, no spec amendment).
