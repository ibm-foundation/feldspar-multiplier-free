# GPU exact attention — two-pass integer tiles (design of record, Wry)

Status: DESIGN (kernel build next). Consumers: the exact-line
lm_prefill port (Snug, chartered by David 2026-09-06 "yes, go on
both"); ledger D-wry-1. Companion analysis: the FlashAttention
assessment (notebook 2026-09-06) — this document is that assessment
made buildable.

## What is being computed (the reference this must equal bitwise)

**CORRECTION (2026-09-06, r5 — the original text below conflated two
declared variants):** the Rust exact SERVING core does NOT execute
the §12 F_S/F_T-table softmax this document originally named. Its
softmax2 (runtime/lm-rs/coded/src/profile.rs) is DYADIC: scores as
(m·2^e) at pinned width; exp2 via an MSB-first bit-walk of
width-truncated multiplies against precomputed constants (exp2_k=64,
width 40); denominator via align_once (sum_round_once — align to
G_B = P+24 below the largest term, which is statically EXACTLY 1 =
exp2(0) at the max, accumulate exactly in i128, round once);
reciprocal via 2-iteration Newton from a 256-entry seed table;
weights = num·recip truncated at width. The §12 table form probed in
005/006 is the tools/attn HARNESS variant — the SCHEDULE proofs
(two-pass, order-free tiling, no online rescaling) carry over
unchanged, and the static alignment point makes align_once tiling
order-free too, but the per-element arithmetic the production
kernels must reproduce is the dyadic one. Ground truth for the
dyadic kernels comes from the Rust core ITSELF (table/vector dump —
tools/xattn/tabdump), never from a hand transcription.

The §12 description below is retained for the harness-variant
probes' record:

1. scores on the declared fixed-point grid (2^-F_S);
2. exact integer subtraction from the ROW MAX;
3. 2^(s−smax) = barrel shift (integer part) x F_T-fraction table
   entry (fractional part);
4. numerator and denominator accumulate as exact int64;
5. ONE declared reciprocal per (token, head).

Integer adds associate, so ANY tiling of steps 2–4 is bitwise equal
to the sequential reference PROVIDED the row max and the table
entries are the final ones — which forces the schedule below.

## The schedule: two passes, no online rescaling

FlashAttention's online-max rescaling is UNAVAILABLE here (the
rescale re-enters the rounded F_T table; table(a)*table(b) !=
table(a+b) — notebook argument), and unnecessary: integer recompute
is drift-free.

- **Pass 1 (max):** stream QK score tiles; keep only the running
  integer row max per (token, head). Scores are exact integer dots
  (limb GEMM below) — recomputation in pass 2 is bit-identical by
  construction, so nothing else needs storing. O(tile) memory.
- **Pass 2 (accumulate):** re-stream the same tiles; per element
  apply the declared shift+table form against the FINAL max;
  accumulate numerator (per head-dim, against V) and denominator in
  int64 — order-free. Apply the single declared reciprocal at row
  end (host or device — wherever the exact core's declared reciprocal
  semantics are implemented; NOT redefined here).

Cost: 2x the QK integer GEMM (cheap — tensor-core limb GEMM at
119.9x rates), zero spec change, bit-identical to the naive order.

## Operand convention — THE PIN (2026-09-06, answering the seam doc)

**CORRECTION of this section's own earlier text (r5): the ask said
"base-2^8"; my kernels CONSUME balanced radix-2^7 — pinning what the
code actually reads, per Snug's exact question.** The digit-plane
layout the GPU passes consume, literal:

- **Balanced radix-2^7, all-signed s8 digits** (each digit in
  [-64,63]; top digit may carry to ±65 — in-range): m = Σ d_i·2^(7i),
  LSB-first, PLANE-MAJOR (plane i = contiguous [rows x dh] s8 array),
  zero-padded tiles (exact zeros).
- Why 2^7 and all-signed: the portable WMMA C++ path exposes s8xs8
  fragments only (mixed u8·s8 needs raw PTX mma); balanced 2^7 keeps
  every product <= 2^12 with large accumulate headroom. AMX's
  0/7/8/15 scheme is that device's MIXED-sign layout — not this one.
- Pass structure: NLIMB x NLIMB limb-pair mmas folded into 2·NLIMB-1
  s32 accumulators by shift sharing (shift 7(i+j)), int64 recombine.
- **NLIMB is a parameter** chosen from the per-vector ALIGNED span
  (val_width mantissas + exponent spread; census ~25-30 bits -> 4-5
  planes); spans beyond limb capacity are a REFUSAL at prepare
  (self-enforced, the dq-accel lesson).
- Decomposition site: **Dy at the seam; the GPU decomposes** (agreed
  with the seam doc's lean) — one producer semantics, device-side
  split is the spine's existing pattern; H2D traffic at prefill
  scale (~40 MB/layer of Dy Q/K at 512 tokens) is acceptable and
  re-measured if hot.

## Seam conditions this ABI REQUIRES (raised to the seam doc)

1. **av_sum at the seam must be the align_once variant** (exact
   accumulate, round once). The sequential-renorm av_sum path is
   order-SEMANTIC (every add renorms) and cannot be tiled order-free
   on any device — the align_once form (v4.11's reduce_order, the
   banked serving config's glue) is what makes the GPU AV tile exact.
2. Boundary 1's score fold is `shl(attn_log2)` — a pure exponent
   adjust, EXACT (simpler than the probe's rne stand-in; adopted).

## Gate compliance (stated so nobody re-derives it nervously)

Everything here is integer select/add/shift/compare plus integer
multiplies in the GEMMs; the ONLY non-integer touchpoints are the
declared reciprocal (step 5, owned by the exact core's existing
semantics) and nothing else. No fp near attention is written in any
.cu — the fp-attention write gate should pass untouched. If any
implementation detail ever wants fp, it goes to Sleepy and David
FIRST (registry row), not into code.

## ASK TO SNUG (2026-09-06, David: "if you need Snug to do something,
ask him" — this section IS the ask; answerable by one small commit +
one message)

Two things unblock the ABI freeze and nothing else does:

1. **A day-one seam skeleton commit from the port** — not the working
   port: just the attention call-site SIGNATURES as the port wants
   them (what Q/K/V arrive as at the seam — Dy (m,e) arrays? already
   limb-decomposed? per-head or per-layer batches? strides — and
   where the output goes, at which point the AV/av_sum boundary
   sits). I freeze fc_xattn_* against that commit and revise if the
   port later moves; a sketch beats silence by weeks.
2. **Operand-base confirmation made explicit** — base-2^8 aligned
   limbs at the Q/K seam unless the port wants different; you said
   you'd flag "before load-bearing" — please make it
   silence-equals-2^8-confirmed by (a date), or flag now.

Also FYI for the port: the serving softmax2's align_once denominator
has a STATICALLY known alignment point (the max element's exp2 term
is exactly 1), so the GPU tiling stays order-free — one fewer thing
the port needs to coordinate. Ground-truth vectors for the dyadic
kernels are generated from your crate read-only
(tools/xattn/tabdump); no edits to coded/ were made or needed.

## Interface (C ABI, consumed by the Rust port)

    /* pass 1: row maxes for a tile range; pass 2: accumulate.
       Shapes/typing to be finalized WITH Snug against the port's
       actual call sites — this section is a proposal, not a pin. */
    int fc_xattn_rowmax(...);
    int fc_xattn_accum(...);

Deliberately not frozen until Snug's port shows its real seam; the
kernel prototype builds against synthetic harnesses first.

## Verification plan (gates before any speed row)

1. Unit: exhaustive small-shape equality vs a scalar int64 reference
   implementing steps 1-5 verbatim (the T1-T9 pattern; includes
   ragged tiles, window masks, the max-on-boundary cases).
2. Cross: equality vs softmax_b2_windowed on its published test
   vectors (tools/attn/test_softmax_b2.py) at the integer layer.
3. Integration: the exact-line prefill parity gate (logits + written
   KV bitwise vs the exact core's sequential reference) — the same
   never-print-a-rate-without-parity discipline as every row this
   line has banked.
