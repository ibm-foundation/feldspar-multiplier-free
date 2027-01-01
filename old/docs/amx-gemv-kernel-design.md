# fc_gemv_amx — engine AMX weight-GEMM kernel design (2026-09-05)

Owner: Ardent (AMX line). Scope fixed by D-ardent-3 (job 1436703):
**prefill/batched weight GEMM only** — measured 3.7-4.2x over the
best vpmaddwd path at M>=16 tokens, 2.10x at M=8, crossover M~4;
single-token decode STAYS on vpmaddwd/dqx (limb-planes-as-batch
measured at parity, 1.06x). The per-phase kernel switch is seamless
because every kernel is bit-identical (the exactness argument,
docs/decode-autotuning-direction.md) — heterogeneous serving, no
output seam. Every claim below labeled; measured numbers trace to
jobs 1436226/1436260/1436703.

## Where it registers

New self-contained `runtime/kernels/gemv/fc_gemv_amx.c` in the
fc_kernel registry pattern (extern decl + KERNELS[] entry):
- name "dq-amx", family "dequant-and-multiply", multiplier_free = 0
  (bit-exact conformant variant, reporting rule 4; the mf claim is
  never made for this path).
- `.available` = runtime gate: CPUID amx-tile+amx-int8 AND the
  XSTATE permission request succeeding (arch_prctl
  ARCH_REQ_XCOMP_PERM/XTILEDATA — refusal means unavailable, never
  a crash). Rank: below the vpmaddwd kernels for plain GEMV entry
  points; the engine's PREFILL path (or the autotuner, when built)
  selects it for M>=8 batches — selection is a speed knob, declared
  per the adaptive-residency ruling (D14: set + policy; figures name
  the active member).
- Depends on the stable kernel layer landing on main (registry +
  wide16 + dqx + fc_gemv.h contract — Snug's merge, queued
  2026-09-05, gated on David's confirm; design targets the frozen
  registry pattern meanwhile).

## Contract finding (from reading fc_gemv.h on Snug's branch) — the
## layer needs one additive member

Every existing entry point is GEMV-shaped: `gemv` takes ONE
activation vector; `gemv_wide16_rows` takes ONE token's limb planes
(nplanes ~4 at width-15 = the measured-parity M=4 case, D-ardent-3 —
implementing it on AMX is deliberately NOT done). The prefill win
needs a token-batched entry, following the contract's trailing-only
append pattern (as gemv_async / gemv_wide / wide16 each did):

    /* OPTIONAL batched path (prefill / multi-token): xb token-major
     * int32 (xb[t*4*n_chunks + j], |xb| inside the int16 gate), acc
     * token-major int64 (acc[t*n_rows + r]), rows [r0,r1) only.
     * Same exactness + threading contract (row-disjoint). */
    int (*gemv_batch_rows)(void *state, uint32_t n_rows,
                           uint32_t n_chunks, uint32_t r0, uint32_t r1,
                           const int32_t *xb, uint32_t n_tokens,
                           int64_t *acc);

plus a layer dispatcher `fc_gemv_batch_rows` returning -1 when the
kernel has no batch path (the wide16 honesty pattern — caller loops
gemv per token, and knows it). The contract file is Snug's area:
proposed to them 2026-09-05 to ride the layer merge (their call on
the exact shape). NOTE the engine's prefill loop must then actually
BATCH tokens to exploit it — an engine-side change beyond the kernel,
staged after the kernel's layer-harness bench rows.

Activation gate detail from the contract: engine x is int32 under the
FC_X_SAFE gate (|x| < 2^15), so the u8-low/s8-high split covers it
exactly (xhi in [-128,127]); out-of-gate calls hand off to the int64
reference per the layer's existing rule — never clamped.

## Datapath (all pieces proven or measured)

Weights: the dq int16 cache (|w| <= 2^8 gate) splits at prepare()
into TWO int8 limb planes, w = w1*2^7 + w0 balanced (proven
exhaustively, reference/v3/verify_int8_limb_gemm.py), each
VNNI-packed per (n-block, k-block). Memory: 2 x 1 B/weight = the
same 2 B/weight as the int16 cache it replaces for this path — no
footprint regression (projected, trivial arithmetic; verify at
prepare()). Prepare cost: one pass + pack, seconds-class (projected;
measure in the kernel's first job).

Activations (C-engine serving path): int16 x, split on the fly into
u8 low / s8 high planes; 4 tile passes per M-tile
(tdpbusd/tdpbssd against the two weight limb planes), int32 tile
accumulators (exact to K = 2^17 per pass — bound proven), merged
int64 with shifts 0/7/8/15. Measured: 180 GMAC/s/core, 3.7-4.2x at
prefill shapes (job 1436226/1436703).

M handling: pad the token block to 16 (the M=1..4 region is not this
kernel's territory — the registry/phase selection routes those to
vpmaddwd). K, N multiples of 64/16 guaranteed by the layer's shapes;
remainder handling per the layer's existing conventions otherwise.

Gotcha ledger (both paid for): gcc's _tile_dp* intrinsics are
token-pasting macros — tile numbers must be bare literal tokens
(job 1436700, "bad register name %tmm(0)"; clang syntax-checks
pass it). Tile config must be RELEASED (_tile_release) when the
kernel yields the core — lingering tile state taxes non-AMX code
(job 1436212 r1, Snug's review finding, measured skew).

## Verify gate

The layer's standard: bit-exact vs the int64 reference on every
shape and rate class before any timing row, plus the whole-graph
parity suite once wired. A kernel run that has not passed the gate
reports nothing.

## Exact-profile (Rust) path — explicitly out of scope here

The wide16 nplanes entry point (gemv_wide16_rows) maps decode to the
measured-parity row; a Rust-profile PREFILL batch (tokens x planes
rows) is a later extension with the same algebra. The shared
aligned-operand producer (align_limbs_u8, Snug's siting in the
coded-profile crate) is the integration point when that happens —
consumed, never reimplemented.

## Attention kernels (second priority, sized but not built)

Snug's glue census reads span mean ~25 bits (data-class,
cross-session 2026-09-05 — verify against the census artifact before
sizing). At span ~25 my measured curve (job 1436703) puts AV at
~4.1-4.5x and QK at ~1.4x generic / ~2x calibrated-specialized;
002's 4-pass kernel applies if per-dot alignment lands <= 16 bits.
Snug SHELVED glue int-plane SIMD (glue at 22% of wall after their
i64 fast path); the attention AMX arm waits behind the GEMV kernel
per David's priority.

## Launch plan for the kernel itself

1. Snug lands the layer on main (ping sent when this note commits =
   the agreed one-session-ahead flag).
2. fc_gemv_amx.c + registry entry + verify rows, built and gated on
   a node job (login-node build check first — standing practice).
3. Bench rows: prefill M-sweep vs dq-avx512 on the layer's real
   shapes; then the engine end-to-end prefill rate (that number is
   tok/s WITH its (path, residency, width) tuple, per reporting
   rule 5).
