# codec-vehicle — engine design spec (exercises the codec as GEMV sweeps)

**Spec of record:** Feldspar codec spec v4.4 (§5 row/chunk layout incl. the
packed stream, §6 rate classes C0−…C4, §8 datapath, §11.3 conformance
declaration). **Status:** v1.0, 2026-08-16. This engine is the C-side
proof that the serialized format decodes and executes exactly; it is a
**codec vehicle, not a language model** — one "token" is one tensor GEMV
sweep on deterministic integer activations, and its tok/s is GEMV
throughput, declared as such.

## 1. Claim class and declaration (as compiled)

`fc_conformance fs3_conformance` in `codec_vehicle.c` (printed by the bench
harness; an engine without it reports UNDECLARED):

- codec_read: real `.fs3` streams, minors 0/1/2 (legacy, per-row class,
  packed), all 10 rate classes, glue pairs, `fsc` container manifest (legacy `fs3c` read-only)
  with X1 record; declared-fp32 sidecars are reported and skipped.
- strategy: **ladder-select-add**, version v3.1-r1.
- weight path / activation path: exact (integer lattice in, exact ladder).
- bit_exact: yes — selftest against Python-reference golden vectors
  (`fs3_golden.h`, `fs3_stream_golden.h`, GENERATED, never edited).
- attention: NONE — no LM graph in this engine (typed
  `fs3_attn_conformance`: qk/av/kv = FS3_ATTN_NONE, mf_covers_attn = 0).
- multiplier_free: yes for the weight GEMV path (select, add, subtract,
  shift, compare only; the selftest oracle multiplies but is scaffolding).

Claim class: **weights-only**, kernel scope. It claims nothing about
attention, embeddings, or end-to-end LM quality.

## 2. What is pinned (normative inputs it consumes)

- Codeword denotation V(t,u,d) and digit set per codec §4; ladder
  `y[m] = β̄^m x` for m = 0..t+T ≤ 5 (`FS3_LADDER_LEVELS` = 6, `FS3_MAX_T`
  = 4, v4.1 ladder). Two adds + two subs per level.
- Per-chunk inner product as select-add against ladder levels; result
  doubled (`2·<V,x>`) so half-integer units stay exact; the `>>1` belongs
  to the row-exponent epilogue; `<<(e+o)` binade shift.
- Stream layout per §5 (v4.2): 5-bit ZERO|unit+1 lead field, octave 2b,
  twist 1b where the class's twist is free, 2b per tail digit; glued
  pairs lead with both 5-bit fields, then the shared digit. Legacy minors
  0/1 (separate zero flag) still read.
- Accumulators int64 (conservative until the G4 range gate closes — a
  spec item, not an engine choice).

## 3. What is NOT decided here

Rounding/scaling of activations into the integer lattice, the residual
stream format, and any nonlinearity — those belong to the LM engine
(`runtime/engines/llama`, its own DESIGN.md, claim rungs P1–P3). This
engine's activations are deterministic test vectors.

## 4. Verification

`make test` in this directory: `fs3_selftest` = golden vectors + 100k
random symbols against an integer-quaternion oracle, plus every stream in
`fs3_stream_golden.h` (11 packed + 3 legacy, all classes) parsed and
GEMV-matched against the Python reference — PASS bit-exact required
before any commit that touches `fs3_read.c`, `fs3_kernel.c`, or the
golden generators. The Python side regenerates the goldens
(`reference/v3/gen_golden.py`, `gen_stream_golden.py`) — normative
vectors are generated from the reference implementation, never
hand-transcribed.

## 5. Known limits / debt

- No LM graph (by design; see the llama engine).
- int64 accumulators pending G4.
- Throughput numbers from this engine are GEMV numbers and must be quoted
  with that label; never as LM decode speed.
