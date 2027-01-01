# Exact hardware lowerings of fcs containers — census + design sketch

2026-09-05, Great (claude/culture-larql-insights-696b03). Informs
ledger D-great-3 (open; David's steer 2026-09-05: "If we can be
significantly faster than the status quo somehow on GPU, I would take
that win. Even better if exact"). Written for internal use and as a
draft brief for Daniel Weidele's IBM Z line (zmain) — David decides
whether/when it travels.

**Authority labels (r27/r3).** The fcs-side facts are MEASURED
(codebook enumeration, `tools/ptq/lowering_census.py`, commit
fe58634). The hardware facts are FROM PUBLISHED SPECS, RECALLED —
each carries a verify-item; none is load-bearing until verified
against vendor documentation or, for Z, Daniel's artifacts. Speed is
NOT claimed anywhere in this note: "faster" becomes a claim only as a
measured tok/s (or prefill throughput) against a named status-quo
baseline (D-great-3 gate 3).

## 1. The measured fact

Every fcs codebook value is an exact dyadic rational `odd × 2^e`, and
the census over all rate-class codebooks (menu 0) gives:

| class | codes | distinct \|values\| | max odd part | E2M1-shaped odds ({1,3}) | fp8 E4M3 value-exact | fp16 value-exact |
|---|---|---|---|---|---|---|
| C0- | 97 | 5 | 1 | YES | YES | YES |
| C0 | 193 | 5 | 1 | YES | YES | YES |
| C1 | 769 | 11 | 3 | YES | YES | YES |
| C2 | 3,073 | 20 | 7 | no | YES | YES |
| C3 | 12,289 | 27 | 9 | no | YES | YES |
| C4 | 49,153 | 42 | 15 | no | YES | YES |

(All measured. Per-row scales are pow2 and fold exactly into any
format's block/tensor scale.)

Max odd part anywhere is 15 — i.e. every fcs value ever stored fits a
4-bit significand. This makes fcs values exactly representable in
every deployed narrow-float matmul format we know of, and makes the
DEEP classes (C0-/C0/C1: odd parts {1,3}) shaped like NVFP4's E2M1
value set specifically. Deep-rate containers are dominated by exactly
those classes (e.g. the 2026-09-05 rdprof19 conversion allocated
C0-:5599 / C0:549 / C1:1478 rows with 566 rows above C1 — in-run log,
job 1433821).

## 2. The design shape (one design, several ISAs)

Storage is always fcs bytes (1.9–4.3 bpw read from memory); execution
lowers decoded values into a hardware matmul format. The lowering
has two lanes per tensor (or per row-group):

- **Exact-integer lane** (deep classes): aligned values are small
  integers; integer MMA with wide integer accumulate is bit-exact by
  construction. This is the same int-plane formulation as the H100
  integer-GEMV line (D-snug-4 work).
- **Value-exact float lane** (all classes): values carried exactly in
  the float format; products are exact small dyadics; whether the
  ACCUMULATION is exact depends on the unit's accumulator semantics
  vs realized magnitudes — certified per tensor by a bounds check
  (the spec v4.8 reduction-semantics question), else the run is a
  DECLARED non-bit-exact variant whose fidelity is measured composed
  (never projected from per-weight error; composition findings via
  the 2026-09-05 larql ingest). Either way `multiplier_free` is
  forfeited — that is a claim change, not a correctness change
  (dequant is spec-sanctioned; snapping is not involved in any exact
  lane).

Per target:

| target | carrier | exactness story | verify-items (recalled facts to pin) |
|---|---|---|---|
| H100 (have) | fp8 E4M3 MMA, fp32 accumulate | values exact for ALL classes; GEMM exact iff accumulate bounds pass per tensor | E4M3 MMA accumulate width/order; fp8 MMA throughput vs fp16 |
| Blackwell | NVFP4 (E2M1 × E4M3 block scale) | C0-/C0/C1 exact IF realized 16-value block octave spread fits E2M1's window (4 octaves for odd=1) — gate 1b census on real containers; higher classes go the fp8/fp16 lane | E2M1 block scale mechanics; NVFP4 MMA accumulate semantics |
| Telum (z16) NNPA | DLFloat16 (1/6/9) via zDNN | values exact for ALL classes with ~6 significand bits to spare; accumulation fixed-function → likely declared-variant lane unless semantics pin down | dlfloat16 accumulator precision/order (Daniel/zDNN docs) |
| Telum II (z17) NNPA | int8 lane | deep classes as aligned small integers (C1-and-below within ±127 under realistic per-tensor spreads — same census math as gate 1b); IF int8 accumulates in int32, the deep-rate bulk is certifiably exact on Z | Telum II NNPA int8 accumulate width; how scales enter zDNN int8 ops |
| Spyre | fp16 / int8 / int4 (recalled) | fp16 lane value-exact for all classes; int lanes as Telum II | supported dtypes + accumulate semantics (Daniel) |

## 3. What is different on Z (vs GPU in-register dequant)

NNPA is invoked through zDNN on stickified tensors in memory — there
is no in-register expand inside the MMA pipeline. The lowering
materializes tiles: fcs bytes in DRAM, tile-wise decode into
cache-resident lowered buffers, NNPA calls on those. Whether the fcs
bandwidth advantage survives depends on tile reuse (prefill/batch) or
decode-rate dequant keeping up per token — a measured question on
Telum's cache hierarchy, not an architectural yes/no. The Xeon
writeside in Daniel's hybrid may also be where decode lives, with
NNPA taking the batched matmuls.

## 4. Gates (as recorded in D-great-3)

1. **(done)** Value census — this note's §1.
1b. Realized-block census over actual containers (which tensors/rows
   pass E2M1 block windows and int8 alignment) — cheap, offline, on
   the 2026-09-05 mup containers when they land.
2. Composed fidelity of any declared (non-bit-exact) variant on the
   q-bank/gate harness — one scoring job per variant, harness exists.
3. Measured throughput vs named status-quo baselines (GPU: NVFP4- or
   bf16-native serving of the same model; Z: Daniel's current zmain
   serving path). Only gate 3 can mint the words "faster".

## 5. Asks (if this travels to Daniel)

Two facts from his side pin the Z lanes: (a) Telum II NNPA int8
accumulator width (int32?), (b) dlfloat16 accumulation
precision/order in zDNN matmul. With (a) confirmed as int32, the
deep-rate bulk of an fcs container runs certifiably bit-exact on
Telum II NNPA — storage at ~2 bpw, execution on the AI unit — which
would be the cleanest exact fast path on the mainframe.

**Runnable probe: `tools/z/nnpa_lowering_probe.c`** — a small zDNN C
program that answers both empirically, no vendor docs needed: P1
round-trips all 42 fcs codebook magnitudes through DLFLOAT16
stickification (bit-exact expected), P2 measures the matmul
accumulator's significand width directly (dot products of
[2^p, 1, …, 1], sweep p: ~10 bits ⇒ dlfloat16 accumulate, ~24 ⇒
fp32), P3 corroborates via order sensitivity, P4 (Telum II) checks
int8 accumulation past 2^20 for the exact-integer lane. Written
against the public zDNN API from recall — signatures may need
touch-ups against his zdnn.h; the probe intents and exact expected
values are the substance. `cc -O2 -o nnpa_probe nnpa_lowering_probe.c
-lzdnn`.
