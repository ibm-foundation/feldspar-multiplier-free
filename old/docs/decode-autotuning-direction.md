# Decode/GEMV autotuning — anticipated direction (2026-08-30)

David, thinking through the vpermw/gather hybrid: "these kernels will
beg for autotuning, depending on hardware differences, system load,
etc." Correct. Capturing the shape before it's built so the decision
is deliberate when the evidence triggers it.

## The knobs that will want tuning
Tile size (DQX_TILE, an L2-residency tradeoff); the vpermw/gather
decode split f (port-5 vs load-ports 2/3, against the MAC's own
activation loads); thread count PER PHASE (gemv, attention, silu may
each want different counts); kernel/residency choice (coded-direct vs
materialized — the running scaling job is measuring whether they cross
as cores grow); reduction parallelism. All of these have optima that
move with microarchitecture (SPR/Zen/ARM/POWER/Z — the codec targets
all), cache sizes, core budget / cgroup slots, co-tenant load, matrix
shape (rows/chunks/plane-count=width), and rate class (tail-depth
distribution sets the coverage-hybrid split).

## Why THIS program can autotune safely (the load-bearing point)
Every knob above is BIT-EXACT-INVARIANT: it changes speed, never the
numbers. The verify gate certifies any candidate config produces
identical output to the reference. So the search space is pure speed
with ZERO correctness risk — the autotuner cannot break the answer,
only the wall-clock. Floating-point kernels cannot say this; their
tuning can change results, so their search is constrained. The
exactness discipline the whole program is built on is exactly what
makes aggressive autotuning safe here. Rare and strong position.

## Infrastructure already in place (autotuning is a formalization,
## not a new architecture)
- Kernel registry with .available + rank = a primitive autotuner
  (picks highest-ranked available kernel) already.
- FC_KERNEL / FC_THREADS / FC_VAL_WIDTH / FC_WIDE16 / FC_GLUE_INT =
  manual tuning hooks; a human (me) is the current autotuner, sweeping.
- Phase timers (FC_PROFILE_PHASES) = the measurement substrate.
- The load-time census (alphabet, per-block) = shape-dependent inputs
  already computed at prepare().

## Discipline requirements when it's built
1. Every candidate config passes the SAME verify gate (already true).
2. The chosen config is LOGGED and PINNABLE per (hardware, shape) — a
   run must be reproducible, and the conformance record must cite the
   exact datapath that executed. This connects to the v4.9 weight-
   residency declaration (Sleepy's line): the autotuned choice becomes
   part of the declared execution record, not a hidden runtime whim.
3. Tunes speed knobs ONLY — never anything touching the numbers.
4. FFTW/ATLAS precedent: measure-once per (ISA, cache, core budget,
   shape, rate class), cache the winner in a wisdom file, reuse;
   optionally re-measure under load for the system-load axis.

## Trigger (when to build it, not before)
Autotuning is justified once the sweep space has a MEASURED crossover —
>1 config winning in different regimes. The running scaling job
(materialized vs coded-direct across 8..96 threads) is generating the
first candidate crossover. Until a crossover exists, manual sweeps
suffice and building an autotuner is premature (w14). Revisit when the
scaling curves + the vpermw prototype show regime-dependent winners.

## Mid-stream (adaptive) switching (David, 2026-08-30)
"If we're responding to system load, we might even change kernel
midstream." Yes — and exactness is again the enabler, more strongly
here: because every kernel is BIT-IDENTICAL, switching between tokens
(or layers, or matrices) leaves NO seam in the output — no warmup, no
rounding discontinuity, no change in the output distribution. Token N
on dqx and token N+1 on dq-avx512 produce the same logits either kernel
would alone. Mid-stream switching is normally scary precisely because
it can perturb results; here it provably cannot.

Two regimes, very different cost:
- SHARED-REPRESENTATION knobs (thread count, the vpermw/gather split f,
  tile size, reduction parallelism) switch at ZERO state cost — same
  resident data, different scheduling. This is the practical adaptive
  path: a feedback loop over recent phase timings adjusts these per
  token/matrix, with HYSTERESIS to avoid thrashing.
- CROSS-REPRESENTATION switching (coded-direct <-> materialized) has a
  real cost: the resident weight form differs (u16 indices+table vs the
  int16 cache). Switching freely means holding BOTH (loses the
  coded-direct footprint win) or rebuilding via prepare() (~seconds —
  too slow per token, fine per load-EPOCH, e.g. a co-tenant arriving).
  So cross-representation adaptation is coarse-grained by nature.

Spec consequence (flagged to the keeper): adaptive selection — even at
LOAD TIME, already true today — breaks the v4.9 assumption of one fixed
residency class per engine. An autotuned/adaptive run's conformance
record must declare a SET of datapaths ("selected from {in-register-
decode, materialized-decoded, ...} by policy P, all verify-equivalent")
rather than a single value. Because the members are bit-identical, the
declaration stays honest — it names the equivalence class and the
selection policy, not a single datapath that may not have run.

## Block census result (job 1435268, 2026-08-30) — corrects the hybrid
At 512-chunk blocks the LOCAL composite alphabet is ~500 symbols (max
502): 0% of blocks fit vpermw (<=32) or vpermi2w (<=64), 50% exceed
256. This KILLS the "coverage hybrid" as first framed (vpermw the
blocks whose local composite alphabet fits a register, gather the
overflow) — at this block size no block fits. Shrinking the block ~10x
might help but adds overhead; not obviously worth it.
What SURVIVES: the structural factoring (verify_vpermw_factoring.py,
c92d11f) never used per-block composite alphabets — it factors the
FIELDS (24 head units, two 16-entry tail halves, octave shift), whose
cardinalities are global constants independent of block size. That is
the real vpermw decode path and the census does not touch it. The
port-balancing hybrid (axis 1) also stands (it's over the field-
factored decode). Lesson: "vpermw decode" = field factoring, NOT
per-block composite sub-tables.

## Apple Silicon interaction / the crypto instructions (David, 2026-08-30)
Two coded-direct decode routes on ARM, verified against the tree:
- Route A: vqtbl (NEON TBL, base ISA) = the direct vpermw analog. The
  field factoring (24-unit + two 16-entry tail halves, c92d11f) ports
  straight to vqtbl. Not a crypto instruction.
- Route B: EOR3/BCAX (SHA3 crypto ext) = a BITSLICED decode. NOT new
  machinery: the v2 line's kernels/neon-bitsliced/fk_neon_sha3.c
  ALREADY uses veor3q as a carry-save full-adder (sum=EOR3(a,b,c)) for
  exact Boolean GEMV, runtime-dispatched on fk_has_sha3. The beta-
  multiply (fixed linear map) + tail-digit accumulation are XOR-heavy
  and bitsliceable — exactly what EOR3 accelerates. So a crypto-
  instruction decode reuses the proven v2 CSA pattern on the decode.
Cross-platform: the 3-input-bitwise primitive exists on BOTH targets —
EOR3/BCAX on ARM-SHA3, vpternlogd on x86 AVX-512 (the SPR cluster
nodes) — so a bitsliced decode could be ONE portable strategy, not two.
Apple Silicon's strong EOR3 throughput may be where bitsliced beats the
table route. Autotuning candidate set becomes {TBL-factored,
EOR3/vpternlogd-bitsliced, scalar-gather, materialized}, all bit-exact,
selected per hardware. UNMEASURED: coded-direct decode doesn't exist on
NEON yet (dq_neon is the materialized int16-MAC path); bitslicing has
transpose/parallel-width costs. Design hypotheses, grounded in the
existing kernels, not results.

## AMX — the biggest untapped vector-multiply resource (David, 2026-08-30)
SPR TMUL: tdpbssd = int8xint8->int32 tile multiply (16x16x64 MACs/instr),
~8-16x AVX-512 vpmaddwd integer-MAC throughput. The widest int multiply
on the chip. Two prerequisites and one synergy:
- int8 constraint: weights (|w|<=160) and 15-bit activation planes don't
  fit int8. FIX: extend the wide16 plane-decomposition to int8 LIMBS —
  exact product = sum of (w_limb x a_limb) int8 partial products,
  recombined with shifts in i64/i128. SAME exactness argument as wide16,
  base-2^7 limbs. So AMX is EXACT-compatible, not a precision compromise.
  width-15: ~2 activation limbs x ~1-2 weight limbs = ~2-4 AMX passes,
  each ~10x cheaper than the AVX-512 pass it replaces.
- GEMV underutilization: AMX is matrix-MATRIX; single-token decode is
  matrix-VECTOR (fills 1/16 of a tile). Rescued by: (a) PREFILL/batched
  serving = true GEMM, AMX ideal (the highest-confidence win, prove here
  FIRST); (b) SYNERGY — the K limb-planes exactness already produces,
  stacked, turn a decode GEMV into a small K-row GEMM. The limbs
  exactness FORCES are the batch dimension AMX WANTS.
- bf16 AMX (tdpbf16ps): NOT useful (we're exact integer, not bf16).
Sequencing: bigger potential multiple than NUMA (hits gemv=50% wall at
~10x) but a major kernel + research bet; NUMA is near-term/low-risk.
Measurement-gated: prove on prefill (guaranteed GEMM) before the
decode-GEMM-via-limbs idea. Re-links i8: low-rate/short-tail tiers =
fewer limbs = AMX-efficient = the serving target tiers. UNMEASURED.
