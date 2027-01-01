# Apple-silicon serving — state of play and levers (2026-09-05, Hearty)

Charge (David, 2026-09-05, to this session): accelerate inference on
Apple silicon, using any resources available, PROVIDED the entire
thing stays bit-exact. This note is the assessment; nothing here is a
measured model result and the leaderboard is untouched.

## Hardware on hand (measured, sysctl on the laptop, 2026-09-05)

- Apple M3: 4 P-cores + 4 E-cores, 16 GiB unified RAM, **9.1 GiB free
  disk** (tight — sizes every plan below).
- `FEAT_DotProd=1` (SDOT), **`FEAT_I8MM=1`** (SMMLA: int8→int32 matrix
  multiply-accumulate instruction), `FEAT_SME=0` — so this is the
  pre-M4 generation whose big matrix unit is the undocumented AMX
  coprocessor, reachable through Accelerate.
- Memory bandwidth ~100 GB/s (Apple's published figure for base M3;
  not measured here — labeled projected wherever used).

This is the only Apple silicon the program has. Resource question for
David at the end.

## What already exists (committed artifacts only)

- **dq-neon** — fastest local kernel: ~0.35 ms on a 2048² coded GEMV
  (kernels/gemv/DESIGN.md table; snug 002 RESULTS), engine decode
  830–850 tok/s at TOY scale (4-layer synthetic, random weights —
  plumbing numbers, no quality claim). But it is the MATERIALIZED
  path: serves from a decoded int16 cache, ~2 B/weight.
- **dq-metal** — exact, but loses ~8x to dq-neon at engine scale from
  synchronous per-matrix dispatch; batched/async dispatch is recorded
  kernel debt (snug 002).
- **Coded-direct (dqx, ~0.5 B/weight u16 index stream)** — the honest
  serve-the-format path; today `portable+avx2` with an avx512 member.
  **No NEON member exists** (noted in
  docs/decode-autotuning-direction.md, "Apple Silicon interaction").
- **Layer-major lm_prefill** (Ardent 006, main): 1.74x from structure
  alone on ANY kernel, times the tile-kernel multiplier on top
  (12.3x total with SPR-AMX, fp32-attention C-core vehicle). The
  exact-serving-line port is the Ardent handoff's owed item — still
  unowned; this line reuses the pattern via main only.
- **Exact serving line reference** (Snug, SPR): 6.9 tok/s decode at 32
  threads, width 15, align_once, attention exact (job 1436376).

## Why Apple silicon is where the codec's serve-time story pays

On SPR, coded-direct beat materialized by only ~3% — the GEMV was
compute-bound, so the 4x traffic cut bought core-scaling headroom, not
wall-clock (D10 update, 2026-09-05). On the M3 the regime should flip.
Arithmetic, all **projected**, 3B params, ~100 GB/s:

| residency | weight traffic/token | decode ceiling | fits in 16 GiB? |
|---|---|---|---|
| fp32 reference | ~12 GB | ~8 tok/s | NO |
| materialized int16 (dq-neon today) | ~6 GB | ~16 tok/s | marginal (+KV, +OS) |
| coded-direct u16 (~0.5 B/w) | ~1.5 GB | ~66 tok/s | yes (~2 GiB) |

On Apple hardware coded-direct is not a headroom story: it is both the
speed ceiling and the fits-at-all condition. This is the natural test
bench for D10's re-couple hypothesis ("lower rate tiers serve faster"),
and it is literally the program's CPU-first/edge north-star hardware.

## Levers, ranked (each names its decision — r7)

1. **NEON coded-direct decode kernel (dqx-neon).** Decode here means
   u16 symbol index → i16 table value; AVX-512 does vpermw/gather.
   **NEON has no gather** — the load-bearing unknown is whether scalar
   table loads (~3 loads/cycle on M3) keep pace with the NEON MAC.
   Probe first (r19): a table-lookup-throughput microbench decides the
   design (sub-tables vs limb-plane decode vs scalar loads) before the
   kernel is written. Design inputs from Snug's committed artifacts
   (verified present, 2026-09-05): the decode FIELD-FACTORS into a
   24-unit permute + two 16-entry tail permutes + a free octave shift
   (`reference/v3/verify_vpermw_factoring.py`) — small enough to map
   to `vqtbl` register tables even though the GLOBAL alphabet is
   9.3–10k symbols (u16 census, job 1229393); and the v2 line's
   `fk_neon_sha3.c` already uses `veor3q` as a CSA full-adder if a
   bitsliced decode route is ever needed. Also relevant: Snug's
   AMX-decode null result (main 4e47cc8) — matrix units TIE optimized
   wide16 at decode's small M, so decode speed on M3 is expected to be
   bandwidth + core-scaling, not the matrix unit (SMMLA's case is
   prefill). Decision informed: does coded-direct WIN when
   the hardware is bandwidth-thin (D10 re-couple; D-snug-4 extended to
   the edge target). Verify-gated bit-exact like every kernel.
2. **i8mm/SMMLA batch GEMM for prefill** — the Apple analog of the
   proven SPR dq-amx pattern: same base-2^7 limb-plane decomposition,
   exact i8×i8→i32; SMMLA does 32 int8 MACs/instruction vs SDOT's 16.
   Reuses the lm_prefill layer-major wiring from main. Decision: does
   the AMX-line prefill win transfer to Apple silicon; where is the
   AMX-style M-crossover for SMMLA (SPR's was M≥8; SMMLA's smaller
   tile may cross lower, possibly helping small-batch decode).
3. **Threading on 4P (+4E).** The known per-token-barrier weaknesses
   get WORSE with heterogeneous cores (E-core stragglers at a
   barrier). Persistent workers/work-stealing, not pin/spin (Snug's
   measured pin/spin regression). Modest (≤2x), composes with 1–2.
4. **Metal integer GEMM for prefill** (pay down the async/batched
   dispatch debt): int32 GPU arithmetic is exact; the GPU shares the
   same ~100 GB/s so the DECODE ceiling doesn't move, but prefill is
   compute-bound and the GPU adds ALUs. Queued behind 2 unless SMMLA
   prefill disappoints.
5. **FLAGGED FOR DAVID'S RULING, not built: exact-in-fp32 limbs.**
   The documented route to the M3's AMX coprocessor is Accelerate's
   fp32 GEMM. With limbs sized so every product and every partial sum
   stays < 2^24 (e.g. 7-bit × 6-bit limbs at K=2048), every fp32
   operation is EXACT — no rounding anywhere, therefore
   order-independent and bit-exact integer arithmetic executed on fp
   hardware, verify-gateable like any kernel. Likely the highest raw
   GEMM throughput on the machine. But the standing rule is **no
   floating point without David's explicit permission**, and this is
   fp hardware even though the algebra is provably exact. Presented,
   not assumed. (Same construction would apply to Metal
   simdgroup_matrix.) TWO CAVEATS (Wry's review, 2026-09-05): the
   analytic no-rounding bound covers direct-summation algorithms
   only — a library GEMM switching to a Strassen-class algorithm at
   some shape forms intermediate sums outside the operand bounds and
   could round while still being "fp32"; therefore the PER-SHAPE
   verify gate is LOAD-BEARING for library GEMMs, never
   belt-and-suspenders — do not relax it citing the algebra. And the
   construction does NOT port to CUDA tensor cores (no true-fp32 MMA
   there; TF32 truncates operand mantissas) — the GPU lane's
   exactness mechanism is int8 IMMA with int32 accumulate instead;
   same limb interface, different per-device exactness arguments,
   deliberately NOT unified.
6. **Not recommended as a line: the undocumented Apple-AMX ISA**
   (corsix encodings; int16 MACs, exact). Unsupported, unverified on
   M3, breakable by macOS updates — and lever 5 reaches the same
   silicon through a supported API. Shelved (w13) with revival
   conditions: David wants the probe anyway, or lever 5 is refused
   AND SMMLA prefill under-delivers.

## Two rulings owed by David before measurement starts

**RULED (David, 2026-09-05, same day — ledger D-hearty-1):**
"Microbenching on the laptop is ok. Exact fp is OK, if verified. I
can move work to an M3 Max, just not right now." Read conservatively:
kernel microbenches on synthetic fixtures are granted; the
one-gate-window 3B model run below is NOT yet granted (ask again when
reached); exact-in-fp32 is granted conditional on per-use bit-exact
verification; M3 Max later. The original asks are kept below for the
record.

1. **Laptop-measurement carve-out.** The standing rule (stated twice,
   angrily) is NO model workloads on the laptop — but the laptop is
   the only Apple silicon. Proposed scope: kernel microbenches +
   format-level selftests on synthetic fixtures (already allowed)
   PLUS, per Apple measurement, ONE 511-token gate window on the 3B
   coded-direct container (~2 GiB RAM, ~1.9 GB disk, minutes of
   runtime, paired A/B invocations with system load noted — the local
   timing-noise lesson). Nothing bigger; no evals, no training.
   AWAITING DAVID'S WORD; until then this line runs nothing
   model-scale locally.
2. **Whether lever 5 (exact-in-fp32) may be built at all.**

**Resource question (the "any resources available" clause):** is a
bigger Apple machine reachable — M3/M4 Max class is 400–546 GB/s and
64–128 GB unified? Every ceiling above scales ~linearly with
bandwidth, and the 16 GiB / 9 GiB-free M3 caps model scale at ~3B
regardless of kernel quality.

## Sequencing (pending the rulings)

1. Probe: NEON table-lookup throughput microbench (synthetic — no
   ruling needed) → decides the dqx-neon decode design.
2. Probe: SMMLA vs SDOT vs dq-neon on a real coded 2048² matrix
   (synthetic fixtures, kernel-level).
3. With carve-out: dqx-neon in the engine, one gate window → the first
   honest Apple-silicon 3B tok/s row (leaderboard, tuple-complete:
   path/residency/width named, attention treatment declared).
4. SMMLA prefill via lm_prefill wiring; then threading; then Metal.

Scope note: everything above is bit-exact; most of it is NOT
multiplier-free (dequant/int-multiply is conformant and forfeits only
the mf claim — reporting rule 4). Declared per kernel, as always.

Lane boundaries: Snug's profile-core seam (profile.rs dot_dy/av_sum)
untouched; Wry owns GPU/CUDA; the Ardent handoff's exact-line
lm_prefill port remains unowned by either new line.
