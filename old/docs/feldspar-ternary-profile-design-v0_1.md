# Feldspar ternary tensor-class profile — design note v0.1 (as implemented)

2026-08-19 (amended 2026-08-23 at the merge with main: the spec moved
to v4.5 then v4.6 in the meantime — §1's scalar-grid sentence is
unchanged, so §2.1's analysis stands and the drafted amendment in §7 now
targets **v4.7**; version-specific citations below are as of v4.4 and
marked where v4.6 differs) · session `ternary-profile` · implements David's
"Feldspar Ternary Profile, design proposal v0.1" (ingest 2026-08-19,
filed at `ingest/processed/ternary-profile-proposal-v0.1.pdf`) against
**codec spec v4.4** (the proposal is written in v3.2 vocabulary; every
mapping to v4.4 is stated below). This note is the `design=` document
for every piece of software that carries the profile (spec/conformance.map).

## 0. What was built, in one paragraph

A weight is a depth-*d* signed-digit string over base 2 with a per-row
power-of-two scale, `w = 2^e · Σ_{k=1..d} t_k 2^(1−k)`, `t_k ∈ {−1,0,+1}`,
serialized in non-adjacent form (NAF), five trits per byte, plane-major.
Two rate classes, **T1** (d = 1, plain ternary) and **T2** (one half-pitch
refinement plane), are appended to the class table with serialization ids
10 and 11; the per-row class byte the stream already carries is the
per-row depth class. Everything else is the machinery that already exists:
the same `.fs3` header, the same container manifest (the class field
takes T1/T2), the same chunk-of-four symbol unit (a ternary chunk symbol
is four trit strings, so every chunk-generic consumer — exact argmin
projector, GPTQ column feedback, per-row rate-distortion allocator, QAT
STE, drift moves, class census — reaches the ternary classes with no
structural change), the same C stream reader (a plane-major body behind
the same header), the same kernel layer (a second weight code,
`FC_CODE_TRIT`, three sign-select-add kernels, refused for the other
code's matrices and vice versa), the same LM loaders (the C core binds
both codes in one model; the Rust core refuses ternary streams
explicitly — owed), and a third code space in the drift engine
(`TernaryPlanes`, sibling of `IntGrid`). Gate **G-T1 (exactness) is
MEASURED and PASSES** end to end (§5). Gates G-T2/G-T3/G-T4 are
pre-registered and NOT RUN (§6).

## 1. Where the profile lives

| piece | path | what it pins |
|---|---|---|
| reference | `reference/v3/fspec3/ternary.py` (+ `rateclass.py` T1/T2, `stream.py` plane-major body, `codeword.value_f` dispatch, `encode.enumerate_codebook` branch) | digit alphabet, NAF canonical form + refusal, chunk codebook (81 / 625), 5-trits/byte packing, plane-major body, plane-drop truncation, rate figures |
| reference tests | `reference/v3/tests/test_ternary.py` (11 tests) | round-trip identity on the depth ladder, per-row depth mixing, one-family-per-stream, NAF uniqueness and bounded carry, prefix truncation, fast/reference encoder agreement, rate figures, container manifest |
| goldens | `reference/v3/gen_stream_golden.py` → `runtime/codec/fs3_stream_golden.h` (T1, T2, T2-mixed) | Python→C parity vectors, GENERATED never hand-edited |
| C codec | `runtime/codec/fs3_read.{h,c}` (class table 12 entries, `fs3_stream` trailing trit fields, `fs3_trit_row`), `fs3_kernel.{h,c}` (`fs3_trit_table`, `fs3_trit_row_dot2`), `tests/fs3_selftest.c` | reader validates class family, trit bytes ≤ 242, NAF; the trit reference datapath |
| kernel layer | `runtime/kernels/gemv/fc_gemv.h` (`fc_code`, `fc_trit_mat`, `fc_kctx_new_trit`, `fc_kernel_select_code`), `fc_registry.c`, `fc_gemv_trit.c`, `fc_gemv_trit_simd.c`, `fc_gemv_test.c` T5–T7, `Makefile` (portability), `DESIGN.md` §10 | three kernels `trit-ref` / `trit-sa` / `trit-neon`, family `ternary-select-add`, multiplier_free = yes; cross-code refusal |
| LM core (C) | `runtime/lm/lm_model.c`, `lm.h` (`lm_kernel_trit`, `lm_n_ternary`), engines `llama.c` / `mup.c` (conformance record names both datapaths), `test_suite.sh`, `test_reference.sh` | one model, two weight codes; kernel parity + Python-reference parity on a mixed fixture |
| LM core (Rust) | `runtime/lm-rs/src/ffi.rs` (FcTritMat mirror + externs), `lib.rs` (load_cmat/table/rebind/parity bind trit kernels; `lm_kernel_trit`/`lm_n_ternary` exported), `exact.rs` (exact ternary decode) | MEASURED PASS, the cluster job 1094851 (6/6 stages incl. rust==c bitwise cross-core) |
| codec vehicle | `runtime/engines/codec-vehicle/fs3_hooks.c` | GEMV sweep over ternary streams via the trit reference |
| PTQ | `tools/ptq/gpu_ptq_search.py` (`P2_RC=T1|T2`, `P2_RD_CLASSES=T1,T2`, `P2_TRITS=1` for the reference-GPTQ ternary control), `class_census.py`, `make_test_container.py --ternary` | the RD allocator is the rate-matching mechanism; textbook ternary control |
| QAT / drift (LM) | `tools/qat/qat_incodec.py` (unchanged: chunk-generic), `tools/qat/stencil.py` (ternary move menu = per-plane trit edits) | STE projector = exact argmin over the ternary chunk codebook; drift moves stay in the NAF set |
| drift engine (flow) | `flow/drift_engine.py` `TernaryPlanes`, `flow_harness.py` (`cfg["space"]`, `ternary_arms()`), `test_drift_engine.py`, `DRIFT-ENGINE-SPEC.md` §6b | the CodeSpace sibling of IntGrid; plane-drop anneal; SSE-optimal exponent init |

> **2026-08-23, later:** v4.7 is NORMATIVE on main (keeper commit, PR
> #33): the profile is §6.1 (`\label{sec:ternary}`), T1/T2 streams are
> CONFORMANT, NAF stays pinned with the ±3/2 value set recorded as a
> named future class, and the width-vector orthogonality of §2.3 below
> is now normative. §2.1's conflict analysis and §7's draft are kept as
> the historical record of how the amendment was arrived at; cite
> **v4.7 §6.1**, not this note, for conformance.

## 2. Decisions taken against the spec (v4.4) — and what is owed

**2.1 The spec conflict, stated plainly.** v4.4 §1 (:93–101) says a
weight representation "whose codeword set is a scalar grid … [is]
non-conformant", and §1 (:52–60) makes the claim-class ladder "the ONLY
declared choice the document admits". A ternary weight code is a scalar
grid. So under the v4.4 text as written, **a T1/T2 stream is a
non-conformant weight representation** — the profile is a
_proposed tensor-class profile_ (the hook the spec itself leaves at §6
:333, "deeper block codes … MAY be defined by a future tensor-class
profile"), and it needs a spec revision to be conformant. This session
did NOT edit the spec (keeper rule: tex edits and version bumps only on
David's explicit go); the code is annotated in `spec/conformance.map` as
conforming to the current spec *plus this note*, and the amendment text
is drafted in §7 for David's go. **Recommendation:** the next minor
(v4.7 as of 2026-08-23), additive (new class ids and a plane-major body
behind the same header, old streams unchanged = the v4.1/v4.2 precedent,
not a codec-major event). (2026-08-23: v4.6 added a scalar-grid
carve-out for exact-integer *transport* of coded-datapath values — it
explicitly does not cover weight codeword sets, so the conflict stands.)

**2.2 "Profile" is a taken word.** In v4.4 a *profile* is a claim class
(the §12–§16 integer inference profile). This is a *tensor-class
profile* (weights only) — the spec's own phrase. Files, kernels and
classes are named "ternary" / T1 / T2; the word "profile" appears only in
prose with "tensor-class" attached.

**2.3 The activation side.** The proposal says activations, KV, scores
and softmax "remain governed by the v3.2 integer inference profile". In
v4.4 that is §12–§16, draft-normative, unclaimable until Appendix B is
issued; the engines here run under the *weights-only* claim class with a
declared per-vector pow2 activation grid, exactly as for the Hurwitz
classes. Nothing about attention changes; every engine record states its
attention treatment as before (typed X1 record). The multiplier-free
claim covers the ternary weight matmuls (all three trit kernels are
select/and/add only) and does not extend to attention while the softmax
is fp — same sentence as for the Hurwitz classes.

**2.4 Chunk of four.** The whole stack is organized per chunk of four
weights; the ternary chunk symbol is four trit strings and the header's
`chunks_per_row` field keeps its meaning (`cols % 4 == 0`, as for every
class). This is what makes "existing seam" true rather than claimed.

**2.5 NAF at depth 2 leaves values on the table — recorded, not
changed.** With NAF canonical form and `w = Σ t_k 2^(1−k)`, the depth-2
value set is {0, ±½, ±1} — five values in 3.2 bits of payload; `(1,1)` =
3/2 and `(1,−1)` = ½ = `(0,1)` are excluded, and the reference REFUSES
(never rounds) a redundant string whose value does not fit the depth
(`to_naf`). This is exactly what the proposal specifies (§2.1, "NAF is
the unique canonical representative for d ≥ 2") and the zero-trit skip it
prices comes from it, so it is implemented as written. **Flag for
David:** an alternative canonical rule (e.g. "no (±1,∓1) pairs", 7 values
including ±3/2 in the same 3.2 bits) would be strictly more expressive at
identical serialized rate; changing it is a one-line change in
`ternary.py` + `TernaryPlanes.naf_bound` and would need the proposal
amended. Not done.

**2.6 Per-row byte padding inside a plane.** Each row's trit run is
padded to a byte within each plane (≤ 4 trits per row per plane, 0.4% at
width 2048); this buys row addressability inside a plane, which the
threaded row-split GEMV contract needs, and rate accounting is bytes on
disk so it is measured (§2.2 rate figures below), never hidden.

**2.7 Doubled integer convention, depth ≤ 2 in C.** Like
`fs3_chunk_dot2` (2·⟨V,x⟩), the trit datapath accumulates
`acc2 = Σ x (2 t1 + t2)`, so the LM loaders' `rscale = ldexp(0.5, e)`
epilogue serves both codes unchanged. That convention is integer only to
depth 2, so the C side pins `FS3_TRIT_MAX_DEPTH = 2` (the proposal's
table stops at d = 2; the Python reference is written for general d and
adding T3 would be one class-table line plus lifting the cap).

**2.8 Class ids appended, one family per stream.** T1 = 10, T2 = 11 (v4.1
precedent: never renumber). A stream is one family; a Hurwitz class byte
inside a ternary stream or vice versa is rejected by both readers, and
the PTQ allocator refuses a mixed `P2_RD_CLASSES` list.

**2.9 Row scale for ternary: SSE-optimal exponent search, no operating
constant.** The reference encoder searches the exponent (encode_rows'
rule); `TernaryPlanes.init_scale_exp` does the same. The proposal's note
that "the c = 0.5 operating constant must be re-fit" is therefore moot
for init here — the c-style rule lives on the v2 sliding-window line, not in
fspec3. Whether a flat constant beats the search *end-to-end after
training* (the gold-pipeline finding on the 48-cell code) is a QAT-era
measurement, listed as owed.

**2.10 Naming.** No version in any name (T1/T2 name depth, not a spec
major); `fc_*` in the kernel layer, `fs3_*` only where it names the
stream format.

## 3. Rate figures (per weight)

| configuration | payload (serialized) | enumerative | effective, bytes on disk at width 2048 (incl. 2 row-header bytes; excl. stream header) |
|---|---|---|---|
| T1 uniform | 1.600 | log₂3 = 1.585 | **1.609** (proposal: ≈1.61) |
| T2 uniform | 3.200 | log₂5 = 2.322 | **3.211** (proposal: ≈3.21) |
| T2 with per-row T1 (allocator) | 1.6–3.2 | — | between; the allocator's target |

`fspec3.ternary.effective_bpw` computes the bytes-on-disk figure; the
tests pin the two uniform points. The RD allocator prices classes in
enumerative bits per chunk (T1 6.34, T2 9.29 next to C0- 6.60 … C4
15.59); the reported rate is always bytes on disk. The optional lossless
layer (zero-run coding over trit planes) is NOT implemented, per the
proposal's exclusion from the control arm.

## 4. Conformance matrix — the proposal's §4, as it actually stands

| subsystem | proposal said | status here |
|---|---|---|
| container / descriptor | existing seam | **DONE** — same manifest; class field takes T1/T2; verified by test + C loader |
| stream reader (C) | (implied) | **DONE** — plane-major body behind the same header, validated (family, byte range, NAF), 3 golden streams Python↔C bit-exact |
| drift engine | existing seam: one new CodeSpace `TernaryPlanes` | **DONE in flow** (`drift_engine.TernaryPlanes`, harness knob, tests). **OWED**: the C0-micro harness (`descent.py`) inlines Lattice48 and is not CodeSpace-based — the proposal's G-T2 vehicle needs a port |
| sigma-delta accumulator, heal | unchanged | unchanged (v2 float accumulator; scalar case is the IntGrid shape) |
| mixrate / oracle-greedy | unchanged, allocator verbatim | **CORRECTION**: neither "mixrate" nor an "oracle-greedy" allocator exists in this repo (grep-verified; the only oracle-greedy mention is prose in `ip/`). The per-row rate-distortion allocator in `tools/ptq/gpu_ptq_search.py` (λ-bisection to a target bpw over `RD_CLASSES`) IS reachable verbatim with `P2_RD_CLASSES=T1,T2` — that is the rate-matching mechanism actually available. The flow harness has no per-row class mixing at all |
| precision annealing / elastic precision / lazy loading / DFM | unchanged, plane ladder append-only | plane-drop truncation implemented (`value_f(drop)`, `TernaryPlanes.truncate`); "plane-major lazy streaming" as a *software* consumer does not exist for either code (kernel debt §7 of gemv DESIGN) |
| certificates (interval bounds) | unchanged in form, re-measure | not touched; the exact core (`tools/exact`, `lm-rs/exact.rs`) does not decode ternary yet — **OWED** |
| attention frontier scoring | unchanged | not touched |
| Gosper / closed algebra | weights as d-trit CSD scalars via F2 | not touched; the F2 identity is the datapath the kernels realize (sign-select-add) |
| kernels (NEON, AVX-512) | unchanged, "already this profile's kernel" | **CORRECTION**: the v2-line `neon-bitsliced` kernel is a raw-int8 ternary×u8 kernel not registered in `fc_gemv` and not reading the profile's planes. **DONE**: three FC_CODE_TRIT kernels in `fc_gemv`; measured on M3; AVX-512/VSX/zvec compiled-for-target with 0 vector multiplies (not-run) |
| select-add fabric | subset | not touched (silicon/ untouched) |
| QAT | existing seam: STE projector = round-to-nearest depth-d NAF | **DONE by construction**: `TensorState.project` is an exact chunk-codebook argmin, so `P7_MODE=ste` on a T1/T2 container is exactly that projector; drift moves get a ternary move menu (`stencil.neighbour_table` returns per-plane trit edits for T1/T2). Not run |
| trellis settlement | optional Stage-B | not touched |

## 5. Gate G-T1 (exactness) — MEASURED, PASS (2026-08-19, local M3, no model workload)

`(codec ternary-profile T1/T2 on v4.4 machinery, strategy n/a, mode
exactness, scale synthetic, hardware Apple M3 + compiled-for-target x86/POWER/Z, status measured)`

- Pack/unpack round-trip identity on the depth ladder: `test_ternary.py`
  (T1, T2 uniform; T2 with per-row T1 rows; NAF uniqueness over every
  redundant string at d = 1..4; 243 trit bytes) — **11/11 pass**; whole
  fspec3 suite incl. conformance lint 54/54.
- Python↔C stream parity: `fs3_selftest` parses T1, T2 and T2-mixed
  goldens byte→plane→trit identical to the writer and the sign-select-add
  reference reproduces the Python doubled dot on every row — **PASS**
  (17 streams: 14 Hurwitz incl. legacy minors + 3 ternary).
- Kernel parity: `fc_gemv_test` T5 (243 bytes × 5 trits through the codec
  table, bijective), T6 (8 shapes incl. 1×1, mixed per-row depth,
  adversarial rows, in-gate and 2^22 out-of-gate activations, columns past
  one drain block: `trit-ref`, `trit-sa`, `trit-neon` all int64-identical
  to the test's own definition Σx(2t1+t2)), T7 (row splits 1/2/3/8/64) —
  **zero mismatches**; cross-code refusals hold both ways.
- Whole-graph parity: `runtime/lm/test_suite.sh` (LM_IMPL=c) on
  llama-2L and mup-moe fixtures carrying BOTH codes: forward ok; every
  trit kernel pair bit-identical over 12 tokens; `FC_KERNEL_TRIT=dq`
  refused — **PASS**. `test_reference.sh`-style P1 check on the mixed
  llama fixture: C engine vs the independent Python reference forward
  (fspec3 decode) max |Δ| 8.1e-6, argmax 6/6, 43.8× inside tolerance —
  **REFERENCE AGREEMENT ok**.
- Portability: `make portability` codegen for AVX2, AVX-512, VSX, z14,
  AArch64 (full LLVM present); `portability-asm`: AVX-512 lowering of the
  select-add loop = 50 cmp/add/sub/ternlog/and on 42 zmm operands, **0
  vector multiplies**; NEON 40 cmgt/cmlt, 0 vector multiplies. Executed
  only on AArch64; x86/POWER/Z rows are **not-run**.
- Kernel throughput (KERNEL, not model, 2048×2048 depth-2 synthetic,
  M3): trit-ref 18.0 ms/GEMV, trit-sa 1.51 ms, trit-neon 2.08 ms
  (dq-neon on a 2048×2048 fs3 matrix: 0.59 ms) — the first-cut ternary
  select-add path is ~2.5× slower per weight than the SDOT dequant path.
  Kernel optimisation is not this gate's question; it is debt.
- Drift engine: `flow/test_drift_engine.py` — TernaryPlanes reaches its
  oracle-quantization floor (T2 with plane-drop anneal 0.98×, T1 0.99×;
  IntGrid 0.99×, Lattice48 1.67×), NAF export == `fspec3.ternary` — PASS.
- One SSE anchor, recorded not asserted (12×64 Gaussian rows, exact
  nearest per row scale, weights only, NOT a model result): T1 at 1.6 bpw
  payload lands at lower SSE than C0- at 1.65 bpw enumerative (5.0e-4 vs
  6.1e-4). The verdict on the codes belongs to G-T2/G-T3.

## 6. Gates G-T2, G-T3, G-T4 — pre-registered, NOT RUN

Rate accounting rule (binds every gate): effective bpw = bytes on disk of
the serialized streams (payload + row headers + any lossless dictionary),
identical rule for both formats — already how `gpu_ptq_search.py` reports
`serialized rate`.

- **G-T3 (PTQ comparand, the runnable one).** `P2_RC=T2 P2_RD=1
  P2_RD_CLASSES=T1,T2 P2_RD_TARGET=<match>` vs the recipe of record at
  matched bytes-on-disk bpw on the sliding-window linears / SmolLM2 / MuP —
  and the reference-GPTQ ternary control `P2_ALGO=ref_gptq P2_TRITS=1`
  (log₂3 + 32/group bpw). Both natural points (T1 uniform, T2 uniform)
  reported alongside the set point. Cluster job via the existing PTQ
  launcher (`tools/ptq/launch.py`, arm-selector script to add); ETA per
  arm = the recipe's PTQ time on that model (minutes on gpt2/SmolLM2-135M,
  ~1 h MuP-3B). **Not run this session** (no cluster runs without an
  ETA-first go; nothing model-scale runs on the laptop).
- **G-T2 (trained control arm).** As pre-registered it needs the C0-micro
  harness with `TernaryPlanes` (owed port of `descent.py`), the 48-cell ∪
  octave comparand, and rate matching by per-row depth (no per-row mixing
  in flow). What CAN run now: `flow_harness.ternary_arms()` — FP twin vs
  IntGrid-b4 vs T2 vs T1 on the d96 flow harness (same drift engine,
  same heal set, same β) at the R2 anchor knobs; ETA per arm = the R2 arm
  time (1600 steps d96). Not run.
- **G-T4 (silicon delta).** Conditional; untouched.

## 7. Spec amendment — DRAFT text for v4.7, NOT applied (needs David's go)

(Retargeted 2026-08-23: originally drafted against v4.4 as "v4.5"; the
spec moved to v4.6 on main and the §1 sentence is unchanged, so the same
text applies one version later.) Additive; codec major stays 4;
encoder-side and appended-class change per the v4.1/v4.2 precedent.
Same-commit keeper obligations if applied: tex + `spec/build.sh`
(filename and `SOURCE_DATE_EPOCH`) + rebuilt PDF, move the current tex
to `spec/archive/`, pins in `reference/v3/fspec3/__init__.py`,
`spec/registry.md`, the CLAUDE.md pointer, `spec/conformance.map`
versions.

1. §1 (scalar-grid sentence): append — *"except as defined by a
   tensor-class profile of this document (§6a), which fixes its own
   codeword set, canonical form and layout and inherits every other
   requirement of §1–§11 unchanged."*
2. §1 claim classes (:52–60): unchanged (a tensor-class profile is not a
   claim class; the record names the classes present).
3. New **§6a Ternary tensor-class profile (classes T1, T2)**: the
   definition of §2 of the proposal as implemented here — value form,
   trit alphabet, NAF canonical form (MUST; non-NAF stored strings are
   invalid), depth ladder T1/T2 with serialization ids 10/11 appended to
   the §6 table (per-row class byte = per-row depth), no octave field
   (o = 0), no support menu (menu byte 0), one family per stream
   (MUST NOT mix), plane-major body layout and 5-trits-per-byte packing
   (byte = Σ(t_i+1)3^i ≤ 242) with per-row byte padding, plane-drop
   truncation as the §6 degraded operating point (prefix semantics,
   never a re-encode), rate table row (payload 1.6 d, enumerative
   log₂|NAF set|), and the datapath identity (sign-select-and-add; the
   doubled accumulator convention). Cross-reference §14's exact CSD gate
   as the same trit alphabet on the activation side.
4. §12 (versioning) — none in v4.4; the change log entry says: additive
   class ids + a plane-major body keyed by class id; readers of v4.4
   streams unchanged; a v4.4 reader rejects ids ≥ 10 ("unknown rate-class
   id"), which is the intended failure.

## 8. Owed (in priority order)

1. David's decision on §7 (spec text) and on §2.5 (NAF-at-d=2 value set).
2. Rust core: DONE in code 2026-08-23 (binding + exact decode +
   `lm_kernel_trit`/`lm_n_ternary` exports, which also close the
   LM_IMPL=rust engine link break PR #32 shipped); verification is the
   cluster job `tools/cluster/ternary_rs_job.sh` (link gate, cargo tests,
   both suites under LM_IMPL=rust, C-vs-Rust bitwise cross-core on the
   ternary fixture, exact-core spot-check) — MEASURED PASS, job 1094851
   (2026-08-23, x86-64 node, 433 s run): link ok both engines; cargo
   suites green (24 lib tests + coded crate); reference parity under the
   Rust core across all families incl. the ternary fixture (max delta
   1.8e-5) with both negative controls correctly failing; rust == c
   BITWISE on the ternary fixture's logits (8 positions).
3. G-T3 arm scripts + cluster runs (ETA first); G-T2 as pre-registered
   needs the C0-micro `TernaryPlanes` port and per-row depth mixing in
   flow.
4. Kernel debt: a packed-plane vector kernel (5 trits/byte decoded in
   register; the proposal's "plane-major lazy streaming"); hand AVX-512 /
   VSX / zvec variants; measure on x86.
5. The lossless layer (zero-run coding over trit planes) — excluded from
   the control arm by the proposal.
6. `verify_container.py`: no change needed (decodes via
   `decode_tensor_mixed`), but it has never been run on a ternary
   container — first G-T3 artifact should go through it.
