# fc_gemv — coded-GEMV kernel layer: design spec

**Spec of record:** Feldspar codec spec v4.4
(`spec/feldspar-codec-spec-v4.4.tex`) — §4 codeword denotation, §6 rate
classes, §8 datapath form, §10 encoder-side freedom, §11.3 conformance
declaration, §15 multiply budget.
**Status:** v1.0, 2026-08-16.

This document is the spec of the SOFTWARE: what this layer computes, what
is pinned, what is exact, and how that is verified. It is derived from the
codec spec; where the two disagree, the codec spec wins and the
disagreement is a defect to fix (CLAUDE.md).

## 1. What it computes

One operation, exactly:

```
acc[r] = sum_c  2 * < 2^{o_rc} V(t,u,d)_rc , x_c >          (exact, int64)
```

for a coded matrix of `n_rows × n_chunks` symbols against an integer
activation vector `x[4*n_chunks]`. Everything else — the row-exponent
epilogue (`>>1`, `<<e_r`), the column permutation, how a float activation
became integers — belongs to the engine, not here. That boundary is the
reason this layer can be shared by every model family and every ISA.

## 2. Why there is a kernel CHOICE at all

Spec v4.3 §1 splits three things the earlier v4.2 wording ran together:

- **exactness** is the conformance condition;
- **multiplier-free implementability** is a property of the *codec* —
  every pinned path admits select/add/sub/shift/compare;
- **`multiplier_free`** is a *claim an engine makes*, declared truthfully.

So a dequantize-and-multiply datapath is fully conformant provided it is
bit-exact. It forfeits the `multiplier_free` claim and nothing else. This
layer turns that into a runtime flag rather than a fork, and — the part
that matters for honest reporting — the engine's `fc_conformance` record
is **assembled from the selected kernel**, so a run cannot publish a
declaration for a datapath that did not execute.

This is emphatically **not** snapping (CLAUDE.md rule 2). Snapping
discards the residual and loses quality. Dequantisation here is exact:
same integer, different instructions.

## 3. Kernel families

| family | datapath | `multiplier_free` |
|---|---|---|
| `ladder-select-add` | select, add, subtract, shift, compare only | yes |
| `dequant-and-multiply` | symbol → explicit integer 4-vector, integer MAC | no |
| `bitslice` | bit-plane decomposition | not implemented here (§7) |
| `ternary-select-add` | FC_CODE_TRIT: trit planes, sign-select and add (§10) | yes |

**The identity that makes the second family exact.** The ladder form
`<V,x> = <u, β̄^{t+T} x> + Σ_k <d_k, β̄^{t+k} x>` is the adjoint of
`V = β^{t+T} u + Σ_k β^{t+k} d_k`. So `V` has an explicit 4-vector of
half-integers, `w = 2·2^o·V` is an integer 4-vector, and `Σ_i w_i x_i` is
the *same integer* the ladder produces. `fc_decode_w` is that map; test T1
proves it symbol by symbol over the entire encodable space.

## 4. Ranges, and what happens outside them

| quantity | bound | basis |
|---|---|---|
| `|w_i|` | **160** | MEASURED, exhaustive over all 65,473 encodable symbols (T1). Loose analytic bound is 2560. |
| `|x_i|` | `< 2^15` | the gate for the int16 fast paths |
| accumulator | int64 | always, in every kernel |

Both operands fit int16 inside the gate, which is what lets the whole GEMV
become the integer dot product every ISA has a wide instruction for.

**Outside the gate**, a kernel MUST hand the call to the int64 reference.
It must not clamp, saturate, or narrow — that would be a correctness
defect, not an optimisation. Test T3 drives activations to 2^22 and
requires bit-exact results anyway.

## 5. Selection policy

1. An explicitly named kernel (`FC_KERNEL`, `--kernel`, API argument) is
   honoured or **refused with a reason**. Never silently downgraded.
2. `auto` picks the highest-ranked *available* kernel. Rank puts the
   vector dequant kernels first, because they are fastest.

Consequence, stated deliberately: **an engine that needs the
`multiplier_free` claim must ask for it** (`FC_KERNEL=lut`). It is not
inherited by default. That follows spec v4.3+ — multiplier-free is a claim
you make, not a property you hope for.

Availability is two independent gates: compile-time target macros decide
which kernels EXIST in the binary; `fc_cpu.c` decides which may RUN. Both
are needed — a binary built with `-mavx512f` can land on a CPU without it.

## 6. Platform matrix

Status per CLAUDE.md reporting rule 1. "compiled" and "measured" are
different evidence and are never merged.

| ISA | kernels | build | bit-exact vs ref | throughput |
|---|---|---|---|---|
| aarch64 (macOS/Linux) | ref, lut, dq, dq-neon | codegen | **measured** (T1/T2/T3) | **measured** |
| Apple GPU (macOS arm64) | dq-metal | codegen (`-DFC_METAL`, macOS only) | **measured** (T1–T4 + whole-graph suite) | **measured** |
| NVIDIA GPU (CUDA=1, sm_90) | dq-cuda, dq-cuda-c16 | nvcc (`-DFC_CUDA`) | **measured** on H100 (T1–T4 + whole-graph suite, BV job 1066898) | **measured** |
| x86-64 AVX2 | + dq-avx2 | codegen (`make portability`) | **measured** (BV, 2026-08-21) | **measured** |
| x86-64 AVX-512 | + dq-avx512 | codegen | **measured** (BV, 2026-08-21) | **measured** |
| ppc64le POWER9 VSX | + dq-vsx | codegen | not-run | not-run |
| s390x z14 vector | + dq-zvec | codegen | not-run | not-run |

`make portability` cross-compiles all five and reports which tier it
achieved (codegen vs syntax-only — Apple's stock clang has no POWER or Z
backend; a full-target LLVM upgrades both, and the Makefile detects it).
`make portability-asm` counts the vector instructions actually selected,
so "compiled" cannot quietly mean "scalarised":

```
avx2 vpmaddwd · avx512 zmm · vsx vmsumshm · zvec vmaeh/vmaoh · neon smlal
```

The four not-run rows need real hardware. Local execution of non-native
ISAs is not available: qemu on macOS ships system emulation only, not
`qemu-user`, so there is no binfmt path without a Linux VM.

### Measured throughput (aarch64 only)

`(fc_gemv kernel layer, synthetic 2048×2048 coded matrix, all rate
classes mixed, single thread, Apple M3, measured)` — this is GEMV
throughput on synthetic symbols, **not** model decode speed:

| kernel | family | ms/GEMV | vs ref | precompute |
|---|---|---|---|---|
| `ref` | ladder-select-add | 12.397 | 1.0× | 0 |
| `lut` | ladder-select-add | 2.564 | 4.8× | 0 |
| `dq` | dequant-and-multiply | 1.134 | 10.9× | 8 MiB |
| `dq-neon` | dequant-and-multiply | 0.352 | 35.2× | 8 MiB |
| `dq-metal` | dequant-and-multiply | 0.572 | 23.4× | 8 MiB (unified mem) |

`dq-metal` (2026-08-21) is the Apple-GPU member of the dequant family:
decoded int16 cache in a unified-memory buffer, integer MAC on the GPU
with int64 widening every 128 elements, out-of-gate calls handed to the
CPU int64 reference, opt-in only (`FC_KERNEL=dq-metal`; rank 1, `auto`
never picks the GPU). At 2048² it LOSES to `dq-neon` — synchronous
per-call dispatch dominates small matrices; the GPU case is large
matrices, where unified-memory bandwidth and parallel width win
(measured on the csa-metal harness at 4096×4096 chunks). Engine calls
serialize on a per-context mutex, so select it with `FC_THREADS=1`.

**Apple-silicon serving members (2026-09-05, the Hearty line; design
docs/apple-silicon-serving-direction.md). MEASURED 2026-09-06 after
David lifted the run hold: full T-suite PASS on M3 including the
forced-coprocessor FC_ACCEL_VERIFY=every battery (exact-in-fp32
verified on hardware); dqx-neon 0.502 ms/GEMV at 2531 KiB resident
(vs dq-neon 0.351 at 8192 KiB — 1.43x slower, 0.31x the bytes);
dq-accel batch 3.32x @ M=64 / 9.96x @ M=256 over the per-token dq
loop, parity at M=8 where the SIMD member serves. Receipts:
experiments/main/apple-silicon-inference-fb4ab9-002-kernel-gates/.**

- `dqx` gained a NEON tile dot (`dqx_tile_dot_neon`, vmlal_s16 with
  int64 drains every ≤512 elements): the coded-direct kernel's MAC on
  AArch64 was the scalar portable loop before this. Kernel choice from
  the M3 probe (experiment apple-silicon-inference-fb4ab9-001): at
  decode shapes the direct int16 MAC beats int8-limb sdot once limb
  passes are charged. Same file also now DECLARES the residency class
  its header always described (in-register-decode) — it had been
  UNDECLARED by omission.
- `dq-accel` (fc_gemv_accel.c, macOS arm64 only, -DFC_ACCEL): the
  PREFILL/batch member on the Apple AMX coprocessor via Accelerate
  sgemm, exact-in-fp32 limbs (3 activation × 2 weight limb passes,
  shifts 0/5/6/11/12/17; no fp op ever rounds under the K·2^9 < 2^24
  bound, K refused above 2^15). The PER-SHAPE VERIFY GATE IS
  LOAD-BEARING (Strassen-class library algorithms escape the
  direct-summation bound — Wry's review): first call of each
  (M, K, row-block) shape is checked against an int64 reference and a
  mismatch poisons the kernel. Small batches and per-token calls run
  the int16 SIMD path over the same dq cache — the dq-amx adaptive
  set/policy structure. `auto` never picks it (rank below dq-neon);
  the prefill path asks by name.

The honest reading: **on this machine the multiply-based arm is 7.3×
faster than the best multiplier-free arm.** That gap is the thing the
silicon argument exists to answer, and it is not hidden here. Two caveats
that belong with the number: the dequant arm buys it with an 8 MiB
decoded-weight cache (below), and a general-purpose CPU is exactly the
hardware where a multiplier is free and a select-add tree is not.

**Memory, both true numbers.** The dequant cache is 8 bytes per coded
chunk. Against the *packed stream* (1.0–2.0 bytes/chunk at C0–C4) that is
a 4–8× blowup. Against the *in-memory `fs3_sym` array* the engine already
holds (9 bytes/chunk) it is slightly smaller. Quote whichever matches the
comparison being made; `fc_kctx_bytes()` reports it at runtime.

## 7. Not done, and the plan

- **Multiplier-free SIMD.** The `lut` row loop is table-lookup-bound;
  vectorising it needs gather, which only x86 has natively. The plan: a
  `lut-avx2` using `vpgatherdd` over the per-chunk term table, and for
  gather-less ISAs a blend formulation (the twist bit `t ∈ {0,1}` selects
  between two adjacent ladder levels, so digits blend with no gather; the
  24-way unit select is the part that does not). Until measured, `lut` is
  the multiplier-free path on every ISA — stated, not silently
  substituted.
- **`bitslice` family.** `runtime/kernels/neon-bitsliced` is the v2-line
  bit-sliced kernel. A v4-line bit-slice kernel registered here is future
  work; the registry is already shaped for it.
- **Threading.** Contexts are single-threaded by construction (scratch is
  per-context). Row-blocked multithreading belongs to the engine.

## 8. Defects surfaced, and fixed

- **`FS3_SPEC_MAJOR 3 / FS3_SPEC_MINOR 1`** claimed spec v3.1 from a
  directory conforming to v4.3. FIXED: deleted rather than corrected —
  nothing in the tree read them, and an unchecked constant restating a
  version is a claim with no enforcement behind it. The version a
  directory conforms to lives in `spec/conformance.map`, where the lint
  checks it.
- **`engines/feldspar-v3` and `engines/smollm-v3`** were named for spec
  major 3 while conforming to 4.3 — the same defect as the constant, one
  level up. FIXED: renamed to `engines/codec-vehicle` and
  `engines/llama`, and the shared codec they contained moved to
  `runtime/codec/` (a stream reader and a datapath are not an engine, and
  this layer was reaching into an engine directory to include them). The
  naming rule that prevents a recurrence is `runtime/codec/DESIGN.md` §5.
- **Naming.** This layer is `fc_*`, not `fs3_*`. On-disk `.fs3` streams keep
  their name — renaming a format orphans every artifact written under it.
  The container is `fsc` (2026-08-17; legacy `fs3c` dirs load read-only).
- `HALF_NEG` is duplicated between `fs3_kernel.c` and `fc_gemv_ref.c` on
  purpose: an independent copy means T1 fails loudly if they diverge,
  rather than both drifting together.

## 9. Verification

`make test` — required to pass before any commit touching this directory.

- **T1** exhaustive symbol enumeration (65,473 symbols): `fc_decode_w`
  reproduces `fs3_chunk_dot2` exactly, and the `|w|` bound is re-measured
  every run.
- **T2** every registered kernel vs `ref`, int64-identical, across six
  shapes and all rate classes.
- **T3** the range gate: activations at 2^22 must still be exact.

`make bench` adds the microbenchmark. `make portability` /
`portability-asm` cover the non-native ISAs at the build tier.

## 10. Ternary tensor-class profile (FC_CODE_TRIT) — added 2026-08-19

Profile: `reference/v3/fspec3/ternary.py`; design note
`docs/feldspar-ternary-profile-design-v0_1.md`; proposal v0.1 (David,
2026-08-19). A second WEIGHT CODE in the same layer, not a new layer.

**What it computes.** For a ternary matrix (class T1/T2 streams: depth-d
NAF trit planes, five trits per byte, plane-major, per-row exponent `e`),
the exact DOUBLED integer

    acc2[r] = Σ_i x_i · (2·t1_i + t2_i)          (t2 = 0 on depth-1 rows)

so the caller's `(>>1, <<e_r)` epilogue is unchanged from fs3.

**Code kinds.** `fc_kernel.code ∈ {FC_CODE_HURWITZ, FC_CODE_TRIT}`. A
kernel of one code is REFUSED for a matrix of the other, never
substituted: `fc_kctx_new` binds Hurwitz kernels to `fs3_sym` matrices,
`fc_kctx_new_trit` binds trit kernels to `fc_trit_mat` (borrowed from a
reader's `fs3_stream` by `fc_trit_mat_from_stream`), and `auto` selects
within the code (`fc_kernel_select_code`; env `FC_KERNEL_TRIT` for the
ternary side, `FC_KERNEL` unchanged for the Hurwitz side).

| kernel | isa | family | datapath | mf | precompute |
|---|---|---|---|---|---|
| `trit-ref` | portable | ternary-select-add | packed planes, 243-entry table decode, scalar int64 sign-select-add (`fs3_trit_row_dot2`, the trit reference) | yes | 0 |
| `trit-sa` | portable | ternary-select-add | unpacked int8 planes; branch-free compare/AND/add, block-drained int32→int64; compiler-vectorized | yes | 1 B/weight/plane |
| `trit-neon` | neon | ternary-select-add | same, NEON intrinsics (`cmgt/cmlt` masks, `and`, `add/sub`) | yes | 1 B/weight/plane |

**Range gate.** Same discipline as §4: |x| ≤ 2^15 and 4096-column drain
blocks bound a plane partial by 2^27 in int32; above the gate the call
goes to `trit-ref` (int64), nothing narrowed.

**Measured (M3, `make bench`, 2048×2048 depth-2 synthetic, KERNEL
throughput not model speed, 2026-08-19):** `trit-ref` 18.0 ms/GEMV,
`trit-sa` 1.51 ms, `trit-neon` 2.08 ms. The compiler-vectorized portable
loop beats the hand NEON version, so it ranks above it for `auto`. For
scale: `dq-neon` on a 2048×2048 fs3 matrix is 0.59 ms — the ternary
select-add path is ~2.5× slower per weight than the SDOT dequant path in
this first cut; kernel optimisation is not gate G-T1's question and is
listed in §7-style debt below.

**Compiled-for-target (`make portability`, `portability-asm`):**
`fc_gemv_trit_simd.c` is a freestanding TU cross-compiled for x86-64
AVX2, AVX-512, POWER9 VSX, z14 vector and AArch64. The AVX-512 lowering
of the select-add loop is `vpcmpgtb`/`vpaddd`/`vpsubd` on `zmm` operands
with 0 vector multiplies; NEON `cmgt/cmlt` with 0 vector multiplies. Not
executed on x86/POWER/Z: those rows are NOT-RUN. (Scalar `imul` in the
address arithmetic `r·dmax·stride` is indexing, not the datapath — the same
status as every other kernel's row addressing.)

**Verification (`make test`).** T5 every trit byte 0..242 round-trips
through the codec table and the 243 five-trit tuples map to 243 distinct
bytes; T6 randomised matrices with mixed per-row depth, adversarial rows,
in-gate and out-of-gate activations, columns beyond one drain block —
every trit kernel int64-identical to the DEFINITION (the test's own
`Σ x(2t1+t2)` over unpacked trits) and the cross-code refusals hold; T7
row-split equivalence for the trit kernels. T2/T4/bench filter to the
Hurwitz code. The Python↔C parity of the plane-major STREAM (bytes →
trits → dot) is `runtime/codec/tests/fs3_selftest.c` on generated
goldens.

**Debt.** (a) A packed-plane vector kernel (decode 5 trits/byte in-register
instead of unpacking to int8) — the "plane-major lazy streaming" the
proposal names does not exist yet in software; the unpacked state is 5×
the on-disk planes. (b) AVX-512 / VSX / zvec intrinsic variants are
compiled-for-target only via the portable loop; no hand kernels. (c) The
Rust core does not bind trit kernels yet (see runtime/lm-rs).
