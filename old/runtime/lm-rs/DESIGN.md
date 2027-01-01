# runtime/lm-rs — parallel Rust transformer core: design spec

**Spec of record:** Feldspar codec spec v4.4.
**Mirrors:** `runtime/lm/DESIGN.md` (the C core it parallels).
**Status:** v0.2, 2026-08-17 — the DEFAULT core since d9b0fbb
(`LM_IMPL=rust`); `LM_IMPL=c` remains fully supported and is the fallback.
§6: §8 coded attention (`FC_ATTN=coded`), claim class weights+attention.

## 1. Why it exists, and what it does NOT replace

Two of the three memory bugs on this line were in `lm_model.c`, and both
are in the class Rust eliminates at compile time: a use-after-free on
state owned by the wrong party, and two live mutable aliases of one
buffer. Both were expensive precisely because they did not present as
memory bugs — the use-after-free surfaced as a *nondeterministic kernel
parity failure*.

So the split is deliberate and the opposite of the intuitive one:

| stays C | moves to Rust |
|---|---|
| `runtime/codec` — stream reader, ladder datapath | the model layer |
| `runtime/kernels/gemv` — every coded-GEMV kernel | operator families |
| `lm_arch.c` / `lm_json.c` — architecture record | container loading |
| `tok.c` — tokenizer | the run modes |

The kernels and codec are pure arithmetic with no ownership and no
lifetimes, ~1500 lines, and **proven bit-exact against generated
goldens**. That is the safest C in the tree and the most expensive to
re-establish. Rewriting it would spend the verification budget where the
risk is not.

The crate builds as a `staticlib` exporting the `lm.h` surface, so
`mup.c` and `llama.c` link against it with no source change.

## 2. The four operator families

What the C core could not express, and the reason the refactor happened
at all: operators are traits, and **the KV cache is owned by the
attention variant**.

| family | variants |
|---|---|
| attention | `fp32-full` (cache `[ctx][KVH][DH]`), `fp32-window` (cache `[W][KVH][DH]`, ring-indexed), **`coded-full` / `coded-window`** (§8: coded KV cache of codewords + per-position exponents; §6) |
| position | `rope`, `none` (NoPE) |
| norm | `rmsnorm` |
| MLP | `dense`, `moe` |

Selection is per-model from the architecture record, except attention
which is **per layer** — sliding-window alternates sliding and full, and each
layer's cache is a different size as a result. That is the memory win the
C version could not have: a sliding layer allocated the full `ctx` even
though it could only ever read `W` of it.

Overrides for A/B work: `FC_ATTN`, `FC_POS`, `FC_NORM`, `FC_MLP`. An
unknown name is refused with the list of known ones.

Two properties are structural rather than policed:

- **`mf_covers_attn` is derived**, not an independently settable field —
  it is true only when all three axes are on the codebook. In C a lint
  had to check that nobody set it inconsistently.
- **The MoE accumulator cannot alias its own scratch.** `MlpOp::apply`
  takes `out` and the scratch as separate `&mut` slices, so the C bug
  (`out[j] += gate * out[j]`, every expert rescaling the running sum) is
  not expressible.

Norm has one variant today. The table is not there to pretend otherwise —
it is there so adding LayerNorm is a file, not surgery.

## 3. Verification

Held to the C core's suites, plus one the C core did not need:

| check | result |
|---|---|
| `test_suite.sh` kernel parity | 48 ordered pairs, 4 families, 0/256 logits differ |
| `test_reference.sh` independent numpy reference | all 4 families agree; negative control still fails |
| **`test_cores.sh` C vs Rust, BITWISE** | **16/16 family × kernel combinations bit-identical** |

`(both cores, synthetic random-weight containers, 8 positions, local M3,
measured)`. The bitwise check is the acceptance test: agreement "to a
tolerance" would leave open whether the port moved the numbers slightly.
It does not.

## 4. What the port found: fp contraction was never pinned

The two cores disagreed at ~1e-7 on every MuP family while `llama`
matched exactly. That pattern was the diagnosis: Llama's muP scalars are
all 1.0, and `fma(1, x, h) == h + x`, so contraction is invisible there.

**C compilers contract `h += m * x` into an FMA by default; Rust never
contracts.** Which means the C core's declared-fp path was a property of
the compiler, its flags and the target ISA — *the same C source could
give different logits on aarch64 and x86*. That quietly undercut the
multi-ISA story, and no amount of testing on one machine would have shown
it.

Fixed by pinning `-ffp-contract=off` for the LM core in both
configurations, so the fp path is defined by the source on every target.
It does not touch the codec path, which is integer and exact by
construction.

This is the clearest argument for having built the second
implementation: the bug was in the C, it had nothing to do with Rust, and
only a decorrelated implementation could surface it.

## 5. Not done

1. ~~Not the default.~~ Superseded by d9b0fbb: `LM_IMPL=rust` is the
   default (`runtime/Makefile`), C remains fully supported and is the
   fallback; the choice is in the build-selection stamp.
2. ~~`rustup target add` for ppc64le / s390x has not been run.~~ Done in
   d9b0fbb (Power and Z targets build). Execution on those ISAs remains
   not-run — compiled-for-target, as for the C kernels.
3. ~~Threading.~~ Landed in d9b0fbb (`pool.rs`; `test_threads.sh` proves
   the thread count changes no logit bit).
4. **`panic = "abort"`** is set so a panic cannot unwind across the C
   boundary. Nothing currently panics on a bad container — errors are
   returned — but the FFI edge has not been fuzzed.
5. ~~§8 coded attention~~ — BUILT 2026-08-17, see §6 (owed items in
   §6.4: encoder speed, multiplier-free score datapath, quality numbers).

## 6. §8 coded attention — BUILT (2026-08-17), claim class weights+attention

**Spec of record:** `spec/feldspar-codec-spec-v4.4.tex` §8 (datapath
asymmetry; conjugated-form score; §8.1 operand encoding; §8.2 KV cache;
§8.3 pow2 attention weights; §8.4 softmax exclusion).
**Where:** `runtime/lm-rs/coded/` (pure-Rust arithmetic crate) +
`AttnCoded` in `src/ops.rs` (the variant, owning a coded KV cache).
**Select:** `LM_IMPL=rust FC_ATTN=coded` (`coded-full` / `coded-window`
picked per layer from the arch record, or forced by name);
`FC_ATTN_CLASS` (default `C2`), `FC_ATTN_POW2_FLOOR` (default `-16`).
Every knob is printed in the declaration because each changes the value
computed.

### 6.1 History: scoped first, then built on David's instruction

The first pass (commit 353848f) resolved the brief's gating question:
`reference/gosper` covers the closure/census algebra ONLY (A2/A3/F1),
not the serving side — no activation encoder, no KV cache, no read-time
reconciliation, no pow2 AV — and no encoder existed in C or Rust
anywhere in the current line. So this was a design-and-build, and the
open points below were decided here, explicitly, and are declared in the
variant's note. Each is a knob or a documented rule; none is silent.

### 6.2 What exists and what each piece is checked against

| piece | where | checked against |
|---|---|---|
| Hurwitz/24-unit/β algebra, `value_d` (doubled coords, `V = β^t(β^T u + Σ β^k d_k)`) | `coded/src/lib.rs` | `fspec3.codeword.value_d`; unit table = `runtime/codec/fs3_kernel.c` HALF_NEG order |
| conjugated-form closure + `Re(p q̄) = <p,q>` | `tests::gosper_a3_conjugated_form` | **port of `reference/gosper/feldspar_ops_suite.py` A3, exhaustive**: 24×24 units × exponents 0..4 = 14 400 cases per form; twist-table period ≤ 4 (F1) |
| per-class codebook, menu 0 | `Codebook::new` | §6 counts: C0⁻ 97, C0 193, C1 769, C2 3073; every value Hurwitz and within i8 |
| the operand encoder (§8.1) — exact weighted argmin, row exponent searched over `round(log2 rms) + [-4, 1]`, canonical scale split | `Encoder::encode` | **codeword-for-codeword vs `fspec3.encode.encode_rows`** (`xcheck_fspec3.py`, 300 vectors × 5 classes, 0 mismatches). Same enumeration order, same tie-break, f64 like the reference — so NO approximation is declared |
| QK score: `R = Σ_c (vd_q·vd_k) << (o_q+o_k)`, `<q,k> = R·2^(e_q+e_k−2)` | `score_r`, `score_f64` | **the exact-QK identity** (`tests::exact_qk_identity`, 20 000 random encoded vectors over all 6 non-glue classes, head dims 4..64, exponents −14..6, sparsity): integer datapath == f64 dequant-and-multiply, EXACTLY; plus A3 (iii) per chunk on the actual codewords |
| pow2 weights `2^round(log2 p)`, floor → 0, no renorm (§8.3) | `pow2_exp` | rounding-rule test; the rule the spec's measured §8.3 note used (arm a3) |
| AV shift-add with read-time reconciliation: floor `E = min(e_t + o_tc + m_t)` over the reading window, i128 left shifts, `out = acc·2^(E−1)` (§8.2, §8.3) | `av_mix` | `tests::pow2_av_identity`: == Σ_t 2^{m_t}·dequant(V_t) exactly, 400 random windows |
| the variant + coded cache (`[slots][KVH]` exponents for K and for V, `[slots][KVH][dh/4]` chunks each; encode ONCE at store, never rewritten) | `src/ops.rs` `AttnCoded`, `CodedCache` | `runtime/lm/test_coded_attn.sh`: all 4 families forward; declaration assembled from the variant; kernel parity holds under coded attention; LIVE (differs from fp32); 5 threads == 1 thread; class knob honoured; unknown/glue class refused |
| end to end vs an INDEPENDENT construction | `tools/ptq/ref_forward.py --attn coded` (fspec3's own encoder + `decode_rows` + float64 numpy) | `runtime/lm/test_reference.sh` under `LM_IMPL=rust`: agreement 4.5e-6 (llama) … 1.4e-7 relative on all 4 families (measured, synthetic fixtures, M3); the fp32 reference vs the coded dump DISAGREES at 1.3e-2 (the coded check has teeth) |

### 6.3 Decisions taken (declared, revisitable)

1. **Operand class** — knob, default C2 (the operating point of the
   spec's own measured §8.2 note). Non-glue classes only: glue is a joint
   choice over chunk PAIRS of a weight row and has no meaning for a per-
   token operand; a glue class is refused with that sentence.
2. **Score datapath** — the conjugated-form VALUE `Re(V_q V̄_k)` realized
   as an integer 4-block dot on decoded codeword coordinates, for every
   class (T>0 included). Bit-exact; uses small-integer multiplies, so it
   is the dequant-and-multiply realization of §1 / CLAUDE.md rule 4 and
   forfeits the multiplier-free claim over the score — which §8.4
   forfeits anyway while the softmax is fp. The unit-table product route
   is what the gosper A3 port checks the value against; making it the
   datapath is an OPTIMIZATION owed for the profile, not a correctness
   item. **Spec question surfaced, not decided:** §8's "one unit-table
   product, one octave sum, one real-part read" is stated for head-only
   `p = β^a u`; for T>0 operands the multiplier-free realization is the
   digit-serial (gosper F1) form and the spec should say so or restrict
   attention operands to T=0.
3. **Exponent reconciliation** (§8.2 "at read against the reading
   window") — the common floor is the minimum over live terms of the
   window actually read; every term is a left shift; i128 accumulator.
   Nothing in the cache is touched.
4. **pow2 rounding rule** (§8.3 "rounded to a power of two") — nearest in
   log2, floor 2^−16 → exactly 0, no renormalization; the rule the
   measured note was produced under. Floor is a knob.
5. **Softmax** — fp64 on the exact scores (§8.4: excluded from the claim
   regardless). `mf_covers_attn` is now derived from all-three-axes-on-
   codebook AND `!softmax_fp`; the old rule (axes only) would have let a
   fully coded variant claim what §8.4 forbids. The C typed vocabulary's
   `mf_covers_attn` field keeps its lint (necessary condition); the
   sufficient one lives in the derivation.
6. **muP `attention_multiplier`** applied to the score in fp64;
   **attention-sink gate** `sigmoid(lse − sink)` applied to the mixed
   output in fp32, outside the AV mix — both declared.
7. **The operand type at the trait seam stays `f32`** (see 6.4 of the
   scoping note, retained below): the variant encodes inside `store` and
   `apply`. The graph-attention `KeySpace` tap is a read-only accessor to
   add beside `AttnCache` when it has a consumer; `apply() -> (out, lse)`
   likewise.
8. **Declarations are read from the core, never asserted by the engine**:
   `lm_attn_declaration()` (lm.h; both cores) returns the merged
   `AttnConf` (worst axis over layers, `softmax_fp` OR-ed, mf derived,
   notes deduplicated); `lm_attn_render()` writes the `fc_conformance`
   attention line from it. The engines' static `fs3_attn_conformance`
   blocks now describe the DEFAULT selection (fp32) and cite this
   variant as what they decline (lint-checked). The C core's variant is
   fp32 by choice; its note names this one.

### 6.4 What is owed (not done, said plainly)

- **Encoder speed.** Brute-force nearest over the enumerated codebook
  (3073 codes at C2, 49 153 at C4) per chunk × 6 exponent candidates —
  the reference algorithm, exact, and slow. Measured (M3, one core,
  `coded/examples/enc_bench.rs`): C2 dh=64 0.36 ms/vector, C2 dh=128
  0.65 ms, C0 dh=64 0.04 ms, C4 dh=64 6.1 ms — i.e. for a 32-layer
  model with 32 Q + 8 K + 8 V heads of 128 at C2, ~1 s per token in the
  encoder alone. Fine for correctness work; a real-model eval needs the exact
  fast search (`fspec3.fastenc` in Python is the model), which must stay
  codeword-identical to the argmin (xcheck_fspec3.py is the gate).
- **Multiplier-free score datapath** (unit-table + twist-table digit-
  serial), for the profile.
- **Quality numbers.** None measured. The weights+attention nll on the
  leaderboard vehicles is a cluster job (never on this laptop): C2 and
  neighbours, pow2 floor sweep, against the fp32-attention control, per
  the reporting rules. The spec's §8.2/§8.3 notes are the v3.x-era prior
  measured on `tools/attn` (spec 3.2), not on this datapath — do not
  quote them for it.
- **The C core has no coded variant** (declared). Cross-core bitwise
  agreement (`test_cores.sh`) is therefore fp32-only for attention.
- **`FC_ATTN` is a runtime knob, not a build one**, so it is not in the
  build-selection stamp; it IS printed by `lm-rs: ops … attn=` and in the
  conformance record on every run.

### 6.5 Retained from the scoping note: why the operand type at the seam stays `f32`

The brief expected `AttnCache::store(&[f32])` to have to become generic
because a coded cache stores codewords. It does not: the codec's own
asymmetry rule (§8) is that the ACTIVATION is placed on the codebook at
inference time, so the projections arrive as fp32 (or, later, as profile
integers) either way, and the coded variant encodes INSIDE `store` and
`apply`. The operand type crosses the trait boundary as what the model
computes; what the cache holds is the variant's business — which is the
whole reason the cache is owned by the variant. Where a generic operand
type IS wanted is the graph-attention tap
(`../graph-attention-tests/docs/engine-compatibility-note.md`, KeySpace:
`type S: Ord` for scores, `keys(layer, head) -> &[K]`), which is a
read-only accessor trait beside `AttnCache`, not a change to it. Its
`apply() -> (out, lse)` request is trivial (the sinks path already
computes `lse`) and should land with the coded variant, when it has a
consumer.


## 7. The EXACT core — BUILT (2026-08-17): no floating point anywhere in the model

David's direction: NO fp anywhere — coded residual, coded KV, Gosper's
tools for everything else. Two implementations now exist and certify each
other:

- **`tools/exact/exact_forward.py`** — the generating implementation
  (Python big ints; conformance.map `tools/exact`).
- **`src/exact.rs`** — the same model in THIS core, selected by
  `FC_EXACT=1` (num-bigint). The fp operators are not run at all.

What both do: every value is a certified dyadic interval (exact
accumulator + exact tail bound — spec §11 G13 output (a)); coded weights
decoded exactly from the .fs3 symbols — embedding/head tables included
(container format fsc 2, 2026-08-17: they are coded tensors); side tensors
(norm gains, sinks, router) read from the artifact's `dyad` kind AS the
(int32 mantissa, int8 exponent) dyadics they are — no conversion (legacy
fs3c 1 fp32 sidecars are read via f32_exact, declared legacy); the arch record's decimal constants parsed as EXACT
rationals from the JSON text (0.22 is 11/50 — the C parser's f32 of it
is part of the fp core's error); linear algebra exact with one outward
rounding to the working precision P (a certified truncation, ball kept);
rsqrt (isqrt; closes G15 computationally), exp, ln, cos, sin, π as
rigorous integer enclosures; MoE top-k and argmax decided only when the
intervals separate, else the sequence is replayed at 2P; residual and KV
cache are exact dyadic Hurwitz 4-vectors = finite β-adic strings
(round-trip proven through `fspec3.numeral.address`). Under `FC_EXACT=1`
the KV cache is the exact one, `lm_attn_declaration` reports
`EXACT/EXACT/EXACT, softmax integer, mf covers attention NO` (the vocab
gained `exact` = 7 in fs3_conformance.h / fspec3.conformance / ops.rs),
`describe_ops` says `core=EXACT`, and `lm_eval` prints the nll as a
**certified interval** with exact decimal rendering — no float touches
it. The ONE float in the exact path is the harness boundary: the
certified midpoint written into the C harness's `float *logits`
(`to_f32_mid`), declared where it happens; `FC_EXACT_DUMP=path` writes
the intervals themselves as exact decimals for exact-vs-exact checks.

**Measured (M3, synthetic fixtures, `runtime/lm/test_exact.sh`):**

| check | llama | mup-dense | mup-moe | mup-moe-swa |
|---|---|---|---|---|
| Rust exact core vs Python exact reference: certified logit intervals **intersect** (1536 each) | 0 disjoint | 0 disjoint | 0 disjoint | 0 disjoint |
| exact eval nll/tok, certified interval (14 tokens, ctx 8) | [5.514629058056, …057] | [5.540103913823, …824] | [5.544934997976, …977] | [5.544824111054, …055] |
| fp32 core's distance from the exact value (its error) | 3.9e-5 | 6.1e-7 | 7.5e-7 | 3.6e-7 |
| §6 coded-attention variant's distance (a different model) | 2.4e-1 | 2.3e-3 | 3.0e-3 | 2.1e-3 |
| speed of the exact core (dh=16, D=64, 2 layers) | ~1 tok/s | | | |

Regressions unchanged: test_cores (C vs Rust bitwise), test_reference,
test_suite, lints.

Consequences and what is owed:
- The fp core is now formally the **approximation** of the model, and its
  error is measured per run by `test_exact.sh`. `LM_IMPL=rust FC_EXACT=1`
  IS the model.
- **Speed.** ~1 tok/s on a toy; on a real model this core is orders of
  magnitude too slow (Python-class big-int intervals per element).
  Making it serve is the next program: fixed-width certified arithmetic
  where the ball allows it, exact where it must be, and the coded GEMV
  feeding intervals — none of it started.
- **Precision policy.** Start P is `FC_EXACT_BITS` (96); certification
  requires argmax separable and logit width < 2^-`FC_EXACT_WIDTH` (40);
  refinement replays the sequence at 2P (never triggered on the fixtures).
- **Artifact (2026-08-17, container format fsc 2 — no fp anywhere in the
  artifact either):** `lib.rs` validates the header (`fsc 2`; `fs3c 1`
  legacy read-only, reported), reads `dyad` side tensors into f32 EXACTLY
  (proven bitwise: fsc 2 fixture vs its fs3c 1 twin, C and Rust cores,
  three MuP families) and `i32` perms; refuses `fp32` in fsc 2.
  `exact.rs` reads dyads and the coded embedding/head tables from the
  artifact itself (`table_exact`/`side_exact`), never through the fp
  core's f32 copies. Certified against `tools/exact/exact_forward.py` on
  all four families: 0 disjoint of 1536 intervals each (measured, M3,
  synthetic fsc 2 fixtures, `runtime/lm/test_exact.sh`).
- Everything in §1–§6 that touched fp — activation grid, fp32 operators,
  the fp32 attention variants, the §6 coded-attention variant's
  placement/pow2/fp softmax — is an EXIT from this model, kept selectable
  and declared, no longer the direction.

## Ternary tensor-class profile binding (spec v4.7 §6.1; 2026-08-23)

`load_cmat` binds T1/T2 streams to the FC_CODE_TRIT kernels: the trit
kernel is selected once per model (`FC_KERNEL_TRIT` or auto within the
code; a Hurwitz name is refused by the registry, never substituted), the
`fc_trit_mat` descriptor borrows the stream's planes (the kctx copies the
descriptor; `CMat` keeps the stream alive), and the shared
`rscale = 2^(e-1)` epilogue is unchanged because both codes hand back the
DOUBLED integer product. `table()` decodes ternary embedding/head tables
exactly (`w = (2t1+t2)·2^(e-1)`, pure Rust trit unpacking — five per
byte); `XMat::from_stream` does the same for the exact core, on the same
(mantissa, exponent) convention as the Hurwitz path, so FC_EXACT=1
covers ternary containers with no approximation. `lm_rebind` applies a
kernel to the tensors of its own code only; `lm_kernel_parity` falls back
to `fc_kernel_select_code(FC_CODE_TRIT, name)` when the plain selection
refuses and the model carries ternary tensors. `lm_kernel_trit` /
`lm_n_ternary` are exported (the engines' conformance assembly calls
them unconditionally — their absence was a link break for LM_IMPL=rust
engine builds between PR #32 and this change). Verified by
`tools/cluster/ternary_rs_job.sh` — MEASURED PASS, the cluster job 1094851
(2026-08-23): link gate both engines, cargo suites, both LM suites under
LM_IMPL=rust incl. the ternary fixtures, rust == c bitwise on the
ternary fixture's logits, exact-core spot-check.
