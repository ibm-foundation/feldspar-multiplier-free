# llama — engine design derived from the spec, not from existing code

Formerly `smollm-v3`: renamed because it was named both for one model and
for a spec major it had outgrown (see `runtime/codec/DESIGN.md` §5). The
engine serves any LlamaForCausalLM shape; SmolLM2-135M is its
verification target, not its scope. The spec version it conforms to is
asserted once, in `spec/conformance.map`.

**Ported onto the shared core, 2026-08-16.** The transformer now lives in
`runtime/lm/` (shared with the `mup` engine); this file is the engine
identity only. That port is what gave this engine the `--kernel` flag,
the multi-ISA backends, kernel parity, and a conformance declaration
assembled from the kernel that actually ran — before it, this engine
called the ladder kernel directly, could not select a datapath, and
published a FIXED conformance string describing a datapath it merely
assumed. Llama has no muP scalars, so it uses identity multipliers and
the classical 1/sqrt(head_dim) attention scale, declared once in
`lm_family_defaults()`.

Verification: `sh runtime/lm/test_suite.sh` (all families, all kernel
pairs, bit-identical logits). The P1 nll-vs-Python check on a real
container remains not-run.

Rule (David, 2026-08-15): design from the spec's normative text; existing
code is a source of mechanics only. Under v4.0 (closed world) almost
nothing is open: every row below cites the section that PINS it. The
one declared choice is the claim class, and each step of the ladder is
exactly one class.

## Target and claim ladder

Target: SmolLM2-135M (LlamaForCausalLM: RMSNorm, RoPE, GQA 9/3, SwiGLU,
tied embeddings), served from an `fsc` container produced by the
record recipe. Three claims, in order, each with a bit-exact check:

| step | claim | spec basis | check |
|---|---|---|---|
| P1 | claim class **weights-only** (§1): coded weight matmuls; attention math, norms, nonlinearities, embeddings fp32 and stated so | §1 claim classes, §8 operand form, §10 | eval-mode nll == Python harness on the same container |
| P2 | claim class **weights+attention** (§1): + §8.1–8.4 attention operands on the codebook (coded K, coded V — pinned, no exact-int alternative — pow2 AV, write-once KV), softmax still fp32 | §8.1–8.4 as pinned by v4.0 | nll vs P1; K/V/AV path bit-identical to the Python weights+attention arm |
| P3 | claim class **profile** (§1): fixed-point residual at (16,8), integer RMSNorm w/ export folds, table SiLU + exact CSD gate, base-2 windowed softmax w/ Newton reciprocal, fixed-point rotary path (c) | §12–§16 as pinned by v4.0 | bit-identical to a Python reference of the same forward — the G10 second implementation |

Note the reorder from the v3.5 draft: v4.0 defines the classes as a strict
ladder (weights-only ⊂ weights+attention ⊂ profile), so the fixed-point
residual stream is not a separable middle step — it belongs to the
profile class together with the integer softmax. P2 is now attention.

P1 is what is built today. It is a *checkpoint*, justified as "matches
the artifact the leaderboard measured" — a verification target, not a
design. P2/P3 are the design.

## Section-by-section: what conformant means, and what is decided

**§8 datapath form (PINNED).** Operand = ⟨codeword, integer 4-block⟩;
per-block ladder x^(m) = β̄^m x, select-add per symbol; accumulator
width W ≥ W_act + (t+T)_max + ⌈log₂K⌉ + 1. Engine: `fs3_ladder` +
`fs3_chunk_dot2` on `int32` blocks. ✔ as built.

**How a residual value becomes the integer block.** Weights-only class
(P1): the class definition says attention/norms/etc. are floating point
and STATED; the conversion of a float residual into the §8 integer
block is therefore inside the stated-fp scope, and P1 uses a per-vector
pow2 grid, printed in the conformance record. Profile class (P3):
PINNED by §16 — the residual stream IS fixed point at (16, 8), so the
block is the residual value's own integer representation; the only
conversion is at the embedding boundary, round-to-nearest-even.

**Coded GEMV output → residual (PINNED, §16).** Row value is an exact
integer times 2^{e_r}/2; requantized to (16,8) by round-to-nearest-even
after every coded GEMV — v4.0 §16 pins this explicitly. No float.

**Residual add (PINNED, §16).** Exact integer add at (16,8); MUSTNOT
saturate; an overflow is a declaration defect → widen W_act (only
widening is permitted; f_a=8 is fixed).

**RMSNorm (§13, PINNED in form, tables TO BE ISSUED).** Sum of squares
exact integer (width 2b+⌈log₂d⌉); α = 1/√v by CLZ exponent extraction
+ 2^8-entry rsqrt seed table on [1,2) + declared Newton iterations;
√d folded into the gain at EXPORT (never divide by d at serve); the
gain folded into the adjacent coded matrix at export. Engine P2:
implement exactly this; the seed table is **generated from the
reference implementation** and declared PROVISIONAL until Appendix B
issues (spec §12–14 tables). Newton count PINNED at two (v4.0 §13). Multiply count: 2·d per
token per norm (§15 budget line).

**Export folds (§13, PINNED, and currently MISSING from the container).**
Three constants MUST fold at export: 1/ln2 into the query projection,
√d into the norm gain, the post-fold gain into the adjacent coded
matrix. The record container has NONE of these — it was produced for
an fp32-served artifact. Consequence: **P2/P3 need a container
exported with the folds** (a converter change, spec-mandated), and the
P1 container is fp32-only by construction. Decision: add an
`--profile-export` mode to the converter that applies the three folds
before coding; P1 stays on the unfolded container.

**SiLU / SwiGLU (§14, PINNED in form, table TO BE ISSUED).** Served
function = clamp outside [x−,x+] (±8 at f_a=8), direct-indexed 2^12
table inside; interpolation MUSTNOT. Gating product: **exact CSD gate
class** (v3.3) — CSD-recode the gate value, apply to the (integer) up
value as sign/shift/add terms; no multiply, no snap loss. Engine P2:
table from the reference construction (PROVISIONAL), CSD gate as in
`gosper_engine.csd_recode` transliterated. Table mode is the ONLY mode in v4.0 (§14; the LFT-piece alternative was
withdrawn from normative text).

**Attention (P1: fp32 within the weights-only class; P2: §8.1–8.4 —
BUILT 2026-08-17 in the Rust core, `FC_ATTN=coded`, `runtime/lm-rs/DESIGN.md`
§6; P3: + §12).** P2: K AND V coded per (token, head) as rate-class objects
with exact argmin over the e-menu (§8.1; v4.0 pins coded V — exact-int
transport is no longer an alternative); KV write-once, exponent
reconciliation at read (§8.2); AV with pow2 attention weights by
shift-add (§8.3, MUST); coded–coded QK in the conjugated form (§8,
pinned). Softmax fp32 in P2 (that is the weights+attention class
definition). P3 softmax per §12: 1/ln2 already folded at
export, scores on the dyadic grid at declared f_s (derived from
W_act, binade, ladder depth — MUST derive and declare, MUSTNOT round
off-grid), windowed base-2 sum at declared (S,f) with the barrel-shift
+ 2^f table, exact-integer numerator/denominator anchored at the
running max, reciprocal by the fixed-point Newton reciprocal — 2^8 seed table
on [1,2), exactly two iterations — the ONLY conformant reciprocal in
v4.0 (§12). (S,f) = (30,8) = the G9 default guard; re-registered when G9
measures.

**Position treatment (§12, PINNED by v4.0 as path (c)).** SmolLM2 is
RoPE-trained and un-healed, so under the profile class the engine MUST
use **fixed-point rotary**: q,k requantized to (16,8) after their coded
projections; per pair (i, i+D_h/2), rotate-half, with cos/sin from the
normative f_r=12 table indexed by (position, i); four exact integer
products per pair, accumulated exactly, ONE round-to-nearest-even back
to (16,8); the products go on the §15 budget as their own line
(2·D_h·(H+H_kv) per token). Floating-point rotary is not conformant
under any class above weights-only. The table is generated from the
reference implementation and PROVISIONAL until Appendix B issues.
Path (c) is transitional by the spec's own words; the G11 heal moves
the checkpoint to path (b) later.

**Embeddings / head (§16, PINNED).** MAY be float; boundary conversion
into fixed point MUST be RNE at the declared format. Tied head reads
the same fp32 matrix on the logits side (out of scope). ✔.

**Multiply budget (§15, PINNED as a declaration).** Engine MUST declare
per-class counts: norm scale 2d per norm, 1/Z one per (token, head)
(division RNE), gating: ZERO under the exact CSD gate, Newton
refinements as declared. Engine P2/P3 print this table at load.

## Multiply budget the engine must print (§15, per class)
norm scale 2·D per norm per token; 1/Z one per (token, head) with two
Newton products; rotary 2·D_h·(H+H_kv) per token (path (c)); gating 0
(exact CSD gate); Newton refinements as pinned. Printed at load under
the profile class.

## What P1 (built) gets wrong against this design, on purpose

- fp32 residual stream, fp32 norms/SiLU/attention: exactly the
  weights-only class definition (§1) — not a drift, a stated class.
- per-vector pow2 activation grid: inside the weights-only class's
  stated-fp scope; replaced under the profile class by the (16,8)
  residual.
- no export folds in the container: P1 serves the unfolded container
  it was measured with; P3 needs the folded export (converter change).

P1 exists to pin one bit-exact target (the leaderboard number) before
anything is changed. Its conformance record says all of the above.
