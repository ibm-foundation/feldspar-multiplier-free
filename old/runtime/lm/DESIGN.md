# runtime/lm — the shared transformer core: design spec

**Spec of record:** Feldspar codec spec v4.4
(`spec/feldspar-codec-spec-v4.4.tex`) — §1 claim classes, §8 datapath
form, §10 encoder-side freedom, §11.3 conformance declaration, §12–§16
integer profile.
**Layers below:** `runtime/codec/DESIGN.md`, `runtime/kernels/gemv/DESIGN.md`.
**Status:** v1.0, 2026-08-16.

## 1. Why this exists

`llama` and `mup` were ~90% the same C — the same container loading,
coded GEMV, RMSNorm/RoPE/attention/SwiGLU, the same eval and generate
loops. Two copies is two places for a bug and two conformance stories,
and they had **already drifted**: one of them never reached the kernel
layer at all, so it could not take a `--kernel` flag, had no ISA
backends, and published a conformance record that was a fixed string
describing a datapath it merely assumed.

One core, one set of flags, one declaration mechanism. Dependency
direction: `codec ← kernels/gemv ← lm ← engines`.

## 2. Architecture is data

A model family is an `lm_arch` record read from `arch.json`, not a code
path chosen at compile time:

| varies | field |
|---|---|
| dense vs MoE | `mlp`, `n_experts`, `top_k`, `shared_ff` |
| full vs sliding attention | `sliding_window`, `layer_sliding[]` |
| attention sinks | `has_sinks` |
| muP scalars | `emb_mult`, `attn_mult`, `res_mult`, `logit_scale` |

**Mandatory fields have no defaults.** A field whose absence would change
the numbers is a hard error naming the field. MuP's four muP scalars
are the motivating case: `attention_multiplier` silently becoming
`1/sqrt(d)` leaves a model that runs, emits plausible numbers, and is
quietly wrong.

**Genuine defaults are declared once**, in `lm_family_defaults()`. Llama
has no muP scalars — that is not a gap in the record, it is what the
architecture means — so it gets identity multipliers and the classical
`1/sqrt(head_dim)` attention scale, stated in one place rather than
scattered through the forward pass.

An unrecognised architecture is **refused**, never served as whatever is
closest.

## 3. Families served

| family | released as | MLP | attention | status |
|---|---|---|---|---|
| `llama` | SmolLM2, any LlamaForCausalLM | dense | full | full forward |
| `mup-dense` | muP dense — 3B, 8B, 30B | dense | full | full forward |
| `mup-moe` | MuP MoE | MoE + shared expert | full | full forward |
| `mup-moe-swa` | MuP MoE, sliding window | MoE + shared expert | sliding window + sinks | full forward |

Sizes are records. muP dense and 4.2 share one architecture across all
three sizes, so those six models are six records and zero code changes.

## 4. What is on the codec, and what is declared fp32

**On the codec, exact, through `fc_gemv`:** attention q/k/v/o, the dense
gate/up/down, **every MoE expert's** gate/up/down, and the shared
expert. That completeness is what makes `--kernel` meaningful for a whole
model rather than part of one.

**fp32 and DECLARED:** RMSNorm, RoPE, QK/softmax/AV, the KV cache, the
attention-sink LSE scaling, SiLU, the MoE router and its top-k gating,
residual adds, embeddings, tied head, and the muP scalars.

**Declared approximation (§10):** activations enter the §8 integer 4-block
through a per-vector power-of-two grid. Inside the weights-only claim
class this conversion is stated-fp scope; the profile class replaces it
with the (16,8) fixed-point residual (§16), a later rung.

Nothing snaps. No skeleton, no `b=0`, no discarded residual.

### Pinned details worth stating

- **MoE gating order.** Top-k selection FIRST, then softmax over the
  selected logits only — the MuPMoe order. Softmaxing over all
  experts and then truncating gives different weights.
- **Sliding window.** Keep `t > pos - W`; a layer with no window sees the
  whole prefix. The per-layer pattern comes from the record.
- **Attention sinks.** `out *= sigmoid(lse - sink_h)` with `lse` the
  log-sum-exp of the **masked** scores, computed from the running max and
  denominator already in hand rather than walking the softmax twice.
- **MoE tensor naming** follows the public `mupmoe` convention:
  `layers.<l>.block_sparse_moe.router`,
  `layers.<l>.block_sparse_moe.experts.<e>.{gate,up,down}_proj`,
  `layers.<l>.shared_mlp.{gate,up,down}_proj`. If real MuP MoE
  configs disagree, the fix is a naming table in the converter, not C.

## 5. Verification

`sh runtime/lm/test_suite.sh` — required before any commit touching
`runtime/lm/`, `runtime/kernels/gemv/`, or an LM engine. Two properties:

1. every family runs a **full forward**;
2. for each, swapping the coded-GEMV datapath does not move a single
   logit bit.

(2) is the engine-level statement of the kernel layer's contract. The
kernel test proves bit-exactness per GEMV; this proves it survives a
whole graph — permutations, per-row exponents, mixed rate classes, muP
scalars, expert routing, sliding windows and sinks included.

Result `(lm suite, synthetic random-weight containers, 2 layers D=64
H=4/2 FF=128 V=256, mixed rate classes C0–C4, MoE 4 experts top-2 +
shared 32, window 8 on alternating layers, 12 tokens, local M3,
measured)`:

```
llama · mup-dense · mup-moe · mup-moe-swa
  forward: ok
  48 ordered kernel pairs (ref/lut/dq/dq-neon), 0/256 logits differ
```

Fixtures are built by `tools/ptq/make_test_container.py` with **random
weights**: they test plumbing and exactness, never quality. No quality
number may be quoted from them. Their column permutations, mixed rate
classes, alternating sliding/full layers and spread sink values exist so
those paths are exercised rather than trivially satisfied.

## 5a. The independent reference

`sh runtime/lm/test_reference.sh` — the check kernel parity **cannot** be.

Parity compares the engine to itself. It is blind to a muP scalar applied
in the wrong place, MoE gating softmaxed before top-k instead of after, an
off-by-one sliding window, or a sink taking the unmasked log-sum-exp:
every one of those is bit-identical across kernels and wrong in all of
them. `tools/ptq/ref_forward.py` is a second implementation in numpy,
written from the architecture description rather than transliterated from
the C, reading the same container and the same fixed token sequence.

It is **not** a bit-exactness check and does not pretend to be — fp32
engine vs float64 reference differ in the last bits by construction. It
is a structural check, and the report prints the margin so the gap
between noise and tolerance is visible rather than assumed.

`(ref_forward vs C engine, synthetic containers as above, 6 positions,
local M3, measured)`:

| family | max relative Δ | margin inside tolerance |
|---|---|---|
| llama | 4.2e-5 | 12× |
| mup-dense | 5.2e-7 | 961× |
| mup-moe | 1.1e-6 | 448× |
| mup-moe-swa | 1.3e-7 | 3989× |

**Tolerance is set by measurement, not taste.** Worst observed noise is
4.2e-5 (llama, whose residual multiplier is 1 so activations do not
damp); the weakest negative control lands at 5.4e-3. The default 5e-4 is
roughly the geometric mean — ~12× above noise, ~11× below the weakest
real bug. Re-derive both before moving it.

**A check that cannot fail is not a check.** The script ends with a
negative control that injects a realistic structural bug —
`attention_multiplier` replaced by the classical `1/sqrt(head_dim)`,
precisely the silent default this whole design exists to refuse — and
requires the comparison to fail. The controls are deliberately not 1%
nudges: a small perturbation can sit under any sane tolerance and prove
nothing. (The first version used a 1% nudge, it passed, and that told me
the threshold was worthless.)

**It immediately found a real bug.** The MoE path disagreed by 2.0e-2 —
four orders of magnitude above the dense case. Cause: `mlp_moe`
accumulated into `m->mlp_out` while `ffn_apply` wrote each expert's
output into that same buffer, so the accumulation degenerated to
`out[j] += gate*out[j]` — every expert rescaling the running sum instead
of adding to it. Bit-identical under every kernel, so parity saw nothing.
After the fix the MoE margin went from FAIL to 448× inside tolerance.

**The suite earned its keep immediately.** It found a use-after-free that
the dense and MoE fixtures could not reach: `lm_open` shallow-copied the
`lm_arch` struct, so `m->a.layer_sliding` aliased the caller's buffer,
which every engine frees after `lm_open` returns. Only the sliding-window family
allocates that array, so only sliding-window touched freed memory — and it
presented as a *nondeterministic kernel parity failure*, which is exactly
the shape of bug that a "looks fine when I run it" check never catches.

## 5b. Tokenizer

`sh runtime/lm/test_tokenizer.sh` (needs `TOK_PYTHON` — see below).

`tok.c` is a byte-level BPE tokenizer. Everything needing Unicode tables
or JSON happens at conversion time in `tools/ptq/make_tokenizer.py`:
vocabulary entries arrive as RAW BYTES (byte-level alphabet already
undone) and the `\p{L}` / `\p{N}` codepoint classes arrive as explicit
ranges, so the C handles bytes and one fixed pre-tokenizer pattern.

Two patterns, both implemented with the backtracking the originals
actually require rather than an approximation that agrees on ASCII:

| pattern | used by |
|---|---|
| `cl100k` | every MuP tokenizer checked — 4.0-micro, 4.1-3b, sliding-window |
| `gpt2` | SmolLM2 (plus its `Digits` individual-digit stage), gpt2 |

Anything else — a normalizer, an unknown Split regex, a non-BPE model —
is **refused** with the reason. Silently falling back to a nearby pattern
gives a tokenizer that works on ASCII and diverges on real text: invisible
in testing, wrong in production.

**Correctness is defined by the authoritative library, not by this
implementation.** `tokenizer.golden` is produced by `tokenizers` itself
and the C must reproduce every id exactly. Nothing in this repository is
allowed to be the reference: a tokenizer checked against another
implementation I also wrote proves only that the same mistake was made
twice, and one that is merely self-consistent silently shifts every id
and every downstream number with it. Without the real library the script
SKIPS and says so, rather than passing on weaker evidence.

`(tok_test vs tokenizers 0.22.2, 760 cases each — 25 handpicked plus 600
deterministic boundary-fuzz plus explicit repeat cases, local M3,
measured)`:

| tokenizer | pattern | vocab | result |
|---|---|---|---|
| dense-model | cl100k | 100352 | 760/760 exact, 0 round-trip failures |
| mup-moe-swa | cl100k | 100352 | 760/760 exact |
| dense-model | cl100k | 100352 | 760/760 exact |
| SmolLM2-135M | gpt2 | 49152 | 760/760 exact |
| gpt2 | gpt2 | 50257 | 760/760 exact |

The fuzz is boundary material rather than prose, because what breaks a
pre-tokenizer is the seams: a digit run crossing the 3-cap, whitespace
before end-of-string versus before a word, a CR/LF buried in a
punctuation run, a script change mid-word.

**It caught a real divergence.** SmolLM2 failed 99 of 760 until the
`Digits` stage was fixed to split on the **Unicode** numeric property
rather than ASCII `0-9` — U+2160 ROMAN NUMERAL ONE and U+0663
ARABIC-INDIC THREE stayed glued to their neighbours. Invisible on English
text, wrong everywhere else, and exactly what a handpicked English corpus
would have missed.

**A vocabulary need not cover all 256 bytes.** SmolLM2 omits 21, mostly
lead bytes that cannot occur in valid UTF-8. That is not a load error —
refusing would reject a tokenizer usable for every text it will ever see
— but encoding a byte with no token FAILS LOUDLY rather than dropping it
and returning ids that are quietly wrong.

Generation is text-in/text-out when `tokenizer.fct` sits beside the
container, and token-ids-in/ids-out when it does not, saying which at
load.

## 6. Not done

1. **Real-weight validation.** The independent reference (§5a) closed the
   structural half of this — a wrong muP scalar or gating order IS now
   caught. What remains is that all fixtures are synthetic: nothing has
   been run on real trained weights, so nothing here speaks to QUALITY,
   and a shared misreading of the architecture (both implementations
   wrong the same way, e.g. if the real MuP MoE tensor layout differs
   from the public convention) would still pass. That needs eval-mode nll
   vs the Python harness on a real container.
3. **Threading.** Single-threaded. Kernel contexts are per-thread by
   construction, so row-blocked parallelism over the coded GEMV is the
   obvious first axis.
4. **Prefill batching.** One token at a time; there is no batched prefill
   path, which is the main reason prompt processing is slow.
5. **§8 attention operands** — implemented in the RUST core only
   (`runtime/lm-rs/src/ops.rs` AttnCoded, `FC_ATTN=coded`; design in
   `runtime/lm-rs/DESIGN.md` §6). This C core stays fp32 by choice and
   says so through `lm_attn_declaration()`; the engines print whichever
   core's declaration they linked. **The §12–16 integer profile** is the
   rung above in both cores.
