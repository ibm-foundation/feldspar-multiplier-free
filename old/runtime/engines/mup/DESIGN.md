# mup — engine design spec (MuP-family LM on the fc_gemv kernel layer)

**Spec of record:** Feldspar codec spec v4.4
(`spec/feldspar-codec-spec-v4.4.tex`) — §1 claim classes, §8 datapath
form, §10 encoder-side freedom, §11.3 conformance declaration, §12–§16
integer profile.
**Kernel layer:** `runtime/kernels/gemv/DESIGN.md`.
**Status:** v1.0, 2026-08-16.

Designed from the spec's normative text; existing engines
(`llama`, `moe-swa-v1`) are a source of mechanics only.

## 1. Target family

| release | architecture | sizes | this engine |
|---|---|---|---|
| muP dense | dense (`mup`) | 3B, 8B, 30B | **served** |
| muP dense | dense, same architecture | 3B, 8B, 30B | **served** |
| MuP MoE | MoE (`mup-moe`) | — | **full forward** |
| MuP MoE, sliding window | MoE + sliding-window (`mup-moe-swa`) | — | **full forward** |

Because 4.1 and 4.2 share one architecture across all three sizes, those
six models are **six architecture records and zero code changes**. That is
the design goal: architecture is data.

## 2. Architecture is data, not code

Everything shape- or scalar-valued comes from `arch.json` beside the
container (`tools/ptq/write_arch.py` generates it from an HF
`config.json`; a raw `config.json` in the container directory is read
directly as a fallback, since the field names are the same).

**The engine refuses to start without it.** MuP is a Llama-shaped
graph plus four muP scalars:

| scalar | what it does |
|---|---|
| `embedding_multiplier` | scales the embedding lookup |
| `attention_multiplier` | **replaces** `1/sqrt(head_dim)` as the QK scale |
| `residual_multiplier` | scales each block's contribution to the residual |
| `logits_scaling` | divides the logits |

None has a safe default. If `attention_multiplier` were defaulted to
`1/sqrt(d)` the model would still run and still emit plausible numbers,
and every one of them would be quietly wrong. A missing field is a hard
error naming the field — a silently wrong number is worse than a missing
one. `write_arch.py` applies the same rule at generation time.

The MoE and sliding-window fields (`num_local_experts`, `num_experts_per_tok`,
`shared_intermediate_size`, `sliding_window`, `layer_sliding`,
`attention_sinks`) drive real forward paths. An arch string this engine
does not serve is **refused**, not silently served as something else —
including a Llama record, which belongs to the `llama` candidate.

This file is thin on purpose: the transformer lives in `runtime/lm/`,
shared with the `llama` engine. What stays here is the engine identity —
which families this candidate serves, and the declaration it publishes.

## 3. Claim class and what is on the codec

Claim class: **weights-only** (spec v4.4 §1) by default; **weights+attention**
under `LM_IMPL=rust FC_ATTN=coded` (2026-08-17: the §8 coded variant in
`runtime/lm-rs/src/ops.rs` over `runtime/lm-rs/coded`, see
`runtime/lm-rs/DESIGN.md` §6). The engine does not decide which: it reads
the effective declaration from the core (`lm_attn_declaration`) and
prints it — QK/AV/KV on-codebook, softmax fp, multiplier-free claim over
attention NO (§8.4, derived).

- **On the codec, exact:** every weight matmul — q/k/v/o, gate/up/down,
  and the head when the container codes it — through `fc_gemv`.
- **Declared fp32:** RMSNorm, RoPE, attention math (QK, softmax, AV), the
  KV cache, SiLU, residual adds, embeddings, tied head, and all four muP
  scalars. Attention is stated explicitly, never a silent exception
  (CLAUDE.md rule 3): QK fp32, AV fp32, KV cache fp32, and the
  multiplier-free claim does **not** cover them.
- **Declared approximation (§10):** activations enter the §8 integer
  4-block through a per-vector power-of-two grid. Inside the weights-only
  class this conversion is stated-fp scope. The profile class replaces it
  with the (16,8) fixed-point residual (§16) — a later rung.

Nothing here snaps. No skeleton, no `b=0`, no discarded residual
(CLAUDE.md rule 2).

## 4. The kernel choice, and why the declaration cannot drift

The datapath is a runtime flag (`FC_KERNEL`), not a build fork. Available
kernels and their claims come from the kernel layer; the important
property is that **`fc_conformance` is assembled at load time from the
kernel that was selected**. There is no fixed declaration string to fall
out of date, and no way to publish a record for a datapath that did not
execute (spec §11.3).

Concretely, the same engine reports:

```
FC_KERNEL=lut      mult-free = partial: weight matmuls only, via kernel 'lut'
                               (select, add, subtract, shift, compare)
FC_KERNEL=dq-neon  mult-free = no — kernel 'dq-neon' is a dequant-and-multiply
                               datapath. It is bit-exact to the multiplier-free
                               reference and therefore CONFORMANT (spec v4.4 §1);
                               it simply does not carry the multiplier-free
                               claim. Select FC_KERNEL=lut to claim it.
```

Note what the second one does *not* say: it does not call itself a
degradation. Per spec v4.4 §1 and CLAUDE.md rule 4, exactness is the
conformance condition; dequant-and-multiply forfeits a claim, not
correctness.

**Auto-selection picks the fastest available kernel, which today is a
dequant one.** That is deliberate: an engine that needs the
multiplier-free claim must ask for it. Multiplier-free is a claim you
make, not a default you inherit.

## 5. Verification

`sh runtime/lm/test_suite.sh` — the whole suite, required before any
commit touching this engine, `runtime/lm/`, or the kernel layer. It
proves every family runs a full forward and that swapping the coded-GEMV
datapath does not move a single logit bit. See `runtime/lm/DESIGN.md` §5
for the measured result and for the use-after-free the sliding-window fixture
caught.

| check | what it proves | status |
|---|---|---|
| kernel layer T1/T2/T3 | every GEMV datapath int64-identical | **measured** |
| suite: full forward per family | dense, MoE and sliding-window graphs all execute | **measured** |
| suite: kernel parity | that identity survives a whole model graph | **measured** |
| eval-mode nll vs the Python harness | the engine serves what the leaderboard measured | **not-run** (needs a real container) |

No LM-quality number has been measured with this engine. Every claim
above is exactness and plumbing on synthetic random-weight containers.

## 6. Running it

```
make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE=mup fc_bench
python3 tools/ptq/make_test_container.py --out /tmp/gr --arch mup-moe-swa
FC_KERNEL=lut runtime/fc_bench /tmp/gr --runs 1
FC_KERNEL=ref FC_KERNEL_PARITY=dq-neon runtime/fc_bench /tmp/gr --runs 1
FC_EVAL_IDS=<int32 token file> runtime/fc_bench <container>
sh runtime/lm/test_suite.sh                       # the whole suite
```

`--arch` selects the family the fixture emits: `mup-dense`,
`mup-moe`, `mup-moe-swa` (or `llama`, for the other engine).

Environment: `FC_KERNEL`, `FC_KERNEL_PARITY`, `FC_PARITY_TOKENS`,
`FC_CTX`, `FC_AGRID`, `FC_EVAL_IDS`, `FC_EVAL_SHARD`, `FC_MAX_TOKENS`.

## 7. Not done, in priority order

Now tracked in `runtime/lm/DESIGN.md` §6, since they belong to the shared
core rather than to this front-end. In short: the tokenizer (ids in / ids
out today, stated plainly), validation against real weights, threading,
and batched prefill.
5. ~~Attention on the codebook (§8)~~ — served by the Rust core's coded
   variant (`FC_ATTN=coded`, `runtime/lm-rs/DESIGN.md` §6); owed there:
   encoder speed, the multiplier-free score datapath, quality numbers.
   **The integer profile (§12–16)** remains the rung above.

## 8. Known limits

- No LM-quality number has been measured with this engine. Every claim
  above is about exactness and plumbing.
- The synthetic fixture cannot detect a wrong muP scalar (it would have to
  be compared against a reference forward). That check belongs with the
  first real container, against the Python harness.
