# Drift training engine — software spec (masterless in-codebook descent)

**Spec of record:** Feldspar codec spec v4.2 (codebook geometry, per-row
exponent, rate classes; §Gosper: transient fractional digits; v3.4
adjacency stencil census; v3.5 streaming/certified-clearance result).
**Gate document:** `docs/fractional-depth-audit-spec-v0_1.pdf` (pre-registered).
**Implementation of record:** `flow/drift_engine.py` (v2 engine, float
accumulator) + `flow/descent.py` (C0-micro harness) + `flow/flow_harness.py`.
**Status:** v1.0, 2026-08-16 — v2 engine as built, plus the v3 design
(string accumulator) that the audit gates. Sections marked **v3** are the
design; everything else is what runs today.

## 1. Purpose

Train a model whose weights live ONLY on the codec's codebook — no
floating-point master weights anywhere — so that the training state is a
small multiple of the served artifact and every intermediate model is
itself a valid, servable Feldspar container. The engine's claim is
"masterless": the trainable state per 4-weight chunk is (a) the stored
codeword (the prefix, ≤ 16 bits at C4) and (b) a bounded accumulator of
desired displacement (float today, ≈ 1–2 bits/weight of digits in v3).

## 2. State (per coded tensor)

- `codes` — the codeword index per chunk (live; commits mutate in place).
  Decoded value of chunk *j* in row *r*: `2^{e_r} · V(code_j)` — the codec
  spec's denotation, no other scale.
- `scale_exp` — per-row exponent e_r (searchable, ±1 moves) or a fixed scale.
- `D` — the accumulator: desired displacement per chunk (a 4-vector in the
  chunk's own coordinates), bounded `|D| ≤ 2·pitch`. **v2:** float32.
  **v3:** a radix-β digit string of fixed fractional depth d below the
  lattice, never truncated; invariant `prefix + D = exact desired value`.
- Anneal level (v2 Lattice48: L0 ⊂ L1 ⊂ L2 truncation ladder; IntGrid:
  LSB truncation) — v3 replaces this by the codec's own rate classes: the
  released digits are the tail digits of the row's class.
- A small **continuous heal set** (norms, routers, embeddings not on the
  codebook) trained by AdamW from the same backward pass. Its size is
  reported (`n_cont`); the R1b arm measured "zero fp anywhere" at +1.09
  nats on the d96 vehicle → SHELVED with that number; the heal set is part
  of the design of record until re-measured.

## 3. One training pass (all versions)

1. Backward at the dequant point (grads are used ONLY for proposals and the
   heal set; the codebook set never sees an optimizer).
2. `update_drift`: `D ← D − κ · pitch · g/rms(g)` per chunk, then clamp
   `|D| ≤ 2·pitch`. κ = 0.125 (operating point of record; R2 sweep). The
   rms is per tensor, so the increment's dynamic range is the shape of the
   normalized gradient distribution — the quantity the fractional-depth
   audit measures.
3. `propose`: virtual target `t = w + D`; candidate = nearest codeword to
   `t` at the current level; keep the top `move_frac` (5%) by squared-
   distance gain. Row exponent ±1 moves proposed the same way.
   **v3:** the candidate set is the 86-offset adjacency stencil of the
   codec tiling (v3.4 census; vertex-transitive, scaled by β^m per depth),
   and a chunk emits ONLY when the certified clearance test (v3.5:
   spatial-hash probe against a finite boundary cover) proves `t` lies
   inside one neighbouring cell; otherwise it stalls. This removes κ's
   threshold role and makes the stall rate a measured quantity.
4. `metropolis_commit`: apply the moves, evaluate the batch loss at the
   new codes, accept if ΔE ≤ 0 or with probability exp(−βΔE); on reject,
   revert and retry with half the moves. β geometric 100 → 2000 over the
   run (first thing to sweep; accept-rate-targeted adaptive β is the named
   fix for commit starvation at κ ≥ 0.25).
5. `consume`: `D ← D − realized displacement` for every committed move
   (sigma-delta error feedback). **v3:** exact in the digit algebra, so the
   noise-shaping property is provable, not empirical.
6. Heal-set optimizer step.

## 4. What is exact and what is float

| quantity | v2 (today) | v3 (design) |
|---|---|---|
| weights | codebook exactly (float codebook table in `codec.py`) | codebook exactly (integer denotation per codec spec) |
| accumulator D | float32 | radix-β string, depth d, never truncated |
| increment | float | encoded to depth d; clip-top safe (immediate emission), floor loss = the audit's quantity |
| proposal test | nearest-codeword (float) | certified clearance (exact) |
| commit test | float batch loss, Metropolis | unchanged (loss is a float diagnostic; correctness of the weights does not depend on it) |
| heal set | float AdamW | float (declared) |

The v3 loop — accumulate, certify, emit, subtract — is closed in the digit
algebra: no floating point in the weight-state path. The loss evaluation
stays float and is declared as such.

## 5. Gates (pre-registered) and their measured status

| gate | bar | status |
|---|---|---|
| G-R2′ gap to the FP twin | ≤ 0.15 nats | PASSED on C0-micro (0.12) and d96 R1a (0.124); characteristic gap 0.12–0.14 across vehicles |
| G-R3′ 3→2 anneal spike recovery | ≤ 50 steps | FAILED strictly (0.19 spike, ~150-step recovery); R3 tests capacity-vs-engine |
| Fractional depth (audit spec §3) | span p1–p99 < 20 digits → fixed depth | **PASSED at four scales** (2026-08-16): 8.7 (toy) / 11.3 (gpt2-124M) / 11.6 (SmolLM2-135M) / 12.3 (SmolLM2-1.7B) digits; ~+1 digit per 10× params; **depth 16** loses ≤ 3e-6 of gradient mass everywhere (depth 8 fails the 1% band from 135M up) |
| mass loss at chosen depth | < 1% early and late | PASSED at depth 16 on all four vehicles (early and late) |
| stranded fraction | > 10% triggers per-chunk gain arm | 0% at gpt2-124M / SmolLM2-135M / SmolLM2-1.7B (vector increments); no gain arm needed |

## 6. Conformance to the codec spec

`flow/codec.py` realises the v4.2 **C0 point set** (48 vertices × 4 shells +
ZERO) but as a float table with its own L0/L1/L2 truncation ladder; it does
not read or write `.fs3` streams and has not been cross-checked against
`fspec3`. UNVERIFIED, stated in `spec/conformance.map`. The v3 design
replaces `codec.py` by `fspec3` (integer denotation, real rate classes,
containers written from training state) — that replacement is the first
implementation step, before the string accumulator.

## 6b. Ternary tensor-class profile as a third code space (2026-08-19)

`drift_engine.TernaryPlanes(depth)` is the sibling of `IntGrid` the ternary
profile proposal names (proposal v0.1 §4; profile reference
`reference/v3/fspec3/ternary.py`; design note
`docs/feldspar-ternary-profile-design-v0_1.md`). State is the weight VALUE
as an integer code in units of the finest plane, `w = s·code·2^(1−d)`, on
the NAF-representable set `|code| ≤ M_d = ⌊(2^{d+1}−1)/3⌋`; the canonical
NAF string is a function of the value (`to_naf`, cross-checked against
`fspec3.ternary` in `test_drift_engine.py`), so no redundant digits live
in engine state and canonicalization is a serialization step whose
bounded carry cannot overflow because `nearest` clamps to the NAF bound.
Level `l` = the `l` finest planes dropped (LSB truncation with the NAF
bound in place of the two's-complement one; the same anneal shape as
IntGrid). Row exponents init by SSE-optimal search (the reference
encoder's rule), so no `c`-style operating constant is introduced.
Selected per run by `cfg["space"] ∈ {"intgrid" (default), "t1", "t2"}`
(`flow_harness.make_space`); `flow_harness.ternary_arms()` is the
same-machinery arm set this harness can run (IntGrid b=4 vs T2 vs T1 vs
FP twin at the R2 anchor knobs). It is NOT gate G-T2 as pre-registered:
that gate names the C0-micro harness (`descent.py`, Lattice48 inlined),
the 48-cell/octave code as the comparand and mixrate rate-matching —
neither the C0-micro port nor per-row depth mixing exists here yet.
Verification: `test_drift_engine.py` unit invariants (truncation
idempotence within the NAF bound, nearest∘dequant identity, NAF export,
sigma-delta consumption exactness) and two E2E synthetics
(TernaryPlanes d=2 with plane-drop anneal, d=1 flat) at the IntGrid bar
(≤ 1.2× the oracle-quantization floor; measured 0.98× / 0.99×,
2026-08-19, CPU, seconds).

## 7. Verification

`flow/test_codec.py`, `flow/test_drift_engine.py` (seconds, CPU) before
any run; every sweep carries its own FP twin (internal comparisons only);
numbers of record and regime annotations in `flow/docs/LAB_NOTEBOOK.md`.
The audit hook (`FLOW_LOG_INCREMENTS`, `P7_LOG_INCREMENTS`) records the
increment actually integrated; `tools/qat/fractional_depth_audit.py`
`--selftest` must pass.

## 7b. Stencil move alphabet — implemented and measured (2026-08-16)

`tools/qat/stencil.py` reproduces the v3.4 census (86 offsets, Nrd ≤ 5)
and builds per-class neighbour tables: neighbours of codeword k are the
codewords whose value differs from v_k by 2^o·β^t·n, n in the stencil
(exact value hash). C0…C4: median 31/31/41/48/52 neighbours, max 86, no
isolated codeword. Used as the drift proposal set (`P7_PROPOSE=stencil`,
default): 5× cheaper per pass than the full-book search and better on
SmolLM2-135M (leaderboard §H round 2). Two facts learned: (a) the
Metropolis test MUST use a fresh minibatch (same-batch acceptance is
biased — with cheap proposals it accepted 1.3M moves/pass while held-out
loss rose); (b) the same-frame stencil is a strict subset of the
codebook's Voronoi adjacency — moves that change octave or twist frame
are not stencil moves; gpt2's drift wants them (proposal count 30×
lower than SmolLM2's). The certified-clearance emission test is still a
stand-in (gain < 0); the string accumulator is not started.

## 7c. Gate value from the LM vehicles (2026-08-17): the commit test

Rounds 1–4 on gpt2-124M / SmolLM2-135M (leaderboard §H): with the
paired fresh-batch Metropolis test at 8×512 tokens and β 100→2000, the
engine's committed moves are neutral while the fp heal set is training
and cost +0.01 nats once it has converged (round 4, from the STE
optimum). The batch-to-batch loss noise (~0.01–0.02) exceeds the loss
change of ~100 chunk moves, so the chain diffuses. Pre-registered
consequence: v3's commit rule MUST certify a move against a noise floor
— larger evaluation batches, or improvement on two independent batches,
or a per-tensor local test — before the string accumulator is worth
building; the state-size claim stands, the quality claim does not yet.

## 8. Implementation order for v3 (proposed, not started)

1. `codec.py` → `fspec3` (integer denotation, per-row e, rate classes;
   containers written from training state; conformance verified).
2. String accumulator at depth d = 16 (LM-scale audit 2026-08-16), in-format add with bounded carry; invariant checked in
   tests against a float shadow (test scaffolding only).
3. ~~Stencil move alphabet (86 offsets)~~ DONE 2026-08-16 (§7b) + certified clearance emission;
   stall rate reported every eval; frame-change moves (octave/twist) as a second alphabet.
4. A/B against v2 at matched budget on C0-micro, then the LM vehicles.
