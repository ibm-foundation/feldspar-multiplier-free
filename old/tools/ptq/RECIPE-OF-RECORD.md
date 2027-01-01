# PTQ recipe of record — software spec for `tools/ptq/gpu_ptq_search.py`

**Spec of record:** Feldspar codec spec v4.2 (`spec/feldspar-codec-spec-v4.2.tex`).
**Status:** v1.0, 2026-08-16. This document is the spec of the CONVERTER: what
it does, in what order, which choices are pinned and why, and how the
result is verified. The codec spec governs the artifact it writes (the
`fsc` container format 2, stream minor 2); the encoder strategy is non-normative
under codec §10 — this document is what makes it reproducible anyway.
Any change to a default is a change to this document, in the same commit,
with the measurement that justified it.

## 1. What it produces

One `fsc` container per run: every weight matmul of a causal LM coded on
the v4.2 codebook (per-row exponent, per-row rate class, packed stream),
the input embedding table (and position table where the architecture has
one) coded, the output head untied and stored int16×2^k dyadic, biases and
norms int16×2^k dyadic, plus sidecars (column permutation per tensor,
centering-corrected biases). Attention (Q·Kᵀ, softmax, ·V, KV cache) is fp32
torch and is DECLARED so in the container's X1 record: every artifact from
this converter is of the **weights-only claim class**. The multiplier-free
claim covers the weight matmuls only.

Alongside, one printed record: fp32 reference nll, quantized nll, the
dyadic-sidecar nll (the artifact's true number), the serialized rate in
bits per coded weight (PRIMARY rate figure — the stream bytes divided by
the coded weight count), the RD coded-rate estimate (secondary), the
per-window nll arrays (for paired comparisons), and the X1 declaration.

## 2. Inputs

- Model: any HF causal LM of the GPT-2 family (Conv1D weights, `transformer.*`)
  or the Llama/MuP family (`model.layers.*`). Others: extend `get_arch`.
- Fixture (`tools/fixtures/token_ids_*.npz`, the ONE copy): `calib` = 128
  strided sequences × 512 tokens from the training split; `eval` = the
  standard 31-window × 512-token wikitext-2 test slice; `train` for QAT.
  Calibration never touches test.

## 3. The algorithm, in order

1. **fp32 reference.** `nll(model, eval)` on the unmodified fp32 model. Every
   quality figure is a difference from this number, on these windows.
2. **Calibration statistics per coded tensor.** Per input column: E[x²],
   the full second-moment matrix H = E[x xᵀ], and the mean μ, from the
   calibration sequences. **Sequential (per-block) calibration** is ON:
   statistics for block *i* are collected with blocks < *i* already
   quantized (audit round 1: the single largest low-rate win, −0.4 to −0.6
   nats at 2.25 bpw on both models; a no-op at fixed C2).
3. **Centering** is ON: statistics are centered (H − μμᵀ, E[x²] − μ²), the
   weights are quantized against centered inputs, and the exact bias
   correction (W − Ŵ)μ is folded into the layer bias (materialized for
   bias-free architectures). Frame verified in audit round 1.
4. **Column permutation search** (record recipe only): the 4-weight
   grouping is a variable. Batched 2-opt steepest descent over column
   swaps on 512 sampled rows, 1,000,000 proposals, scored by the free
   activation-weighted argmin cost on the C0 (193-codeword) book at the
   row's searched exponent. Always the C0 book whatever class is encoded
   (the C4 book is a 768 GiB scoring tensor). Measured worth: 0.016 nats
   at gpt2/C4, 0.043 combined with propagation at SmolLM2-1.7B/C4.
5. **Per-row exponent e** by search over e₀+{−3..+1} (e₀ = round log₂ of
   the row's live rms) minimizing the activation-weighted argmin cost on
   the class's own book, chosen from the ORIGINAL weights (one pass;
   choosing e from the propagated residual measured worse: +0.025 vs
   +0.016 at gpt2/C4).
6. **Rate class per row.** Fixed class (`P2_RD=0`, class = `P2_RC`) or
   rate–distortion (`P2_RD=1`): each row priced at each class, λ bisected
   per tensor to a target mean coded bpw; each row is priced on each
   class's own book at the row's exponent, and — item 29, fixed
   2026-08-16 — the exponent is then RE-SEARCHED on the row's assigned
   class (`P2_JOINT_E=1`). Without it a C4 row kept a C0-searched exponent
   and RD mixing sat 0.04–0.11 nats below the fixed-class curve above 3
   bpw (gpt2 RD 3.75: +0.075 → +0.049; SmolLM2 RD 3.75: +0.392 → +0.283).
7. **Block quantization with GPTQ-style propagation** (record recipe):
   columns are processed 4 at a time in permuted order. Each block's
   codeword is the activation-weighted argmin over the class's book
   (weights = the diagonal E[x²]; the "exact" block inverse-Hessian
   metric was tried and REJECTED: worse on synthetic data, catastrophic on
   gpt2, +2.2). The block's rounding error is fed into the not-yet-quantized
   columns using the **inverse Hessian of the still-free columns** —
   computed from the upper Cholesky factor of H⁻¹ (block form of GPTQ's
   Cholesky trick). The previous code used sub-blocks of the full inverse
   (correct only for the first block); the fix moved gpt2/C4 from +0.053 to
   +0.016 and is verified by `tools/ptq/test_propagation.py`
   (synthetic, CPU) — that test must pass before any run.
   Damping 0.01 × mean diagonal (per-column damping measured worse on
   gpt2 in two rounds, tie on SmolLM2). `P2_ALGO=actw` skips 4 and 7
   (identity order, no propagation): the baseline algorithm.
8. **Embeddings and head (fsc 2, 2026-08-17 — no fp32 in the artifact)**:
   the token table coded at `P2_EMBED_RC` (C2), the position table (gpt2
   `wpe`) at `P2_POS_RC` (C4; talk-session-001, measured: C4 −0.0059 vs
   C2 +0.0211 for +0.006 bpw whole-artifact), and the HEAD untied and
   coded as its own tensor `lm_head` at `P2_HEAD_RC` (C4 until
   sleepy-clarke-feb36b-001 lands its MuP measurement — the head can
   no longer stay fp32; `P2_EMBED=0` refuses before the search). Plain
   per-row argmin with searched exponent (no input activation to weight
   by). Measured token-table cost: C2 +0.02 (gpt2 position) / +0.09
   (gpt2 token) / +0.15 (SmolLM2-135M); C4 +0.0217 on gpt2's token
   table for +0.311 bpw — a rate-distortion choice, so C2 stays the
   default and is exposed to the quality-first search. Item 30 CLOSED
   2026-08-17: the table encode runs on the GPU
   (`fspec3.fastenc_torch.encode_tensor_torch`, row-blocked, same
   argmin/objective as the numpy reference — checked in
   `tests/test_fastenc_torch.py`); the CPU path had not finished gpt2's
   50k×768 table at C4 inside 5 h.
9. **Side tensors are exact dyads (fsc 2)**: biases, norms, sinks, router
   are stored as the exact dyadic each f32 already is (kind `dyad`,
   int32 mantissa + int8 exponent, LOSSLESS; loaders read it back into
   f32 bitwise). The former step-9 SNAP to int16×2^k per-tensor scale
   (`P2_DYAD=1`) is OFF in the quality-first grid from 2026-08-17 (the
   format made it pointless and it is a lossy snap under the no-snap
   rule); it remains selectable and LABELLED for reproducing earlier
   cells (`QG_DYAD=1`), whose numbers stand as measured. Permutations,
   gauge/diag indices and the had4 flag are kind `i32`.
10. **Serialize** (packed stream, minor 2) and print the primary rate from
    the bytes on disk. Container declaration built from the knobs, never a
    fixed string (audit item 27). **Provenance** (item 33, 2026-08-17):
    every container carries `provenance.tsv` — producer + this document's
    version, repo commit (+dirty flag; on the cluster mirror from
    `.repo-stamp`, written by `tools/cluster/stamp.sh` before each sync),
    spec pin, model, fixture sha256, the measured fp32 reference, EVERY
    effective knob, job id/host/date — and the manifest cites its sha256.
    QAT outputs add the parent container's provenance hash (lineage). A
    container without it reads as UNATTRIBUTED (verifier and C loaders
    say so).

## 4. Knobs and pinned defaults

| knob | default | why (measured) |
|---|---|---|
| `P2_ALGO` | record | actw is the control; record wins below ~3 bpw and, with the propagation fix, at ≥ 4 bpw too |
| `P2_SEQ_CALIB` | 1 | round 1: −0.4 to −0.6 at 2.25 bpw |
| `P2_CALIB_SEQS` | 0 (= all 128) | round 2: helps SmolLM2 record and gpt2 actw |
| `P2_CENTER`, `P2_DYAD` | 1, 1 (job scripts) | exact bias correction; artifact-true numbers |
| `P2_DAMP` | mean | round 2: diag worse on gpt2 (+0.08), tie on SmolLM2 |
| `P2_PROP` | chol | round 5: +0.053 → +0.025 (gpt2/C4) |
| `P2_BLOCK_METRIC` | diag | round 5: hinv rejected (+2.2) |
| `P2_TWO_PASS` | 0 | round 5: +0.025 → +0.016 |
| `P2_JOINT_E` | 1 | item 29: −0.03 to −0.11 at ≥ 3.5 bpw RD (round 2's "no gain" was at 2.25 bpw) |
| `P2_PERM_ROWS` | 512 | round 2: no gain vs 2048 |
| `P2_PROPOSALS` | 1,000,000 (job scripts) | 005 proposal-budget sweep |
| `P2_PERM` | search | identity is the A/B control (−0.016 at gpt2/C4) |
| `P2_EMBED`, `P2_EMBED_RC` | 1 (REQUIRED, fsc 2), C2 token table | talk-session-001: token C2→C4 = +0.068 for +0.311 bpw → rate solve, not a default |
| `P2_POS_RC` | C4 | talk-session-001: position table C4 −0.0059 vs C2 +0.0211, +0.006 bpw |
| `P2_HEAD_RC` | C4 (provisional) | sleepy-clarke-feb36b-001 (MuP head ladder C2/C3/C4) — pending |
| `P2_DYAD` | 0 in the grid (was 1) | fsc 2 stores exact dyads; the int16 snap is a labelled option for reproducing pre-2026-08-17 cells |
| `P2_RD`, `P2_RD_TARGET`, `P2_RC` | per run | RD mixing now on the fixed-class curve (joint-e); fixed class still simplest at ≥ 4 bpw |
| `P2_INT_*`, `P2_ACTORDER`, `P2_ALGO=int_rtn/int_gptq/ref_gptq` | controls | textbook comparators; `ref_gptq` = vendored IST-DASLab code, our `int_gptq` matches it to 1e-9 |

## 5. Verification (what must be true before a number is quoted)

- `tools/ptq/test_propagation.py` PASS (propagation beats no-propagation
  and the legacy inverse on synthetic data; int GPTQ beats RTN; ours ==
  reference GPTQ).
- fp32 reference equals the model's known value (gpt2 3.6220, SmolLM2-135M
  2.9642, SmolLM2-1.7B 2.3053) — a different value means a corrupted
  model load (HF-cache race, 2026-08-15) and the run is invalid.
- The container's declaration matches the knobs (built at write time).
- The dyadic-sidecar nll is the quoted number; the serialized bpw is the
  quoted rate; every table names spec version, model, and purpose.
- Determinism: a rerun reproduces to 4 decimals (qf3 reruns did).

## 6. Numbers of record (v4.2, this recipe, 2026-08-16)

gpt2-124M record fixed C4, embeddings coded C2: 3.69 bpw, +0.019 (inside
ptq-lossless). SmolLM2-135M record fixed C4, embedding C4: 4.03 bpw,
+0.120. SmolLM2-1.7B record fixed C4, embeddings fp32: 4.01 bpw, +0.071;
fixed C3, embeddings C2: 3.48 bpw, +0.187 (reference GPTQ int3 g64
act-order at 3.50: +0.581). Full tables: `experiments/main/leaderboard.md`
§G-v2, §G-1.7B; audit record `experiments/main/recipe-audit-2026-08-15.md`.

## 7. Pruning / support-restriction: status (2026-09-19, regression-cleanup finding)

There is NO pruning stage in this pipeline, and there never was one in
the sense of a running stage that was later dropped. Pruning in this
codec is the SUPPORT-RESTRICTION analog (a chunk using fewer support
positions). Its status, verified from artifacts for the regression-
cleanup (coordinator Sleepy, David's grant 2026-09-19; ingest note
feldspar-regression-guards-transfer-note-v0.1.pdf routed the "pruning
stage fell out of the pipeline" claim to this line):

- The encoder-side prune-analog is IDLE, MEASURED: support_census.py
  over the rdprof19 decode cache (915M chunks) found 0.07% zero usage
  (ingest_log.md 2026-08-21, item 2). The tool still exists.
- The one-shot support-projection arm is DEAD, MEASURED (killed;
  randomized the model, init ≈ ln vocab; 2026-08-21 item 4).
- The real pruning lever (learned-mask support under a byte Lagrangian)
  was DELIBERATELY DEFERRED to the QAT design iteration, with a recorded
  reason — not silently dropped (2026-08-21 item 4; agent memory
  "pruning demoted to a QAT-era question").

So "fallen out of the pipeline entirely" overstates it: pruning was
assessed as a work axis and deferred with a recorded disposition, not
regressed. Rebuilding it is NOT part of this cleanup (a QAT-era
question when that lever is picked up).
