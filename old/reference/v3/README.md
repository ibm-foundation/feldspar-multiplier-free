# reference/v3 — fspec3, the reference implementation of the current codec line

Version-locked Python reference for **feldspar-codec-spec v3.1**
(2026-08-09; v3.0 formats + served-distortion accounting): weights as
digit strings over the Hurwitz quaternions in radix β = −(1+i). Pinned
documents and hashes: `fspec3/__init__.py`.
The v2.x reference is `code/core/` and shares nothing with this package.
Spec-reading decisions (R1–R3) are recorded in `docs/implementations.md`.

Modules:

- `fspec3/hurwitz.py` — exact Hurwitz arithmetic, doubled integer coords.
- `fspec3/units.py` — canonical 24-unit table (Appendix A order).
- `fspec3/numeral.py` — digit set, greedy address map A, butterfly ladder.
- `fspec3/codeword.py` — codeword form (t, u, tail), value map V, drop
  (truncation) semantics.
- `fspec3/rateclass.py` — §6 rate classes and §7 support menus (+ the ternary tensor-class profile classes T1/T2, ids 10/11).
- `fspec3/ternary.py` — the ternary tensor-class profile reference: NAF trit strings, chunk codebook, 5-trits/byte plane-major body, plane-drop truncation, rate figures (docs/feldspar-ternary-profile-design-v0_1.md).
- `fspec3/encode.py` — quantization machinery: per-row scale search, exact
  nearest-code by enumeration, E8 glue joint choice.
- `fspec3/stream.py` — `.fs3` serialized stream, field-aligned so every
  symbol axis is visible to the entropy layer (§9).
- `fspec3/fastenc.py` — checkpoint-scale batched encoder (same
  objective and codebook as the exhaustive reference, GEMM-decomposed
  distances; equality asserted in tests) + vectorized decode.
- `fspec3/container.py` — `fsc` multi-tensor container, format 2 (manifest.tsv
  + per-tensor `.fs3` streams + `dyad` side tensors (exact dyadics, no
  fp32) + `i32` bookkeeping; attention declaration mandatory at container
  level too; legacy `fs3c 1` read-only). Format written in
  `spec/registry.md` "Container format".
- `convert_gpt2.py` / `eval_ptq_gpt2.py` — PTQ conversion of HF gpt2
  and the wikitext-2 nll quality protocol (fp reference vs quantized in
  one process).
- `gen_golden.py` — generates `runtime/codec/fs3_golden.h`
  (normative vectors come from the reference, never hand-transcribed).

Run tests (repo venv has numpy + pytest):

```bash
../../.venv/bin/python -m pytest tests/ -q
```

The tests re-verify the G1 gate anchors (625-element invariant ball,
exact round-trips at coordinate magnitude 500, the 24-unit expansion
length multiset), the §6 rate table to the printed figures, and
encode → serialize → parse → decode bit-exact round-trips per class.

Not here yet, deliberately: entropy layer (out of scope per §1), fast
coarse-to-fine encoder search (spec §10 makes encoder strategy
non-normative; the exhaustive reference is the ground truth for it),
carry-form error feedback (open item G5), QAT injection for the sliding-window
vehicle (next increment, builds on this encoder).
