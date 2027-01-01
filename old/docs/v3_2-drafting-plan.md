# v3.2 drafting plan (keeper worksheet, 2026-08-10)

Inputs: attention-operands memo (engine arm, measured) + integer
inference profile draft-1 (architecture, unmeasured) + David's
dispositions in-session.

1. A1 scope repair (operands of coded matmuls in scope) — first.
2. A2/A3 asymmetry + operand encoding; A4 declared inference-time
   encoders; A5 KV rules; A6 pow2 AV mandated (inversion recorded);
   A8 softmax exclusion conditioned on profile absence.
3. A7: reading (i) — exact-int transport conformant + new X1 term;
   profile tier requires fully-coded KV (purity lives in the profile).
4. Profile §12–14 land DRAFT-NORMATIVE; claimable only after Appendix B
   issued + one two-platform bit-identity demonstration (G10).
5. NEW sections closing the coverage gaps:
   - §12.5 activation nonlinearity (GELU/SiLU): fixed-point LUT +
     declared width, Appendix B table (David: good catch, confirmed).
   - §12.6 position treatment: profile declares one of
     {none (DRoPE, Sakana: positional embeddings DROPPED entirely),
     learned-at-embedding-boundary, out-of-profile}. DRoPE closes the
     RoPE gap by REMOVAL — no rotation arithmetic in the profile at
     all; for RoPE-trained checkpoints the removal is healed in the
     in-codebook QAT phase (003+), with its own pre-registered band.
     (A discrete-rotation/CORDIC fallback was sketched and set aside —
     keeper's speculation, NOT Sakana's method; revisit only if
     DRoPE-heal fails its band.)
6. Open-item renumbering (collision fix): G7 angular budget (memo),
   G8 snapped norm scale, G9 span/fraction registration, G10
   bit-reproducibility, G11 DRoPE-removal heal band (QAT phase).
7. Keeper mechanics: tex + rebuilt PDF + pins + registry + CLAUDE.md
   pointer in ONE commit; X2 registry item folds in from the engine
   arm on merge.
8. Unblocks: 003 QAT serving-faithful forward = A1-A8 operands +
   profile semantics (+GELU LUT, +DRoPE) in the training graph.

Awaiting David's go to draft.
