# Changelog

All notable changes to the Feldspar paper and exposition are recorded here.
Versions use the program-wide `vX_Y_Z` filename convention.

## feldspar-paper

### v0_9_0 — 2026-09-12 (patched 2026-09-14)
- **2026-09-14 re-sync to spec v4.11.2.** The G6 served-distortion point, banked in v0_9_0 as a single-role caveat (truncation beat re-encode for a residual writer, 0.146 vs 0.278), is upgraded to the ERROR-PATH LAW the spec now carries (v4.11.2): the demotion penalty is error-path dependent — the three linear-error roles (o/down/up_proj) prefer post-hoc truncation (3.4x/1.9x/1.7x), the nonlinearity-crosser gate_proj prefers re-encode (2.2x), 4/4 roles; the rate-match caveat is closed by per-role byte offsets (C3/C4=0.8751 all roles, so not a rate artifact). Still one model — a second-model magnitude confirm remains owed. Paper §served + G6 ledger and exposition ch3/ch9 updated; re-pinned to v4.11.2. No other content change.
- Re-pinned from codec spec v3.3.1 to **v4.11.1** (sixteen revisions,
  including the v4.0 major). Several passages were not stale but
  inverted; those are listed first.
- **Conformance (v4.0, v4.3).** The paper said multipliers "must not
  appear on any codec path, as a requirement now, not a declared
  property." Replaced with the three statements v4.3 keeps distinct:
  exactness is the conformance condition (dequantize-and-multiply is a
  conformant realization), multiplier-free implementability is a
  normative property of the format binding every revision, and
  `multiplier_free` is an engine claim. Added the closed-world rule and
  the three claim classes (weights-only / weights+attention / profile).
  Consequence carried into §7.4: the v2-era integer-dot dequant engine,
  which v0_8_0 demoted to a "declared non-conformant control," is
  conformant again.
- **Coded V (v4.0).** v0_8_0 presented exact-integer transport of
  coded-GEMV outputs as conformant for the value cache. V is pinned
  coded; the carve-out is withdrawn. Recorded with the measured ordering
  it went against (+0.667 vs +0.724 nll) and the spec's stated reason.
- **Softmax exclusion removed (v4.5).** There is no exclusion: the
  softmax is a codec path under every attention claim. A
  weights+attention claim now carries the exact base-2 softmax with it
  rather than waiting for the profile.
- **The profile is the EXACT inference profile (v4.5).** Rewritten:
  the (16,8) activation format with RNE requantization, the windowed
  softmax with its 2^f fractional table, and clamp-plus-table
  nonlinearities are all removed as requantizations, replaced by the
  exact base-2 exponential, the exact u·σ₂(u) gate function with its two
  export folds, and the pinned Newton reciprocal as the only conformant
  one. Embedding and unembedding are in scope and coded; codebook rotors
  are the pinned position target, fixed-point rotary transitional,
  floating-point rotary non-conformant. The contingent fully
  multiplier-free tier is withdrawn rather than achieved.
- **Declared widths and reduction order (v4.6, v4.8, v4.11).** Added the
  per-checkpoint width vector (absent val_width = 62) with the v4.5
  never-shortened defect recorded, and reduce_order
  sequential/tree/align_once with the align_once bound and its measured
  basis.
- **G13 closed negative (v3.5).** The Gosper section described
  emit-when-certain as working. Rewritten: per-digit MSD-first emission
  from an open interval is unsound (unbounded upward carries, 38%
  measured), the obstruction is carries rather than the fractal
  boundary, and the normative streaming constraint — value certificate
  and certified truncated emission, digits only at collapse — replaces
  it. G17 measured 1.30× against a 10× bar and is shelved; E8-coded
  emission shelved on rate–distortion grounds.
- **Ledger.** G8 and G12 RETIRED (v4.0 removed the snapped classes;
  never claimed, bands never measured), G13 closed negative, G17
  measured and shelved; G6 gains its first real-model point, which
  inverts for a residual-writing projection (0.146 vs 0.278 nats,
  centroid recovering ~27%). Field-variant adoption gates noted as
  living in the spec registry rather than the G-series.
- **New material with no prior coverage.** Rate ladder extended to
  C3g/C3/C4g/C4 (3.90 bpw, ladder depth 5); chunk serialization pinned
  (v4.2) with the +0.25 bpw reference-stream defect and the retirement
  of the "+0.35 bpw serialization overhead" figure; the ternary
  tensor-class profile (T1/T2, NAF); declared field variants (mag_field
  tree, dir_field angular-first with the additive prefix property
  forfeited); serve-time weight residency (v4.9).
- **Residency labelling.** Every carried serve-time throughput figure
  (53 tok/s, 222/449 tok/s) is now labelled undeclared-residency,
  since the declaration the spec requires of such claims postdates the
  runs. Re-running under declared residency is listed as the cheapest
  open item.
- Corrected: the appendix gave the butterfly as β̄x = (−1−i)x, which is
  β, not its conjugate; now (−1+i)x with the coordinate form. Value
  semantics stated as 2^(e+o)V with the canonical scale split (v4.4).
- Flagged, not changed: G9 still reads as span/fraction registration
  against the windowed softmax that v4.5 deleted. It looks vestigial in
  the spec's own open-items list; that is a keeper call.

### v0_8_0 — 2026-08-12
- Re-pinned to codec spec v3.3.1. The Gosper material, carried in
  v0_7_0 as a "validated design layer ... the codec does not yet make
  normative," is now normative spec: the section is rewritten as such
  and reports the spec's own scoping rather than the note's.
- Fractional digits: added the normative TRANSIENT-ONLY scope (§4) —
  conformant in accumulators, operand products, and the gating path;
  never serialized. v0_7_0 implied stored streams could carry them.
- Coded-product census: upgraded from the exponent-range-limited
  statement to the spec's period-4 twist-table extension to all octave
  offsets, and the admitted conjugated-form QK score.
- Integer inference profile rewritten for v3.3: exact CSD gating
  (gating leaves the multiply budget with no snap loss; the snapped
  gate demoted to a cost option and off the contingent tier's critical
  path), the streamed linear-fractional nonlinearity mode alongside
  clamp-plus-table with the interpolation ban scoped to the table mode,
  and the streamed LFT reciprocal among the normalization modes.
- Knot ownership moved from open engineering to closed (left-piece
  rule, normative). Ledger extended with G13–G16.
- Corrected: validation suite is 20 tests, not 18 (v0_7_0 quoted the
  design note, which was stale against its own shipped suite).
- Profile span cited §12–§16 (was §12–§15); version citations updated
  throughout, with v3.2 attributions kept where they are historical.

### exposition v0_9_0 — 2026-09-12
- Same v4.11.1 uptake as the paper, chapter by chapter. ch1's
  "what multiplication-free means here" rewritten around the v4.3
  trichotomy (the v3 hardening is recorded as unwound, not silently
  dropped); ch3-codec gains the extended rate ladder, the serialization
  defect, tensor-class profiles and field variants, a rewritten
  conformance section (closed world, claim classes, residency, codeword
  sets) and a rewritten profile section (exact, declared widths, declared
  reduction order); ch3b-gosper gains §"Certificates, and the limit of
  emit-when-certain" carrying the G13 closure and the normative streaming
  constraint; ch4-activations reverses the V storage paragraph and
  replaces the softmax-boundary paragraph; ch9-evidence gains the
  residency labelling and a rewritten open ledger; the glossary gains
  claim class, closed world, exact inference profile, field variant,
  reduce_order, residency, tensor-class profile, value certificate and
  width vector, and loses the integer-inference-profile entry.
- The "relation to the v2 codec" bullet claiming the activation side is
  still inherited from v2 pending a v3-line revision is corrected: v3.2
  repaired the scope and v4.5 put the whole forward in the codec.
- Suite count reads 20 at v3.3 growing to 27 at v3.5, rather than a
  single figure.
- Editorial: "honesty control" → "matched-compute control"; two further
  uses of the banned word removed.

### exposition v0_8_0 — 2026-08-12
- Same v3.3.1 uptake as the paper: ch3b-gosper reframed from
  "design-note layer, not yet normative" to adopted spec (with a
  standing note that where the spec scoped an adoption more narrowly
  than the note stated it, the spec governs); transient-only fractional
  scope added; open items renumbered to G13–G16 and knot ownership
  marked closed; suite count corrected to 20; glossary and ch3/ch9
  re-pinned.

### v0_7_0 — 2026-08-12
- Added "Fractional digits and streaming arithmetic (validated design
  layer)": localization at the ramified prime with G1-inherited
  guarantees, the 14,400-case coded-product census, blessed-format
  closure (incl. SwiGLU as trit-serial walk), Gosper streaming with
  emit-when-certain certificates, regime annotation, and the five
  open engineering items. Source: gosper-hurwitz-design-v0.3
  (2026-08-11, intake/).

### v0_6_0 — 2026-08-12
- Folded in codec spec v3.2: attention restored to the codec with the
  changed (rate-class) answer — new "Attention under the v3 codec"
  subsection (datapath asymmetry, operand-encoding declaration duty,
  write-once KV cache, pow2 AV mandate with the measured inversion,
  softmax exclusion) and an "Integer inference profile" subsection
  (draft-normative; windowed base-2 softmax, export folds,
  clamp-plus-table nonlinearities, counted multiply allowance,
  contingent fully multiplier-free tier). Scalar-grid prohibition
  scoped to weights; exact-integer transport conformant. G7–G12 added
  to the ledger and limitations.
- Added the measured rate–distortion ladder figure from the program
  figure deck (v2.0, 2026-08-11).

### v0_5_0 — 2026-08-09
- Folded in codec spec v3.1 (served-distortion accounting): new
  subsection "Served distortion: the price of a prefix" — truncation
  as fibration (not Voronoi) projection, the ~2.7–3.5 dB penalty and
  its quoting rule, terminal-demotion vs completable-serving modes,
  the dyadic centroid correction, demote-time settle; G6/G6b added to
  the ledger; spec citations updated to v3.1.

### v0_4_0 — 2026-08-09
- Re-founded on the positional framing (framing memo v0.1) and codec
  spec v3.0: weights as digit strings in radix β = −(1+i); G1
  completeness theorem and census; codeword form (head/tail/twist);
  rate classes C0⁻–C2; E₈ glue digit and bounded ladder; three
  readings (numeral/address/sort key); butterfly-ladder execution
  model; conformance hardened (multiplier-free now a datapath MUST,
  scalar grids non-conformant). New title. v2-vintage results carried
  with vintage and re-scoping stated (silicon = head-class only,
  pending G4; integer-dot engine re-graded to declared control).
- New figure fig-digit-string; new references (Penney, Knuth,
  Kátai–Szabó, MacWilliams–Sloane, Cooley–Tukey).

### v0_3_1 — 2026-08-05
- Added Daniel Karl I. Weidele as co-author (both documents).

### v0_3_0 — 2026-08-05
- Incorporated the residual-LUT algorithm and x86 port from the code
  repo's PR branch (pr-1, commit 1a1e12b): LUT equation and cost model
  in §Implementations, Xeon A/B table (3B shape, both
  arms bit-exact, attention on the format) in §Experiments, with
  synthetic-weights / worst-case-labels / unmerged-PR caveats.
- Attention status fact (i) now cites the x86 measurement.

### v0_2_0 — 2026-08-03
- §3: replaced the compressed description of the multiplication law with
  the concrete composition rules (axis XOR + sign table, ω-cycle, trit
  carry, σ-swap, σ² = 2i as the sole carry source) and a worked product
  in codes.
- §4.2: the two-path derivation is now a displayed chain with each step
  justified, instead of "one line of quaternion algebra".

### v0_1_2 — 2026-08-03
- Attention section: added a "Status" paragraph separating three facts —
  exact attention arithmetic is specified/verified/implemented in the
  exact CPU engine; attention weights are stored on int4 grids in the 3B
  recipe (defined at first use); the real-container engine currently runs
  attention arithmetic in fp32, declared, and the 3B results are
  storage-level.
- Added a worked attention score computed by the normative reference
  implementation (labels 57/1 → label_mul → −4 = 4⟨Q₁,Q₂⟩).
- Removed mannered phrasing.

### v0_1_1 — 2026-08-03
- Rewrote the attention subsection in plain language: both operands are
  activations, the score is the exact dot product (not an approximation),
  the KV cache keeps the exact form, softmax is outside the format and
  declared per engine.
- Added the attention dataflow figure (`figures/fig-attention.tex`),
  showing the exact/declared boundary.

### v0_1_0 — 2026-08-03
- Initial full draft: method, exact-execution guarantees, compression
  pipeline, training ladder, silicon and runtime evidence.
- Experimental results carried as clearly marked `[PLACEHOLDER]` blocks
  where numbers must be rerun/confirmed before submission; provisional
  numbers from the sibling repos are cited with their source paths.

## feldspar-exposition

### v0_7_0 — 2026-08-12
- New chapter "Beyond the Integer String": fractional digits by
  localization (inheritance from G1), the coded-product census, the
  blessed formats and their closure, Gosper streaming operators
  (cube figure from the deck), certificates and the twindragon
  emission frontier, regime annotation and open items. Pointer from
  the numeral chapter's fidelity-dial discussion.

### v0_6_0 — 2026-08-12
- Chapter 4: new section "Attention under the v3 codec" — why the v2
  lossless answer does not port, datapath asymmetry, operand encoding
  and its declaration duty (+0.22 nll identical-artifacts case),
  write-once KV cache with measured anchors (+0.724/+0.667), the AV
  pow2 inversion, the sharpened softmax boundary, and G7.
- Codec chapter: "The integer inference profile (draft-normative)"
  section; scalar-grid prohibition scoped to weights with the
  transport carve-out; measured sub-C0 frontier figure.
- Figures from the program deck (v2.0, 2026-08-11): 24-cell two-shell
  renders (Ch. 2), measured RD ladder and 16-cell digit coloring
  (Ch. 3), tile hierarchy and low-rate frontier (Ch. 4 of the codec).
- Ledger G7–G12; glossary entries; spec citations to v3.2.

### v0_5_0 — 2026-08-09
- Codec chapter: new section "Served distortion: the price of a
  prefix" with the penalty/bias table, serving modes, centroid term
  (with the c_j formula), and demote-time settle; forward pointer
  from the truncation/promotion rules; G6/G6b in the open ledger;
  glossary entries; spec citations updated to v3.1.

### v0_4_0 — 2026-08-09
- New Chapter 3 "The Numeral System": π facts, the radix and digit
  set, the G1 gate (contraction-ball proof method, 2048-config census,
  sum-zero theorem), semi-octaves/rate/volume, head-symbolic vs
  address-positional split, FFT historical note.
- Chapter 4 (old ch3) rewritten for codec v3.0: codeword form, rate
  classes, glue digit and bounded ladder, three readings, digit-op
  search/training, hardened conformance, v2 relation.
- Chapters 1, 5–10 and glossary updated: thesis reframed; pruning as
  symbol-menu restriction; digit-move vocabulary in training; v3
  execution model and engine re-grading; silicon scoped to head class
  pending G4; G1 added to evidence and G2–G5 to the open ledger;
  numeral-system related work. New subtitle.

### v0_3_1 — 2026-08-05
- Added Daniel Karl I. Weidele as co-author.

### v0_3_0 — 2026-08-05
- Chapter 7: new section "The residual lookup table" — the latency
  problem, the LUT construction and cost model, the parallel-build and
  generation-counter details, the Xeon A/B table, conformance notes, and the x86 port summary.
- Chapters 4 and 9 updated to cite the x86/LUT measurements.

### v0_2_0 — 2026-08-03
- Chapter 2: rewrote the multiplication section from scratch as a slow
  development — generator relations displayed and reference-verified,
  the five composition rules (R1–R5) stated with index formulas, two
  worked products (one with the σ carry) checked against label_mul, and
  the rules-to-circuit paragraph rebuilt on top. Neutralized voice
  throughout the chapter.
- Chapter 4: the two-path derivation is now a five-step chain with a
  stated reason per equality, followed by why the residual dot is four
  select/negate/shift-adds.

### v0_1_2 — 2026-08-03
- Chapter 4: retitled the attention section neutrally; added a
  four-step worked example generated by the reference implementation;
  added a "Where attention stands" status table separating
  specified/implemented/used-at-3B/weight-storage; defined "integer
  grid" at first use.
- Removed mannered chapter/section titles ("…, Honestly",
  "…, plainly") and similar phrasing in Chs. 5, 8, 9.

### v0_1_1 — 2026-08-03
- Chapter 4: replaced the "coded--coded pairing" section with
  "Attention, plainly" --- directions/details reading of the score
  formula, the two cache/softmax rules spelled out as answers to how
  real systems lose exactness, and the shared attention figure.

### v0_1_0 — 2026-08-03
- Initial multi-chapter draft with full references and conceptual figures.
- Cross-references the normative spec (`feldspar-codec-spec-v2`) and the
  execution proposal (`feldspar-exact-boolean-execution-proposal-v0_3_0`).
