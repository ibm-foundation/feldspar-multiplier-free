# Spec ↔ implementation registry

Multiple codec spec versions co-exist in this repo, each with its own
implementation line. Implementations are **version-locked**: a package or
engine implements exactly one spec major and never silently reads another.
When a spec and its implementation disagree, that is a defect to surface
and fix — neither silently wins.

| spec | normative document | implementations | status |
|---|---|---|---|
| v2.x | `spec/archive/feldspar-codec-spec-v2.md` (md is source of record; PDF built from it) | `reference/v2/` (reference, pinned by spec §2), `tools/sliding-window/`, `runtime/engines/{feldspar,feldspar-v1,feldspar-dq,neon-v1,moe-swa-v1}`, `runtime/kernels/` | frozen line; maintained, not extended |
| v4.11.2 | `spec/feldspar-codec-spec-v4.11.2.tex` — **source of record, in-repo** (keeper line). v4.11.2 (2026-09-13, keeper amendment; origin = D-great-5 error-path law, main merge 57924ca) = v4.11.1 with the G6 real-model caveat UPGRADED to the error-path law and the rate-match caveat CLOSED. NON-NORMATIVE. The law: the truncation-vs-re-encode demotion penalty is ERROR-PATH dependent — roles whose quantization error stays LINEAR to the output (o_proj/down_proj/up_proj) prefer post-hoc TRUNCATION over propagated re-encode (ΔNLL C4→C3: o 0.067 vs 0.226 = 3.4x; down 0.146 vs 0.278 = 1.9x, +centroid 0.106; up 0.138 vs 0.230 = 1.7x), while the nonlinearity-crosser gate_proj prefers re-encode (0.150 vs 0.331 = 2.2x) — 4/4 roles, inverting Table's uniform-MC ordering for the 3/4 linear-error roles. Rate-match caveat CLOSED: per-role serialized-byte offsets C3/C4 = 0.8751 ± 0.0001 all four roles (12.5% removed regardless of role), so the inversion is not a rate artifact. STILL OWED: second-model magnitude confirm (G6). Consequence flagged (D16): 3/4 roles linear-error → embedded/prefix semantics would cover most of the model. Served-distortion table unchanged (still Monte-Carlo); no normative field change. v4.11.1 archived. `spec/archive/feldspar-codec-spec-v4.11.1.tex` — superseded 2026-09-13, kept for record. v4.11.1 (2026-09-06, keeper amendment; origin = D-great-5 real-model truncation measurement, record, in-repo** (keeper line). v4.11.1 (2026-09-06, keeper ruling; origin = D-great-5's real-model truncation measurement, culture-larql line commit b31421c, David's steer) = v4.11 + two NON-NORMATIVE additions answering open question G6's first real-model data point: (1) a caveat at the served-distortion table — on a converted 3B checkpoint the truncation-vs-re-encode penalty is ROLE-DEPENDENT and can INVERT (residual writer: truncation 0.146 beats re-encode 0.278; gated projection: the table's ordering holds), and the centroid term recovers ~27% of the truncation cost (0.146→0.106) — single point per (role, mode), one model, enum-bit rate basis; rate-matched-by-bytes + second-model confirms owed before any table change; (2) the encoder-freedom advisory — ladder-aware / non-nearest digit choice is an encoder-side decision under §10, no conformance consequence (the layering rule constrains serving transitions, not encode-time choice). No normative change; G6 annotated. v4.11 archived. `spec/archive/feldspar-codec-spec-v4.11.tex` — superseded 2026-09-06, kept for record. v4.11 (2026-09-05, keeper ruling on the v4.8 reduction-order question; evidence = Snug's line) = v4.10 + reduce_order value align_once: raw-term alignment at val_width+24 below the leading magnitude, exact integer accumulation, ONE renormalization; 2^12-term span limit pinned (engines refuse longer spans under this declaration); constant 24 = 12+12 pinned, parametric derivation recorded, other constants only by amendment. BASIS, measured: width-15 align-once glue = 2.3573 vs width-62 sequential referee 2.3577 on the standard slice — the narrow-width penalty recovered entirely [job 1229393, snug commit 54ca648, leaderboard 'Reduction-order variants']; beats candidate tree (2.3574) and sequential-15 (2.3707) while being the SIMD/fabric shape. CERTIFIED: fspec3.profile.sum_round_once as generating reference + 135 goldens (widths 15/30/62, term counts 1-512, exponent spreads ±120) + Rust engine agreement bit-for-bit [snug d41882c]; the reference's UNCERTIFIED-DRAFT marker clears with this ruling (Snug to flip the docstring). D8 consequence: the serving-width frontier moves 30 -> <=15, possibly below — certification + full-slice check remain owed there. v4.10 archived. `spec/feldspar-codec-spec-v4.10.tex` — superseded 2026-09-05, kept for record. v4.10 (2026-09-05, keeper's judgment; origin = spherical-arc note ingest + David's implement-as-profiles directive, campaign 006/D13) = v4.9 + DECLARED PER-TENSOR FIELD VARIANTS, DRAFT-NORMATIVE (§7): mag_field ∈ {flat (absent), tree} — tiny-float 4-ary magnitude tree (odd-mantissa×pow2 nodes, ±1/8-octave admissible patterns, per-tensor/level side-info codebooks, level-deletion serving bounded 1/8 octave/level, +5 bits + 2 shift headroom per level in engine width tables); dir_field ∈ {hurwitz (absent), angular-first} — 600-cell × 41-pattern residual product code in Z[φ]/2, ring-exact, ON-MANIFOLD truncation prefixes, ADDITIVE PREFIX PROPERTY FORFEITED AND DECLARED (additive consumers must not be served from it), residual angles PROVISIONAL pending in-regime refit. Absent = incumbents (every banked container unchanged); variant containers require understanding readers (container minor bump — refusal, never silent subset decode). Adoption gates in-text: tree = exactness round-trip then matched-bytes race (D13); angular-first = tokens/s draft-and-verify race (consumer: speculative decoding, per David 2026-09-05). Reference implementation PARTIALLY DELIVERED same day (fspec3 magtree/angular/audit + exactness gates: tree integer-vs-rational bit-exact, 120x120 icosian ring closure exact in Z[phi]/2, greedy=joint, audit null/planted separation — suite green); Container serialization DELIVERED same day (fsc header version 3 for variant containers — version-2 readers refuse the header; variant kinds refused inside v2 manifests, tested; magtree/angular round-trip bit-faithful; angular manifests self-describe their provisional angles). STILL OWED: the A2 race harness on mup-3B, sensitivity re-measure, residual-angle refit. Optimized kernels only on gate promotion. v4.9 archived. `spec/feldspar-codec-spec-v4.9.tex` — superseded 2026-09-05, kept for record. v4.9 (2026-08-25, keeper's judgment; origin = the undeclared materialized-decoded serving-path incident, found by David) = v4.8 + SERVE-TIME WEIGHT RESIDENCY mandatory in the conformance record (§1): in-register-decode / ladder / materialized-decoded (working width stated) / materialized-partial (per-tensor split stated — hybrids cannot hide); absent = UNDECLARED-RESIDENCY, which no serve-time footprint or speed claim may cite. Residency never affects conformance (exactness is the condition); it governs what serve-time properties are claimable — the attention-X1 pattern applied to weights. DEFECT RECORD in-tex. Implementation debt PARTIALLY PAID 2026-08-25 (C side landed same day: fc_residency enum per-kernel — dq family declares materialized-decoded int16, ladder/trit families ladder; llama+mup engines assemble residency from the SELECTED kernels; fc_main/fc_bench print it; unaudited/control engines print UNDECLARED by construction; kernels bit-exact post-change). Still owed: the Rust core's truthful declarations (Snug, with the coded-direct kernel) ; the claims lint enforces path/residency tags on speed prose. No stored-format/rate/reader change. v4.8 archived. `spec/feldspar-codec-spec-v4.8.tex` — superseded 2026-08-25, kept for record. v4.8 (2026-08-23, keeper's judgment under the delegated ownership; origin = David's steer in Snug's session, receipt = snug notebook entry 2026-08-23) = v4.7 + DECLARED REDUCTION ORDER (§12): the four dyadic reduction chains (softmax numerator/denominator, attention value-sum, norm sum-of-squares, QK dots) evaluate in the checkpoint's declared reduce_order; absent = sequential (every pre-v4.8 container unchanged — the val_width absent-defaults pattern); tree = pinned pow2-aligned binary split (m = largest power of two < n; value-identical to the zero-padded complete binary tree since zero-add and renorm-of-unchanged are exact identities — the §15 fabric shape; log-depth renorm chains), each interior combine renormalized as a sequential step. Residual stream explicitly NOT a reduction (structural sequence, §16). Two checkpoints differing only in reduce_order are different models. DEFECT RECORD: reduction order became model-defining at v4.6 (finite val_width breaks associativity of renormalized addition) but was left unpinned — under §1's closed world no order was conformant; both implementations chose sequential in index order, and G10 cannot detect a shared choice. Shape agreed with the engineering owner (balanced-halving alternative considered and declined: identical on pow2 lengths, no error advantage on ragged; an incremental-decode argument for pow2-aligned was REFUTED pre-landing — every attention term is fresh per generated token — and is recorded retracted in docs/reduce-order-amendment-v4_8-draft.md). No stored-format/rate/reader change; read-compatible minor bump. v4.7 archived. v4.7 (2026-08-23, keeper's judgment under the delegated ownership) = v4.6 + the ternary tensor-class profile NORMATIVE: §6.1 (classes T1/T2, serialization ids 10/11, NAF canonical form pinned — the depth-2 non-NAF value set recorded as a named extension; plane-major 5-trits/byte body; one family per stream; plane-drop = prefix-semantics degraded point), §1 scalar-grid exception scoped to tensor-class profiles (composes with the v4.5-era transport carve-out). Additive per the v4.1/v4.2 precedent: no stored-stream/rate/reader change; pre-v4.7 readers reject ids >= 10 as unknown (intended). Also adds v4.6's MISSING change-log entry (a v4.6 keeper omission, recorded). v4.6 archived. v4.6 (2026-08-23) = v4.5 + the never-shortened sentence RETIRED (David 2026-08-23; PROGRAM RETARGET spec side). DEFECT RECORD: both implementations (fspec3/profile.py PREC=62; engine crate) renormalize EVERY value to 62 significant bits after every operation — v4.5 §12's "activations are never shortened... never by rounding" was normatively false of the code since written, and G10 bit-identity could not see a deviation both sides share. v4.6: activations carry a DECLARED finite significance; the per-checkpoint width vector (val_width, acc_width, seed_width, exp2_width, exp2_k) is normative in the profile record; a record lacking val_width declares 62 (every pre-v4.6 container well-formed unchanged); NO spec-imposed width bounds — engines declare supported ranges in their conformance declarations, refusal of out-of-range checkpoints is conformant; wider-width evaluation blessed as referee for narrower models (narrow claims SHOULD record the referee width). No stored-format/rate/code-count change. v4.5 archived. v4.5 (2026-08-18) = v4.4 + the profile becomes the EXACT inference profile (David 2026-08-18: every intermediate value exact and in-codebook, no fp anywhere, NO requantization/truncation/snapping of any activation; integer multipliers allowed if bit-exact; a select/add fabric realization must exist). REMOVED as defects: §15 activation format (16,8) + RNE requant after every GEMV; §12 windowed softmax + rounded-fraction 2^f table (→ exact base-2 exponential = shift × pinned constants c_k, no window); §14 clamp-plus-table nonlinearity (→ exact x·σ(x) via the base-2 exponential + pinned Newton reciprocal), requantized Hadamard, CSD recode depth; §12(c) requantizations; §15 out-of-scope fp embedding/unembedding (now coded, in scope); §8.4 softmax exclusion (softmax is a codec path under every attention claim; §1 classes reworded). ADDED: §12 path (d) codebook rotors, PINNED: per-(head, chunk) unit generator (Appendix A), R_p = ρ^p left-multiplying the 4-real chunk by the unit-table product, exact relative-rotor score Re(q k̄ ρ^{p−t}); periodic (unit orders ≤ 12) by construction; β-scaled generators with K-side 2^{−t} a declared extension; non-unit-table generators non-conformant. Fabric op + relative-identity test: runtime/lm-rs/coded/src/gosper.rs `Rotors`. No stored-format/rate/code-count/measurement change; profile still draft-normative (Appendix B constants unissued, G10 owed). v4.4 archived. v4.4 (2026-08-16) = v4.3 + CLARIFICATION (no format change): §4's value semantics gave the chunk denotation as `2^e V`, with no place for the per-chunk octave that §5 has serialized since v3.0 and that the §6 code counts require (C0 = 193 = 48 × 4 octaves + ZERO); §4 now states `2^(e+o) V` and §5 says the octave menu is spent per chunk. This is implementation reading **R1**, recorded below since v3.0 and flagged there as a candidate clarification for v3.1 — landed 8 versions later. No stream, reader, rate figure, or measurement changes; the document now says what all of them already did. Added: the **canonical scale split** (§4), a SHOULD pinning the value-neutral (e,o) relabeling freedom — encoders emit δ = min live o, so min live o = 0, and e = 0 for an all-ZERO row; decoders MUST accept any feasible split, so no earlier stream is affected. Editorial: a dropped clause in §4's opening sentence, and 17 literal U+2014 em-dashes carried since the v3 line that the TeX font could not represent — absent from every built PDF through v4.3, so those passages rendered with punctuation missing. `spec/build.sh` now pins SOURCE_DATE_EPOCH, making the PDF sha256 reproducible by rebuild (pins through v4.3 certify only the committed file). v4.3 archived. v4.3 (2026-08-16) = v4.2 + CLARIFICATION (no format change): §1 hard constraints split into (a) exactness = the conformance condition — dequantize-and-multiply and any realization of the same pinned value is conformant; (b) multiplier-free implementability = a normative property of the codec (every pinned path admits select/add/sub/shift/compare; revisions must not break it); (c) `multiplier_free` = an engine CLAIM, declared truthfully, never a condition. §8.3/§15 reworded (value-based prohibitions; multiply counts describe the multiplier-free realization). Per David: v4.2's closed-world wording over-restricted beyond intent; consistent with CLAUDE.md rule 4. v4.2 archived. v4.2 (2026-08-15) = v4.2 (2026-08-15) = v4.1 + chunk serialization pinned (§5): packed 5-bit (ZERO|unit+1) lead field, ceil(log2 count) bits/chunk = the §6 serialized column at every class (C0 8, C1 10, C2 12, C3 14, C4 16). DEFECT RECORD: the reference stream (minors 0/1) had spent +1 bit/chunk (+0.25 bpw) over the spec's own figure since v3.0 — the '+0.35 serialization overhead' was this + row headers; found by the rate audit. Stream minor 2; minors 0/1 still readable; C reader + goldens (11 packed + 3 legacy) bit-exact. New containers serialize 0.22–0.25 bpw smaller; no rate-class/code-count/measurement change. v4.1 archived. v4.1 (2026-08-15) = v4.1 (2026-08-15) = v4.0 + rate ladder extended upward per §6: C3g/C3/C4g/C4 (T=3,4; 3.15–3.90 coded bpw; serialization ids 6–9 appended, no existing stream changes; ladder depth 5; §8 accumulator width accordingly). Motivation: quality-first rate targets need the codec to reach near-lossless operating points; the T≤2 pin was an implementation ceiling, not a codec limit. Reference, stream reader, ladder kernel, goldens (T up to 4, 6 ladder levels), RD harness ladder all extended in the same commit; fs3_selftest bit-exact across 11 streams. v4.0 archived. v4.0 (2026-08-15) = v4.0 (2026-08-15) = the CLOSED-WORLD revision (David: write it too tight, relax by measured revision): MAY restricted to value-neutral choices; silence = non-conformant; the three claim classes (weights-only / weights+attention / profile) are the only declared choice; pinned to one behavior each — glue topology, centroid correction, conjugated QK, coded V, Newton reciprocal (2^8 seed, 2 iters), rsqrt Newton count, position treatment (learned-at-boundary / DRoPE / PINNED fixed-point rotary from an f_r=12 table on the §15 budget), table-mode nonlinearity, exact CSD gate, activation format (16,8) with RNE requant and no saturation; snapped scale (G8) and snapped gate (G12) classes REMOVED, contingent tier withdrawn, LFT nonlinearity + alternate reciprocals withdrawn from normative text (validated code retained). No stored-format/rate/measurement change; codec major 4 = 'conformant' means something new. v3.5 archived. v3.5 (2026-08-15) = v3.5 (2026-08-15) = v3.4 + streaming layer IMPLEMENTED (`reference/gosper/gosper_engine.py`: digit-serial adder G14, composed quaternion cube G16, streamed sqrt G15, SwiGLU chain; suite 27/27) and its limit recorded: G13 CLOSED NEGATIVE — per-digit MSD-first emission from an open interval is unsound (unbounded upward carries, measured 38%); normative streaming constraint: results emit as β-digits only at collapse, with the value certificate and §6-style certified truncated emission before; redundant β-digit alphabets named as the one open extension. G17 measured (N=1e5): 1.30× vs 10× bar, exponent 0.95 vs 1.5 — FAIL, views shelved. No format/rate/measurement change. v3.4 archived. v3.4 (2026-08-15) = v3.4 (2026-08-15) = v3.3.1 + Gosper note v0.4 disposition (proposal approved 2026-08-15; suite 22/22 with new B6 stencil census + B7 residue decode): two-sided transient strings (§4, row exponent as whole-string shift); two-parity-bit residue-decode extraction as reference procedure with the pairwise-tap variant forbidden (§11); exact 86/6 adjacency stencil as G2 input; G17 rotational-view clearance gate pre-registered; E8-coded emission shelved (census passed, RD verdict). No format/rate/measurement change. v3.3.1 archived. v3.3.1 (2026-08-12) = v3.3.1 (2026-08-12) = v3.3 + editorial errata ONLY (profile-table appendix cited as C but lettered B — now label-resolved, and it gates profile claimability; profile span §12–§15 → §12–§16; three multiply-allowance refs §14 → §15; G8's nonexistent §13.5; v3.3's own change-log §13 → §14). No normative meaning, format, rate, or measurement change. v3.3 archived. v3.3 (2026-08-12) = v3.3 (2026-08-12) = v3.2 + Gosper-arithmetic disposition (design note v0.3, suite 20/20 reproduced, generating implementation `reference/gosper/`): transient-only fractional digit positions (§4, stored streams unchanged); coded-product closure census + conjugated-form QK score (§8.2, period-4 twist-table extension); exact CSD gate class (§13 — gating exits the multiply budget with no snap loss; G12 snapped class reframed as cost option); streamed LFT-piece nonlinearity mode with normative left-piece knot ownership; streamed-LFT Z reciprocal mode; open items G13–G16. No format change, codec major stays 3. | as v3.2 below + `reference/gosper/` (Gosper arithmetic suite + trace/figure generators) | active line |
| v3.2 | `spec/archive/feldspar-codec-spec-v3.2.tex` — superseded 2026-08-12, kept for record (custody transferred 2026-08-09). v3.2 (2026-08-10) = v3.1 + attention-operand rules (engine-arm memo, measured) + DRAFT-NORMATIVE integer inference profile incl. clamp-plus-table nonlinearities, the SwiGLU gating product as a counted class with a sign-pow2-snapped gate option, DRoPE position treatment, and a contingent fully-multiplier-free tier (claimable only after Appendix C tables + G10 bit-identity demo); open items G7–G12. Revised same day for the gating draft-2 before first release. No format change, codec major stays 3. PDF built via `spec/build.sh` (tectonic). v3.0 tex/pdf kept in spec/archive/ as the superseded record; the v3.0 tex build was verified content-identical to the originally delivered paper-repo PDF. sha256 pins in `reference/v3/fspec3/__init__.py`. Companions: `docs/feldspar-framing-v0.1-6.pdf` (program framing), `docs/feldspar-g1-gate-note-2026-08-09.md` (G1 closure) | `reference/v3/` (Python reference: numeral system, codewords, rate classes, encoder, `.fs3` stream), `runtime/engines/feldspar-v3/` (datapath kernel + selftest + conformance declaration) | active line |

**Code naming (2026-08-28, David):** `.fs3` survives as the stream
artifact's file extension only; all code identifiers and filenames
dropped the fs3 prefix for `fcs_` (feldspar coded stream) — C reader/
kernel/goldens/selftest, Rust crate `fcs-coded-attn`, attention tools,
lint symbols — with a TEMP `fs3_sym` alias in `runtime/codec/fcs_read.h`
for in-flight branches (remove after snug's merge). The version-locked
reference package `fspec3` keeps its name under the frozen-line
exemption. All suites bit-exact post-rename (codec selftest, kernels,
28 Rust tests, reference 69/69).

v3.0 supersedes v2.x as a spec, but v2.x artifacts, engines, and leaderboard
rows remain valid results under their own declarations; they are not
re-labeled. New work targets v3.0 unless stated.

## v3.0 implementation readings

Points where the reference implementation had to fix a reading of the spec
text. Each is a candidate erratum/clarification for spec v3.1; none is a
format deviation.

- **R1 (octave is a per-chunk symbol). — LANDED in v4.4 (2026-08-16); no
  longer a reading.** §4 said the denotation of a stored chunk is `2^e V`;
  the §6 code counts (C0 = 193 = 48 × 4 octaves + ZERO,
  log2 193 = 7.59 bits/chunk) only close if each chunk carries a 2-bit
  octave `o` from the row's 4-octave menu anchored at `e`. Implemented as:
  chunk denotation `2^(e+o) V`. v4.4 states this in §4's normative text and
  in §5's row-header paragraph, and adds the canonical scale split that
  fixes the (e,o) relabeling freedom the sum-only denotation creates.
  Kept here as the provenance record.
- **R2 (truncation is drop semantics, not re-encoding).** A C2 stream
  truncated by one digit is served with the position-0 contribution absent:
  `V = β^t(β^T u + Σ_{k≥1} β^k d_k)`. It is *not* re-interpreted as a
  native C1 word — that would need `β²=2i`'s `i`-rotation absorbed by the
  tail digits, which the digit set cannot do. Same reason promotion is
  strictly prefix-restoration: encode at the deepest class you will ever
  serve; shallower operating points are prefixes of that stored string
  (framing §6 "every degraded operating point is a prefix").
- **R3 (glue "matched (t,T)").** §6's "matched (t,T) across the pair" is
  read as: both chunks of a glued pair sit in the same rate-class
  configuration (same twist *menu* and tail length), not that the twist
  *bit* values must be equal — the 2.15/2.65 bpw figures only close with
  the twist bit free per chunk.

- **R4 (per-row rate class in the stream) — IMPLEMENTED 2026-08-10.**
  Spec v3.1 §5 puts the rate-class id in the ROW header; the `.fs3`
  reference stream originally hoisted it to the stream header. Now:
  streams whose rows all share the header class serialize unchanged
  (minor=0, byte-identical to before); mixed-class streams write
  minor=1 with one class byte per row after the row's e byte. Python
  writer/reader (`fspec3/stream.py`, `fastenc.decode_tensor_mixed`),
  C reader (`fs3_read.c`: `row_class[]`, per-row glue check, minor>1
  rejected), and golden fixtures (7th stream: mixed C0/C2/C1g) landed
  together; `fs3_selftest` checks per-row classes bit-exact.

## v3.1 change note (APPLIED to the spec 2026-08-09, David's go)

The five edits below are now normative text in
`docs/feldspar-codec-spec-v3.1.tex` (§6 served-distortion +
centroid-term + settle paragraphs, §6 rate-table sentence, §11 G6, and
the changelog). The history of how they arrived and were verified:

`feldspar-spec-v3_1-change-note-2026-08-09` (served-distortion
accounting) arrived from another session **via David** — the sanctioned
transfer path; per the cross-session protocol its claims were
independently re-verified here before anything landed:
`reference/v3/verify_v31_note.py` re-derives the penalty table with this
line's own arithmetic (fspec3 doubled-int digit extraction) and a
different seed. Result (uniform-input MC, N=200k, nearest-codeword
storage, local M3, **measured**): penalties 3.49/2.96/2.68/3.47 dB at
j=1..4 vs the note's 3.49/2.97/2.69/3.48; bias shares
38.8/21.7/11.8/24.4% vs 38.9/21.9/11.7/24.3%; closed-form
c_j = Σ_{k<j} β^k·(1/2,1/4,1/4,0) matches the empirical bias at every j.
Two decorrelated implementations agree.

Label namespace: the note's proposed edits are cited here as
**v3.1-note E1..E5**, distinct from this registry's X-labels (this
registry's former "E1" is now X1 for that reason). Disposition in this
line:

- **v3.1-note E1/E3 (served-distortion accounting): adopted as
  reporting rules.** Any truncation-served figure quoted from this line
  is labeled truncation-served, never passed off as direct-encode; the
  ~3 dB penalty is real and verified.
- **v3.1-note E2 (truncation centroid term): implemented**, as
  `decode_rows(..., centroid=True)` (`fspec3/encode.py`, `CENTROID`
  table). Serve-time only, never folded into stored strings; exact
  dyadic; no-op at drop=0; verified to recover error on encoded data
  (test_centroid_term). Kernel-side pooled-term variant is future work
  with the engine wiring.
- **v3.1-note E4 (demote-time settle): not implemented.** Recorded as a
  terminal-demotion-only option; it rewrites served digits and MUST NOT
  be used in completable serving.
- **v3.1-note E5 / G6, G6b: open.** Checkpoint-scale re-measurement and
  acceptance-rate questions; belongs to a registered experiment with
  pre-registered bands, not this registry.
- Applied by the keeper on David's explicit go, 2026-08-09: v3.1 tex
  written, built, hashed, and pinned; v3.0 retained in docs/ as the
  superseded record. The spec table (Table 1) carries the note's
  registered numbers; this line's independent reproduction is the
  cross-check, cited in the caption.

## Extensions

- **X1 (typed attention declaration, container-mandatory).** v2 lesson:
  attention treatment as a free-text conformance string allowed vague or
  missing declarations, and non-conforming attention paths appeared
  silently. The v3 line makes the declaration structural, three ways:
  (1) closed vocabulary — `fspec3/conformance.py` / `fs3_conformance.h`
  admit only {none, on-codebook, dequant, int8, fp16, fp32, snapped} per
  axis (QK, AV, KV-cache); "snapped" requires a non-empty quality-cost
  note at construction; the multiplier-free-covers-attention claim is
  derived (True only if all three axes are on-codebook), never asserted.
  (2) every `.fs3` container header carries the record — `write_fs3`
  has no default, so an undeclared stream cannot be serialized, so it
  cannot exist, so it cannot be benchmarked. (3) a repo lint
  (`reference/v3/tests/test_conformance_lint.py`) fails the suite for
  any v3 engine directory without a parseable `fs3_attn_conformance`
  definition, and checks the snapped-note and derived-claim rules
  against the C initializers. Container/tooling level, not
  codec-normative.

- **X2 (ternary tensor-class profile, classes T1/T2 — LANDED as v4.7 §6.1, 2026-08-23; original proposal record: spec text
  owed).** 2026-08-19, from David's "Feldspar Ternary Profile, design
  proposal v0.1", implemented against v4.4 (spec now v4.6): weights as depth-d NAF trit
  planes with a per-row pow2 exponent, five trits per byte, plane-major
  body behind the same `.fs3` header, class ids 10 (T1) and 11 (T2)
  appended to the §6 table, per-row class byte = per-row depth. Under
  §1's scalar-grid sentence as written (unchanged v4.4–v4.6; v4.6's
  transport carve-out does not cover codeword sets) a T1/T2 stream is a
  NON-CONFORMANT weight representation; the additive amendment — now
  targeting v4.7 — is drafted in
  `docs/feldspar-ternary-profile-design-v0_1.md` §7 and awaits David's
  go (keeper rule). Implementations: `fspec3.ternary`
  (reference + tests), `runtime/codec` (reader + trit reference +
  goldens), `runtime/kernels/gemv` (FC_CODE_TRIT: `trit-ref`, `trit-sa`,
  `trit-neon`, multiplier-free), `runtime/lm` (C core binds both codes;
  Rust core refuses, owed), `flow` (`TernaryPlanes`), `tools/ptq`
  (`P2_RC=T1|T2`, `P2_RD_CLASSES`, `P2_TRITS` control). Gate G-T1
  exactness MEASURED PASS; G-T2/G-T3 pre-registered, not run
  (`experiments/main/ternary-profile-001-g-t1-exactness/`).

## Container format (`fsc`) — informative, container/tooling level

The multi-tensor container is a PACKAGING convention around `.fs3`
streams. It is not codec-normative: changing it is an encoder-side /
container-kind change under spec §12, never a codec-major event. The
`.fs3` stream extension and its `FS3\0` magic are unchanged — those ARE
read-compatibility, and renaming them would be a §12 major. Source of
record for the bytes: `reference/v3/fspec3/container.py` (docstring +
code); this section is the spec-side statement of it. (Whether this
section also belongs in the tex as an informative appendix is David's
call — asked 2026-08-17, not yet answered; it lives here meanwhile so
the format is written down somewhere normative-adjacent.)

**Name and versions.** `fsc` = feldspar codec container (David,
2026-08-17: the codec is at 4.4, no major in a name). Manifest header
`fsc\t2` is the current format. `fs3c\t1` (2026-08-09 .. 08-17) is the
LEGACY format: every reader accepts it read-only and reports it as
legacy; no producer writes it; the verifier reports it as legacy and
"not a producible artifact". Any other header is refused.

**Directory layout (format 2):**

| path | contents |
|---|---|
| `manifest.tsv` | header, provenance hash, attention declaration, index (TSV so the C loader stays trivial) |
| `streams/<name>.fs3` | one `.fs3` stream per CODED tensor (each stream also carries the X1 attention record) |
| `dyad/<name>.dyad` | one exact DYADIC tensor: N little-endian int32 mantissas then N int8 exponents, row-major; element = m·2^e; canonical m odd or (0,0) |
| `i32/<name>.i32` | one little-endian int32 array (bookkeeping: column permutations, gauge/diag indices, the had4 flag) |
| `provenance.tsv` | producer / repo commit / spec pin / model / fixture / knobs / run identity / parent (audit item 33); carries `container_format` and `container_kinds` |

**manifest.tsv lines (tab-separated):**

```
fsc   2
prov  <sha256 of provenance.tsv>
attn  <qk> <av> <kv> <mf> <note>
coded <name> <relfile> <rows> <cols> <class> <menu>
dyad  <name> <relfile> <dim0> <dim1>        (dim1==0 -> 1-D)
i32   <name> <relfile> <dim0> <dim1>        (dim1==0 -> 1-D)
```

**No floating point in the artifact (David, 2026-08-17).** Readers see
ONLY the kinds `coded`, `dyad`, `i32`, `attn`, `prov`. Concretely:
matmul weights AND embedding tables (`embed_tokens`, `wte`, `wpe`, and
the head as its own tensor `lm_head` — the tie is a training choice) are
`coded`; RMSNorm/LayerNorm gains, biases, attention sinks and the MoE
router are `dyad` — the exact dyadic each f32 already is, LOSSLESS (an
f32 normal has a 24-bit significand and integer-exponent range
[-149,104]; f32 DENORMALS do not fit an int8 exponent and are REFUSED by
the writer rather than flushed — none has occurred in a produced tensor;
if one does, the design widens the exponent, it does not snap);
permutations are `i32`. An fsc 2 manifest carrying an `fp32` line is
refused by every loader (`lm_model.c`, `lm-rs`, `fs3_hooks.c`) and by
`tools/ptq/verify_container.py` (exit 2).

**What readers do with `dyad`.** The fp cores materialise m·2^e into f32
(`ldexpf`; exact whenever the value is f32-representable, which every
producer-written dyad is; a mantissa beyond 24 bits is reported as
rounded, never silent) — so the fp core computes on the SAME numbers it
read from the fp32 sidecar before: proven bitwise on 2026-08-17 (fsc 2
fixture vs its fs3c 1 twin, C and Rust cores, three MuP families,
8 positions × 256 logits each: identical). The exact core
(`LM_IMPL=rust FC_EXACT=1`, `tools/exact/exact_forward.py`) reads the
(m,e) pairs AS the dyadic they are — no conversion — and decodes the
coded embedding/head tables from their symbols; certified against each
other on all four families (0 disjoint of 1536 intervals per family).

**Rate classes for the coded tables** (defaults in
`tools/ptq/gpu_ptq_search.py`, quality-first): token table `P2_EMBED_RC`
C2, position table `P2_POS_RC` C4 (talk-session-001, measured), head
`P2_HEAD_RC` C4 pending the cluster measurement that this format change
re-opened (see the branch's experiment record).

**Legacy `fs3c 1`** (read-only): additionally `fp32 <name> <relfile>
<dim0> <dim1>` under `fp/<name>.f32`, permutations stored as f32.
Existing cluster artifacts (`/path/to/checkpoints/spec-v3-002/...`)
are of this kind; they still load, and are reported as legacy at load.

## Parity

Engine-by-engine and codec-by-codec parity state (the five-point bar,
per-implementation statuses, known gaps) lives in
[docs/engine-parity.md](engine-parity.md), established 2026-08-09.

## Conformance

Every engine publishes an `fc_conformance` declaration (working
conventions rule 5; `runtime/src/fc_engine.h`). The v3 line's declaration
lives in `runtime/engines/codec-vehicle/codec_vehicle.c`; until the fc_engine
wiring lands, its scope is the GEMV kernel only and says so explicitly
(attention: none/not implemented — never a silent exception).


**Design proposals (non-normative, 2026-08-16):** `docs/fractional-depth-audit-spec-v0_1.pdf` — pre-registered gate for the drift-engine string accumulator (depends on v3.4 stencil + v3.5 clearance test; no spec change); implementation `tools/qat/fractional_depth_audit.py`.
