# U2 — supersession re-runs, the Track Q ablation, and the b_e frontier

Document: quartz-u2-design-note · v0.1.0 · 2026-07-20 · status: DRAFT — awaiting approval
Session: saffron-ibex (SI). Companion: merged notebook (supersession table, merged-ladder item U2) + SI notebook (SI-B3 named the Track Q ablation into this note; the b_e sweep added at David's direction this session).
Lineage: supersession table rows 1 and 3 (projection norm replaces every shift-norm shelf — re-run PF and JF arms); JF-B11 (gp2 discriminator chain, gp2ln 2.636@800 with state retained, "extend to 2000"); BO-B10 closure correction (embedding triples are lattice-valid; b_e is a traffic-free dial, frontier unrun); SI-B3 (Track Q non-transfer, attribution open).

## 1. Questions

Three, sharing one protocol. (a) Supersession: the projection norm replaced every shift-norm result at merge on the strength of one 300-step reading in one environment — do the superseded arms actually recover when re-run with it, on both the PF lineage and the JF gp2 chain? (b) Attribution: U1 measured the four added passes netting to +0.031 over the best single-thread recipe while Track Q alone had read −0.25 in isolation — which pass owns what? (c) The b_e frontier: the embedding/head snap owns ~5:1 of the from-scratch tax, and BO-B10 showed rows carried as triples (t, v̄, ρ_{b_e}) stay lattice-valid at zero traffic cost — does a coarse-snapped boundary that learns within a b_e-bit leash beat the frozen one that just won FS4-G1?

## 2. Environments and regime

Two environments, never cross-compared. **PF stack** (/path/to/home/qb, the SI-B3 container state): families A–C; all comparisons against SI-B3's re-run numbers (A-rg 2.0493, L-rg 2.5097, U-core 2.5405). **JF stack** (/path/to/home/jf, built from code/juniper-flywheel + state/juniper-flywheel): family D; per program rule 1 the archived JF references do not cross containers, so D re-runs its own reference arm here. Regime on all verdicts: single seed 20260716, stream 777, this container (single CPU core, foreground-chunked against resumable state), Lion 2^-11 untuned. Bands, fixed once: equivalence = ±0.013 (the 0.5%-of-final GT2 convention at these loss levels); promotion of a new mechanism requires ≥0.02 improvement; "not worse" tolerance 0.05 (the FS4/SI-G2 convention).

## 3. Arms

**Family A — norm supersession, PF lineage.**
A1 (L-pn): L-rg re-specified with the projection norm (b_n=2, true Jacobian) replacing fp RMSNorm; everything else identical (unstructured d=64 GLU vehicle, frozen e=0 boundary, ReGLU, dyadic Lion, 2000+400). The superseded L-rgs/L-max ReLU² arms are not re-run: their vehicle class is itself superseded by the GLU family (FS4-G4/G5), so the load-bearing question is the norm swap on the vehicle of record.

**Family B — Track Q ablation.**
B1 (U-noQ): U-core with Hamilton tying removed — unstructured d=64 GLU vehicle (exactly the L-rg/A-rg shape, 207,488 params) carrying everything else composed: projection norm, frozen boundary, ReGLU, dyadic attention, b=4 write-side carry, widths (4,12,8), Lion 2^-11, 2000+400. With A1 in hand the attribution chain closes by arithmetic: (A1−L-rg) = norm swap; (B1−A1) = dyadic attention + b=4 carry jointly; (U-core−B1) = Hamilton tying in composition.

**Family C — the b_e frontier.**
C1, C2: U-core with the tok/pos boundary trainable as managed masters from the identical e=0 unit-shell snap, deployed each step as nearest-skeleton point plus residual truncated to b_e bits below the chunk's skeleton radius (grid t·2^-b_e), b_e ∈ {2, 4}; head tied, so the classifier reads the same triples. b_e=0 is U-core, recorded not re-run. Terminal heal freezes masters as usual. Boundary rows are read once per token, so the added residual bits are traffic-negligible by the BO-B10 accounting; the block-0 stream instrument records what the leash actually costs in width.

**Family D — JF gp2 supersession.**
D-ref: the JF-B11 full-LayerNorm-no-affine arm (best lattice arm of that chain) re-run in this container @800 — the in-environment reference the archived 2.636 cannot provide. D1a: same vehicle with the projection norm (b_n=2) in place of the norm — the in-format, division-free form of the mechanism JF-B11 identified. D1a is RMS-semantics where D-ref carries a mean; if D1a misses its band, D1b (conditional) adds the CH-B8 boundary rank-one mean to isolate mean-centering — the exact split JF-B11 verdict 2 left untested. D2: gp2ln extended 800→2000 from the retained gp2ln_state.pkl (cross-container resumption of exact-integer state, recorded as such; informational, no gate).

## 4. Gates (registered before running)

**SI-G4 — norm supersession holds on the PF lineage.** |final(A1) − 2.5097| ≤ 0.013. PASS ⇒ the merge-time supersession is confirmed at 2000+400 on the vehicle of record and the projection norm is the norm of record with no fp scale path anywhere in the L lineage. FAIL ⇒ the BO-B9 −0.0006 reading is regime-conditional on its 300-step GELU vehicle; record the value, keep RMSNorm in the recipe, re-examine at U4.

**SI-G5 — Track Q attribution.** Δ_Q = 2.5405 − final(B1), read against the equivalence band: Δ_Q ≤ −0.013 ⇒ tying helps in composition and the SI-B3 non-transfer note is amended; |Δ_Q| < 0.013 ⇒ tying is quality-neutral composed, and its promotion rests on the memory-traffic argument alone pending U4; Δ_Q ≥ +0.013 ⇒ tying costs quality in composition — flag the GT4 promotion for re-examination at U4 (a single seed cannot demote it). Informational companion: (B1 − A1) prices dyadic attention + b=4 carry jointly, with the pre-registered expectation ≈0 from CH-B10's 3-for-3.

**SI-G6 — learned coarse boundary.** PASS ⇒ promote the b_e dial: min(final C1, C2) ≤ 2.5405 − 0.02 AND that arm's block-0 mean stream width ≤ 2 + b_e bits with the closure probe clean. FAIL ⇒ shelve "coarse-snapped trainable boundary," gate values recorded per arm, regime = composed vehicle, 2k+400, single seed, b_e ∈ {2,4}; the frozen boundary remains the recipe and the byte-lattice embedding program keeps the claim on the remaining +0.064.

**SI-G7 — JF supersession, in-format and division-free.** |final(D1a or, if fired, D1b) − final(D-ref)| ≤ 0.013 @800. PASS ⇒ the last division in the JF chain's best arm is retired and the supersession table's re-run action closes. FAIL after D1b ⇒ the JF vehicle carries something the BO vehicle did not; shelve with both values and the LN-vs-RMS split now measured.

**Kill condition (whole-note).** Any arm showing the instability signature (non-monotone val by >0.3 past step 600) in two attempts is recorded and dropped; it does not block the other families.

## 5. Order and compute

A1 → B1 → C1 → C2 → D-ref → D1a (→D1b) → D2. Estimated 60–80 minutes total on this core at SI-B3's measured rates; every arm checkpoints every 200 steps.

## 6. Out of scope

Multi-seed (U4), truncation sweep (U3), pythia scale (U5), byte-lattice native-codebook embeddings (FS3 — SI-G6 failing funds it, SI-G6 passing narrows it), module unification, LR tuning, production-repo contact.

## Changelog

v0.1.0 (2026-07-20): initial draft; gates SI-G4..G7 registered; awaiting approval.
