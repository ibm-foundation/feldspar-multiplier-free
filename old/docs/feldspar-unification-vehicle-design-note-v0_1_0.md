# U1 — the unification vehicle: every proven pass, composed, against the fp/AdamW bar

Document: quartz-unification-vehicle-design-note · v0.1.0 · 2026-07-20 · status: approved 2026-07-20
Session: saffron-ibex (SI). Companion: quartz-boolean-lab-notebook-merged-v1.md (front matter §"Merged ladder", item U1) + SI session notebook.
Lineage: composes JF-B7/FS1 (in-codebook training), PF-B9/B10 FS4 (frozen coarse boundary, ReGLU, the A-rg bar), BO-B8 GT4 (Track Q Hamilton tying), BO-B9 (projection norm, b_n=2), CH-B8–B10 (boundary rank-one mean, dyadic attention, shell-ladder bounded-b carry), JF-B6 GT2 (widths 4,12,8). Registered prediction inherited from the merge: the +0.718 PF-G6 norm cost disappears (its replacement measured −0.0006 in BO's environment), putting the AdamW gap well under the 0.5 trigger.

## 1. Question

Each pass won its gate in isolation, in its own thread, on its own vehicle. U1 asks the only question none of them answered: do the wins compose? One from-scratch run carrying every proven mechanism at once, scored against the strongest external bar the program has (fp/AdamW on the best-measured vehicle, A-rg), with the pass/fail arithmetic registered here before any code exists.

## 2. Environment and regime

New container (SI), so per program rule 1 no archived absolute number crosses in: **all three scored arms re-run here**, including the bar. Vehicle base: the PF GLU vehicle (tinyshakespeare char GPT, 4L/4H, block 128, GLU MLP hidden 168, ~207.5k params at d=64), seed 20260716, batch stream 777, eval = 16 fixed val batches (gen 20260716), 2000 steps, eval/200. Regime label on every verdict: single seed, this vehicle, this horizon, Lion LR untuned at 2^-11 vs AdamW at its reference 3e-4, memory-bound accounting for anything traffic-priced.

Compute constraint, stated once with numbers: the U vehicle's Hamilton tying at d_q≈124 carries ~3.75× the label-multiply volume of d=64 (BO-B8), and 2000+400 steps is ~8× BO's measured 300-step run. If the container cannot close the full horizon, the pre-registered fallback is a matched-step reading at the longest step all three arms reach (internal comparison at matched steps, gates re-scored there, horizon recorded in the regime label). The fallback is a parameter, not a redesign.

## 3. The composed arm (U-core), pass by pass

| pass | source | operationalization in U-core |
|---|---|---|
| Hamilton tying (Track Q) | BO-B8 | every linear = quaternion left-multiplication blocks (4 params/16 entries); d_q chosen so params match the A-rg vehicle within 0.1% (target d_q≈124, exact value fixed at build); embeddings/positional unstructured, chunk-managed |
| frozen unit-shell boundary | PF-B9 | tok+pos snapped at t=0 to one V24 label per 4-chunk at e=0, frozen; tied head; terminal heal +400 steps gains-only |
| ReGLU MLP | PF-B10 | relu-gated GLU, hidden sized to hold the param match; lattice-legal member of the GLU family |
| projection norm | BO-B9 | r²=⟨x,x⟩ on count wires; 1/r = 2^-a/√m via odd-mantissa ROM at **b_n=2**; true-Jacobian backward with the projection term (one self-class inner product + 1/m ROM + one lattice axpy per token per layer); zero divisions |
| boundary rank-one mean | CH-B8 | **site empty on this vehicle** — the bar and U-core both run RMS semantics (no mean path). Carried in the recipe because U5's pythia vehicle is LayerNorm-semantics; there the mean folds into the following linear as the rank-one write-side term. Registered here so the composition inventory is complete, not silently dropped |
| dyadic attention | CH-B10 | softmax weights snapped to powers of two, shift-only sum normalization, STE, clamp <2^-9 to zero; trained in the loop from step 0 (the 3-for-3 in-loop lever) |
| shell-ladder bounded-b carry | CH-B5/B10 | write-side re-expression at **b=4** at every linear write, in the forward with STE from step 0; b=4 is the B4/B5-measured int8-class point |
| exact dyadic Lion | JF-B7 | integer masters from step 0, GT2 gate widths **(4,12,8)**, LR 2^-11, betas 1−2^-3/1−2^-7, wd 0; no fp parameter tensor anywhere in the lineage |

The one fp parameter class is norm gains (as in every FS arm to date); dyadic gains stay a registered follow-up, not run here.

## 4. Arms (three scored; nothing else runs unless a gate fails)

| arm | vehicle | boundary | optimizer | role |
|---|---|---|---|---|
| A-rg | d=64, RMSNorm+ReGLU | trainable fp | AdamW 3e-4 | the bar, re-run in this environment |
| L-rg | d=64, RMSNorm+ReGLU | unit-shell e=0 frozen, +heal | dyadic Lion 2^-11 | control anchor = best single-thread lattice recipe, re-run |
| U-core | d_q≈124 Hamilton-tied, projection-norm+ReGLU, dyadic attention, b=4 carry | unit-shell e=0 frozen, +heal | exact dyadic Lion 2^-11, widths (4,12,8) | the composition |

## 5. Gates (registered before running; SI namespace)

**SI-G1 — the composition gap (headline).** gap = final(U-core, post-heal) − final(A-rg). PASS: gap ≤ 0.5 (the FS4-G3 trigger, now promoted to a pass condition because the merge predicted it). Registered point prediction: PF read the RMSNorm-lineage gap at 0.44; Track Q was worth −0.25 on its vehicle at 300 steps and dominated from step 50; projection norm replaces a −0.0006-cost mechanism for a fp one; dyadic attention and b=4 carry each measured ~free in-loop. Point prediction **gap ≈ 0.2**, direction firm, magnitude soft (Track Q's lead is a 300-step number). FAIL ⇒ shelve nothing yet; run the decomposition ladder (§6) before any verdict.

**SI-G2 — composition does not lose to its parts.** final(U-core) ≤ final(L-rg) + 0.05. The composed arm must at least match the best single-thread recipe re-run in the same environment; the 0.05 band absorbs single-seed noise at FS4-G1's measured scale. FAIL with SI-G1 PASS ⇒ the composition works but some pass is paying; decomposition ladder identifies which, and that pass gets shelved with its value, regime = this composition.

**SI-G3 — the format actually holds (telemetry, binary).** All of: (a) block-0 stream skel = 1.000 at mean width 2.00 bits for the whole run (PF-B9's buy, by construction); (b) every linear input detects an exact dyadic grid at the final checkpoint (CH-B10 closure); (c) zero divisions executed anywhere in forward, backward, or optimizer; (d) write-side residual widths at linear inputs bounded by b=4 + format overhead, not the 30-bit exact carry. Any miss ⇒ the run is not measuring the format and SI-G1/G2 are void for that run — fix, re-run.

**Kill condition (whole-note).** U-core diverges (non-monotone val past step 600 by >0.3, the ShiftNorm instability signature) in two attempts ⇒ shelve the full composition, regime = d_q≈124/2k/single-seed/untuned-LR, re-run trigger = any component's U2 re-run changing its verdict, and fall back to pairwise composition (Track Q + frozen boundary only) as the reduced U1.

## 6. Decomposition ladder (pre-registered, fires only on SI-G1 or SI-G2 failure)

Peel one pass per arm, in the order of least prior evidence at this composition point: (1) −dyadic attention, (2) −b=4 carry (exact carry forward), (3) −Track Q (d=64 unstructured, keep everything else), (4) −projection norm (fp RMSNorm). Each peel is one arm, same protocol; the first peel that recovers ≥60% of the miss names the paying pass. Attribution beyond that is out of scope.

## 7. Out of scope this session

Attention exp and cross-entropy head stay boundary/fp32 (unchanged program scope). Byte-lattice embeddings (FS3), dyadic gains, LR tuning for Lion, multi-seed (that is U4), any pythia-scale reading (U5), module unification (queued behind U1 per code/README). No production-repo contact; sandbox only.

## 8. Deliverables

SI notebook entries with verbatim curves and telemetry; resumable state for every arm including failures; gate verdicts with regime labels; on SI-G1 PASS, an erratum-level rev queue entry for the from-scratch proposal (U1 result section) — the doc rev itself follows the one-session-custody rule.

## Changelog

v0.1.0 (2026-07-20): initial draft, gates SI-G1..G3 + kill condition registered; approved same day, code phase opened.
