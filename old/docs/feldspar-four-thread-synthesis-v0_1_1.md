# Quartz Boolean — four-thread synthesis

Document: quartz-four-thread-synthesis · v0.1.1 · 2026-07-19 · session cobalt-marmot
v0.1.1: audit correction — the CH-B3 compute figure qualified as GEMV-path (whole-token 0.86× with software write-side); no other change.
Inputs: brass-otter (ladder-closed-snap-tax v04), juniper-flywheel (v007), pewter-finch (glu-results v05), cinder-heron (lattice-closure v05). All threads are one program — exact Boolean execution and in-representation training on the 24-cell lattice — diverged in silos on different vehicles.

## 1. What each thread holds

**juniper-flywheel** — the training ladder's foundation plus the from-scratch and preconditioning arcs, on a 280k d=128 vehicle. GT0 (backward parity) bit-exact; GT1 (optimizer parity) with dyadic-LR penalty −0.0015 and bit-reproducibility demonstrated; GT2 width frontier met at (4,12,8). FS1: in-codebook from-scratch beats every sign-optimizer arm (2.641 vs fp-Lion 2.968), with attribution ~0.07 init / ~0.26 format and the deployment-hysteresis hypothesis; fp/AdamW external bar 2.047, gap 0.53–0.59. GP1 preconditioner ladder NEGATIVE with mechanism (magnitude updates evaluated at a churning skeleton amplify the churn; every failure co-locates with O1 > 70%). GP2/B11 island attribution: the norm **backward** is the dominant island cost (~0.8 nats); shift-softmax nearly free (+0.06); frozen-L1 boundary +0.20; best lattice arm = full-Jacobian norm at 2.636@800, gap to AdamW 0.33.

**brass-otter** — the training ladder's close-out, on a reconstructed d=64 vehicle. GT3 tail PASS (0/1.1M chunks outside W=16); shift-norm quality FAIL (+0.512) resolved by re-specification: the norm as radius bookkeeping — deferred per-token scalar, exact self-inner-product r², σ-adic split 1/r = 2⁻ᵃ·ROM(1/√m), projection backward as one coded inner product + 1/m ROM + one axpy — **passing at b_n=2 (−0.0006) with zero divisions; the division fallback retired unfired**. Mechanism isolated: the missing projection term (0.506 of the 0.512), not forward scale precision (0.006). GT4: Track Q (Hamilton-tied quaternion linear, d=124) beats Track R by −0.254 at matched bytes; promoted with the 3.75× compute-asymmetry label. Snap-tax decomposition: from-scratch full-lattice tax is only +0.077, concentrated 5:1 in the embedding/head snap; b_e identified as a traffic-free dial. Docs: training proposal v0.1.3 (ladder closed), execution v0.2.2.

**cinder-heron** — the execution/deployment side, on a 0.8M d=128 vehicle. Portable C on four ISAs: skeleton GEMV 1.43× int8 on compute at 5.33× less weight traffic (whole-token 0.86× with the write-side butterfly in software); two ledger corrections (plane-ops 111 vs the estimated 35–45; exact-carry growth ~12 bits/layer). GB2 rehearsal: shell-ladder companding retires the MSB-truncation emulation (at ~12 bits/chunk the gap was 0.62 nats); per-row dyadic scales close the per-bit gap to scalar RTN to ~0.1 bpw (3.89 bpw at near-int4 quality); frozen-code weight QAT recovers **past** fp32; STE-with-refresh recorded unstable under coarse VQ. Lattice-valid embeddings collapse block-0 stream residuals 14.3→3.84 bits. In-path mean subtraction retired with mechanism (the all-ones vector is 2ω — a codebook direction — so mean removal re-mixes residuals); replaced by the boundary rank-one form W(x−μ1)=Wx−μ(W1). QLN-in-the-loop training closes the power-of-two σ wobble completely. **Gate-arithmetic correction: §6 mixed per-weight and per-chunk units; the GB2 threshold is b̄ρ ≤ 5.9, not 1.4 — and the traffic condition is MET at block-0 qkv (b̄ρ 3.83 → 74% of int8) on the rehearsal model.** B10: full-pipeline lattice closure (dyadic attention + ReLU + QLN, in-loop) — format model within 0.003 of fp32; exact widths now measure true accumulated precision (~30 bits deep), so bounded-b write-side carry is the sole remaining error mechanism. Named next: truncation sweep b∈{3,4,5}.

**pewter-finch** — the from-scratch continuation, on the rebuilt d=64 vehicle. FS4-G1: the frozen coarsest boundary (unit-shell e=0 embeddings, ~1.15 bpw, frozen) **beats** the trainable lattice boundary (−0.050) and hands the network a permanent 2.00-bit block-0 stream by construction. FS4-G6: ShiftNorm isolated as the dominant vehicle cost (+0.718, with instability signatures); the activation family exonerated — ReGLU beats SwiGLU (−0.021) and is lattice-legal. AdamW gap re-read at 0.42–0.44 (under the 0.5 trigger, close to it). Registered-but-unbuilt lever: integer rsqrt via CLZ + parity + small ROM. Also the program's reproducibility incident (B8): the broken session's executed environment differed from its archived source; absolute curves not reproducible; consequence correctly applied as internal-comparisons-only.

## 2. Learned in common (independent convergences)

**C1 — Normalization is THE load-bearing island, and it is now solved.** Four independent attacks, one mechanism, one resolution:
- juniper B11: cost is the norm backward, not the forward shift (~0.8 nats; continuous-detached no better than shift-detached).
- brass-otter B9: same mechanism isolated quantitatively (projection term 0.506; forward mantissa 0.006) and **resolved** — projection-backward + odd-mantissa ROM at b_n=2 passes at reference quality, no divisions.
- pewter-finch G6: +0.718 measured for ShiftNorm with the same instability signatures; its registered rsqrt-ROM lever is exactly the mechanism brass-otter already built and measured.
- cinder-heron B8/B9: the complementary pieces — mean handling (boundary rank-one, answering juniper's open "mean-centering untested") and the demonstration that in-loop training can absorb the σ wobble on the conversion track.

The division-per-token fallback that juniper's B11 fired is retired by brass-otter's B9. Pewter's G6 shelf entry and juniper's GP2-G/detached-scale shelf entries are superseded, not merely shelved: their arms should be re-run with the projection norm.

**C2 — Structural levers beat soft levers; in-loop beats post-hoc; frozen beats trainable.** The soft residual-regularization penalty measured exactly zero (cinder B5, λ-invariant). Every structural move worked: snapped embeddings collapsed stream residuals 14.3→3.84 (cinder B7); the frozen coarse boundary gave 2.00 bits permanently and *beat* the trainable boundary (pewter G1); in-loop training went 3-for-3 on boundary treatments, twice finishing better than the fp baseline (cinder B9/B10). From-scratch in-codebook training (juniper/pewter FS1) is the limiting case of the same principle and carries its own +0.26-nat format-side lead.

**C3 — The embedding/head boundary is the interface, and it is cheap to own.** Brass-otter: the from-scratch lattice tax is +0.077 total, 5:1 in the embedding snap, with b_e a traffic-free dial. Cinder: lattice embeddings are what collapse the stream. Pewter: freezing them at the coarsest codebook costs less than nothing. Three threads independently fund the byte-lattice embedding program with numbers: designed-for-the-codebook inputs attack the +0.064 that snapping costs.

**C4 — Exact carry grows and bounded-b re-expression is the designed answer, now the *only* error mechanism.** ~12 bits/layer measured in C (cinder B3), int32 saturation events in deep stacks, ~30-bit true widths in the closed pipeline (cinder B10), consistent with risk (2) in both proposal lineages. With closure everywhere, per-layer write-side truncation via the proven shell ladder replaces grid rounding entirely; the B4/B5 frontier says b≈4 holds int8-class quality.

**C5 — The sign/hysteresis mechanism has two-sided evidence.** The in-codebook lead survives the identical-init control in both FS1 runs (~0.26 nats to the format side), with deployment hysteresis as the candidate mechanism; GP1's across-the-board preconditioning failure is its mirror image — magnitude updates destroy exactly the hysteresis that gives the lead, with the staged arm closing the loop (re-agitation from a settled walk). One mechanism explains a positive and five negatives.

**C6 — Dyadic-everything is nearly free; the tax was always two places.** Dyadic LR −0.0015; dyadic init snap favorable (−0.14); shift-softmax +0.06; dyadic attention in-loop quality-free. The lattice program's entire measured quality cost sat in the norm (C1, fixed) and the embedding interface (C3, cheap and funded). ReGLU makes the GLU family lattice-legal at no cost (−0.021).

## 3. Conflicts and collisions to resolve at merge

**X1 — Entry-ID collision.** All four notebooks use B3–B11 with different content. Merged notebook must namespace: JF-Bn, BO-Bn, CH-Bn, PF-Bn.

**X2 — Execution-proposal version fork.** Two lineages from v0.2.0: cinder kept v0.2.0 and accumulated corrections *in its notebook only* (plane-ops 111; gate arithmetic b̄ρ≤5.9; shell-ladder companding; STE instability); juniper→brass-otter advanced to v0.2.1→v0.2.2 (trit orientation pin, GT cross-refs, B-entry records) *without* cinder's corrections. Verified by grep: v0.2.2 still carries "35–45 bit-plane ops" and "b̄ρ ≤ 1.4" — both measured wrong. v0.3.0 must merge both lineages; the b̄ρ line is the priority fix because a downstream reader of v0.2.2 would score GB2 as failed when it has (on the rehearsal model, corrected arithmetic) passed at the block-0 qkv layer class.

**X3 — GB2 status disagreement.** brass-otter v0.1.3: "GB2 remains the open request." cinder-heron: GB2's frontier condition passes strongly, and the traffic condition passes at one layer class under corrected arithmetic; open remainder = deeper layer classes (pending the closure treatments cinder then built in B10) + pythia-scale confirmation. Merge resolves in cinder's favor with the scale-up outstanding.

**X4 — Two live norm designs, not actually in conflict.** cinder's QLN + in-loop training (conversion track: cheap, needs training-with) vs brass-otter's projection norm at b_n=2 (exact track: reference quality, no retrain constraint, no wobble by construction). Assign per track; a same-vehicle head-to-head is cheap insurance.

**X5 — Cross-environment absolutes are non-comparable — now a program rule.** Pewter B8 proved it with numbers (Δ0.82 at identical source); brass-otter ran in a reconstruction environment; vehicles differ (210k/280k/818k). All merged claims are internal comparisons; the manifest-everything convention (juniper's zip-as-persistence-layer, all state included) is the working answer and should be the standard.

**X6 — Track Q is unknown outside brass-otter.** The promotion is single-seed and single-vehicle; v0.1.3 itself flags multi-seed insurance before Q hardens into dependencies. Neither the FS arms nor the closed-pipeline vehicle use Hamilton tying yet — that is an untested composition, and Q's +width-for-bytes trade should compound with the memory-bound story.

## 4. Proposed merged agenda

1. **Docs first (this session's remaining work if approved).** Execution proposal v0.3.0 merging both lineages: gate-arithmetic fix (b̄ρ ≤ 5.9, per-chunk formula 5.585+b_e+4b̄ρ), plane-ops 111, shell-ladder companding into §5, coarse-VQ STE instability into §10, trit orientation pin and signed cross-layer t carried over, GB2 status restated per X3, B-refs namespaced per X1. Training proposal stays closed at v0.1.3 with an erratum pointer. Merged lab notebook with the namespace map and a supersession table (which shelf entries BO-B9 retires).
2. **The unification vehicle.** One from-scratch run composing every pass on a single vehicle: Track Q tying + frozen unit-shell embeddings + ReGLU + projection norm (b_n=2) + boundary rank-one mean + dyadic attention + shell-ladder bounded-b carry + exact dyadic Lion at GT2 widths — against the A-rg (RMSNorm+ReGLU, AdamW) bar. Prediction with a number: pewter's +0.718 norm cost disappears (BO-B9 measured its replacement at −0.0006), which alone would take the L-max-class arm from 3.23 to ~2.5 territory and put the AdamW gap well under the 0.5 trigger.
3. **Cheap re-runs unlocked by BO-B9:** pewter's L-rgs/L-max with the projection norm; juniper's gp2ln arm extended to 2000 (already the best lattice arm, state retained).
4. **cinder's named next:** truncation sweep b∈{3,4,5} on the closed-pipeline model → the deployable per-layer-class traffic table for corrected GB2.
5. **Multi-seed insurance** on the GT4 Track Q promotion (3 seeds, 300 steps each — hours of CPU).
6. **Scale-up:** the original GB2 target (pythia-70m) with the full merged recipe; also where the byte-lattice embedding gating question (C3) and the H200 preconditioning sweep (juniper GP1 re-open condition (c)) live.

## 5. Supersession table

| Superseded entry | By | Action |
|---|---|---|
| JF-B11 GP2-G octave-gain shelf; detached-scale norm shelf | BO-B9 projection norm | re-run arms with projection norm |
| PF-B10 G6 "ShiftNorm goes back to design"; rsqrt-ROM lever (unbuilt) | BO-B9 (built, measured) | adopt; re-run L-rgs/L-max |
| JF-B11 fired fallback (division/token/layer) | BO-B9 | retired unfired |
| CH proposal v0.2.0 §4 "35–45 plane ops" and §6 "b̄ρ≤1.4" (also in v0.2.1/v0.2.2) | CH-B3 (111), CH-B9 (≤5.9) | v0.3.0 text fix |
| CH-B4 MSB-truncation companding | CH-B5 shell ladder | already retired in-thread |
| brass-otter v0.1.3 "GB2 open" | CH-B9/B10 | restate: frontier pass; traffic pass at qkv-0; scale-up outstanding |
| JF-B7 hysteresis hypothesis (hypothesis only) | JF-B9 GP1 mirror evidence | upgrade to supported mechanism, still single-vehicle |
