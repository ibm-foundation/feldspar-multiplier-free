# U3 — write-side truncation sweep on the closed-pipeline model: the deployable traffic table

Document: quartz-u3-design-note · v0.1.2 · 2026-07-20 · status: EXECUTED + H-b1 REGISTERED (v0.1.2)
Session: walnut-kestrel (WK). Companion: merged notebook (merged-ladder item U3; CH-B10 named this measurement), WK session notebook (WK-B2 records the ladder reorder — U3 pursued ahead of U2 at David's direction; U2 design note v0.1.0 remains DRAFT with SI-G4..G7 registered and untouched).
Lineage: CH-B10 (full-pipeline lattice closure; exact widths ≈30–32 bits at all closed inputs past block-0 attention vs 10.2 at qkv-0; verdict: bounded-b write-side re-expression is the sole remaining error mechanism); CH-B4/B5 (shell-ladder companding frontier — b≈4 holds int8-class quality on the adapted model); CH-B9 (corrected GB2 traffic arithmetic: threshold b̄ρ ≤ 5.9, block-0 qkv already MET at 3.83 → 74% of int8); SI-B3 (b=4 write-side carry trained in-loop composed cleanly, widths bounded at b+2, on the from-scratch vehicle).

## 1. Question

CH-B10 left the closed-pipeline model lossless-except-truncation: every one of the 16 linear inputs sits exactly on a dyadic grid, and the ~30-bit widths are true accumulated precision, not error. The chosen deployment operating point is bounded-b write-side carry via the B5-proven shell ladder. What has never been run is the sweep that converts those exact widths into a rate knob: per-layer write-side truncation at b ∈ {3,4,5} on this model, quality vs carried width, yielding the deployable per-layer-class traffic table under the corrected GB2 arithmetic. Secondary question, priced but conditional: if inference-time truncation alone misses its band, does a short heal with truncation in the loop recover it (the in-loop lever went 3-for-3 in B7–B10, and SI-B3 trained b=4 from step 0 without incident)?

## 2. Environment and regime

One environment: CH stack rebuilt in this container at /path/to/home/ch from code/cinder-heron + state/cinder-heron; tinyshakespeare re-fetched. Per program rule 1, no archived absolute number is compared across the container boundary — every reference re-runs here first: R0 fp32 baseline (from tiny_gpt.pt), R1 int8 control, R2 b=∞ closed-pipeline format model (tiny_gpt_boundary_format.pt, no truncation) — R2 is the bar every truncated arm is read against. Val protocol: 16 fixed val batches drawn once at session start with the seeded stream (seed 20260716, stream 777) and reused verbatim for every reading, R0–R2 included. Regime on all verdicts: 0.8M sandbox model, single seed, this container (single CPU core, foreground-chunked against resumable state), eval-first (heal conditional). Bands, inherited unchanged: equivalence ±0.013 (the GT2/U2 convention at these loss levels); "not worse" tolerance 0.05.

## 3. Arms

**Family T — uniform truncation, eval-only (the frontier).**
T3, T4, T5: the R2 model evaluated with write-side truncation applied at every one of the 16 closed linear inputs, residual truncated to b bits below the chunk's skeleton radius on the shell ladder (the same dyadic-grid form SI-B3 simulated in training), b ∈ {3,4,5}. b=∞ is R2, recorded not re-run. Per arm, at every layer class (qkv / proj / up / down × L0–L3): post-truncation b̄ρ and p50 width, bits/chunk, and % of int8 traffic under the corrected arithmetic — this grid is the traffic table regardless of which b wins.

**Family M — mixed policy (arithmetic, no new runs).**
M1: the per-class table from Family T composed into a mixed operating point — block-0 qkv keeps its native 3.8-bit stream (already under gate), each remaining class assigned the smallest b whose class-local quality contribution is band-clean if the T arms show per-class separation. M1 is assembled from Family T telemetry plus at most one confirming eval of the assembled policy; it exists so the table ships as a policy, not just a curve.

**Family H — heal under truncation (conditional).**
H1: fires only if WK-G1 fails on all of T3–T5 — take the best-reading b, resume tiny_gpt_boundary_format.pt for 400 steps with truncation in the loop (STE through the truncation point, the SI-B3 form), re-evaluate. H1 is the registered lever, not the primary read: the deployment story wants truncation to be free at eval time, and the note records it that way if it is.

## 4. Gates (registered before running; minted in WK per §2 of FORKING)

**WK-G1 — the b=4 operating point holds.** |val(T4) − val(R2)| ≤ 0.013. This is the B4/B5 frontier claim ("b≈4 holds int8-class quality") transported to the closed pipeline, now as a pre-registered equivalence test on the vehicle of record. PASS ⇒ b=4 is the operating point of record for the write side. FAIL ⇒ read T5: if T5 passes the same band, the operating point moves to 5 and the traffic table is computed there; if T5 also fails, H1 fires. Point prediction, recorded for calibration only: T4 within +0.005 of R2 (SI-B3's trained-in b=4 was quality-free; eval-only should cost a little more, not a lot).

**WK-G2 — the traffic condition generalizes past block-0.** At the operating point fixed by WK-G1 (or by H1), every layer class satisfies the corrected GB2 criterion b̄ρ ≤ 5.9, i.e. exact-form activation traffic at or under int8 per class. PASS ⇒ the GB2 traffic condition — previously MET at one layer class — is met at all 16, and the deployable table closes the sandbox rehearsal's open remainder (supersession-table row: "deeper layer classes, sweep pending"). FAIL ⇒ the failing classes are named with values; the mixed policy M1 becomes the shipped table and the failing classes queue the streaming prime-peeling encoder as their registered lever.

**WK-G3 — format telemetry clean.** At the operating point: (a) every truncated chunk lands exactly on its dyadic grid (closure probe, worst deviation 0); (b) measured integer widths ≤ b + 2 format overhead at every class (the SI-B3 bound); (c) no fp32 leaks into the truncation path (AST/no-multiply check on the truncation kernel, the GB1 convention). Any clause failing is a bug, not a result — fix and re-run before reading G1/G2.

**Kill condition (whole-note).** If H1 fires and the healed best-b arm still misses the 0.05 not-worse band vs R2, shelve "eval-time bounded-b carry at b ≤ 5 on the closed pipeline" with all five values (T3–T5, H1, R2), regime = 0.8M sandbox, single seed, 1500+400 lineage checkpoint; the re-run trigger is the forward-quantized activation QAT successor (CH-B10 authorization (1)), which trains the network to live under the truncation from further back.

## 5. Order and compute

R0 → R1 → R2 → T4 → T3 → T5 → (M1) → (H1). T4 runs before T3/T5 so WK-G1 reads earliest. Eval-only sweep ≈ 15–30 minutes at SI-B3's measured rates; H1, if it fires, adds ≈ 20–30 minutes of healing. Checkpoint every 200 steps if H1 runs; all state exported per the zip standard.

## 6. Out of scope

U2 families A–D (design note drafted, pending); multi-seed (U4); pythia-70m and the 235k-checkpoint GB2 confirmation (U5); the streaming prime-peeling encoder (registered lever only); GB3 fabric ledger; forward-quantized activation QAT (named as the kill condition's re-run trigger, not run here); production-repo contact.

## 7. Extension (v0.1.1, at David's direction): the aggressive frontier b ∈ {0,1,2}

Same protocol, same references, same fixed val batches. Arms T2, T1, T0
(eval-only; T0 = skeleton-only, residual replaced by the nearest-codebook
fallback — a mechanism change, not just a smaller b). Registered predictions,
from the measured eval-only slope (cost ×~2.4 per bit removed: +0.0002 →
+0.0031 → +0.0073): T2 ≈ +0.018, T1 ≈ +0.045 (borderline), T0 breaks the
trend upward (B4/B5 skeleton-class points cost ≈+0.37 on the pre-closure
model; the closed pipeline may do better but not band-better).

**WK-G4 — aggressive operating point.** b_aggr = smallest b whose eval-only
Δ vs R2 is ≤ 0.05 (the not-worse convention). Registered prediction: b_aggr
= 1. Each arm additionally reports carried b̄ρ, wmax ≤ b+2 (T0: skeleton
widths), closure, and traffic per the same anchor.

**WK-G5 — heal recovery (conditional, priced, not run without direction).**
At any b failing the 0.013 equivalence band but inside 0.05, a 400-step heal
with truncation in the loop (STE) is the registered lever to promote it to
equivalence; measured harness rate prices this at roughly an hour of
foreground-chunked compute per arm. Runs only on explicit direction.

## 8. Extension (v0.1.2, at David's direction): heal at b=1 — the loss curve

Fires the shelved re-run trigger recorded in WK-B5. Arm H-b1: resume the
closed-pipeline model with b=1 write-side truncation in the loop (STE) at all
16 linear inputs, training exactly the CH heal subset (the 8 qkv/up bias
tensors; proj/down carry no bias), AdamW lr=3e-4, batch 16, 400 steps, train
stream seeded 20260720. Val on the fixed batches: curve points every 50 steps
on the first 8 batches; record numbers at step 0 and step 400 on all 16.
Heal-regime choice, recorded: during training, per-input grids are frozen at
their step-0 detection refined 2^8 finer (biases drift off-grid mid-heal;
projection to the fixed fine grid is part of the b=1 sim). At step 400 the
healed biases are snapped to the original bias grid and the number of record
is an exact-path eval on all 16 batches (closure must re-verify).

**WK-G6 — heal recovery at b=1.** PASS if the snapped, healed model's
eval Δ vs R2 is ≤ 0.05 (promotes b=1 to "not worse, training required").
Stretch: ≤ 0.013. Registered prediction: FAIL with partial recovery, healed
Δ ≈ +0.08 — the 3-for-3 heal history closed gaps an order of magnitude
smaller with this same 8-bias lever, and the knee mechanism (residual
direction information destroyed at 1 bit) is not bias-repairable, only
re-centerable. The curve shape is the deliverable either way: fast early
drop then plateau ⇒ re-centering only, QAT successor owns the rest; steady
descent through step 400 ⇒ the lever is bigger than predicted and a longer
heal is worth pricing.

## Changelog

v0.1.0 (2026-07-20): initial draft; gates WK-G1..G3 registered; awaiting approval.
v0.1.0 (2026-07-20, later): approved and executed; results filed as WK-B3. WK-G1 PASS (b=4, +0.0031 ≤ 0.013), WK-G2 PASS (all 16 classes ≤ 5.9; 84% of int8 network mean), WK-G3 PASS after the registered fix-and-re-run (probe overflow erratum, see WK-B3). H1 not fired; M1 collapses to uniform-b headroom. Execution proposal flagged as owing v0.3.1 (traffic claim upgrade).
v0.1.1 (2026-07-20): extension registered at David's direction — aggressive frontier b ∈ {0,1,2}, gates WK-G4 (eval-only not-worse frontier, prediction b_aggr=1) and WK-G5 (conditional heal lever, priced) registered before running.
v0.1.1 (2026-07-20, later): extension executed, results filed as WK-B5. WK-G4 reads b_aggr = 2 (prediction wrong — the cost curve has a knee between b=3 and b=2; T1 fails the band 3× over, T0 breaks upward). b=1 and b=0 shelved with regimes; WK-G5 heal at b=2 priced and unrun.
v0.1.2 (2026-07-20): H-b1 heal-at-b=1 registered at David's direction (fires the WK-B5 shelf trigger); WK-G6 registered with prediction (FAIL at ≈+0.08, partial recovery) before running.
