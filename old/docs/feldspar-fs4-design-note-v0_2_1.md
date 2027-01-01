# FS4 — frozen coarse boundary, lattice interior, the fp/AdamW bar

Document: quartz-fs4-design-note · v0.2.1 · 2026-07-19 · status: approved; v0.1.0 results filed as PF-B9, v0.2.0 GLU arms filed as PF-B10 [header corrected at merge: the Document line had not been bumped past v0.1.0 despite the v0.2.0 addendum and v0.2.1 changelog below]
Companion: quartz-boolean-lab-notebook-merged-v1.md (PF-B7 filed; PF-B8 = environment rebuild record; FS4 results filed as PF-B9/PF-B10). Merge note (cobalt-marmot): the G6 ShiftNorm verdict below is superseded by the BO-B9 projection norm (training proposal v0.1.4 §3.4); the registered rsqrt-ROM lever is that mechanism, already built and measured. Re-runs queued as merged-ladder U2.
Lineage: FS proposal v0.1.0 (now v0.1.1 in the merged package; FS1 complete per JF-B7/PF-B7, FS2/FS3 open). FS4 is a new arm family from the session notes of 2026-07-19: stay in-codebook and in-lattice through the boundary; ultimate comparison is fp/AdamW; snap embeddings to as coarse a codebook as possible before starting and heal to those frozen beginning and ending points.

## 1. Environment and regime

All arms run in the rebuilt environment (PF-B8): tinyshakespeare char GPT, d=64, 4L/4H, block 128, ~210k params, seed 20260716, batch stream 777, eval = 16 fixed val batches (gen 20260716). The rebuild does not reproduce PF-B7's absolute curves (PF-B8 records the gap with numbers); every FS4 condition is therefore an internal comparison in this environment, and FS1's four arms are re-run here at the FS4 horizon so attribution chains stay within one regime.

## 2. Interpretation of the session notes (registered)

**Boundary = the elementwise boundary and the embedding/head boundary, both.** Two levers:

(a) *Embedding/head boundary.* The tok table (tied head: the beginning and ending points are one tensor in this vehicle) and pos table are snapped at t=0 to the coarsest codebook — one unit-shell V24 label per 4-chunk at a single per-tensor dyadic exponent (e=0), ≈1.15 bpw — and **frozen**. From scratch the init is random, so the snap is free; what the arm measures is the cost of a *frozen lattice-valid* boundary against a trainable one, and what it buys (block-0 residual-width collapse, the traffic quantity the gb2-line instrument prices). "Heal to the frozen endpoints" = the interior and gains adapt toward the fixed anchors throughout, plus a terminal heal phase (400 steps, gains only) before the final reading. Coarseness ladder: e=0 single exponent first; refine (per-chunk exponent window ±1) only if G1 fails.

(b) *Elementwise boundary.* Two substitutions make the elementwise path lattice-preserving: RMSNorm→ShiftNorm (power-of-two scale; a pure shift) and GELU→ReLU² (a mask then a coordinatewise square; dyadic coordinates stay dyadic). With both, every parameterized op deploys on the skeleton and every elementwise op maps lattice points to lattice points. Remaining islands, stated once: attention softmax and the cross-entropy head. Shift-only softmax stays out of scope this session.

**The bar.** fp/AdamW (lr 3e-4, betas (0.9, 0.95), wd 0 — the broken session's reference config, re-measured here), torch-default init, standard vehicle. This is the first time the lattice line is scored against its true external reference rather than Lion-vs-Lion.

## 3. Arms (all 2000 steps, eval every 200, single seed 20260716)

| arm | vehicle | boundary | interior | optimizer |
|---|---|---|---|---|
| A-ref | RMSNorm+GELU | trainable fp | fp | AdamW 3e-4 |
| A-ref′ | ShiftNorm+ReLU² | trainable fp | fp | AdamW 3e-4 |
| L-full | RMSNorm+GELU | trainable lattice (FS1 arm, this env, this horizon) | lattice masters, skeleton forward | exact dyadic Lion 2^-11 |
| L-frozen | RMSNorm+GELU | snapped e=0, frozen | lattice | exact dyadic Lion 2^-11 |
| L-max | ShiftNorm+ReLU² | snapped e=0, frozen | lattice | exact dyadic Lion 2^-11 |

L-frozen and L-max get the terminal heal phase (+400 gains-only steps, fp Lion on gains as in FS1). Norm gains remain the one fp parameter class in the lattice arms; dyadic gains are named as a follow-up, not run here.

## 4. Gates (registered before running)

**FS4-G1 (frozen-boundary cost).** final(L-frozen) − final(L-full) ≤ 0.05. Fail ⇒ shelve "coarsest frozen boundary," regime = random-frozen e=0 at d=64/2k steps; next move is the exponent-window refinement, not abandonment.

**FS4-G2 (island-free excess).** [final(L-max) − final(L-frozen)] − [final(A-ref′) − final(A-ref)] ≤ 0.10. The fp pair prices the vehicle change under the best optimizer; the gate reads only the *excess* penalty the lattice path pays for the same change.

**FS4-G3 (the AdamW gap).** gap = final(best L arm, post-heal) − final(A-ref). Reported as the headline number; no pass threshold this session (first measurement of the bar). Registered trigger: gap > 0.5 ⇒ next lever is a dyadic LR ladder on the lattice path.

**Telemetry.** O1 flip fraction per interval (lattice arms); block-0 stream occupancy and mean residual width at steps 0/1000/2000 for L-frozen vs L-full (the buy side of G1).

## 5. Decision requested

Approve the five-arm FS4 run and the PF-B8/PF-B9 notebook entries. Sandbox only; no production-repo contact. Estimated wall time ≈ 25–35 min total, run sequentially with resumable state.

---

# v0.2.0 addendum — the GLU arms (2026-07-19)

Directive: SwiGLU is the activation that matters. This supersedes the PF-B9-registered
2-arm decomposition. The MLP becomes gate/up/down with hidden 168 (parameter-matched
to the 4d GELU MLP within 1.6%: 3·64·168 = 32,256 vs 2·64·256 = 32,768; 168 ≡ 0 mod 4
for chunking). SwiGLU = silu(gate)⊙up (silu is an island); ReGLU = relu(gate)⊙up is
the lattice-preserving member of the family (mask, then a coordinatewise product of
dyadics — exact; denominators double at the product, a scale-bookkeeping cost only).
ReLU² is the tied-projections degenerate case of ReGLU, so PF-B9's suspect is replaced
by its full-rank relative.

## Arms (2000 steps, same registrations as v0.1.0; lattice arms +400 heal)

| arm | vehicle | boundary | optimizer |
|---|---|---|---|
| A-sw | RMSNorm+SwiGLU | trainable fp | AdamW 3e-4 |
| A-rg | RMSNorm+ReGLU | trainable fp | AdamW 3e-4 |
| L-rg | RMSNorm+ReGLU | unit-shell e=0, frozen | dyadic Lion 2^-11 |
| L-rgs | ShiftNorm+ReGLU | unit-shell e=0, frozen | dyadic Lion 2^-11 |

Init: torch stream 20260716 (GLU vehicles draw more 2-D tensors, so fp inits are not
byte-matched to PF-B9 arms — internal comparisons only); lattice label stream 20260716
in named_parameters order, shared across L arms.

## Gates

**FS4-G4 (SwiGLU bar).** final(A-sw) vs aref 2.215. The external bar becomes
min(aref, A-sw); registered expectation: SwiGLU ≤ GELU.

**FS4-G5 (gate-nonlinearity cost).** final(A-rg) − final(A-sw) ≤ 0.10. Fail ⇒ shelve
relu-gate at this scale, regime-annotate, and the lattice GLU story needs a different
gate nonlinearity (squared-relu gate, hard-sigmoid ladder).

**FS4-G6 (norm attribution, closing PF-B9's open item).** final(L-rgs) − final(L-rg):
≤ 0.10 ⇒ ReLU² (not ShiftNorm) carried the PF-B9 vehicle cost; > 0.30 ⇒ ShiftNorm is
the dominant term and goes back to design. Between: mixed attribution, recorded as
such. Secondary reading: final(L-rg) − lfrozen 2.493 prices the GLU family change
on the frozen-boundary lattice lineage.

**FS4-G3 re-read.** gap = final(best L arm) − min(aref, A-sw), same 0.5 trigger.

Decision requested: approve the four GLU arms; results file as PF-B10. Sandbox only.

Changelog v0.2.1 (2026-07-19) — GLU arms complete, filed as PF-B10. G4 met (bar ->
2.070; best fp 2.049 on A-rg). G5 pass, -0.021 (relu gate leads silu). G6 resolved
at +0.718: ShiftNorm carries the vehicle cost; activation exonerated (L-rg 2.510 vs
lfrozen 2.493). G3 re-read 0.42-0.44, trigger not fired. Next lever registered:
integer rsqrt normalization (rsqrt companion) in place of ShiftNorm.
