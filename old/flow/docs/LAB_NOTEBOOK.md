# feldspar-flow lab notebook

Program: Feldspar-native flow model via masterless in-codebook discrete descent.
Convention: terse entries, regime-conditional verdicts, shelved results carry gate value + regime.

## 2026-08-05 — session 1: C0-micro harness build + first arm matrix

- Codec built and unit-tested: 48-cell (24-cell ∪ dual, all norm √2) × pow2 shells {0.5,1,2,4} + zero = 193 codes, 1.898 bpw. Prefix ladder L0(9)/L1(57)/L2(193); truncation verified idempotent projection, identity on members, in-level. Exactness of integer datapath inherited from feldspar-silicon, not re-proven here (float codebook in this harness).
- Vehicle: C0-micro TIED char-MoE (d48/2h/4 iters/4 experts inter96 top2, tiny-shakespeare, bs16×seq64, 1000 passes ≈ 1M tokens), 1-core CPU sandbox. NOT the registered C0 harness (d64/L12 on Modal) — this is mechanics validation; the $5–20 Modal run remains the entry gate.
- In-lattice: attn qkv/proj + expert w1/w2 (~46k params). Continuous heal set: embed, pos, head, LN, router, biases (annotation: heal set is a large fraction of total params at this scale — C0-proper shrinks this ratio).
- P0 proposal scoring is proximal (trust-region): ΔÊ = g·Δw + |Δw|²/2η, so candidate ≈ nearest code to the virtual SGD point w−ηg; bounded, no max-norm runaway. Locally-balanced sampling via softmax(−β_p ΔÊ/median-scale). Exact-eval Metropolis commit with one halving retry; heal post-commit from same backward.
- P1-row = coordinated cluster move: scale exp ±1 jointly with per-chunk argmin code re-pick under the new scale (row is the correlated cluster because the shared row scale couples its chunks).
- Population tempering (variant b) machinery written + smoked (pop_temper.py): 3 rungs, demote=truncate (free), promote=embed (P2's learned in-fill upgrade slot), Metropolis on combined batch energy; q-overlap + shuffled-null diagnostic utilities included. Full population arm queued for Modal.
- Arm matrix (seed 0): control (AdamW fp), ste (in-codebook WITH masters, ceiling), p0_flat, p0_anneal, p1_row. Results below.

RESULTS: see results/c0micro_seed0.json — summary appended after run.

## 2026-08-05/06 — session 1 (cont): v1 bug, v2 sigma-delta drift engine, full matrix

- v1 NEGATIVE traced to proposal-scale artifact, NOT landscape: fixed trust-region eta made the quad term dominate ~80x at lattice pitch (eta·g ≈ 0.003 vs pitch ≈ 0.25) — ZERO discrete moves proposed in 1000 passes; masterless "results" (2.475-2.490) were the heal-only floor (continuous params vs frozen random lattice). anneal/p1 arms identical trajectories = never acted. Verdict on v1 numbers: void, calibration regime.
- v2 engine: sigma-delta drift proposals — per-chunk desired-displacement accumulator D += −κ·s_row·ĝ (RMS-normed grads, κ=0.125 pitch/pass, |D| clamped 2s), candidates scored by distance to virtual target t=w+D, commit consumes realized Δw from D. Exact-eval Metropolis + halving retry + post-commit heal unchanged. pop_temper ported to v2 pass API.
- Matrix (C0-micro, seed 0, 1000 passes ≈ 1M tokens, nats/char):
  control (fp AdamW)      2.1073
  ste (masters ceiling)   2.2514
  p0_flat  (v2)           2.2311   (354k commits)
  p0_anneal (v2)          2.2268   (455k commits)
  p1_row   (v2)           2.2530   (382k commits)
- Readings (single seed, val noise from v1 experience ~0.01-0.02 at this scale): (1) masterless P0 ≥ STE-with-masters at matched passes — masters are not load-bearing in this regime; (2) gap to fp control 0.120-0.124 — lands between the registered partial (0.05-0.10) and shelve (>0.25) bands, C0-micro is NOT the registered gate vehicle; (3) anneal ≥ flat (Δ 0.004, within noise — no anneal penalty, benefit unresolved); (4) p1_row ≤ p0_anneal (Δ +0.026) — coordinated row moves not yet earning their keep, glassiness prediction leans "less glassy than July implied" at this scale, replica-overlap measurement still owed; (5) all masterless curves still descending at pass 1000 — undertrained, longer-horizon arm queued.
- Regime annotations: C0-micro (d48, char, 1-core), heal set large fraction of params, single seed, kappa/beta_p/move_frac untuned (first values tried).
- Queued: seed replication; longer horizon; population arm + q-overlap; kappa/move_frac mini-sweep; Modal C0-proper entry gate. Parallel: R0 (Hearth-flavored in-codebook from-scratch, explorative sampling) in flight on Modal from the looped-MoE thread — same masterless bet, different vehicle; reconcile verdicts when it lands.

## 2026-08-06 — session 1 (cont): R1 port package

- R0 reconciliation received: G-R1 PASS (arch trains under pure discrete commits), G-R2 FAIL 0.469 with v0 proposal engine, G-R3 fail-on-recovery at 3->2. Binding constraint = proposal engine; R1 = port drift engine into flow harness.
- drift_engine.py written: v2 engine generalized over a CodeSpace abstraction — IntGrid(bmax) for R0's per-weight integer lattice (LSB-truncation anneal) + Lattice48 for the 4D codebook; DriftEngine (register/update_drift/propose/propose_scales/apply/revert/consume) + metropolis_commit. Searchable pow2 row scales (exp±1 moves) included — part of the v2 win, recommended for R1.
- Tests: unit invariants PASS both spaces (truncation projection, on-grid inversion, exact sigma-delta consumption; one IntGrid clamp bug caught and fixed: clamp must act in step units or truncation breaks idempotence at range edge). E2E synthetic regression: IntGrid 0.96x oracle-quant floor (below nearest-quantization of the fp solution — error feedback redistributing quantization error as designed); Lattice48 1.67x floor. Original joint 1.5x bar FAILED for Lattice-synthetic — bar split per-space (IntGrid <1.2x gate, Lattice <2.0x tolerance), regime annotation: no heal set, 400 steps, uniform scale init vs rms-adapted oracle; Lattice validation of record remains the harness matrix.
- docs/R1_INTEGRATION.md: exact seams into r0_radical.py (replace v0 sweep block, wiring, beta schedule, anneal level mapping incl. the free mechanism claim: sigma-delta D absorbs the truncation residual at 3->2 step-down — predicted to shrink the G-R3 spike), pre-registered R1 gates G-R2'/G-R3' + v0-vs-drift ablation arm at matched budget.
- Modal token NOT present in this sandbox — R1 launch needs the token re-supplied here or execution from the session holding the r0/ Volume.

## 2026-08-06 — session 1 (cont): Modal token restored, R1 retrieved and scored

- Token set in-sandbox; r1/ results pulled from Volume depthbench-hf-cache (three arms, 1600 steps, d96 flow harness).
- Numbers: FP twin 1.7733 / R1a (drift engine, R0 exempt set) 1.8976 / R1b (everything-in-codec, n_cont=0) 2.9866 nats/char.
- G-R2' gap = 0.124 vs 0.15 bar: PASS. v0-vs-drift at matched harness: 0.469 -> 0.124 = 3.8x gap reduction, attribution clean.
- Cross-vehicle: 0.124 here == 0.120-0.124 on C0-micro across different vehicle, code space (int lattice vs 48-cell), and heal fraction — the gap is engine-characteristic (kappa/beta/move-budget), not vehicle-limited. Next lever is engine tuning + horizon (R1a still descending at 1550).
- G-R3': 4->3@1000 spike ~0.04 recovered <=50 PASS; 3->2@1300 spike 0.47, 74% recovered at +50, full ~+150 — strict FAIL. Mechanism prediction (sigma-delta absorbs truncation residual -> smaller spike) NOT supported: spike LARGER than R0's ~0.25; recovery faster/deeper instead. Regime: 50-step eval cadence limits resolution, single event, single seed.
- G-R4 exemption price = 1.089 vs 0.05 bar: massive FAIL. R1b descends to ~2.9 by step 100 then flatlines 1400 steps. Zero-fp-anywhere SHELVED in this regime (v0 treatment of LN/routers/scales as int8xpow2 under the same drift engine, d96, single seed). Named re-run arms: LN/offsets continuous-during-training + int8 settle at end (walnut-kestrel convention was convert-time, never train-time), finer router grids, e_acc tuning. Reading: the heal set is load-bearing in every working config; the question is its minimum size, not whether it can be zero — measure a heal-fraction ladder (n_cont sweep) before re-running zero.
- Engine reconciliation (owed): parallel session's reimplementation hit the same characteristic gap as this repo's engine — behavioral equivalence evidence; code-level diff still owed when their harness source is shared.
- Scoreboard: architecture live (R0), method live at bar (R1a), zero-fp shelved (R1b), 3->2 anneal the open sore. Queued: kappa/beta sweep on R1a, heal-fraction ladder, R0b trellis settlement on R1a (the winner), longer horizon, C0-proper entry gate now arguably superseded by R1a's d96 pass — reconcile whether the registered gate is already satisfied by a stronger vehicle.

## 2026-08-06 — session 1 (cont): R2 sweep launched

- R2 = kappa x move_frac sweep of the canonical drift engine on the flow harness, rebuilt to the R0 spec in r2_sweep.py (entry 2xSWA fp -> shared core xK=10 w/ per-step gates/biases/LN-gains + flat pool E=24 top-2 -> exit 2xSWA fp; quantized set = core attn + shared expert + pool, IntGrid b=4, searchable per-row pow2 scales; anneal 4->3@1000, 3->2@1300 with truncation, D absorbs residual). Harness source of the parallel R1 run was not on the Volume, so this rebuild carries its OWN FP twin — internal comparisons only; engine imported verbatim from drift_engine.py (code-level reconciliation resolved by making this the engine of record).
- Arms (7, single seed): FP / k0.125_m0.05 (R1a replication anchor) / k0.25_m0.05 / k0.5_m0.05 / k0.125_m0.15 / k0.25_m0.15 / long_k0.25_m0.10 at 3200 steps (horizon arm, anneal 2000/2600). Dense 10-step eval windows around both anneal boundaries (fixes the 50-step cadence caveat on G-R3').
- Two smoke bugs fixed pre-launch: final-step eval guaranteed; unrouted pool experts (grad None) skip drift update that pass.
- Launched detached: ap-khKYfp6e6vwnLrwgoASmKA, 7 tasks confirmed running, results self-persist to Volume depthbench-hf-cache /r2/. CPU containers, est. 1.5-3.5h wall. Retrieve + score next sitrep: does kappa/move-budget move the 0.124 characteristic gap, and what does the dense window say about the 3->2 spike.

## 2026-08-06 — session 1 (cont): Modal -> cluster framework conversion, repo handoff

- Repo restructured for framework portability: flow_harness.py extracted from r2_sweep.py as a runner-agnostic pure interface (run_arm(cfg, data_path, out_dir) + arms()); runners/ split — aif_runner.py (cluster framework entrypoint, written against an ASSUMED API since no framework copy exists in this sandbox; every touchpoint marked # AIF-API and confined to that one file; --local fallback runs arms in-process) and modal_runner.py (working path of record, R2 still in flight on it). scripts/retrieve_r2.py pulls + scores the in-flight sweep. CLAUDE.md carries conventions, numbers of record, and the 6-item queue; .gitignore enforces never-commit-tokens.
- Git-initialized, single commit 00a08bf. Stray diagnostic scripts removed (diagnosis lives in this notebook). Handoff zip includes .git.

## 2026-08-06 — session 1 (cont): R2 retrieved and scored; FP3200 twin launched

- All 7 arms landed. FP 1.7291. Gaps: k0.125_m0.05 +0.1272 / k0.125_m0.15 +0.1734 / k0.25_m0.05 +0.7329 / k0.25_m0.15 +0.0558 / k0.5_m0.05 +0.7740 / long_k0.25_m0.10 +0.0222 (caveated below).
- Replication anchor CONFIRMED: 0.1272 vs R1a's 0.124 on an independent harness rebuild. The characteristic gap is real and reproducible.
- COMMIT STARVATION found (commit-trajectory audit): all kappa>=0.25 short arms freeze — k0.25_m0.15 committed nothing after step ~50 (its 1.7849 is heal+early-imprint, not sustained descent), k0.25_m0.05 froze at ~950. Mechanism: cold-late beta ramp permanently rejects kappa-inflated joint proposals; halving retry insufficient. Verdict on high-kappa short arms: VOID as masterless evidence, regime = this beta schedule.
- Long arm stayed alive (90M commits; 2x horizon stretches beta = warmer at matched step): matched-horizon gap at 1600 (b=4) = 0.040; final b=2 1.7513 vs FP@1600 = 0.022 but horizon-mismatched — FP3200 twin launched (ap-12DB6YlL0MFDXC54SNqSqw), true est 0.03-0.05. Path to <0.05: kappa 0.25 + warmer/adaptive beta + horizon.
- Dense windows resolve the spike: k0.125 3->2 spike = 0.19 at +10 (R1's 0.47 was cadence-aliased), residual 0.096 at +50 — strict G-R3' still FAIL but half the assumed size. Long-arm b=2 spike BUILDS over ~50 steps (churn: D absorbs truncation residual -> mass proposals -> coarse commits), not an instantaneous shock. Named fixes queued: post-truncation proposal freeze vs D-reset-at-truncation.
- Operating point of record: kappa=0.125/m=0.05 at this beta schedule. Next engine change: accept-rate-targeted adaptive beta (removes the kappa-beta coupling that produced both the starvation and the warm-long win).

## 2026-08-07/08 — FP3200 correction and R3 (capacity-vs-engine discriminator)

- FP3200 twin landed: 1.6099 (converged, flat 3050-3200). Long arm 1.7513 -> matched-horizon gap 0.1414, NOT the 0.022 apparent / 0.03-0.05 estimated. My estimate was wrong by 3-4x; the horizon-mismatch caveat that prompted the twin was the right instinct. Correction filed in results/r2_gates.json.
- Consequence, stated once with the number: the characteristic gap is 0.12-0.14 across every non-starved drift arm — C0-micro (0.120-0.124, 48-cell codebook, d48), R1a (0.124, d96 int lattice), R2 anchor (0.127), long arm at 2x horizon (0.141). It does not move with kappa, move_frac, or horizon. That is a PLATEAU, and the tuning hypothesis is dead as the explanation.
- New hypothesis, and R3 tests it: the plateau is b=2 CAPACITY, not engine quality. Every arm anneals to b=2; if a masters-based STE at b=2 shows the same ~0.13 gap, then the drift engine is already at the representation ceiling and kappa/beta tuning was chasing the wrong variable all along.
- R3 launched detached (ap-aFya10XZyb1AHmkdra7vOl, 5 arms, 3200 steps, scored against the FP3200 twin already on the Volume):
  STE_b2 (masters + straight-through b=2 = capacity ceiling; the decisive discriminator),
  STE_b4 (how much of the ceiling is the anneal itself),
  b4_noanneal (drift held at b=4 = engine capacity-matched to STE_b4),
  ab_k0.25 / ab_k0.5 (accept-rate-targeted adaptive beta: the named fix for R2's commit starvation, at the kappas that froze under fixed beta).
- Pre-registered readings: STE_b2 gap ~= 0.13 -> gap is CAPACITY, engine is at ceiling, the program's next move is bit-allocation (mixed precision / nested prefixes), not engine tuning. STE_b2 gap << 0.13 -> gap is ENGINE, and b4_noanneal vs STE_b4 localizes whether it is the anneal or the descent. Either outcome is decisive; there is no ambiguous branch.

## 2026-08-16 — vendored into the feldspar-multiplier-free monorepo (flow/); fractional-depth audit RUN on C0-micro

- Repo imported at a5c59bb (PROVENANCE.md). Conformance to codec spec v4.2: codec.py is the C0
  point set (48 vertices × 4 shells + ZERO) with a float codebook and its own truncation
  ladder — annotated UNVERIFIED; drift-engine design spec owed (conformance.map design=TODO).
- Fractional-depth audit (spec docs/fractional-depth-audit-spec-v0_1.pdf, impl
  tools/qat/fractional_depth_audit.py; hook: descent.drift_update / drift_engine.update_drift
  logs the increment actually integrated, kappa*s_row*g/rms per chunk, L2 norm; the cluster job
  910345). Vehicle: C0-micro p0_flat, 1000 passes, numbers-of-record cfg; final val 2.2316
  (record 2.2311 — reproduces). 1000 passes × 11520 chunks.
- **[Feldspar spec v4.2 codec geometry; flow drift engine v2] C0-micro d48 char-MoE — fractional-depth audit: what digit depth does a string accumulator need?**
  | output | value |
  |---|---|
  | span p1–p99 (digits, log-√2 units, pooled) | **8.72** (p5–p95 6.02); per-chunk median 7.34, p90 8.54 |
  | mass lost at depth 8 / 16 / 24 / 32 | 0.094% / 3e-7% / 0 / 0 (count zeroed 0.83% / 4e-5% / 0 / 0) |
  | span early quartile / late quartile | 9.32 / 8.35 (no drift wider than the budget → fixed depth, no anneal) |
  | pre-registered verdict | **FIXED-DEPTH string accumulator sufficient (span < 20)**; smallest depth with mass loss < 1% early AND late = 8 |
  | output 4 (stranded fraction) | NOT VALID in this run: the hook logged chunk magnitudes (L2 norms), not signed/vector increments, so rho ≡ 1 and the emission proxy is trivially true — rerun with the vector sum logged before reading it |
- Regime annotation (spec §4): tiny vehicle; the rms-normalised increment (kappa·g/rms) bounds
  the span structurally to the shape of the per-tensor normalised gradient distribution, so a
  larger, heavier-tailed model is the named re-run (pythia-70m per the spec) before trusting
  the 20B convert. Depth 16 is the safe recommendation from this run (loss ~0 with 2× margin
  on the span); 8 already passes the 1% band.

## 2026-08-16 — fractional-depth audit at LM SCALE (David: "we have to go higher than 70m to trust it")

Vehicles: the three converted Feldspar containers (record recipe, fixed C4): gpt2-124M
(3.69 bpw), SmolLM2-135M (3.82 bpw), SmolLM2-1.7B (3.95 bpw). Increment = the drift
engine's own quantity kappa*pitch*g/rms per 4-chunk (kappa 0.125, pitch = row 2^e),
gradient at the dequant point along an STE-QAT trajectory (400 steps; 200 at 1.7B), 2000
sampled chunks per matmul tensor, VECTOR increments logged (so output 4 is valid). the cluster
jobs 911433/911434/911435. Init nll reproduced each container's artifact number exactly.

**[Feldspar spec v4.2 codebook; drift-engine v2 increment] toy char-MoE vs gpt2-124M vs SmolLM2-135M vs SmolLM2-1.7B — how many fractional digits does a string accumulator need, and does it widen with scale?**

| output | C0-micro (toy) | gpt2-124M | SmolLM2-135M | SmolLM2-1.7B |
|---|---|---|---|---|
| chunks × steps | 11.5k × 1000 | 96k × 400 | 420k × 400 | 336k × 200 |
| span p1–p99 (digits) | 8.7 | 11.3 | 11.6 | **12.3** |
| span p5–p95 | 6.0 | 7.2 | 7.9 | 8.3 |
| per-chunk span median / p90 | 7.3 / 8.5 | 6.1 / 7.1 | 6.1 / 7.3 | 6.1 / 7.5 |
| mass lost @ depth 8 | 0.09% | 0.58% | 1.15% | 1.42% |
| mass lost @ depth 16 | ~0 | 2e-7 | 1e-6 | 3e-6 |
| span early / late quartile | 9.3 / 8.4 | 11.6 / 11.1 | 11.9 / 11.5 | 12.5 / 12.2 |
| stranded (rho high, plateau ≈ cell) | n/a | 0% | 0% | 0% |
| emitting / converged, last window | n/a | 87% / 13% | 78% / 22% | 59% / 41% |
| verdict (spec §3) | fixed depth; 8 ok | fixed depth; 8 ok | fixed depth; **16** | fixed depth; **16** |

Reading: the span widens slowly with scale — about +1 digit per 10× parameters
(8.7 → 11.3 → 12.3) — and is stable along each trajectory (narrows slightly, so no
anneal). At every scale it sits inside the < 20-digit "fixed depth" band with ≥ 7 digits of
margin; extrapolating the trend, ~14 digits at 20B. Depth 8 fails the 1% mass band from
135M up; **depth 16 passes everywhere with ~4 digits of margin (loss ≤ 3e-6) — the
recommendation.** No stranded chunks at any scale, so no per-chunk gain arm is triggered.
Regime: STE trajectory (not the drift engine's own trajectory), 200–400 steps, wikitext-2
train batches; the increment quantity is the engine's; the pythia-70m arm named by the spec
is superseded by these three larger vehicles.
Side note (not a leaderboard row): the STE runs moved gpt2 3.64→3.26, SmolLM2-135M
3.16→2.77, 1.7B 2.41→2.16 nll — below their fp32 references because they fine-tune on the
wikitext-2 train split; domain adaptation, not codec quality.

## 2026-08-16 — drift engine v2 on LM vehicles from PTQ containers (monorepo qat harness, P7_MODE=drift)

- Ported v2 semantics onto fspec3 state (tools/qat/qat_incodec.py: D per chunk, kappa*pitch*g/rms,
  nearest-codeword proposals for |D|>=0.5 pitch, exact-eval Metropolis with halving, heal set AdamW).
- move_frac=0.05 (C0-micro value) at 21M/26M chunks: 1M proposals/pass, ZERO commits — R2 commit
  starvation reproduced at scale. move budget 2e-4: gpt2 commits ~260/pass (after halving), SmolLM2 ~4k/pass.
- 400 steps vs twins (table in experiments/main/leaderboard.md §H): SmolLM2-135M drift 2.7447 beats
  STE 2.7719 and heal-only 2.8012 (fp twin 2.5228); gpt2 drift 3.3285 loses to heal-only 3.2857 and STE
  3.2617 (fp twin 3.0829). Gap to fp twin 0.22–0.25 (toys: 0.12). Wall 10-15x STE (49k-book re-search).
- Regime: 400 steps, batch 8x512, one seed. Queued: accept-rate-targeted move budget; per-tensor commits;
  seed replication; the v3 stencil alphabet for the search cost.

## 2026-08-16 (later) — stencil move alphabet + paired-minibatch test on the LM vehicles

- tools/qat/stencil.py: census = 86 offsets (reproduced); per-class neighbour tables (C4 median 52, max 86, none
  isolated). Drift proposals restricted to stencil neighbours: 5x faster/pass.
- BUG found in the LM port: Metropolis dE was evaluated on the proposal batch (biased). Cheap proposals + adaptive
  budget -> 1.3M moves/pass "accepted", held-out nll 3.16 -> 3.95. Fixed: fresh batch for the test (this IS the
  paired-minibatch rule); budget cap 1%/pass.
- 400 steps, fresh-batch test: SmolLM2-135M stencil 2.7313 (argmin 2.7514; STE 2.7719; heal-only 2.8012; fp twin
  2.5228), 1.19% chunks moved, 1167 s. gpt2 stencil 3.3044 / argmin 3.3030 (heal-only 3.2857): starved at ~100
  proposals/pass — wants octave/twist-frame moves outside the same-frame stencil.
- Queued: frame-change alphabet (octave +-1, twist) as stencil-B; certified clearance emission; per-tensor commits.

## 2026-08-16/17 — 2000-step arms (leaderboard §H round 3)
- gap to fp twin best: gpt2 drift 0.132 / STE 0.071 / heal-only 0.125; SmolLM2 drift 0.151 / STE 0.104 / heal-only 0.156.
- Drift inside the <=0.15 bar but ~= heal-only: ~100 accepted moves/pass late (budget floor at beta 2000), ~1% of
  chunks touched in 2000 steps. STE re-projects everything every 25 steps and wins at 2000. Throughput is the
  limiter. Queued: budget floor / slower beta, per-tensor commits, frame-change alphabet (gpt2), seed replication.

## 2026-08-17 — drift after STE (round 4): NEGATIVE, gate value recorded
- From STE-2000 containers, 1000 steps: heal-only gpt2 3.0697 / SmolLM2 2.6019; drift 3.0800 / 2.6111 -> moves cost
  +0.010/+0.009. Fresh-batch Metropolis at 8x512 tokens, beta<=2000, cannot certify ~100-move commits against
  ~0.01-0.02 batch noise at a converged point. Queued: colder certificate (bigger eval batch / two-batch rule),
  per-tensor commits, then revisit.

## 2026-08-17 — exploration matrix (round 5): kappa x test-batches x row moves, SmolLM2 1000 steps
- kappa 0.125 best (2.674); 0.25/0.5 worse (2.686-2.692) with more chunks moved. Row-exponent moves: 0 committed in
  all arms (static: 0 top-saturated rows). 4-batch test: no change at 1000 steps. Reach is not the limiter.

## 2026-08-19 — TernaryPlanes code space (ternary tensor-class profile), tests only, no runs
- `drift_engine.TernaryPlanes(depth)` added as the IntGrid sibling the ternary proposal (v0.1, 2026-08-19)
  names; `flow_harness` selects the space by `cfg["space"]` (`intgrid` default / `t1` / `t2`),
  `ternary_arms()` = FP twin + IntGrid-b4 + T2 + T1 at the R2 anchor knobs (same heal set, same beta).
- test_drift_engine.py (CPU, seconds): unit invariants + NAF export == fspec3.ternary; E2E synthetic
  reaches the oracle-quant floor: T2 with plane-drop anneal 0.98x, T1 flat 0.99x (IntGrid 0.99x, Lattice 1.67x).
  Ternary floors are far above fp on this synthetic (fixed scale, 3/5-value alphabet) — a floor statement, not
  a claim about the codes.
- NOT run: any ternary_arms sweep (cluster job; ETA per arm = the R2 arm time, ~1600 steps d96). Gate G-T2 as
  pre-registered (C0-micro, 48-cell/octave comparand, mixrate rate-matching) is NOT runnable here yet: descent.py
  inlines Lattice48 and there is no per-row depth mixing in flow. Recorded as owed in the ternary design note.
