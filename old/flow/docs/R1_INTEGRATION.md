# R1 integration: drift_engine into r0_radical.py

Ship: `drift_engine.py` + `codec.py` (codec only needed if a Lattice48 arm is added;
the R0 port itself uses IntGrid). `test_drift_engine.py` must pass in the target env
before any run.

## What gets replaced

R0 v0's proposal block — ρ-subset (4%) descent-biased ±1 sign-flip candidates,
n=4 sweeps, best-of-4 commit — is deleted wholesale. Grads keep exactly the same
role (proposals + continuous heal only; quantized set stays out of Adam).

## Wiring (per quantized tensor, once at build)

    from drift_engine import IntGrid, DriftEngine, metropolis_commit
    space = IntGrid(bmax=4)                     # R0's b=4 start
    eng = DriftEngine(space, kappa=0.125, clamp_mult=2.0, move_frac=0.05)
    eng.register(name, codes_long, scale=s)     # or scale_exp=e for searchable pow2 rows

`codes_long` must be the live tensor the dequant path reads — commits mutate it
in place. If R0 stores scales per tensor, pass `scale=`; if per row and pow2,
pass `scale_exp=` to unlock exp±1 row moves (part of the v2 win — recommended).

## Per training step (replaces the v0 sweep)

    loss.backward()                             # at dequant point, as v0 already does
    E0 = float(loss.detach())
    for name, grad in quantized_grads.items():
        eng.update_drift(name, grad, level)     # level = anneal state (see below)
    moves = eng.propose(level) + eng.propose_scales(level)
    moves.sort(key=lambda m: m[-1])
    undo = metropolis_commit(eng, moves, eval_fn, E0, beta, gen)   # eval_fn: batch loss
                                                # at CURRENT codes (rebuild dequant inside)
    eng.consume(undo)
    heal_opt.step(); heal_opt.zero_grad()       # unchanged from v0

beta schedule: geometric 100 -> 2000 over the run (v2 values; first thing to sweep).

## Anneal mapping

R0's prefix anneal 4->3@700->2@900 maps to IntGrid `level` = bmax - b:
level 0 (b=4) -> 1 (b=3) -> 2 (b=2). Truncation at a release boundary is
`space.truncate(codes, new_level)` — but note the direction: R0 anneals DOWN in
bits (4->3->2), which is coarse-ward; the feldspar-flow arm anneals UP (release
bits). Both are supported: level is just the restriction on `nearest`. For R0's
schedule keep codes unrestricted early (level 0) and apply truncate+level at each
step-down, exactly as v0 does; D carries the truncation error forward automatically
(sigma-delta absorbs the projection residual — this is free and is the mechanism
that should shrink the 3->2 spike G-R3 flagged).

## Gates for the R1 rerun (pre-registered)

- G-R2': gap to FP twin <= 0.15 nats (unchanged bar, new engine). Context: v0
  failed at 0.469; the same engine class hit 0.120-0.124 on C0-micro.
- G-R3': 3->2 anneal spike recovery <= 50 steps (unchanged bar). Mechanism above
  predicts improvement; if it still fails, the spike is capacity, not method.
- Ablation arm at matched budget: v0 engine vs drift engine, same seeds — the
  attribution number for the R1 claim.
- Then R0b trellis settlement on the winner, per the two-stage plan of record.

## Validation status of this module (2026-08-06 sandbox)

- Unit: truncation idempotent-projection + on-grid nearest inversion + exact
  sigma-delta consumption, both spaces. PASS.
- E2E synthetic regression: IntGrid masterless lands 0.96x the oracle-quant floor
  (BELOW nearest-quantization of the fp solution — error feedback working).
  Lattice48 1.67x floor in the synthetic (regime: no heal, uniform scale init);
  Lattice validation of record is the harness matrix (2.2268 vs STE 2.2514).
- Not validated here: Modal env, R0's exact scale conventions, GPU dtype paths.
