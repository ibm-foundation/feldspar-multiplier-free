# Feldspar Gosper arithmetic — code drop (2026-08-11)

- feldspar_ops_suite.py      comprehensive 20-test validation suite (exact Fraction arithmetic).
                             Run: python3 feldspar_ops_suite.py
- feldspar_gosper_tests.py   earlier 10-test suite (superseded by ops_suite; kept for history)
- gen_traces.py              machine-generated traces: binary cube walk, trit port, accumulate->emit, swish stream
- gen_blessed_traces.py      blessed-format traces: coded WxA twist table, CSD x codebook, QK block score
- gen_figures.py             figures: Gosper cube, certificate (staircase + balls), twindragon
                             (note: final cube/twindragon tweaks were applied via inline edits;
                              shipped fig_*.pdf are the versions embedded in the note)
- gosper-hurwitz-design-v0.3.tex + fig_*.pdf   design note source; compile: pdflatex x2

## Engine (2026-08-15): gosper_engine.py — implemented, with two negative findings

`gosper_engine.py` turns the validated algebra into running machinery,
all exact rational arithmetic; `feldspar_ops_suite.py` gains engine
tests G14/G13/G16/G15/G-SwiGLU (suite now 27 tests).

Implemented and passing:
- **G14** digit-serial base-β adder — carry chain in H/βH via residue
  decode; exact on 300/300 random sums; max carry norm 5. Also the
  stencil-add primitive (one string add per adjacency offset).
- **G16** composed quaternion two-port cube — bilinear-fractional
  state with quaternion numerator / real denominator (every product
  and average the SwiGLU + attention paths need); streams both ports
  digit by digit with an exact tail bound (unstarted ports bounded by
  their full range — never by zero); exact product emitted at
  collapse, 120/120. Overflow guard: refuses to emit a truncated value.
- **G15** streamed sqrt / rsqrt — comparisons-only bisection on
  squares (shift-add) with certified bounds, 200/200; composes with the
  LFT reciprocal.
- **SwiGLU chain end to end** — gate → locked 5-piece LFT sigmoid
  program (LEFT-piece knot ownership) → g·σ(g) → CSD recode (NAF) →
  trit-serial product with the coded up-value via 2⁻¹ = i·β⁻² →
  exact re-emission as a codebook string, 200/200; residual vs fp is
  the declared program's fit (worst abs 0.013 at a knot), not engine.

**Negative findings (recorded in the module header; they change G13):**
1. Tiles at depth m are sets sharing the LOWEST m digits (H/βH is
   read LSB-first). A ball inside one tile of the scaled value says
   nothing about a HIGH digit — witness |v|=42 whose top digit is ω₂ at
   position 18 (that term alone has norm 512; lower digits cancel it).
2. Base-β carries propagate upward without bound: a norm-1
   perturbation flips a digit at position ≥6 in ~38% of random cases.
   So no tail-bound threshold makes "digit p is final" a theorem, and
   **MSD-first emit-when-certain of individual β-digits is unsound in
   this numeral system.** The v0.4 G13 framing (fractal boundary;
   inscribed-disk / recursive / redundant-digit / view remedies) does
   not survive the carry structure; views (G17) address collars, not
   carries.

What the emitter therefore IS: an interval-state accumulator with a
**value certificate** (true value within `tail` of `acc` at every
step — the object the note's skip/truncation consumers actually use),
exact LSD-first digits at collapse, and optional *truncated* emission
(a certified-approximate representative with its ball — spec §6
served-distortion applied to arithmetic). G13 is resolved NEGATIVE for
per-digit emission and re-scoped to value-certificate streaming.

`g17_clearance.py` is the pre-registered clearance instrument (exact
containment probes on the β⁻¹⁶ fine lattice, IFS-uniform tile
sampling); its result is a measurement about twindragon boundaries
and no longer gates the emission path.
