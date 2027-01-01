# feldspar-silicon

All-open, no-tapeout silicon validation of a **select-add hardware implementation
of the Feldspar codec** — a multiplier-free ternary × u8 dot-product datapath.
Every number in this repo regenerates with free tools (Verilator, Icarus, Yosys/ABC,
OpenROAD via litex-hub, z3) on open PDKs (Sky130HD, ASAP7).

> **Status disclaimer:** all figures are synthesis-, simulation-, or
> placement-derived. **No silicon has been measured.**

![Feldspar select-add lane, ganged W=8 — datapath blueprint](figures/feldspar_lane_w8_blueprint.png)

## What this is

The Feldspar codec stores weights as ternary bit-planes (2.0 bits per weight
position, exactly, by format). The select-add lane computes an exact int32
QK-style GEMV against those planes with **zero multipliers**: per-plane
select (AND arrays) → popcount 3:2 trees → cross-slice combine → shift →
shared 32-bit accumulator. The claim under validation is that this fabric
beats an int8 MAC array on density, energy, and operand traffic — while
staying bit-exact.

The validation is staged and pre-registered — see the plan document
[docs/feldspar_silicon_open_validation_v0.5.pdf](docs/feldspar_silicon_open_validation_v0.5.pdf),
which keeps the pre-registered text intact with dated status annotations per
claim and stage — with each claim graded by the strongest evidence regime
reached so far.

## Numbers of record

| Axis | Result | Grade / regime |
|---|---|---|
| **Exactness** | 36/36 bit-exact vs `qk_gemv_ref` | RTL, Sky130-mapped gates, and SDF-annotated timing |
| **Overflow-freedom** | Proven for all inputs, 512× headroom at K = 4096 | Formal (yosys-smtbmc + z3, k-induction) |
| **Density** | 4.56× / 4.34× vs int8 gang at W=8 (Sky130 / ASAP7, node-portable ±3%); 19× vs fp16-lite; 10.1 µm²/MAC-eq·cycle at 7nm-class | Synthesis (Yosys + ABC) |
| **Frequency** | 2.14 GHz pipelined floor (ASAP7); 2.5–3.2× gain from the 3-stage pipe | Synthesis timing |
| **Energy** | 3.15× vs int8 at matched pipelining; 1.40 pJ/MAC (Sky130, 1.8 V, TT) | SDF-annotated gate sim + liberty energy calculator |
| **Operand traffic** | 2.0 bits/weight moved — 4× less than int8, 8× less than fp16 | Exact by format, measured at the interface |
| **Fabric utilization** | GEMV decode at 98.5–99.9% of the bandwidth roofline; GEMM prefill 93.6% at 64-token tiles, >99% at 512 | RTL-validated closed-form model (max error 1.52%) |

Compound story vs int8 MAC, all measured in-flow: **~4.5× density ×
~3.1× energy × 4× operand traffic, bit-exact, node-portable, at a
2.14 GHz synthesis floor.**

Full session-by-session numbers, grades, and regime annotations:
[docs/RESULTS_2026-07-31.md](docs/RESULTS_2026-07-31.md) (9 dated sessions).

## Laid out in silicon (placement-derived)

Single lane (`qa_lane`, 889 cells, 61% util, 122×122 µm on Sky130HD — every
rectangle a real standard cell at true placed coordinates):

![Placed die shot of one select-add lane](figures/feldspar_lane_die_shot.png)

Four-lane cluster (`qa_cluster`, 4 × `qa_lane_pipe`, 5,040 cells, 32
MAC-eq/cycle exact — colors show how OpenROAD freely interleaved the lanes):

![Placed die shot of the 4-lane cluster](figures/feldspar_cluster_die_shot.png)

At 7nm-class density (measured ~47× Sky130→ASAP7 scaling), a 20-eff-TOPS
fabric of these tiles projects to **≤0.4 mm²** — simulated, not taped out.

## Project status (high level)

| Stage / claim | Status |
|---|---|
| C1 — exactness | **Closed** at lane scope: 36/36 at RTL, mapped gates, and under SDF delays; upgraded by formal proof (Stage 7) |
| C2 — density | Measured and re-priced per the pre-registered <3× rule: honest number is ~4.4–4.6× vs int8 at W=8, cross-node stable |
| Energy | **Decided** after a 5-grade method ladder: the naive "multiplier-free ⇒ big energy win" was re-priced (flat lane only 1.67×); pipelining contained the XOR glitch amplification and recovered **3.15×** at SDF grade |
| Timing | Pipelined lane measured at 2.14 GHz ASAP7 synthesis floor; placed (not routed) Sky130 timing ~115–129 MHz |
| Stage 5 — array/fabric model | Closed-form scheduler model validated against 9 RTL sweep points (<1.6% error); C3 efficiency factors calibrated |
| Stage 7 — formal | Overflow-freedom machine-checked by k-induction for all inputs, K ≤ 4096 envelope |
| Open arms | Detailed routing + CTS (blocked by litex-hub OpenROAD build bugs, not design issues); routed parasitics for energy; clock-tree energy; ASAP7 SEQ-cell area check; widened-acc variant proof for K > 4096; SRAM bank-conflict / NoC modeling at partner scale |

Notable honest re-pricings along the way (all pre-registered rules applied):
the 5–15× density estimate → measured ~3–5×; the energy hypothesis re-priced
at unit-delay grade, then recovered via the pipelined lane — one change that
moved three axes at once (fmax, glitch energy, and the FPGA port).

## Repo layout

- [rtl/](rtl/) — datapath RTL: `qa_lane.v` (flat lane), `qa_lane_pipe.v`
  (3-stage pipelined lane, the block of record), `qa_cluster.v` (4-lane
  cluster), `qa_lane_pipe_f.v` (formal copy), int8 baselines (`mac8_pe.v`,
  `mac8_gang.v`, `mac8_gang_pipe.v`), `fp16lite_mac.v` baseline
- [tb/](tb/) — exactness, power, glitch, and SDF testbenches plus golden
  vectors (`lane_vec.hex`, `gang_vec.hex`, `yref.hex`)
- [flow/](flow/) — synthesis (`synth.sh`), OpenROAD placement/P&R tcl,
  activity and power scripts, sweep driver
- [results/](results/) — results of record: placed DEFs, SDF files, timing
  reports, energy JSONs, the validated Stage-5 fabric model
- [docs/](docs/) — results log and the full document set (see below)
- `mapped_*.v`, `cells_sky130_stubs*.v`, `cell_areas.json` — Sky130-mapped
  netlists and liberty-derived cell models used by the gate-level flows
- [figures/](figures/) — datapath blueprint and placed die shots

## Reproduction

Tools install in minutes:

```bash
# apt: yosys iverilog verilator   |   pip: z3-solver
# micromamba + litex-hub conda channel: openroad
# ORFS sparse checkout: sky130hd / asap7 liberty+LEF
make verify   # exactness testbenches
make synth    # yosys+ABC synthesis of lane + int8 baseline
```

Then: testbenches under `tb/` (exactness at RTL / gate / SDF grades),
`flow/` scripts (synthesis, placement, activity, power), and
`rtl/qa_lane_pipe_f.v` + yosys-smtbmc for the formal proof.

## Documents

All in [docs/](docs/), PDF + LaTeX source:

- [feldspar_silicon_open_validation_v0.5.pdf](docs/feldspar_silicon_open_validation_v0.5.pdf)
  — the pre-registered validation plan, text intact, with dated status
  annotations per claim and stage, figures inline
- [RESULTS_2026-07-31.md](docs/RESULTS_2026-07-31.md) — the dated session
  log (9 sessions) with every number, grade, and regime annotation
- [kv_contract_v0.1.pdf](docs/kv_contract_v0.1.pdf) — the KV-cache ABI and
  engine ladder
- [prefill_read_only_fold_v0.2.pdf](docs/prefill_read_only_fold_v0.2.pdf),
  [memory_saturation_segmentation_v0.2.pdf](docs/memory_saturation_segmentation_v0.2.pdf)
  — the fold rungs
- [cpu_inference_composed_v0.1.pdf](docs/cpu_inference_composed_v0.1.pdf)
  — the constraint-ledger synthesis note
