# code/

- **`core/`** — the canonical feldspar core.
  - `feldspar_boolean.py` — the machine-verified Python reference for the
    exact 24-cell label algebra (GB1). Ground truth for everything else.
  - `feldspar.c` / `feldspar.h` / `feldspar_gen.h` — the exact C port; tables and
    golden vectors are emitted from the Python reference by `gen_c.py`.
    `bench.c verify` checks the C against the goldens (`cc -O2 bench.c
    feldspar.c -o /tmp/qbench -lm && /tmp/qbench verify`).
  - `feldspar_quant.py` — the `.fs` weight quantizer (codebook + scales).
  - `feldspar_arch.py` — model architecture descriptors (trivial, pythia-70m/
    160m, moe-swa-example, moe-swa-example) across two families (dense, moe_swa), a
    streaming fake weight source, and rule-based tensor roles.
  - `fs_model.py` — the whole-model `.fsm` codec: export/read any model
    (real checkpoint or fake weights) across the size × shape matrix.
  - sandbox model + training/eval harnesses (`train_tiny.py`, `qat_tiny.py`,
    `gpt_common.py`, `run_gb*.py`, …) — the 0.8M reference vehicle.
    Note: some legacy harnesses carry hardcoded `/path/to/home` paths from
    their original environment; the forward-focused entrypoints
    (`fs_model.py`, `feldspar_arch.py`, the C core) are portable.

- **`sliding-window/`** — mup-moe-swa (3B-MoE MoE) tooling.
  - `model.py` — a validated pure-torch forward (`mupmoe_swa`,
    reimplemented from spec; WikiText-2 word-ppl 15.98 vs the card's 16.13).
  - `convert.py` — the gold-pipeline Track P convert (prune-to-support +
    codebook, per-expert Hessian feedback). The optimized MoE exporter;
    to be folded into the general `core/fs_model.py` codec.
  - analysis: `router_stats.py`, `depth_stats.py`, `ablate.py`,
    `sinkprobe.py`, `sinkrefit.py`, `pmqk.py`, `effbpw.py`.

The C runtime that executes coded models lives in `runtime/`; it
shares `core/`'s exact C files via the Makefile's `QZCORE_CANON`.
