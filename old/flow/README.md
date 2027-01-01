# feldspar-flow

Masterless in-codebook discrete descent — training lattice-quantized models with
no fp masters. Sigma-delta drift proposals + exact-eval Metropolis + continuous
heal set. See CLAUDE.md for conventions, numbers of record, and the work queue;
docs/LAB_NOTEBOOK.md for the full experimental record.

Quickstart:
    ./fetch_data.sh
    python test_codec.py && python test_drift_engine.py
    python main.py control p0_flat --steps 60 --out results/smoke.json   # C0-micro smoke
    python runners/aif_runner.py --local        # flow-harness arms, in-process
