# GPU serving direction — the bit-exact CUDA line (Wry)

Charge: David, 2026-09-05 — "focus on making bit-exact GPU inference
as fast as possible." This picks the EXACT branch of the same-day
steer recorded against D-great-3 ("If we can be significantly faster
than the status quo somehow on GPU, I would take that win. Even
better if exact"): exactness is the mission here, not the concession.
Lossy GPU lowering variants (fp8/NVFP4 snap) stay Great's census
territory and are out of this line's scope unless David redirects.

Status of every number cited: as labeled in its source experiment;
nothing below is a new measurement.

## Where the line starts (measured inheritance)

- Kernel layer (snug 003, H100, 2026-08-21/22, kernel-microbench,
  synthetic 2048² coded matrix): dq-cuda-c16 0.110 ms/GEMV — ~2x fp32,
  1.2-1.4x bf16, ≈ fp8 parity at HALF fp8's DRAM traffic, bit-exact.
  c16 measured instruction-bound (~700-770 GB/s of id traffic against
  a 4x-below-bf16 traffic budget): the gap to the full traffic ratio
  is kernel shape (thread-per-row scalar loop), not physics.
- Dispatch: the per-call GEMV contract (host x up, kernel, acc down,
  implicit sync) measured at ~93% of decode wall-clock on a real 3B
  (fc_gemv.h group-API comment). fc_group/gemv_async exists and is
  engine-wired for q/k/v + gate/up only.
- Small-model engine sweep: CPU avx2 beats the GPU end-to-end at
  4-layer/512-hidden scale (dispatch tax) — the GPU case is large
  models, batching, or graph-style dispatch (snug 003 reading 3).
- CPU prefill precedent (ardent 006): layer-major lm_prefill over
  gemv_batch_rows = 12.3x end-to-end at 3B on AMX. The structure
  (batched weight GEMMs, per-token attention) is vehicle-independent;
  the batch entry point (fc_gemv.h gemv_batch_rows) is the contract a
  GPU prefill kernel implements.
- Lowering census (great, PR #69): every fcs rate class is
  fp8-E4M3 VALUE-exact; deep classes NVFP4-shaped. Caveat of record:
  value-exact products + fp32 accumulation is NOT bit-exact without
  realized-magnitude bounds (gate-1b census, unstarted). Integer MMA
  (int32 accumulate) is exact unconditionally — the robust bit-exact
  tensor-core lane.

## Levers, ranked by measured share

1. **Prefill on tensor cores** (compute-bound regime, where the GPU
   structurally wins): implement gemv_batch_rows for the CUDA kernels —
   first a tiled CUDA-core c16 batch kernel (weights table-decoded once
   per tile, reused across M tokens — the AMX reuse argument), then the
   IMMA int8-limb formulation (base-2^8 aligned limb planes, the
   AMX/vpmaddwd interface of record, int32 accumulate = exact;
   H100 IMMA peak is ~16x the CUDA-core int path). Feeds the proven
   lm_prefill layer-major pass.
2. **Decode dispatch tax**: extend grouped/async execution engine-wide,
   then device-resident activation chaining (one launch per layer →
   CUDA graph per token step). The ~93% share caps everything else
   until it falls.
3. **Decode GEMV bandwidth**: c16 kernel reshape — warp-per-row +
   vectorized id loads (the k_pk layout, which the profile bench showed
   saturating HBM) + dp2a-class int16 MACs. Target is the traffic
   ratio: ≥2x bf16 measured ms/GEMV at serving shapes. dq-cuda-pk rows
   (1.75-4 bits/weight resident) owed in the same sweeps — it may
   already dominate c16 on both traffic and layout.
4. **Full-GPU exact forward** (the headline, largest build): exact
   integer attention on device (limb-decomposed QK/AV, the exact
   core's integer softmax semantics per spec v4.11 align_once).
   Constraints of record: the fp-attention write gate covers .cu/.cuh
   (integer attention passes untouched; anything fp-near-attention
   needs David's word via Sleepy's registry); attention treatment
   named in every table title; seam with Snug's Rust profile core
   respected (I implement kernels behind the C ABI, not profile.rs).

## Claim discipline for the headline

**The baseline comparand of record for this line is REGULAR,
NON-BIT-EXACT inference at normal precisions — and the set always
lists bf16, fp8, AND NVFP4** (David, 2026-09-06, both steers):
stock serving on the same node + model, one row per precision, each
labeled per r3 — measured where the stack and silicon exist
(bf16 = transformers today; fp8 = a stock fp8 serving stack on H100,
vLLM-class, owed as a measured row), not-run with the stated reason
where they don't (NVFP4 tensor cores are Blackwell — on H100 that
row is not-run/no-hardware until a Blackwell node is reachable;
listing it anyway keeps the target visible). These rows are the
"unmodified reference" every table carries (the r14 baseline-row
rule). Our own CPU loops, per-token GPU paths, and dq-amx rows
remain as internal diagnostics, but every faster/slower-than claim
is stated against the stock-precision rows.
No win claimed from format arithmetic (D-great-3 discipline). Every
row carries (path, residency + width, attention treatment, threads)
per reporting rules 3/5.

## Sequencing (r19: cheapest probe on the biggest unknown first)

001 (running, job 1439710) gates the restored CUDA layer + re-banks
baseline rows on today's code. Then in order: batch-kernel prefill
(002 — biggest structural multiple, proven pattern), dispatch-tax
group/graph work (003), c16/pk decode tuning (004), IMMA tensor-core
lane (005), each gated on the standing bit-exactness suite before any
speed row is banked.
