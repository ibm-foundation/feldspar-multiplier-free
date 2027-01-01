# Twindragon Data Guide

All verified hardware benchmarks and real-engine (`rt_v1`) accuracy evaluations are stored as JSON in two directories, committed directly to `origin/main`:

- **`hardware-sweep/results/`** — AWS server CPU (10 instances) and Apple Silicon (`mac-m4max.metal`) throughput sweeps.
- **`docs/`** — NVIDIA CUDA GPU sweeps (L4, L40S, A100, H100, H200), batched serving (`S1`), exact Gaussian rate–distortion benchmarks (`gaussian_rd_exact.json`), and real-engine quality/accuracy (`rt_v1` & `rt_v2`) evaluations. (`scenarios_s2_cascade.json` is retained for reference but no longer drives any figure in the three-part paper series.)

Large quantized model weights (`.fspr` / `.gguf`) are cached in S3 (`s3://feldspar-hw-sweep-*`) and pulled on demand by ephemeral workers; they are not committed to Git.

---

## 1. Apple Silicon & AWS Server CPU Sweeps (`hardware-sweep/results/`)

### Apple Silicon (`hardware-sweep/results/apple/`)
| File | Contents |
| :--- | :--- |
| `mac-m4max.metal.json` | Complete AWS `mac-m4max.metal` (M4 Max 40-core Metal 3 GPU, 128 GiB unified RAM, `546 GB/s`) sweep across `Qwen3-0.6B`, `OLMoE-1B-7B`, `Qwen3-30B-A3B` (all 7 rates, FlashAttention-2 KV `f16`/`i8`/`q4` up to `8k`, native Metal batched serving `b=4..32`, and 2-level `simdgroup_matrix` Cascade Attention `P=4k..16k`), and `Qwen3-235B-A22B` (5 rates, `NR=4` MoE Down `32.6` tg / `29.5` tg@2k, KV `i8`/`q4`, native Metal batched `b=4..16`, 2-level Cascade `P=4k..8k`, and `Q4_K_M` OOM cliff). Includes Twindragon Metal + 12T CPU AMX, `llama.cpp` Metal/CPU (`-ngl 99 -fa 1`), and Apple `mlx-lm` 4-bit/3-bit baselines. Drives **Figure 1e**, **Figure 8b**, and **Table 6**. |

### AWS Server CPUs (`hardware-sweep/results/cpu/`)
Each file records `cpu_info`, microkernel throughput (`microkernels`), CPU backward-pass training (`train_cpu`), and full-model `pp128`/`tg64` throughput vs. `llama.cpp` (`Q4_K_M`, `IQ4_XS`, `Q3_K_M`). Drives **Figure 1f**, **Figure 8c**, and **Table 6**.

| File | Hardware | Scope |
| :--- | :--- | :--- |
| `c8i.4xlarge.json` | Intel Xeon 6975P-C Granite Rapids (16 vCPU, AMX-INT8) | `0.6B`, `OLMoE-1B-7B`, `Qwen3-30B-A3B` |
| `c8g.4xlarge.json` | AWS Graviton4 Neoverse-V2 (16 vCPU, Armv9 `sdot`) | `0.6B`, `OLMoE-1B-7B`, `Qwen3-30B-A3B` |
| `c8a.4xlarge.json` | AMD EPYC Turin Zen 5 (16 vCPU, AVX-512 VNNI) | `0.6B`, `OLMoE-1B-7B`, `Qwen3-30B-A3B` |
| `c7i.4xlarge.json` | Intel Sapphire Rapids (16 vCPU, AMX-INT8) | `0.6B`, `OLMoE-1B-7B`, `Qwen3-30B-A3B` |
| `c7g.4xlarge.json` | AWS Graviton3 (16 vCPU, Armv8.4 `sdot`) | `0.6B`, `OLMoE-1B-7B`, `Qwen3-30B-A3B` |
| `c7a.4xlarge.json` | AMD EPYC Genoa Zen 4 (16 vCPU, AVX-512 VNNI) | `0.6B`, `OLMoE-1B-7B`, `Qwen3-30B-A3B` |
| `r8g.4xlarge.json` | AWS Graviton4 128 GiB (16 ARM cores, zero GPUs) | `Qwen3-235B-A22B` (`moe-h3`, `moe-h34` vs. `Q3_K_M`; `Q4_K_M` OOM) |
| `r8a.24xlarge.json` | AMD EPYC Turin Zen 5 768 GiB (96 vCPU) | Unconstrained-RAM `0.6B`, `OLMoE`, `30B`, `235B` |
| `r8g.24xlarge.json` | AWS Graviton4 768 GiB (96 vCPU) | Unconstrained-RAM `0.6B`, `OLMoE`, `30B`, `235B` |
| `r8i.24xlarge.json` | Intel Granite Rapids 768 GiB (96 vCPU) | Unconstrained-RAM `0.6B`, `OLMoE`, `30B`, `235B` |

---

## 2. NVIDIA CUDA GPU, Batched Serving & Cascade Attention (`docs/`)

| File | Contents |
| :--- | :--- |
| `cuda_full_bench.json` | Single-stream CUDA throughput (`pp128`, `tg64`) across `L4` (24G), `L40S` (48G), `A100-80GB`, and `H100` (80G) for `OLMoE-1B-7B` and `Qwen3-30B-A3B` vs. `llama.cpp` CUDA. Drives **Figure 1d**, **Figure 8a (Rows 1–2)**, and **Table 6**. |
| `h200_235b_bench.json` | `Qwen3-235B-A22B` full 5-rate ladder (`Td-24`, `Td-600`, `Td-h2`, `Td-h23`, `Td-h3` + `h1`/`h12`) on `1× H200-141GB` (`pp128`, `pp512`, `pp2048`, `tg64`) vs. `llama.cpp` (`IQ1_M`, `IQ2_XS`, `Q2_K`, `Q3_K_M`), plus pre-optimization baseline profiles. Drives **Figure 8a (Row 3)** and **Table 6**. |
| `h100_mxfp4_bench.json` | H100 head-to-head throughput comparison of Twindragon CUDA vs. `llama.cpp` and `vLLM` (including OCP MXFP4). |
| `vllm_gpu_sweep.json` | `vLLM` reference baselines (`BF16`, `FP8`, `AWQ-W4A16`, `MXFP4`) and OOM boundaries across `L4`, `L40S`, `A100-80GB`, `H100`, and `H200`. |
| `scenarios_s1_gpu.json` | **Scenario S1**: Single-stream (`pp128`, `pp2048`, `tg64`) and multi-request batched serving (`B=1, 8, 16, 32`, `same` & `diverse` routing) across `L4`, `L40S`, `A100-80GB`, `H100`, and `H200`. Drives **Part 1 Figure 7** and **Part 1 Table 4**. |
| `scenarios_s2_cascade.json` | **Scenario S2 (archived reference, not in paper figures)**: 2-level Tensor Core Cascade Attention (`P=4k, 8k, 16k` shared prefix) vs. `vLLM` Automatic Prefix Caching. |
| `gaussian_rd_exact.json` | Exact $N=4\times 10^5$ isotropic Gaussian 4-vector rate–distortion benchmark (scalar odd-int, ternary, $D_4^*$ box & balls, H-Twist $K=1..5$, Twindragon-24, Twindragon-600). Drives **Part 1 Figure 3** and **Part 2 Figures 2c & 3**. |
| `qwen3_30b_rt_v2.json`, `qwen3_235b_rt_v2.json` | End-to-end six-task runtime evaluations (`HumanEval+`, `MBPP+`, `MATH-500`, `GPQA-Diamond`, `SimpleQA`, `RULER 4K–16K`) across Twindragon and competitor checkpoints. Drives **Part 1 Figures 1 & 5**, **Part 1 Table 2**, **Part 2 Figure 1**, and **Part 2 Table 2**. |
| `cuda_kernel_sweep.json` | Isolated CUDA microkernel sweep across block sizes, tile shapes, and bitrates. |

---

## 3. Real-Engine Accuracy & Rate-Ladder Evaluations (`docs/`)

All `*_rt_v1.json` files were evaluated end-to-end through the real `rt_v1` inference engine (exact quantized weights + integer dot products, no fake-quantization) on `HumanEval` (`n=164`), `GSM8K` (`n=128`), `MMLU-Pro` (`n=300`), and 4-domain/WikiText-2 perplexity + KL divergence.

### Flagship Summary & Hero Files
| File | Contents |
| :--- | :--- |
| `hero_pareto_data.json` | Aggregated rate-vs-quality Pareto points used by interactive plots and hero figures. |
| `qwen330ba3b_real_runtime_eval_rt_v1_final_all.json` | Final `Qwen3-30B-A3B` `rt_v1` reference table (BF16, `moe-h34` E2E KL, paired KL/task metrics). Drives **Figure 1a–c**. |
| `qwen3_30b_full_ladder_rt_v1.json` | Saturated `Qwen3-30B-A3B` rate ladder (`Td-600`, `Td-h2`, `Td-h23`, `Td-h3`) with `uniform-8p` E2E KL. Drives **Figure 1a–c**. |
| `qwen3_30b_saturation_probe_rt_v1.json` | Saturated `Td-24` (`moe-f24-sat-unif8p-lr4e4-960`) and saturation-curve probes on `Qwen3-30B-A3B`. Drives **Figure 1a–c**. |
| `qwen3_30b_competitors_rt_v1.json` | `Qwen3-30B-A3B` comparands (`llama.cpp` `Q4_K_M`/`Q3_K_M`/`Q2_K`/`IQ2_XXS`, `Unsloth UD-*`, `OCP MXFP4_MOE`) on the exact same `rt_v1` suite. Drives **Figure 1a–c**. |
| `qwen3_235b_bf16_rt_v1.json` | `Qwen3-235B-A22B-Instruct-2507` BF16 reference (`overall_ppl = 2.997`, `HumanEval`, `GSM8K`, `MMLU-Pro`). |
| `qwen3_235b_full_ladder_v2_rt_v1.json` | Saturated `Qwen3-235B-A22B` v2 NGD + `uniform-8p` E2E KL ladder (`Td-24`, `Td-600`, `Td-h2`, `Td-h23`). Drives **Figure 8a/8b (235B quality axis)**. |
| `qwen3_235b_all_e2e_rt_v1.json` | Full `Qwen3-235B-A22B` E2E KL evaluation including `Td-h3` (`moe-h3-mixed-bw-e2e-kl-a7`). |
| `qwen3_235b_competitors_rt_v1.json` | `Qwen3-235B-A22B` comparands (`bartowski IQ1_M`, `IQ2_XS`, `Q2_K`, `Q3_K_M`, `Unsloth UD-Q2_K_XL`) on the same `rt_v1` suite. |
| `dense_llama_wt2_eval.json` | Dense 7B/8B (`Llama-2-7B`, `Meta-Llama-3-8B`, `Meta-Llama-3.1-8B-Instruct` zero-calib + `imatrix`) full-length WikiText-2 PPL (`ctx=4096`, plus `ctx=2048` on Llama-2-7B) and AWS `mac-m4max.metal` single-stream + batched (`b=8,16`) Metal throughput vs. BF16 (`mlx-lm`) and `llama.cpp` (`Q4_K_M`, `Q3_K_M`, `Q2_K`). |
| `shared_prompt_and_30b_wt2.json` | Shared natural-text prompt harness (identical WikiText-2 `pp128`/`pp512`/`pp2048` + `tg64` across Twindragon Metal, `llama.cpp` Metal, and Apple `mlx-lm 4bit` on real weights for `Qwen3-0.6B`, `OLMoE-1B-7B`, and saturated `Qwen3-30B-A3B`) + full-length ~298k-token WikiText-2 PPL (`ctx=2048` non-overlap & strided) on all 6 saturated E2E-KL `Qwen3-30B-A3B` checkpoints (`Td-24`..`Td-h34`) vs. `llama.cpp` (`Q4_K_M`, `IQ4_XS`, `Q3_K_M`) and `mlx-lm 4bit`. |
| `dense_llama70b_m4max.json` | Live 128 GiB AWS `mac-m4max.metal` suite on all 5 saturated E2E-KL `Llama-3.3-70B-Instruct` checkpoints (`Td-24` `16.6 GiB` through `Td-h3` `30.9 GiB`): Metal single-stream (`pp128`/`pp512`/`pp2048`, `tg`), KV `i8`/`q4`, native batched serving (`b=8,16,32`, up to `63.3 tok/s`), and `ctx=2048` WikiText-2 PPL vs. `llama.cpp` (`Q4_K_M`, `Q3_K_M`, `Q2_K`) and Apple `mlx-lm 4bit`. |
| `qwen3_30b_large_n_paired_eval.json` | Large-N paired per-item evaluation on saturated E2E-KL `Qwen3-30B-A3B` checkpoints via real Metal engine: `MMLU-Pro` (`n=2,000`, all 6 rates `Td-24`..`Td-h34`) and full `GSM8K` (`n=1,319`, `Td-h3`, `Td-h2`, `Td-24`) with per-item pass/fail bitvectors, Wilson 95% CIs, and exact two-sided McNemar p-values. |

### Intermediate Ablations & Calibration Sweeps (`docs/`)
| Pattern / File | Contents |
| :--- | :--- |
| `cal_ablation_results.json`, `qwen30b_*_results.json` | PTQ calibration ablations (`zero-calib`, `imatrix-ldlq`, `full-ldlq`, `gauge-ldlq`, blockwise `a7`, mixed-rate) on `OLMoE-1B-7B` and `Qwen3-30B-A3B` (drives **Table 5**). |
| `qwen3_30b_{best_recipe_sweep,best_recipe_v2_f24,olmoe_onpolicy_sweep,polytope_real_runtime_eval,simplex_early}_rt_v1.json` | Part 2/3 recipe development sweeps on `Qwen3-30B-A3B` (polytope codebooks, on-policy vs. uniform-8p KL, simplex/gauge descent ablations). |
| `qwen3_235b_{mixed_bw_e2e_kl_a7_summary,polytope_blockwise_rt_v1,polytope_quant_results,polytope_real_runtime_eval_rt_v1,quant_results,real_runtime_eval_rt_v1,v2_ngd_bw_rt_v1,v2_ngd_unif8p_summary}.json` | Stage-by-stage `Qwen3-235B-A22B` quantization summaries, blockwise checkpoints, and pre-saturation / v2 NGD intermediate evaluations. |
| `qwen330ba3b_real_runtime_eval_rt_v1.json` | Earlier `Qwen3-30B-A3B` real-runtime subset superseded by `*_final_all.json`. |

---

## 4. Profile names in recorded results

The JSON files keep the profile names that were in use when they were recorded. The engines accept both.

| Recorded name | Current name |
| :--- | :--- |
| `Td-C0-O15` | `Td-d0` |
| `Td-C1g-O15` to `Td-C4g-O15` | `Td-e1` to `Td-e4` |
| `moe-c2g-o15`, `moe-c3g-o15` | `moe-e2`, `moe-e3` |
| `moe-c2g`, `moe-c3g` in `part3_coded_benchmarks.json` | `moe-e2`, `moe-e3` |
| `Td-C1g` to `Td-C3g` | `Td-e1w` to `Td-e3w` |
| `Td-C4g-I8`, `Td-C4g` | `Td-e4w`, `Td-e4w-full` |
| `Td-C0` to `Td-C3` | `Td-d0w` to `Td-d3w` |
| `Td-C4-I8`, `Td-C4` | `Td-d4w`, `Td-d4w-full` |
| `Td-C0-` | `Td-d0w-fixed` |
| `Oct1.5`, `Oct2` | the 120-head set (D/E-Twist), the 192-head wide set |
