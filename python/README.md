# Twindragon v0.2 GPU PTQ & `lm-eval` Harness

GPU-accelerated PyTorch implementation of **Twindragon v0.2 `H-Twist`** (`H2`/`H3`/`H4-Twist` + RHT + Block-4 LDLQ) plus an authentic **OCP `MXFP4`** baseline, designed to quantize 7B–70B+ dense and MoE HuggingFace models in minutes and evaluate them on standard **WikiText-2** and **EleutherAI `lm-eval`** benchmarks.

## Setup

```bash
pip install -r python/requirements.txt
```

## 1. Cross-verify Python math & bit-packing against Rust

Runs without a GPU (NumPy-only, plus PyTorch GPU cross-check if `torch` is installed):

```bash
python3 python/test_cross_verify.py
```

## 2. Quantize & benchmark a HuggingFace LLM (WikiText-2 + `lm-eval`)

```bash
# Twindragon H4-Twist (4.38 bpw, A8 runtime activation quantization)
python3 python/quantize_hf.py \
  --model Qwen/Qwen3-8B \
  --method h4 \
  --act-qmax 127 \
  --cal-samples 128 \
  --eval-wikitext2 \
  --lm-eval-tasks mmlu,gsm8k,arc_challenge,hellaswag

# Twindragon H3-Twist (3.38 bpw)
python3 python/quantize_hf.py \
  --model Qwen/Qwen3-8B \
  --method h3 \
  --act-qmax 127 \
  --eval-wikitext2 \
  --lm-eval-tasks mmlu,gsm8k,arc_challenge,hellaswag

# Apples-to-apples OCP MXFP4 (4.25 bpw) & BF16 baselines
python3 python/quantize_hf.py --model Qwen/Qwen3-8B --method mxfp4 --eval-wikitext2 --lm-eval-tasks mmlu,gsm8k,arc_challenge,hellaswag
python3 python/quantize_hf.py --model Qwen/Qwen3-8B --method bf16  --eval-wikitext2 --lm-eval-tasks mmlu,gsm8k,arc_challenge,hellaswag
```

## 3. Export bit-packed Rust/CUDA/Metal weights or HF safetensors

```bash
python3 python/quantize_hf.py \
  --model Qwen/Qwen3-8B \
  --method h4 \
  --save-packed-dir ./out/qwen3-8b-h4-packed \
  --save-hf-dir ./out/qwen3-8b-h4-dequant
```

The packed output (`twindragon_htwist.safetensors`) uses the exact 32-row blocked `(nibs, twists, group_scales)` layout consumed directly by `crates/twindragon-kernels`, `cuda/twindragon_kernels.cu`, and `metal/twindragon_htwist.metal`.
