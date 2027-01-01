#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
End-to-end HuggingFace LLM GPU Quantizer & Standard Benchmark Runner for Twindragon v0.2 H-Twist.

Supports any HuggingFace CausalLM (Qwen2/Qwen3, Llama-3, Mistral, OLMoE, Mixtral, DeepSeek):
  1. Collects exact per-layer input Hessians H = (1/N) X^T X from a calibration corpus
     (WikiText-2 train or custom text) via forward hooks — sharing Hessians across
     co-input projections (e.g. q/k/v and gate/up).
  2. Quantizes every Transformer linear layer on GPU into:
       - `h2`    : Twindragon H2-Twist (2.38 bpw, G128-FP16 + RHT-64 + Block-4 LDLQ)
       - `h3`    : Twindragon H3-Twist (3.38 bpw, G128-FP16 + RHT-64 + Block-4 LDLQ)
       - `h4`    : Twindragon H4-Twist (4.38 bpw, G128-FP16 + RHT-64 + Block-4 LDLQ)
       - `mxfp4` : OCP MXFP4 baseline (4.25 bpw, E2M1 + E8M0 per 32 weights)
       - `bf16`  : Exact unquantized BF16 reference
  3. Evaluates standard sliding-window WikiText-2 Perplexity (stride 512, seqlen 2048).
  4. Optionally exports a dequantized HuggingFace checkpoint (`--save-hf-dir`) or runs
     EleutherAI `lm-eval` (`--lm-eval-tasks mmlu,gsm8k,arc_challenge,hellaswag`) directly,
     and/or saves Rust/CUDA/Metal-compatible bit-packed `.safetensors` (`--save-packed-dir`).

Example:
  python3 python/quantize_hf.py \
    --model Qwen/Qwen3-8B \
    --method h4 \
    --act-qmax 127 \
    --cal-samples 128 \
    --eval-wikitext2 \
    --lm-eval-tasks mmlu,gsm8k,arc_challenge,hellaswag
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from twindragon_htwist import (
    HTwistEvalLinear,
    prepare_hessian_torch,
    quantize_htwist_torch,
    quantize_mxfp4_torch,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Twindragon v0.2 H-Twist GPU PTQ & Benchmark Runner")
    p.add_argument("--model", type=str, required=True, help="HF repo ID or local model directory")
    p.add_argument(
        "--method",
        type=str,
        default="h4",
        choices=["bf16", "h2", "h3", "h4", "mxfp4"],
        help="Quantization method",
    )
    p.add_argument("--group-size", type=int, default=128, help="H-Twist scale group size")
    p.add_argument("--rht-block-size", type=int, default=64, help="RHT block size (0 to disable)")
    p.add_argument("--rht-seed", type=int, default=0xF31D0003, help="Deterministic SplitMix64 seed")
    p.add_argument("--no-ldlq", action="store_true", help="Use fast Euclidean RTN instead of Block-4 LDLQ")
    p.add_argument("--hessian-damp", type=float, default=0.05, help="Relative diagonal damping")
    p.add_argument(
        "--act-qmax",
        type=int,
        default=127,
        help="Activation quantization max (127=A8, 31=A6 1-plane, 0=weight-only)",
    )
    p.add_argument("--cal-samples", type=int, default=128, help="Number of calibration sequences")
    p.add_argument("--cal-seqlen", type=int, default=2048, help="Calibration sequence length")
    p.add_argument("--cal-dataset", type=str, default="wikitext", help="wikitext or path to .txt file")
    p.add_argument("--eval-wikitext2", action="store_true", help="Run standard WikiText-2 test PPL")
    p.add_argument("--eval-seqlen", type=int, default=2048, help="WikiText-2 context window")
    p.add_argument("--eval-stride", type=int, default=512, help="WikiText-2 sliding stride")
    p.add_argument("--lm-eval-tasks", type=str, default="", help="Comma-separated lm-eval tasks")
    p.add_argument("--lm-eval-batch-size", type=str, default="auto", help="lm-eval batch size")
    p.add_argument("--save-hf-dir", type=str, default="", help="Save dequantized HF model dir")
    p.add_argument("--save-packed-dir", type=str, default="", help="Save bit-packed H-Twist safetensors")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--ptq-dtype",
        type=str,
        default="float32",
        choices=["float32", "float64"],
        help="LDL/search working precision on GPU",
    )
    return p.parse_args()


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the main decoder layer list for Llama/Qwen/Mistral/OLMoE/Mixtral/DeepSeek."""
    for attr_path in (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ):
        cur = model
        ok = True
        for a in attr_path:
            if hasattr(cur, a):
                cur = getattr(cur, a)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise RuntimeError("Could not locate Transformer decoder ModuleList on model")


def load_calibration_batches(
    tokenizer, cal_dataset: str, n_samples: int, seqlen: int
) -> List[torch.Tensor]:
    if os.path.isfile(cal_dataset):
        text = Path(cal_dataset).read_text(encoding="utf-8")
    else:
        from datasets import load_dataset

        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n\n".join(t for t in ds["text"] if t.strip())

    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    total_needed = n_samples * seqlen
    if ids.numel() < total_needed:
        n_samples = max(1, ids.numel() // seqlen)
    batches = [ids[i * seqlen : (i + 1) * seqlen].unsqueeze(0) for i in range(n_samples)]
    return batches


def find_quantizable_linears(layer: nn.Module) -> List[Tuple[str, nn.Linear]]:
    """Find all nn.Linear modules in a Transformer block whose in_features is divisible by 4."""
    out = []
    for name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear):
            # Skip tiny MoE router gates whose in_features/out_features are not standard projection shapes
            if name.endswith("gate") and mod.out_features <= 128 and "mlp" in name and "gate_proj" not in name:
                continue
            if mod.in_features % 4 == 0:
                out.append((name, mod))
    return out


def set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


@torch.no_grad()
def evaluate_wikitext2_ppl(
    model: nn.Module, tokenizer, device: str, seqlen: int = 2048, stride: int = 512
) -> float:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids[0]
    n_tokens = input_ids.numel()

    nll_sum = 0.0
    n_eval = 0
    prev_end = 0
    for begin in range(0, n_tokens, stride):
        end = min(begin + seqlen, n_tokens)
        trg_len = end - prev_end
        chunk = input_ids[begin:end].unsqueeze(0).to(device)
        labels = chunk.clone()
        labels[:, :-trg_len] = -100
        out = model(chunk, labels=labels)
        # HuggingFace causal LM loss averages over valid target tokens (excluding first shifted token)
        valid_tokens = trg_len - (1 if begin == 0 else 0)
        nll_sum += float(out.loss.item()) * valid_tokens
        n_eval += valid_tokens
        prev_end = end
        if end == n_tokens:
            break
    return math.exp(nll_sum / max(n_eval, 1))


@torch.no_grad()
def quantize_model_layerwise(
    model: nn.Module,
    cal_batches: List[torch.Tensor],
    args: argparse.Namespace,
) -> Dict[str, float]:
    """
    Stream calibration activations layer-by-layer on GPU, collect exact per-input Hessians,
    and quantize all Transformer linear layers in-place.
    """
    device = torch.device(args.device)
    ptq_dtype = torch.float64 if args.ptq_dtype == "float64" else torch.float32
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    k_bits_map = {"h2": 2, "h3": 3, "h4": 4}
    k_bits = k_bits_map.get(args.method, 4)
    act_qmax = args.act_qmax if args.act_qmax > 0 else None

    packed_tensors: Dict[str, torch.Tensor] = {}
    packed_meta: Dict[str, dict] = {}
    total_weights = 0
    total_bits = 0.0

    # Capture inputs entering layer 0 via a single Catcher hook
    captured_inputs: List[Tuple[tuple, dict]] = []
    use_ldlq = (args.method in ("h2", "h3", "h4")) and (not args.no_ldlq)

    if use_ldlq:
        class Catcher(nn.Module):
            def __init__(self, orig):
                super().__init__()
                self.orig = orig

            def forward(self, *a, **kw):
                captured_inputs.append((tuple(t.cpu() if torch.is_tensor(t) else t for t in a),
                                        {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in kw.items()}))
                raise ValueError("stop_after_embed")

        # Move embeddings/rotary to device temporarily for capture
        if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
            model.model.embed_tokens.to(device)
            if hasattr(model.model, "rotary_emb"):
                model.model.rotary_emb.to(device)
        orig_l0 = layers[0]
        layers[0] = Catcher(orig_l0)
        for batch in cal_batches:
            try:
                model(batch.to(device))
            except ValueError:
                pass
        layers[0] = orig_l0
        if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
            model.model.embed_tokens.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    t_all = time.time()
    for l_idx in range(n_layers):
        t0 = time.time()
        layer = layers[l_idx].to(device)
        linears = find_quantizable_linears(layer)

        # Collect per-linear input Hessians on GPU (grouping identical inputs by tensor data_ptr)
        hessians: Dict[str, torch.Tensor] = {}
        counts: Dict[str, int] = defaultdict(int)
        input_group_key: Dict[str, int] = {}

        if use_ldlq:
            handles = []

            def make_hook(mod_name: str, in_dim: int):
                def _hook(_mod, inp, _out):
                    x = inp[0].detach()
                    x2d = x.reshape(-1, in_dim).to(torch.float32)
                    n_tok = x2d.shape[0]
                    if n_tok == 0:
                        return
                    if mod_name not in hessians:
                        hessians[mod_name] = torch.zeros(
                            (in_dim, in_dim), device=device, dtype=torch.float32
                        )
                    hessians[mod_name].addmm_(x2d.T, x2d)
                    counts[mod_name] += n_tok
                    input_group_key[mod_name] = inp[0].data_ptr()

                return _hook

            for name, lin in linears:
                handles.append(lin.register_forward_hook(make_hook(name, lin.in_features)))

            next_inputs = []
            for a_cpu, kw_cpu in captured_inputs:
                a_dev = tuple(t.to(device) if torch.is_tensor(t) else t for t in a_cpu)
                kw_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in kw_cpu.items()}
                out = layer(*a_dev, **kw_dev)
                h_out = out[0] if isinstance(out, tuple) else out
                next_a = (h_out.detach().cpu(),) + a_cpu[1:]
                next_inputs.append((next_a, kw_cpu))

            for h in handles:
                h.remove()
            captured_inputs = next_inputs

        # Deduplicate prepared Hessians for co-input projections (e.g. Q/K/V, Gate/Up)
        prepared_cache: Dict[Tuple[int, int], dict] = {}

        for name, lin in linears:
            w = lin.weight.data
            rows, cols = w.shape
            total_weights += rows * cols

            if args.method == "mxfp4":
                w_q = quantize_mxfp4_torch(w, block_size=32)
                lin.weight.data.copy_(w_q)
                total_bits += rows * cols * 4.25
                continue

            # Ensure group_size divides cols
            gs = args.group_size
            while cols % gs != 0 and gs > 4:
                gs //= 2
            rht_bs = args.rht_block_size
            while rht_bs > 0 and cols % rht_bs != 0:
                rht_bs //= 2

            prep = None
            if use_ldlq and name in hessians and counts[name] > 0:
                cache_key = (input_group_key.get(name, id(lin)), cols)
                if cache_key not in prepared_cache:
                    h_mat = hessians[name] / float(counts[name])
                    prepared_cache[cache_key] = prepare_hessian_torch(
                        h_mat,
                        rht_block_size=rht_bs,
                        rht_seed=args.rht_seed,
                        damp_ratio=args.hessian_damp,
                        compute_dtype=ptq_dtype,
                    )
                prep = prepared_cache[cache_key]

            res = quantize_htwist_torch(
                w,
                k_bits=k_bits,
                group_size=gs,
                prepared_h=prep,
                rht_block_size=rht_bs,
                rht_seed=args.rht_seed,
                compute_dtype=ptq_dtype,
                return_packed=bool(args.save_packed_dir),
            )
            total_bits += rows * cols * res.bits_per_weight()

            w_dq = torch.from_numpy(res.w_dequant).to(device=w.device, dtype=w.dtype)
            if act_qmax is not None and not args.save_hf_dir:
                new_mod = HTwistEvalLinear(
                    w_dq,
                    lin.bias.data if lin.bias is not None else None,
                    group_size=gs,
                    rht_block_size=rht_bs,
                    rht_signs=res.rht_signs,
                    act_qmax=act_qmax,
                )
                set_submodule(layer, name, new_mod)
            else:
                lin.weight.data.copy_(w_dq)

            if args.save_packed_dir:
                nibs, twists_u32, sc_blk = res.pack_blocked()
                key_prefix = f"model.layers.{l_idx}.{name}"
                packed_tensors[f"{key_prefix}.nibs"] = torch.from_numpy(nibs)
                packed_tensors[f"{key_prefix}.twists"] = torch.from_numpy(twists_u32.view(np.int32))
                packed_tensors[f"{key_prefix}.group_scales"] = torch.from_numpy(sc_blk)
                if res.rht_signs is not None:
                    packed_tensors[f"{key_prefix}.rht_signs"] = torch.from_numpy(res.rht_signs)
                packed_meta[key_prefix] = {
                    "rows": rows,
                    "cols": cols,
                    "k_bits": k_bits,
                    "group_size": gs,
                    "rht_block_size": rht_bs,
                }

        hessians.clear()
        prepared_cache.clear()
        layers[l_idx] = layer.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if (l_idx + 1) % max(1, n_layers // 8) == 0 or l_idx == 0 or l_idx + 1 == n_layers:
            print(
                f"  Layer {l_idx + 1:>3}/{n_layers} quantized in {time.time() - t0:.2f}s "
                f"(elapsed {time.time() - t_all:.1f}s)",
                flush=True,
            )

    if args.save_packed_dir:
        from safetensors.torch import save_file

        out_dir = Path(args.save_packed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(packed_tensors, str(out_dir / "twindragon_htwist.safetensors"))
        (out_dir / "twindragon_manifest.json").write_text(
            json.dumps(
                {
                    "format": "twindragon-htwist-v0.2",
                    "method": args.method,
                    "body_bpw": total_bits / max(total_weights, 1),
                    "layers": packed_meta,
                },
                indent=2,
            )
        )
        print(f"Saved packed H-Twist tensors to {out_dir}")

    return {
        "body_weights": float(total_weights),
        "body_bpw": total_bits / max(total_weights, 1),
        "quant_secs": time.time() - t_all,
    }


def main() -> None:
    args = parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading model: {args.model} (method={args.method}, act_qmax={args.act_qmax})")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()

    summary: Dict[str, float] = {}
    if args.method != "bf16":
        cal_batches = []
        if args.method in ("h2", "h3", "h4") and not args.no_ldlq:
            print(f"Loading {args.cal_samples}x{args.cal_seqlen} calibration tokens from {args.cal_dataset}...")
            cal_batches = load_calibration_batches(
                tokenizer, args.cal_dataset, args.cal_samples, args.cal_seqlen
            )
        summary = quantize_model_layerwise(model, cal_batches, args)
        print(
            f"Quantization complete: {summary['body_weights']/1e9:.2f}B body weights | "
            f"{summary['body_bpw']:.3f} bpw | {summary['quant_secs']:.1f}s"
        )
    else:
        summary = {"body_bpw": 16.0, "quant_secs": 0.0}

    if args.save_hf_dir:
        out_dir = Path(args.save_hf_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)
        print(f"Saved dequantized HF checkpoint to {out_dir}")

    if args.eval_wikitext2 or args.lm_eval_tasks:
        model.to(args.device)

    if args.eval_wikitext2:
        t0 = time.time()
        ppl = evaluate_wikitext2_ppl(
            model, tokenizer, args.device, seqlen=args.eval_seqlen, stride=args.eval_stride
        )
        print(
            f"[RESULT] {args.model} | {args.method} (act_qmax={args.act_qmax}) | "
            f"bpw={summary['body_bpw']:.3f} | WikiText-2 PPL = {ppl:.4f} ({time.time()-t0:.1f}s)"
        )

    if args.lm_eval_tasks:
        import lm_eval
        from lm_eval.models.huggingface import HFLM

        tasks = [t.strip() for t in args.lm_eval_tasks.split(",") if t.strip()]
        lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.lm_eval_batch_size)
        results = lm_eval.simple_evaluate(model=lm_obj, tasks=tasks)
        print("\n=== lm-eval results ===")
        print(json.dumps(results["results"], indent=2))


if __name__ == "__main__":
    main()
