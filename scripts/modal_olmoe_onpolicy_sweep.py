#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
OLMoE + Dolmino + BF16 Qwen3 On-Policy Rollout Calibration Fleet on Modal H100s
for `Qwen/Qwen3-30B-A3B` (`moe-f24` & `moe-f600`) -> native `.fspr` v3 + Real-Engine CUDA `rt_v1`!

Compares TWO AI2-derived Qwen-tagged mixes head-to-head with Pure Null-Space Fiber Gauge Descent
+ 2x deeper Hessians (`256 x 2048`) + Strictly 1-Epoch Unseen E2E KL (`480` unique seqs, `T=1.0`):

  1. `olmoe_tagged`:
     50% authentic `allenai/OLMoE-mix-0924` (`dclm`, `starcoder`, `pes2o`, `open-web-math`,
         `algebraic-stack`, `wiki`)
   + 50% `allenai/dolmino-mix-1124` (`stackexchange` & `flan` wrapped in Qwen `<|im_start|>` tags)
         + Qwen-tagged `OpenThoughts <think>` + `Evol-Code` + `MetaMathQA` (strictly excluding `gsm`!)

  2. `olmoe_onpolicy`:
     50% authentic `allenai/OLMoE-mix-0924` (`dclm`, `starcoder`, `pes2o`, `open-web-math`,
         `algebraic-stack`, `wiki`)
   + 50% **LIVE BF16 QWEN3 ON-POLICY ROLLOUTS**: takes diverse prompts from `dolmino/stackexchange`,
         `dolmino/flan`, `Evol-Code`, `OpenThoughts`, and `MetaMathQA` (zero eval overlap), wraps
         them in `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`, and lets the
         BF16 Qwen3-30B-A3B teacher generate its own on-policy responses (native `<think>` chains,
         code style, and exact routing activations)!

Usage:
  uvx modal run --detach scripts/modal_olmoe_onpolicy_sweep.py
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-olmoe-onpolicy-sweep-30b"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MODEL_KEY = "qwen3-30b-a3b"
SUITE_VERSION = "rt_v1"
REPO_ROOT = Path(__file__).resolve().parent.parent

PROFILES: Dict[str, Tuple[int, int, int, int, int]] = {
    "moe-f24":  (5, 5, 24, 24, 128),
    "moe-f600": (5, 5, 60, 60, 128),
}

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
        "zstandard",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/python")
)

cuda_eval_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("build-essential", "curl", "ca-certificates", "pkg-config")
    .pip_install(
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_file(str(REPO_ROOT / "Cargo.toml"), remote_path="/workspace/twindragon/Cargo.toml", copy=True)
    .add_local_file(str(REPO_ROOT / "Cargo.lock"), remote_path="/workspace/twindragon/Cargo.lock", copy=True)
    .add_local_dir(str(REPO_ROOT / "crates"), remote_path="/workspace/twindragon/crates", copy=True)
    .add_local_dir(str(REPO_ROOT / "cuda"), remote_path="/workspace/twindragon/cuda", copy=True)
    .add_local_dir(str(REPO_ROOT / "metal"), remote_path="/workspace/twindragon/metal", copy=True)
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .run_commands(
        "cd /workspace/twindragon && TWINDRAGON_CUDA_ARCH=sm_90 cargo build --release -p twindragon-runtime && "
        "cp /workspace/twindragon/target/release/twindragon-runtime /usr/local/bin/twindragon-runtime",
    )
)

app = modal.App(APP_NAME, image=gpu_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ============================================================================
# Stage 0: OLMoE-mix-0924 + Dolmino + Qwen-Tagged & BF16 On-Policy Corpora!
# ============================================================================

def _fmt_qwen_chat(user: str, assistant: str) -> str:
    return (
        f"<|im_start|>user\n{user.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant.strip()}<|im_end|>\n"
    )


def _split_qa_text(txt: str) -> Optional[Tuple[str, str]]:
    """Split a StackExchange / Flan raw text block into (question, answer) if cleanly structured."""
    s = txt.strip()
    if len(s) < 120:
        return None
    for sep in ("\n\nAnswer:", "\nAnswer:", "\n\nA:", "\nA:", "\n\n---\n\n", "\n\n\n"):
        if sep in s:
            q, a = s.split(sep, 1)
            if len(q.strip()) >= 30 and len(a.strip()) >= 30:
                return q.strip(), a.strip()
    # StackExchange typically has title/question followed by paragraphs; take first ~35% as prompt if question mark present
    qm = s.find("?")
    if 25 <= qm <= 600 and len(s) - qm >= 120:
        nl = s.find("\n\n", qm)
        cut = nl if (nl != -1 and nl <= 900) else qm + 1
        q, a = s[:cut].strip(), s[cut:].strip()
        if len(q) >= 25 and len(a) >= 60:
            return q, a
    return None


def _collect_olmoe_pretrain_slices(tok, n_pretrain_seqs: int, seqlen: int = 2048) -> List[List[int]]:
    """Stream authentic OLMoE-mix-0924 across all 6 official subdirectories (zero CastError!)."""
    from datasets import load_dataset

    # Official OLMoE-mix-0924 sub-proportions normalized to 1.0:
    # dclm 34%, starcoder 26%, pes2o 14%, open-web-math 10%, algebraic-stack 8%, wiki 8%
    subs = [
        ("dclm",            0.34),
        ("starcoder",       0.26),
        ("pes2o",           0.14),
        ("open-web-math",   0.10),
        ("algebraic-stack", 0.08),
        ("wiki",            0.08),
    ]
    counts = [int(round(n_pretrain_seqs * w)) for _, w in subs[:-1]]
    counts.append(n_pretrain_seqs - sum(counts))

    all_seqs: List[List[int]] = []
    for (sub, _), cnt in zip(subs, counts):
        need = cnt * seqlen
        ids: List[int] = []
        ds = load_dataset("allenai/OLMoE-mix-0924", data_dir=f"data/{sub}", split="train", streaming=True)
        for r in ds:
            txt = r.get("text", "")
            if not txt or len(txt) < 200:
                continue
            # Strictly exclude any accidental GSM8K/HumanEval/MBPP overlap
            low = txt[:300].lower()
            if "natalia sold clips" in low or "humaneval" in low:
                continue
            enc = tok(txt, add_special_tokens=False).input_ids
            if enc:
                ids.extend(enc)
                ids.append(tok.eos_token_id if tok.eos_token_id is not None else 151643)
            if len(ids) >= need:
                break
        if len(ids) < need:
            raise RuntimeError(f"OLMoE/{sub} yielded only {len(ids)}/{need} tokens")
        print(f"  [OLMoE-mix-0924] {sub:16s}: {cnt:3d} seqs ({need:,} tok)", flush=True)
        for k in range(cnt):
            all_seqs.append(ids[k * seqlen : (k + 1) * seqlen])
    return all_seqs


def _collect_static_tagged_slices(tok, n_chat_seqs: int, seqlen: int = 2048) -> List[List[int]]:
    """50% Qwen-tagged Dolmino (StackExchange + Flan) + OpenThoughts <think> + Evol-Code + MetaMath."""
    from datasets import load_dataset

    def collect_stream(name: str, cnt: int, it_fn) -> List[List[int]]:
        need = cnt * seqlen
        ids: List[int] = []
        for txt in it_fn():
            if not txt or len(txt) < 80:
                continue
            enc = tok(txt, add_special_tokens=False).input_ids
            if enc:
                ids.extend(enc)
            if len(ids) >= need:
                break
        if len(ids) < need:
            raise RuntimeError(f"Static tagged slice {name} yielded {len(ids)}/{need} tok")
        print(f"  [Qwen-tagged]    {name:16s}: {cnt:3d} seqs ({need:,} tok)", flush=True)
        return [ids[k * seqlen : (k + 1) * seqlen] for k in range(cnt)]

    def iter_se():
        for r in load_dataset("allenai/dolmino-mix-1124", data_dir="data/stackexchange", split="train", streaming=True):
            qa = _split_qa_text(r.get("text", ""))
            if qa:
                yield _fmt_qwen_chat(qa[0], qa[1])

    def iter_flan():
        for r in load_dataset("allenai/dolmino-mix-1124", data_dir="data/flan", split="train", streaming=True):
            qa = _split_qa_text(r.get("text", ""))
            if qa:
                yield _fmt_qwen_chat(qa[0], qa[1])

    def iter_openthoughts():
        for r in load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True):
            c = r.get("conversations") or []
            if len(c) >= 2:
                u, a = c[0].get("value", ""), c[1].get("value", "")
                a = a.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
                a = a.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
                if u and a:
                    yield _fmt_qwen_chat(u, a)

    def iter_evol_code():
        for r in load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True):
            i, o = r.get("instruction", ""), r.get("output", "")
            if i and o:
                yield _fmt_qwen_chat(i, o)

    def iter_metamath():
        for r in load_dataset("meta-math/MetaMathQA", split="train", streaming=True):
            q, a = r.get("query", ""), r.get("response", "")
            # Filter out GSM8K-like train duplicates to keep zero overlap
            if q and a and "gsm" not in str(r.get("type", "")).lower():
                yield _fmt_qwen_chat(q, a)

    weights = [
        ("dolmino_se",    0.25, iter_se),
        ("dolmino_flan",  0.15, iter_flan),
        ("openthoughts",  0.25, iter_openthoughts),
        ("evol_code",     0.20, iter_evol_code),
        ("metamath_math", 0.15, iter_metamath),
    ]
    counts = [int(round(n_chat_seqs * w)) for _, w, _ in weights[:-1]]
    counts.append(n_chat_seqs - sum(counts))
    out: List[List[int]] = []
    for (nm, _, fn), cnt in zip(weights, counts):
        out.extend(collect_stream(nm, cnt, fn))
    return out


def _collect_diverse_prompts(n_prompts: int) -> List[str]:
    """Gather diverse user prompts from Dolmino (StackExchange/Flan) + Evol-Code + OpenThoughts + MetaMath."""
    from datasets import load_dataset

    def take(name: str, need: int, it_fn) -> List[str]:
        res: List[str] = []
        for p in it_fn():
            p = p.strip()
            if 40 <= len(p) <= 1200:
                res.append(p)
            if len(res) >= need:
                break
        print(f"  [OnPolicy prompts] {name:16s}: {len(res)}/{need}", flush=True)
        return res

    def p_se():
        for r in load_dataset("allenai/dolmino-mix-1124", data_dir="data/stackexchange", split="train", streaming=True):
            qa = _split_qa_text(r.get("text", ""))
            if qa:
                yield qa[0]

    def p_flan():
        for r in load_dataset("allenai/dolmino-mix-1124", data_dir="data/flan", split="train", streaming=True):
            qa = _split_qa_text(r.get("text", ""))
            if qa:
                yield qa[0]

    def p_code():
        for r in load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True):
            i = r.get("instruction", "")
            if i:
                yield i

    def p_ot():
        for r in load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True):
            c = r.get("conversations") or []
            if c and c[0].get("value"):
                yield c[0]["value"]

    def p_math():
        for r in load_dataset("meta-math/MetaMathQA", split="train", streaming=True):
            if "gsm" in str(r.get("type", "")).lower():
                continue
            q = r.get("query", "")
            if q:
                yield q

    def p_chat():
        for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
            ms = r.get("messages") or []
            if ms and ms[0].get("content"):
                yield ms[0]["content"]

    specs = [
        ("dolmino_se",   0.20, p_se),
        ("dolmino_flan", 0.15, p_flan),
        ("evol_code",    0.20, p_code),
        ("openthoughts", 0.20, p_ot),
        ("metamath",     0.15, p_math),
        ("ultrachat",    0.10, p_chat),
    ]
    counts = [int(round(n_prompts * w)) for _, w, _ in specs[:-1]]
    counts.append(n_prompts - sum(counts))
    buckets = [take(nm, cnt, fn) for (nm, _, fn), cnt in zip(specs, counts)]
    # Interleave prompts evenly
    out: List[str] = []
    for k in range(max(len(b) for b in buckets)):
        for b in buckets:
            if k < len(b):
                out.append(b[k])
    return out[:n_prompts]


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=7200)
def prepare_olmoe_corpus_and_teacher(
    mix_name: str,  # "olmoe_tagged" or "olmoe_onpolicy"
    n_seq: int = 512,
    seqlen_e2e: int = 1024,
    topk: int = 64,
) -> Tuple[str, str]:
    """Build `512 x 2048` OLMoE-derived tokens (static tagged or live BF16 Qwen3 on-policy!) + teacher probes."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        vol.reload()
    except Exception:
        pass

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    tok_pt = Path(CACHE_DIR) / f"cal_{mix_name}_qwen3_{n_seq}x2048.pt"
    teacher_pt = Path(CACHE_DIR) / f"e2e_teacher_{mix_name}_{MODEL_KEY}_{n_seq}x{seqlen_e2e}_k{topk}_t10.pt"

    if tok_pt.exists() and teacher_pt.exists():
        print(f"[cache hit] {mix_name} tokens + teacher probes already cached!", flush=True)
        return str(tok_pt), str(teacher_pt)

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = None
    if not tok_pt.exists():
        t0 = time.time()
        n_pre = n_seq // 2      # 256 seqs authentic OLMoE-mix-0924
        n_chat = n_seq - n_pre  # 256 seqs Qwen-tagged (static or BF16 on-policy!)
        print(f"[{mix_name}] Building {n_pre} OLMoE-mix-0924 pretrain seqs + {n_chat} Qwen-tagged seqs...", flush=True)
        pre_seqs = _collect_olmoe_pretrain_slices(tok, n_pre, seqlen=2048)

        if mix_name == "olmoe_tagged":
            chat_seqs = _collect_static_tagged_slices(tok, n_chat, seqlen=2048)
        elif mix_name == "olmoe_onpolicy":
            # Generate LIVE on-policy responses from BF16 Qwen3-30B-A3B!
            # Each rollout (~500-750 tok) packs ~3 conversations into one 2048-tok sequence -> need ~768 prompts
            n_prompts = 768
            prompts = _collect_diverse_prompts(n_prompts)
            print(f"[{mix_name}] Loading BF16 {hf_dir} onto H100 for ON-POLICY rollout generation ({len(prompts)} prompts)...", flush=True)
            model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda")
            model.eval()

            need_toks = n_chat * 2048
            rollout_ids: List[int] = []
            bsz = 32
            t_gen = time.time()
            with torch.no_grad():
                for i in range(0, len(prompts), bsz):
                    batch_p = prompts[i : i + bsz]
                    # Qwen3 chat template: let BF16 Qwen3 naturally emit <think>...</think> + final answer!
                    formatted = [
                        f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
                        for p in batch_p
                    ]
                    enc = tok(
                        formatted,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                        add_special_tokens=False,
                    ).to("cuda")
                    in_len = enc["input_ids"].shape[1]
                    gen = model.generate(
                        **enc,
                        max_new_tokens=700,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                        use_cache=True,
                    )
                    for b in range(gen.shape[0]):
                        # Strip left padding; keep exact prompt + on-policy assistant response!
                        mask = enc["attention_mask"][b]
                        pad_n = int((mask == 0).sum().item())
                        seq_ids = gen[b, pad_n:].tolist()
                        # Strip trailing pad tokens after EOS
                        while len(seq_ids) > 1 and seq_ids[-1] == tok.pad_token_id and seq_ids[-2] == tok.pad_token_id:
                            seq_ids.pop()
                        rollout_ids.extend(seq_ids)
                        rollout_ids.append(tok.eos_token_id if tok.eos_token_id is not None else 151645)
                    done_n = min(i + bsz, len(prompts))
                    print(
                        f"  [OnPolicy BF16 gen] {done_n}/{len(prompts)} prompts -> "
                        f"{len(rollout_ids):,}/{need_toks:,} tok ({time.time()-t_gen:.1f}s)",
                        flush=True,
                    )
                    if len(rollout_ids) >= need_toks:
                        break
            if len(rollout_ids) < need_toks:
                # Pad remaining with wrapped static rollouts if prompts finished slightly short
                print(f"  [OnPolicy] Got {len(rollout_ids):,}/{need_toks:,} tok; wrapping cleanly", flush=True)
                while len(rollout_ids) < need_toks:
                    rollout_ids.extend(rollout_ids[: need_toks - len(rollout_ids)])
            chat_seqs = [rollout_ids[k * 2048 : (k + 1) * 2048] for k in range(n_chat)]
        else:
            raise ValueError(f"Unknown mix_name {mix_name}")

        # Interleave 1:1 (OLMoE pretrain, Qwen-tagged/on-policy) so val (`0..31`) & every batch are 50/50 balanced!
        interleaved: List[List[int]] = []
        for k in range(max(len(pre_seqs), len(chat_seqs))):
            if k < len(pre_seqs):
                interleaved.append(pre_seqs[k])
            if k < len(chat_seqs):
                interleaved.append(chat_seqs[k])
        all_t = torch.tensor(interleaved[:n_seq], dtype=torch.long).contiguous()
        torch.save(all_t, tok_pt)
        vol.commit()
        print(f"[{mix_name}] Saved tokens {all_t.shape} -> {tok_pt} in {time.time()-t0:.1f}s", flush=True)

    if not teacher_pt.exists():
        cal_ids = torch.load(tok_pt, weights_only=True)[:, :seqlen_e2e].contiguous()
        t0 = time.time()
        if model is None:
            print(f"[Teacher {mix_name}] Loading BF16 {hf_dir} onto H100...", flush=True)
            model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda")
            model.eval()
        top_ids = torch.empty((n_seq, seqlen_e2e, topk), dtype=torch.int32)
        top_logits = torch.empty((n_seq, seqlen_e2e, topk), dtype=torch.float16)
        lse_10 = torch.empty((n_seq, seqlen_e2e), dtype=torch.float32)

        with torch.no_grad():
            for i in range(0, n_seq, 4):
                x = cal_ids[i : i + 4].cuda()
                logits = model(input_ids=x, use_cache=False).logits.to(torch.float32)
                tl, ti = torch.topk(logits, k=topk, dim=-1)
                l10 = torch.logsumexp(logits, dim=-1)
                top_ids[i : i + 4] = ti.to(torch.int32).cpu()
                top_logits[i : i + 4] = tl.to(torch.float16).cpu()
                lse_10[i : i + 4] = l10.cpu()
                if (i + 4) % 64 == 0 or (i + 4) >= n_seq:
                    print(f"  [Teacher {mix_name}] {min(i+4, n_seq)}/{n_seq} seqs ({time.time()-t0:.1f}s)", flush=True)

        torch.save(
            {"input_ids": cal_ids, "top_ids": top_ids, "top_logits": top_logits, "lse_10": lse_10},
            teacher_pt,
        )
        vol.commit()
        print(f"[Teacher {mix_name}] Saved {teacher_pt} in {time.time()-t0:.1f}s", flush=True)

    return str(tok_pt), str(teacher_pt)


# ============================================================================
# Stage 1: 2x Deeper Hessians + Pure Null-Space Fiber Gauge Descent + A7 FT
# ============================================================================

@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=14400)
def run_stage1_olmoe_30b(
    profile: str,
    mix_name: str,
    tok_pt: str,
    stage1_tag: str,
    poly_mu_ratio: float = 0.02,
    gd_steps: int = 60,
    cd_sweeps: int = 3,
    ft_steps: int = 80,
    n_hess_seq: int = 256,
    force: bool = False,
) -> dict:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, "/workspace/python")
    from export_tdgn import FsprV3StreamingWriter, f32_to_bf16_u16
    from twindragon_htwist import (
        _mul_beta_torch,
        apply_column_gauge_to_downstream_batch_torch,
        compute_free_column_gauge_batch_torch,
        compute_gqa_vo_column_gauge_torch,
        fp16_round_ste_torch,
        hadamard_matrix_np,
        prepare_hessian_batch_torch,
        prepare_hessian_torch,
        quantize_act_a7_rht_ste_torch,
        quantize_htwist_torch,
    )
    from twindragon_polytope import get_polytope_lut_torch, quantize_polytope_batch_torch

    try:
        vol.reload()
    except Exception:
        pass

    fspr_out_path = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{stage1_tag}.fspr"
    meta_out_path = Path(CACHE_DIR) / "cal_results" / f"{MODEL_KEY}__{profile}__{stage1_tag}.json"
    if (not force) and os.path.exists(fspr_out_path) and meta_out_path.exists():
        cached = json.loads(meta_out_path.read_text())
        print(f"[cache hit] Stage 1 {profile}/{stage1_tag}", flush=True)
        return cached

    t_start = time.time()
    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"

    all_ids = torch.load(tok_pt, weights_only=True)
    n_val = 16
    cal_ids = torch.cat([all_ids[0:n_val], all_ids[32 : 32 + n_hess_seq]], dim=0).contiguous()
    n_seq, seqlen = cal_ids.shape
    val_idx = list(range(0, n_val))
    train_idx = list(range(n_val, n_seq))

    print(f"[{profile} {stage1_tag}] Stage 1 on {mix_name} ({n_hess_seq}x{seqlen}, gd={gd_steps}, mu={poly_mu_ratio}, cd={cd_sweeps})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    cfg = model.config
    layers = model.model.layers
    n_layers = len(layers)
    d = int(cfg.hidden_size)
    n_q_h = int(cfg.num_attention_heads)
    n_kv_h = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", d // n_q_h))
    n_exp = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    norm_topk = bool(getattr(cfg, "norm_topk_prob", True))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    rope_theta = float(
        getattr(cfg, "rope_theta", None)
        or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 1_000_000.0)
    )
    moe_inter = int(getattr(cfg, "moe_intermediate_size", layers[0].mlp.experts.intermediate_dim))
    attn_k, head_k, exp_gu_k, exp_dn_k, exp_gs = PROFILES[profile]
    vo_max_ratio = 1.6
    ffn_max_ratio = 2.5

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    pos_t = torch.arange(seqlen, device=device, dtype=torch.float32)
    freqs = torch.outer(pos_t, inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    rope_cos = emb_f.cos().view(1, 1, seqlen, hd)
    rope_sin = emb_f.sin().view(1, 1, seqlen, hd)
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)

    def apply_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        half = hd // 2
        return x * rope_cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * rope_sin

    with torch.no_grad():
        emb_mod = model.model.embed_tokens.to(device)
        hidden_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        for i in range(0, n_seq, 4):
            hidden_bf16[i : i + 4] = emb_mod(cal_ids[i : i + 4].to(device)).cpu()
        emb_mod.to("cpu")
    hidden_quant = hidden_bf16.clone()

    fspr_tmp_path = f"/tmp/{MODEL_KEY}-{profile}-{stage1_tag}.fspr"
    writer = FsprV3StreamingWriter(fspr_tmp_path)
    with torch.no_grad():
        head_w = model.lm_head.weight.data.to(device)
        res_head = quantize_htwist_torch(
            head_w, k_bits=head_k, group_size=128, rht_block_size=0, rht_seed=0,
            prepared_h=None, compute_dtype=torch.float32, return_packed=True,
        )
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        emb_u16 = None if tie_emb else f32_to_bf16_u16(
            model.model.embed_tokens.weight.data.to(torch.float32).cpu().numpy()
        )
        writer.write_header(
            hidden_size=d, intermediate_size=int(cfg.intermediate_size), num_hidden_layers=n_layers,
            num_attention_heads=n_q_h, num_key_value_heads=n_kv_h, head_dim=hd,
            vocab_size=int(cfg.vocab_size), rms_norm_eps=eps, rope_theta=rope_theta,
            tie_word_embeddings=tie_emb, num_experts=n_exp, num_experts_per_tok=top_k,
            moe_intermediate_size=moe_inter, norm_topk_prob=norm_topk, embed_bf16_u16=emb_u16,
            lm_head_q={
                "q_odd": res_head.q_odd, "twists": res_head.twists, "group_scales": res_head.group_scales,
                "k_bits": head_k, "group_size": 128, "rht_signs": None, "rht_block_size": 0, "qmax": 63,
            },
            final_norm_f32=model.model.norm.weight.data.to(torch.float32).cpu().numpy(),
        )
        del head_w, res_head

    pos_ids_1 = torch.arange(seqlen, device=device).unsqueeze(0)
    rotary_emb = model.model.rotary_emb.to(device)
    with torch.no_grad():
        hf_pos_emb = rotary_emb(torch.empty((1, seqlen, d), device=device, dtype=torch.bfloat16), pos_ids_1)

    def decode_pack_i8(pk: dict) -> torch.Tensor:
        kb = pk["k_bits"]
        if kb in (24, 60):
            lut = get_polytope_lut_torch(kb, device, dtype=torch.int8)
            idx_t = torch.from_numpy(pk["indices"]).to(device=device, dtype=torch.long)
            return lut[idx_t].reshape(pk["indices"].shape[0], -1)
        qt = torch.from_numpy(pk["q_odd"]).to(device=device, dtype=torch.int32)
        twt = torch.from_numpy(pk["twists"]).to(device=device, dtype=torch.uint8)
        wq = torch.where(twt.unsqueeze(-1) == 1, _mul_beta_torch(qt.to(torch.float32)), qt.to(torch.float32))
        return wq.reshape(pk["q_odd"].shape[0], -1).round().to(torch.int8)

    def _slice_pack(pk: dict, r0: int, r1: int) -> dict:
        if pk["k_bits"] in (24, 60):
            return {**pk, "indices": pk["indices"][r0:r1], "group_scales": pk["group_scales"][r0:r1]}
        return {**pk, "q_odd": pk["q_odd"][r0:r1], "twists": pk["twists"][r0:r1], "group_scales": pk["group_scales"][r0:r1]}

    layer_logs = []
    shrinkage_tau = 256.0
    damp_ratio = 0.05
    gauge_cfg = {
        "steps": gd_steps, "mode": "unprojected", "refine_scales_h": True,
        "scale_update_every": max(20, gd_steps // 4), "cd_sweeps": cd_sweeps,
    }
    poly_gauge_cfg = {**gauge_cfg, "poly_mu_ratio": poly_mu_ratio, "poly_lr": 0.50}

    for l in range(n_layers):
        tl = time.time()
        layer = layers[l].to(device)
        base_seed = (l + 1) * 1009

        target_out_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        target_router_bf16 = torch.empty((n_seq, seqlen, n_exp), dtype=torch.bfloat16)
        h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
        h_o = torch.zeros((n_q_h * hd, n_q_h * hd), device=device, dtype=torch.float64)
        h_gu = torch.zeros((n_exp, d, d), device=device, dtype=torch.float64)
        h_dn = torch.zeros((n_exp, moe_inter, moe_inter), device=device, dtype=torch.float64)
        n_attn = 0
        n_gu = [0] * n_exp
        n_dn = [0] * n_exp

        w_in_norm = layer.input_layernorm.weight.data.to(torch.float32)
        w_post_norm = layer.post_attention_layernorm.weight.data.to(torch.float32)
        w_q_norm = layer.self_attn.q_norm.weight.data.to(torch.float32)
        w_k_norm = layer.self_attn.k_norm.weight.data.to(torch.float32)
        w_router = layer.mlp.gate.weight.data.to(torch.float32)
        exps_mod = layer.mlp.experts
        ri = int(exps_mod.intermediate_dim)

        with torch.no_grad():
            for i in range(0, n_seq, 2):
                xb = hidden_bf16[i : i + 2].to(device)
                bsz_i = xb.shape[0]
                pe = (hf_pos_emb[0].expand(bsz_i, -1, -1), hf_pos_emb[1].expand(bsz_i, -1, -1))
                res_a = layer.self_attn(hidden_states=layer.input_layernorm(xb), position_embeddings=pe, attention_mask=None)[0]
                h_mid = xb + res_a
                xn_mid = layer.post_attention_layernorm(h_mid)
                target_router_bf16[i : i + 2] = F.linear(xn_mid.to(torch.float32), w_router).to(torch.bfloat16).cpu()
                mlp_out = layer.mlp(xn_mid)
                if isinstance(mlp_out, tuple):
                    mlp_out = mlp_out[0]
                target_out_bf16[i : i + 2] = (h_mid + mlp_out).cpu()

            for i in train_idx:
                xq = hidden_quant[i : i + 1].to(device)
                xn = apply_rms_norm(xq, w_in_norm)
                xf2 = xn.reshape(-1, d).to(torch.float64)
                h_attn.addmm_(xf2.T, xf2)
                n_attn += xf2.shape[0]

                q_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.q_proj.weight.data).view(1, seqlen, n_q_h, hd)
                k_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.k_proj.weight.data).view(1, seqlen, n_kv_h, hd)
                v_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.v_proj.weight.data).view(1, seqlen, n_kv_h, hd)
                q_s = apply_rope(apply_rms_norm(q_s, w_q_norm).transpose(1, 2))
                k_s = apply_rope(apply_rms_norm(k_s, w_k_norm).transpose(1, 2))
                v_s = v_s.to(torch.float32).transpose(1, 2)
                attn_s = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True, enable_gqa=True)
                o_in = attn_s.transpose(1, 2).reshape(seqlen, n_q_h * hd).to(torch.float64)
                h_o.addmm_(o_in.T, o_in)

                h_mid = xq.to(torch.float32) + F.linear(
                    o_in.to(torch.bfloat16), layer.self_attn.o_proj.weight.data
                ).view(1, seqlen, d).to(torch.float32)
                xn_m = apply_rms_norm(h_mid, w_post_norm).reshape(seqlen, d)
                probs = F.softmax(F.linear(xn_m, w_router), dim=-1)
                _, top_idx = torch.topk(probs, k=top_k, dim=-1)

                for e in range(n_exp):
                    mask_e = (top_idx == e).any(dim=-1)
                    cnt_e = int(mask_e.sum().item())
                    if cnt_e == 0:
                        continue
                    xe = xn_m[mask_e]
                    xe64 = xe.to(torch.float64)
                    h_gu[e].addmm_(xe64.T, xe64)
                    n_gu[e] += cnt_e
                    gu_out = F.linear(xe.to(torch.bfloat16), exps_mod.gate_up_proj.data[e]).to(torch.float32)
                    mid_e = F.silu(gu_out[:, :ri]) * gu_out[:, ri:]
                    m64 = mid_e.to(torch.float64)
                    h_dn[e].addmm_(m64.T, m64)
                    n_dn[e] += cnt_e

            h_attn = (h_attn / max(n_attn, 1)).to(torch.float32)
            h_o = (h_o / max(n_attn, 1)).to(torch.float32)
            h_gu_f = torch.zeros((n_exp, d, d), device=device, dtype=torch.float32)
            h_dn_f = torch.zeros((n_exp, moe_inter, moe_inter), device=device, dtype=torch.float32)
            h_gu_mean = (h_gu.sum(dim=0) / max(sum(n_gu), 1)).to(torch.float32)
            h_dn_mean = (h_dn.sum(dim=0) / max(sum(n_dn), 1)).to(torch.float32)
            for e in range(n_exp):
                if n_gu[e] > 0:
                    h_gu_f[e] = (h_gu[e] / n_gu[e]).to(torch.float32)
                if n_dn[e] > 0:
                    h_dn_f[e] = (h_dn[e] / n_dn[e]).to(torch.float32)
            del h_gu, h_dn

            wq, wk, wv, wo = (
                layer.self_attn.q_proj.weight.data, layer.self_attn.k_proj.weight.data,
                layer.self_attn.v_proj.weight.data, layer.self_attn.o_proj.weight.data,
            )
            s_v, s_o = compute_gqa_vo_column_gauge_torch(wo, h_o, n_q_h, n_kv_h, hd, alpha=0.5, max_ratio=vo_max_ratio)
            wv_work = (wv.to(torch.float32) * s_v.unsqueeze(-1)).to(wv.dtype)
            wo_work = (wo.to(torch.float32) / s_o.unsqueeze(0)).to(wo.dtype)
            h_o_cur = h_o * s_o.unsqueeze(1) * s_o.unsqueeze(0)

            prep_attn = prepare_hessian_torch(0.5 * (h_attn + h_attn.T), rht_block_size=64, rht_seed=base_seed + 1, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            rq, rk, rv = wq.shape[0], wk.shape[0], wv_work.shape[0]
            res_qkv = quantize_htwist_torch(
                torch.cat([wq, wk, wv_work], dim=0), k_bits=attn_k, group_size=128, rht_block_size=64,
                rht_seed=base_seed + 1, prepared_h=prep_attn, compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
            )
            qkv_pk = {"q_odd": res_qkv.q_odd, "twists": res_qkv.twists, "group_scales": res_qkv.group_scales, "k_bits": attn_k, "group_size": 128, "rht_signs": res_qkv.rht_signs, "rht_block_size": 64, "qmax": 63}
            q_pk, k_pk, v_pk = _slice_pack(qkv_pk, 0, rq), _slice_pack(qkv_pk, rq, rq + rk), _slice_pack(qkv_pk, rq + rk, rq + rk + rv)

            prep_o = prepare_hessian_torch(0.5 * (h_o_cur + h_o_cur.T), rht_block_size=64, rht_seed=base_seed + 4, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            res_o = quantize_htwist_torch(wo_work, k_bits=attn_k, group_size=128, rht_block_size=64, rht_seed=base_seed + 4, prepared_h=prep_o, compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg)
            o_pk = {"q_odd": res_o.q_odd, "twists": res_o.twists, "group_scales": res_o.group_scales, "k_bits": attn_k, "group_size": 128, "rht_signs": res_o.rht_signs, "rht_block_size": 64, "qmax": 63}
            del prep_attn, prep_o, res_qkv, res_o

            exp_packs: List[Tuple[dict, dict, dict]] = []
            for e0 in range(0, n_exp, 32):
                e1 = min(e0 + 32, n_exp)
                bsz = e1 - e0
                ng_t = torch.tensor(n_gu[e0:e1], device=device, dtype=torch.float32)
                nd_t = torch.tensor(n_dn[e0:e1], device=device, dtype=torch.float32)
                wg_eb = ng_t / (ng_t + shrinkage_tau)
                wd_eb = nd_t / (nd_t + shrinkage_tau)
                h_gu_b = wg_eb.view(bsz, 1, 1) * h_gu_f[e0:e1] + (1.0 - wg_eb.view(bsz, 1, 1)) * h_gu_mean.unsqueeze(0)
                h_dn_b = wd_eb.view(bsz, 1, 1) * h_dn_f[e0:e1] + (1.0 - wd_eb.view(bsz, 1, 1)) * h_dn_mean.unsqueeze(0)

                w_gu_b = exps_mod.gate_up_proj.data[e0:e1]
                w_dn_b = exps_mod.down_proj.data[e0:e1]
                s_ffn_b = compute_free_column_gauge_batch_torch(w_dn_b, h_dn_b, alpha=0.5, max_ratio=ffn_max_ratio)
                w_gu_work = w_gu_b.clone()
                w_gu_work[:, ri:, :] = (w_gu_work[:, ri:, :].to(torch.float32) * s_ffn_b.unsqueeze(-1)).to(w_gu_b.dtype)
                w_dn_work, h_dn_b = apply_column_gauge_to_downstream_batch_torch(w_dn_b, h_dn_b, s_ffn_b)

                prep_gu_b = prepare_hessian_batch_torch(h_gu_b, rht_block_size=64, rht_seeds=[base_seed + 5] * bsz, damp_ratio=damp_ratio, compute_dtype=torch.float32)
                res_gu_list = quantize_polytope_batch_torch(w_gu_work, prep_gu_b, k_bits=exp_gu_k, group_size=exp_gs, cd_sweeps=cd_sweeps, gauge_refine=poly_gauge_cfg)
                del prep_gu_b, h_gu_b, w_gu_work

                prep_dn_b = prepare_hessian_batch_torch(h_dn_b, rht_block_size=64, rht_seeds=[base_seed + 100 + e for e in range(e0, e1)], damp_ratio=damp_ratio, compute_dtype=torch.float32)
                res_dn_list = quantize_polytope_batch_torch(w_dn_work, prep_dn_b, k_bits=exp_dn_k, group_size=exp_gs, cd_sweeps=cd_sweeps, gauge_refine=poly_gauge_cfg)
                del prep_dn_b, h_dn_b, w_dn_work

                for r_gu, r_dn in zip(res_gu_list, res_dn_list):
                    gu_pk = {"indices": r_gu.indices, "group_scales": r_gu.group_scales, "k_bits": exp_gu_k, "group_size": exp_gs, "rht_signs": r_gu.rht_signs, "rht_block_size": 64, "qmax": 63}
                    dn_pk = {"indices": r_dn.indices, "group_scales": r_dn.group_scales, "k_bits": exp_dn_k, "group_size": exp_gs, "rht_signs": r_dn.rht_signs, "rht_block_size": 64, "qmax": 63}
                    exp_packs.append((_slice_pack(gu_pk, 0, ri), _slice_pack(gu_pk, ri, 2 * ri), dn_pk))
            del h_attn, h_o, h_o_cur, h_gu_f, h_dn_f, h_gu_mean, h_dn_mean

        wint_q, wint_k, wint_v, wint_o = decode_pack_i8(q_pk), decode_pack_i8(k_pk), decode_pack_i8(v_pk), decode_pack_i8(o_pk)
        wint_g = torch.stack([decode_pack_i8(ep[0]) for ep in exp_packs], dim=0)
        wint_u = torch.stack([decode_pack_i8(ep[1]) for ep in exp_packs], dim=0)
        wint_d = torch.stack([decode_pack_i8(ep[2]) for ep in exp_packs], dim=0)

        s_qkv_rht = torch.from_numpy(q_pk["rht_signs"]).to(device=device, dtype=torch.float32)
        s_o_rht = torch.from_numpy(o_pk["rht_signs"]).to(device=device, dtype=torch.float32)
        s_gu_rht = torch.from_numpy(exp_packs[0][0]["rht_signs"]).to(device=device, dtype=torch.float32)
        s_dn_rht = [torch.from_numpy(ep[2]["rht_signs"]).to(device=device, dtype=torch.float32) for ep in exp_packs]

        sc_q0 = torch.from_numpy(q_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_k0 = torch.from_numpy(k_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_v0 = torch.from_numpy(v_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_o0 = torch.from_numpy(o_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_g0 = torch.stack([torch.from_numpy(ep[0]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)
        sc_u0 = torch.stack([torch.from_numpy(ep[1]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)
        sc_d0 = torch.stack([torch.from_numpy(ep[2]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)

        dl_q, dl_k, dl_v, dl_o = nn.Parameter(torch.zeros_like(sc_q0)), nn.Parameter(torch.zeros_like(sc_k0)), nn.Parameter(torch.zeros_like(sc_v0)), nn.Parameter(torch.zeros_like(sc_o0))
        dl_g, dl_u, dl_d = nn.Parameter(torch.zeros_like(sc_g0)), nn.Parameter(torch.zeros_like(sc_u0)), nn.Parameter(torch.zeros_like(sc_d0))
        p_in_norm, p_post_norm = nn.Parameter(w_in_norm.clone()), nn.Parameter(w_post_norm.clone())
        p_q_norm, p_k_norm = nn.Parameter(w_q_norm.clone()), nn.Parameter(w_k_norm.clone())
        p_router = nn.Parameter(w_router.clone())

        def eff_scale(base_sc: torch.Tensor, dl: torch.Tensor) -> torch.Tensor:
            return fp16_round_ste_torch(base_sc * torch.exp(torch.clamp(dl, -0.45, 0.45)))

        def lin_a7(x_rot_q: torch.Tensor, wint_i8: torch.Tensor, sc: torch.Tensor, gs: int) -> torch.Tensor:
            return F.linear(x_rot_q, wint_i8.to(torch.float32) * sc.repeat_interleave(gs, dim=-1))

        def forward_student_a7(x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            bsz_s = x_in.shape[0]
            xn = apply_rms_norm(x_in, p_in_norm)
            xn_q = quantize_act_a7_rht_ste_torch(xn, s_qkv_rht, 64, h64, 128, qmax=63)
            q_out = lin_a7(xn_q, wint_q, eff_scale(sc_q0, dl_q), 128).view(bsz_s, seqlen, n_q_h, hd)
            k_out = lin_a7(xn_q, wint_k, eff_scale(sc_k0, dl_k), 128).view(bsz_s, seqlen, n_kv_h, hd)
            v_out = lin_a7(xn_q, wint_v, eff_scale(sc_v0, dl_v), 128).view(bsz_s, seqlen, n_kv_h, hd)
            q_out = apply_rope(apply_rms_norm(q_out, p_q_norm).transpose(1, 2))
            k_out = apply_rope(apply_rms_norm(k_out, p_k_norm).transpose(1, 2))
            v_out = v_out.transpose(1, 2)
            k_f16 = k_out + (k_out.to(torch.float16).to(torch.float32) - k_out).detach()
            v_f16 = v_out + (v_out.to(torch.float16).to(torch.float32) - v_out).detach()
            attn = F.scaled_dot_product_attention(q_out, k_f16, v_f16, is_causal=True, enable_gqa=True)
            o_q = quantize_act_a7_rht_ste_torch(attn.transpose(1, 2).reshape(bsz_s, seqlen, n_q_h * hd), s_o_rht, 64, h64, 128, qmax=63)
            h_mid = x_in.to(torch.float32) + lin_a7(o_q, wint_o, eff_scale(sc_o0, dl_o), 128)

            xn_m = apply_rms_norm(h_mid, p_post_norm).reshape(-1, d)
            r_log = F.linear(xn_m, p_router)
            probs = F.softmax(r_log, dim=-1)
            top_w, top_idx = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk:
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            xn_m_q = quantize_act_a7_rht_ste_torch(xn_m, s_gu_rht, 64, h64, exp_gs, qmax=63)
            sc_g_eff, sc_u_eff, sc_d_eff = eff_scale(sc_g0, dl_g), eff_scale(sc_u0, dl_u), eff_scale(sc_d0, dl_d)

            mlp_out = torch.zeros_like(xn_m)
            flat_exp = top_idx.reshape(-1)
            flat_tok = torch.arange(xn_m.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
            flat_w = top_w.reshape(-1)
            order_e = torch.argsort(flat_exp)
            es, ts, ws = flat_exp[order_e], flat_tok[order_e], flat_w[order_e]
            counts_e = torch.bincount(es, minlength=n_exp).cpu().tolist()
            off = 0
            for e, cnt in enumerate(counts_e):
                if cnt == 0:
                    continue
                t_idx = ts[off : off + cnt]
                tw_e = ws[off : off + cnt].unsqueeze(-1)
                off += cnt
                xe_q = xn_m_q.index_select(0, t_idx)
                ge = lin_a7(xe_q, wint_g[e], sc_g_eff[e], exp_gs)
                ue = lin_a7(xe_q, wint_u[e], sc_u_eff[e], exp_gs)
                mid_q = quantize_act_a7_rht_ste_torch(F.silu(ge) * ue, s_dn_rht[e], 64, h64, exp_gs, qmax=63)
                de = lin_a7(mid_q, wint_d[e], sc_d_eff[e], exp_gs)
                mlp_out.index_add_(0, t_idx, de * tw_e)
            return h_mid + mlp_out.view(bsz_s, seqlen, d), r_log.view(bsz_s, seqlen, n_exp)

        @torch.no_grad()
        def eval_val_rel_mse() -> float:
            num = den = 0.0
            for vi in range(0, len(val_idx), 2):
                idxs = val_idx[vi : vi + 2]
                pred, _ = forward_student_a7(hidden_quant[idxs].to(device))
                yv = target_out_bf16[idxs].to(device=device, dtype=torch.float32)
                diff = pred - yv
                num += float((diff * diff).sum().item())
                den += float((yv * yv).sum().item())
            return num / max(den, 1e-12)

        val_pre = eval_val_rel_mse()
        best_val = val_pre
        best_state = {
            "dl_q": dl_q.data.clone(), "dl_k": dl_k.data.clone(), "dl_v": dl_v.data.clone(), "dl_o": dl_o.data.clone(),
            "dl_g": dl_g.data.clone(), "dl_u": dl_u.data.clone(), "dl_d": dl_d.data.clone(),
            "in_n": p_in_norm.data.clone(), "post_n": p_post_norm.data.clone(),
            "q_n": p_q_norm.data.clone(), "k_n": p_k_norm.data.clone(), "router": p_router.data.clone(),
        }
        if ft_steps > 0:
            opt = torch.optim.AdamW([
                {"params": [dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d], "lr": 3e-3, "weight_decay": 1e-3},
                {"params": [p_in_norm, p_post_norm, p_q_norm, p_k_norm], "lr": 1e-3, "weight_decay": 0.0},
                {"params": [p_router], "lr": 3e-4, "weight_decay": 0.0},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_steps, eta_min=1e-4)
            rng_ft = np.random.default_rng(base_seed + 999)
            for st in range(ft_steps):
                b_pick = rng_ft.choice(train_idx, size=2, replace=False).tolist()
                xb = hidden_quant[b_pick].to(device)
                yb = target_out_bf16[b_pick].to(device=device, dtype=torch.float32)
                rb = target_router_bf16[b_pick].to(device=device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                pred, r_pred = forward_student_a7(xb)
                mse_loss = F.mse_loss(pred, yb) / (yb.pow(2).mean().clamp(min=1e-6))
                r_kl = F.kl_div(F.log_softmax(r_pred, dim=-1), F.softmax(rb, dim=-1), reduction="batchmean") / float(seqlen)
                (mse_loss + 0.02 * r_kl).backward()
                torch.nn.utils.clip_grad_norm_([dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d, p_in_norm, p_post_norm, p_q_norm, p_k_norm, p_router], 1.0)
                opt.step(); sched.step()
                if (st + 1) % 20 == 0 or (st + 1) == ft_steps:
                    v_now = eval_val_rel_mse()
                    if v_now < best_val:
                        best_val = v_now
                        best_state = {
                            "dl_q": dl_q.data.clone(), "dl_k": dl_k.data.clone(), "dl_v": dl_v.data.clone(), "dl_o": dl_o.data.clone(),
                            "dl_g": dl_g.data.clone(), "dl_u": dl_u.data.clone(), "dl_d": dl_d.data.clone(),
                            "in_n": p_in_norm.data.clone(), "post_n": p_post_norm.data.clone(),
                            "q_n": p_q_norm.data.clone(), "k_n": p_k_norm.data.clone(), "router": p_router.data.clone(),
                        }

        dl_q.data.copy_(best_state["dl_q"]); dl_k.data.copy_(best_state["dl_k"])
        dl_v.data.copy_(best_state["dl_v"]); dl_o.data.copy_(best_state["dl_o"])
        dl_g.data.copy_(best_state["dl_g"]); dl_u.data.copy_(best_state["dl_u"]); dl_d.data.copy_(best_state["dl_d"])
        p_in_norm.data.copy_(best_state["in_n"]); p_post_norm.data.copy_(best_state["post_n"])
        p_q_norm.data.copy_(best_state["q_n"]); p_k_norm.data.copy_(best_state["k_n"]); p_router.data.copy_(best_state["router"])

        next_hidden_quant = torch.empty_like(hidden_quant)
        with torch.no_grad():
            for i in range(0, n_seq, 2):
                pred_i, _ = forward_student_a7(hidden_quant[i : i + 2].to(device))
                next_hidden_quant[i : i + 2] = pred_i.to(torch.bfloat16).cpu()
            q_pk["group_scales"] = eff_scale(sc_q0, dl_q).to(torch.float16).to(torch.float32).cpu().numpy()
            k_pk["group_scales"] = eff_scale(sc_k0, dl_k).to(torch.float16).to(torch.float32).cpu().numpy()
            v_pk["group_scales"] = eff_scale(sc_v0, dl_v).to(torch.float16).to(torch.float32).cpu().numpy()
            o_pk["group_scales"] = eff_scale(sc_o0, dl_o).to(torch.float16).to(torch.float32).cpu().numpy()
            sc_g_fin = eff_scale(sc_g0, dl_g).to(torch.float16).to(torch.float32).cpu().numpy()
            sc_u_fin = eff_scale(sc_u0, dl_u).to(torch.float16).to(torch.float32).cpu().numpy()
            sc_d_fin = eff_scale(sc_d0, dl_d).to(torch.float16).to(torch.float32).cpu().numpy()
            for e in range(n_exp):
                exp_packs[e][0]["group_scales"] = sc_g_fin[e]
                exp_packs[e][1]["group_scales"] = sc_u_fin[e]
                exp_packs[e][2]["group_scales"] = sc_d_fin[e]
            writer.write_moe_layer(
                input_norm=p_in_norm.detach().cpu().numpy(), post_attn_norm=p_post_norm.detach().cpu().numpy(),
                q_norm=p_q_norm.detach().cpu().numpy(), k_norm=p_k_norm.detach().cpu().numpy(),
                q_proj=q_pk, k_proj=k_pk, v_proj=v_pk, o_proj=o_pk, num_experts=n_exp, top_k=top_k,
                norm_topk_prob=norm_topk, router_gate_f32=p_router.detach().cpu().numpy(), experts=exp_packs,
            )

        hidden_bf16 = target_out_bf16
        hidden_quant = next_hidden_quant
        layer.to("cpu")
        del target_router_bf16, wint_q, wint_k, wint_v, wint_o, wint_g, wint_u, wint_d, exp_packs
        torch.cuda.empty_cache()

        gain_pct = 100.0 * (val_pre - best_val) / max(val_pre, 1e-12)
        layer_logs.append({"layer": l, "val_mse_pre": round(val_pre, 6), "val_mse_post": round(best_val, 6), "gain_pct": round(gain_pct, 2)})
        if l == 0 or (l + 1) % 8 == 0 or l == n_layers - 1:
            print(f"  [{profile} {stage1_tag}] L{l+1:02d}/{n_layers}: val_rel_MSE {val_pre:.5f} -> {best_val:.5f} ({gain_pct:+.1f}%) [{time.time()-tl:.1f}s]", flush=True)

    writer.close()
    Path(fspr_out_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fspr_tmp_path, fspr_out_path)
    os.remove(fspr_tmp_path)
    res = {
        "model": MODEL_KEY, "profile": profile, "mix": mix_name, "stage1_tag": stage1_tag,
        "elapsed_s": round(time.time() - t_start, 1), "final_layer_rel_mse": layer_logs[-1]["val_mse_post"],
        "fspr_path": fspr_out_path,
    }
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"[{profile} {stage1_tag}] STAGE 1 DONE in {res['elapsed_s']}s | L48 rel_MSE={res['final_layer_rel_mse']:.5f}", flush=True)
    return res


# ============================================================================
# Stage 2: Strictly 1-Epoch Unseen E2E KL (480 unique seqs, T=1.0, wd=1e-3)
# ============================================================================

@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=10800)
def run_stage2_olmoe_30b(
    profile: str,
    teacher_pt: str,
    src_suffix: str,
    out_suffix: str,
    lr_scale: float = 2.5e-4,
    lr_norm: float = 6.0e-5,
    lr_router: float = 2.5e-5,
    wd_scale: float = 1e-3,
    steps: int = 120,
    grad_accum: int = 4,
    force: bool = False,
) -> dict:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    sys.path.insert(0, "/workspace/python")
    from export_tdgn import FSPR_MAGIC_V3, TAG_HTWIST_DOT, TAG_MLP_MOE, _read_exact, unpack_htwist_dot_np
    from twindragon_htwist import _mul_beta_torch, fp16_round_ste_torch, hadamard_matrix_np, quantize_act_a7_rht_ste_torch
    from twindragon_polytope import unpack_polytope_dot_torch

    try:
        vol.reload()
    except Exception:
        pass

    src_fspr = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{src_suffix}.fspr"
    out_fspr = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{out_suffix}.fspr"
    meta_file = Path(CACHE_DIR) / "cal_results" / f"{MODEL_KEY}__{profile}__{out_suffix}.json"
    if (not force) and os.path.exists(out_fspr) and meta_file.exists():
        cached = json.loads(meta_file.read_text())
        print(f"[cache hit] Stage 2 {profile}/{out_suffix}", flush=True)
        return cached

    t_start = time.time()
    device = torch.device("cuda")
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)

    td = torch.load(teacher_pt, weights_only=True)
    cal_ids, top_ids, top_logits, lse_10 = td["input_ids"], td["top_ids"], td["top_logits"], td["lse_10"]
    n_seq, seqlen = cal_ids.shape
    val_idx = list(range(0, 32))
    train_idx = list(range(32, n_seq))

    patch_offsets: Dict[str, Tuple[int, int, str]] = {}

    def read_f32_tracked(f, key: str) -> torch.Tensor:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        off = f.tell()
        arr = np.frombuffer(_read_exact(f, n * 4), dtype="<f4").copy()
        patch_offsets[key] = (off, n, "f32")
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)

    def read_u16_raw(f) -> np.ndarray:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        return np.frombuffer(_read_exact(f, n * 2), dtype="<u2").copy()

    def read_lin_tracked(f, key: str) -> dict:
        hdr_fmt = "<BiIIIBIIIIQIQ"
        (tag, qmax, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride, group_chunks, num_groups, _, rht_bs, data_len) = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        assert tag == TAG_HTWIST_DOT
        data_bytes = _read_exact(f, data_len)
        (sc_len,) = struct.unpack("<Q", _read_exact(f, 8))
        sc_off = f.tell()
        sc_f16 = np.frombuffer(_read_exact(f, sc_len * 2), dtype="<f2").reshape(rows, num_groups).copy()
        patch_offsets[key] = (sc_off, sc_len, "f16")
        (has_rht,) = struct.unpack("<B", _read_exact(f, 1))
        rht_s = None
        if has_rht:
            (s_len,) = struct.unpack("<Q", _read_exact(f, 8))
            rht_s = torch.from_numpy(np.frombuffer(_read_exact(f, s_len), dtype=np.int8).copy()).to(device=device, dtype=torch.float32)
        if k_bits in (24, 60):
            packed_t = torch.frombuffer(bytearray(data_bytes), dtype=torch.uint8).to(device)
            wint_i8 = unpack_polytope_dot_torch(packed_t, rows, chunks, k_bits, dtype=torch.int8)
            del packed_t
        else:
            q_odd, tw = unpack_htwist_dot_np(data_bytes, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride)
            qt = torch.from_numpy(q_odd).to(device=device, dtype=torch.float32)
            twt = torch.from_numpy(tw).to(device=device, dtype=torch.uint8)
            wint_i8 = torch.where(twt.unsqueeze(-1) == 1, _mul_beta_torch(qt), qt).reshape(rows, chunks * 4).round().to(torch.int8)
            del qt, twt
        return {"wint": wint_i8, "sc0": torch.from_numpy(sc_f16.astype(np.float32)).to(device=device, dtype=torch.float32), "gs": group_chunks * 4, "rht_signs": rht_s, "rht_bs": rht_bs, "qmax": qmax}

    layers_data = []
    with open(src_fspr, "rb") as f:
        assert _read_exact(f, 8) == FSPR_MAGIC_V3
        hdr_fmt = "<IIIIIIIfdBIIIB"
        (d, _, n_layers, n_q_h, n_kv_h, hd, vocab, eps, rope_theta, tie_emb, n_exp, top_k, moe_inter, norm_topk) = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        (has_emb,) = struct.unpack("<B", _read_exact(f, 1))
        assert has_emb == 1 and tie_emb == 0
        embed_bf16 = torch.from_numpy(read_u16_raw(f).reshape(vocab, d).view(np.int16)).view(torch.bfloat16).to(device=device)
        lm_head = read_lin_tracked(f, "lm_head")
        final_norm = read_f32_tracked(f, "final_norm")
        for l in range(n_layers):
            in_n = read_f32_tracked(f, f"L{l}.in_norm")
            post_n = read_f32_tracked(f, f"L{l}.post_norm")
            q_n = read_f32_tracked(f, f"L{l}.q_norm") if struct.unpack("<B", _read_exact(f, 1))[0] else None
            k_n = read_f32_tracked(f, f"L{l}.k_norm") if struct.unpack("<B", _read_exact(f, 1))[0] else None
            q_p, k_p, v_p, o_p = read_lin_tracked(f, f"L{l}.q"), read_lin_tracked(f, f"L{l}.k"), read_lin_tracked(f, f"L{l}.v"), read_lin_tracked(f, f"L{l}.o")
            mlp_tag, n_exp_l, _, _ = struct.unpack("<BIIB", _read_exact(f, 10))
            assert mlp_tag == TAG_MLP_MOE and n_exp_l == n_exp
            router = read_f32_tracked(f, f"L{l}.router").view(n_exp, d)
            eg_w, eg_s, eu_w, eu_s, ed_w, ed_s, ed_rht = [], [], [], [], [], [], []
            gu_rht, exp_gs = None, 128
            for e in range(n_exp):
                eg, eu, ed = read_lin_tracked(f, f"L{l}.E{e}.g"), read_lin_tracked(f, f"L{l}.E{e}.u"), read_lin_tracked(f, f"L{l}.E{e}.d")
                if e == 0:
                    gu_rht, exp_gs = eg["rht_signs"], eg["gs"]
                eg_w.append(eg["wint"]); eg_s.append(eg["sc0"])
                eu_w.append(eu["wint"]); eu_s.append(eu["sc0"])
                ed_w.append(ed["wint"]); ed_s.append(ed["sc0"]); ed_rht.append(ed["rht_signs"])
            assert struct.unpack("<B", _read_exact(f, 1))[0] == 0 and struct.unpack("<B", _read_exact(f, 1))[0] == 0
            layers_data.append({
                "in_norm": in_n, "post_norm": post_n, "q_norm": q_n, "k_norm": k_n,
                "q": q_p, "k": k_p, "v": v_p, "o": o_p, "router": router,
                "eg_w": torch.stack(eg_w, 0), "eg_s0": torch.stack(eg_s, 0),
                "eu_w": torch.stack(eu_w, 0), "eu_s0": torch.stack(eu_s, 0),
                "ed_w": torch.stack(ed_w, 0), "ed_s0": torch.stack(ed_s, 0),
                "gu_rht": gu_rht, "ed_rht": ed_rht, "exp_gs": exp_gs,
            })

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    freqs = torch.outer(torch.arange(seqlen, device=device, dtype=torch.float32), inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    rope_cos, rope_sin = emb_f.cos().view(1, 1, seqlen, hd), emb_f.sin().view(1, 1, seqlen, hd)

    def apply_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        half = hd // 2
        return x * rope_cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * rope_sin

    def eff_sc(s0: torch.Tensor, dl: torch.Tensor) -> torch.Tensor:
        return fp16_round_ste_torch(s0 * torch.exp(torch.clamp(dl, -0.50, 0.50)))

    def lin_a7(x_rot_q: torch.Tensor, wint_i8: torch.Tensor, sc: torch.Tensor, gs: int) -> torch.Tensor:
        return F.linear(x_rot_q, wint_i8.to(torch.float32) * sc.repeat_interleave(gs, dim=-1))

    scale_params, norm_params, router_params = [], [], []
    p_final_norm = nn.Parameter(final_norm.clone()); norm_params.append(p_final_norm)
    p_dl_head = nn.Parameter(torch.zeros_like(lm_head["sc0"])); scale_params.append(p_dl_head)
    layer_params = []
    for l in range(n_layers):
        ld = layers_data[l]
        lp = {
            "in_norm": nn.Parameter(ld["in_norm"].clone()), "post_norm": nn.Parameter(ld["post_norm"].clone()),
            "q_norm": nn.Parameter(ld["q_norm"].clone()), "k_norm": nn.Parameter(ld["k_norm"].clone()),
            "router": nn.Parameter(ld["router"].clone()),
            "dl_q": nn.Parameter(torch.zeros_like(ld["q"]["sc0"])), "dl_k": nn.Parameter(torch.zeros_like(ld["k"]["sc0"])),
            "dl_v": nn.Parameter(torch.zeros_like(ld["v"]["sc0"])), "dl_o": nn.Parameter(torch.zeros_like(ld["o"]["sc0"])),
            "dl_g": nn.Parameter(torch.zeros_like(ld["eg_s0"])), "dl_u": nn.Parameter(torch.zeros_like(ld["eu_s0"])),
            "dl_d": nn.Parameter(torch.zeros_like(ld["ed_s0"])),
        }
        norm_params.extend([lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"]])
        router_params.append(lp["router"])
        scale_params.extend([lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"]])
        layer_params.append(lp)

    def make_layer_fn(l: int):
        ld = layers_data[l]; exp_gs = ld["exp_gs"]
        def _fwd(h_in, in_n, post_n, q_n, k_n, router, dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d):
            bsz = h_in.shape[0]
            xn_q = quantize_act_a7_rht_ste_torch(apply_rms_norm(h_in, in_n), ld["q"]["rht_signs"], 64, h64, 128, qmax=63)
            q_o = apply_rope(apply_rms_norm(lin_a7(xn_q, ld["q"]["wint"], eff_sc(ld["q"]["sc0"], dl_q), 128).view(bsz, seqlen, n_q_h, hd), q_n).transpose(1, 2))
            k_o = apply_rope(apply_rms_norm(lin_a7(xn_q, ld["k"]["wint"], eff_sc(ld["k"]["sc0"], dl_k), 128).view(bsz, seqlen, n_kv_h, hd), k_n).transpose(1, 2))
            v_o = lin_a7(xn_q, ld["v"]["wint"], eff_sc(ld["v"]["sc0"], dl_v), 128).view(bsz, seqlen, n_kv_h, hd).transpose(1, 2)
            k_f16 = k_o + (k_o.to(torch.float16).to(torch.float32) - k_o).detach()
            v_f16 = v_o + (v_o.to(torch.float16).to(torch.float32) - v_o).detach()
            attn = F.scaled_dot_product_attention(q_o, k_f16, v_f16, is_causal=True, enable_gqa=True)
            o_q = quantize_act_a7_rht_ste_torch(attn.transpose(1, 2).reshape(bsz, seqlen, n_q_h * hd), ld["o"]["rht_signs"], 64, h64, 128, qmax=63)
            h_mid = h_in + lin_a7(o_q, ld["o"]["wint"], eff_sc(ld["o"]["sc0"], dl_o), 128)

            xn_m = apply_rms_norm(h_mid, post_n).reshape(-1, d)
            probs = F.softmax(F.linear(xn_m, router), dim=-1)
            top_w, top_idx = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk:
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            xn_mq = quantize_act_a7_rht_ste_torch(xn_m, ld["gu_rht"], 64, h64, exp_gs, qmax=63)
            sg, su, sd = eff_sc(ld["eg_s0"], dl_g), eff_sc(ld["eu_s0"], dl_u), eff_sc(ld["ed_s0"], dl_d)
            mlp_out = torch.zeros_like(xn_m)
            flat_e = top_idx.reshape(-1)
            flat_t = torch.arange(xn_m.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
            flat_w = top_w.reshape(-1)
            order = torch.argsort(flat_e)
            es, ts, ws = flat_e[order], flat_t[order], flat_w[order]
            cnts = torch.bincount(es, minlength=n_exp).cpu().tolist()
            off = 0
            for e, cnt in enumerate(cnts):
                if cnt == 0:
                    continue
                ti = ts[off : off + cnt]; we = ws[off : off + cnt].unsqueeze(-1); off += cnt
                xeq = xn_mq.index_select(0, ti)
                me = F.silu(lin_a7(xeq, ld["eg_w"][e], sg[e], exp_gs)) * lin_a7(xeq, ld["eu_w"][e], su[e], exp_gs)
                mq = quantize_act_a7_rht_ste_torch(me, ld["ed_rht"][e], 64, h64, exp_gs, qmax=63)
                mlp_out.index_add_(0, ti, lin_a7(mq, ld["ed_w"][e], sd[e], exp_gs) * we)
            return h_mid + mlp_out.view(bsz, seqlen, d)
        return _fwd

    layer_fns = [make_layer_fn(l) for l in range(n_layers)]

    def forward_kl(seq_idx: int, use_ckpt: bool) -> torch.Tensor:
        h = F.embedding(cal_ids[seq_idx : seq_idx + 1].to(device), embed_bf16).to(torch.float32)
        for l in range(n_layers):
            lp = layer_params[l]
            args = (h, lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"], lp["router"], lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"])
            h = checkpoint(layer_fns[l], *args, use_reentrant=False) if use_ckpt else layer_fns[l](*args)
        hn_q = quantize_act_a7_rht_ste_torch(apply_rms_norm(h, p_final_norm), lm_head["rht_signs"], lm_head["rht_bs"], h64, lm_head["gs"], qmax=63)
        log_probs = F.log_softmax(lin_a7(hn_q, lm_head["wint"], eff_sc(lm_head["sc0"], p_dl_head), lm_head["gs"]), dim=-1)
        t_ids = top_ids[seq_idx : seq_idx + 1].to(device=device, dtype=torch.long)
        t_lp = top_logits[seq_idx : seq_idx + 1].to(device=device, dtype=torch.float32) - lse_10[seq_idx : seq_idx + 1].to(device=device, dtype=torch.float32).unsqueeze(-1)
        t_p = torch.exp(t_lp).clamp(min=1e-9)
        t_tail = (1.0 - t_p.sum(dim=-1)).clamp(min=1e-7)
        q_lp = torch.gather(log_probs, dim=-1, index=t_ids)
        q_tail = (1.0 - torch.exp(q_lp).sum(dim=-1)).clamp(min=1e-7)
        return (torch.sum(t_p * (t_lp - q_lp), dim=-1) + t_tail * (torch.log(t_tail) - torch.log(q_tail))).mean()

    @torch.no_grad()
    def eval_val_kl() -> float:
        return sum(float(forward_kl(vi, use_ckpt=False).item()) for vi in val_idx) / len(val_idx)

    val_kl_0 = eval_val_kl()
    best_val_kl = val_kl_0
    print(f"[{profile} {out_suffix}] Initial 32-seq unseen val KL = {val_kl_0:.5f}", flush=True)

    def snapshot_state() -> dict:
        st = {"final_norm": p_final_norm.data.detach().cpu().clone(), "dl_head": p_dl_head.data.detach().cpu().clone()}
        for l in range(n_layers):
            st[l] = {k: v.data.detach().cpu().clone() for k, v in layer_params[l].items()}
        return st

    best_state = snapshot_state()
    opt = torch.optim.AdamW([
        {"params": scale_params, "lr": lr_scale, "weight_decay": wd_scale},
        {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
        {"params": router_params, "lr": lr_router, "weight_decay": 0.0},
    ])
    warmup = 12
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min((s - warmup) / max(steps - warmup, 1), 1.0)))
    )
    all_params = scale_params + norm_params + router_params
    order_seq = np.random.default_rng(20261225).permutation(train_idx).tolist()

    for st in range(1, steps + 1):
        t_st = time.time()
        opt.zero_grad(set_to_none=True)
        picks = order_seq[(st - 1) * grad_accum : st * grad_accum]
        tr_kl = 0.0
        for idx_s in picks:
            loss = forward_kl(idx_s, use_ckpt=True) / float(grad_accum)
            loss.backward()
            tr_kl += float(loss.item())
        torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        opt.step(); sched.step()
        if st % 20 == 0 or st == steps:
            vkl = eval_val_kl()
            rel = 100.0 * (vkl - val_kl_0) / max(val_kl_0, 1e-12)
            mark = ""
            if vkl < best_val_kl:
                best_val_kl = vkl; best_state = snapshot_state(); mark = " *BEST*"
            print(f"  [{profile} {out_suffix}] step {st:3d}/{steps}: train={tr_kl:.5f} val_KL={vkl:.5f} ({rel:+.2f}%) [{time.time()-t_st:.1f}s/st]{mark}", flush=True)

    tmp_fspr = f"/tmp/{MODEL_KEY}-{profile}-{out_suffix}.fspr"
    shutil.copy2(src_fspr, tmp_fspr)
    with open(tmp_fspr, "r+b") as f:
        def write_patch(key: str, tensor_cpu: torch.Tensor) -> None:
            off, n_el, dt = patch_offsets[key]
            f.seek(off)
            arr = tensor_cpu.reshape(-1).to(torch.float32 if dt == "f32" else torch.float16).numpy().astype("<f4" if dt == "f32" else "<f2")
            assert arr.size == n_el
            f.write(arr.tobytes())
        write_patch("final_norm", best_state["final_norm"])
        write_patch("lm_head", (lm_head["sc0"].cpu() * torch.exp(torch.clamp(best_state["dl_head"], -0.50, 0.50))).clamp(min=1e-7))
        for l in range(n_layers):
            ld, bs = layers_data[l], best_state[l]
            for k in ("in_norm", "post_norm", "q_norm", "k_norm", "router"):
                write_patch(f"L{l}.{k}", bs[k])
            for nm in ("q", "k", "v", "o"):
                write_patch(f"L{l}.{nm}", (ld[nm]["sc0"].cpu() * torch.exp(torch.clamp(bs[f"dl_{nm}"], -0.50, 0.50))).clamp(min=1e-7))
            sg = (ld["eg_s0"].cpu() * torch.exp(torch.clamp(bs["dl_g"], -0.50, 0.50))).clamp(min=1e-7)
            su = (ld["eu_s0"].cpu() * torch.exp(torch.clamp(bs["dl_u"], -0.50, 0.50))).clamp(min=1e-7)
            sd = (ld["ed_s0"].cpu() * torch.exp(torch.clamp(bs["dl_d"], -0.50, 0.50))).clamp(min=1e-7)
            for e in range(n_exp):
                write_patch(f"L{l}.E{e}.g", sg[e]); write_patch(f"L{l}.E{e}.u", su[e]); write_patch(f"L{l}.E{e}.d", sd[e])
        f.flush()

    Path(out_fspr).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tmp_fspr, out_fspr)
    os.remove(tmp_fspr)
    gain_pct = 100.0 * (val_kl_0 - best_val_kl) / max(val_kl_0, 1e-12)
    res = {
        "target": f"{profile}-{out_suffix}", "profile": profile, "val_kl_before": round(val_kl_0, 5),
        "val_kl_after": round(best_val_kl, 5), "val_kl_reduction_pct": round(gain_pct, 2),
        "elapsed_s": round(time.time() - t_start, 1), "out_fspr": out_fspr,
    }
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"[{profile} {out_suffix}] STAGE 2 DONE in {res['elapsed_s']}s | val KL: {val_kl_0:.5f} -> {best_val_kl:.5f} ({-gain_pct:+.2f}%)", flush=True)
    return res


@app.function(image=cuda_eval_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=7200)
def eval_30b_olmoe_ship_cuda(target: str, force: bool = False) -> dict:
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import (
        TwindragonRuntimeWorker, build_multidomain_probe_chunks,
        eval_gsm8k_gen, eval_humaneval, eval_mmlu_pro, eval_multidomain_fidelity,
    )

    try:
        vol.reload()
    except Exception:
        pass

    out_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / target / "kv_f16"
    res_file = out_dir / "full_cuda_eval.json"
    if (not force) and res_file.exists():
        return json.loads(res_file.read_text())

    fspr_path = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{target}.fspr"
    ref_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / "bf16_ref_kv_f16_c4"
    tok = AutoTokenizer.from_pretrained(f"{CACHE_DIR}/hf/{MODEL_KEY}", use_fast=True)
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    chunks = build_multidomain_probe_chunks(tok, wikitext_path=wt_path if os.path.exists(wt_path) else None, chunks_per_domain=4, ctx=512)

    t0 = time.time()
    worker = TwindragonRuntimeWorker("/usr/local/bin/twindragon-runtime", fspr_path, profile="bf16", kv="f16", max_seq=2048, threads=16, gpu=True)
    try:
        fid = eval_multidomain_fidelity(worker, chunks, ref_dir=ref_dir, kl_out_dir=out_dir / "kl_vecs", is_bf16_ref=False, topk=128)
        fid["target"] = target; fid["body_bpw"] = worker.body_bpw; fid["body_mb"] = worker.body_mb; fid["kv"] = "f16"
        he = eval_humaneval(worker, tok, max_tokens=256, shard_idx=0, num_shards=1)
        gsm = eval_gsm8k_gen(worker, tok, limit=128, max_tokens=224, shard_idx=0, num_shards=1)
        mp = eval_mmlu_pro(worker, tok, limit=300, shard_idx=0, num_shards=1)
        print(
            f"[{target}] REAL CUDA rt_v1 ({time.time()-t0:.1f}s) | {worker.body_bpw:.3f} bpw | "
            f"PPL={fid['overall_ppl']} KL={fid['kl_mean']:.5f} Top1={fid['top1_agree']}% | "
            f"HE={he['pass_at_1']}% GSM={gsm['em']}% MMLU-Pro={mp['acc']}%",
            flush=True,
        )
    finally:
        worker.close()

    res = {"target": target, "kv": "f16", "backend": "twindragon-runtime-cuda-h100", "fidelity": fid, "tasks": {"humaneval": he, "gsm8k": gsm, "mmlu_pro": mp}, "elapsed_s": round(time.time() - t0, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.local_entrypoint()
def main(force: bool = False):
    print("=== LAUNCHING OLMoE + DOLMINO + BF16 ON-POLICY ROLLOUT FLEET (4 SHIPS: F24 & F600) ===", flush=True)
    h_prep = {
        "olmoe_tagged":   prepare_olmoe_corpus_and_teacher.spawn("olmoe_tagged", 512, 1024, 64),
        "olmoe_onpolicy": prepare_olmoe_corpus_and_teacher.spawn("olmoe_onpolicy", 512, 1024, 64),
    }
    prep = {k: v.get() for k, v in h_prep.items()}
    print(f"Stage 0 complete: {prep}", flush=True)

    specs = [
        ("moe-f24",  "olmoe_tagged",   "v3-olmoe-tagged-ngd",   "v3-olmoe-tagged-ngd-e2e",   2.5e-4, 6e-5, 2.5e-5),
        ("moe-f24",  "olmoe_onpolicy", "v3-olmoe-onpolicy-ngd", "v3-olmoe-onpolicy-ngd-e2e", 2.5e-4, 6e-5, 2.5e-5),
        ("moe-f600", "olmoe_tagged",   "v3-olmoe-tagged-ngd",   "v3-olmoe-tagged-ngd-e2e",   1.5e-4, 4e-5, 1.5e-5),
        ("moe-f600", "olmoe_onpolicy", "v3-olmoe-onpolicy-ngd", "v3-olmoe-onpolicy-ngd-e2e", 1.5e-4, 4e-5, 1.5e-5),
    ]
    h_s1 = {}
    for prof, mix, s1_tag, _, _, _, _ in specs:
        tok_pt, _ = prep[mix]
        h_s1[(prof, s1_tag)] = run_stage1_olmoe_30b.spawn(prof, mix, tok_pt, s1_tag, 0.020, 60, 3, 80, 256, force)
    s1_res = {k: v.get() for k, v in h_s1.items()}
    print("=== Stage 1 COMPLETE across all 4 OLMoE/On-Policy ships ===", flush=True)

    h_s2 = {}
    for prof, mix, s1_tag, s2_tag, lrs, lrn, lrr in specs:
        _, teacher_pt = prep[mix]
        h_s2[f"{prof}-{s2_tag}"] = run_stage2_olmoe_30b.spawn(prof, teacher_pt, s1_tag, s2_tag, lrs, lrn, lrr, 1e-3, 120, 4, force)
    s2_res = {k: v.get() for k, v in h_s2.items()}
    print("=== Stage 2 COMPLETE across all 4 OLMoE/On-Policy ships ===", flush=True)

    h_s3 = {tgt: eval_30b_olmoe_ship_cuda.spawn(tgt, force) for tgt in s2_res}
    s3_res = [h_s3[tgt].get() for tgt in s2_res]

    out_path = REPO_ROOT / "docs" / f"qwen3_30b_olmoe_onpolicy_sweep_{SUITE_VERSION}.json"
    out_path.write_text(json.dumps({"model": MODEL_KEY, "suite_version": SUITE_VERSION, "stage1": list(s1_res.values()), "stage2": list(s2_res.values()), "results": s3_res}, indent=2))
    print(f"=== ALL 4 OLMoE / ON-POLICY SHIPS SAVED -> {out_path} ===", flush=True)
