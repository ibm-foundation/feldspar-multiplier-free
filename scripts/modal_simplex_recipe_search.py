#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Phase 1 Systematic 8-Pillar Modular Simplex + Scaling + Loss Recipe Search on Modal H100s
for `Qwen/Qwen3-30B-A3B` (`moe-f24` fast probe) -> Real-Engine CUDA `rt_v1`!

1. Builds an **8-pillar modular BF16 teacher pool** (`256 x 1024` per pillar = `2,048` unique seqs,
   `2.1M` tokens, zero eval leakage!) across 4 parallel H100s in ~8 min:
     Static OLMoE/Dolmino (5 pillars, 1x H100):
       - `olmoe_dclm`        : allenai/OLMoE-mix-0924 data/dclm
       - `olmoe_starcoder`   : allenai/OLMoE-mix-0924 data/starcoder
       - `olmoe_stem_wiki`   : 50% OLMoE pes2o + 25% OLMoE wiki + 25% FineWeb-Edu
       - `olmoe_math`        : 50% OLMoE open-web-math + 50% OLMoE algebraic-stack
       - `dolmino_qa_tagged` : 50% Dolmino StackExchange + 25% Flan + 25% SciQ (Qwen <|im_start|> tagged)
     Live BF16 Qwen3 On-Policy Rollouts (3 pillars, 3x H100 in parallel!):
       - `onpolicy_chat_qa`  : BF16 Qwen3 rollouts on StackExchange + Flan + SciQ + UltraChat prompts
       - `onpolicy_code`     : BF16 Qwen3 rollouts on Evol-Instruct-Code + Python-Alpaca prompts
       - `onpolicy_think_math`: BF16 Qwen3 <think> rollouts on OpenThoughts + non-GSM MetaMath prompts

2. Fans out **7 parallel H100 ships** on `moe-f24` (from `v2-bal-ngd` Stage 1) exploring:
     - Simplex corners: `uniform_480`, `onpolicy75_480`, `onpolicy100_480`, `know_broad_480`
     - Loss objective : `js_kl_480` (`0.5 * FwdKL + 0.5 * RevKL` GKD sharpness vs pure FwdKL)
     - 1-Epoch scaling: `onpolicy75_960` & `know_broad_960` (`960` strictly unique seqs = 240 steps x 4!)
   All validated on the EXACT SAME universal 32-seq balanced 8-pillar val set (`4` seqs/pillar)
   AND evaluated automatically on real-engine CUDA `twindragon-runtime eval-worker --gpu` (`rt_v1`)!

Usage:
  uvx modal run --detach scripts/modal_simplex_recipe_search.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-simplex-recipe-search-30b"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MODEL_KEY = "qwen3-30b-a3b"
SUITE_VERSION = "rt_v1"
REPO_ROOT = Path(__file__).resolve().parent.parent

PILLARS = [
    "olmoe_dclm",
    "olmoe_starcoder",
    "olmoe_stem_wiki",
    "olmoe_math",
    "dolmino_qa_tagged",
    "onpolicy_chat_qa",
    "onpolicy_code",
    "onpolicy_think_math",
]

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


def _fmt_qwen_chat(user: str, assistant: str) -> str:
    return (
        f"<|im_start|>user\n{user.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant.strip()}<|im_end|>\n"
    )


def _split_qa_text(txt: str) -> Optional[Tuple[str, str]]:
    s = txt.strip()
    if len(s) < 120:
        return None
    for sep in ("\n\nAnswer:", "\nAnswer:", "\n\nA:", "\nA:", "\n\n---\n\n", "\n\n\n"):
        if sep in s:
            q, a = s.split(sep, 1)
            if len(q.strip()) >= 30 and len(a.strip()) >= 30:
                return q.strip(), a.strip()
    qm = s.find("?")
    if 25 <= qm <= 600 and len(s) - qm >= 120:
        nl = s.find("\n\n", qm)
        cut = nl if (nl != -1 and nl <= 900) else qm + 1
        q, a = s[:cut].strip(), s[cut:].strip()
        if len(q) >= 25 and len(a) >= 60:
            return q, a
    return None


def _is_contaminated(txt: str) -> bool:
    low = txt[:400].lower()
    return ("natalia sold clips" in low) or ("humaneval" in low) or ("mbpp" in low)


def _cache_teacher_probes_for_tokens(model, cal_ids, out_pt: Path, topk: int = 64, label: str = ""):
    import torch

    n_seq, seqlen = cal_ids.shape
    t0 = time.time()
    top_ids = torch.empty((n_seq, seqlen, topk), dtype=torch.int32)
    top_logits = torch.empty((n_seq, seqlen, topk), dtype=torch.float16)
    lse_10 = torch.empty((n_seq, seqlen), dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, n_seq, 4):
            x = cal_ids[i : i + 4].cuda()
            logits = model(input_ids=x, use_cache=False).logits.to(torch.float32)
            tl, ti = torch.topk(logits, k=topk, dim=-1)
            l10 = torch.logsumexp(logits, dim=-1)
            top_ids[i : i + 4] = ti.to(torch.int32).cpu()
            top_logits[i : i + 4] = tl.to(torch.float16).cpu()
            lse_10[i : i + 4] = l10.cpu()
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"input_ids": cal_ids, "top_ids": top_ids, "top_logits": top_logits, "lse_10": lse_10},
        out_pt,
    )
    print(f"  [Pillar Teacher {label}] Saved {n_seq}x{seqlen} -> {out_pt} ({time.time()-t0:.1f}s)", flush=True)


# ============================================================================
# Stage 0A: Build 5 Static OLMoE/Dolmino Pillars (`256 x 1024` each) on 1x H100
# ============================================================================

@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=7200)
def build_static_pillars(n_per_pillar: int = 256, seqlen: int = 1024, topk: int = 64) -> Dict[str, str]:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        vol.reload()
    except Exception:
        pass

    static_names = ["olmoe_dclm", "olmoe_starcoder", "olmoe_stem_wiki", "olmoe_math", "dolmino_qa_tagged"]
    out_paths = {nm: Path(CACHE_DIR) / "pillar_pool" / f"{MODEL_KEY}__{nm}__{n_per_pillar}x{seqlen}_k{topk}.pt" for nm in static_names}
    if all(p.exists() for p in out_paths.values()):
        print("[cache hit] All 5 static pillar teacher pools exist!", flush=True)
        return {k: str(v) for k, v in out_paths.items()}

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    eos = tok.eos_token_id if tok.eos_token_id is not None else 151643

    def collect_toks(need: int, it_fn) -> List[int]:
        ids: List[int] = []
        for txt in it_fn():
            if not txt or len(txt) < 120 or _is_contaminated(txt):
                continue
            enc = tok(txt, add_special_tokens=False).input_ids
            if enc:
                ids.extend(enc)
                ids.append(eos)
            if len(ids) >= need:
                return ids[:need]
        raise RuntimeError(f"Stream exhausted at {len(ids)}/{need}")

    def it_olmoe(sub: str, skip_first: int = 1200):
        # Skip first docs already used by task-2493 so this pool has fresh unseen docs too!
        for idx, r in enumerate(load_dataset("allenai/OLMoE-mix-0924", data_dir=f"data/{sub}", split="train", streaming=True)):
            if idx < skip_first:
                continue
            yield r.get("text", "")

    def it_fineweb():
        for idx, r in enumerate(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)):
            if idx < 1500:
                continue
            yield r.get("text", "")

    def it_se():
        for idx, r in enumerate(load_dataset("allenai/dolmino-mix-1124", data_dir="data/stackexchange", split="train", streaming=True)):
            if idx < 1000:
                continue
            qa = _split_qa_text(r.get("text", ""))
            if qa:
                yield _fmt_qwen_chat(qa[0], qa[1])

    def it_flan():
        for idx, r in enumerate(load_dataset("allenai/dolmino-mix-1124", data_dir="data/flan", split="train", streaming=True)):
            if idx < 1000:
                continue
            qa = _split_qa_text(r.get("text", ""))
            if qa:
                yield _fmt_qwen_chat(qa[0], qa[1])

    def it_sciq():
        for r in load_dataset("allenai/sciq", split="train", streaming=True):
            q, ans, sup = r.get("question", ""), r.get("correct_answer", ""), r.get("support", "")
            if q and ans:
                body = f"{sup.strip()}\n\nAnswer: {ans.strip()}" if sup else f"Answer: {ans.strip()}"
                yield _fmt_qwen_chat(q, body)

    # Build tokens per pillar (only for missing ones)
    pillar_tokens: Dict[str, torch.Tensor] = {}
    need_total = n_per_pillar * seqlen

    if not out_paths["olmoe_dclm"].exists():
        print("[Static Pillar] Building olmoe_dclm...", flush=True)
        pillar_tokens["olmoe_dclm"] = torch.tensor(collect_toks(need_total, lambda: it_olmoe("dclm")), dtype=torch.long).view(n_per_pillar, seqlen)

    if not out_paths["olmoe_starcoder"].exists():
        print("[Static Pillar] Building olmoe_starcoder...", flush=True)
        pillar_tokens["olmoe_starcoder"] = torch.tensor(collect_toks(need_total, lambda: it_olmoe("starcoder")), dtype=torch.long).view(n_per_pillar, seqlen)

    if not out_paths["olmoe_stem_wiki"].exists():
        print("[Static Pillar] Building olmoe_stem_wiki...", flush=True)
        a = torch.tensor(collect_toks((n_per_pillar // 2) * seqlen, lambda: it_olmoe("pes2o", 400)), dtype=torch.long).view(n_per_pillar // 2, seqlen)
        b = torch.tensor(collect_toks((n_per_pillar // 4) * seqlen, lambda: it_olmoe("wiki", 400)), dtype=torch.long).view(n_per_pillar // 4, seqlen)
        c = torch.tensor(collect_toks((n_per_pillar - n_per_pillar // 2 - n_per_pillar // 4) * seqlen, it_fineweb), dtype=torch.long).view(-1, seqlen)
        # Interleave evenly
        seqs = []
        for k in range(max(len(a), len(b), len(c))):
            if k < len(a): seqs.append(a[k])
            if k < len(b): seqs.append(b[k])
            if k < len(c): seqs.append(c[k])
        pillar_tokens["olmoe_stem_wiki"] = torch.stack(seqs[:n_per_pillar], dim=0).contiguous()

    if not out_paths["olmoe_math"].exists():
        print("[Static Pillar] Building olmoe_math...", flush=True)
        a = torch.tensor(collect_toks((n_per_pillar // 2) * seqlen, lambda: it_olmoe("open-web-math", 400)), dtype=torch.long).view(n_per_pillar // 2, seqlen)
        b = torch.tensor(collect_toks((n_per_pillar - n_per_pillar // 2) * seqlen, lambda: it_olmoe("algebraic-stack", 200)), dtype=torch.long).view(-1, seqlen)
        seqs = []
        for k in range(max(len(a), len(b))):
            if k < len(a): seqs.append(a[k])
            if k < len(b): seqs.append(b[k])
        pillar_tokens["olmoe_math"] = torch.stack(seqs[:n_per_pillar], dim=0).contiguous()

    if not out_paths["dolmino_qa_tagged"].exists():
        print("[Static Pillar] Building dolmino_qa_tagged...", flush=True)
        a = torch.tensor(collect_toks((n_per_pillar // 2) * seqlen, it_se), dtype=torch.long).view(n_per_pillar // 2, seqlen)
        b = torch.tensor(collect_toks((n_per_pillar // 4) * seqlen, it_flan), dtype=torch.long).view(n_per_pillar // 4, seqlen)
        c = torch.tensor(collect_toks((n_per_pillar - n_per_pillar // 2 - n_per_pillar // 4) * seqlen, it_sciq), dtype=torch.long).view(-1, seqlen)
        seqs = []
        for k in range(max(len(a), len(b), len(c))):
            if k < len(a): seqs.append(a[k])
            if k < len(b): seqs.append(b[k])
            if k < len(c): seqs.append(c[k])
        pillar_tokens["dolmino_qa_tagged"] = torch.stack(seqs[:n_per_pillar], dim=0).contiguous()

    if pillar_tokens:
        print(f"[Static Pillars] Loading BF16 {hf_dir} to cache teacher probes for {list(pillar_tokens.keys())}...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda")
        model.eval()
        for nm, tids in pillar_tokens.items():
            _cache_teacher_probes_for_tokens(model, tids, out_paths[nm], topk=topk, label=nm)
        vol.commit()

    return {k: str(v) for k, v in out_paths.items()}


# ============================================================================
# Stage 0B: Build 1 Live BF16 On-Policy Pillar (`256 x 1024`) on 1x H100 (~6m!)
# ============================================================================

@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=7200)
def build_onpolicy_pillar(
    pillar_name: str,  # "onpolicy_chat_qa" | "onpolicy_code" | "onpolicy_think_math"
    n_per_pillar: int = 256,
    seqlen: int = 1024,
    topk: int = 64,
) -> str:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        vol.reload()
    except Exception:
        pass

    out_pt = Path(CACHE_DIR) / "pillar_pool" / f"{MODEL_KEY}__{pillar_name}__{n_per_pillar}x{seqlen}_k{topk}.pt"
    if out_pt.exists():
        print(f"[cache hit] On-policy pillar {pillar_name} already at {out_pt}", flush=True)
        return str(out_pt)

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def take_prompts(need: int, it_fn) -> List[str]:
        res: List[str] = []
        for p in it_fn():
            p = (p or "").strip()
            if 35 <= len(p) <= 1100 and not _is_contaminated(p):
                res.append(p)
            if len(res) >= need:
                return res
        return res

    # Need ~416 prompts x ~700 tok ≈ 290K tokens > 262,144 tokens (`256 x 1024`)!
    n_prompts = 448
    if pillar_name == "onpolicy_chat_qa":
        def p_se():
            for idx, r in enumerate(load_dataset("allenai/dolmino-mix-1124", data_dir="data/stackexchange", split="train", streaming=True)):
                if idx < 1500: continue
                qa = _split_qa_text(r.get("text", ""))
                if qa: yield qa[0]
        def p_flan():
            for idx, r in enumerate(load_dataset("allenai/dolmino-mix-1124", data_dir="data/flan", split="train", streaming=True)):
                if idx < 1500: continue
                qa = _split_qa_text(r.get("text", ""))
                if qa: yield qa[0]
        def p_sciq():
            for idx, r in enumerate(load_dataset("allenai/sciq", split="train", streaming=True)):
                if idx < 1200: continue
                q = r.get("question", "")
                if q: yield f"Explain the scientific answer to the following question clearly and concisely:\n{q}"
        def p_chat():
            for idx, r in enumerate(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)):
                if idx < 1500: continue
                ms = r.get("messages") or []
                if ms and ms[0].get("content"): yield ms[0]["content"]
        b1, b2, b3, b4 = take_prompts(120, p_se), take_prompts(112, p_flan), take_prompts(108, p_sciq), take_prompts(108, p_chat)
        prompts = [x for row in zip(b1, b2, b3, b4) for x in row]
    elif pillar_name == "onpolicy_code":
        def p_evol():
            for idx, r in enumerate(load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)):
                if idx < 1500: continue
                yield r.get("instruction", "")
        def p_py():
            for idx, r in enumerate(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)):
                if idx < 1500: continue
                yield r.get("instruction", "")
        b1, b2 = take_prompts(288, p_evol), take_prompts(160, p_py)
        prompts = []
        for k in range(max(len(b1), len(b2))):
            if k < len(b1): prompts.append(b1[k])
            if k < len(b2): prompts.append(b2[k])
    elif pillar_name == "onpolicy_think_math":
        def p_ot():
            for idx, r in enumerate(load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)):
                if idx < 1500: continue
                c = r.get("conversations") or []
                if c and c[0].get("value"): yield c[0]["value"]
        def p_math():
            for idx, r in enumerate(load_dataset("meta-math/MetaMathQA", split="train", streaming=True)):
                if idx < 1500: continue
                if "gsm" in str(r.get("type", "")).lower(): continue
                yield r.get("query", "")
        b1, b2 = take_prompts(256, p_ot), take_prompts(192, p_math)
        prompts = []
        for k in range(max(len(b1), len(b2))):
            if k < len(b1): prompts.append(b1[k])
            if k < len(b2): prompts.append(b2[k])
    else:
        raise ValueError(pillar_name)

    prompts = prompts[:n_prompts]
    print(f"[{pillar_name}] Loading BF16 {hf_dir} to generate {len(prompts)} ON-POLICY rollouts...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    need_toks = n_per_pillar * seqlen
    rollout_ids: List[int] = []
    bsz = 32
    t_gen = time.time()
    with torch.no_grad():
        for i in range(0, len(prompts), bsz):
            batch_p = prompts[i : i + bsz]
            formatted = [f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n" for p in batch_p]
            enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=448, add_special_tokens=False).to("cuda")
            gen = model.generate(
                **enc, max_new_tokens=680, do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True,
            )
            for b in range(gen.shape[0]):
                pad_n = int((enc["attention_mask"][b] == 0).sum().item())
                seq_ids = gen[b, pad_n:].tolist()
                while len(seq_ids) > 1 and seq_ids[-1] == tok.pad_token_id and seq_ids[-2] == tok.pad_token_id:
                    seq_ids.pop()
                rollout_ids.extend(seq_ids)
                rollout_ids.append(tok.eos_token_id if tok.eos_token_id is not None else 151645)
            print(f"  [{pillar_name}] {min(i+bsz, len(prompts))}/{len(prompts)} prompts -> {len(rollout_ids):,}/{need_toks:,} tok ({time.time()-t_gen:.1f}s)", flush=True)
            if len(rollout_ids) >= need_toks:
                break
    while len(rollout_ids) < need_toks:
        rollout_ids.extend(rollout_ids[: need_toks - len(rollout_ids)])
    cal_ids = torch.tensor(rollout_ids[:need_toks], dtype=torch.long).view(n_per_pillar, seqlen).contiguous()

    _cache_teacher_probes_for_tokens(model, cal_ids, out_pt, topk=topk, label=pillar_name)
    vol.commit()
    return str(out_pt)


# ============================================================================
# Stage 1: Simplex + Scaling (`480` vs `960` 1-epoch!) + Loss (`fwd` vs `js`)!
# ============================================================================

def _allocate_unique_counts(weights: Dict[str, float], total_n: int, cap: int = 232) -> Dict[str, int]:
    """Allocate `total_n` strictly unique training seqs across pillars respecting `cap` per pillar."""
    rem = total_n
    counts = {p: 0 for p in PILLARS}
    active = {p: max(0.0, float(weights.get(p, 0.0))) for p in PILLARS}
    while rem > 0:
        wsum = sum(v for p, v in active.items() if counts[p] < cap)
        if wsum <= 0.0:
            # Spread any tiny remainder across any under-cap pillars
            avail = [p for p in PILLARS if counts[p] < cap]
            for p in avail:
                if rem <= 0:
                    break
                counts[p] += 1
                rem -= 1
            break
        progressed = False
        for p in PILLARS:
            if counts[p] >= cap or active[p] <= 0.0:
                continue
            add = int(math.floor(rem * active[p] / wsum))
            add = min(add, cap - counts[p])
            if add > 0:
                counts[p] += add
                rem -= add
                progressed = True
        if not progressed:
            # Assign remaining 1-by-1 by largest fractional weight
            elig = sorted([p for p in PILLARS if counts[p] < cap and active[p] > 0.0], key=lambda x: -active[x])
            for p in elig:
                if rem <= 0:
                    break
                counts[p] += 1
                rem -= 1
    assert sum(counts.values()) == total_n
    return counts


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=14400)
def run_simplex_ship_e2e_30b(
    profile: str,
    src_suffix: str,
    out_suffix: str,
    pillar_paths: Dict[str, str],
    mix_weights: Dict[str, float],
    n_train_seqs: int = 480,
    loss_mode: str = "fwd_kl",  # "fwd_kl" or "js_kl"
    lr_scale: float = 2.5e-4,
    lr_norm: float = 6.0e-5,
    lr_router: float = 2.5e-5,
    wd_scale: float = 1e-3,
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
        print(f"[cache hit] Simplex ship {profile}/{out_suffix}", flush=True)
        return cached

    t_start = time.time()
    device = torch.device("cuda")
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)

    # Assemble universal 32-seq balanced 8-pillar val set (`0..3` from EVERY pillar!)
    # + strictly unique `n_train_seqs` training set drawn from indices `24..255` (`cap=232` per pillar)!
    alloc = _allocate_unique_counts(mix_weights, n_train_seqs, cap=232)
    val_ids_l, val_ti_l, val_tl_l, val_lse_l = [], [], [], []
    tr_ids_l, tr_ti_l, tr_tl_l, tr_lse_l = [], [], [], []
    for p in PILLARS:
        td = torch.load(pillar_paths[p], weights_only=True)
        # 4 val seqs per pillar -> 32 total universal val seqs!
        val_ids_l.append(td["input_ids"][0:4])
        val_ti_l.append(td["top_ids"][0:4])
        val_tl_l.append(td["top_logits"][0:4])
        val_lse_l.append(td["lse_10"][0:4])
        cnt = alloc[p]
        if cnt > 0:
            tr_ids_l.append(td["input_ids"][24 : 24 + cnt])
            tr_ti_l.append(td["top_ids"][24 : 24 + cnt])
            tr_tl_l.append(td["top_logits"][24 : 24 + cnt])
            tr_lse_l.append(td["lse_10"][24 : 24 + cnt])
        del td

    val_ids = torch.cat(val_ids_l, dim=0); val_ti = torch.cat(val_ti_l, dim=0)
    val_tl = torch.cat(val_tl_l, dim=0);   val_lse = torch.cat(val_lse_l, dim=0)
    tr_ids = torch.cat(tr_ids_l, dim=0);   tr_ti = torch.cat(tr_ti_l, dim=0)
    tr_tl = torch.cat(tr_tl_l, dim=0);     tr_lse = torch.cat(tr_lse_l, dim=0)
    seqlen = int(tr_ids.shape[1])
    steps = n_train_seqs // grad_accum

    print(
        f"[{profile} {out_suffix}] loss={loss_mode} n_train={n_train_seqs} ({steps} steps x {grad_accum}) "
        f"| alloc={alloc}",
        flush=True,
    )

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

    def forward_loss(ids_1, ti_1, tl_1, lse_1, use_ckpt: bool, mode: str) -> torch.Tensor:
        h = F.embedding(ids_1.to(device), embed_bf16).to(torch.float32)
        for l in range(n_layers):
            lp = layer_params[l]
            args = (h, lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"], lp["router"], lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"])
            h = checkpoint(layer_fns[l], *args, use_reentrant=False) if use_ckpt else layer_fns[l](*args)
        hn_q = quantize_act_a7_rht_ste_torch(apply_rms_norm(h, p_final_norm), lm_head["rht_signs"], lm_head["rht_bs"], h64, lm_head["gs"], qmax=63)
        log_probs = F.log_softmax(lin_a7(hn_q, lm_head["wint"], eff_sc(lm_head["sc0"], p_dl_head), lm_head["gs"]), dim=-1)

        t_ids = ti_1.to(device=device, dtype=torch.long)
        t_lp = (tl_1.to(device=device, dtype=torch.float32) - lse_1.to(device=device, dtype=torch.float32).unsqueeze(-1)).clamp(min=-20.0)
        t_p = torch.exp(t_lp).clamp(min=1e-9)
        t_tail = (1.0 - t_p.sum(dim=-1)).clamp(min=1e-7)

        q_lp = torch.gather(log_probs, dim=-1, index=t_ids).clamp(min=-25.0)
        q_p = torch.exp(q_lp).clamp(min=1e-9)
        q_tail = (1.0 - q_p.sum(dim=-1)).clamp(min=1e-7)

        fwd_kl = (torch.sum(t_p * (t_lp - q_lp), dim=-1) + t_tail * (torch.log(t_tail) - torch.log(q_tail))).mean()
        if mode == "fwd_kl":
            return fwd_kl
        # Symmetric Forward + Reverse KL (GKD / Jeffreys sharpness!)
        rev_kl = (torch.sum(q_p * (q_lp - t_lp), dim=-1) + q_tail * (torch.log(q_tail) - torch.log(t_tail))).mean()
        return 0.5 * (fwd_kl + rev_kl)

    @torch.no_grad()
    def eval_universal_val_kl() -> float:
        tot = 0.0
        for vi in range(val_ids.shape[0]):
            tot += float(forward_loss(val_ids[vi:vi+1], val_ti[vi:vi+1], val_tl[vi:vi+1], val_lse[vi:vi+1], use_ckpt=False, mode="fwd_kl").item())
        return tot / float(val_ids.shape[0])

    val_kl_0 = eval_universal_val_kl()
    best_val_kl = val_kl_0
    print(f"[{profile} {out_suffix}] Initial universal 32-seq 8-pillar val KL = {val_kl_0:.5f}", flush=True)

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
    warmup = max(12, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min((s - warmup) / max(steps - warmup, 1), 1.0)))
    )
    all_params = scale_params + norm_params + router_params
    order_seq = np.random.default_rng(20261226).permutation(n_train_seqs).tolist()

    eval_every = 30 if steps >= 200 else 20
    history = [{"step": 0, "val_kl": round(val_kl_0, 5)}]
    for st in range(1, steps + 1):
        t_st = time.time()
        opt.zero_grad(set_to_none=True)
        picks = order_seq[(st - 1) * grad_accum : st * grad_accum]
        tr_l = 0.0
        for idx_s in picks:
            loss = forward_loss(tr_ids[idx_s:idx_s+1], tr_ti[idx_s:idx_s+1], tr_tl[idx_s:idx_s+1], tr_lse[idx_s:idx_s+1], use_ckpt=True, mode=loss_mode) / float(grad_accum)
            loss.backward()
            tr_l += float(loss.item())
        torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        opt.step(); sched.step()
        if st % eval_every == 0 or st == steps:
            vkl = eval_universal_val_kl()
            rel = 100.0 * (vkl - val_kl_0) / max(val_kl_0, 1e-12)
            mark = ""
            if vkl < best_val_kl:
                best_val_kl = vkl; best_state = snapshot_state(); mark = " *BEST*"
            history.append({"step": st, "train": round(tr_l, 5), "val_kl": round(vkl, 5)})
            print(f"  [{profile} {out_suffix}] step {st:3d}/{steps}: train={tr_l:.5f} univ_val_KL={vkl:.5f} ({rel:+.2f}%) [{time.time()-t_st:.1f}s/st]{mark}", flush=True)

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
        "target": f"{profile}-{out_suffix}", "profile": profile, "loss_mode": loss_mode,
        "n_train_seqs": n_train_seqs, "alloc": alloc,
        "val_kl_before": round(val_kl_0, 5), "val_kl_after": round(best_val_kl, 5),
        "val_kl_reduction_pct": round(gain_pct, 2), "elapsed_s": round(time.time() - t_start, 1),
        "history": history, "out_fspr": out_fspr,
    }
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"[{profile} {out_suffix}] DONE in {res['elapsed_s']}s | univ_val_KL: {val_kl_0:.5f} -> {best_val_kl:.5f} ({-gain_pct:+.2f}%)", flush=True)
    return res


@app.function(image=cuda_eval_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=7200)
def eval_simplex_ship_cuda(target: str, force: bool = False) -> dict:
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
    print("=== LAUNCHING 8-PILLAR MODULAR SIMPLEX + SCALING + LOSS RECIPE SEARCH (7 SHIPS ON 30B moe-f24) ===", flush=True)

    # Stage 0: Build all 8 modular pillars across 4 parallel H100s (~8 min wall clock!)
    h_stat = build_static_pillars.spawn(256, 1024, 64)
    h_op1 = build_onpolicy_pillar.spawn("onpolicy_chat_qa", 256, 1024, 64)
    h_op2 = build_onpolicy_pillar.spawn("onpolicy_code", 256, 1024, 64)
    h_op3 = build_onpolicy_pillar.spawn("onpolicy_think_math", 256, 1024, 64)

    pillar_paths = dict(h_stat.get())
    pillar_paths["onpolicy_chat_qa"] = h_op1.get()
    pillar_paths["onpolicy_code"] = h_op2.get()
    pillar_paths["onpolicy_think_math"] = h_op3.get()
    print(f"=== Stage 0 COMPLETE: 8-pillar modular pool ready ({len(pillar_paths)} pillars) ===", flush=True)

    # 7 Simplex + Scaling + Loss ships starting from our verified Null-Space GD Stage 1 (`v2-bal-ngd`)!
    w_uniform = {p: 1.0 / 8.0 for p in PILLARS}
    w_op75 = {
        "olmoe_dclm": 0.0625, "olmoe_starcoder": 0.0625, "olmoe_stem_wiki": 0.0625, "olmoe_math": 0.0625,
        "dolmino_qa_tagged": 0.0,
        "onpolicy_chat_qa": 0.25, "onpolicy_code": 0.25, "onpolicy_think_math": 0.25,
    }
    w_op100 = {
        "olmoe_dclm": 0.0, "olmoe_starcoder": 0.0, "olmoe_stem_wiki": 0.0, "olmoe_math": 0.0,
        "dolmino_qa_tagged": 0.0,
        "onpolicy_chat_qa": 0.34, "onpolicy_code": 0.33, "onpolicy_think_math": 0.33,
    }
    w_know_broad = {
        "olmoe_dclm": 0.10, "olmoe_starcoder": 0.05, "olmoe_stem_wiki": 0.20, "olmoe_math": 0.05,
        "dolmino_qa_tagged": 0.15,
        "onpolicy_chat_qa": 0.18, "onpolicy_code": 0.14, "onpolicy_think_math": 0.13,
    }

    ships = [
        # (out_suffix, weights, n_train_seqs, loss_mode)
        ("sim-uniform-480",    w_uniform,    480, "fwd_kl"),
        ("sim-onpolicy75-480", w_op75,       480, "fwd_kl"),
        ("sim-onpolicy100-480",w_op100,      480, "fwd_kl"),
        ("sim-knowbroad-480",  w_know_broad, 480, "fwd_kl"),
        ("sim-jskl-op75-480",  w_op75,       480, "js_kl"),
        ("sim-onpolicy75-960", w_op75,       960, "fwd_kl"),
        ("sim-knowbroad-960",  w_know_broad, 960, "fwd_kl"),
    ]

    h_e2e = {}
    for suf, w, n_tr, lmode in ships:
        h_e2e[f"moe-f24-{suf}"] = run_simplex_ship_e2e_30b.spawn(
            "moe-f24", "v2-bal-ngd", suf, pillar_paths, w, n_tr, lmode, 2.5e-4, 6.0e-5, 2.5e-5, 1e-3, 4, force
        )
    e2e_res = {k: v.get() for k, v in h_e2e.items()}
    print("=== Stage 1 COMPLETE across all 7 simplex/scaling/loss ships ===", flush=True)

    h_ev = {tgt: eval_simplex_ship_cuda.spawn(tgt, force) for tgt in e2e_res}
    ev_res = [h_ev[tgt].get() for tgt in e2e_res]

    out_path = REPO_ROOT / "docs" / f"qwen3_30b_simplex_recipe_search_{SUITE_VERSION}.json"
    out_path.write_text(json.dumps({
        "model": MODEL_KEY, "suite_version": SUITE_VERSION,
        "e2e": list(e2e_res.values()), "results": ev_res,
    }, indent=2))
    print(f"=== ALL 7 SIMPLEX SHIPS EVALUATED & SAVED -> {out_path} ===", flush=True)
