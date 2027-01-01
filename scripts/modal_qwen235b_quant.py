#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Best-Recipe Quantization Pipeline for `Qwen/Qwen3-235B-A22B-Instruct-2507` on Modal.com!

94 layers, d=4096, moe_intermediate=1536, 128 experts (top-8), 64Q/4KV (hd=128), ~470 GB BF16.
Streams 1 layer (~5.0 GB BF16) at a time from safetensors so Stage 0 and Stage 1 run on a
SINGLE H100-80GB GPU, and Stage 2 keeps Hurwitz D_4^* codes PACKED on 2x H200-141GB (282 GB)
unpacking 1 gradient-checkpointed layer at a time!

Stages (all resumable & cached on Modal Volume `feldspar-moe-cache`):
  Stage 0 (`prepare`): 1x H100-80GB
    - Downloads `Qwen/Qwen3-235B-A22B-Instruct-2507` via `hf_transfer`
    - Single streaming pass over all 94 layers producing BOTH:
      (a) Exact BF16 top-64 + tail teacher probes on 128x1024 balanced 4-pillar mixed cal corpus
      (b) Exact `twindragon-runtime` binary `.bin` BF16 eval reference probes on 4 held-out domains
          (WikiText-2, C4 val, GSM8K text, MBPP code; 4x512 chunks each, top-128 + tail)
  Stage 1 (`blockwise`): 1x H100-80GB per profile (fanned out in parallel for moe-h23, moe-h3)
    - Layer-by-layer streaming sequential error-compensated Blockwise `A7` PTQ:
      128x2048 full-rank Hessians (4x d=4096 per expert) + GQA VO & SwiGLU column gauges +
      Gauge Descent v2 (60 steps) + LDLQ + 2-sweep Exact 4D Hurwitz CD +
      Differentiable Blockwise `A7` scale/norm/router alignment (40 steps, strict val gate)
    - Layer-level checkpointing every 16 layers -> assembles native `.fspr` v3
  Stage 2 (`e2e`): 2x H200-141GB per profile (fanned out in parallel for moe-h23, moe-h3)
    - Full 94-layer End-to-End Real-`A7` Teacher KL Distillation (`KL(p_BF16 || p_student_A7)`)
      over ALL continuous `.fspr` parameters (FP16 group_scales via STE, FP32 norms, 94 routers)
      using 2-GPU pipeline split (`L0..46` on cuda:0, `L47..93 + lm_head` on cuda:1) with
      packed GPU Hurwitz codes + on-the-fly unpack inside gradient-checkpointed layers!
    - Byte-exact patches `.fspr` v3 checkpoint (zero re-packing!)

Usage:
  uvx modal run --detach scripts/modal_qwen235b_quant.py --stage all --profiles moe-h23,moe-h3
  uvx modal run --detach scripts/modal_qwen235b_quant.py --stage prepare
  uvx modal run --detach scripts/modal_qwen235b_quant.py --stage blockwise --profiles moe-h23,moe-h3
  uvx modal run --detach scripts/modal_qwen235b_quant.py --stage e2e --profiles moe-h23,moe-h3
"""

from __future__ import annotations

import gc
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

APP_NAME = "twindragon-qwen235b-quant"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

HF_REPO = "Qwen/Qwen3-235B-A22B-Instruct-2507"
MODEL_KEY = "qwen3-235b-a22b-instruct-2507"
SUITE_VERSION = "rt_v1"

# (attn_k, head_k, exp_gu_k, exp_dn_k, exp_gs) — matches modal_blockwise_a7.py & twindragon-runtime!
PROFILES: Dict[str, Tuple[int, int, int, int, int]] = {
    "moe-h34": (5, 5, 3, 4, 128),  # ~3.77 bpw (~111 GB)
    "moe-h3": (5, 5, 3, 3, 128),   # ~3.45 bpw (~101 GB)
    "moe-h23": (5, 5, 2, 3, 128),  # ~2.80 bpw (~82 GB)
    "moe-h2": (5, 5, 2, 2, 128),   # ~2.48 bpw (~73 GB — fits on 1x 80GB H100 / 96GB Mac!)
    "moe-f600": (5, 5, 60, 60, 128),  # ~2.24 bpw (~63 GB — byte-aligned 600-cell, fits 1x 80GB H100!)
    "moe-h12": (5, 5, 1, 2, 128),  # ~1.83 bpw (~54 GB — fits on 64GB MacBook Pro!)
    "moe-f24": (5, 5, 24, 24, 128),   # ~1.75 bpw (~49 GB — 24-cell Dual-24, fits 64GB MacBook Pro!)
    "moe-h1": (5, 5, 1, 1, 128),   # ~1.51 bpw (~44 GB — fits on 1x 48GB GPU / 64GB Mac!)
}

E2E_LR_BY_PROFILE: Dict[str, Tuple[float, float, float]] = {
    # (lr_scale, lr_norm, lr_router) — tuned from 30B saturation sweep!
    "moe-h1": (3.5e-4, 7e-5, 3e-5),
    "moe-f24": (3.5e-4, 7e-5, 3e-5),
    "moe-h12": (2.5e-4, 5e-5, 2.2e-5),
    "moe-f600": (2.2e-4, 5.5e-5, 2.2e-5),
    "moe-h2": (2.2e-4, 5.5e-5, 2.2e-5),
    "moe-h23": (1.8e-4, 4.5e-5, 1.8e-5),
    "moe-h3": (9e-5, 2.2e-5, 9e-6),
    "moe-h34": (5e-5, 1.2e-5, 6e-6),
}

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub[hf_transfer]>=0.25.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/python")
)

app = modal.App(APP_NAME, image=gpu_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ---------------------------------------------------------------------------
# Shared Helpers: Streaming Safetensors Loader + Exact Qwen3-MoE BF16 Layer
# ---------------------------------------------------------------------------


class SafetensorsIndex:
    """Memory-lean streaming tensor loader reading ONLY needed shards per layer."""

    def __init__(self, hf_dir: str):
        self.hf_dir = Path(hf_dir)
        idx_path = self.hf_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text())
            self.weight_map: Dict[str, str] = idx["weight_map"]
        else:
            single = self.hf_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No safetensors index or single file in {hf_dir}")
            from safetensors import safe_open
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def load_tensors(self, keys: List[str], device: str = "cuda") -> Dict[str, "torch.Tensor"]:
        from safetensors import safe_open

        by_shard: Dict[str, List[str]] = {}
        for k in keys:
            sh = self.weight_map[k]
            by_shard.setdefault(sh, []).append(k)

        out: Dict[str, "torch.Tensor"] = {}
        for sh, sh_keys in by_shard.items():
            with safe_open(str(self.hf_dir / sh), framework="pt", device=device) as f:
                for k in sh_keys:
                    out[k] = f.get_tensor(k)
        return out

    def load_layer(self, l: int, n_exp: int, device: str = "cuda") -> dict:
        """Load all BF16/FP32 weights for Qwen3-MoE layer `l` directly onto `device`."""
        import torch

        p = f"model.layers.{l}"
        base_keys = [
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.mlp.gate.weight",
        ]
        fused_gu_key = f"{p}.mlp.experts.gate_up_proj"
        fused_dn_key = f"{p}.mlp.experts.down_proj"
        is_fused = self.has_key(fused_gu_key) and self.has_key(fused_dn_key)

        if is_fused:
            keys = base_keys + [fused_gu_key, fused_dn_key]
            ts = self.load_tensors(keys, device=device)
            w_gu = ts[fused_gu_key].to(torch.bfloat16)  # [E, 2*ri, d]
            w_dn = ts[fused_dn_key].to(torch.bfloat16)  # [E, d, ri]
        else:
            exp_keys: List[str] = []
            for e in range(n_exp):
                ep = f"{p}.mlp.experts.{e}"
                exp_keys.append(f"{ep}.gate_proj.weight")
                exp_keys.append(f"{ep}.up_proj.weight")
                exp_keys.append(f"{ep}.down_proj.weight")
            ts = self.load_tensors(base_keys + exp_keys, device=device)
            # Stack into compact [E, 2*ri, d] and [E, d, ri] BF16 tensors
            g0 = ts[f"{p}.mlp.experts.0.gate_proj.weight"]
            ri, d = g0.shape
            w_gu = torch.empty((n_exp, 2 * ri, d), device=device, dtype=torch.bfloat16)
            w_dn = torch.empty((n_exp, d, ri), device=device, dtype=torch.bfloat16)
            for e in range(n_exp):
                ep = f"{p}.mlp.experts.{e}"
                w_gu[e, :ri, :] = ts.pop(f"{ep}.gate_proj.weight").to(torch.bfloat16)
                w_gu[e, ri:, :] = ts.pop(f"{ep}.up_proj.weight").to(torch.bfloat16)
                w_dn[e, :, :] = ts.pop(f"{ep}.down_proj.weight").to(torch.bfloat16)

        return {
            "in_norm": ts[f"{p}.input_layernorm.weight"].to(torch.float32),
            "post_norm": ts[f"{p}.post_attention_layernorm.weight"].to(torch.float32),
            "q_norm": ts[f"{p}.self_attn.q_norm.weight"].to(torch.float32),
            "k_norm": ts[f"{p}.self_attn.k_norm.weight"].to(torch.float32),
            "w_q": ts[f"{p}.self_attn.q_proj.weight"].to(torch.bfloat16),
            "w_k": ts[f"{p}.self_attn.k_proj.weight"].to(torch.bfloat16),
            "w_v": ts[f"{p}.self_attn.v_proj.weight"].to(torch.bfloat16),
            "w_o": ts[f"{p}.self_attn.o_proj.weight"].to(torch.bfloat16),
            "w_router": ts[f"{p}.mlp.gate.weight"].to(torch.float32),
            "w_gu": w_gu,  # [E, 2*ri, d] bf16
            "w_dn": w_dn,  # [E, d, ri] bf16
        }


def _make_rope_tables(seqlen: int, hd: int, rope_theta: float, device):
    import torch

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    pos_t = torch.arange(seqlen, device=device, dtype=torch.float32)
    freqs = torch.outer(pos_t, inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    return emb_f.cos().view(1, 1, seqlen, hd), emb_f.sin().view(1, 1, seqlen, hd)


def _rms_norm_f32(x, w, eps: float):
    import torch

    xf = x.to(torch.float32)
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w


def _apply_rope(x, cos, sin):
    import torch

    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin


def _bf16_layer_forward(
    x_bf16,
    lw: dict,
    rope_cos,
    rope_sin,
    n_q_h: int,
    n_kv_h: int,
    hd: int,
    top_k: int,
    norm_topk: bool,
    eps: float,
    return_router: bool = False,
):
    """Exact HF Qwen3-MoE BF16 layer forward (zero transformers model RAM needed)."""
    import torch
    import torch.nn.functional as F

    bsz, seqlen, d = x_bf16.shape
    xn = _rms_norm_f32(x_bf16, lw["in_norm"], eps).to(torch.bfloat16)
    q = F.linear(xn, lw["w_q"]).view(bsz, seqlen, n_q_h, hd)
    k = F.linear(xn, lw["w_k"]).view(bsz, seqlen, n_kv_h, hd)
    v = F.linear(xn, lw["w_v"]).view(bsz, seqlen, n_kv_h, hd)

    q = _apply_rope(_rms_norm_f32(q, lw["q_norm"], eps).transpose(1, 2), rope_cos, rope_sin).to(torch.bfloat16)
    k = _apply_rope(_rms_norm_f32(k, lw["k_norm"], eps).transpose(1, 2), rope_cos, rope_sin).to(torch.bfloat16)
    v = v.transpose(1, 2)

    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    attn_flat = attn.transpose(1, 2).reshape(bsz, seqlen, n_q_h * hd)
    h_mid = x_bf16 + F.linear(attn_flat, lw["w_o"])

    xn_m_f32 = _rms_norm_f32(h_mid, lw["post_norm"], eps).reshape(-1, d)
    r_log = F.linear(xn_m_f32, lw["w_router"])
    probs = F.softmax(r_log, dim=-1)
    tw, tidx = torch.topk(probs, k=top_k, dim=-1)
    if norm_topk:
        tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    xn_m = xn_m_f32.to(torch.bfloat16)
    w_gu = lw["w_gu"]
    w_dn = lw["w_dn"]
    n_exp = w_gu.shape[0]
    ri = w_gu.shape[1] // 2

    mlp_out = torch.zeros((xn_m.shape[0], d), device=x_bf16.device, dtype=torch.float32)
    flat_e = tidx.reshape(-1)
    flat_t = torch.arange(xn_m.shape[0], device=x_bf16.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    flat_w = tw.reshape(-1)
    ord_e = torch.argsort(flat_e)
    es, ts, ws = flat_e[ord_e], flat_t[ord_e], flat_w[ord_e]
    cnts = torch.bincount(es, minlength=n_exp).cpu().tolist()
    off = 0
    for e, cnt in enumerate(cnts):
        if cnt == 0:
            continue
        ti = ts[off : off + cnt]
        we = ws[off : off + cnt].unsqueeze(-1)
        off += cnt
        xe = xn_m.index_select(0, ti)
        gu = F.linear(xe, w_gu[e])
        mid = F.silu(gu[:, :ri].to(torch.float32)).to(torch.bfloat16) * gu[:, ri:]
        de = F.linear(mid, w_dn[e]).to(torch.float32)
        mlp_out.index_add_(0, ti, de * we)

    y = (h_mid.to(torch.float32) + mlp_out.view(bsz, seqlen, d)).to(torch.bfloat16)
    if return_router:
        return y, r_log.view(bsz, seqlen, n_exp)
    return y


def _ensure_hf_downloaded(hf_dir: str) -> None:
    from huggingface_hub import snapshot_download

    cfg_path = Path(hf_dir) / "config.json"
    idx_path = Path(hf_dir) / "model.safetensors.index.json"
    if cfg_path.exists() and idx_path.exists():
        idx = json.loads(idx_path.read_text())
        needed = set(idx["weight_map"].values())
        missing = [s for s in needed if not (Path(hf_dir) / s).exists()]
        if not missing:
            print(f"[cache hit] All {len(needed)} safetensors shards already in {hf_dir}", flush=True)
            return
        print(f"[resume download] {len(missing)}/{len(needed)} shards remaining...", flush=True)

    t0 = time.time()
    print(f"[download] Fetching {HF_REPO} -> {hf_dir} (hf_transfer enabled)...", flush=True)
    os.makedirs(hf_dir, exist_ok=True)
    snapshot_download(
        repo_id=HF_REPO,
        local_dir=hf_dir,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "original/*"],
    )
    vol.commit()
    print(f"[download] Finished {HF_REPO} in {time.time() - t0:.1f}s", flush=True)


def _load_or_build_mixed_tokens(hf_dir: str, cal_samples: int = 128, cal_seqlen: int = 2048):
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    # Qwen3-235B-A22B-Instruct-2507 shares Qwen3's exact 151,936-token BPE vocabulary
    cache_pt = Path(CACHE_DIR) / f"mixed_cal_tokens_qwen3_{cal_samples}x{cal_seqlen}.pt"
    if cache_pt.exists():
        toks = torch.load(cache_pt, weights_only=True)
        if toks.shape == (cal_samples, cal_seqlen):
            print(f"[cache hit] Mixed cal tokens: {cache_pt} {tuple(toks.shape)}", flush=True)
            return toks

    print(f"[mixed-cal] Building {cal_samples}x{cal_seqlen} 4-pillar train-only tokens...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    def collect_stream(ds_iter, text_fn, n_seqs: int, label: str) -> List[List[int]]:
        need = n_seqs * cal_seqlen
        buf: List[int] = []
        for row in ds_iter:
            txt = text_fn(row)
            if not txt or len(txt) < 120:
                continue
            buf.extend(tok(txt, add_special_tokens=False).input_ids)
            if len(buf) >= need:
                break
        seqs = [buf[i * cal_seqlen : (i + 1) * cal_seqlen] for i in range(n_seqs)]
        print(f"  [{label}] {len(seqs)}x{cal_seqlen}", flush=True)
        return seqs

    n_c4 = cal_samples // 4
    n_code = cal_samples // 4
    n_reason = cal_samples // 4
    n_math = cal_samples // 8
    n_chat = cal_samples - n_c4 - n_code - n_reason - n_math

    s_c4 = collect_stream(load_dataset("allenai/c4", "en", split="train", streaming=True), lambda r: r.get("text", ""), n_c4, "c4")
    s_code = collect_stream(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True),
                            lambda r: f"### Instruction:\n{r.get('instruction','')}\n\n### Solution:\n```python\n{r.get('output','')}\n```\n", n_code, "code")
    def _ot_text(r):
        conv = r.get("conversations") or []
        if conv:
            return "\n\n".join(f"<{m.get('from','msg')}>\n{m.get('value','')}" for m in conv)
        return f"Question: {r.get('problem','')}\n<think>\n{r.get('deepseek_reasoning','')}\n</think>\n{r.get('deepseek_solution','')}"
    s_reason = collect_stream(load_dataset("open-thoughts/OpenThoughts-114k", "default", split="train", streaming=True), _ot_text, n_reason, "reason")
    s_math = collect_stream(load_dataset("meta-math/MetaMathQA", split="train", streaming=True),
                            lambda r: f"Question: {r.get('query','')}\nAnswer: {r.get('response','')}\n", n_math, "math")
    def _chat_text(r):
        msgs = r.get("messages") or []
        return "\n".join(f"{m.get('role','')}: {m.get('content','')}" for m in msgs)
    s_chat = collect_stream(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True), _chat_text, n_chat, "chat")

    buckets = [s_c4, s_code, s_reason, s_math, s_chat]
    interleaved: List[List[int]] = []
    ptrs = [0] * len(buckets)
    while len(interleaved) < cal_samples:
        for bi, b in enumerate(buckets):
            if ptrs[bi] < len(b) and len(interleaved) < cal_samples:
                interleaved.append(b[ptrs[bi]])
                ptrs[bi] += 1
    all_t = torch.tensor(interleaved, dtype=torch.long)
    torch.save(all_t, cache_pt)
    vol.commit()
    return all_t


# ---------------------------------------------------------------------------
# Stage 0: Download + Single Streaming Pass for BOTH E2E Teacher & Eval Probes
# ---------------------------------------------------------------------------


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=14400)
def prepare_235b_teacher_and_eval_probes(
    n_seq: int = 128,
    e2e_seqlen: int = 1024,
    teacher_topk: int = 64,
    eval_chunks_per_domain: int = 4,
    eval_ctx: int = 512,
    eval_topk: int = 128,
    force: bool = False,
) -> dict:
    """
    Download 235B safetensors + run ONE streaming 94-layer BF16 pass on 1x H100-80GB to produce:
      1. Exact top-64 + tail teacher probes for Stage 2 E2E KL distillation (128x1024 mixed)
      2. Exact `twindragon-runtime` binary `.bin` BF16 eval reference probes for 4 held-out domains!
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/python")
    from twindragon_eval_driver import build_multidomain_probe_chunks

    try:
        vol.reload()
    except Exception:
        pass

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    _ensure_hf_downloaded(hf_dir)

    teacher_pt = Path(CACHE_DIR) / f"e2e_teacher_{MODEL_KEY}_mixed_{n_seq}x{e2e_seqlen}_k{teacher_topk}.pt"
    eval_ref_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / f"bf16_ref_kv_f16_c{eval_chunks_per_domain}"
    eval_fid_file = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / "bf16" / "kv_f16" / "fidelity.json"

    need_teacher = force or (not teacher_pt.exists())
    need_eval = force or (not eval_fid_file.exists()) or (not (eval_ref_dir / "wikitext2_00.bin").exists())
    if (not need_teacher) and (not need_eval):
        print(f"[cache hit] Stage 0 teacher & BF16 eval probes already exist!", flush=True)
        return {"teacher_pt": str(teacher_pt), "eval_ref_dir": str(eval_ref_dir), "cached": True}

    t0 = time.time()
    device = torch.device("cuda")
    cfg = json.loads((Path(hf_dir) / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    d = int(cfg["hidden_size"])
    n_q_h = int(cfg["num_attention_heads"])
    n_kv_h = int(cfg["num_key_value_heads"])
    hd = int(cfg.get("head_dim", d // n_q_h))
    n_exp = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 5_000_000.0))

    print(
        f"[Stage 0] {MODEL_KEY}: {n_layers}L d={d} Q={n_q_h} KV={n_kv_h} hd={hd} "
        f"E={n_exp} top{top_k} rope_theta={rope_theta}",
        flush=True,
    )

    # Prepare input token tensors
    cal_ids = _load_or_build_mixed_tokens(hf_dir, n_seq, 2048)[:, :e2e_seqlen].contiguous() if need_teacher else None

    eval_meta: List[Tuple[str, int, List[int]]] = []
    eval_ids = None
    if need_eval:
        tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
        wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
        chunks_by_dom = build_multidomain_probe_chunks(
            tok, wikitext_path=wt_path if os.path.exists(wt_path) else None,
            chunks_per_domain=eval_chunks_per_domain, ctx=eval_ctx,
        )
        rows = []
        for dom, clist in chunks_by_dom.items():
            for ci, ch in enumerate(clist):
                eval_meta.append((dom, ci, ch))
                rows.append(ch[:-1])  # length eval_ctx - 1 (matches prefill_collect_hn on toks[..n-1])
        eval_ids = torch.tensor(rows, dtype=torch.long)  # [16, 511]

    loader = SafetensorsIndex(hf_dir)

    # Initial embeddings
    with torch.no_grad():
        emb_w = loader.load_tensors(["model.embed_tokens.weight"], device="cuda")["model.embed_tokens.weight"].to(torch.bfloat16)
        h_cal = None
        if cal_ids is not None:
            h_cal = torch.empty((n_seq, e2e_seqlen, d), dtype=torch.bfloat16)
            for i in range(0, n_seq, 4):
                h_cal[i : i + 4] = F.embedding(cal_ids[i : i + 4].to(device), emb_w).cpu()
        h_eval = None
        if eval_ids is not None:
            h_eval = F.embedding(eval_ids.to(device), emb_w).cpu()
        del emb_w
        torch.cuda.empty_cache()

    cos_cal, sin_cal = _make_rope_tables(e2e_seqlen, hd, rope_theta, device)
    cos_ev, sin_ev = _make_rope_tables(eval_ctx - 1, hd, rope_theta, device)

    # Stream through all 94 layers (1 layer = ~5 GB VRAM!)
    with torch.no_grad():
        for l in range(n_layers):
            tl = time.time()
            lw = loader.load_layer(l, n_exp, device="cuda")
            if h_cal is not None:
                for i in range(0, n_seq, 4):
                    x = h_cal[i : i + 4].to(device)
                    h_cal[i : i + 4] = _bf16_layer_forward(
                        x, lw, cos_cal, sin_cal, n_q_h, n_kv_h, hd, top_k, norm_topk, eps
                    ).cpu()
            if h_eval is not None:
                for i in range(0, h_eval.shape[0], 4):
                    x = h_eval[i : i + 4].to(device)
                    h_eval[i : i + 4] = _bf16_layer_forward(
                        x, lw, cos_ev, sin_ev, n_q_h, n_kv_h, hd, top_k, norm_topk, eps
                    ).cpu()
            del lw
            if (l + 1) % 10 == 0 or l == 0 or (l + 1) == n_layers:
                print(
                    f"  [Stage 0 BF16 stream] L{l:02d}/{n_layers-1} ({time.time()-tl:.1f}s, "
                    f"elapsed={time.time()-t0:.0f}s)",
                    flush=True,
                )

        # Final norm + lm_head
        tail_ts = loader.load_tensors(["model.norm.weight", "lm_head.weight"], device="cuda")
        final_norm = tail_ts["model.norm.weight"].to(torch.float32)
        lm_head_w = tail_ts["lm_head.weight"].to(torch.bfloat16)

        if h_cal is not None:
            top_ids = torch.empty((n_seq, e2e_seqlen, teacher_topk), dtype=torch.int32)
            top_probs = torch.empty((n_seq, e2e_seqlen, teacher_topk), dtype=torch.float16)
            tail_prob = torch.empty((n_seq, e2e_seqlen), dtype=torch.float16)
            for i in range(0, n_seq, 2):
                hn = _rms_norm_f32(h_cal[i : i + 2].to(device), final_norm, eps).to(torch.bfloat16)
                logits = F.linear(hn, lm_head_w).to(torch.float32)
                probs = F.softmax(logits, dim=-1)
                tp, ti = torch.topk(probs, k=teacher_topk, dim=-1)
                tlp = (1.0 - tp.sum(dim=-1)).clamp(min=1e-7)
                top_ids[i : i + 2] = ti.to(torch.int32).cpu()
                top_probs[i : i + 2] = tp.to(torch.float16).cpu()
                tail_prob[i : i + 2] = tlp.to(torch.float16).cpu()
            torch.save(
                {"input_ids": cal_ids, "top_ids": top_ids, "top_probs": top_probs, "tail_prob": tail_prob},
                teacher_pt,
            )
            print(f"[Stage 0] Saved E2E teacher probes -> {teacher_pt} ({teacher_pt.stat().st_size / 1e6:.1f} MB)", flush=True)

        if h_eval is not None:
            eval_ref_dir.mkdir(parents=True, exist_ok=True)
            eval_fid_file.parent.mkdir(parents=True, exist_ok=True)
            per_dom_nll: Dict[str, float] = {}
            per_dom_cnt: Dict[str, int] = {}
            tot_nll = 0.0
            tot_cnt = 0

            for idx_e, (dom, ci, ch) in enumerate(eval_meta):
                score_start = len(ch) // 2
                hn = _rms_norm_f32(h_eval[idx_e : idx_e + 1, score_start:].to(device), final_norm, eps).to(torch.bfloat16)
                logits = F.linear(hn, lm_head_w).to(torch.float32).squeeze(0)  # [cnt, V]
                log_p = F.log_softmax(logits, dim=-1)
                probs = log_p.exp()
                tp, ti = torch.topk(probs, k=eval_topk, dim=-1)  # [cnt, 128]
                tail_p = (1.0 - tp.sum(dim=-1)).clamp(min=0.0)
                cnt = logits.shape[0]
                targets = torch.tensor(ch[score_start + 1 :], device=device, dtype=torch.long)
                nll = float(-log_p[torch.arange(cnt, device=device), targets].sum().item())

                # Write exact `twindragon-runtime` SAVE_PROBE binary format!
                tp_np = tp.cpu().numpy().astype("<f4")
                ti_np = ti.cpu().numpy().astype("<u4")
                tail_np = tail_p.cpu().numpy().astype("<f4")
                ref_bin = eval_ref_dir / f"{dom}_{ci:02d}.bin"
                with open(ref_bin, "wb") as f:
                    f.write(struct.pack("<II", cnt, eval_topk))
                    for p_idx in range(cnt):
                        f.write(struct.pack("<If", int(ti_np[p_idx, 0]), float(tail_np[p_idx])))
                        # Interleaved (u32 tid, f32 prob)
                        rec = np.empty(eval_topk, dtype=np.dtype([("tid", "<u4"), ("p", "<f4")]))
                        rec["tid"] = ti_np[p_idx]
                        rec["p"] = tp_np[p_idx]
                        f.write(rec.tobytes())

                per_dom_nll[dom] = per_dom_nll.get(dom, 0.0) + nll
                per_dom_cnt[dom] = per_dom_cnt.get(dom, 0) + cnt
                tot_nll += nll
                tot_cnt += cnt

            per_domain = {}
            for dom in per_dom_nll:
                per_domain[dom] = {
                    "ppl": round(math.exp(per_dom_nll[dom] / max(per_dom_cnt[dom], 1)), 4),
                    "tokens": per_dom_cnt[dom],
                    "kl_mean": 0.0,
                    "kl_p95": 0.0,
                    "top1_agree": 100.0,
                    "top5_agree": 100.0,
                }
            fid_res = {
                "target": "bf16",
                "kv": "f16",
                "body_bpw": 16.0,
                "body_mb": round(235_000.0 * 2.0, 1),
                "overall_ppl": round(math.exp(tot_nll / max(tot_cnt, 1)), 4),
                "tokens": tot_cnt,
                "kl_mean": 0.0,
                "kl_median": 0.0,
                "kl_p95": 0.0,
                "top1_agree": 100.0,
                "top5_agree": 100.0,
                "per_domain": per_domain,
                "elapsed_s": round(time.time() - t0, 1),
            }
            eval_fid_file.write_text(json.dumps(fid_res, indent=2))
            print(
                f"[Stage 0] BF16 Eval Fidelity: overall PPL={fid_res['overall_ppl']} "
                f"WT2={per_domain['wikitext2']['ppl']} C4={per_domain['c4_val']['ppl']} "
                f"GSM={per_domain['gsm8k_text']['ppl']} Code={per_domain['mbpp_code']['ppl']}",
                flush=True,
            )

    vol.commit()
    print(f"[Stage 0] Completed in {time.time() - t0:.1f}s", flush=True)
    return {"teacher_pt": str(teacher_pt), "eval_ref_dir": str(eval_ref_dir), "elapsed_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Stage 1: Streaming Layer-by-Layer Blockwise A7 + Gauge Descent + LDLQ + CD4
# ---------------------------------------------------------------------------


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=128 * 1024, timeout=7200)
def prepare_235b_unif8p_teacher_probes(
    n_per_pillar: int = 128,
    seqlen: int = 1024,
    topk: int = 64,
    force: bool = False,
) -> str:
    """
    Fast 1x H100 streaming 1-layer-at-a-time BF16 pass (~25 min, zero multi-GPU queue wait!)
    caching exact `Qwen3-235B-A22B-Instruct-2507` top-64 + tail teacher probes on our winning
    `uniform-8p` 8-pillar modular corpus (`1,024 x 1024`: 32 universal val + 992 unique train!).
    """
    import torch
    import torch.nn.functional as F

    try:
        vol.reload()
    except Exception:
        pass

    n_total = 8 * n_per_pillar
    out_pt = Path(CACHE_DIR) / f"e2e_teacher_unif8p_{MODEL_KEY}_{n_total}x{seqlen}_k{topk}.pt"
    if (not force) and out_pt.exists():
        print(f"[cache hit] 235B unif8p teacher probes already at {out_pt}", flush=True)
        return str(out_pt)

    pillars = [
        "olmoe_dclm", "olmoe_starcoder", "olmoe_stem_wiki", "olmoe_math",
        "dolmino_qa_tagged", "onpolicy_chat_qa", "onpolicy_code", "onpolicy_think_math",
    ]
    val_l, tr_l = [], []
    per_tr = n_per_pillar - 4  # 4 val seqs + 124 unique train seqs per pillar -> 32 val + 992 train!
    for p in pillars:
        pt = Path(CACHE_DIR) / "pillar_pool" / f"qwen3-30b-a3b__{p}__256x1024_k64.pt"
        if not pt.exists():
            raise FileNotFoundError(f"Missing cached pillar pool {pt}")
        td = torch.load(pt, weights_only=True)
        val_l.append(td["input_ids"][0:4, :seqlen])
        tr_l.append(td["input_ids"][24 : 24 + per_tr, :seqlen])
        del td
    val_ids = torch.cat(val_l, dim=0)  # [32, seqlen]
    tr_inter = []
    for k in range(per_tr):
        for b in tr_l:
            tr_inter.append(b[k])
    tr_ids = torch.stack(tr_inter, dim=0)  # [992, seqlen]
    cal_ids = torch.cat([val_ids, tr_ids], dim=0).contiguous()  # [1024, seqlen]
    assert cal_ids.shape == (n_total, seqlen)

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    cfg = json.loads((Path(hf_dir) / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    d = int(cfg["hidden_size"])
    n_q_h = int(cfg["num_attention_heads"])
    n_kv_h = int(cfg["num_key_value_heads"])
    hd = int(cfg.get("head_dim", d // n_q_h))
    n_exp = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 5_000_000.0))

    device = torch.device("cuda")
    loader = SafetensorsIndex(hf_dir)
    cos_cal, sin_cal = _make_rope_tables(seqlen, hd, rope_theta, device)

    t0 = time.time()
    print(f"[235B unif8p stream] Embedding {n_total}x{seqlen} tokens on 1x H100...", flush=True)
    with torch.no_grad():
        emb_w = loader.load_tensors(["model.embed_tokens.weight"], device="cuda")["model.embed_tokens.weight"].to(torch.bfloat16)
        h_cal = torch.empty((n_total, seqlen, d), dtype=torch.bfloat16)  # ~8.6 GB CPU RAM
        for i in range(0, n_total, 8):
            h_cal[i : i + 8] = F.embedding(cal_ids[i : i + 8].to(device), emb_w).cpu()
        del emb_w
        torch.cuda.empty_cache()

        for l in range(n_layers):
            tl = time.time()
            lw = loader.load_layer(l, n_exp, device="cuda")
            for i in range(0, n_total, 8):
                x = h_cal[i : i + 8].to(device)
                h_cal[i : i + 8] = _bf16_layer_forward(
                    x, lw, cos_cal, sin_cal, n_q_h, n_kv_h, hd, top_k, norm_topk, eps
                ).cpu()
            del lw
            if l == 0 or (l + 1) % 10 == 0 or (l + 1) == n_layers:
                print(
                    f"  [235B unif8p stream] L{l:02d}/{n_layers-1} ({time.time()-tl:.1f}s, elapsed={(time.time()-t0)/60:.1f}m)",
                    flush=True,
                )

        tail_ts = loader.load_tensors(["model.norm.weight", "lm_head.weight"], device="cuda")
        final_norm = tail_ts["model.norm.weight"].to(torch.float32)
        lm_head_w = tail_ts["lm_head.weight"].to(torch.bfloat16)

        top_ids = torch.empty((n_total, seqlen, topk), dtype=torch.int32)
        top_probs = torch.empty((n_total, seqlen, topk), dtype=torch.float16)
        tail_prob = torch.empty((n_total, seqlen), dtype=torch.float16)
        for i in range(0, n_total, 2):
            hn = _rms_norm_f32(h_cal[i : i + 2].to(device), final_norm, eps).to(torch.bfloat16)
            logits = F.linear(hn, lm_head_w).to(torch.float32)
            probs = F.softmax(logits, dim=-1)
            tp, ti = torch.topk(probs, k=topk, dim=-1)
            tail = (1.0 - tp.sum(dim=-1)).clamp(min=1e-7)
            top_ids[i : i + 2] = ti.to(torch.int32).cpu()
            top_probs[i : i + 2] = tp.to(torch.float16).cpu()
            tail_prob[i : i + 2] = tail.to(torch.float16).cpu()

    torch.save({"input_ids": cal_ids, "top_ids": top_ids, "top_probs": top_probs, "tail_prob": tail_prob}, out_pt)
    vol.commit()
    print(f"[235B unif8p stream] Saved {out_pt} ({out_pt.stat().st_size/(1024**2):.1f} MB) in {(time.time()-t0)/60:.1f}m", flush=True)
    return str(out_pt)


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=128 * 1024, timeout=36000)
def run_blockwise_a7_qwen235b(
    profile: str,
    cal_samples: int = 128,
    cal_seqlen: int = 2048,
    gd_steps: int = 40,
    cd_sweeps: int = 2,
    ft_steps: int = 20,
    ft_seqlen: int = 1024,
    suffix: str = "mixed-blockwise-a7",
    use_6p_cal: bool = False,
    force: bool = False,
) -> dict:
    """
    Streaming 1-layer-at-a-time Sequential Error-Compensated Blockwise A7-Aware PTQ
    for `Qwen/Qwen3-235B-A22B-Instruct-2507` on 1x H100-80GB!
    Layer-resumable every 16 layers; writes native `.fspr` v3.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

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
        quantize_htwist_batch_torch,
        quantize_htwist_torch,
    )

    try:
        vol.reload()
    except Exception:
        pass

    fspr_out_path = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{suffix}.fspr"
    meta_out_path = Path(CACHE_DIR) / "cal_results" / f"{MODEL_KEY}__{profile}__{suffix}.json"
    if (not force) and os.path.exists(fspr_out_path) and meta_out_path.exists():
        cached = json.loads(meta_out_path.read_text())
        print(f"[cache hit] {profile} {suffix} already exists at {fspr_out_path}", flush=True)
        return cached

    t_start = time.time()
    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    cfg = json.loads((Path(hf_dir) / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    d = int(cfg["hidden_size"])
    n_q_h = int(cfg["num_attention_heads"])
    n_kv_h = int(cfg["num_key_value_heads"])
    hd = int(cfg.get("head_dim", d // n_q_h))
    n_exp = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 5_000_000.0))
    moe_inter = int(cfg["moe_intermediate_size"])
    vocab = int(cfg["vocab_size"])
    tie_emb = bool(cfg.get("tie_word_embeddings", False))

    attn_k, head_k, exp_gu_k, exp_dn_k, exp_gs = PROFILES[profile]
    vo_max_ratio = 1.6 if (3 <= attn_k <= 5) else 2.4
    ffn_max_ratio = 1.6 if (3 <= exp_dn_k <= 5) else 2.5

    if use_6p_cal:
        tok6p_pt = Path(CACHE_DIR) / "cal6p_mix_bal_qwen3_512x2048.pt"
        all_6p = torch.load(tok6p_pt, weights_only=True)
        n_val = 16
        cal_ids = torch.cat([all_6p[0:n_val, :cal_seqlen], all_6p[32 : 32 + cal_samples, :cal_seqlen]], dim=0).contiguous()
    else:
        cal_ids = _load_or_build_mixed_tokens(hf_dir, cal_samples, cal_seqlen)  # [128, 2048]
        n_val = 8
    n_seq, seqlen = cal_ids.shape
    val_idx = list(range(0, n_val))
    train_idx = list(range(n_val, n_seq))

    loader = SafetensorsIndex(hf_dir)
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)
    rope_cos_full, rope_sin_full = _make_rope_tables(seqlen, hd, rope_theta, device)
    rope_cos_ft, rope_sin_ft = _make_rope_tables(ft_seqlen, hd, rope_theta, device)

    # Resumable shard directory on Modal Volume
    shard_dir = Path(CACHE_DIR) / "fspr_shards" / f"{MODEL_KEY}-{profile}-{suffix}"
    if force and shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    header_bin = shard_dir / "header.bin"
    state_pt = shard_dir / "resume_state.pt"

    # Write header once (embed_tokens + quantized H5 lm_head + final_norm)
    if not header_bin.exists():
        print(f"[{profile}] Quantizing lm_head (H{head_k}) & writing .fspr v3 header...", flush=True)
        with torch.no_grad():
            hdr_ts = loader.load_tensors(
                ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"], device="cuda"
            )
            res_head = quantize_htwist_torch(
                hdr_ts["lm_head.weight"], k_bits=head_k, group_size=128, rht_block_size=0, rht_seed=0,
                prepared_h=None, compute_dtype=torch.float32, return_packed=True,
            )
            emb_u16 = None if tie_emb else f32_to_bf16_u16(
                hdr_ts["model.embed_tokens.weight"].to(torch.float32).cpu().numpy()
            )
            fn_f32 = hdr_ts["model.norm.weight"].to(torch.float32).cpu().numpy()
            w_hdr = FsprV3StreamingWriter(str(header_bin))
            w_hdr.write_header(
                hidden_size=d,
                intermediate_size=int(cfg["intermediate_size"]),
                num_hidden_layers=n_layers,
                num_attention_heads=n_q_h,
                num_key_value_heads=n_kv_h,
                head_dim=hd,
                vocab_size=vocab,
                rms_norm_eps=eps,
                rope_theta=rope_theta,
                tie_word_embeddings=tie_emb,
                num_experts=n_exp,
                num_experts_per_tok=top_k,
                moe_intermediate_size=moe_inter,
                norm_topk_prob=norm_topk,
                embed_bf16_u16=emb_u16,
                lm_head_q={
                    "q_odd": res_head.q_odd, "twists": res_head.twists,
                    "group_scales": res_head.group_scales, "k_bits": head_k,
                    "group_size": 128, "rht_signs": None, "rht_block_size": 0, "qmax": 63,
                },
                final_norm_f32=fn_f32,
            )
            w_hdr.close()
            del hdr_ts, res_head, emb_u16
            torch.cuda.empty_cache()
        vol.commit()

    # Load or initialize streaming activations [128, 2048, 4096] BF16 (~2.15 GB each on CPU)
    start_layer = 0
    layer_logs: List[dict] = []
    if state_pt.exists():
        st = torch.load(state_pt, weights_only=False)
        start_layer = int(st["next_layer"])
        hidden_bf16 = st["hidden_bf16"]
        hidden_quant = st["hidden_quant"]
        layer_logs = list(st["layer_logs"])
        print(f"[{profile}] Resuming cleanly from layer {start_layer}/{n_layers}!", flush=True)
    else:
        with torch.no_grad():
            emb_w = loader.load_tensors(["model.embed_tokens.weight"], device="cuda")["model.embed_tokens.weight"].to(torch.bfloat16)
            hidden_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
            for i in range(0, n_seq, 4):
                hidden_bf16[i : i + 4] = F.embedding(cal_ids[i : i + 4].to(device), emb_w).cpu()
            del emb_w
            torch.cuda.empty_cache()
        hidden_quant = hidden_bf16.clone()

    def decode_pack_i8(pk: dict) -> torch.Tensor:
        if pk["k_bits"] in (24, 60):
            from twindragon_polytope import F24_LUT_NP, F600_LUT_NP
            lut_np = F24_LUT_NP if pk["k_bits"] == 24 else F600_LUT_NP
            lut_t = torch.from_numpy(lut_np).to(device=device, dtype=torch.int8)
            idx_t = torch.from_numpy(pk["indices"]).to(device=device, dtype=torch.long)
            return lut_t[idx_t].reshape(idx_t.shape[0], -1)
        qt = torch.from_numpy(pk["q_odd"]).to(device=device, dtype=torch.int16)
        twt = torch.from_numpy(pk["twists"]).to(device=device, dtype=torch.uint8)
        a, b, c, dd = qt[..., 0], qt[..., 1], qt[..., 2], qt[..., 3]
        qb = torch.stack([-a + b, -a - b, -c + dd, -c - dd], dim=-1)
        wq = torch.where(twt.unsqueeze(-1) == 1, qb, qt)
        return wq.reshape(pk["q_odd"].shape[0], -1).to(torch.int8)

    def _slice_pack(pk: dict, r0: int, r1: int) -> dict:
        if pk["k_bits"] in (24, 60):
            return {
                **pk,
                "indices": pk["indices"][r0:r1],
                "group_scales": pk["group_scales"][r0:r1],
            }
        return {
            **pk,
            "q_odd": pk["q_odd"][r0:r1],
            "twists": pk["twists"][r0:r1],
            "group_scales": pk["group_scales"][r0:r1],
        }

    shrinkage_tau = 256.0
    damp_ratio = 0.05
    gauge_cfg = {
        "steps": gd_steps,
        "mode": "unprojected",
        "refine_scales_h": True,
        "scale_update_every": max(15, gd_steps // 4),
        "cd_sweeps": cd_sweeps,
    }
    poly_gauge_cfg = {
        **gauge_cfg,
        "poly_mu_ratio": 0.02,
        "poly_lr": 0.50,
    }

    for l in range(start_layer, n_layers):
        tl = time.time()
        base_seed = (l + 1) * 1009
        lw = loader.load_layer(l, n_exp, device="cuda")

        # ------------------------------------------------------------------
        # Step 1: BF16 Teacher Targets + Sequential Student A7-Input Hessians
        # ------------------------------------------------------------------
        t_step1 = time.time()
        target_out_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        target_router_bf16 = torch.empty((n_seq, seqlen, n_exp), dtype=torch.bfloat16)

        h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
        h_o = torch.zeros((n_q_h * hd, n_q_h * hd), device=device, dtype=torch.float64)
        # Keep expert Hessians in float32 accumulation (8.6 GB vs 17.2 GB fp64 -> plenty of VRAM headroom!)
        # Scaling inputs by 1/sqrt(N) keeps fp32 well-conditioned to <1e-6!
        h_gu = torch.zeros((n_exp, d, d), device=device, dtype=torch.float32)
        h_dn = torch.zeros((n_exp, moe_inter, moe_inter), device=device, dtype=torch.float32)
        n_attn = 0
        n_gu = [0] * n_exp
        n_dn = [0] * n_exp

        w_in_norm = lw["in_norm"]
        w_post_norm = lw["post_norm"]
        w_q_norm = lw["q_norm"]
        w_k_norm = lw["k_norm"]
        w_router = lw["w_router"]
        w_q, w_k, w_v, w_o = lw["w_q"], lw["w_k"], lw["w_v"], lw["w_o"]
        w_gu_all, w_dn_all = lw["w_gu"], lw["w_dn"]
        ri = moe_inter

        with torch.no_grad():
            # 1a) Teacher BF16 targets on hidden_bf16
            for i in range(0, n_seq, 4):
                xb = hidden_bf16[i : i + 4].to(device)
                yb, r_log = _bf16_layer_forward(
                    xb, lw, rope_cos_full, rope_sin_full, n_q_h, n_kv_h, hd, top_k, norm_topk, eps,
                    return_router=True,
                )
                target_out_bf16[i : i + 4] = yb.cpu()
                target_router_bf16[i : i + 4] = r_log.to(torch.bfloat16).cpu()

            # 1b) Sequential Student Hessians on ACTUAL quantized inputs `hidden_quant` (train_idx ONLY!)
            for i in train_idx:
                xq = hidden_quant[i : i + 1].to(device)
                xn = _rms_norm_f32(xq, w_in_norm, eps)
                x2 = xn.reshape(-1, d)
                h_attn.addmm_(x2.to(torch.float64).T, x2.to(torch.float64))
                n_attn += x2.shape[0]

                xn_b = xn.to(torch.bfloat16)
                q = _apply_rope(_rms_norm_f32(F.linear(xn_b, w_q).view(1, seqlen, n_q_h, hd), w_q_norm, eps).transpose(1, 2), rope_cos_full, rope_sin_full).to(torch.bfloat16)
                k = _apply_rope(_rms_norm_f32(F.linear(xn_b, w_k).view(1, seqlen, n_kv_h, hd), w_k_norm, eps).transpose(1, 2), rope_cos_full, rope_sin_full).to(torch.bfloat16)
                v = F.linear(xn_b, w_v).view(1, seqlen, n_kv_h, hd).transpose(1, 2)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                o_in = attn.transpose(1, 2).reshape(-1, n_q_h * hd)
                h_o.addmm_(o_in.to(torch.float64).T, o_in.to(torch.float64))
                h_mid = xq + F.linear(o_in.view(1, seqlen, -1), w_o)

                xn_m_f32 = _rms_norm_f32(h_mid, w_post_norm, eps).reshape(-1, d)
                r_log = F.linear(xn_m_f32, w_router)
                probs = F.softmax(r_log, dim=-1)
                _, top_idx = torch.topk(probs, k=top_k, dim=-1)
                flat_e = top_idx.reshape(-1)
                flat_t = torch.arange(xn_m_f32.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
                ord_e = torch.argsort(flat_e)
                es, ts = flat_e[ord_e], flat_t[ord_e]
                cnts = torch.bincount(es, minlength=n_exp).cpu().tolist()
                xn_m_b = xn_m_f32.to(torch.bfloat16)
                off = 0
                for e, cnt in enumerate(cnts):
                    if cnt == 0:
                        continue
                    ti = ts[off : off + cnt]
                    off += cnt
                    xe_f = xn_m_f32.index_select(0, ti)
                    h_gu[e].addmm_(xe_f.T, xe_f)
                    n_gu[e] += cnt
                    gu = F.linear(xn_m_b.index_select(0, ti), w_gu_all[e])
                    mid = F.silu(gu[:, :ri].to(torch.float32)) * gu[:, ri:].to(torch.float32)
                    h_dn[e].addmm_(mid.T, mid)
                    n_dn[e] += cnt

            # Normalize Hessians + Empirical-Bayes shrinkage
            h_attn = (h_attn / max(n_attn, 1)).to(torch.float32)
            h_o = (h_o / max(n_attn, 1)).to(torch.float32)
            for e in range(n_exp):
                if n_gu[e] > 0:
                    h_gu[e].div_(float(n_gu[e]))
                if n_dn[e] > 0:
                    h_dn[e].div_(float(n_dn[e]))
            h_gu_mean = h_gu.mean(dim=0)
            h_dn_mean = h_dn.mean(dim=0)

            # ------------------------------------------------------------------
            # Step 2: Gauge Descent v2 + LDLQ + Exact 4D Hurwitz CD
            # ------------------------------------------------------------------
            t_step2 = time.time()
            s_v, s_o = compute_gqa_vo_column_gauge_torch(
                w_o, h_o, n_q_h, n_kv_h, hd, alpha=0.5, max_ratio=vo_max_ratio
            )
            w_v_work = (w_v.to(torch.float32) * s_v.unsqueeze(-1)).to(w_v.dtype)
            w_o_work = (w_o.to(torch.float32) / s_o.unsqueeze(0)).to(w_o.dtype)
            h_o_cur = h_o * s_o.unsqueeze(1) * s_o.unsqueeze(0)

            prep_attn = prepare_hessian_torch(0.5 * (h_attn + h_attn.T), rht_block_size=64, rht_seed=base_seed + 1, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            prep_o = prepare_hessian_torch(0.5 * (h_o_cur + h_o_cur.T), rht_block_size=64, rht_seed=base_seed + 4, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            w_qkv = torch.cat([w_q, w_k, w_v_work], dim=0)
            res_qkv = quantize_htwist_torch(
                w_qkv, k_bits=attn_k, group_size=128, rht_block_size=64, rht_seed=base_seed + 1,
                prepared_h=prep_attn, compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
            )
            res_o = quantize_htwist_torch(
                w_o_work, k_bits=attn_k, group_size=128, rht_block_size=64, rht_seed=base_seed + 4,
                prepared_h=prep_o, compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
            )
            q_rows, k_rows = w_q.shape[0], w_k.shape[0]
            qkv_pk = {
                "q_odd": res_qkv.q_odd, "twists": res_qkv.twists, "group_scales": res_qkv.group_scales,
                "k_bits": attn_k, "group_size": 128, "rht_signs": res_qkv.rht_signs,
                "rht_block_size": 64, "qmax": 63,
            }
            q_pk = _slice_pack(qkv_pk, 0, q_rows)
            k_pk = _slice_pack(qkv_pk, q_rows, q_rows + k_rows)
            v_pk = _slice_pack(qkv_pk, q_rows + k_rows, w_qkv.shape[0])
            o_pk = {
                "q_odd": res_o.q_odd, "twists": res_o.twists, "group_scales": res_o.group_scales,
                "k_bits": attn_k, "group_size": 128, "rht_signs": res_o.rht_signs,
                "rht_block_size": 64, "qmax": 63,
            }
            del prep_attn, prep_o, res_qkv, res_o, w_qkv, w_v_work, w_o_work, h_attn, h_o, h_o_cur

            # Process 128 experts in 8 chunks of 16 experts (keeps peak VRAM < 30 GB on 80 GB H100!)
            exp_packs: List[Tuple[dict, dict, dict]] = []
            for e0 in range(0, n_exp, 16):
                e1 = min(e0 + 16, n_exp)
                bsz_e = e1 - e0
                ng_t = torch.tensor(n_gu[e0:e1], device=device, dtype=torch.float32)
                nd_t = torch.tensor(n_dn[e0:e1], device=device, dtype=torch.float32)
                wg_eb = (ng_t / (ng_t + shrinkage_tau)).view(bsz_e, 1, 1)
                wd_eb = (nd_t / (nd_t + shrinkage_tau)).view(bsz_e, 1, 1)
                h_gu_b = wg_eb * h_gu[e0:e1] + (1.0 - wg_eb) * h_gu_mean.unsqueeze(0)
                h_dn_b = wd_eb * h_dn[e0:e1] + (1.0 - wd_eb) * h_dn_mean.unsqueeze(0)

                w_gu_b = w_gu_all[e0:e1]
                w_dn_b = w_dn_all[e0:e1]
                s_ffn_b = compute_free_column_gauge_batch_torch(w_dn_b, h_dn_b, alpha=0.5, max_ratio=ffn_max_ratio)
                w_gu_work = w_gu_b.clone()
                w_gu_work[:, ri:, :] = (w_gu_work[:, ri:, :].to(torch.float32) * s_ffn_b.unsqueeze(-1)).to(w_gu_b.dtype)
                w_dn_work, h_dn_b = apply_column_gauge_to_downstream_batch_torch(w_dn_b, h_dn_b, s_ffn_b)

                prep_gu_b = prepare_hessian_batch_torch(
                    h_gu_b, rht_block_size=64, rht_seeds=[base_seed + 5] * bsz_e,
                    damp_ratio=damp_ratio, compute_dtype=torch.float32,
                )
                if exp_gu_k in (24, 60):
                    from twindragon_polytope import quantize_polytope_batch_torch
                    res_gu_list = quantize_polytope_batch_torch(
                        w_gu_work, prep_gu_b, k_bits=exp_gu_k, group_size=exp_gs,
                        cd_sweeps=cd_sweeps, gauge_refine=poly_gauge_cfg,
                    )
                else:
                    res_gu_list = quantize_htwist_batch_torch(
                        w_gu_work, prep_gu_b, k_bits=exp_gu_k, group_size=exp_gs,
                        compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
                    )
                del prep_gu_b, h_gu_b, w_gu_work

                prep_dn_b = prepare_hessian_batch_torch(
                    h_dn_b, rht_block_size=64, rht_seeds=[base_seed + 100 + e for e in range(e0, e1)],
                    damp_ratio=damp_ratio, compute_dtype=torch.float32,
                )
                if exp_dn_k in (24, 60):
                    from twindragon_polytope import quantize_polytope_batch_torch
                    res_dn_list = quantize_polytope_batch_torch(
                        w_dn_work, prep_dn_b, k_bits=exp_dn_k, group_size=exp_gs,
                        cd_sweeps=cd_sweeps, gauge_refine=poly_gauge_cfg,
                    )
                else:
                    res_dn_list = quantize_htwist_batch_torch(
                        w_dn_work, prep_dn_b, k_bits=exp_dn_k, group_size=exp_gs,
                        compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
                    )
                del prep_dn_b, h_dn_b, w_dn_work

                for r_gu, r_dn in zip(res_gu_list, res_dn_list):
                    if exp_gu_k in (24, 60):
                        gu_pk = {
                            "indices": r_gu.indices, "group_scales": r_gu.group_scales,
                            "k_bits": exp_gu_k, "group_size": exp_gs, "rht_signs": r_gu.rht_signs,
                            "rht_block_size": 64, "qmax": 63,
                        }
                    else:
                        gu_pk = {
                            "q_odd": r_gu.q_odd, "twists": r_gu.twists, "group_scales": r_gu.group_scales,
                            "k_bits": exp_gu_k, "group_size": exp_gs, "rht_signs": r_gu.rht_signs,
                            "rht_block_size": 64, "qmax": 63,
                        }
                    if exp_dn_k in (24, 60):
                        dn_pk = {
                            "indices": r_dn.indices, "group_scales": r_dn.group_scales,
                            "k_bits": exp_dn_k, "group_size": exp_gs, "rht_signs": r_dn.rht_signs,
                            "rht_block_size": 64, "qmax": 63,
                        }
                    else:
                        dn_pk = {
                            "q_odd": r_dn.q_odd, "twists": r_dn.twists, "group_scales": r_dn.group_scales,
                            "k_bits": exp_dn_k, "group_size": exp_gs, "rht_signs": r_dn.rht_signs,
                            "rht_block_size": 64, "qmax": 63,
                        }
                    exp_packs.append((_slice_pack(gu_pk, 0, ri), _slice_pack(gu_pk, ri, 2 * ri), dn_pk))

            # Free raw BF16 layer weights & Hessians immediately before Step 3!
            del h_gu, h_dn, h_gu_mean, h_dn_mean, w_q, w_k, w_v, w_o, w_gu_all, w_dn_all, lw
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Step 3: Differentiable Blockwise Real-`A7` Alignment of Scales/Norms/Router
        # ------------------------------------------------------------------
        t_step3 = time.time()
        wint_q = decode_pack_i8(q_pk)
        wint_k = decode_pack_i8(k_pk)
        wint_v = decode_pack_i8(v_pk)
        wint_o = decode_pack_i8(o_pk)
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

        dl_q = nn.Parameter(torch.zeros_like(sc_q0))
        dl_k = nn.Parameter(torch.zeros_like(sc_k0))
        dl_v = nn.Parameter(torch.zeros_like(sc_v0))
        dl_o = nn.Parameter(torch.zeros_like(sc_o0))
        dl_g = nn.Parameter(torch.zeros_like(sc_g0))
        dl_u = nn.Parameter(torch.zeros_like(sc_u0))
        dl_d = nn.Parameter(torch.zeros_like(sc_d0))

        p_in_norm = nn.Parameter(w_in_norm.clone())
        p_post_norm = nn.Parameter(w_post_norm.clone())
        p_q_norm = nn.Parameter(w_q_norm.clone())
        p_k_norm = nn.Parameter(w_k_norm.clone())
        p_router = nn.Parameter(w_router.clone())

        def eff_scale(base_sc: torch.Tensor, dl: torch.Tensor) -> torch.Tensor:
            return fp16_round_ste_torch(base_sc * torch.exp(torch.clamp(dl, -0.45, 0.45)))

        def lin_a7(x_rot_q: torch.Tensor, wint_i8: torch.Tensor, sc: torch.Tensor, gs: int) -> torch.Tensor:
            return F.linear(x_rot_q, wint_i8.to(torch.float32) * sc.repeat_interleave(gs, dim=-1))

        def forward_student_a7(x_in: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            bsz_s, s_len, _ = x_in.shape
            xn = _rms_norm_f32(x_in, p_in_norm, eps)
            xn_q = quantize_act_a7_rht_ste_torch(xn, s_qkv_rht, 64, h64, 128, qmax=63)
            q_out = lin_a7(xn_q, wint_q, eff_scale(sc_q0, dl_q), 128).view(bsz_s, s_len, n_q_h, hd)
            k_out = lin_a7(xn_q, wint_k, eff_scale(sc_k0, dl_k), 128).view(bsz_s, s_len, n_kv_h, hd)
            v_out = lin_a7(xn_q, wint_v, eff_scale(sc_v0, dl_v), 128).view(bsz_s, s_len, n_kv_h, hd)

            q_out = _apply_rope(_rms_norm_f32(q_out, p_q_norm, eps).transpose(1, 2), cos_t, sin_t)
            k_out = _apply_rope(_rms_norm_f32(k_out, p_k_norm, eps).transpose(1, 2), cos_t, sin_t)
            v_out = v_out.transpose(1, 2)
            k_f16 = k_out + (k_out.to(torch.float16).to(torch.float32) - k_out).detach()
            v_f16 = v_out + (v_out.to(torch.float16).to(torch.float32) - v_out).detach()
            attn = F.scaled_dot_product_attention(q_out, k_f16, v_f16, is_causal=True, enable_gqa=True)
            attn_flat = attn.transpose(1, 2).reshape(bsz_s, s_len, n_q_h * hd)
            o_q = quantize_act_a7_rht_ste_torch(attn_flat, s_o_rht, 64, h64, 128, qmax=63)
            h_mid = x_in.to(torch.float32) + lin_a7(o_q, wint_o, eff_scale(sc_o0, dl_o), 128)

            xn_m = _rms_norm_f32(h_mid, p_post_norm, eps).reshape(-1, d)
            r_log = F.linear(xn_m, p_router)
            probs = F.softmax(r_log, dim=-1)
            tw, tidx = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk:
                tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            xn_mq = quantize_act_a7_rht_ste_torch(xn_m, s_gu_rht, 64, h64, exp_gs, qmax=63)
            sg = eff_scale(sc_g0, dl_g)
            su = eff_scale(sc_u0, dl_u)
            sd = eff_scale(sc_d0, dl_d)

            mlp_out = torch.zeros_like(xn_m)
            flat_e = tidx.reshape(-1)
            flat_t = torch.arange(xn_m.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
            flat_w = tw.reshape(-1)
            ord_e = torch.argsort(flat_e)
            es, ts, ws = flat_e[ord_e], flat_t[ord_e], flat_w[ord_e]
            cnts = torch.bincount(es, minlength=n_exp).cpu().tolist()
            off = 0
            for e, cnt in enumerate(cnts):
                if cnt == 0:
                    continue
                ti = ts[off : off + cnt]
                we = ws[off : off + cnt].unsqueeze(-1)
                off += cnt
                xeq = xn_mq.index_select(0, ti)
                ge = lin_a7(xeq, wint_g[e], sg[e], exp_gs)
                ue = lin_a7(xeq, wint_u[e], su[e], exp_gs)
                me = F.silu(ge) * ue
                mq = quantize_act_a7_rht_ste_torch(me, s_dn_rht[e], 64, h64, exp_gs, qmax=63)
                de = lin_a7(mq, wint_d[e], sd[e], exp_gs)
                mlp_out.index_add_(0, ti, de * we)

            return h_mid + mlp_out.view(bsz_s, s_len, d), r_log.view(bsz_s, s_len, n_exp)

        @torch.no_grad()
        def eval_val_rel_mse() -> float:
            num, den = 0.0, 0.0
            for vi in range(0, len(val_idx), 2):
                idxs = val_idx[vi : vi + 2]
                xv = hidden_quant[idxs, :ft_seqlen].to(device)
                yv = target_out_bf16[idxs, :ft_seqlen].to(device=device, dtype=torch.float32)
                pred, _ = forward_student_a7(xv, rope_cos_ft, rope_sin_ft)
                diff = pred - yv
                num += float((diff * diff).sum().item())
                den += float((yv * yv).sum().item())
            return num / max(den, 1e-12)

        val_pre = eval_val_rel_mse()
        best_val = val_pre
        all_params = [dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d, p_in_norm, p_post_norm, p_q_norm, p_k_norm, p_router]
        best_state = [p.detach().clone() for p in all_params]

        if ft_steps > 0:
            lr_scale = 3e-3 if exp_dn_k <= 2 else 1.5e-3
            opt = torch.optim.AdamW(
                [
                    {"params": [dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d], "lr": lr_scale, "weight_decay": 1e-4},
                    {"params": [p_in_norm, p_post_norm, p_q_norm, p_k_norm], "lr": 1e-3, "weight_decay": 0.0},
                    {"params": [p_router], "lr": 5e-4, "weight_decay": 0.0},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_steps, eta_min=1e-4)
            rng_np = np.random.default_rng(base_seed + 777)

            for step in range(ft_steps):
                opt.zero_grad(set_to_none=True)
                idxs = rng_np.choice(train_idx, size=2, replace=False).tolist()
                xb = hidden_quant[idxs, :ft_seqlen].to(device)
                yb = target_out_bf16[idxs, :ft_seqlen].to(device=device, dtype=torch.float32)
                rb = target_router_bf16[idxs, :ft_seqlen].to(device=device, dtype=torch.float32)

                pred_y, pred_r = forward_student_a7(xb, rope_cos_ft, rope_sin_ft)
                mse_y = F.mse_loss(pred_y, yb) / (yb.pow(2).mean().clamp(min=1e-6))
                p_t = F.softmax(rb, dim=-1)
                kl_r = F.kl_div(F.log_softmax(pred_r, dim=-1), p_t, reduction="batchmean")
                loss = mse_y + 0.02 * kl_r
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                sched.step()

                if (step + 1) % 20 == 0 or (step + 1) == ft_steps:
                    v_cur = eval_val_rel_mse()
                    if v_cur < best_val:
                        best_val = v_cur
                        best_state = [p.detach().clone() for p in all_params]

            with torch.no_grad():
                for p, s in zip(all_params, best_state):
                    p.copy_(s)

        # Propagate sequential A7 student activations & BF16 teacher activations to next layer!
        with torch.no_grad():
            for i in range(0, n_seq, 2):
                xq = hidden_quant[i : i + 2].to(device)
                yq, _ = forward_student_a7(xq, rope_cos_full, rope_sin_full)
                hidden_quant[i : i + 2] = yq.to(torch.bfloat16).cpu()
            hidden_bf16 = target_out_bf16

            # Extract final FP16 scales and norms
            q_pk["group_scales"] = eff_scale(sc_q0, dl_q).to(torch.float16).cpu().numpy()
            k_pk["group_scales"] = eff_scale(sc_k0, dl_k).to(torch.float16).cpu().numpy()
            v_pk["group_scales"] = eff_scale(sc_v0, dl_v).to(torch.float16).cpu().numpy()
            o_pk["group_scales"] = eff_scale(sc_o0, dl_o).to(torch.float16).cpu().numpy()
            fg = eff_scale(sc_g0, dl_g).to(torch.float16).cpu().numpy()
            fu = eff_scale(sc_u0, dl_u).to(torch.float16).cpu().numpy()
            fd = eff_scale(sc_d0, dl_d).to(torch.float16).cpu().numpy()
            for e in range(n_exp):
                exp_packs[e][0]["group_scales"] = fg[e]
                exp_packs[e][1]["group_scales"] = fu[e]
                exp_packs[e][2]["group_scales"] = fd[e]

            # Write this layer's exact .fspr v3 byte blob to shard_dir!
            t_step4 = time.time()
            layer_bin = shard_dir / f"layer_{l:03d}.bin"
            w_l = FsprV3StreamingWriter(str(layer_bin))
            w_l.write_moe_layer(
                input_norm=p_in_norm.detach().cpu().numpy(),
                post_attn_norm=p_post_norm.detach().cpu().numpy(),
                q_norm=p_q_norm.detach().cpu().numpy(),
                k_norm=p_k_norm.detach().cpu().numpy(),
                q_proj=q_pk, k_proj=k_pk, v_proj=v_pk, o_proj=o_pk,
                num_experts=n_exp,
                top_k=top_k,
                norm_topk_prob=norm_topk,
                router_gate_f32=p_router.detach().cpu().numpy(),
                experts=exp_packs,
            )
            w_l.close()

        layer_logs.append({
            "layer": l,
            "val_rel_mse_pre": round(val_pre, 6),
            "val_rel_mse_post": round(best_val, 6),
            "elapsed_s": round(time.time() - tl, 1),
        })
        print(
            f"  [{profile} bw-a7] L{l:02d}/{n_layers-1} val_rMSE {val_pre:.5f} -> {best_val:.5f} "
            f"({(best_val - val_pre) / max(val_pre, 1e-9) * 100:+.1f}%) in {time.time() - tl:.1f}s "
            f"(hess={t_step2-t_step1:.0f}s q={t_step3-t_step2:.0f}s ft={t_step4-t_step3:.0f}s wr={time.time()-t_step4:.0f}s) "
            f"[tot={(time.time() - t_start)/60:.1f}m]",
            flush=True,
        )

        del wint_q, wint_k, wint_v, wint_o, wint_g, wint_u, wint_d, exp_packs
        del sc_q0, sc_k0, sc_v0, sc_o0, sc_g0, sc_u0, sc_d0, all_params, best_state
        del target_router_bf16
        gc.collect()
        torch.cuda.empty_cache()

        # Checkpoint resumable state every 16 layers
        if (l + 1) % 16 == 0 and (l + 1) < n_layers:
            torch.save(
                {
                    "next_layer": l + 1,
                    "hidden_bf16": hidden_bf16,
                    "hidden_quant": hidden_quant,
                    "layer_logs": layer_logs,
                },
                state_pt,
            )
            vol.commit()
            print(f"  [{profile} bw-a7] Checkpoint committed at L{l+1}/{n_layers}", flush=True)

    # Assemble final native .fspr v3 by concatenating header.bin + layer_000..093.bin!
    os.makedirs(os.path.dirname(fspr_out_path), exist_ok=True)
    tmp_fspr = f"{fspr_out_path}.tmp"
    t_cat = time.time()
    print(f"[{profile}] Assembling final .fspr v3 -> {fspr_out_path}...", flush=True)
    with open(tmp_fspr, "wb") as fout:
        for p_part in [header_bin] + [shard_dir / f"layer_{l:03d}.bin" for l in range(n_layers)]:
            with open(p_part, "rb") as fin:
                shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
    os.replace(tmp_fspr, fspr_out_path)
    fspr_gb = os.path.getsize(fspr_out_path) / (1024 ** 3)
    shutil.rmtree(shard_dir, ignore_errors=True)
    print(f"[{profile}] Assembled {fspr_out_path} ({fspr_gb:.2f} GB) in {time.time()-t_cat:.1f}s", flush=True)

    res = {
        "model": HF_REPO,
        "profile": profile,
        "suffix": suffix,
        "fspr_path": fspr_out_path,
        "fspr_gb": round(fspr_gb, 2),
        "gd_steps": gd_steps,
        "cd_sweeps": cd_sweeps,
        "ft_steps": ft_steps,
        "mean_val_rel_mse_pre": round(float(np.mean([x["val_rel_mse_pre"] for x in layer_logs])), 6),
        "mean_val_rel_mse_post": round(float(np.mean([x["val_rel_mse_post"] for x in layer_logs])), 6),
        "elapsed_s": round(time.time() - t_start, 1),
        "layers": layer_logs,
    }
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


# ---------------------------------------------------------------------------
# Stage 2: Full 94-Layer End-to-End Real-`A7` Teacher KL Distillation (2x H200)
# ---------------------------------------------------------------------------


@app.function(volumes={CACHE_DIR: vol}, gpu="H200:2", memory=192 * 1024, timeout=36000)
def run_e2e_kl_a7_qwen235b(
    profile: str,
    src_suffix: str = "mixed-blockwise-a7",
    out_suffix: str = "mixed-bw-e2e-kl-a7",
    steps: int = 80,
    grad_accum: int = 4,
    warmup_steps: int = 10,
    teacher_mode: str = "mixed128",
    wd_scale: float = 1e-4,
    force: bool = False,
) -> dict:
    """
    Full 94-layer End-to-End Teacher KL Distillation through REAL `twindragon-runtime` A7 + RHT-64
    on 2x H200-141GB (282 GB total VRAM)!

    Keeps Hurwitz D_4^* weights PACKED (`uint8`) on GPU (~38-45 GB/GPU) and unpacks 1 checkpointed
    layer at a time via `unpack_htwist_dot_torch`, with a clean 2-GPU pipeline split:
      - cuda:0: embed_tokens + layers 0..46
      - cuda:1: layers 47..93 + final_norm + lm_head + KL loss
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    sys.path.insert(0, "/workspace/python")
    from export_tdgn import (
        FSPR_MAGIC_V3,
        TAG_HTWIST_DOT,
        TAG_MLP_MOE,
        _read_exact,
        pack_htwist_dot_np,
        unpack_htwist_dot_np,
    )
    from twindragon_htwist import (
        _mul_beta_torch,
        fp16_round_ste_torch,
        hadamard_matrix_np,
        quantize_act_a7_rht_ste_torch,
        unpack_htwist_dot_torch,
    )

    try:
        vol.reload()
    except Exception:
        pass

    src_fspr = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{src_suffix}.fspr"
    out_fspr = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{out_suffix}.fspr"
    meta_file = Path(CACHE_DIR) / "cal_results" / f"{MODEL_KEY}__{profile}__{out_suffix}.json"
    if (not force) and os.path.exists(out_fspr) and meta_file.exists():
        cached = json.loads(meta_file.read_text())
        print(f"[cache hit] {profile} {out_suffix} already exists at {out_fspr}", flush=True)
        return cached
    if not os.path.exists(src_fspr):
        raise FileNotFoundError(f"Missing source .fspr: {src_fspr}")

    if teacher_mode == "unif8p":
        teacher_pt = f"{CACHE_DIR}/e2e_teacher_unif8p_{MODEL_KEY}_1024x1024_k64.pt"
    else:
        teacher_pt = f"{CACHE_DIR}/e2e_teacher_{MODEL_KEY}_mixed_128x1024_k64.pt"
    if not os.path.exists(teacher_pt):
        raise FileNotFoundError(f"Missing teacher probes: {teacher_pt}")

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    t_start = time.time()

    # 1-second bit-exact self-test of GPU packed Hurwitz unpacker on CUDA before training!
    rng_test = np.random.default_rng(42)
    for kt in (1, 2, 3, 4, 5):
        mo = (1 << kt) - 1
        qo = rng_test.choice(np.arange(-mo, mo + 1, 2, dtype=np.int32), size=(8, 384, 4))
        tw = rng_test.integers(0, 2, size=(8, 384), dtype=np.uint8)
        db, nb, qsb, bs = pack_htwist_dot_np(qo, tw, kt)
        qn, tn = unpack_htwist_dot_np(db, 8, 384, nb, kt, qsb, bs)
        ref = torch.where(
            torch.from_numpy(tn).unsqueeze(-1) == 1,
            _mul_beta_torch(torch.from_numpy(qn).float()),
            torch.from_numpy(qn).float(),
        ).reshape(8, 1536).round().to(torch.int8).to(dev0)
        pk_t = torch.from_numpy(np.frombuffer(db, dtype=np.uint8).copy()).reshape(8, nb, bs).to(dev0)
        got = unpack_htwist_dot_torch(pk_t, 384, kt)
        assert torch.equal(ref, got), f"unpack_htwist_dot_torch mismatch for k={kt}"
    print("[self-test] unpack_htwist_dot_torch bit-exact on CUDA for K={2,3,4,5}!", flush=True)

    td = torch.load(teacher_pt, weights_only=True)
    cal_ids = td["input_ids"]     # [128, 1024]
    top_ids = td["top_ids"]       # [128, 1024, 64]
    top_probs = td["top_probs"]   # [128, 1024, 64]
    tail_prob = td["tail_prob"]   # [128, 1024]
    n_seq, seqlen = cal_ids.shape
    n_val_e2e = 32 if teacher_mode == "unif8p" else 8
    val_idx = list(range(0, n_val_e2e))
    train_idx = list(range(n_val_e2e, n_seq))

    h64_by_dev = {
        dev0: torch.from_numpy(hadamard_matrix_np(64)).to(device=dev0, dtype=torch.float32),
        dev1: torch.from_numpy(hadamard_matrix_np(64)).to(device=dev1, dtype=torch.float32),
    }

    patch_offsets: Dict[str, Tuple[int, int, str]] = {}

    def read_f32_tracked(f, key: str, dev) -> torch.Tensor:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        off = f.tell()
        arr = np.frombuffer(_read_exact(f, n * 4), dtype="<f4").copy()
        patch_offsets[key] = (off, n, "f32")
        return torch.from_numpy(arr).to(device=dev, dtype=torch.float32)

    def read_u16_raw(f) -> np.ndarray:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        return np.frombuffer(_read_exact(f, n * 2), dtype="<u2").copy()

    def read_lin_packed_tracked(f, key: str, dev) -> dict:
        hdr_fmt = "<BiIIIBIIIIQIQ"
        hdr = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        (
            tag, qmax, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride,
            group_chunks, num_groups, _packed_bytes, rht_bs, data_len,
        ) = hdr
        assert tag == TAG_HTWIST_DOT
        data_bytes = _read_exact(f, data_len)
        packed_u8 = torch.from_numpy(
            np.frombuffer(data_bytes, dtype=np.uint8).copy()
        ).reshape(rows, num_blocks, block_stride).to(device=dev)
        (sc_len,) = struct.unpack("<Q", _read_exact(f, 8))
        sc_off = f.tell()
        sc_f16 = np.frombuffer(_read_exact(f, sc_len * 2), dtype="<f2").reshape(rows, num_groups).copy()
        patch_offsets[key] = (sc_off, sc_len, "f16")
        (has_rht,) = struct.unpack("<B", _read_exact(f, 1))
        rht_s = None
        if has_rht:
            (s_len,) = struct.unpack("<Q", _read_exact(f, 8))
            rht_s = torch.from_numpy(np.frombuffer(_read_exact(f, s_len), dtype=np.int8).copy()).to(
                device=dev, dtype=torch.float32
            )
        return {
            "packed": packed_u8,
            "chunks": chunks,
            "k_bits": k_bits,
            "sc0": torch.from_numpy(sc_f16).to(device=dev, dtype=torch.float16),  # compact FP16!
            "gs": group_chunks * 4,
            "rht_signs": rht_s,
            "rht_bs": rht_bs,
            "qmax": qmax,
        }

    print(f"[{profile} {out_suffix}] Loading PACKED {src_fspr} across 2x H200...", flush=True)
    t_load = time.time()
    layers_data: List[dict] = []
    with open(src_fspr, "rb") as f:
        magic = _read_exact(f, 8)
        assert magic == FSPR_MAGIC_V3, f"bad magic {magic!r}"
        hdr_fmt = "<IIIIIIIfdBIIIB"
        (
            d, _inter, n_layers, n_q_h, n_kv_h, hd, vocab, eps, rope_theta,
            tie_emb, n_exp, top_k, moe_inter, norm_topk,
        ) = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        split_l = n_layers // 2  # 47 on cuda:0, 47 + lm_head on cuda:1

        (has_emb,) = struct.unpack("<B", _read_exact(f, 1))
        assert has_emb == 1 and tie_emb == 0
        emb_u16 = read_u16_raw(f).reshape(vocab, d)
        embed_bf16 = torch.from_numpy(emb_u16.view(np.int16)).view(torch.bfloat16).to(device=dev0)
        del emb_u16

        lm_head = read_lin_packed_tracked(f, "lm_head", dev1)
        final_norm = read_f32_tracked(f, "final_norm", dev1)

        for l in range(n_layers):
            dev = dev0 if l < split_l else dev1
            in_n = read_f32_tracked(f, f"L{l}.in_norm", dev)
            post_n = read_f32_tracked(f, f"L{l}.post_norm", dev)
            (has_qn,) = struct.unpack("<B", _read_exact(f, 1))
            q_n = read_f32_tracked(f, f"L{l}.q_norm", dev) if has_qn else None
            (has_kn,) = struct.unpack("<B", _read_exact(f, 1))
            k_n = read_f32_tracked(f, f"L{l}.k_norm", dev) if has_kn else None

            q_p = read_lin_packed_tracked(f, f"L{l}.q", dev)
            k_p = read_lin_packed_tracked(f, f"L{l}.k", dev)
            v_p = read_lin_packed_tracked(f, f"L{l}.v", dev)
            o_p = read_lin_packed_tracked(f, f"L{l}.o", dev)

            (mlp_tag, n_exp_l, _tk, _ntk) = struct.unpack("<BIIB", _read_exact(f, 10))
            assert mlp_tag == TAG_MLP_MOE and n_exp_l == n_exp
            router = read_f32_tracked(f, f"L{l}.router", dev).view(n_exp, d)

            eg_pk, eg_s, eu_pk, eu_s, ed_pk, ed_s, ed_rht = [], [], [], [], [], [], []
            gu_rht = None
            exp_gs, exp_gu_k, exp_dn_k = 128, 3, 2
            gu_chunks, dn_chunks = d // 4, moe_inter // 4
            for e in range(n_exp):
                eg = read_lin_packed_tracked(f, f"L{l}.E{e}.g", dev)
                eu = read_lin_packed_tracked(f, f"L{l}.E{e}.u", dev)
                ed = read_lin_packed_tracked(f, f"L{l}.E{e}.d", dev)
                if e == 0:
                    gu_rht = eg["rht_signs"]
                    exp_gs = eg["gs"]
                    exp_gu_k = eg["k_bits"]
                    exp_dn_k = ed["k_bits"]
                    gu_chunks = eg["chunks"]
                    dn_chunks = ed["chunks"]
                eg_pk.append(eg["packed"]); eg_s.append(eg["sc0"])
                eu_pk.append(eu["packed"]); eu_s.append(eu["sc0"])
                ed_pk.append(ed["packed"]); ed_s.append(ed["sc0"])
                ed_rht.append(ed["rht_signs"])

            (has_sh,) = struct.unpack("<B", _read_exact(f, 1))
            assert has_sh == 0
            (has_shg,) = struct.unpack("<B", _read_exact(f, 1))
            assert has_shg == 0

            layers_data.append({
                "dev": dev, "in_norm": in_n, "post_norm": post_n, "q_norm": q_n, "k_norm": k_n,
                "q": q_p, "k": k_p, "v": v_p, "o": o_p, "router": router,
                "eg_pk": torch.stack(eg_pk, dim=0), "eg_s0": torch.stack(eg_s, dim=0),
                "eu_pk": torch.stack(eu_pk, dim=0), "eu_s0": torch.stack(eu_s, dim=0),
                "ed_pk": torch.stack(ed_pk, dim=0), "ed_s0": torch.stack(ed_s, dim=0),
                "gu_rht": gu_rht, "ed_rht": ed_rht, "exp_gs": exp_gs,
                "exp_gu_k": exp_gu_k, "exp_dn_k": exp_dn_k,
                "gu_chunks": gu_chunks, "dn_chunks": dn_chunks,
            })

    gb0 = torch.cuda.memory_allocated(dev0) / (1024 ** 3)
    gb1 = torch.cuda.memory_allocated(dev1) / (1024 ** 3)
    print(
        f"[{profile} {out_suffix}] Loaded {n_layers}L PACKED in {time.time()-t_load:.1f}s "
        f"(cuda:0={gb0:.1f} GB, cuda:1={gb1:.1f} GB)",
        flush=True,
    )

    rope_by_dev = {
        dev0: _make_rope_tables(seqlen, hd, rope_theta, dev0),
        dev1: _make_rope_tables(seqlen, hd, rope_theta, dev1),
    }

    def eff_sc(s0_f16: torch.Tensor, dl: torch.Tensor) -> torch.Tensor:
        return fp16_round_ste_torch(s0_f16.to(torch.float32) * torch.exp(torch.clamp(dl, -0.50, 0.50)))

    def lin_packed_a7(x_rot_q: torch.Tensor, pk_u8: torch.Tensor, chunks: int, k_bits: int, sc: torch.Tensor, gs: int) -> torch.Tensor:
        if k_bits in (24, 60):
            from twindragon_polytope import unpack_polytope_dot_torch
            wint = unpack_polytope_dot_torch(pk_u8.reshape(-1), pk_u8.shape[0], chunks, k_bits, dtype=torch.int8)
        else:
            wint = unpack_htwist_dot_torch(pk_u8, chunks, k_bits)
        return F.linear(x_rot_q, wint.to(torch.float32) * sc.repeat_interleave(gs, dim=-1))

    # Build trainable FP32 parameters on each layer's GPU
    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []
    router_params: List[nn.Parameter] = []

    p_final_norm = nn.Parameter(final_norm.clone()); norm_params.append(p_final_norm)
    p_dl_head = nn.Parameter(torch.zeros(lm_head["sc0"].shape, device=dev1, dtype=torch.float32))
    scale_params.append(p_dl_head)

    layer_params = []
    for l in range(n_layers):
        ld = layers_data[l]
        dev = ld["dev"]
        lp = {
            "in_norm": nn.Parameter(ld["in_norm"].clone()),
            "post_norm": nn.Parameter(ld["post_norm"].clone()),
            "q_norm": nn.Parameter(ld["q_norm"].clone()),
            "k_norm": nn.Parameter(ld["k_norm"].clone()),
            "router": nn.Parameter(ld["router"].clone()),
            "dl_q": nn.Parameter(torch.zeros(ld["q"]["sc0"].shape, device=dev, dtype=torch.float32)),
            "dl_k": nn.Parameter(torch.zeros(ld["k"]["sc0"].shape, device=dev, dtype=torch.float32)),
            "dl_v": nn.Parameter(torch.zeros(ld["v"]["sc0"].shape, device=dev, dtype=torch.float32)),
            "dl_o": nn.Parameter(torch.zeros(ld["o"]["sc0"].shape, device=dev, dtype=torch.float32)),
            "dl_g": nn.Parameter(torch.zeros(ld["eg_s0"].shape, device=dev, dtype=torch.float32)),
            "dl_u": nn.Parameter(torch.zeros(ld["eu_s0"].shape, device=dev, dtype=torch.float32)),
            "dl_d": nn.Parameter(torch.zeros(ld["ed_s0"].shape, device=dev, dtype=torch.float32)),
        }
        norm_params.extend([lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"]])
        router_params.append(lp["router"])
        scale_params.extend([lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"]])
        layer_params.append(lp)

    def make_layer_fn(l: int):
        ld = layers_data[l]
        dev = ld["dev"]
        h64_d = h64_by_dev[dev]
        cos_d, sin_d = rope_by_dev[dev]
        exp_gs = ld["exp_gs"]
        exp_gu_k = ld["exp_gu_k"]
        exp_dn_k = ld["exp_dn_k"]
        gu_chunks = ld["gu_chunks"]
        dn_chunks = ld["dn_chunks"]

        def _fwd(
            h_in, p_in_n, p_post_n, p_qn, p_kn, p_rt,
            dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d,
        ):
            bsz = h_in.shape[0]
            xn = _rms_norm_f32(h_in, p_in_n, eps)
            xn_q = quantize_act_a7_rht_ste_torch(xn, ld["q"]["rht_signs"], ld["q"]["rht_bs"], h64_d, ld["q"]["gs"], qmax=63)
            q = lin_packed_a7(xn_q, ld["q"]["packed"], ld["q"]["chunks"], ld["q"]["k_bits"], eff_sc(ld["q"]["sc0"], dl_q), ld["q"]["gs"]).view(bsz, seqlen, n_q_h, hd)
            k = lin_packed_a7(xn_q, ld["k"]["packed"], ld["k"]["chunks"], ld["k"]["k_bits"], eff_sc(ld["k"]["sc0"], dl_k), ld["k"]["gs"]).view(bsz, seqlen, n_kv_h, hd)
            v = lin_packed_a7(xn_q, ld["v"]["packed"], ld["v"]["chunks"], ld["v"]["k_bits"], eff_sc(ld["v"]["sc0"], dl_v), ld["v"]["gs"]).view(bsz, seqlen, n_kv_h, hd)

            q = _apply_rope(_rms_norm_f32(q, p_qn, eps).transpose(1, 2), cos_d, sin_d)
            k = _apply_rope(_rms_norm_f32(k, p_kn, eps).transpose(1, 2), cos_d, sin_d)
            v = v.transpose(1, 2)
            kf = k + (k.to(torch.float16).to(torch.float32) - k).detach()
            vf = v + (v.to(torch.float16).to(torch.float32) - v).detach()
            attn = F.scaled_dot_product_attention(q, kf, vf, is_causal=True, enable_gqa=True)
            attn_f = attn.transpose(1, 2).reshape(bsz, seqlen, n_q_h * hd)
            o_q = quantize_act_a7_rht_ste_torch(attn_f, ld["o"]["rht_signs"], ld["o"]["rht_bs"], h64_d, ld["o"]["gs"], qmax=63)
            h_mid = h_in + lin_packed_a7(o_q, ld["o"]["packed"], ld["o"]["chunks"], ld["o"]["k_bits"], eff_sc(ld["o"]["sc0"], dl_o), ld["o"]["gs"])

            xn_m = _rms_norm_f32(h_mid, p_post_n, eps).reshape(-1, d)
            r_log = F.linear(xn_m, p_rt)
            probs = F.softmax(r_log, dim=-1)
            tw, tidx = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk:
                tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            xn_mq = quantize_act_a7_rht_ste_torch(xn_m, ld["gu_rht"], 64, h64_d, exp_gs, qmax=63)
            sg = eff_sc(ld["eg_s0"], dl_g)
            su = eff_sc(ld["eu_s0"], dl_u)
            sd = eff_sc(ld["ed_s0"], dl_d)

            mlp_out = torch.zeros_like(xn_m)
            flat_e = tidx.reshape(-1)
            flat_t = torch.arange(xn_m.shape[0], device=dev).unsqueeze(1).expand(-1, top_k).reshape(-1)
            flat_w = tw.reshape(-1)
            ord_e = torch.argsort(flat_e)
            es, ts, ws = flat_e[ord_e], flat_t[ord_e], flat_w[ord_e]
            cnts = torch.bincount(es, minlength=n_exp).cpu().tolist()
            off = 0
            for e, cnt in enumerate(cnts):
                if cnt == 0:
                    continue
                ti = ts[off : off + cnt]
                we = ws[off : off + cnt].unsqueeze(-1)
                off += cnt
                xeq = xn_mq.index_select(0, ti)
                ge = lin_packed_a7(xeq, ld["eg_pk"][e], gu_chunks, exp_gu_k, sg[e], exp_gs)
                ue = lin_packed_a7(xeq, ld["eu_pk"][e], gu_chunks, exp_gu_k, su[e], exp_gs)
                me = F.silu(ge) * ue
                mq = quantize_act_a7_rht_ste_torch(me, ld["ed_rht"][e], 64, h64_d, exp_gs, qmax=63)
                de = lin_packed_a7(mq, ld["ed_pk"][e], dn_chunks, exp_dn_k, sd[e], exp_gs)
                mlp_out.index_add_(0, ti, de * we)

            return h_mid + mlp_out.view(bsz, seqlen, d)

        return _fwd

    layer_fns = [make_layer_fn(l) for l in range(n_layers)]

    def forward_kl(seq_idx: int, use_ckpt: bool) -> torch.Tensor:
        ids = cal_ids[seq_idx : seq_idx + 1].to(dev0)
        h = F.embedding(ids, embed_bf16).to(torch.float32)
        for l in range(n_layers):
            if l == split_l:
                h = h.to(dev1)
            lp = layer_params[l]
            args = (
                h, lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"], lp["router"],
                lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"],
            )
            h = checkpoint(layer_fns[l], *args, use_reentrant=False) if use_ckpt else layer_fns[l](*args)

        hn = _rms_norm_f32(h, p_final_norm, eps)
        hn_q = quantize_act_a7_rht_ste_torch(hn, lm_head["rht_signs"], lm_head["rht_bs"], h64_by_dev[dev1], lm_head["gs"], qmax=63)
        logits = lin_packed_a7(hn_q, lm_head["packed"], lm_head["chunks"], lm_head["k_bits"], eff_sc(lm_head["sc0"], p_dl_head), lm_head["gs"])
        log_probs = F.log_softmax(logits, dim=-1)

        t_ids = top_ids[seq_idx : seq_idx + 1].to(device=dev1, dtype=torch.long)
        t_p = top_probs[seq_idx : seq_idx + 1].to(device=dev1, dtype=torch.float32)
        t_tail = tail_prob[seq_idx : seq_idx + 1].to(device=dev1, dtype=torch.float32).clamp(min=1e-7)

        q_top_lp = torch.gather(log_probs, dim=-1, index=t_ids)
        q_top_p = q_top_lp.exp().sum(dim=-1)
        q_tail_p = (1.0 - q_top_p).clamp(min=1e-7)

        kl_top = (t_p * (t_p.clamp(min=1e-7).log() - q_top_lp)).sum(dim=-1)
        kl_tail = t_tail * (t_tail.log() - q_tail_p.log())
        return (kl_top + kl_tail).mean()

    @torch.no_grad()
    def eval_val_kl() -> float:
        return float(np.mean([float(forward_kl(vi, use_ckpt=False).item()) for vi in val_idx]))

    val_kl_pre = eval_val_kl()
    best_val_kl = val_kl_pre
    print(f"[{profile} {out_suffix}] Initial Val A7-KL = {val_kl_pre:.5f}", flush=True)

    # Save best_state compactly on CPU (fp16 for dl scales -> only 3.7-14.7 GB RAM, fp32 for norms/routers!)
    all_params = scale_params + norm_params + router_params
    n_sc = len(scale_params)

    def snapshot_state_cpu():
        out = []
        for idx_p, p in enumerate(all_params):
            dt = torch.float16 if idx_p < n_sc else torch.float32
            out.append(p.detach().to(device="cpu", dtype=dt).clone())
        return out

    best_state = snapshot_state_cpu()

    lr_scale, lr_norm, lr_router = E2E_LR_BY_PROFILE[profile]
    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": wd_scale},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
            {"params": router_params, "lr": lr_router, "weight_decay": 0.0},
        ]
    )

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(max(warmup_steps, 1))
        prog = float(s - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng_np = np.random.default_rng(4242)
    step_logs: List[dict] = []
    # Strictly 1-epoch unique sequence stream when teacher pool is large enough!
    one_epoch_order = rng_np.permutation(train_idx).tolist() if len(train_idx) >= steps * grad_accum else None
    eval_every = 20 if teacher_mode == "unif8p" else 10

    for step in range(steps):
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        if one_epoch_order is not None:
            idxs = one_epoch_order[step * grad_accum : (step + 1) * grad_accum]
        else:
            idxs = rng_np.choice(train_idx, size=grad_accum, replace=False).tolist()
        tr_kl = 0.0
        for si in idxs:
            loss = forward_kl(si, use_ckpt=True) / float(grad_accum)
            loss.backward()
            tr_kl += float(loss.item())
        torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        opt.step()
        sched.step()

        if step == 0 or (step + 1) % eval_every == 0 or (step + 1) == steps:
            v_kl = eval_val_kl()
            improved = v_kl < best_val_kl
            if improved:
                best_val_kl = v_kl
                best_state = snapshot_state_cpu()
            pk0 = torch.cuda.max_memory_allocated(dev0) / (1024 ** 3)
            pk1 = torch.cuda.max_memory_allocated(dev1) / (1024 ** 3)
            step_logs.append({
                "step": step + 1, "train_kl": round(tr_kl, 5), "val_kl": round(v_kl, 5),
                "best_val_kl": round(best_val_kl, 5), "step_s": round(time.time() - ts, 1),
            })
            print(
                f"  [{profile} e2e] step {step+1:02d}/{steps} train_kl={tr_kl:.5f} val_kl={v_kl:.5f} "
                f"best={best_val_kl:.5f}{'*' if improved else ''} ({time.time()-ts:.1f}s/step, "
                f"peak={pk0:.1f}/{pk1:.1f} GB, tot={(time.time()-t_start)/60:.1f}m)",
                flush=True,
            )

    # Restore validation-best parameters
    with torch.no_grad():
        for p, s_cpu in zip(all_params, best_state):
            p.copy_(s_cpu.to(device=p.device, dtype=p.dtype))

    # Byte-exact patch source .fspr -> out_fspr directly on Modal Volume!
    print(f"[{profile} {out_suffix}] Byte-exact patching {src_fspr} -> {out_fspr}...", flush=True)
    t_save = time.time()
    tmp_out = f"{out_fspr}.tmp"
    shutil.copyfile(src_fspr, tmp_out)
    with open(tmp_out, "r+b") as f:
        def patch_f32(key: str, tensor: torch.Tensor) -> None:
            off, n, dt = patch_offsets[key]
            assert dt == "f32"
            arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4").reshape(-1)
            assert arr.size == n
            f.seek(off)
            f.write(arr.tobytes())

        def patch_f16(key: str, s0_f16: torch.Tensor, dl: torch.Tensor) -> None:
            off, n, dt = patch_offsets[key]
            assert dt == "f16"
            sc = eff_sc(s0_f16, dl).detach().to(torch.float16).cpu().numpy()
            arr = np.ascontiguousarray(sc, dtype="<f2").reshape(-1)
            assert arr.size == n
            f.seek(off)
            f.write(arr.tobytes())

        with torch.no_grad():
            patch_f16("lm_head", lm_head["sc0"], p_dl_head)
            patch_f32("final_norm", p_final_norm)
            for l in range(n_layers):
                ld = layers_data[l]
                lp = layer_params[l]
                patch_f32(f"L{l}.in_norm", lp["in_norm"])
                patch_f32(f"L{l}.post_norm", lp["post_norm"])
                patch_f32(f"L{l}.q_norm", lp["q_norm"])
                patch_f32(f"L{l}.k_norm", lp["k_norm"])
                patch_f32(f"L{l}.router", lp["router"])
                patch_f16(f"L{l}.q", ld["q"]["sc0"], lp["dl_q"])
                patch_f16(f"L{l}.k", ld["k"]["sc0"], lp["dl_k"])
                patch_f16(f"L{l}.v", ld["v"]["sc0"], lp["dl_v"])
                patch_f16(f"L{l}.o", ld["o"]["sc0"], lp["dl_o"])
                sg_all = eff_sc(ld["eg_s0"], lp["dl_g"]).detach().to(torch.float16).cpu().numpy()
                su_all = eff_sc(ld["eu_s0"], lp["dl_u"]).detach().to(torch.float16).cpu().numpy()
                sd_all = eff_sc(ld["ed_s0"], lp["dl_d"]).detach().to(torch.float16).cpu().numpy()
                for e in range(n_exp):
                    for tag_e, arr_e in (("g", sg_all[e]), ("u", su_all[e]), ("d", sd_all[e])):
                        off, n, dt = patch_offsets[f"L{l}.E{e}.{tag_e}"]
                        raw = np.ascontiguousarray(arr_e, dtype="<f2").reshape(-1)
                        assert raw.size == n and dt == "f16"
                        f.seek(off)
                        f.write(raw.tobytes())

    os.replace(tmp_out, out_fspr)
    print(f"[{profile} {out_suffix}] Patched {out_fspr} in {time.time()-t_save:.1f}s", flush=True)

    res = {
        "model": HF_REPO,
        "profile": profile,
        "src_suffix": src_suffix,
        "out_suffix": out_suffix,
        "fspr_path": out_fspr,
        "steps": steps,
        "grad_accum": grad_accum,
        "val_kl_pre": round(val_kl_pre, 5),
        "val_kl_post": round(best_val_kl, 5),
        "val_kl_rel_change_pct": round((best_val_kl - val_kl_pre) / max(val_kl_pre, 1e-9) * 100.0, 2),
        "elapsed_s": round(time.time() - t_start, 1),
        "step_logs": step_logs,
    }
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.local_entrypoint()
def main(
    stage: str = "all",
    profiles: str = "moe-h23,moe-h3",
    gd_steps: int = 40,
    cd_sweeps: int = 2,
    ft_steps: int = 20,
    e2e_steps: int = 80,
    bw_suffix: str = "mixed-blockwise-a7",
    e2e_suffix: str = "mixed-bw-e2e-kl-a7",
    use_6p_cal: bool = False,
    cal_samples: int = 128,
    teacher_mode: str = "mixed128",
    wd_scale: float = 1e-4,
    force: bool = False,
):
    prof_list = [p.strip() for p in profiles.split(",") if p.strip()]
    out_summary: Dict[str, object] = {"model": HF_REPO, "profiles": prof_list}

    if stage in ("all", "prepare"):
        print("=== Stage 0: Download 235B + Streaming BF16 Teacher & Eval Probes ===", flush=True)
        out_summary["prepare"] = prepare_235b_teacher_and_eval_probes.remote(force=force)

    if stage == "prepare_unif8p":
        print("=== Stage 0b: 4x H200 Resident BF16 235B Teacher Probes on Uniform-8P (1024x1024) ===", flush=True)
        out_summary["prepare_unif8p"] = prepare_235b_unif8p_teacher_probes.remote(128, 1024, 64, force)

    if stage in ("all", "blockwise"):
        print(f"=== Stage 1: Parallel Streaming Blockwise A7 PTQ ({bw_suffix}, 6p={use_6p_cal}, n={cal_samples}) for {prof_list} ===", flush=True)
        handles = {
            p: run_blockwise_a7_qwen235b.spawn(
                p, cal_samples=cal_samples, gd_steps=gd_steps, cd_sweeps=cd_sweeps, ft_steps=ft_steps,
                suffix=bw_suffix, use_6p_cal=use_6p_cal, force=force,
            )
            for p in prof_list
        }
        out_summary["blockwise"] = {p: h.get() for p, h in handles.items()}

    if stage in ("all", "e2e"):
        print(f"=== Stage 2: Parallel Full-94L E2E KL A7 ({e2e_suffix}, teacher={teacher_mode}, steps={e2e_steps}) for {prof_list} ===", flush=True)
        handles = {
            p: run_e2e_kl_a7_qwen235b.spawn(
                p, src_suffix=bw_suffix, out_suffix=e2e_suffix, steps=e2e_steps,
                teacher_mode=teacher_mode, wd_scale=wd_scale, force=force,
            )
            for p in prof_list
        }
        out_summary["e2e"] = {p: h.get() for p, h in handles.items()}

    out_json = REPO_ROOT / "docs" / f"qwen3_235b_{e2e_suffix.replace('-', '_')}_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_summary, indent=2))
    print(f"Saved summary -> {out_json}", flush=True)
