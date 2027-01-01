#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Stage 2 Pipeline: Dense `Llama-3.3-70B-Instruct` (`unsloth/Llama-3.3-70B-Instruct`, ungated)
Full Twindragon Saturated v2 Ladder (`Td-24`, `Td-600`, `Td-h2`, `Td-h23`, `Td-h3`):

  80 dense layers, d=8192, intermediate=28672, GQA 64Q/8KV (hd=128), Llama3 RoPE scaling.
  - Stage 0 (`prepare`): 1x H100 — downloads model, builds Llama-3 `uniform-8p` corpus from
    cached 8-pillar pool text, streams 80 layers to cache BF16 top-64 + tail teacher probes.
  - Stage 1 (`blockwise`): 1x H200 per profile — sequential error-compensated Blockwise A7
    PTQ with GQA VO & SwiGLU free-column gauges + Null-Space Fiber GD + exact Block-4 LDLQ +
    2-sweep exact 4D CD + 25-step differentiable blockwise A7 alignment -> `.fspr` v4 (`FSPR0004`).
  - Stage 2 (`e2e`): 1x H200 per profile — full 80-layer End-to-End Real-A7 Teacher KL
    Distillation on `uniform-8p` (160 steps, grad_accum=4), byte-exact patching `.fspr` v4!

Usage:
  uvx modal run --detach scripts/modal_llama70b_quant.py --stage prepare
  uvx modal run --detach scripts/modal_llama70b_quant.py --stage blockwise --profiles Td-24,Td-600,Td-h2,Td-h23,Td-h3
  uvx modal run --detach scripts/modal_llama70b_quant.py --stage e2e --profiles Td-24,Td-600,Td-h2,Td-h23,Td-h3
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

APP_NAME = "twindragon-llama70b-quant"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
HF_REPO = "unsloth/Llama-3.3-70B-Instruct"
MODEL_KEY = "llama-3.3-70b-instruct"
REPO_ROOT = Path(__file__).resolve().parent.parent

# profile -> (attn_k, head_k, mlp_gu_k, mlp_dn_k, group_size)
PROFILES: Dict[str, Tuple[int, int, int, int, int]] = {
    "Td-24":  (2, 5, 24, 24, 128),  # ~1.76 bpw body (~15.1 GiB) — head-to-head vs IQ1_M (~1.88 bpw)
    "Td-600": (2, 5, 60, 60, 128),  # ~2.22 bpw body (~19.0 GiB) — head-to-head vs QTIP-2Bit & IQ2_XS
    "Td-h2":  (3, 5, 2, 2, 128),    # ~2.55 bpw body (~21.8 GiB) — head-to-head vs IQ2_M / Q2_K
    "Td-h23": (3, 5, 2, 3, 128),    # ~2.83 bpw body (~24.2 GiB) — fits 32 GB GPU / 36 GB M3 Max!
    "Td-h3":  (4, 5, 3, 3, 128),    # ~3.55 bpw body (~30.4 GiB) — head-to-head vs QTIP-3Bit & Q3_K_M
}

quant_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential", "curl", "ca-certificates")
    .pip_install(
        "torch>=2.5.1",
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "hf_transfer>=0.1.8",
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
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/python", copy=True)
)

app = modal.App(APP_NAME, image=quant_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


class DenseSafetensorsIndex:
    """Memory-mapped single-layer safetensors loader for Dense Llama-3 models."""

    def __init__(self, hf_dir: str) -> None:
        self.hf_dir = Path(hf_dir)
        idx_path = self.hf_dir / "model.safetensors.index.json"
        self.weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

    def load_tensors(self, names: List[str], device: str = "cuda") -> Dict[str, "torch.Tensor"]:
        from safetensors import safe_open
        by_file: Dict[str, List[str]] = {}
        for nm in names:
            by_file.setdefault(self.weight_map[nm], []).append(nm)
        out = {}
        for fn, keys in by_file.items():
            with safe_open(str(self.hf_dir / fn), framework="pt", device=device) as sf:
                for k in keys:
                    out[k] = sf.get_tensor(k)
        return out

    def load_layer(self, l: int, device: str = "cuda") -> dict:
        import torch
        p = f"model.layers.{l}"
        keys = [
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.mlp.gate_proj.weight",
            f"{p}.mlp.up_proj.weight",
            f"{p}.mlp.down_proj.weight",
        ]
        ts = self.load_tensors(keys, device=device)
        return {
            "in_norm": ts[f"{p}.input_layernorm.weight"].to(torch.float32),
            "post_norm": ts[f"{p}.post_attention_layernorm.weight"].to(torch.float32),
            "w_q": ts[f"{p}.self_attn.q_proj.weight"].to(torch.bfloat16),
            "w_k": ts[f"{p}.self_attn.k_proj.weight"].to(torch.bfloat16),
            "w_v": ts[f"{p}.self_attn.v_proj.weight"].to(torch.bfloat16),
            "w_o": ts[f"{p}.self_attn.o_proj.weight"].to(torch.bfloat16),
            "w_g": ts[f"{p}.mlp.gate_proj.weight"].to(torch.bfloat16),
            "w_u": ts[f"{p}.mlp.up_proj.weight"].to(torch.bfloat16),
            "w_d": ts[f"{p}.mlp.down_proj.weight"].to(torch.bfloat16),
        }


def _make_llama3_rope_tables(seqlen: int, hd: int, rope_theta: float, rope_scaling: Optional[dict], device):
    """Exact bit-for-bit match to Rust `build_rope_tables_scaled` for Llama-3 RoPE scaling."""
    import torch
    half = hd // 2
    inv_freqs = []
    for i in range(half):
        base = 1.0 / (rope_theta ** ((2.0 * i) / float(hd)))
        if rope_scaling and str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").lower() == "llama3":
            factor = float(rope_scaling["factor"])
            low_f = float(rope_scaling["low_freq_factor"])
            high_f = float(rope_scaling["high_freq_factor"])
            orig = float(rope_scaling["original_max_position_embeddings"])
            wavelen = 2.0 * math.pi / base
            low_wl = orig / low_f
            high_wl = orig / high_f
            if wavelen < high_wl:
                freq = base
            elif wavelen > low_wl:
                freq = base / factor
            else:
                smooth = (orig / wavelen - low_f) / (high_f - low_f)
                freq = (1.0 - smooth) * base / factor + smooth * base
        else:
            freq = base
        inv_freqs.append(freq)
    inv_f = torch.tensor(inv_freqs, dtype=torch.float64, device=device)
    pos = torch.arange(seqlen, dtype=torch.float64, device=device)
    angles = torch.outer(pos, inv_f)
    return angles.cos().to(torch.float32), angles.sin().to(torch.float32)


def _rms_norm_f32(x, w, eps: float):
    import torch
    xf = x.to(torch.float32)
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def _apply_rope(x, cos, sin):
    import torch
    hd2 = x.shape[-1] // 2
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :hd2], x[..., hd2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def _bf16_dense_layer_forward(x, lw, cos, sin, n_q_h: int, n_kv_h: int, hd: int, eps: float):
    import torch
    import torch.nn.functional as F
    bsz, seqlen, _ = x.shape
    xn = _rms_norm_f32(x, lw["in_norm"], eps).to(torch.bfloat16)
    q = _apply_rope(F.linear(xn, lw["w_q"]).view(bsz, seqlen, n_q_h, hd).transpose(1, 2).float(), cos, sin).to(torch.bfloat16)
    k = _apply_rope(F.linear(xn, lw["w_k"]).view(bsz, seqlen, n_kv_h, hd).transpose(1, 2).float(), cos, sin).to(torch.bfloat16)
    v = F.linear(xn, lw["w_v"]).view(bsz, seqlen, n_kv_h, hd).transpose(1, 2)
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    o_in = attn.transpose(1, 2).reshape(bsz, seqlen, n_q_h * hd)
    h_mid = x + F.linear(o_in, lw["w_o"])

    xn2 = _rms_norm_f32(h_mid, lw["post_norm"], eps).to(torch.bfloat16)
    g = F.linear(xn2, lw["w_g"]).float()
    u = F.linear(xn2, lw["w_u"]).float()
    mid = (F.silu(g) * u).to(torch.bfloat16)
    return h_mid + F.linear(mid, lw["w_d"])


def _ensure_hf_downloaded(hf_dir: str) -> None:
    from huggingface_hub import snapshot_download
    p = Path(hf_dir)
    if (p / "model.safetensors.index.json").exists() and (p / "tokenizer.json").exists():
        return
    p.mkdir(parents=True, exist_ok=True)
    print(f"[download] Pulling {HF_REPO} -> {hf_dir} via hf_transfer...", flush=True)
    t0 = time.time()
    snapshot_download(
        repo_id=HF_REPO,
        local_dir=str(p),
        ignore_patterns=["*.bin", "*.pt", "original/*"],
    )
    print(f"[download] Done in {time.time()-t0:.1f}s", flush=True)
    vol.commit()


def _build_llama3_unif8p_tokens(hf_dir: str, n_per_pillar: int = 128, seqlen: int = 1024):
    """Build exact 8-pillar `uniform-8p` Llama-3 token tensor with mandatory BOS (128000) at pos 0."""
    import torch
    from transformers import AutoTokenizer

    out_tok = Path(CACHE_DIR) / f"cal_unif8p_bos_{MODEL_KEY}_{8*n_per_pillar}x{seqlen}.pt"
    if out_tok.exists():
        return torch.load(out_tok, weights_only=True)

    qtok = AutoTokenizer.from_pretrained(f"{CACHE_DIR}/hf/qwen3-30b-a3b", use_fast=True)
    ltok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    bos = ltok.bos_token_id if ltok.bos_token_id is not None else 128000
    eos = ltok.eos_token_id or 128001
    pillars = [
        "olmoe_dclm", "olmoe_starcoder", "olmoe_stem_wiki", "olmoe_math",
        "dolmino_qa_tagged", "onpolicy_chat_qa", "onpolicy_code", "onpolicy_think_math",
    ]
    per_tr = n_per_pillar - 4  # 4 val + 124 train per pillar -> 32 val + 992 train = 1024 seqs
    val_l, tr_l = [], []
    body_len = seqlen - 1
    for p in pillars:
        pt = Path(CACHE_DIR) / "pillar_pool" / f"qwen3-30b-a3b__{p}__256x1024_k64.pt"
        td = torch.load(pt, weights_only=True)
        q_ids = td["input_ids"]  # [256, 1024]
        texts = [qtok.decode(q_ids[i].tolist(), skip_special_tokens=True) for i in range(q_ids.shape[0])]
        stream: List[int] = []
        for tx in texts:
            stream.extend(ltok(tx, add_special_tokens=False).input_ids)
            stream.append(eos)
        need = n_per_pillar * body_len
        while len(stream) < need:
            stream.extend(stream[: need - len(stream)])
        body = torch.tensor(stream[:need], dtype=torch.long).view(n_per_pillar, body_len)
        bos_col = torch.full((n_per_pillar, 1), int(bos), dtype=torch.long)
        arr = torch.cat([bos_col, body], dim=1)
        val_l.append(arr[0:4])
        tr_l.append(arr[4 : 4 + per_tr])
        del td

    val_ids = torch.cat(val_l, dim=0)  # [32, seqlen]
    tr_inter = []
    for k in range(per_tr):
        for b in tr_l:
            tr_inter.append(b[k])
    tr_ids = torch.stack(tr_inter, dim=0)  # [992, seqlen]
    cal_ids = torch.cat([val_ids, tr_ids], dim=0).contiguous()  # [1024, seqlen]
    torch.save(cal_ids, out_tok)
    vol.commit()
    print(f"[unif8p_bos] Saved Llama-3 8-pillar BOS-prefixed tokens {tuple(cal_ids.shape)} (bos={bos}) -> {out_tok}", flush=True)
    return cal_ids


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=128 * 1024, timeout=7200)
def prepare_llama70b_teacher(n_per_pillar: int = 128, seqlen: int = 1024, topk: int = 64, force: bool = False) -> str:
    """Stage 0: Download Llama-3.3-70B-Instruct & stream 80 layers for exact BF16 top-64 teacher probes."""
    import torch
    import torch.nn.functional as F

    try:
        vol.reload()
    except Exception:
        pass

    n_total = 8 * n_per_pillar
    out_pt = Path(CACHE_DIR) / f"e2e_teacher_unif8p_bos_{MODEL_KEY}_{n_total}x{seqlen}_k{topk}.pt"
    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    _ensure_hf_downloaded(hf_dir)
    cal_ids = _build_llama3_unif8p_tokens(hf_dir, n_per_pillar=n_per_pillar, seqlen=seqlen)

    if (not force) and out_pt.exists():
        print(f"[cache hit] Llama-70B teacher probes already at {out_pt}", flush=True)
        return str(out_pt)

    cfg = json.loads((Path(hf_dir) / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    d = int(cfg["hidden_size"])
    n_q_h = int(cfg["num_attention_heads"])
    n_kv_h = int(cfg["num_key_value_heads"])
    hd = int(cfg.get("head_dim", d // n_q_h))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 500_000.0))
    rope_scaling = cfg.get("rope_scaling")

    device = torch.device("cuda")
    loader = DenseSafetensorsIndex(hf_dir)
    cos_cal, sin_cal = _make_llama3_rope_tables(seqlen, hd, rope_theta, rope_scaling, device)

    t0 = time.time()
    print(f"[Llama-70B Stage 0] Streaming 80 BF16 layers over {n_total}x{seqlen} unif8p tokens...", flush=True)
    with torch.no_grad():
        emb_w = loader.load_tensors(["model.embed_tokens.weight"], device="cuda")["model.embed_tokens.weight"].to(torch.bfloat16)
        h_cal = torch.empty((n_total, seqlen, d), dtype=torch.bfloat16)  # ~17.2 GB CPU RAM
        for i in range(0, n_total, 8):
            h_cal[i : i + 8] = F.embedding(cal_ids[i : i + 8].to(device), emb_w).cpu()
        del emb_w
        torch.cuda.empty_cache()

        for l in range(n_layers):
            tl = time.time()
            lw = loader.load_layer(l, device="cuda")
            for i in range(0, n_total, 8):
                x = h_cal[i : i + 8].to(device)
                h_cal[i : i + 8] = _bf16_dense_layer_forward(x, lw, cos_cal, sin_cal, n_q_h, n_kv_h, hd, eps).cpu()
            del lw
            if l == 0 or (l + 1) % 10 == 0 or (l + 1) == n_layers:
                print(f"  [Llama-70B Stage 0] L{l:02d}/{n_layers-1} ({time.time()-tl:.1f}s, elapsed={(time.time()-t0)/60:.1f}m)", flush=True)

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
    print(f"[Llama-70B Stage 0] Saved {out_pt} ({out_pt.stat().st_size/(1024**2):.1f} MB) in {(time.time()-t0)/60:.1f}m", flush=True)
    return str(out_pt)


@app.function(volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=28800)
def run_blockwise_a7_llama70b(
    profile: str,
    cal_samples: int = 128,
    cal_seqlen: int = 1024,
    gd_steps: int = 40,
    cd_sweeps: int = 2,
    ft_steps: int = 25,
    suffix: str = "v2-ngd-blockwise",
    force: bool = False,
) -> dict:
    """
    Stage 1: Streaming 1-layer-at-a-time Sequential Error-Compensated Blockwise A7-Aware PTQ
    for Dense `Llama-3.3-70B-Instruct` on 1x H200-141GB -> native `.fspr` v4 (`FSPR0004`).
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    sys.path.insert(0, "/workspace/python")
    from export_tdgn import FsprV4StreamingWriter, f32_to_bf16_u16
    from twindragon_htwist import (
        compute_free_column_gauge_batch_torch,
        compute_gqa_vo_column_gauge_torch,
        fp16_round_ste_torch,
        hadamard_matrix_np,
        prepare_hessian_torch,
        quantize_act_a7_rht_ste_torch,
        quantize_htwist_torch,
    )
    from twindragon_polytope import F24_LUT_NP, F600_LUT_NP, quantize_polytope_batch_torch

    try:
        vol.reload()
    except Exception:
        pass

    fspr_out_path = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{suffix}.fspr"
    meta_out_path = Path(CACHE_DIR) / "cal_results" / f"{MODEL_KEY}__{profile}__{suffix}.json"
    if (not force) and os.path.exists(fspr_out_path) and meta_out_path.exists():
        cached = json.loads(meta_out_path.read_text())
        print(f"[cache hit] Llama-70B {profile} {suffix} already exists", flush=True)
        return cached

    t_start = time.time()
    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    cfg = json.loads((Path(hf_dir) / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    d = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_q_h = int(cfg["num_attention_heads"])
    n_kv_h = int(cfg["num_key_value_heads"])
    hd = int(cfg.get("head_dim", d // n_q_h))
    vocab = int(cfg["vocab_size"])
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 500_000.0))
    rope_scaling = cfg.get("rope_scaling")
    tie_emb = bool(cfg.get("tie_word_embeddings", False))

    attn_k, head_k, mlp_gu_k, mlp_dn_k, gs = PROFILES[profile]
    vo_max_ratio = 1.6 if (3 <= attn_k <= 5) else 2.4
    ffn_max_ratio = 1.6 if (3 <= mlp_dn_k <= 5) else 2.5

    all_ids = _build_llama3_unif8p_tokens(hf_dir, n_per_pillar=128, seqlen=cal_seqlen)
    n_val = 16
    cal_ids = torch.cat([all_ids[0:n_val], all_ids[32 : 32 + cal_samples]], dim=0).contiguous()
    n_seq, seqlen = cal_ids.shape
    val_idx = list(range(0, n_val))
    train_idx = list(range(n_val, n_seq))

    loader = DenseSafetensorsIndex(hf_dir)
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)
    rope_cos, rope_sin = _make_llama3_rope_tables(seqlen, hd, rope_theta, rope_scaling, device)

    shard_dir = Path(CACHE_DIR) / "fspr_shards" / f"{MODEL_KEY}-{profile}-{suffix}"
    if force and shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    header_bin = shard_dir / "header.bin"
    state_pt = shard_dir / "resume_state.pt"

    if not header_bin.exists():
        print(f"[Llama-70B {profile}] Quantizing lm_head (H{head_k}) & writing FSPR0004 header...", flush=True)
        with torch.no_grad():
            hdr_ts = loader.load_tensors(["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"], device="cuda")
            res_head = quantize_htwist_torch(
                hdr_ts["lm_head.weight"], k_bits=head_k, group_size=128, rht_block_size=0, rht_seed=0,
                prepared_h=None, compute_dtype=torch.float32, return_packed=True,
            )
            emb_u16 = None if tie_emb else f32_to_bf16_u16(hdr_ts["model.embed_tokens.weight"].float().cpu().numpy())
            fn_f32 = hdr_ts["model.norm.weight"].float().cpu().numpy()
            w_hdr = FsprV4StreamingWriter(str(header_bin))
            w_hdr.write_header(
                hidden_size=d,
                intermediate_size=inter,
                num_hidden_layers=n_layers,
                num_attention_heads=n_q_h,
                num_key_value_heads=n_kv_h,
                head_dim=hd,
                vocab_size=vocab,
                rms_norm_eps=eps,
                rope_theta=rope_theta,
                tie_word_embeddings=tie_emb,
                rope_scaling=rope_scaling,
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

    start_layer = 0
    layer_logs: List[dict] = []
    if state_pt.exists():
        st = torch.load(state_pt, weights_only=False)
        start_layer = int(st["next_layer"])
        hidden_bf16 = st["hidden_bf16"]
        hidden_quant = st["hidden_quant"]
        layer_logs = list(st["layer_logs"])
        print(f"[Llama-70B {profile}] Resuming from L{start_layer}/{n_layers}", flush=True)
    else:
        with torch.no_grad():
            emb_w = loader.load_tensors(["model.embed_tokens.weight"], device="cuda")["model.embed_tokens.weight"].to(torch.bfloat16)
            hidden_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
            for i in range(0, n_seq, 4):
                hidden_bf16[i : i + 4] = F.embedding(cal_ids[i : i + 4].to(device), emb_w).cpu()
            del emb_w
            torch.cuda.empty_cache()
        hidden_quant = hidden_bf16.clone()

    def quant_one(w_t, prep_h, k_bits: int, rht_seed: int, g_cfg: dict, pg_cfg: dict) -> dict:
        if k_bits in (24, 60):
            # quantize_polytope_batch_torch expects [B, R, C] and a batched prepared_h_batch dict
            prep_h_b = {
                "batch": 1,
                "cols": prep_h["cols"],
                "rht_block_size": prep_h["rht_block_size"],
                "signs_np": prep_h["signs_np"][None] if prep_h["signs_np"] is not None else None,
                "signs_t": prep_h["signs_t"].unsqueeze(0) if prep_h["signs_t"] is not None else None,
                "h_mat": prep_h["h_mat"],
                "h_rot": prep_h["h_rot"].unsqueeze(0),
                "damp_ratio": prep_h["damp_ratio"],
                "d_blocks": prep_h["d_blocks"].unsqueeze(0),
                "l_blocks": prep_h["l_blocks"].unsqueeze(0),
                "dtype": prep_h["dtype"],
            }
            r = quantize_polytope_batch_torch(
                w_t.unsqueeze(0), prep_h_b, k_bits=k_bits, group_size=gs,
                cd_sweeps=cd_sweeps, gauge_refine=pg_cfg,
            )[0]
            return {
                "indices": r.indices, "group_scales": r.group_scales,
                "k_bits": k_bits, "group_size": gs, "rht_signs": r.rht_signs,
                "rht_block_size": 64, "qmax": 63,
            }
        r = quantize_htwist_torch(
            w_t, k_bits=k_bits, group_size=gs, rht_block_size=64, rht_seed=rht_seed,
            prepared_h=prep_h, compute_dtype=torch.float32, return_packed=True, gauge_refine=g_cfg,
        )
        return {
            "q_odd": r.q_odd, "twists": r.twists, "group_scales": r.group_scales,
            "k_bits": k_bits, "group_size": gs, "rht_signs": r.rht_signs,
            "rht_block_size": 64, "qmax": 63,
        }

    def slice_pk(pk: dict, r0: int, r1: int) -> dict:
        if pk["k_bits"] in (24, 60):
            return {**pk, "indices": pk["indices"][r0:r1], "group_scales": pk["group_scales"][r0:r1]}
        return {**pk, "q_odd": pk["q_odd"][r0:r1], "twists": pk["twists"][r0:r1], "group_scales": pk["group_scales"][r0:r1]}

    def decode_i8(pk: dict) -> torch.Tensor:
        if pk["k_bits"] in (24, 60):
            lut_t = torch.from_numpy(F24_LUT_NP if pk["k_bits"] == 24 else F600_LUT_NP).to(device=device, dtype=torch.int8)
            idx_t = torch.from_numpy(pk["indices"]).to(device=device, dtype=torch.long)
            return lut_t[idx_t].reshape(idx_t.shape[0], -1)
        qt = torch.from_numpy(pk["q_odd"]).to(device=device, dtype=torch.int16)
        twt = torch.from_numpy(pk["twists"]).to(device=device, dtype=torch.uint8)
        a, b, c, dd = qt[..., 0], qt[..., 1], qt[..., 2], qt[..., 3]
        qb = torch.stack([-a + b, -a - b, -c + dd, -c - dd], dim=-1)
        wq = torch.where(twt.unsqueeze(-1) == 1, qb, qt)
        return wq.reshape(pk["q_odd"].shape[0], -1).to(torch.int8)

    damp_ratio = 0.05
    gauge_cfg = {"steps": gd_steps, "mode": "unprojected", "refine_scales_h": True, "scale_update_every": max(15, gd_steps // 4), "cd_sweeps": cd_sweeps}
    poly_gauge_cfg = {**gauge_cfg, "poly_mu_ratio": 0.02, "poly_lr": 0.50}

    for l in range(start_layer, n_layers):
        tl = time.time()
        base_seed = (l + 1) * 1009
        lw = loader.load_layer(l, device="cuda")

        target_out_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
        h_o = torch.zeros((d, d), device=device, dtype=torch.float64)
        h_mlp = torch.zeros((d, d), device=device, dtype=torch.float64)
        h_dn = torch.zeros((inter, inter), device=device, dtype=torch.float32)  # 3.29 GB on H200
        n_tok = 0

        with torch.no_grad():
            for i in range(0, n_seq, 4):
                xb = hidden_bf16[i : i + 4].to(device)
                target_out_bf16[i : i + 4] = _bf16_dense_layer_forward(xb, lw, rope_cos, rope_sin, n_q_h, n_kv_h, hd, eps).cpu()

            for i in train_idx:
                xq = hidden_quant[i : i + 1].to(device)
                xn = _rms_norm_f32(xq, lw["in_norm"], eps)
                x2 = xn.reshape(-1, d)
                h_attn.addmm_(x2.to(torch.float64).T, x2.to(torch.float64))
                n_tok += x2.shape[0]

                xn_b = xn.to(torch.bfloat16)
                q = _apply_rope(F.linear(xn_b, lw["w_q"]).view(1, seqlen, n_q_h, hd).transpose(1, 2).float(), rope_cos, rope_sin).to(torch.bfloat16)
                k = _apply_rope(F.linear(xn_b, lw["w_k"]).view(1, seqlen, n_kv_h, hd).transpose(1, 2).float(), rope_cos, rope_sin).to(torch.bfloat16)
                v = F.linear(xn_b, lw["w_v"]).view(1, seqlen, n_kv_h, hd).transpose(1, 2)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                o_in = attn.transpose(1, 2).reshape(-1, d)
                h_o.addmm_(o_in.to(torch.float64).T, o_in.to(torch.float64))
                h_mid = xq + F.linear(o_in.view(1, seqlen, d), lw["w_o"])

                xn2 = _rms_norm_f32(h_mid, lw["post_norm"], eps).reshape(-1, d)
                h_mlp.addmm_(xn2.to(torch.float64).T, xn2.to(torch.float64))
                xn2_b = xn2.to(torch.bfloat16)
                mid = F.silu(F.linear(xn2_b, lw["w_g"]).float()) * F.linear(xn2_b, lw["w_u"]).float()
                h_dn.addmm_(mid.T, mid)

            h_attn = (h_attn / max(n_tok, 1)).float()
            h_o = (h_o / max(n_tok, 1)).float()
            h_mlp = (h_mlp / max(n_tok, 1)).float()
            h_dn.div_(float(max(n_tok, 1)))

            # GQA VO free-column gauge
            s_v, s_o = compute_gqa_vo_column_gauge_torch(lw["w_o"], h_o, n_q_h, n_kv_h, hd, alpha=0.5, max_ratio=vo_max_ratio)
            w_v_work = (lw["w_v"].float() * s_v.unsqueeze(-1)).to(torch.bfloat16)
            w_o_work = (lw["w_o"].float() / s_o.unsqueeze(0)).to(torch.bfloat16)
            h_o_cur = h_o * s_o.unsqueeze(1) * s_o.unsqueeze(0)

            prep_attn = prepare_hessian_torch(0.5 * (h_attn + h_attn.T), rht_block_size=64, rht_seed=base_seed + 1, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            w_qkv = torch.cat([lw["w_q"], lw["w_k"], w_v_work], dim=0)
            qkv_pk = quant_one(w_qkv, prep_attn, attn_k, base_seed + 1, gauge_cfg, poly_gauge_cfg)
            qr, kr = lw["w_q"].shape[0], lw["w_k"].shape[0]
            q_pk = slice_pk(qkv_pk, 0, qr)
            k_pk = slice_pk(qkv_pk, qr, qr + kr)
            v_pk = slice_pk(qkv_pk, qr + kr, w_qkv.shape[0])
            del prep_attn, w_qkv, w_v_work, h_attn

            prep_o = prepare_hessian_torch(0.5 * (h_o_cur + h_o_cur.T), rht_block_size=64, rht_seed=base_seed + 4, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            o_pk = quant_one(w_o_work, prep_o, attn_k, base_seed + 4, gauge_cfg, poly_gauge_cfg)
            del prep_o, w_o_work, h_o, h_o_cur

            # SwiGLU free-column gauge
            s_ffn = compute_free_column_gauge_batch_torch(lw["w_d"].unsqueeze(0), h_dn.unsqueeze(0), alpha=0.5, max_ratio=ffn_max_ratio)[0]
            w_u_work = (lw["w_u"].float() * s_ffn.unsqueeze(-1)).to(torch.bfloat16)
            w_d_work = (lw["w_d"].float() / s_ffn.unsqueeze(0)).to(torch.bfloat16)
            h_dn.mul_(s_ffn.unsqueeze(1)).mul_(s_ffn.unsqueeze(0))

            prep_mlp = prepare_hessian_torch(0.5 * (h_mlp + h_mlp.T), rht_block_size=64, rht_seed=base_seed + 5, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            w_gu = torch.cat([lw["w_g"], w_u_work], dim=0)
            gu_pk = quant_one(w_gu, prep_mlp, mlp_gu_k, base_seed + 5, gauge_cfg, poly_gauge_cfg)
            g_pk = slice_pk(gu_pk, 0, inter)
            u_pk = slice_pk(gu_pk, inter, 2 * inter)
            del prep_mlp, w_gu, w_u_work, h_mlp

            # Symmetrize & prepare 28672x28672 Hessian for down_proj
            h_dn.add_(h_dn.T.clone()).mul_(0.5)
            prep_dn = prepare_hessian_torch(h_dn, rht_block_size=64, rht_seed=base_seed + 6, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            d_pk = quant_one(w_d_work, prep_dn, mlp_dn_k, base_seed + 6, gauge_cfg, poly_gauge_cfg)
            del prep_dn, h_dn, w_d_work

            in_norm_init = lw["in_norm"].clone()
            post_norm_init = lw["post_norm"].clone()
            del lw
            torch.cuda.empty_cache()

        # Step 3: 25-step Differentiable Blockwise Real-A7 Alignment of FP16 scales & norms
        wint_q, wint_k, wint_v, wint_o = decode_i8(q_pk), decode_i8(k_pk), decode_i8(v_pk), decode_i8(o_pk)
        wint_g, wint_u, wint_d = decode_i8(g_pk), decode_i8(u_pk), decode_i8(d_pk)
        r_qkv = torch.from_numpy(q_pk["rht_signs"]).to(device=device, dtype=torch.float32)
        r_o = torch.from_numpy(o_pk["rht_signs"]).to(device=device, dtype=torch.float32)
        r_gu = torch.from_numpy(g_pk["rht_signs"]).to(device=device, dtype=torch.float32)
        r_dn = torch.from_numpy(d_pk["rht_signs"]).to(device=device, dtype=torch.float32)

        sc0 = {nm: torch.from_numpy(pk["group_scales"]).to(device=device, dtype=torch.float32)
               for nm, pk in [("q", q_pk), ("k", k_pk), ("v", v_pk), ("o", o_pk), ("g", g_pk), ("u", u_pk), ("d", d_pk)]}
        dls = {nm: nn.Parameter(torch.zeros_like(v)) for nm, v in sc0.items()}
        p_in = nn.Parameter(in_norm_init.clone())
        p_post = nn.Parameter(post_norm_init.clone())

        def a7_lin(x_f32, wint, s0, dl, rht_s):
            xr = quantize_act_a7_rht_ste_torch(x_f32, rht_s, 64, h64, gs, qmax=63)
            sc = fp16_round_ste_torch(s0 * torch.exp(dl.clamp(-0.35, 0.35)))
            w = (wint.float().view(wint.shape[0], -1, gs) * sc.unsqueeze(-1)).reshape(wint.shape).to(torch.bfloat16)
            return F.linear(xr.to(torch.bfloat16), w)

        def block_fwd(x_b):
            bsz, sl, _ = x_b.shape
            xn = _rms_norm_f32(x_b, p_in, eps)
            q = _apply_rope(a7_lin(xn, wint_q, sc0["q"], dls["q"], r_qkv).view(bsz, sl, n_q_h, hd).transpose(1, 2).float(), rope_cos, rope_sin).to(torch.bfloat16)
            k = _apply_rope(a7_lin(xn, wint_k, sc0["k"], dls["k"], r_qkv).view(bsz, sl, n_kv_h, hd).transpose(1, 2).float(), rope_cos, rope_sin).to(torch.bfloat16)
            v = a7_lin(xn, wint_v, sc0["v"], dls["v"], r_qkv).view(bsz, sl, n_kv_h, hd).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            o_in = attn.transpose(1, 2).reshape(bsz, sl, d).float()
            h_mid = x_b + a7_lin(o_in, wint_o, sc0["o"], dls["o"], r_o)
            xn2 = _rms_norm_f32(h_mid, p_post, eps)
            g = a7_lin(xn2, wint_g, sc0["g"], dls["g"], r_gu).float()
            u = a7_lin(xn2, wint_u, sc0["u"], dls["u"], r_gu).float()
            mid = F.silu(g) * u
            return h_mid + a7_lin(mid, wint_d, sc0["d"], dls["d"], r_dn)

        def eval_val_mse() -> float:
            tot = 0.0
            with torch.no_grad():
                for vi in range(0, len(val_idx), 2):
                    idxs = val_idx[vi : vi + 2]
                    pred = block_fwd(hidden_quant[idxs].to(device)).float()
                    tgt = target_out_bf16[idxs].to(device).float()
                    tot += float(F.mse_loss(pred, tgt).item()) * len(idxs)
            return tot / max(len(val_idx), 1)

        val_pre = eval_val_mse()
        best_val = val_pre
        best_state = {nm: dls[nm].detach().clone() for nm in dls}
        best_norms = (p_in.detach().clone(), p_post.detach().clone())

        opt = torch.optim.AdamW([
            {"params": list(dls.values()), "lr": 1.5e-3, "weight_decay": 1e-4},
            {"params": [p_in, p_post], "lr": 5e-4, "weight_decay": 0.0},
        ])
        for st_i in range(ft_steps):
            opt.zero_grad(set_to_none=True)
            # 2-seq mini-batch per step
            i0 = train_idx[(st_i * 2) % len(train_idx)]
            i1 = train_idx[(st_i * 2 + 1) % len(train_idx)]
            idxs = [i0, i1]
            pred = block_fwd(hidden_quant[idxs].to(device)).float()
            tgt = target_out_bf16[idxs].to(device).float()
            loss = F.mse_loss(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(dls.values()) + [p_in, p_post], 1.0)
            opt.step()

        val_post = eval_val_mse()
        if val_post < best_val:
            best_val = val_post
            best_state = {nm: dls[nm].detach().clone() for nm in dls}
            best_norms = (p_in.detach().clone(), p_post.detach().clone())
        else:
            with torch.no_grad():
                for nm in dls:
                    dls[nm].copy_(best_state[nm])
                p_in.copy_(best_norms[0])
                p_post.copy_(best_norms[1])

        # Propagate actual quantized activations to layer l+1
        with torch.no_grad():
            for i in range(0, n_seq, 4):
                hidden_quant[i : i + 4] = block_fwd(hidden_quant[i : i + 4].to(device)).to(torch.bfloat16).cpu()
            hidden_bf16.copy_(target_out_bf16)

            for nm, pk in [("q", q_pk), ("k", k_pk), ("v", v_pk), ("o", o_pk), ("g", g_pk), ("u", u_pk), ("d", d_pk)]:
                pk["group_scales"] = (sc0[nm] * torch.exp(best_state[nm].clamp(-0.35, 0.35))).to(torch.float16).cpu().numpy()

            l_bin = shard_dir / f"layer_{l:03d}.bin"
            w_l = FsprV4StreamingWriter(str(l_bin))
            w_l.write_dense_layer(
                input_norm=best_norms[0].cpu().numpy(),
                post_attn_norm=best_norms[1].cpu().numpy(),
                q_norm=None, k_norm=None,
                q_proj=q_pk, k_proj=k_pk, v_proj=v_pk, o_proj=o_pk,
                gate_proj=g_pk, up_proj=u_pk, down_proj=d_pk,
            )
            w_l.close()

        layer_logs.append({"layer": l, "val_mse_pre": round(val_pre, 6), "val_mse_post": round(best_val, 6), "elapsed_s": round(time.time() - tl, 1)})
        print(f"  [Llama-70B {profile}] L{l:02d}/{n_layers-1}: val_mse {val_pre:.5f} -> {best_val:.5f} ({time.time()-tl:.1f}s)", flush=True)

        del wint_q, wint_k, wint_v, wint_o, wint_g, wint_u, wint_d, sc0, dls, opt, target_out_bf16
        torch.cuda.empty_cache()

        if (l + 1) % 16 == 0 or (l + 1) == n_layers:
            torch.save({"next_layer": l + 1, "hidden_bf16": hidden_bf16, "hidden_quant": hidden_quant, "layer_logs": layer_logs}, state_pt)
            vol.commit()

    # Concatenate header + 80 layer shards into final native `.fspr` v4
    Path(fspr_out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(fspr_out_path, "wb") as fout:
        with open(header_bin, "rb") as fin:
            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
        for l in range(n_layers):
            with open(shard_dir / f"layer_{l:03d}.bin", "rb") as fin:
                shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)

    size_gib = Path(fspr_out_path).stat().st_size / (1024**3)
    meta = {
        "model": HF_REPO,
        "profile": profile,
        "suffix": suffix,
        "fspr_path": fspr_out_path,
        "size_gib": round(size_gib, 3),
        "elapsed_s": round(time.time() - t_start, 1),
        "layer_logs": layer_logs,
    }
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.write_text(json.dumps(meta, indent=2))
    vol.commit()
    print(f"[Llama-70B {profile}] Assembled {fspr_out_path} ({size_gib:.2f} GiB) in {(time.time()-t_start)/60:.1f}m", flush=True)
    return meta


@app.function(volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=28800)
def run_e2e_kl_a7_llama70b(
    profile: str,
    src_suffix: str = "v2-ngd-blockwise",
    out_suffix: str = "v2-ngd-unif8p",
    steps: int = 160,
    grad_accum: int = 4,
    lr: float = 3e-4,
    force: bool = False,
) -> dict:
    """
    Stage 2: Full 80-layer End-to-End Real-A7 Teacher KL Distillation on a SINGLE H200-141GB!
    All 80 packed dense layers fit in 15–30 GB VRAM; gradient-checkpointed layer-by-layer unpack
    updates FP16 group scales + FP32 norms and byte-exact patches the `.fspr` v4 file!
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    sys.path.insert(0, "/workspace/python")
    from export_tdgn import FSPR_MAGIC_V4, TAG_HTWIST_DOT, TAG_MLP_DENSE, _read_exact
    from twindragon_htwist import fp16_round_ste_torch, hadamard_matrix_np, quantize_act_a7_rht_ste_torch, unpack_htwist_dot_torch
    from twindragon_polytope import F24_LUT_NP, F600_LUT_NP, unpack_polytope_dot_torch

    try:
        vol.reload()
    except Exception:
        pass

    src_fspr = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{src_suffix}.fspr"
    out_fspr = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{out_suffix}.fspr"
    meta_file = Path(CACHE_DIR) / "cal_results" / f"{MODEL_KEY}__{profile}__{out_suffix}.json"
    if (not force) and os.path.exists(out_fspr) and meta_file.exists():
        cached = json.loads(meta_file.read_text())
        print(f"[cache hit] Llama-70B {profile} {out_suffix} already exists", flush=True)
        return cached

    teacher_pt = f"{CACHE_DIR}/e2e_teacher_unif8p_bos_{MODEL_KEY}_1024x1024_k64.pt"
    td = torch.load(teacher_pt, weights_only=True)
    cal_ids, top_ids, top_probs, tail_prob = td["input_ids"], td["top_ids"], td["top_probs"], td["tail_prob"]
    n_seq, seqlen = cal_ids.shape
    val_idx = list(range(0, 32))
    train_idx = list(range(32, n_seq))

    dev = torch.device("cuda")
    t_start = time.time()
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=dev, dtype=torch.float32)
    lut24 = torch.from_numpy(F24_LUT_NP).to(device=dev, dtype=torch.int8)
    lut600 = torch.from_numpy(F600_LUT_NP).to(device=dev, dtype=torch.int8)
    patch_offsets: Dict[str, Tuple[int, int, str]] = {}

    def read_f32_tr(f, key: str) -> torch.Tensor:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        off = f.tell()
        arr = np.frombuffer(_read_exact(f, n * 4), dtype="<f4").copy()
        patch_offsets[key] = (off, n, "f32")
        return torch.from_numpy(arr).to(device=dev, dtype=torch.float32)

    def read_lin_tr(f, key: str) -> dict:
        hdr_fmt = "<BiIIIBIIIIQIQ"
        hdr = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        tag, qmax, rows, chunks, nb, kb, qsb, bs, gch, ng, _pb, rht_bs, dlen = hdr
        assert tag == TAG_HTWIST_DOT
        pk = torch.from_numpy(np.frombuffer(_read_exact(f, dlen), dtype=np.uint8).copy()).reshape(rows, nb, bs).to(device=dev)
        (sc_len,) = struct.unpack("<Q", _read_exact(f, 8))
        sc_off = f.tell()
        sc = np.frombuffer(_read_exact(f, sc_len * 2), dtype="<f2").reshape(rows, ng).copy()
        patch_offsets[key] = (sc_off, sc_len, "f16")
        (has_rht,) = struct.unpack("<B", _read_exact(f, 1))
        rht_s = None
        if has_rht:
            (slen,) = struct.unpack("<Q", _read_exact(f, 8))
            rht_s = torch.from_numpy(np.frombuffer(_read_exact(f, slen), dtype=np.int8).copy()).to(device=dev, dtype=torch.float32)
        return {"packed": pk, "chunks": chunks, "k_bits": kb, "sc0": torch.from_numpy(sc).to(device=dev, dtype=torch.float16), "gs": gch * 4, "rht_signs": rht_s}

    layers_data = []
    rope_scaling = None
    with open(src_fspr, "rb") as f:
        assert _read_exact(f, 8) == FSPR_MAGIC_V4
        hdr_fmt_v4 = "<IIIIIIIfdBIIIB"
        d, inter, n_layers, n_q_h, n_kv_h, hd, vocab, eps, rope_theta, tie_emb, _ne, _tk, _mi, _ntk = struct.unpack(hdr_fmt_v4, _read_exact(f, struct.calcsize(hdr_fmt_v4)))
        (rs_tag,) = struct.unpack("<B", _read_exact(f, 1))
        if rs_tag == 2:
            fac, lf, hf, om = struct.unpack("<dddI", _read_exact(f, 28))
            rope_scaling = {"rope_type": "llama3", "factor": fac, "low_freq_factor": lf, "high_freq_factor": hf, "original_max_position_embeddings": om}
        elif rs_tag == 1:
            (fac,) = struct.unpack("<d", _read_exact(f, 8))
            rope_scaling = {"rope_type": "linear", "factor": fac}
        (has_emb,) = struct.unpack("<B", _read_exact(f, 1))
        assert has_emb == 1
        (emb_n,) = struct.unpack("<Q", _read_exact(f, 8))
        emb_u16 = np.frombuffer(_read_exact(f, emb_n * 2), dtype="<u2").copy().reshape(vocab, d)
        embed_bf16 = torch.from_numpy(emb_u16.view(np.int16)).view(torch.bfloat16).to(device=dev)
        lm_head = read_lin_tr(f, "lm_head")
        final_norm = read_f32_tr(f, "final_norm")

        for l in range(n_layers):
            in_n = read_f32_tr(f, f"L{l}.in_norm")
            post_n = read_f32_tr(f, f"L{l}.post_norm")
            for _ in range(2):
                (has_qn,) = struct.unpack("<B", _read_exact(f, 1))
                if has_qn:
                    (n_skip,) = struct.unpack("<Q", _read_exact(f, 8))
                    _read_exact(f, n_skip * 4)
            q_p = read_lin_tr(f, f"L{l}.q")
            k_p = read_lin_tr(f, f"L{l}.k")
            v_p = read_lin_tr(f, f"L{l}.v")
            o_p = read_lin_tr(f, f"L{l}.o")
            for _ in range(3):
                (has_b,) = struct.unpack("<B", _read_exact(f, 1))
                if has_b:
                    (n_skip,) = struct.unpack("<Q", _read_exact(f, 8))
                    _read_exact(f, n_skip * 4)
            (mlp_tag,) = struct.unpack("<B", _read_exact(f, 1))
            assert mlp_tag == TAG_MLP_DENSE
            g_p = read_lin_tr(f, f"L{l}.g")
            u_p = read_lin_tr(f, f"L{l}.u")
            d_p = read_lin_tr(f, f"L{l}.d")
            layers_data.append({"in_norm": in_n, "post_norm": post_n, "q": q_p, "k": k_p, "v": v_p, "o": o_p, "g": g_p, "u": u_p, "d": d_p})

    cos_t, sin_t = _make_llama3_rope_tables(seqlen, hd, rope_theta, rope_scaling, dev)

    # Trainable log-scale deltas (FP32) & norms (FP32)
    scale_params: Dict[str, nn.Parameter] = {}
    norm_params: Dict[str, nn.Parameter] = {"final_norm": nn.Parameter(final_norm.clone())}
    scale_params["lm_head"] = nn.Parameter(torch.zeros_like(lm_head["sc0"], dtype=torch.float32))
    for l, ld in enumerate(layers_data):
        norm_params[f"L{l}.in_norm"] = nn.Parameter(ld["in_norm"].clone())
        norm_params[f"L{l}.post_norm"] = nn.Parameter(ld["post_norm"].clone())
        for nm in ("q", "k", "v", "o", "g", "u", "d"):
            scale_params[f"L{l}.{nm}"] = nn.Parameter(torch.zeros_like(ld[nm]["sc0"], dtype=torch.float32))

    def unpack_w(lin: dict) -> torch.Tensor:
        kb = lin["k_bits"]
        if kb in (24, 60):
            return unpack_polytope_dot_torch(lin["packed"], lin["packed"].shape[0], lin["chunks"], kb, dtype=torch.float32)
        return unpack_htwist_dot_torch(lin["packed"], lin["chunks"], kb)

    def a7_lin_packed(x_f32, lin: dict, dl: torch.Tensor):
        has_rht = lin["rht_signs"] is not None
        xr = quantize_act_a7_rht_ste_torch(
            x_f32,
            lin["rht_signs"],
            64 if has_rht else 0,
            h64 if has_rht else None,
            lin["gs"],
            qmax=63,
        )
        wint = unpack_w(lin)
        sc = fp16_round_ste_torch(lin["sc0"].float() * torch.exp(dl.clamp(-0.4, 0.4)))
        w = (wint.float().view(wint.shape[0], -1, lin["gs"]) * sc.unsqueeze(-1)).reshape(wint.shape).to(torch.bfloat16)
        return F.linear(xr.to(torch.bfloat16), w)

    def run_layer(l_idx: int, x_b: torch.Tensor) -> torch.Tensor:
        ld = layers_data[l_idx]
        bsz, sl, _ = x_b.shape
        xn = _rms_norm_f32(x_b, norm_params[f"L{l_idx}.in_norm"], eps)
        q = _apply_rope(a7_lin_packed(xn, ld["q"], scale_params[f"L{l_idx}.q"]).view(bsz, sl, n_q_h, hd).transpose(1, 2).float(), cos_t, sin_t).to(torch.bfloat16)
        k = _apply_rope(a7_lin_packed(xn, ld["k"], scale_params[f"L{l_idx}.k"]).view(bsz, sl, n_kv_h, hd).transpose(1, 2).float(), cos_t, sin_t).to(torch.bfloat16)
        v = a7_lin_packed(xn, ld["v"], scale_params[f"L{l_idx}.v"]).view(bsz, sl, n_kv_h, hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        o_in = attn.transpose(1, 2).reshape(bsz, sl, d).float()
        h_mid = x_b + a7_lin_packed(o_in, ld["o"], scale_params[f"L{l_idx}.o"])
        xn2 = _rms_norm_f32(h_mid, norm_params[f"L{l_idx}.post_norm"], eps)
        g = a7_lin_packed(xn2, ld["g"], scale_params[f"L{l_idx}.g"]).float()
        u = a7_lin_packed(xn2, ld["u"], scale_params[f"L{l_idx}.u"]).float()
        return h_mid + a7_lin_packed(F.silu(g) * u, ld["d"], scale_params[f"L{l_idx}.d"])

    def forward_kl(seq_idx: int, use_ckpt: bool) -> torch.Tensor:
        ids = cal_ids[seq_idx : seq_idx + 1].to(dev)
        h = F.embedding(ids, embed_bf16)
        for l in range(n_layers):
            h = checkpoint(run_layer, l, h, use_reentrant=False) if use_ckpt else run_layer(l, h)
        hn = _rms_norm_f32(h, norm_params["final_norm"], eps)
        logits = a7_lin_packed(hn, lm_head, scale_params["lm_head"]).float()
        log_q = F.log_softmax(logits, dim=-1)
        t_ids = top_ids[seq_idx : seq_idx + 1].to(dev, dtype=torch.long)
        t_p = top_probs[seq_idx : seq_idx + 1].to(dev, dtype=torch.float32)
        t_tail = tail_prob[seq_idx : seq_idx + 1].to(dev, dtype=torch.float32)
        q_top = log_q.gather(-1, t_ids)
        q_sum_top = q_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
        log_q_tail = torch.log((1.0 - q_sum_top).clamp(min=1e-7))
        # Forward KL(p || q) = sum p*(log p - log q)
        kl = (t_p * (torch.log(t_p.clamp(min=1e-7)) - q_top)).sum(dim=-1) + t_tail * (torch.log(t_tail.clamp(min=1e-7)) - log_q_tail)
        return kl.mean()

    def eval_val_kl() -> float:
        tot = 0.0
        with torch.no_grad():
            for vi in val_idx:
                tot += float(forward_kl(vi, use_ckpt=False).item())
        return tot / len(val_idx)

    val_pre = eval_val_kl()
    best_val = val_pre
    best_scales = {k: p.detach().cpu().clone() for k, p in scale_params.items()}
    best_norms = {k: p.detach().cpu().clone() for k, p in norm_params.items()}
    print(f"[Llama-70B {profile} E2E] Initial val KL = {val_pre:.5f} (alloc={torch.cuda.memory_allocated()/1e9:.1f} GB)", flush=True)

    opt = torch.optim.AdamW([
        {"params": list(scale_params.values()), "lr": lr, "weight_decay": 1e-4},
        {"params": list(norm_params.values()), "lr": lr * 0.25, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    step_logs = []
    tr_ptr = 0
    for st in range(1, steps + 1):
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        tr_kl = 0.0
        for _ in range(grad_accum):
            idx = train_idx[tr_ptr % len(train_idx)]
            tr_ptr += 1
            loss = forward_kl(idx, use_ckpt=True) / grad_accum
            loss.backward()
            tr_kl += float(loss.item())
        torch.nn.utils.clip_grad_norm_(list(scale_params.values()) + list(norm_params.values()), 1.0)
        opt.step()
        sched.step()

        if st == 1 or st % 20 == 0 or st == steps:
            vkl = eval_val_kl()
            if vkl < best_val:
                best_val = vkl
                best_scales = {k: p.detach().cpu().clone() for k, p in scale_params.items()}
                best_norms = {k: p.detach().cpu().clone() for k, p in norm_params.items()}
            step_logs.append({"step": st, "train_kl": round(tr_kl, 5), "val_kl": round(vkl, 5), "best_val_kl": round(best_val, 5), "step_s": round(time.time() - ts, 1)})
            print(f"  [Llama-70B {profile} E2E] step {st:3d}/{steps}: tr_kl={tr_kl:.5f} val_kl={vkl:.5f} best={best_val:.5f} ({time.time()-ts:.1f}s)", flush=True)

    # Byte-exact patch continuous FP16 group scales & FP32 norms into out_fspr!
    shutil.copy2(src_fspr, out_fspr)
    with open(out_fspr, "r+b") as f:
        for key, (off, n_el, dtype_tag) in patch_offsets.items():
            f.seek(off)
            if dtype_tag == "f32":
                arr = np.ascontiguousarray(best_norms[key].numpy(), dtype="<f4").reshape(-1)
                assert arr.size == n_el
                f.write(arr.tobytes())
            else:
                if key == "lm_head":
                    s0 = lm_head["sc0"].float().cpu()
                else:
                    l_str, nm = key.split(".")
                    s0 = layers_data[int(l_str[1:])][nm]["sc0"].float().cpu()
                sc_new = (s0 * torch.exp(best_scales[key].clamp(-0.4, 0.4))).to(torch.float16).numpy()
                arr = np.ascontiguousarray(sc_new, dtype="<f2").reshape(-1)
                assert arr.size == n_el
                f.write(arr.tobytes())

    rel_pct = round(100.0 * (best_val - val_pre) / max(val_pre, 1e-8), 2)
    meta = {
        "model": HF_REPO,
        "profile": profile,
        "out_fspr": out_fspr,
        "steps": steps,
        "val_kl_pre": round(val_pre, 5),
        "val_kl_post": round(best_val, 5),
        "val_kl_rel_change_pct": rel_pct,
        "elapsed_s": round(time.time() - t_start, 1),
        "step_logs": step_logs,
    }
    meta_file.write_text(json.dumps(meta, indent=2))
    vol.commit()
    print(f"[Llama-70B {profile} E2E] DONE val_kl {val_pre:.5f} -> {best_val:.5f} ({rel_pct:+.2f}%) in {(time.time()-t_start)/60:.1f}m", flush=True)
    return meta


@app.local_entrypoint()
def main(
    stage: str = "all",
    profiles: str = "Td-24,Td-600,Td-h2,Td-h23,Td-h3",
    steps: int = 160,
    force: bool = False,
):
    prof_list = [p.strip() for p in profiles.split(",") if p.strip()]
    if stage in ("prepare", "all"):
        prepare_llama70b_teacher.remote(force=force)
    if stage in ("blockwise", "all"):
        handles = [run_blockwise_a7_llama70b.spawn(p, force=force) for p in prof_list]
        for h in handles:
            print("STAGE1 DONE:", json.dumps({k: v for k, v in h.get().items() if k != "layer_logs"}), flush=True)
    if stage in ("e2e", "all"):
        handles = [run_e2e_kl_a7_llama70b.spawn(p, steps=steps, force=force) for p in prof_list]
        for h in handles:
            print("STAGE2 DONE:", json.dumps(h.get()), flush=True)
