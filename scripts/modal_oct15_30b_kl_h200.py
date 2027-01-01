#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Stage 3 Scale-Up: `Qwen/Qwen3-30B-A3B` (48L x 128E, BF16 WT2 PPL = 8.587)
Batched Oct1.5 (`Td-C2g-O15` 2.62/2.54 bpw & `Td-C3g-O15` 3.12/3.05 bpw) +
End-to-End Scales-Only Multi-Domain Forward-KL Distillation on NVIDIA H200 (141 GB).

Key design:
- Uses cached `/cache/hessians/qwen3-30b-a3b_mixed_128x2048/layer_{li:02d}.pt` for fast batched
  Oct1.5 GPU LDLQ quantization (identical to `modal_coded_oct15_h100.py`, returning both `w_hat`
  and exact `int8` frozen codes `q_int_rot` (`|q| <= 40` for C2g, `<= 88` for C3g) + `scales`).
- Keeps all `int8` Oct1.5 codes 100% FROZEN and trains ONLY per-(row, group) continuous scales
  (freezing ALL RMSNorm weights, router gates, embeddings, and lm_head — pure scales-only KL!).
- Materializes one MoE layer's `[E, R, C]` weights transiently inside `gradient_checkpointing`
  from frozen `int8` `q_int_rot` + trainable `log_scales` (~1.2 GB transient per layer, total
  < 105 GB on 141 GB H200 alongside the live BF16 teacher!).
- Evaluates BOTH WikiText-2 (32x2048 = 65,536 tokens) AND held-out 6-domain `val_pool` (32x1024)
  PPL, WT2 KL, and Top-1 agreement vs BF16!

Usage:
  uvx modal run scripts/modal_oct15_30b_kl_h200.py --profiles c2g-o15,c3g-o15 --kl-steps 160
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-oct15-30b-kl-h200"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

h200_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
)

app = modal.App(APP_NAME, image=h200_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _build_units_24_and_digits():
    units = [
        (2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2),
        (1, 1, 1, 1), (1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1),
        (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1),
        (-2, 0, 0, 0), (0, -2, 0, 0), (0, 0, -2, 0), (0, 0, 0, -2),
        (-1, -1, -1, -1), (-1, -1, -1, 1), (-1, -1, 1, -1), (-1, -1, 1, 1),
        (-1, 1, -1, -1), (-1, 1, -1, 1), (-1, 1, 1, -1), (-1, 1, 1, 1),
    ]
    digits = [(0, 0, 0, 0), (2, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, -1)]
    return units, digits


def _mul_beta_pow(q, p):
    a, b, c, d = q
    for _ in range(p):
        a, b, c, d = -a + b, -a - b, -c + d, -c - d
    return (a, b, c, d)


def build_oct15_codebook_gpu(tail_len: int, glued: bool, device):
    import torch
    units, digits = _build_units_24_and_digits()
    n_b = 4 if glued else 1
    seen = [set() for _ in range(n_b)]
    b_vecs = [[] for _ in range(n_b)]
    for b in range(n_b):
        seen[b].add((0, 0, 0, 0))
        b_vecs[b].append((0.0, 0.0, 0.0, 0.0))

    hi_combos = 1 << (2 * max(tail_len - 1, 0))
    for octave in range(3):
        for twist in range(2):
            if octave == 2 and twist == 1:
                continue
            for unit in range(24):
                lead = _mul_beta_pow(units[unit], twist + tail_len)
                if tail_len == 0:
                    w = tuple(v << octave for v in lead)
                    if w not in seen[0]:
                        seen[0].add(w)
                        b_vecs[0].append(tuple(float(v) for v in w))
                    continue
                for d0 in range(4):
                    t0 = _mul_beta_pow(digits[d0], twist) if d0 != 0 else (0, 0, 0, 0)
                    for hi in range(hi_combos):
                        acc = [lead[k] + t0[k] for k in range(4)]
                        for k in range(1, tail_len):
                            dk = (hi >> (2 * (k - 1))) & 3
                            if dk != 0:
                                tk = _mul_beta_pow(digits[dk], twist + k)
                                acc[0] += tk[0]; acc[1] += tk[1]; acc[2] += tk[2]; acc[3] += tk[3]
                        w = (acc[0] << octave, acc[1] << octave, acc[2] << octave, acc[3] << octave)
                        b_idx = d0 if glued else 0
                        if w not in seen[b_idx]:
                            seen[b_idx].add(w)
                            b_vecs[b_idx].append(tuple(float(v) for v in w))

    vecs_t = [torch.tensor(bv, device=device, dtype=torch.float32) for bv in b_vecs]
    vecs_f16_t = [vt.to(torch.float16).T.contiguous() for vt in vecs_t]
    return vecs_t, vecs_f16_t


def _hadamard64_torch(device):
    import torch
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(6):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / 8.0


def _rht64_signs_torch(cols: int, device, mask: int = 0x9E3779B97F4A7C15):
    import torch
    s = [(-1.0 if ((mask >> (j & 63)) & 1) else 1.0) for j in range(cols)]
    return torch.tensor(s, device=device, dtype=torch.float32)


def _apply_rht64_batch(w, signs, h64):
    # w: [..., C]
    orig = w.shape
    c = orig[-1]
    return ((w * signs).reshape(-1, c // 64, 64) @ h64.T).reshape(*orig)


def _apply_rht64_inv_batch(w, signs, h64):
    orig = w.shape
    c = orig[-1]
    return ((w.reshape(-1, c // 64, 64) @ h64).reshape(*orig)) * signs


def _transform_hessian_batch_rht64(h_b, signs, h64):
    import torch
    bsz, k, _ = h_b.shape
    nb = k // 64
    hs = h_b.to(torch.float32) * signs.view(1, k, 1) * signs.view(1, 1, k)
    hb = hs.view(bsz, nb, 64, nb, 64)
    hb = torch.einsum("ab,eibjc->eiajc", h64, hb)
    hb = torch.einsum("eiajc,dc->eiajd", hb, h64)
    return hb.reshape(bsz, k, k).to(torch.float64)


def _nearest_euclid_gpu(t, c_vecs, c_sq):
    import torch
    t_term = (t * t).sum(dim=-1)
    scores = torch.addmm(c_sq.unsqueeze(0).expand(t.shape[0], -1), t, c_vecs.T, beta=1.0, alpha=-2.0)
    min_val, idx = scores.min(dim=-1)
    return c_vecs[idx], min_val + t_term


def _nearest_metric4_batch_gpu(t_b, d4_b, c_vecs, c_t_f16):
    """
    Batched exact 4x4 metric search:
      t_b:    [B, R, 4] fp32
      d4_b:   [B, 4, 4] fp32 SPD
      c_vecs: [M, 4] fp32
    Returns `(q_b [B, R, 4], cost_b [B, R])`.
    """
    import torch
    bsz, rows, _ = t_b.shape
    d_sc = torch.clamp(torch.diagonal(d4_b, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).abs(), min=1e-12)  # [B, 1]
    d4n = d4_b / d_sc.unsqueeze(-1)                                   # [B, 4, 4]
    td = torch.bmm(t_b, d4n)                                          # [B, R, 4]
    t_term = (td * t_b).sum(dim=-1)                                   # [B, R]
    # c_term[b, m] = c_m^T d4n[b] c_m
    cd = torch.einsum("mi,bij->bmj", c_vecs, d4n)                     # [B, M, 4]
    c_term = (cd * c_vecs.unsqueeze(0)).sum(dim=-1)                   # [B, M]
    # scores[b, r, m] = c_term[b, m] - 2 * td[b, r] . c_m
    if c_vecs.shape[0] >= 1024 and float(td.abs().max().item()) < 120.0 and float(c_term.max().item()) < 20000.0:
        dots = torch.matmul(td.to(torch.float16), c_t_f16)            # [B, R, M] fp16
        scores = c_term.to(torch.float16).unsqueeze(1) - 2.0 * dots
        _, idx = scores.min(dim=-1)                                   # [B, R]
        q_b = c_vecs[idx]                                             # [B, R, 4]
        diff = t_b - q_b
        cost_b = (torch.bmm(diff, d4_b) * diff).sum(dim=-1)
        return q_b, cost_b
    dots = torch.matmul(td, c_vecs.T)                                 # [B, R, M] fp32
    min_val, idx = (c_term.unsqueeze(1) - 2.0 * dots).min(dim=-1)
    return c_vecs[idx], (min_val + t_term) * d_sc


def quantize_oct15_batch_gpu(
    w_b_bf16,           # [B, R, C]
    h_b_f32,            # [B, C, C]
    codebook_gpu,
    glued: bool = True,
    group_size: int = 128,
    damp_ratio: float = 0.05,
    scale_iters: int = 2,
):
    """
    Batched exact Oct1.5 (G128 + RHT64) GPU LDLQ returning `(w_hat [B, R, C], q_int_rot [B, R, C] int8, scales [B, R, G] fp32)`.
    """
    import torch
    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_htwist import _factorize_block4_cholesky_batch_torch

    device = w_b_bf16.device
    bsz, rows, cols = w_b_bf16.shape
    chunks = cols // 4
    pairs = chunks // 2
    group_chunks = group_size // 4
    num_groups = cols // group_size
    b_vecs, b_t_f16 = codebook_gpu
    max_abs_c = max(float(v.abs().max().item()) for v in b_vecs)

    signs = _rht64_signs_torch(cols, device)
    h64 = _hadamard64_torch(device)
    w_rot = _apply_rht64_batch(w_b_bf16.to(torch.float32), signs, h64)  # [B, R, C]
    h_rot = _transform_hessian_batch_rht64(h_b_f32, signs, h64)         # [B, C, C] fp64
    d_blk, l_blk, _, _ = _factorize_block4_cholesky_batch_torch(h_rot, damp_ratio=damp_ratio)
    d_blk = d_blk.to(torch.float32)                                     # [B, ch, 4, 4]
    l_blk = l_blk.to(torch.float32)                                     # [B, ch, ch, 4, 4]
    del h_rot

    # 1. Exact full-codebook scale init
    n_rg = bsz * rows * num_groups
    wg = w_rot.view(bsz, rows, num_groups, group_size)
    rms = torch.clamp(wg.pow(2).mean(dim=-1).sqrt(), min=1e-8)
    e0 = torch.round(torch.log2(rms / max(max_abs_c, 1.0) * 4.0))
    best_s = torch.pow(2.0, e0)
    best_e = torch.full((bsz, rows, num_groups), float("inf"), device=device, dtype=torch.float32)

    wg4 = wg.reshape(n_rg, group_chunks, 4)
    c_full = b_vecs[0] if not glued else torch.cat(b_vecs, dim=0)
    c_full_sq = (c_full * c_full).sum(dim=-1)
    max_ch_b = max(group_chunks, 48_000_000 // max(c_full.shape[0], 1))
    step_rg = max(1, max_ch_b // group_chunks)

    for de in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
        sc = torch.pow(2.0, e0 + de).reshape(n_rg)
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        err_acc = torch.empty(n_rg, device=device, dtype=torch.float32)
        for i0 in range(0, n_rg, step_rg):
            i1 = min(i0 + step_rg, n_rg)
            tf = (wg4[i0:i1] * inv_s[i0:i1, None, None]).reshape(-1, 4)
            _, cst = _nearest_euclid_gpu(tf, c_full, c_full_sq)
            err_acc[i0:i1] = cst.view(i1 - i0, group_chunks).sum(dim=-1) * (sc[i0:i1] ** 2)
        err_rg = err_acc.view(bsz, rows, num_groups)
        better = err_rg < best_e
        best_e = torch.where(better, err_rg, best_e)
        best_s = torch.where(better, sc.view(bsz, rows, num_groups), best_s)

    scales = best_s.clone()
    for _ in range(scale_iters):
        sc = scales.reshape(n_rg)
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        num_acc = torch.empty(n_rg, device=device, dtype=torch.float32)
        den_acc = torch.empty(n_rg, device=device, dtype=torch.float32)
        for i0 in range(0, n_rg, step_rg):
            i1 = min(i0 + step_rg, n_rg)
            w_sub = wg4[i0:i1]
            t_sub = (w_sub * inv_s[i0:i1, None, None]).reshape(-1, 4)
            q_sub, _ = _nearest_euclid_gpu(t_sub, c_full, c_full_sq)
            q_sub = q_sub.view(i1 - i0, group_chunks, 4)
            num_acc[i0:i1] = (w_sub * q_sub).sum(dim=(1, 2))
            den_acc[i0:i1] = (q_sub * q_sub).sum(dim=(1, 2))
        valid = (den_acc > 1e-12) & (num_acc > 0.0)
        scales = torch.where(valid, num_acc / torch.clamp(den_acc, min=1e-12), sc).view(bsz, rows, num_groups)

    # 2. Batched 8D E8-glued LDLQ loop
    w_ch = w_rot.view(bsz, rows, chunks, 4)
    w_work = w_rot.clone()
    wq_p = torch.empty_like(w_ch)
    g_num = torch.zeros((bsz, rows, num_groups), device=device, dtype=torch.float32)
    g_den = torch.zeros((bsz, rows, num_groups), device=device, dtype=torch.float32)

    for m in range(pairs - 1, -1, -1):
        ca, cb = 2 * m, 2 * m + 1
        g_idx = ca // group_chunks
        sc = scales[:, :, g_idx]                              # [B, R]
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        w_a, w_b = w_ch[:, :, ca, :], w_ch[:, :, cb, :]       # [B, R, 4]
        v_a_base = w_work[:, :, 4 * ca : 4 * ca + 4]
        v_b = w_work[:, :, 4 * cb : 4 * cb + 4]
        da4 = d_blk[:, ca]                                    # [B, 4, 4]
        db4 = d_blk[:, cb]
        l_ba = l_blk[:, cb, ca]                               # [B, 4, 4]

        best_tot = torch.full((bsz, rows), float("inf"), device=device, dtype=torch.float32)
        best_qa = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)
        best_qb = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)
        best_va = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)
        tb = v_b * inv_s.unsqueeze(-1)
        for gd in range(4):
            qb, cb_cost = _nearest_metric4_batch_gpu(tb, db4, b_vecs[gd], b_t_f16[gd])
            eb_g = w_b - qb * sc.unsqueeze(-1)
            va_g = v_a_base + torch.bmm(eb_g, l_ba)
            qa, ca_cost = _nearest_metric4_batch_gpu(va_g * inv_s.unsqueeze(-1), da4, b_vecs[gd], b_t_f16[gd])
            tot = ca_cost + cb_cost
            better = tot < best_tot
            best_tot = torch.where(better, tot, best_tot)
            best_qa = torch.where(better.unsqueeze(-1), qa, best_qa)
            best_qb = torch.where(better.unsqueeze(-1), qb, best_qb)
            best_va = torch.where(better.unsqueeze(-1), va_g, best_va)

        wq_p[:, :, ca, :] = best_qa
        wq_p[:, :, cb, :] = best_qb
        dqa = torch.bmm(best_qa, da4.transpose(-1, -2))
        dqb = torch.bmm(best_qb, db4.transpose(-1, -2))
        g_num[:, :, g_idx] += (best_va * dqa + v_b * dqb).sum(dim=-1)
        g_den[:, :, g_idx] += (best_qa * dqa + best_qb * dqb).sum(dim=-1)

        if ca > 0:
            ea = w_a - best_qa * sc.unsqueeze(-1)
            eb = w_b - best_qb * sc.unsqueeze(-1)
            # l_blk[:, cb, :ca] is [B, ca, 4, 4] -> transpose(1,2) -> [B, 4, ca*4]
            l_row_b = l_blk[:, cb, :ca].permute(0, 2, 1, 3).reshape(bsz, 4, 4 * ca)
            l_row_a = l_blk[:, ca, :ca].permute(0, 2, 1, 3).reshape(bsz, 4, 4 * ca)
            w_work[:, :, : 4 * ca].baddbmm_(eb, l_row_b, beta=1.0, alpha=1.0)
            w_work[:, :, : 4 * ca].baddbmm_(ea, l_row_a, beta=1.0, alpha=1.0)

    valid = (g_den > 1e-12) & (g_num > 0.0)
    s_opt = torch.clamp(torch.where(valid, g_num / torch.clamp(g_den, min=1e-12), scales), min=1e-7)
    q_int_rot = wq_p.reshape(bsz, rows, cols)
    w_hat_rot = q_int_rot * s_opt.repeat_interleave(group_size, dim=-1)
    w_hat = _apply_rht64_inv_batch(w_hat_rot, signs, h64)
    return w_hat, q_int_rot.round().to(torch.int8), s_opt


@app.function(volumes={CACHE_DIR: vol}, gpu="H200", memory=128 * 1024, timeout=3600)
def run_stage3_30b_kl_h200(
    profile: str = "c2g-o15",
    kl_steps: int = 160,
    lr: float = 2e-3,
    grad_accum: int = 4,
    seqlen_kl: int = 1024,
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/qwen3-30b-a3b"
    hess_dir = f"{CACHE_DIR}/hessians/qwen3-30b-a3b_mixed_128x2048"
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    cal_pt = f"{CACHE_DIR}/cal6p_mix_bal_qwen3_512x2048.pt"

    spec = {
        "c2g-o15": (2, True, 2.62, 2.54),
        "c3g-o15": (3, True, 3.12, 3.05),
    }
    t_len, glued, f_bpw, e_bpw = spec[profile]
    print(f"[Qwen3-30B-A3B Stage 3 Scales-Only KL | {profile}] GPU={torch.cuda.get_device_name(0)} | steps={kl_steps}", flush=True)

    tok = AutoTokenizer.from_pretrained(hf_dir)
    wt_text = Path(wt_path).read_text(encoding="utf-8")
    wt_ids = tok(wt_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    eval_chunks, eval_seqlen = 32, 2048
    n_eval = min(eval_chunks, len(wt_ids) // eval_seqlen)
    eval_batches = wt_ids[: n_eval * eval_seqlen].view(n_eval, eval_seqlen)

    raw_cal = torch.load(cal_pt, map_location="cpu", weights_only=False)
    if isinstance(raw_cal, dict):
        raw_cal = raw_cal.get("input_ids", raw_cal.get("ids", next(iter(raw_cal.values()))))
    train_pool = raw_cal[:448, :seqlen_kl].to(torch.long).contiguous()
    val_pool = raw_cal[448:480, :seqlen_kl].to(torch.long).contiguous()

    # Load BF16 model directly onto H200 (61 GB / 141 GB!)
    teacher = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def eval_batches_fn(mdl, batches, ref_top1=None, ref_lp_sub=None):
        nll_sum = 0.0
        tok_cnt = 0
        top1_list = []
        kl_sum = 0.0
        kl_cnt = 0
        for ci in range(batches.shape[0]):
            inp = batches[ci : ci + 1].to(device)
            logits = mdl(inp).logits[0, :-1].to(torch.float32)
            targets = inp[0, 1:]
            lp = F.log_softmax(logits, dim=-1)
            nll_sum += float((-lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).sum().item())
            tok_cnt += targets.numel()
            if ref_top1 is None:
                top1_list.append(logits.argmax(dim=-1).cpu())
            else:
                top1_list.append(float((logits.argmax(dim=-1).cpu() == ref_top1[ci]).float().mean().item()))
            if ref_lp_sub is not None and ci < len(ref_lp_sub):
                p_ref = ref_lp_sub[ci].to(device).exp()
                kl_sum += float((p_ref * (ref_lp_sub[ci].to(device) - lp)).sum(dim=-1).sum().item())
                kl_cnt += targets.numel()
        ppl = math.exp(nll_sum / max(tok_cnt, 1))
        kl_v = kl_sum / max(kl_cnt, 1) if kl_cnt > 0 else 0.0
        agree = 100.0 * (sum(top1_list) / max(len(top1_list), 1)) if ref_top1 is not None else 100.0
        return ppl, kl_v, agree, top1_list

    t0 = time.time()
    bf16_ppl, _, _, bf16_top1 = eval_batches_fn(teacher, eval_batches)
    bf16_val_ppl, _, _, bf16_val_top1 = eval_batches_fn(teacher, val_pool)
    ref_lp_sub = []
    with torch.no_grad():
        for ci in range(min(8, eval_batches.shape[0])):
            logits = teacher(eval_batches[ci : ci + 1].to(device)).logits[0, :-1].to(torch.float32)
            ref_lp_sub.append(F.log_softmax(logits, dim=-1).cpu())
    print(f"[Qwen3-30B-A3B BF16] WT2 PPL={bf16_ppl:.3f} | val6d PPL={bf16_val_ppl:.3f} ({time.time()-t0:.1f}s)", flush=True)

    # Quantize directly from `teacher` weights into compact int8 codes + fp32 scales on GPU!
    cb_gpu = build_oct15_codebook_gpu(t_len, glued, device)
    h64_bf16 = _hadamard64_torch(device).to(torch.bfloat16)
    signs_cache = {}
    def _get_signs_bf16(c):
        if c not in signs_cache:
            signs_cache[c] = _rht64_signs_torch(c, device).to(torch.bfloat16)
        return signs_cache[c]

    class FrozenOct15ScaleLinear(nn.Module):
        def __init__(self, q_i8: torch.Tensor, sc_init: torch.Tensor, signs_bf16: torch.Tensor):
            super().__init__()
            self.register_buffer("q_int", q_i8)
            self.register_buffer("signs", signs_bf16)
            self.log_scales = nn.Parameter(torch.log(torch.clamp(sc_init.to(torch.float32), min=1e-7)))
            self.rows, self.cols = q_i8.shape
            self.group_size = 128

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x2 = x.reshape(-1, self.cols)
            x_rot = ((x2 * self.signs.unsqueeze(0)).view(-1, self.cols // 64, 64) @ h64_bf16.T).reshape(-1, self.cols)
            sc = torch.exp(self.log_scales).to(x.dtype).repeat_interleave(self.group_size, dim=-1)
            w_rot = self.q_int.to(x.dtype) * sc
            return F.linear(x_rot, w_rot).reshape(*orig_shape[:-1], self.rows)

    class FrozenOct15MoeExperts(nn.Module):
        """
        Drop-in wrapper for transformers 5.x `Qwen3MoeExperts`:
        Keeps `[E, R, C]` `int8` Oct1.5 codes frozen and trains ONLY `[E, R, G]` `log_scales`!
        Rotates each routed expert's input slice by RHT64 and multiplies by `q_int * exp(log_scales)`
        so ZERO full `[E, R, C]` bf16 weight tensor is ever materialized (ultra-fast & tiny VRAM)!
        """
        def __init__(self, q_gu_i8, sc_gu, q_dn_i8, sc_dn, act_fn):
            super().__init__()
            self.register_buffer("q_gu", q_gu_i8)            # [E, 2*inter, d] int8
            self.register_buffer("q_dn", q_dn_i8)            # [E, d, inter] int8
            self.log_sc_gu = nn.Parameter(torch.log(torch.clamp(sc_gu.to(torch.float32), min=1e-7)))
            self.log_sc_dn = nn.Parameter(torch.log(torch.clamp(sc_dn.to(torch.float32), min=1e-7)))
            self.num_experts = q_gu_i8.shape[0]
            self.d = q_gu_i8.shape[2]
            self.inter = q_dn_i8.shape[2]
            self.register_buffer("signs_gu", _get_signs_bf16(self.d))
            self.register_buffer("signs_dn", _get_signs_bf16(self.inter))
            self.act_fn = act_fn

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            # Matches transformers 5.x Qwen3MoeExperts.forward signature verbatim!
            final_hidden = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for e_t in expert_hit:
                e = int(e_t[0].item())
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur_x = hidden_states[token_idx]                                             # [N_e, d]
                x_rot = ((cur_x * self.signs_gu.unsqueeze(0)).view(-1, self.d // 64, 64) @ h64_bf16.T).reshape(-1, self.d)
                sc_gu_e = torch.exp(self.log_sc_gu[e]).to(cur_x.dtype).repeat_interleave(128, dim=-1)
                w_gu_e = self.q_gu[e].to(cur_x.dtype) * sc_gu_e                              # [2*inter, d]
                gu = F.linear(x_rot, w_gu_e)
                gate, up = gu.chunk(2, dim=-1)
                mid = self.act_fn(gate) * up                                                 # [N_e, inter]
                mid_rot = ((mid * self.signs_dn.unsqueeze(0)).view(-1, self.inter // 64, 64) @ h64_bf16.T).reshape(-1, self.inter)
                sc_dn_e = torch.exp(self.log_sc_dn[e]).to(cur_x.dtype).repeat_interleave(128, dim=-1)
                w_dn_e = self.q_dn[e].to(cur_x.dtype) * sc_dn_e                              # [d, inter]
                out_e = F.linear(mid_rot, w_dn_e)
                out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                final_hidden.index_add_(0, token_idx, out_e.to(final_hidden.dtype))
            return final_hidden

    # Build lightweight student shell (copying ONLY non-quantized params + structure, ZERO 61 GB duplicate!)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(hf_dir)
    n_layers = int(cfg.num_hidden_layers)
    with torch.device("meta"):
        student = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    # Materialize non-quantized modules by copying from teacher!
    student.model.embed_tokens = copy.deepcopy(teacher.model.embed_tokens)
    student.model.norm = copy.deepcopy(teacher.model.norm)
    student.model.rotary_emb = copy.deepcopy(teacher.model.rotary_emb)
    student.lm_head = copy.deepcopy(teacher.lm_head)
    for p in student.parameters():
        if not p.is_meta:
            p.requires_grad_(False)

    trainable_scales = []
    shrinkage_tau = 512.0
    tq = time.time()

    with torch.no_grad():
        for li in range(n_layers):
            p0 = f"{hess_dir}/layer_{li:02d}.pt"
            p1 = f"{hess_dir}/layer_{li}.pt"
            hl = torch.load(p0 if os.path.exists(p0) else p1, map_location=device, weights_only=False)
            t_layer = teacher.model.layers[li]
            s_layer = student.model.layers[li]

            # Copy tiny norms & router gate from teacher (all FROZEN!)
            s_layer.input_layernorm = copy.deepcopy(t_layer.input_layernorm)
            s_layer.post_attention_layernorm = copy.deepcopy(t_layer.post_attention_layernorm)
            s_layer.self_attn.q_norm = copy.deepcopy(t_layer.self_attn.q_norm)
            s_layer.self_attn.k_norm = copy.deepcopy(t_layer.self_attn.k_norm)
            s_layer.mlp.gate = copy.deepcopy(t_layer.mlp.gate)
            for mod_f in (s_layer.input_layernorm, s_layer.post_attention_layernorm, s_layer.self_attn.q_norm, s_layer.self_attn.k_norm, s_layer.mlp.gate):
                for p in mod_f.parameters():
                    p.requires_grad_(False)

            h_attn = 0.5 * (hl["h_attn"].to(torch.float32) + hl["h_attn"].to(torch.float32).T)
            h_o = 0.5 * (hl["h_o"].to(torch.float32) + hl["h_o"].to(torch.float32).T)
            for attr, h_mat in [("q_proj", h_attn), ("k_proj", h_attn), ("v_proj", h_attn), ("o_proj", h_o)]:
                w_orig = getattr(t_layer.self_attn, attr).weight.data
                _, q_i8, sc = quantize_oct15_batch_gpu(w_orig.unsqueeze(0), h_mat.unsqueeze(0), cb_gpu, glued=glued)
                fmod = FrozenOct15ScaleLinear(q_i8[0], sc[0], _get_signs_bf16(w_orig.shape[1]))
                setattr(s_layer.self_attn, attr, fmod)
                trainable_scales.append(fmod.log_scales)

            # Experts (128 experts/layer, batched 16 at a time)
            h_gu_all = hl["h_gu"].to(torch.float32)
            h_dn_all = hl["h_dn"].to(torch.float32)
            h_gu_mean = hl["h_gu_mean"].to(torch.float32)
            h_dn_mean = hl["h_dn_mean"].to(torch.float32)
            n_gu = hl["n_gu"]
            n_dn = hl["n_dn"]
            t_exp = t_layer.mlp.experts
            n_exp = h_gu_all.shape[0]
            q_gu_list, sc_gu_list, q_dn_list, sc_dn_list = [], [], [], []
            for e0 in range(0, n_exp, 16):
                e1 = min(e0 + 16, n_exp)
                bsz = e1 - e0
                ng_t = torch.tensor(n_gu[e0:e1], device=device, dtype=torch.float32)
                nd_t = torch.tensor(n_dn[e0:e1], device=device, dtype=torch.float32)
                wg_eb = (ng_t / (ng_t + shrinkage_tau)).view(bsz, 1, 1)
                wd_eb = (nd_t / (nd_t + shrinkage_tau)).view(bsz, 1, 1)
                h_gu_b = wg_eb * h_gu_all[e0:e1] + (1.0 - wg_eb) * h_gu_mean.unsqueeze(0)
                h_dn_b = wd_eb * h_dn_all[e0:e1] + (1.0 - wd_eb) * h_dn_mean.unsqueeze(0)
                h_gu_b = 0.5 * (h_gu_b + h_gu_b.transpose(-1, -2))
                h_dn_b = 0.5 * (h_dn_b + h_dn_b.transpose(-1, -2))
                w_gu_b = t_exp.gate_up_proj.data[e0:e1]
                w_dn_b = t_exp.down_proj.data[e0:e1]
                _, q_gu, sc_gu = quantize_oct15_batch_gpu(w_gu_b, h_gu_b, cb_gpu, glued=glued)
                _, q_dn, sc_dn = quantize_oct15_batch_gpu(w_dn_b, h_dn_b, cb_gpu, glued=glued)
                q_gu_list.append(q_gu)
                sc_gu_list.append(sc_gu)
                q_dn_list.append(q_dn)
                sc_dn_list.append(sc_dn)

            exp_mod = FrozenOct15MoeExperts(
                torch.cat(q_gu_list, dim=0),
                torch.cat(sc_gu_list, dim=0),
                torch.cat(q_dn_list, dim=0),
                torch.cat(sc_dn_list, dim=0),
                t_exp.act_fn,
            )
            s_layer.mlp.experts = exp_mod
            trainable_scales.append(exp_mod.log_sc_gu)
            trainable_scales.append(exp_mod.log_sc_dn)
            del hl, h_attn, h_o, h_gu_all, h_dn_all
            if (li + 1) % 8 == 0 or li == 0:
                alloc_gb = torch.cuda.memory_allocated() / (1024**3)
                print(f"  [{profile}] L{li+1:02d}/{n_layers} ({time.time()-tq:.1f}s, GPU alloc={alloc_gb:.1f} GB)", flush=True)

    quant_s = time.time() - tq
    student.eval()
    pre_ppl, pre_kl, pre_agree, _ = eval_batches_fn(student, eval_batches, bf16_top1, ref_lp_sub)
    pre_val_ppl, _, pre_val_agree, _ = eval_batches_fn(student, val_pool, bf16_val_top1)
    print(
        f"[30B-A3B PRE-KL  {profile:8s}] bpw={f_bpw:.2f}/{e_bpw:.2f} | WT2 PPL={pre_ppl:6.3f} (Δ={pre_ppl - bf16_ppl:+.3f}) "
        f"KL={pre_kl:.4f} Top1={pre_agree:.1f}% | val6d PPL={pre_val_ppl:6.3f} (Δ={pre_val_ppl - bf16_val_ppl:+.3f}) Top1={pre_val_agree:.1f}% | {quant_s:.1f}s",
        flush=True,
    )

    # Scales-only E2E Forward-KL distillation!
    opt = torch.optim.AdamW([{"params": trainable_scales, "lr": lr, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=kl_steps, eta_min=lr * 0.05)

    @torch.no_grad()
    def _val_kl():
        kls = []
        for vi in range(0, min(16, val_pool.shape[0])):
            xb = val_pool[vi : vi + 1].to(device)
            t_lp = F.log_softmax(teacher(xb).logits.to(torch.float32), dim=-1)
            s_lp = F.log_softmax(student(xb).logits.to(torch.float32), dim=-1)
            kls.append(float((t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean().item()))
        return sum(kls) / max(len(kls), 1)

    t_kl0 = time.time()
    vkl0 = _val_kl()
    print(f"  [30B-A3B E2E-KL step   0/{kl_steps}] val_KL = {vkl0:.5f} (GPU={torch.cuda.memory_allocated()/1024**3:.1f} GB)", flush=True)

    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()
    idx_ptr = 0
    for step in range(1, kl_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            xb = train_pool[idx_ptr % train_pool.shape[0] : (idx_ptr % train_pool.shape[0]) + 1].to(device)
            idx_ptr += 1
            with torch.no_grad():
                t_lp = F.log_softmax(teacher(xb).logits.to(torch.float32), dim=-1)
                t_p = t_lp.exp()
            s_lp = F.log_softmax(student(xb).logits.to(torch.float32), dim=-1)
            kl = (t_p * (t_lp - s_lp)).sum(dim=-1).mean() / float(grad_accum)
            kl.backward()
            loss_acc += float(kl.item())
        torch.nn.utils.clip_grad_norm_(trainable_scales, 1.0)
        opt.step()
        sched.step()
        if step % 40 == 0 or step == kl_steps:
            student.eval()
            vkl = _val_kl()
            print(f"  [30B-A3B E2E-KL step {step:3d}/{kl_steps}] train_KL={loss_acc:.5f} | val_KL={vkl:.5f} ({100*(vkl-vkl0)/vkl0:+.1f}%) | {time.time()-t_kl0:.1f}s", flush=True)
            student.train()

    student.gradient_checkpointing_disable()
    student.eval()
    post_ppl, post_kl, post_agree, _ = eval_batches_fn(student, eval_batches, bf16_top1, ref_lp_sub)
    post_val_ppl, _, post_val_agree, _ = eval_batches_fn(student, val_pool, bf16_val_top1)
    kl_s = time.time() - t_kl0
    print(
        f"[30B-A3B POST-KL {profile:8s}] bpw={f_bpw:.2f}/{e_bpw:.2f} | WT2 PPL={post_ppl:6.3f} (Δ={post_ppl - bf16_ppl:+.3f}, "
        f"vs pre={post_ppl - pre_ppl:+.3f}) KL={post_kl:.4f} Top1={post_agree:.1f}% | "
        f"val6d PPL={post_val_ppl:6.3f} (Δ={post_val_ppl - bf16_val_ppl:+.3f}, vs pre={post_val_ppl - pre_val_ppl:+.3f}) Top1={post_val_agree:.1f}% | {kl_s:.1f}s",
        flush=True,
    )
    return {
        "profile": profile, "fixed_bpw": f_bpw, "enum_bpw": e_bpw,
        "bf16_ppl": round(bf16_ppl, 3), "bf16_val_ppl": round(bf16_val_ppl, 3),
        "pre_ppl": round(pre_ppl, 3), "post_ppl": round(post_ppl, 3),
        "pre_val_ppl": round(pre_val_ppl, 3), "post_val_ppl": round(post_val_ppl, 3),
        "pre_kl": round(pre_kl, 4), "post_kl": round(post_kl, 4),
        "pre_top1": round(pre_agree, 1), "post_top1": round(post_agree, 1),
        "pre_val_top1": round(pre_val_agree, 1), "post_val_top1": round(post_val_agree, 1),
        "quant_s": round(quant_s, 1), "kl_s": round(kl_s, 1),
    }


@app.local_entrypoint()
def main(profiles: str = "c2g-o15,c3g-o15", kl_steps: int = 160):
    profs = [p.strip().lower() for p in profiles.split(",") if p.strip()]
    print(f"=== Qwen3-30B-A3B Stage 3 Scales-Only E2E Forward-KL on H200 ({profs}) ===", flush=True)
    handles = [run_stage3_30b_kl_h200.spawn(profile=p, kl_steps=kl_steps) for p in profs]
    all_res = [h.get() for h in handles]
    bf16 = all_res[0]["bf16_ppl"]
    bf16_v = all_res[0]["bf16_val_ppl"]
    print("\n" + "=" * 114)
    print(f"  QWEN3-30B-A3B STAGE 3 SCALES-ONLY KL SUMMARY (BF16 WT2={bf16} | BF16 val6d={bf16_v})")
    print("=" * 114)
    for r in all_res:
        print(
            f"  {r['profile']:8s} | bpw={r['fixed_bpw']:.2f}/{r['enum_bpw']:.2f} | "
            f"WT2 {r['pre_ppl']:6.3f}->{r['post_ppl']:6.3f} (Δ={r['post_ppl']-bf16:+.3f}) KL {r['pre_kl']:.4f}->{r['post_kl']:.4f} Top1 {r['pre_top1']:.1f}%->{r['post_top1']:.1f}% | "
            f"val6d {r['pre_val_ppl']:6.3f}->{r['post_val_ppl']:6.3f} (Δ={r['post_val_ppl']-bf16_v:+.3f}) Top1 {r['pre_val_top1']:.1f}%->{r['post_val_top1']:.1f}% | {r['kl_s']:.1f}s"
        )
