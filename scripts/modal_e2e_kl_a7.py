#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Track C: Full 48-Layer End-to-End Real-`A7` Teacher KL Distillation for `Qwen/Qwen3-30B-A3B`!

Directly optimizes ALL continuous `.fspr` v3 parameters across the ENTIRE 48-layer MoE model
simultaneously on a single H100-80GB GPU (~41 GB peak VRAM via gradient checkpointing!):
  - Every FP16 `group_scale` (with exact FP16-STE) of Q/K/V/O, all 6,144 MoE experts, and `lm_head`
  - Every FP32 `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `final_norm`
  - Every FP32 `router_gate` (`mlp.gate`) across all 48 layers

While keeping the packed 2/3/4/5-bit Hurwitz `D_4^*` integer lattice codes (`q_odd`, `twists`)
and online RHT-64 signs 100% FIXED, and simulating `twindragon-runtime`'s EXACT forward pass:
  - Online RHT-64 + per-group `A7` (`qmax=63`) symmetric integer activations (via STE)
  - F16 KV cache rounding
  - Exact sparse top-64 + tail-bucket teacher KL `KL(p_BF16 || p_student_A7)` over our balanced
    4-pillar mixed corpus (25% C4 prose, 25% Python code, 25% OpenThoughts `<think>` reasoning,
    12.5% MetaMathQA, 12.5% UltraChat — train splits ONLY, zero eval overlap!).

Exports native `.fspr` v3 by byte-exact patching of the updated FP16 scales & FP32 norms/routers
(zero re-packing, zero `.fspr` format change -> runs directly in `twindragon-runtime`!).

Usage:
  uvx modal run --detach scripts/modal_e2e_kl_a7.py --profiles moe-h2,moe-h23,moe-h3,moe-h34
  uvx modal run --detach scripts/modal_e2e_kl_a7.py --profiles moe-h2,moe-h23 --src-suffix mixed-blockwise-a7 --out-suffix mixed-bw-e2e-a7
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

APP_NAME = "twindragon-e2e-kl-a7"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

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
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/python")
)

app = modal.App(APP_NAME, image=gpu_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=3600)
def build_e2e_teacher_probes(
    model_key: str = "qwen3-30b-a3b",
    n_seq: int = 128,
    seqlen: int = 1024,
    topk: int = 64,
) -> str:
    """One-time ~45s BF16 teacher pass caching exact top-64 + tail distributions for mixed cal tokens."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    try:
        vol.reload()
    except Exception:
        pass

    out_pt = Path(CACHE_DIR) / f"e2e_teacher_{model_key}_mixed_{n_seq}x{seqlen}_k{topk}.pt"
    if out_pt.exists():
        print(f"[cache hit] E2E teacher probes already at {out_pt}", flush=True)
        return str(out_pt)

    tok_pt = Path(CACHE_DIR) / f"mixed_cal_tokens_qwen3_{n_seq}x2048.pt"
    if not tok_pt.exists():
        raise FileNotFoundError(f"Missing mixed cal tokens {tok_pt}; run modal_blockwise_a7.py first")
    cal_ids = torch.load(tok_pt, weights_only=True)[:, :seqlen].contiguous()  # [128, 1024]

    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    t0 = time.time()
    print(f"[E2E teacher] Loading BF16 {hf_dir} onto H100...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    top_ids = torch.empty((n_seq, seqlen, topk), dtype=torch.int32)
    top_probs = torch.empty((n_seq, seqlen, topk), dtype=torch.float16)
    tail_prob = torch.empty((n_seq, seqlen), dtype=torch.float16)

    with torch.no_grad():
        for i in range(0, n_seq, 2):
            x = cal_ids[i : i + 2].cuda()
            logits = model(input_ids=x, use_cache=False).logits.to(torch.float32)  # [B, S, V]
            probs = F.softmax(logits, dim=-1)
            tp, ti = torch.topk(probs, k=topk, dim=-1)
            tail = (1.0 - tp.sum(dim=-1)).clamp(min=1e-7)
            top_ids[i : i + 2] = ti.to(torch.int32).cpu()
            top_probs[i : i + 2] = tp.to(torch.float16).cpu()
            tail_prob[i : i + 2] = tail.to(torch.float16).cpu()
            if (i + 2) % 32 == 0 or (i + 2) == n_seq:
                print(f"  [E2E teacher] cached {i+2}/{n_seq} seqs ({time.time()-t0:.1f}s)", flush=True)

    torch.save(
        {"input_ids": cal_ids, "top_ids": top_ids, "top_probs": top_probs, "tail_prob": tail_prob},
        out_pt,
    )
    vol.commit()
    print(f"[E2E teacher] Saved {out_pt} ({out_pt.stat().st_size / (1024**2):.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return str(out_pt)


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=10800)
def run_e2e_kl_a7_qwen30b(
    profile: str,
    teacher_pt: str,
    src_suffix: str = "mixed-gauge-ldlq",
    out_suffix: str = "mixed-e2e-kl-a7",
    steps: int = 80,
    grad_accum: int = 4,
    lr_scale: float = 2e-4,
    lr_norm: float = 5e-5,
    lr_router: float = 2e-5,
    warmup_steps: int = 10,
    force: bool = False,
) -> dict:
    """
    Full 48-layer End-to-End Teacher KL Distillation through REAL `twindragon-runtime` A7 + RHT-64!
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
        unpack_htwist_dot_np,
    )
    from twindragon_htwist import (
        _mul_beta_torch,
        fp16_round_ste_torch,
        hadamard_matrix_np,
        quantize_act_a7_rht_ste_torch,
    )

    try:
        vol.reload()
    except Exception:
        pass

    model_key = "qwen3-30b-a3b"
    src_fspr = f"{CACHE_DIR}/fspr/{model_key}-{profile}-{src_suffix}.fspr"
    out_fspr = f"{CACHE_DIR}/fspr/{model_key}-{profile}-{out_suffix}.fspr"
    meta_file = Path(CACHE_DIR) / "cal_results" / f"{model_key}__{profile}__{out_suffix}.json"
    if (not force) and os.path.exists(out_fspr) and meta_file.exists():
        cached = json.loads(meta_file.read_text())
        print(f"[cache hit] {profile} {out_suffix} already at {out_fspr}", flush=True)
        return cached
    if not os.path.exists(src_fspr):
        raise FileNotFoundError(f"Missing source .fspr checkpoint: {src_fspr}")

    t_start = time.time()
    device = torch.device("cuda")
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)

    print(f"[{profile} {out_suffix}] Loading teacher probes {teacher_pt}...", flush=True)
    td = torch.load(teacher_pt, weights_only=True)
    cal_ids = td["input_ids"]     # [128, 1024]
    top_ids = td["top_ids"]       # [128, 1024, 64]
    top_probs = td["top_probs"]   # [128, 1024, 64]
    tail_prob = td["tail_prob"]   # [128, 1024]
    n_seq, seqlen = cal_ids.shape
    val_idx = list(range(0, 8))
    train_idx = list(range(8, n_seq))

    # ------------------------------------------------------------------
    # Read `.fspr` v3 once, recording exact byte offsets of every mutable slice
    # (`scales_f16`, `norms`, `router_gate`) for instant bit-exact patching on save!
    # ------------------------------------------------------------------
    patch_offsets: Dict[str, Tuple[int, int, str]] = {}  # key -> (byte_off, n_elems, dtype)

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
        hdr = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        (
            tag, qmax, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride,
            group_chunks, num_groups, _packed_bytes, rht_bs, data_len,
        ) = hdr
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
            rht_s = torch.from_numpy(np.frombuffer(_read_exact(f, s_len), dtype=np.int8).copy()).to(
                device=device, dtype=torch.float32
            )
        if k_bits in (24, 60):
            from twindragon_polytope import unpack_polytope_dot_torch
            packed_t = torch.frombuffer(bytearray(data_bytes), dtype=torch.uint8).to(device)
            wint_i8 = unpack_polytope_dot_torch(packed_t, rows, chunks, k_bits, dtype=torch.int8)
            del packed_t
        else:
            q_odd, tw = unpack_htwist_dot_np(data_bytes, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride)
            qt = torch.from_numpy(q_odd).to(device=device, dtype=torch.float32)
            twt = torch.from_numpy(tw).to(device=device, dtype=torch.uint8)
            wq = torch.where(twt.unsqueeze(-1) == 1, _mul_beta_torch(qt), qt)
            wint_i8 = wq.reshape(rows, chunks * 4).round().to(torch.int8)
            del qt, twt, wq
        return {
            "wint": wint_i8,
            "sc0": torch.from_numpy(sc_f16.astype(np.float32)).to(device=device, dtype=torch.float32),
            "gs": group_chunks * 4,
            "rht_signs": rht_s,
            "rht_bs": rht_bs,
            "qmax": qmax,
        }

    print(f"[{profile} {out_suffix}] Unpacking {src_fspr} directly onto H100...", flush=True)
    t_load = time.time()
    layers_data = []
    with open(src_fspr, "rb") as f:
        magic = _read_exact(f, 8)
        assert magic == FSPR_MAGIC_V3, f"bad magic {magic!r}"
        hdr_fmt = "<IIIIIIIfdBIIIB"
        (
            d, _inter, n_layers, n_q_h, n_kv_h, hd, vocab, eps, rope_theta,
            tie_emb, n_exp, top_k, moe_inter, norm_topk,
        ) = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        (has_emb,) = struct.unpack("<B", _read_exact(f, 1))
        assert has_emb == 1 and tie_emb == 0, "Expected untied embed_bf16 for Qwen3-30B-A3B"
        emb_u16 = read_u16_raw(f).reshape(vocab, d)
        embed_bf16 = torch.from_numpy(emb_u16.view(np.int16)).view(torch.bfloat16).to(device=device)

        lm_head = read_lin_tracked(f, "lm_head")
        final_norm = read_f32_tracked(f, "final_norm")

        for l in range(n_layers):
            in_n = read_f32_tracked(f, f"L{l}.in_norm")
            post_n = read_f32_tracked(f, f"L{l}.post_norm")
            (has_qn,) = struct.unpack("<B", _read_exact(f, 1))
            q_n = read_f32_tracked(f, f"L{l}.q_norm") if has_qn else None
            (has_kn,) = struct.unpack("<B", _read_exact(f, 1))
            k_n = read_f32_tracked(f, f"L{l}.k_norm") if has_kn else None

            q_p = read_lin_tracked(f, f"L{l}.q")
            k_p = read_lin_tracked(f, f"L{l}.k")
            v_p = read_lin_tracked(f, f"L{l}.v")
            o_p = read_lin_tracked(f, f"L{l}.o")

            (mlp_tag, n_exp_l, _tk, _ntk) = struct.unpack("<BIIB", _read_exact(f, 10))
            assert mlp_tag == TAG_MLP_MOE and n_exp_l == n_exp
            router = read_f32_tracked(f, f"L{l}.router").view(n_exp, d)

            # Stack expert integer weights & base scales for compact GPU storage
            eg_w, eg_s, eu_w, eu_s, ed_w, ed_s, ed_rht = [], [], [], [], [], [], []
            gu_rht = None
            exp_gs = 128
            for e in range(n_exp):
                eg = read_lin_tracked(f, f"L{l}.E{e}.g")
                eu = read_lin_tracked(f, f"L{l}.E{e}.u")
                ed = read_lin_tracked(f, f"L{l}.E{e}.d")
                if e == 0:
                    gu_rht = eg["rht_signs"]
                    exp_gs = eg["gs"]
                eg_w.append(eg["wint"]); eg_s.append(eg["sc0"])
                eu_w.append(eu["wint"]); eu_s.append(eu["sc0"])
                ed_w.append(ed["wint"]); ed_s.append(ed["sc0"])
                ed_rht.append(ed["rht_signs"])

            (has_sh,) = struct.unpack("<B", _read_exact(f, 1))
            assert has_sh == 0
            (has_shg,) = struct.unpack("<B", _read_exact(f, 1))
            assert has_shg == 0

            layers_data.append({
                "in_norm": in_n, "post_norm": post_n, "q_norm": q_n, "k_norm": k_n,
                "q": q_p, "k": k_p, "v": v_p, "o": o_p, "router": router,
                "eg_w": torch.stack(eg_w, dim=0), "eg_s0": torch.stack(eg_s, dim=0),
                "eu_w": torch.stack(eu_w, dim=0), "eu_s0": torch.stack(eu_s, dim=0),
                "ed_w": torch.stack(ed_w, dim=0), "ed_s0": torch.stack(ed_s, dim=0),
                "gu_rht": gu_rht, "ed_rht": ed_rht, "exp_gs": exp_gs,
            })

    alloc_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"[{profile} {out_suffix}] Loaded {n_layers}L onto H100 in {time.time()-t_load:.1f}s ({alloc_gb:.1f} GB VRAM)", flush=True)

    # Precompute exact RoPE tables [1, 1, seqlen, hd]
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    pos_t = torch.arange(seqlen, device=device, dtype=torch.float32)
    freqs = torch.outer(pos_t, inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    rope_cos = emb_f.cos().view(1, 1, seqlen, hd)
    rope_sin = emb_f.sin().view(1, 1, seqlen, hd)

    def apply_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        half = hd // 2
        return x * rope_cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * rope_sin

    def eff_sc(s0: torch.Tensor, dl: torch.Tensor) -> torch.Tensor:
        return fp16_round_ste_torch(s0 * torch.exp(torch.clamp(dl, -0.50, 0.50)))

    def lin_a7(x_rot_q: torch.Tensor, wint: torch.Tensor, sc: torch.Tensor, gs: int) -> torch.Tensor:
        return F.linear(x_rot_q, wint.to(torch.float32) * sc.repeat_interleave(gs, dim=-1))

    # Build trainable continuous parameters (all initialized at 0 delta = exact source .fspr!)
    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []
    router_params: List[nn.Parameter] = []

    p_final_norm = nn.Parameter(final_norm.clone()); norm_params.append(p_final_norm)
    p_dl_head = nn.Parameter(torch.zeros_like(lm_head["sc0"])); scale_params.append(p_dl_head)

    layer_params = []
    for l in range(n_layers):
        ld = layers_data[l]
        lp = {
            "in_norm": nn.Parameter(ld["in_norm"].clone()),
            "post_norm": nn.Parameter(ld["post_norm"].clone()),
            "q_norm": nn.Parameter(ld["q_norm"].clone()),
            "k_norm": nn.Parameter(ld["k_norm"].clone()),
            "router": nn.Parameter(ld["router"].clone()),
            "dl_q": nn.Parameter(torch.zeros_like(ld["q"]["sc0"])),
            "dl_k": nn.Parameter(torch.zeros_like(ld["k"]["sc0"])),
            "dl_v": nn.Parameter(torch.zeros_like(ld["v"]["sc0"])),
            "dl_o": nn.Parameter(torch.zeros_like(ld["o"]["sc0"])),
            "dl_g": nn.Parameter(torch.zeros_like(ld["eg_s0"])),
            "dl_u": nn.Parameter(torch.zeros_like(ld["eu_s0"])),
            "dl_d": nn.Parameter(torch.zeros_like(ld["ed_s0"])),
        }
        norm_params.extend([lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"]])
        router_params.append(lp["router"])
        scale_params.extend([lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"]])
        layer_params.append(lp)

    def make_layer_fn(l: int):
        ld = layers_data[l]
        exp_gs = ld["exp_gs"]
        def _fwd(
            h_in, p_in_n, p_post_n, p_qn, p_kn, p_rt,
            dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d,
        ):
            bsz = h_in.shape[0]
            xn = apply_rms_norm(h_in, p_in_n)
            xn_q = quantize_act_a7_rht_ste_torch(xn, ld["q"]["rht_signs"], ld["q"]["rht_bs"], h64, ld["q"]["gs"], qmax=63)
            q = lin_a7(xn_q, ld["q"]["wint"], eff_sc(ld["q"]["sc0"], dl_q), ld["q"]["gs"]).view(bsz, seqlen, n_q_h, hd)
            k = lin_a7(xn_q, ld["k"]["wint"], eff_sc(ld["k"]["sc0"], dl_k), ld["k"]["gs"]).view(bsz, seqlen, n_kv_h, hd)
            v = lin_a7(xn_q, ld["v"]["wint"], eff_sc(ld["v"]["sc0"], dl_v), ld["v"]["gs"]).view(bsz, seqlen, n_kv_h, hd)

            q = apply_rope(apply_rms_norm(q, p_qn).transpose(1, 2))
            k = apply_rope(apply_rms_norm(k, p_kn).transpose(1, 2))
            v = v.transpose(1, 2)
            kf = k + (k.to(torch.float16).to(torch.float32) - k).detach()
            vf = v + (v.to(torch.float16).to(torch.float32) - v).detach()
            attn = F.scaled_dot_product_attention(q, kf, vf, is_causal=True, enable_gqa=True)
            attn_f = attn.transpose(1, 2).reshape(bsz, seqlen, n_q_h * hd)
            o_q = quantize_act_a7_rht_ste_torch(attn_f, ld["o"]["rht_signs"], ld["o"]["rht_bs"], h64, ld["o"]["gs"], qmax=63)
            h_mid = h_in + lin_a7(o_q, ld["o"]["wint"], eff_sc(ld["o"]["sc0"], dl_o), ld["o"]["gs"])

            xn_m = apply_rms_norm(h_mid, p_post_n).reshape(-1, d)
            r_log = F.linear(xn_m, p_rt)
            probs = F.softmax(r_log, dim=-1)
            tw, tidx = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk:
                tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            xn_mq = quantize_act_a7_rht_ste_torch(xn_m, ld["gu_rht"], 64, h64, exp_gs, qmax=63)
            sg = eff_sc(ld["eg_s0"], dl_g)
            su = eff_sc(ld["eu_s0"], dl_u)
            sd = eff_sc(ld["ed_s0"], dl_d)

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
                ge = lin_a7(xeq, ld["eg_w"][e], sg[e], exp_gs)
                ue = lin_a7(xeq, ld["eu_w"][e], su[e], exp_gs)
                me = F.silu(ge) * ue
                mq = quantize_act_a7_rht_ste_torch(me, ld["ed_rht"][e], 64, h64, exp_gs, qmax=63)
                de = lin_a7(mq, ld["ed_w"][e], sd[e], exp_gs)
                mlp_out.index_add_(0, ti, de * we)

            return h_mid + mlp_out.view(bsz, seqlen, d)
        return _fwd

    layer_fns = [make_layer_fn(l) for l in range(n_layers)]

    def forward_kl(seq_idx: int, use_ckpt: bool) -> torch.Tensor:
        ids = cal_ids[seq_idx : seq_idx + 1].to(device)
        h = F.embedding(ids, embed_bf16).to(torch.float32)
        for l in range(n_layers):
            lp = layer_params[l]
            args = (
                h, lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"], lp["router"],
                lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"],
            )
            h = checkpoint(layer_fns[l], *args, use_reentrant=False) if use_ckpt else layer_fns[l](*args)

        hn = apply_rms_norm(h, p_final_norm)
        hn_q = quantize_act_a7_rht_ste_torch(hn, lm_head["rht_signs"], lm_head["rht_bs"], h64, lm_head["gs"], qmax=63)
        logits = lin_a7(hn_q, lm_head["wint"], eff_sc(lm_head["sc0"], p_dl_head), lm_head["gs"])  # [1, S, V]
        log_probs = F.log_softmax(logits, dim=-1)

        t_ids = top_ids[seq_idx : seq_idx + 1].to(device=device, dtype=torch.long)  # [1, S, K]
        t_p = top_probs[seq_idx : seq_idx + 1].to(device=device, dtype=torch.float32)  # [1, S, K]
        t_tail = tail_prob[seq_idx : seq_idx + 1].to(device=device, dtype=torch.float32).clamp(min=1e-7)

        q_lp = torch.gather(log_probs, dim=-1, index=t_ids)
        q_p_sum = torch.exp(q_lp).sum(dim=-1)
        q_tail = (1.0 - q_p_sum).clamp(min=1e-7)

        kl_top = torch.sum(t_p * (torch.log(t_p.clamp(min=1e-9)) - q_lp), dim=-1)
        kl_tail = t_tail * (torch.log(t_tail) - torch.log(q_tail))
        return (kl_top + kl_tail).mean()

    @torch.no_grad()
    def eval_val_kl() -> float:
        tot = 0.0
        for vi in val_idx:
            tot += float(forward_kl(vi, use_ckpt=False).item())
        return tot / len(val_idx)

    val_kl_0 = eval_val_kl()
    best_val_kl = val_kl_0
    print(f"[{profile} {out_suffix}] Initial unseen val KL (real A7) = {val_kl_0:.5f}", flush=True)

    def snapshot_state() -> dict:
        st = {"final_norm": p_final_norm.data.detach().cpu().clone(), "dl_head": p_dl_head.data.detach().cpu().clone()}
        for l in range(n_layers):
            lp = layer_params[l]
            st[l] = {k: v.data.detach().cpu().clone() for k, v in lp.items()}
        return st

    best_state = snapshot_state()

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
            {"params": router_params, "lr": lr_router, "weight_decay": 0.0},
        ]
    )
    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(warmup_steps, 1))
        prog = float(step_idx - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(20260405)
    all_params = scale_params + norm_params + router_params

    history = [{"step": 0, "val_kl": round(val_kl_0, 5)}]
    for st in range(1, steps + 1):
        t_st = time.time()
        opt.zero_grad(set_to_none=True)
        picks = rng.choice(train_idx, size=grad_accum, replace=False).tolist()
        tr_kl = 0.0
        for idx_s in picks:
            loss = forward_kl(idx_s, use_ckpt=True) / float(grad_accum)
            loss.backward()
            tr_kl += float(loss.item())
        torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        opt.step()
        sched.step()

        if st % 10 == 0 or st == steps:
            vkl = eval_val_kl()
            rel = 100.0 * (vkl - val_kl_0) / max(val_kl_0, 1e-12)
            if vkl < best_val_kl:
                best_val_kl = vkl
                best_state = snapshot_state()
                mark = " *BEST*"
            else:
                mark = ""
            history.append({"step": st, "train_kl": round(tr_kl, 5), "val_kl": round(vkl, 5)})
            print(
                f"  [{profile} {out_suffix}] step {st:3d}/{steps}: train_KL={tr_kl:.5f} "
                f"val_KL={vkl:.5f} ({rel:+.2f}%) [{time.time()-t_st:.1f}s/st]{mark}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Byte-exact patch of best continuous params back into native `.fspr` v3!
    # ------------------------------------------------------------------
    tmp_fspr = f"/tmp/{model_key}-{profile}-{out_suffix}.fspr"
    shutil.copy2(src_fspr, tmp_fspr)
    with open(tmp_fspr, "r+b") as f:
        def write_patch(key: str, tensor_cpu: torch.Tensor) -> None:
            off, n_el, dt = patch_offsets[key]
            f.seek(off)
            if dt == "f32":
                arr = tensor_cpu.reshape(-1).to(torch.float32).numpy().astype("<f4")
                assert arr.size == n_el
                f.write(arr.tobytes())
            else:
                arr = tensor_cpu.reshape(-1).to(torch.float16).numpy().astype("<f2")
                assert arr.size == n_el
                f.write(arr.tobytes())

        write_patch("final_norm", best_state["final_norm"])
        sc_head_new = (lm_head["sc0"].cpu() * torch.exp(torch.clamp(best_state["dl_head"], -0.50, 0.50))).clamp(min=1e-7)
        write_patch("lm_head", sc_head_new)

        for l in range(n_layers):
            ld = layers_data[l]
            bs = best_state[l]
            write_patch(f"L{l}.in_norm", bs["in_norm"])
            write_patch(f"L{l}.post_norm", bs["post_norm"])
            write_patch(f"L{l}.q_norm", bs["q_norm"])
            write_patch(f"L{l}.k_norm", bs["k_norm"])
            write_patch(f"L{l}.router", bs["router"])
            for nm in ("q", "k", "v", "o"):
                sc_new = (ld[nm]["sc0"].cpu() * torch.exp(torch.clamp(bs[f"dl_{nm}"], -0.50, 0.50))).clamp(min=1e-7)
                write_patch(f"L{l}.{nm}", sc_new)
            sg_new = (ld["eg_s0"].cpu() * torch.exp(torch.clamp(bs["dl_g"], -0.50, 0.50))).clamp(min=1e-7)
            su_new = (ld["eu_s0"].cpu() * torch.exp(torch.clamp(bs["dl_u"], -0.50, 0.50))).clamp(min=1e-7)
            sd_new = (ld["ed_s0"].cpu() * torch.exp(torch.clamp(bs["dl_d"], -0.50, 0.50))).clamp(min=1e-7)
            for e in range(n_exp):
                write_patch(f"L{l}.E{e}.g", sg_new[e])
                write_patch(f"L{l}.E{e}.u", su_new[e])
                write_patch(f"L{l}.E{e}.d", sd_new[e])
        f.flush()

    Path(out_fspr).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tmp_fspr, out_fspr)
    os.remove(tmp_fspr)

    gain_pct = 100.0 * (val_kl_0 - best_val_kl) / max(val_kl_0, 1e-12)
    res = {
        "model": model_key,
        "profile": profile,
        "src_fspr": src_fspr,
        "out_fspr": out_fspr,
        "val_kl_before": round(val_kl_0, 5),
        "val_kl_after": round(best_val_kl, 5),
        "val_kl_reduction_pct": round(gain_pct, 2),
        "steps": steps,
        "elapsed_s": round(time.time() - t_start, 1),
        "history": history,
    }
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(
        f"[{profile} {out_suffix}] DONE in {res['elapsed_s']}s | unseen val KL: "
        f"{val_kl_0:.5f} -> {best_val_kl:.5f} ({-gain_pct:+.2f}%) | saved -> {out_fspr}",
        flush=True,
    )
    return res


@app.local_entrypoint()
def main(
    profiles: str = "moe-h2,moe-h23,moe-h3,moe-h34",
    src_suffix: str = "mixed-blockwise-a7",
    out_suffix: str = "mixed-bw-e2e-a7",
    steps: int = 80,
    force: bool = False,
):
    prof_list = [p.strip() for p in profiles.split(",") if p.strip()]
    print(f"=== TRACK C: FULL 48L E2E REAL-A7 TEACHER KL DISTILLATION ({prof_list}) ===", flush=True)
    teacher_pt = build_e2e_teacher_probes.remote("qwen3-30b-a3b", 128, 1024, 64)
    # Bitwidth-adaptive LR: higher bitwidths start at KL~0.033 and need gentler updates than H2/H23!
    lr_by_prof = {
        "moe-h2":  (2.0e-4, 5.0e-5, 2.0e-5),
        "moe-h23": (1.8e-4, 4.5e-5, 1.8e-5),
        "moe-h3":  (6.0e-5, 1.5e-5, 6.0e-6),
        "moe-h34": (4.0e-5, 1.0e-5, 4.0e-6),
    }
    calls = []
    for p in prof_list:
        lrs, lrn, lrr = lr_by_prof.get(p, (1.5e-4, 4.0e-5, 1.5e-5))
        calls.append(
            run_e2e_kl_a7_qwen30b.spawn(p, teacher_pt, src_suffix, out_suffix, steps, 4, lrs, lrn, lrr, 10, force)
        )
    rows = [c.get() for c in calls]
    out_json = REPO_ROOT / "docs" / f"qwen30b_{out_suffix.replace('-', '_')}_results.json"
    out_json.write_text(json.dumps({"results": rows}, indent=2))
    print(f"\nSaved Track C summary -> {out_json}", flush=True)
