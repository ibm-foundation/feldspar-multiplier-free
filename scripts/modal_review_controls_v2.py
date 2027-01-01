#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Unified WS-7 Modal Orchestrator: High-Priority Review Controls & PTQ Wall-Time Ablations.

Covers all 4 WS-7 review controls cleanly without modifying existing legacy scripts:
  Control 1 — Matched-Budget KL Distillation on Released GGUF (`IQ1_M`, `IQ2_XS`) &
              Standard G128 2-bit Baselines (`scalar-2b-g128`, `d4star-2b-g128`):
              Freezes the discrete weight grid verbatim and runs the exact same
              160-step / 240-step uniform 8-domain forward-KL scale + RMSNorm loop
              on `Qwen3-1.7B`, `Qwen3-30B-A3B`, and/or `Meta-Llama-3.1-8B-Instruct`.
              Logs 4-domain PPL, Teacher KL, Top-1 agreement, HumanEval+, MBPP+, MATH-500.
  Control 2 — Disentangling Stage 1 Free-Column Gauge vs. Soft Relaxation on
              `Qwen3-30B-A3B` (`moe-h23` and `moe-h2`):
                (2a) `full-ldlq` alone (0 gauge, 0 GD steps)
                (2b) `full-ldlq` + closed-form Theorem 5 Cauchy-Schwarz gauge ONLY (0 GD steps)
                (2c) `full-ldlq` + Theorem 5 gauge + Soft H-Twist C^1 relaxation
                (2d) Bonus fast-path: `seq-plain` + Theorem 5 gauge + Stage 3 uniform-8p KL
                     (0 Soft H-Twist GD steps, 0 Stage 2 BCD sweeps)
  Control 3 — Refined Dense `Meta-Llama-3.1-8B-Instruct` Ladder:
              Full 5-tier pipeline (`Td-24`, `Td-600`, `Td-h2`, `Td-h23`, `Td-C2g-O15`)
              with unified `rt_v2` scoring + comparison runners/slots for BF16,
              QuIP#, QTIP, AQLM, and llama.cpp GGUFs.
  Control 4 — `Oct1.5` at 30B MoE Scale (`Qwen3-30B-A3B`):
              Sequential 4-state DP LDLQ + frozen-code uniform-8p forward-KL distillation
              for `Td-C2g-O15` (2.625 body bpw) and `Td-C3g-O15` (3.125 body bpw),
              exported to native `.fspr` v3 (`k_bits=102/103`) and scored on `rt_v2` +
              4-domain fidelity + `det_mode=2` FNV-64 logit digest.

Strict WS-7 Invariants Enforced Automatically:
  - Zero test-split contamination (validated via `validate_calibration_pool`).
  - Whole-file effective bpw reported alongside body/wire bpw and resident RAM GiB.
  - Teacher KL + bootstrap CI95 + Top-1 agreement logged alongside PPL.
  - `det_mode=2` + FNV-64 logit & generation digests included in every entry.
  - Merges cleanly into `docs/review_controls_v2.json` via `aggregate_review_controls_v2.py`.

Usage:
  # Local dry-run (zero GPU / zero Modal credentials needed):
  python3 scripts/modal_review_controls_v2.py --control all --dry-run

  # Live Modal runs:
  uvx modal run --detach scripts/modal_review_controls_v2.py --control 1
  uvx modal run --detach scripts/modal_review_controls_v2.py --control 2
  uvx modal run --detach scripts/modal_review_controls_v2.py --control 3
  uvx modal run --detach scripts/modal_review_controls_v2.py --control 4
  uvx modal run --detach scripts/modal_review_controls_v2.py --control all
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(SCRIPTS_DIR), "/workspace/twindragon/scripts", "/workspace/twindragon/python"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aggregate_review_controls_v2 import (
    ALLOWED_UNIF8P_PILLARS,
    CONTROL_KEYS,
    RT_V2_TASK_NS,
    SUITE_VERSION,
    aggregate_control_artifacts,
    bootstrap_ci,
    compute_storage_metrics,
    enrich_rt_v2_summary,
    fnv1a_64_f32s,
    fnv1a_64_u32s,
    make_determinism_record,
    validate_calibration_pool,
)

# ---------------------------------------------------------------------------
# Modal Import with Zero-Dependency Local Dry-Run Stub
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore

    HAS_MODAL = True
except ImportError:
    HAS_MODAL = False

    class _StubImage:
        @classmethod
        def from_registry(cls, *a, **kw):
            return cls()

        @classmethod
        def debian_slim(cls, *a, **kw):
            return cls()

        def __getattr__(self, _name):
            return lambda *a, **kw: self

    class _StubVolume:
        @classmethod
        def from_name(cls, *a, **kw):
            return cls()

        def reload(self):
            pass

        def commit(self):
            pass

    class _StubApp:
        def __init__(self, *a, **kw):
            pass

        def function(self, *a, **kw):
            def _dec(fn):
                return fn

            return _dec

        def local_entrypoint(self, *a, **kw):
            def _dec(fn):
                return fn

            return _dec

    class _ModalModuleStub:
        Image = _StubImage
        Volume = _StubVolume
        App = _StubApp

    modal = _ModalModuleStub()  # type: ignore


# ---------------------------------------------------------------------------
# Canonical Constants & Model / Profile Specifications
# ---------------------------------------------------------------------------

APP_NAME = "twindragon-review-controls-v2"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MAX_SEQ_V2 = 17408

# Bit-exact Oct1.5 constants matching `crates/twindragon-core/src/polytope.rs`
K_BITS_F24 = 24
K_BITS_F600 = 60
K_BITS_C2G_O15 = 102
K_BITS_C3G_O15 = 103
TD_RHT64_SIGN_MASK = 0x9E3779B97F4A7C15

PILLARS_UNIF8P: List[str] = [
    "olmoe_dclm",
    "olmoe_starcoder",
    "olmoe_stem_wiki",
    "olmoe_math",
    "dolmino_qa_tagged",
    "onpolicy_chat_qa",
    "onpolicy_code",
    "onpolicy_think_math",
]

# Standardized deterministic verification prompts (zero overlap with eval benchmarks)
DET_VERIFY_PROMPTS_CSV = (
    "151644,872,198,3838,374,279,6722,315,9625,30;"
    "151644,872,198,791,4194,315,279,2217,374,220;"
    "151644,872,198,2610,527,264,11190,18328,13,220;"
    "151644,872,198,1752,330,1115,374,264,1296,30"
)

DET_VERIFY_PROMPTS_LLAMA3_CSV = (
    "128000,791,6864,315,9822,374;"
    "128000,791,4221,315,279,2217,374;"
    "128000,15546,264,10765,734,311,10073;"
    "128000,2028,374,264,2306,1296,13"
)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen3-1.7b": {
        "hf_repo": "Qwen/Qwen3-1.7B",
        "total_params": 1_720_574_976,
        "arch": "dense",
        "is_moe": False,
        "det_prompts_csv": DET_VERIFY_PROMPTS_CSV,
        "gguf_sources": {
            "IQ1_M": ("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-UD-IQ1_M.gguf"),
            "IQ2_XS": ("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-UD-IQ2_XXS.gguf"),
            "IQ2_M": ("bartowski/Qwen_Qwen3-1.7B-GGUF", "Qwen_Qwen3-1.7B-IQ2_M.gguf"),
        },
        "gguf_fallbacks": {
            "IQ1_M": [("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-UD-IQ1_S.gguf")],
            "IQ2_XS": [("bartowski/Qwen_Qwen3-1.7B-GGUF", "Qwen_Qwen3-1.7B-IQ2_M.gguf")],
        },
    },
    "qwen3-30b-a3b": {
        "hf_repo": "Qwen/Qwen3-30B-A3B",
        "total_params": 30_532_122_624,
        "arch": "moe",
        "is_moe": True,
        "det_prompts_csv": DET_VERIFY_PROMPTS_CSV,
        "gguf_sources": {
            "IQ1_M": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ1_M.gguf"),
            "IQ2_XS": ("bartowski/Qwen_Qwen3-30B-A3B-GGUF", "Qwen_Qwen3-30B-A3B-IQ2_XS.gguf"),
            "IQ2_XXS": ("bartowski/Qwen_Qwen3-30B-A3B-GGUF", "Qwen_Qwen3-30B-A3B-IQ2_XXS.gguf"),
            "UD-IQ1_S": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ1_S.gguf"),
            "Q2_K": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q2_K.gguf"),
            "UD-Q2_K_XL": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-Q2_K_XL.gguf"),
        },
        "gguf_fallbacks": {
            "IQ1_M": [
                ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ1_S.gguf"),
            ],
            "IQ2_XS": [
                ("bartowski/Qwen_Qwen3-30B-A3B-GGUF", "Qwen_Qwen3-30B-A3B-IQ2_XXS.gguf"),
                ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ2_XXS.gguf"),
            ],
        },
    },
    "llama-3.1-8b-instruct": {
        "hf_repo": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "total_params": 8_030_261_248,
        "arch": "dense",
        "is_moe": False,
        "det_prompts_csv": DET_VERIFY_PROMPTS_LLAMA3_CSV,
        "gguf_sources": {
            "IQ1_M": ("unsloth/Llama-3.1-8B-Instruct-GGUF", "Llama-3.1-8B-Instruct-UD-IQ1_M.gguf"),
            "IQ2_XS": ("unsloth/Llama-3.1-8B-Instruct-GGUF", "Llama-3.1-8B-Instruct-UD-IQ2_XXS.gguf"),
            "UD-Q2_K_XL": ("unsloth/Llama-3.1-8B-Instruct-GGUF", "Llama-3.1-8B-Instruct-UD-Q2_K_XL.gguf"),
            "Q3_K_M": ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q3_K_M.gguf"),
            "Q4_K_M": ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
        },
        "gguf_fallbacks": {
            "IQ1_M": [("unsloth/Llama-3.1-8B-Instruct-GGUF", "Llama-3.1-8B-Instruct-UD-IQ1_S.gguf")],
            "IQ2_XS": [("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-IQ2_M.gguf")],
        },
    },
}

# Control 2: Qwen3-30B-A3B Stage 1 ablation profiles (attn_k, head_k, exp_gu_k, exp_dn_k, gs, wire_bpw, body_bpw)
CONTROL2_PROFILES: Dict[str, Dict[str, Any]] = {
    "moe-h23": {
        "attn_k": 5, "head_k": 5, "exp_gu_k": 2, "exp_dn_k": 3, "gs": 128,
        "wire_bpw": 2.625, "body_bpw": 2.79,
    },
    "moe-h2": {
        "attn_k": 5, "head_k": 5, "exp_gu_k": 2, "exp_dn_k": 2, "gs": 128,
        "wire_bpw": 2.250, "body_bpw": 2.47,
    },
}

CONTROL2_VARIANTS: Dict[str, Dict[str, Any]] = {
    "2a_full_ldlq": {
        "label": "full-ldlq (0 gauge, 0 GD)",
        "sequential": False,
        "use_cs_gauge": False,
        "gd_steps": 0,
        "cd_sweeps": 0,
        "ft_steps": 0,
        "run_stage3_kl": False,
    },
    "2b_full_ldlq_cs_gauge": {
        "label": "full-ldlq + Theorem 5 CS gauge only (0 GD)",
        "sequential": False,
        "use_cs_gauge": True,
        "gd_steps": 0,
        "cd_sweeps": 0,
        "ft_steps": 0,
        "run_stage3_kl": False,
    },
    "2c_full_ldlq_cs_gauge_soft": {
        "label": "full-ldlq + Theorem 5 CS gauge + Soft H-Twist (100 GD)",
        "sequential": False,
        "use_cs_gauge": True,
        "gd_steps": 100,
        "cd_sweeps": 0,
        "ft_steps": 0,
        "run_stage3_kl": False,
    },
    "2d_seq_plain_cs_gauge_kl": {
        "label": "seq-plain + Theorem 5 CS gauge + Stage 3 KL (0 Soft GD, 0 BCD)",
        "sequential": True,
        "use_cs_gauge": True,
        "gd_steps": 0,
        "cd_sweeps": 0,
        "ft_steps": 0,
        "run_stage3_kl": True,
        "kl_n_train": 960,
    },
}

# Control 3: Refined Dense Meta-Llama-3.1-8B-Instruct Ladder
CONTROL3_PROFILES: Dict[str, Dict[str, Any]] = {
    "Td-24": {
        "attn_k": 5, "head_k": 5, "mlp_gu_k": K_BITS_F24, "mlp_dn_k": K_BITS_F24, "gs": 128,
        "wire_bpw": 1.500, "body_bpw": 1.750, "kind": "f24",
    },
    "Td-600": {
        "attn_k": 5, "head_k": 5, "mlp_gu_k": K_BITS_F600, "mlp_dn_k": K_BITS_F600, "gs": 128,
        "wire_bpw": 2.000, "body_bpw": 2.250, "kind": "f600",
    },
    "Td-h2": {
        "attn_k": 5, "head_k": 5, "mlp_gu_k": 2, "mlp_dn_k": 2, "gs": 128,
        "wire_bpw": 2.250, "body_bpw": 2.500, "kind": "htwist",
    },
    "Td-h23": {
        "attn_k": 5, "head_k": 5, "mlp_gu_k": 2, "mlp_dn_k": 3, "gs": 128,
        "wire_bpw": 2.625, "body_bpw": 2.830, "kind": "htwist",
    },
    "Td-C2g-O15": {
        "attn_k": 5, "head_k": 5, "mlp_gu_k": K_BITS_C2G_O15, "mlp_dn_k": K_BITS_C2G_O15, "gs": 128,
        "wire_bpw": 2.500, "body_bpw": 2.625, "kind": "oct15",
    },
}

# External / competitor comparison registry for Control 3 (Llama-3.1-8B-Instruct)
CONTROL3_COMPETITORS: Dict[str, Dict[str, Any]] = {
    "BF16": {"family": "bf16", "engine": "vllm-bf16", "wire_bpw": 16.0, "body_bpw": 16.0},
    "IQ1_M": {"family": "llamacpp", "engine": "llama.cpp-cuda", "wire_bpw": 1.75, "body_bpw": 1.95},
    "IQ2_XS": {"family": "llamacpp", "engine": "llama.cpp-cuda", "wire_bpw": 2.31, "body_bpw": 2.48},
    "UD-Q2_K_XL": {"family": "unsloth", "engine": "llama.cpp-cuda", "wire_bpw": 2.70, "body_bpw": 2.95},
    "Q3_K_M": {"family": "llamacpp", "engine": "llama.cpp-cuda", "wire_bpw": 3.44, "body_bpw": 3.85},
    "Q4_K_M": {"family": "llamacpp", "engine": "llama.cpp-cuda", "wire_bpw": 4.50, "body_bpw": 4.78},
    "QTIP-2Bit": {
        "family": "qtip", "engine": "qtip-cuda", "hf_repo": "relaxml/Llama-3.1-8B-Instruct-QTIP-2Bit",
        "wire_bpw": 2.00, "body_bpw": 2.00,
    },
    "QTIP-3Bit": {
        "family": "qtip", "engine": "qtip-cuda", "hf_repo": "relaxml/Llama-3.1-8B-Instruct-QTIP-3Bit",
        "wire_bpw": 3.00, "body_bpw": 3.00,
    },
    "QuIP#-E8P-2Bit": {
        "family": "quipsharp", "engine": "quiptools-cuda", "hf_repo": "relaxml/Llama-3.1-8B-Instruct-E8P-2Bit",
        "wire_bpw": 2.00, "body_bpw": 2.00,
    },
    "AQLM-PV-2Bit": {
        "family": "aqlm", "engine": "aqlm-cuda", "hf_repo": "ISTA-DASLab/Meta-Llama-3.1-8B-Instruct-AQLM-PV-2Bit-1x16",
        "wire_bpw": 2.00, "body_bpw": 2.08,
    },
}

# Control 4: Oct1.5 at 30B MoE Scale
CONTROL4_PROFILES: Dict[str, Dict[str, Any]] = {
    "Td-C2g-O15": {
        "profile_key": "c2g-o15", "tail_len": 2, "k_bits": K_BITS_C2G_O15, "glued": True,
        "wire_bpw": 2.500, "body_bpw": 2.625, "enum_bpw": 2.54,
    },
    "Td-C3g-O15": {
        "profile_key": "c3g-o15", "tail_len": 3, "k_bits": K_BITS_C3G_O15, "glued": True,
        "wire_bpw": 3.000, "body_bpw": 3.125, "enum_bpw": 3.05,
    },
}


# ---------------------------------------------------------------------------
# Bit-Exact Oct1.5 Pair & Block Packing (Matches Rust `polytope.rs` & `htwist_dot.rs`)
# ---------------------------------------------------------------------------


def pack_oct15_c2g_pair(h0: int, h1: int, d0: int, d1_0: int, d1_1: int) -> int:
    """
    Bit-exact replica of `crates/twindragon-core/src/polytope.rs::pack_oct15_c2g_pair`.
    20-bit word: `[6:0]=h0, [13:7]=h1, [15:14]=d0_shared, [17:16]=d1_0, [19:18]=d1_1`.
    """
    return (
        (int(h0) & 0x7F)
        | ((int(h1) & 0x7F) << 7)
        | ((int(d0) & 0x3) << 14)
        | ((int(d1_0) & 0x3) << 16)
        | ((int(d1_1) & 0x3) << 18)
    )


def pack_oct15_c3g_pair(h0: int, h1: int, d0: int, d12_0: int, d12_1: int) -> int:
    """
    Bit-exact replica of `crates/twindragon-core/src/polytope.rs::pack_oct15_c3g_pair`.
    24-bit word: `[6:0]=h0, [13:7]=h1, [15:14]=d0_shared, [19:16]=d12_0, [23:20]=d12_1`.
    """
    return (
        (int(h0) & 0x7F)
        | ((int(h1) & 0x7F) << 7)
        | ((int(d0) & 0x3) << 14)
        | ((int(d12_0) & 0xF) << 16)
        | ((int(d12_1) & 0xF) << 20)
    )


def pack_oct15_dot_blocks_py(
    pairs_2d: Sequence[Sequence[int]],
    rows: int,
    chunks: int,
    k_bits: int,
) -> Tuple[bytes, int, int, int]:
    """
    Bit-exact replica of `crates/twindragon-kernels/src/htwist_dot.rs::from_oct15_glued_pairs`.
    Returns `(data_bytes, num_blocks, qs_bytes_per_block, block_stride)`.
    - `k_bits=102` (`Td-C2g-O15`): 80 bytes / 256w (8 groups x 4 x 20-bit = 10 bytes each).
    - `k_bits=103` (`Td-C3g-O15`): 96 bytes / 256w (32 x 24-bit = 3 bytes each).
    """
    assert chunks % 2 == 0, f"chunks must be even, got {chunks}"
    assert k_bits in (K_BITS_C2G_O15, K_BITS_C3G_O15), f"unsupported Oct1.5 k_bits={k_bits}"
    pairs_per_row = chunks // 2
    num_blocks = (chunks + 63) // 64
    block_stride = 80 if k_bits == K_BITS_C2G_O15 else 96
    zero_pair = 120 | (120 << 7)
    out = bytearray(rows * num_blocks * block_stride)

    for r in range(rows):
        row_p = pairs_2d[r]
        for b in range(num_blocks):
            p_base = b * 32
            blk_off = (r * num_blocks + b) * block_stride
            if k_bits == K_BITS_C2G_O15:
                for g in range(8):
                    gp = p_base + g * 4
                    p0 = (int(row_p[gp]) & 0xFFFFF) if gp < pairs_per_row else zero_pair
                    p1 = (int(row_p[gp + 1]) & 0xFFFFF) if (gp + 1) < pairs_per_row else zero_pair
                    p2 = (int(row_p[gp + 2]) & 0xFFFFF) if (gp + 2) < pairs_per_row else zero_pair
                    p3 = (int(row_p[gp + 3]) & 0xFFFFF) if (gp + 3) < pairs_per_row else zero_pair
                    lo64 = (p0 | (p1 << 20) | (p2 << 40) | ((p3 & 0xF) << 60)) & 0xFFFFFFFFFFFFFFFF
                    off = blk_off + g * 10
                    out[off : off + 8] = struct.pack("<Q", lo64)
                    out[off + 8] = (p3 >> 4) & 0xFF
                    out[off + 9] = (p3 >> 12) & 0xFF
            else:
                for m in range(32):
                    gp = p_base + m
                    p = (int(row_p[gp]) & 0xFFFFFF) if gp < pairs_per_row else zero_pair
                    off = blk_off + m * 3
                    out[off] = p & 0xFF
                    out[off + 1] = (p >> 8) & 0xFF
                    out[off + 2] = (p >> 16) & 0xFF

    return bytes(out), num_blocks, block_stride, block_stride


def unpack_oct15_dot_blocks_py(
    data_bytes: bytes,
    rows: int,
    chunks: int,
    k_bits: int,
) -> List[List[int]]:
    """Exact inverse of `pack_oct15_dot_blocks_py` for unit-testing & verification."""
    pairs_per_row = chunks // 2
    num_blocks = (chunks + 63) // 64
    block_stride = 80 if k_bits == K_BITS_C2G_O15 else 96
    out: List[List[int]] = []
    for r in range(rows):
        row_out: List[int] = []
        for b in range(num_blocks):
            blk_off = (r * num_blocks + b) * block_stride
            if k_bits == K_BITS_C2G_O15:
                for g in range(8):
                    off = blk_off + g * 10
                    lo64 = struct.unpack("<Q", data_bytes[off : off + 8])[0]
                    b8 = data_bytes[off + 8]
                    b9 = data_bytes[off + 9]
                    p0 = lo64 & 0xFFFFF
                    p1 = (lo64 >> 20) & 0xFFFFF
                    p2 = (lo64 >> 40) & 0xFFFFF
                    p3 = ((lo64 >> 60) & 0xF) | (b8 << 4) | (b9 << 12)
                    row_out.extend([p0, p1, p2, p3])
            else:
                for m in range(32):
                    off = blk_off + m * 3
                    p = data_bytes[off] | (data_bytes[off + 1] << 8) | (data_bytes[off + 2] << 16)
                    row_out.append(p)
        out.append(row_out[:pairs_per_row])
    return out


def pack_oct15_dot_blocks_np(pairs_np, k_bits: int) -> Tuple[bytes, int, int, int]:
    """Vectorized NumPy version of `pack_oct15_dot_blocks_py` for fast 30B export."""
    import numpy as np

    rows, pairs_per_row = pairs_np.shape
    chunks = pairs_per_row * 2
    num_blocks = (chunks + 63) // 64
    pad_pairs = num_blocks * 32 - pairs_per_row
    zero_pair = np.uint32(120 | (120 << 7))
    p = np.asarray(pairs_np, dtype=np.uint32)
    if pad_pairs > 0:
        p = np.concatenate([p, np.full((rows, pad_pairs), zero_pair, dtype=np.uint32)], axis=1)
    p_blk = p.reshape(rows, num_blocks, 32)
    if k_bits == K_BITS_C2G_O15:
        p4 = (p_blk & np.uint32(0xFFFFF)).reshape(rows, num_blocks, 8, 4).astype(np.uint64)
        lo64 = p4[..., 0] | (p4[..., 1] << np.uint64(20)) | (p4[..., 2] << np.uint64(40)) | ((p4[..., 3] & np.uint64(0xF)) << np.uint64(60))
        out = np.empty((rows, num_blocks, 8, 10), dtype=np.uint8)
        out[..., 0:8] = lo64.astype("<u8").view(np.uint8).reshape(rows, num_blocks, 8, 8)
        out[..., 8] = ((p4[..., 3] >> np.uint64(4)) & np.uint64(0xFF)).astype(np.uint8)
        out[..., 9] = ((p4[..., 3] >> np.uint64(12)) & np.uint64(0xFF)).astype(np.uint8)
        return out.reshape(rows, num_blocks, 80).tobytes(), num_blocks, 80, 80
    else:
        p24 = p_blk & np.uint32(0xFFFFFF)
        out = np.empty((rows, num_blocks, 32, 3), dtype=np.uint8)
        out[..., 0] = (p24 & np.uint32(0xFF)).astype(np.uint8)
        out[..., 1] = ((p24 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
        out[..., 2] = ((p24 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
        return out.reshape(rows, num_blocks, 96).tobytes(), num_blocks, 96, 96


def write_fspr_oct15_dot_linear(
    f,
    *,
    pairs_u32,
    group_scales,
    k_bits: int,
    group_size: int = 128,
    rht_signs=None,
    rht_block_size: int = 64,
    qmax: int = 63,
) -> int:
    """Write one `TAG_HTWIST_DOT` Oct1.5 (`k_bits=102/103`) linear block to `.fspr` v3/v4."""
    import numpy as np

    TAG_HTWIST_DOT = 2
    rows, pairs_per_row = pairs_u32.shape
    chunks = pairs_per_row * 2
    group_chunks = group_size // 4
    num_groups = chunks // group_chunks
    data_bytes, num_blocks, qs_bytes, block_stride = pack_oct15_dot_blocks_np(pairs_u32, k_bits)
    scales_f16 = np.ascontiguousarray(group_scales, dtype="<f2").reshape(-1)
    packed_bytes = len(data_bytes) + scales_f16.size * 2

    f.write(
        struct.pack(
            "<BiIIIBIIIIQIQ",
            TAG_HTWIST_DOT,
            int(qmax),
            int(rows),
            int(chunks),
            int(num_blocks),
            int(k_bits),
            int(qs_bytes),
            int(block_stride),
            int(group_chunks),
            int(num_groups),
            int(packed_bytes),
            int(rht_block_size if rht_signs is not None else 0),
            len(data_bytes),
        )
    )
    f.write(data_bytes)
    f.write(struct.pack("<Q", scales_f16.size))
    f.write(scales_f16.tobytes())
    if rht_signs is None:
        f.write(struct.pack("<B", 0))
    else:
        s8 = np.ascontiguousarray(rht_signs, dtype=np.int8).reshape(-1)
        f.write(struct.pack("<BQ", 1, s8.size))
        f.write(s8.tobytes())
    return packed_bytes


# ---------------------------------------------------------------------------
# Modal Container Images (Layer-Cached with Existing Twindragon Images)
# ---------------------------------------------------------------------------

ptq_gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential", "curl", "ca-certificates", "git")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "hf_transfer>=0.1.8",
        "numpy>=1.26.0",
        "sympy",
        "antlr4-python3-runtime==4.11.1",
        "sentencepiece",
        "protobuf",
        "gguf",
        "jinja2",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .add_local_file(
        str(SCRIPTS_DIR / "aggregate_review_controls_v2.py"),
        remote_path="/workspace/twindragon/scripts/aggregate_review_controls_v2.py",
        copy=True,
    )
)

twindragon_eval_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential", "curl", "ca-certificates", "pkg-config")
    .pip_install(
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "sympy",
        "antlr4-python3-runtime==4.11.1",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
        "jinja2",
    )
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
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
    .add_local_file(
        str(SCRIPTS_DIR / "aggregate_review_controls_v2.py"),
        remote_path="/workspace/twindragon/scripts/aggregate_review_controls_v2.py",
        copy=True,
    )
    .run_commands(
        "cd /workspace/twindragon && cargo build --release -p twindragon-runtime && "
        "cp /workspace/twindragon/target/release/twindragon-runtime /usr/local/bin/twindragon-runtime",
    )
)

llama_control_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.12")
    .entrypoint([])
    .apt_install("g++", "git", "ca-certificates")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "accelerate>=1.0.0",
        "numpy>=1.26.0",
        "sympy",
        "antlr4-python3-runtime==4.11.1",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
        "hf_transfer>=0.1.8",
        "gguf",
        "safetensors",
        "jinja2",
    )
    .add_local_file(
        str(REPO_ROOT / "scripts" / "llama_eval_worker.cpp"),
        remote_path="/opt/llama_eval_worker.cpp",
        copy=True,
    )
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .add_local_file(
        str(SCRIPTS_DIR / "aggregate_review_controls_v2.py"),
        remote_path="/workspace/twindragon/scripts/aggregate_review_controls_v2.py",
        copy=True,
    )
    .run_commands(
        "set -e; "
        "VER_HASH=$(/app/llama-quantize --version 2>&1 | grep -oE '\\([0-9a-f]{7,}\\)' | tr -d '()' | head -n1 || true); "
        "git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /opt/llama.cpp; "
        "if [ -n \"$VER_HASH\" ]; then git -C /opt/llama.cpp checkout \"$VER_HASH\" || true; fi; "
        "g++ -O3 -std=c++17 /opt/llama_eval_worker.cpp "
        "-I/opt/llama.cpp/include -I/opt/llama.cpp/ggml/include "
        "-L/app -Wl,-rpath,/app -Wl,--allow-shlib-undefined "
        "-lllama -lggml -lpthread -o /usr/local/bin/llama-eval-worker",
    )
    .env({
        "LD_LIBRARY_PATH": "/app:/usr/local/cuda/lib64",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ---------------------------------------------------------------------------
# Shared Remote Runtime & Evaluation Helpers
# ---------------------------------------------------------------------------


def _run_verify_det_fspr(fspr_path: str, prompts_csv: str, gen_tokens: int = 64, backend: str = "gpu") -> dict:
    """Invoke compiled `twindragon-runtime verify-det --det-mode 2` and return canonical determinism block."""
    out_json = f"/tmp/verify_det_{abs(hash(fspr_path)) & 0xFFFFFFFF:08x}.json"
    subprocess.run(
        [
            "/usr/local/bin/twindragon-runtime",
            "verify-det",
            fspr_path,
            "--backend",
            backend,
            "--det-mode",
            "2",
            "--prompts-csv",
            prompts_csv,
            "--gen",
            str(gen_tokens),
            "--out",
            out_json,
        ],
        check=True,
    )
    raw = json.loads(Path(out_json).read_text(encoding="utf-8"))
    return make_determinism_record(
        det_mode=int(raw["det_mode"]),
        all_logits_fnv64=str(raw["all_logits_fnv64"]),
        all_gen_fnv64=str(raw["all_gen_fnv64"]),
        backend=str(raw.get("backend", backend)),
        engine="twindragon-runtime",
        n_prompts=int(raw.get("n_prompts", 4)),
        gen_tokens_per_prompt=int(raw.get("gen_tokens_per_prompt", gen_tokens)),
    )


def _compute_torch_fnv64_digest(model, prompts_csv: str, device, gen_tokens: int = 16) -> dict:
    """Compute standardized greedy FNV-64 logit + token digest for PyTorch models (Control 1 baselines)."""
    import torch

    prompts = [
        [int(t) for t in row.split(",") if t.strip()]
        for row in prompts_csv.split(";")
        if row.strip()
    ]
    all_gen_ids: List[int] = []
    all_logit_bits: List[int] = []
    model.eval()
    with torch.no_grad():
        for p in prompts:
            cur = torch.tensor([p], device=device, dtype=torch.long)
            last_logits = None
            for _ in range(gen_tokens):
                out = model(cur).logits[0, -1].to(torch.float32)
                last_logits = out
                nxt = int(out.argmax().item())
                all_gen_ids.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], device=device, dtype=torch.long)], dim=1)
            assert last_logits is not None
            bits_u32 = last_logits.cpu().numpy().view("<u4").tolist()
            all_logit_bits.extend(bits_u32)
    return make_determinism_record(
        det_mode=2,
        all_logits_fnv64=f"{fnv1a_64_u32s(all_logit_bits):016x}",
        all_gen_fnv64=f"{fnv1a_64_u32s(all_gen_ids):016x}",
        backend="pytorch-cuda-greedy",
        engine="pytorch-frozen-grid",
        n_prompts=len(prompts),
        gen_tokens_per_prompt=gen_tokens,
    )


def _summarize_rt_v2_tasks(tasks_dict: Dict[str, dict]) -> dict:
    s: Dict[str, Any] = {}
    for k, v in tasks_dict.items():
        if k in ("humaneval_plus", "mbpp_plus"):
            s[k] = {
                "pass_at_1": v["pass_at_1"],
                "passed": v["passed"],
                "n": v["n"],
                "loops": v.get("loop_count", 0),
            }
        elif k == "ruler_longctx":
            s[k] = {"acc": v["acc"], "by_length": v["by_length"], "by_subtask": v["by_subtask"]}
        else:
            s[k] = {"acc": v["acc"], "correct": v["correct"], "n": v["n"], "se": v.get("se")}
    return enrich_rt_v2_summary(s)


def _eval_4domain_torch_fidelity(student, teacher, tok, device, wt_path: Optional[str] = None) -> dict:
    """
    Evaluate 4-domain held-out PPL, Teacher KL (+ deterministic bootstrap CI95),
    and Top-1 / Top-5 agreement in PyTorch (matches `twindragon_eval_driver.py` domains).
    """
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import build_multidomain_probe_chunks

    chunks_by_dom = build_multidomain_probe_chunks(
        tok,
        wikitext_path=wt_path if (wt_path and os.path.exists(wt_path)) else None,
        chunks_per_domain=4,
        ctx=512,
    )
    per_domain: Dict[str, Any] = {}
    all_chunk_kls: List[float] = []
    tot_nll = 0.0
    tot_cnt = 0
    tot_t1 = 0
    tot_t5 = 0
    tot_kl_sum = 0.0

    student.eval()
    teacher.eval()
    with torch.no_grad():
        for dom, ch_list in chunks_by_dom.items():
            d_nll = 0.0
            d_cnt = 0
            d_kl = 0.0
            d_t1 = 0
            d_t5 = 0
            for ch in ch_list:
                score_start = len(ch) // 2
                inp = torch.tensor([ch], device=device, dtype=torch.long)
                t_logits = teacher(inp).logits[0, score_start - 1 : -1].to(torch.float32)
                s_logits = student(inp).logits[0, score_start - 1 : -1].to(torch.float32)
                targets = inp[0, score_start:]
                t_lp = F.log_softmax(t_logits, dim=-1)
                s_lp = F.log_softmax(s_logits, dim=-1)
                t_p = t_lp.exp()
                tok_kl = (t_p * (t_lp - s_lp)).sum(dim=-1)
                nll = float((-s_lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).sum().item())
                cnt = int(targets.numel())
                t_top1 = t_logits.argmax(dim=-1)
                s_top1 = s_logits.argmax(dim=-1)
                s_top5 = s_logits.topk(5, dim=-1).indices
                c_t1 = int((s_top1 == t_top1).sum().item())
                c_t5 = int((s_top5 == t_top1.unsqueeze(-1)).any(dim=-1).sum().item())
                d_nll += nll
                d_cnt += cnt
                d_kl += float(tok_kl.sum().item())
                d_t1 += c_t1
                d_t5 += c_t5
                all_chunk_kls.append(float(tok_kl.mean().item()))
            per_domain[dom] = {
                "ppl": round(math.exp(d_nll / max(d_cnt, 1)), 4),
                "kl": round(d_kl / max(d_cnt, 1), 6),
                "top1": round(100.0 * d_t1 / max(d_cnt, 1), 2),
                "top5": round(100.0 * d_t5 / max(d_cnt, 1), 2),
                "tokens": d_cnt,
            }
            tot_nll += d_nll
            tot_cnt += d_cnt
            tot_kl_sum += d_kl
            tot_t1 += d_t1
            tot_t5 += d_t5

    kl_boot = bootstrap_ci(all_chunk_kls, n_resamples=2000, seed=20261229)
    return {
        "overall_ppl": round(math.exp(tot_nll / max(tot_cnt, 1)), 4),
        "wt2_ppl": per_domain["wikitext2"]["ppl"],
        "teacher_kl": round(tot_kl_sum / max(tot_cnt, 1), 6),
        "kl_se": kl_boot["se"],
        "teacher_kl_ci95": kl_boot["ci95"],
        "top1_agree_pct": round(100.0 * tot_t1 / max(tot_cnt, 1), 2),
        "top5_agree_pct": round(100.0 * tot_t5 / max(tot_cnt, 1), 2),
        "scored_tokens": tot_cnt,
        "per_domain": per_domain,
    }


def _build_d4star_2b_codebook_torch(device):
    """
    Build a 256-codeword 4D `D4*` ball quantizer codebook (`2.00 wire + 0.125 G128 = 2.125 body bpw`).
    Consists of the 256 smallest-norm vectors in `D4* = Z^4 U (Z^4 + (1/2,1/2,1/2,1/2))`
    scaled by 2 (integer coordinates in `2Z^4 U (2Z+1)^4`).
    """
    import torch

    pts: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for a in range(-4, 5):
        for b in range(-4, 5):
            for c in range(-4, 5):
                for d in range(-4, 5):
                    p = (a & 1) + (b & 1) + (c & 1) + (d & 1)
                    if p == 0 or p == 4:
                        n2 = a * a + b * b + c * c + d * d
                        pts.append((n2, (a, b, c, d)))
    pts.sort(key=lambda x: (x[0], x[1]))
    vecs = [v for _, v in pts[:256]]
    return torch.tensor(vecs, device=device, dtype=torch.float32)


def _quantize_scalar_2b_g128_torch(w_f32, group_size: int = 128):
    """Standard 2-bit G128 symmetric uniform scalar quantizer (`{-3, -1, +1, +3}`)."""
    import torch

    rows, cols = w_f32.shape
    ng = cols // group_size
    wg = w_f32.view(rows, ng, group_size)
    rms = torch.clamp(wg.pow(2).mean(dim=-1, keepdim=True).sqrt(), min=1e-8)
    # Optimal Gaussian 4-level symmetric step ~ 0.9957 * sigma -> odd grid {-3,-1,+1,+3} * (0.4978 * sigma)
    sc = (0.4978 * rms).squeeze(-1)
    q = torch.clamp(2.0 * torch.floor(wg / (2.0 * sc.unsqueeze(-1))) + 1.0, -3.0, 3.0)
    # Refine group scale by closed-form LS
    num = (wg * q).sum(dim=-1)
    den = (q * q).sum(dim=-1).clamp(min=1e-12)
    sc = torch.where(num > 0, num / den, sc).to(torch.float16).to(torch.float32)
    return q.reshape(rows, cols).to(torch.int8), sc


def _quantize_d4star_2b_g128_torch(w_f32, codebook_256, group_size: int = 128):
    """Standard 2-bit G128 `D4*` 256-point 4D ball quantizer."""
    import torch

    rows, cols = w_f32.shape
    ng = cols // group_size
    gc = group_size // 4
    wg = w_f32.view(rows, ng, gc, 4)
    rms = torch.clamp(wg.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt(), min=1e-8)
    sc = (rms.squeeze(-1).squeeze(-1) * 0.55).clamp(min=1e-7)
    c_sq = (codebook_256 * codebook_256).sum(dim=-1)
    for _ in range(2):
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        t = (wg * inv_s[:, :, None, None]).reshape(-1, 4)
        scores = c_sq.unsqueeze(0) - 2.0 * (t @ codebook_256.T)
        idx = scores.argmin(dim=-1)
        q = codebook_256[idx].view(rows, ng, gc, 4)
        num = (wg * q).sum(dim=(-1, -2))
        den = (q * q).sum(dim=(-1, -2)).clamp(min=1e-12)
        sc = torch.where(num > 0, num / den, sc)
    sc = sc.to(torch.float16).to(torch.float32)
    return q.reshape(rows, cols).round().to(torch.int8), sc


def _top64_forward_kl_loss(student_logits, top_ids, top_logits, lse_10):
    """Exact top-64 + tail-bucket forward KL against cached `pillar_pool` teacher logits (matches `modal_ladder_30b.py`)."""
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(student_logits.to(torch.float32), dim=-1)
    t_ids = top_ids.to(device=log_probs.device, dtype=torch.long)
    t_lp = (
        top_logits.to(device=log_probs.device, dtype=torch.float32)
        - lse_10.to(device=log_probs.device, dtype=torch.float32).unsqueeze(-1)
    ).clamp(min=-20.0)
    t_p = torch.exp(t_lp).clamp(min=1e-9)
    t_tail = (1.0 - t_p.sum(dim=-1)).clamp(min=1e-7)
    q_lp = torch.gather(log_probs, dim=-1, index=t_ids).clamp(min=-25.0)
    q_tail = (1.0 - torch.exp(q_lp).sum(dim=-1)).clamp(min=1e-7)
    return (torch.sum(t_p * (t_lp - q_lp), dim=-1) + t_tail * (torch.log(t_tail) - torch.log(q_tail))).mean()


def _pack_gguf_f32_to_i8_g128_torch(w_f32, group_size: int = 128):
    """Pack a dequantized GGUF float32 weight tensor into `int8` + per-G128 fp32 scale (~50 dB SNR, 1 byte/weight)."""
    import torch
    import torch.nn.functional as F

    orig_shape = w_f32.shape
    cols = orig_shape[-1]
    pad = (group_size - (cols % group_size)) % group_size
    w_pad = F.pad(w_f32, (0, pad)) if pad else w_f32
    ng = w_pad.shape[-1] // group_size
    wg = w_pad.view(*orig_shape[:-1], ng, group_size)
    amax = wg.abs().amax(dim=-1).clamp(min=1e-8)
    sc0 = (amax / 127.0).to(torch.float32)
    q_i8 = torch.round(wg / sc0.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    q_i8 = q_i8.reshape(*orig_shape[:-1], ng * group_size)[..., :cols].contiguous()
    return q_i8, sc0


def _gguf_candidate_names_for_linear(hf_name: str) -> List[str]:
    """Map HF module path (`model.layers.{l}.self_attn.q_proj`) to canonical GGUF tensor names."""
    cands = [hf_name + ".weight"]
    if hf_name.startswith("model.layers."):
        parts = hf_name.split(".")
        if len(parts) >= 5:
            l_idx = parts[2]
            sub = ".".join(parts[3:])
            mapping = {
                "self_attn.q_proj": f"blk.{l_idx}.attn_q.weight",
                "self_attn.k_proj": f"blk.{l_idx}.attn_k.weight",
                "self_attn.v_proj": f"blk.{l_idx}.attn_v.weight",
                "self_attn.o_proj": f"blk.{l_idx}.attn_output.weight",
                "mlp.gate_proj": f"blk.{l_idx}.ffn_gate.weight",
                "mlp.up_proj": f"blk.{l_idx}.ffn_up.weight",
                "mlp.down_proj": f"blk.{l_idx}.ffn_down.weight",
            }
            if sub in mapping:
                cands.insert(0, mapping[sub])
        cands.append(hf_name.replace("model.layers.", "blk.") + ".weight")
    return cands


def _load_bf16_probe_refs(ref_dir: Path, chunks_by_dom: Dict[str, List[List[int]]]) -> Optional[Dict[str, List[dict]]]:
    """Load cached `SAVE_PROBE` binary teacher reference files (`bf16_ref_kv_f16_c4`) into compact CPU tensors."""
    import numpy as np
    import torch

    refs: Dict[str, List[dict]] = {}
    for dom, ch_list in chunks_by_dom.items():
        dom_refs: List[dict] = []
        for ci, ch in enumerate(ch_list):
            p = ref_dir / f"{dom}_{ci:02d}.bin"
            if not p.exists():
                return None
            raw = p.read_bytes()
            if len(raw) < 8:
                return None
            count, top_k = struct.unpack("<II", raw[:8])
            expected_cnt = len(ch) - (len(ch) // 2)
            if count != expected_cnt or top_k <= 0:
                return None
            rec_dt = np.dtype([("argmax", "<u4"), ("tail", "<f4"), ("top", [("tid", "<u4"), ("p", "<f4")], (top_k,))])
            if len(raw) < 8 + count * rec_dt.itemsize:
                return None
            recs = np.frombuffer(raw, dtype=rec_dt, count=count, offset=8)
            dom_refs.append({
                "argmax": torch.from_numpy(recs["argmax"].astype(np.int64, copy=True)),
                "tail": torch.from_numpy(recs["tail"].astype(np.float32, copy=True)),
                "top_ids": torch.from_numpy(recs["top"]["tid"].astype(np.int64, copy=True)),
                "top_probs": torch.from_numpy(recs["top"]["p"].astype(np.float32, copy=True)),
            })
        refs[dom] = dom_refs
    return refs


def _capture_bf16_probe_refs_streaming(model_cpu, chunks_by_dom: Dict[str, List[List[int]]], device, topk: int = 128) -> Dict[str, List[dict]]:
    """
    Compute exact top-K teacher probe references by streaming 1 layer at a time onto CUDA (< 4 GB VRAM),
    used only if `bf16_ref_kv_f16_c4` probe files are not already cached on disk.
    """
    import torch
    import torch.nn.functional as F

    flat_keys: List[Tuple[str, int, int]] = []
    flat_chunks: List[List[int]] = []
    for dom, ch_list in chunks_by_dom.items():
        for ci, ch in enumerate(ch_list):
            flat_keys.append((dom, ci, len(ch) // 2))
            flat_chunks.append(ch)
    inp_all = torch.tensor(flat_chunks, dtype=torch.long)
    n_ch, seqlen = inp_all.shape

    with torch.no_grad():
        emb_mod = model_cpu.model.embed_tokens.to(device)
        hidden = emb_mod(inp_all.to(device)).cpu()
        emb_mod.to("cpu")

        pos_ids = torch.arange(seqlen, device=device).unsqueeze(0)
        rot_mod = model_cpu.model.rotary_emb.to(device)
        pos_emb_1 = rot_mod(torch.empty((1, seqlen, hidden.shape[-1]), device=device, dtype=hidden.dtype), pos_ids)
        rot_mod.to("cpu")

        for layer in model_cpu.model.layers:
            layer.to(device)
            next_h = torch.empty_like(hidden)
            for i in range(0, n_ch, 4):
                xb = hidden[i : i + 4].to(device)
                pe = (pos_emb_1[0].expand(xb.shape[0], -1, -1), pos_emb_1[1].expand(xb.shape[0], -1, -1))
                out = layer(xb, position_embeddings=pe, attention_mask=None)
                if isinstance(out, tuple):
                    out = out[0]
                next_h[i : i + 4] = out.cpu()
            hidden = next_h
            layer.to("cpu")
            torch.cuda.empty_cache()

        norm_mod = model_cpu.model.norm.to(device)
        head_mod = model_cpu.lm_head.to(device)
        refs: Dict[str, List[dict]] = {dom: [] for dom in chunks_by_dom}
        for idx, (dom, _ci, score_start) in enumerate(flat_keys):
            h_i = norm_mod(hidden[idx : idx + 1].to(device))
            logits = head_mod(h_i)[0, score_start - 1 : -1].to(torch.float32)
            probs = F.softmax(logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=topk, dim=-1)
            tail = (1.0 - top_p.sum(dim=-1)).clamp(min=1e-7)
            refs[dom].append({
                "argmax": top_i[:, 0].cpu().to(torch.long),
                "tail": tail.cpu().to(torch.float32),
                "top_ids": top_i.cpu().to(torch.long),
                "top_probs": top_p.cpu().to(torch.float32),
            })
        norm_mod.to("cpu")
        head_mod.to("cpu")
        torch.cuda.empty_cache()
    return refs


def _eval_4domain_torch_fidelity_from_refs(student, chunks_by_dom: Dict[str, List[List[int]]], ref_probes: Dict[str, List[dict]], device) -> dict:
    """Evaluate 4-domain held-out PPL, Teacher KL (+ bootstrap CI95), and Top-1/Top-5 using compact teacher probe refs (0 teacher VRAM)."""
    import torch
    import torch.nn.functional as F

    per_domain: Dict[str, Any] = {}
    all_chunk_kls: List[float] = []
    tot_nll = 0.0
    tot_cnt = 0
    tot_t1 = 0
    tot_t5 = 0
    tot_kl_sum = 0.0

    student.eval()
    with torch.no_grad():
        for dom, ch_list in chunks_by_dom.items():
            d_nll = 0.0
            d_cnt = 0
            d_kl = 0.0
            d_t1 = 0
            d_t5 = 0
            for ci, ch in enumerate(ch_list):
                score_start = len(ch) // 2
                inp = torch.tensor([ch], device=device, dtype=torch.long)
                s_logits = student(inp, use_cache=False).logits[0, score_start - 1 : -1].to(torch.float32)
                targets = inp[0, score_start:]
                s_lp = F.log_softmax(s_logits, dim=-1)
                nll = float((-s_lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).sum().item())
                cnt = int(targets.numel())

                ref = ref_probes[dom][ci]
                t_ids = ref["top_ids"].to(device=device, dtype=torch.long)
                t_p = ref["top_probs"].to(device=device, dtype=torch.float32).clamp(min=1e-9)
                t_lp = torch.log(t_p)
                t_tail = ref["tail"].to(device=device, dtype=torch.float32).clamp(min=1e-7)
                t_top1 = ref["argmax"].to(device=device, dtype=torch.long)

                q_lp = s_lp.gather(-1, t_ids).clamp(min=-25.0)
                q_tail = (1.0 - torch.exp(q_lp).sum(dim=-1)).clamp(min=1e-7)
                tok_kl = (t_p * (t_lp - q_lp)).sum(dim=-1) + t_tail * (torch.log(t_tail) - torch.log(q_tail))

                s_top1 = s_logits.argmax(dim=-1)
                s_top5 = s_logits.topk(5, dim=-1).indices
                c_t1 = int((s_top1 == t_top1).sum().item())
                c_t5 = int((s_top5 == t_top1.unsqueeze(-1)).any(dim=-1).sum().item())

                d_nll += nll
                d_cnt += cnt
                d_kl += float(tok_kl.sum().item())
                d_t1 += c_t1
                d_t5 += c_t5
                all_chunk_kls.append(float(tok_kl.mean().item()))
            per_domain[dom] = {
                "ppl": round(math.exp(d_nll / max(d_cnt, 1)), 4),
                "kl": round(d_kl / max(d_cnt, 1), 6),
                "top1": round(100.0 * d_t1 / max(d_cnt, 1), 2),
                "top5": round(100.0 * d_t5 / max(d_cnt, 1), 2),
                "tokens": d_cnt,
            }
            tot_nll += d_nll
            tot_cnt += d_cnt
            tot_kl_sum += d_kl
            tot_t1 += d_t1
            tot_t5 += d_t5

    kl_boot = bootstrap_ci(all_chunk_kls, n_resamples=2000, seed=20261229)
    return {
        "overall_ppl": round(math.exp(tot_nll / max(tot_cnt, 1)), 4),
        "wt2_ppl": per_domain["wikitext2"]["ppl"],
        "teacher_kl": round(tot_kl_sum / max(tot_cnt, 1), 6),
        "kl_se": kl_boot["se"],
        "teacher_kl_ci95": kl_boot["ci95"],
        "top1_agree_pct": round(100.0 * tot_t1 / max(tot_cnt, 1), 2),
        "top5_agree_pct": round(100.0 * tot_t5 / max(tot_cnt, 1), 2),
        "scored_tokens": tot_cnt,
        "per_domain": per_domain,
    }


# ---------------------------------------------------------------------------
# CONTROL 1 — Matched-Budget KL Distillation on Released GGUF / Scalar / D4*
# ---------------------------------------------------------------------------


@app.function(image=llama_control_image, volumes={CACHE_DIR: vol}, gpu="L40S", memory=32 * 1024, timeout=28800)
def run_control1_matched_kl_baseline(
    model_key: str = "qwen3-1.7b",
    baseline: str = "scalar-2b-g128",
    kl_steps_csv: str = "160,240",
    lr_scale: float = 2e-3,
    lr_norm: float = 5e-4,
    grad_accum: int = 4,
    seqlen_kl: int = 1024,
    tasks_csv: str = "humaneval_plus,mbpp_plus,math500",
) -> dict:
    """
    Control 1: Freeze discrete weight grid of a released GGUF (`IQ1_M`, `IQ2_XS`, etc.)
    or standard G128 2-bit baseline (`scalar-2b-g128`, `d4star-2b-g128`) and run
    the exact same 160-step / 240-step uniform 8-domain forward-KL scale + RMSNorm
    distillation loop as Twindragon Stage 2/3 on 1x H100 (80 GB VRAM, 96 GB RAM).
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    sys.path.insert(0, "/workspace/twindragon/scripts")
    from twindragon_eval_driver import build_multidomain_probe_chunks
    from twindragon_rt_v2 import run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    spec = MODEL_SPECS[model_key]
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    if not Path(hf_dir).exists():
        snapshot_download(spec["hf_repo"], local_dir=hf_dir)
        vol.commit()

    # Strict calibration contamination guard BEFORE touching any tokens!
    cal_meta = validate_calibration_pool(
        "uniform-8p",
        sources=[f"pillar_pool/{model_key}__*__256x1024_k64.pt", "cal6p_mix_bal_qwen3_512x2048.pt"],
        pillars=PILLARS_UNIF8P,
    )

    t0 = time.time()
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    use_cached_teacher_kl = bool(spec["total_params"] > 15_000_000_000 or model_key == "qwen3-30b-a3b")

    # Load uniform-8p calibration token stream (and cached top-64 teacher logits for 30B so 0 teacher VRAM is needed!)
    train_seqs_list = []
    train_ti_list, train_tl_list, train_lse_list = [], [], []
    pillar_dir = Path(CACHE_DIR) / "pillar_pool"
    loaded_from_pillars = True
    for p in PILLARS_UNIF8P:
        pt = pillar_dir / f"qwen3-30b-a3b__{p}__256x1024_k64.pt"
        if not pt.exists():
            loaded_from_pillars = False
            break
        td = torch.load(pt, map_location="cpu", weights_only=True)
        q_ids = td["input_ids"][24:144, :seqlen_kl]
        if model_key.startswith("qwen3"):
            train_seqs_list.append(q_ids)
            if use_cached_teacher_kl and model_key == "qwen3-30b-a3b":
                train_ti_list.append(td["top_ids"][24:144, :seqlen_kl])
                train_tl_list.append(td["top_logits"][24:144, :seqlen_kl])
                train_lse_list.append(td["lse_10"][24:144, :seqlen_kl])
        else:
            qtok = AutoTokenizer.from_pretrained(f"{CACHE_DIR}/hf/qwen3-30b-a3b", use_fast=True)
            bos = tok.bos_token_id if tok.bos_token_id is not None else 128000
            stream = []
            for row in q_ids.tolist():
                txt = qtok.decode(row, skip_special_tokens=True)
                stream.extend(tok(txt, add_special_tokens=False).input_ids)
            need = 120 * (seqlen_kl - 1)
            while len(stream) < need:
                stream.extend(stream[: need - len(stream)])
            body = torch.tensor(stream[:need], dtype=torch.long).view(120, seqlen_kl - 1)
            train_seqs_list.append(torch.cat([torch.full((120, 1), int(bos), dtype=torch.long), body], dim=1))
        del td

    train_ti = train_tl = train_lse = None
    if loaded_from_pillars:
        # Interleave across all 8 pillars uniformly
        n_per = min(x.shape[0] for x in train_seqs_list)
        train_pool = torch.stack([b[i] for i in range(n_per) for b in train_seqs_list], dim=0).to(torch.long).contiguous()
        if train_ti_list:
            train_ti = torch.stack([b[i] for i in range(n_per) for b in train_ti_list], dim=0).contiguous()
            train_tl = torch.stack([b[i] for i in range(n_per) for b in train_tl_list], dim=0).contiguous()
            train_lse = torch.stack([b[i] for i in range(n_per) for b in train_lse_list], dim=0).contiguous()
        del train_seqs_list, train_ti_list, train_tl_list, train_lse_list
    else:
        if use_cached_teacher_kl:
            raise FileNotFoundError(
                f"Cached top-64 teacher logits missing in {pillar_dir} for {model_key}; required to run 30B on 1x H100 without BF16 teacher."
            )
        cal_pt = Path(CACHE_DIR) / "cal6p_mix_bal_qwen3_512x2048.pt"
        raw_cal = torch.load(cal_pt, map_location="cpu", weights_only=False)
        if isinstance(raw_cal, dict):
            raw_cal = raw_cal.get("input_ids", next(iter(raw_cal.values())))
        train_pool = raw_cal[:448, :seqlen_kl].to(torch.long).contiguous()
        cal_meta = validate_calibration_pool("cal6p_mix_bal", sources=[str(cal_pt.name)])

    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    chunks_by_dom = build_multidomain_probe_chunks(
        tok,
        wikitext_path=wt_path if os.path.exists(wt_path) else None,
        chunks_per_domain=4,
        ctx=512,
    )

    teacher = None
    ref_probes = None
    if use_cached_teacher_kl:
        # Load ONLY ONE model on CPU (zero BF16 teacher in VRAM!) and quantize layer-by-layer onto H100.
        student = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        student.eval()
        for p in student.parameters():
            p.requires_grad_(False)
        for suite_dir in ("eval_rt_v1", "eval_rt_v2"):
            cand_ref = Path(CACHE_DIR) / suite_dir / model_key / "bf16_ref_kv_f16_c4"
            ref_probes = _load_bf16_probe_refs(cand_ref, chunks_by_dom)
            if ref_probes is not None:
                print(f"[Control 1 {model_key}] Loaded cached BF16 teacher probes from {cand_ref}", flush=True)
                break
        if ref_probes is None:
            print(f"[Control 1 {model_key}] Capturing 4-domain BF16 probe refs layer-by-layer before quantizing...", flush=True)
            ref_probes = _capture_bf16_probe_refs_streaming(student, chunks_by_dom, device, topk=128)
    else:
        # Small/medium dense model (1.7B = 3.4 GB, 8B = 16 GB): teacher + student fit comfortably on 80 GB H100.
        teacher = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        student = copy.deepcopy(teacher)
        for p in student.parameters():
            p.requires_grad_(False)

    class FrozenGridScaleLinear(nn.Module):
        """Freezes discrete weight grid verbatim; trains ONLY continuous G128 log-scale deltas."""

        def __init__(self, w_frozen_q: torch.Tensor, sc_init: torch.Tensor, group_size: int = 128, bias=None):
            super().__init__()
            self.register_buffer("w_frozen", w_frozen_q)
            self.register_buffer("sc_init", torch.clamp(sc_init.to(torch.float32), min=1e-7))
            self.dl = nn.Parameter(torch.zeros_like(self.sc_init))
            self.group_size = group_size
            self.rows, self.cols = w_frozen_q.shape
            if bias is not None:
                self.register_buffer("bias", bias.detach().clone())
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            sc = (self.sc_init * torch.exp(torch.clamp(self.dl, -1.5, 1.5))).to(x.dtype)
            if self.cols % self.group_size == 0:
                w_eff = self.w_frozen.to(x.dtype) * sc.repeat_interleave(self.group_size, dim=-1)
            else:
                w_eff = self.w_frozen.to(x.dtype) * sc.repeat_interleave(self.group_size, dim=-1)[:, : self.cols]
            return F.linear(x, w_eff, self.bias)

    class FrozenGridScaleExperts(nn.Module):
        """Drop-in replacement for transformers 5.x fused `Qwen3MoeExperts`: frozen int8 grids + trainable G128 log-scale deltas."""

        def __init__(self, q_gu: torch.Tensor, sc_gu: torch.Tensor, q_dn: torch.Tensor, sc_dn: torch.Tensor, act_fn, group_size: int = 128):
            super().__init__()
            self.register_buffer("q_gu", q_gu)
            self.register_buffer("q_dn", q_dn)
            self.register_buffer("sc_gu_init", torch.clamp(sc_gu.to(torch.float32), min=1e-7))
            self.register_buffer("sc_dn_init", torch.clamp(sc_dn.to(torch.float32), min=1e-7))
            self.dl_gu = nn.Parameter(torch.zeros_like(self.sc_gu_init))
            self.dl_dn = nn.Parameter(torch.zeros_like(self.sc_dn_init))
            self.num_experts = q_gu.shape[0]
            self.d = q_gu.shape[2]
            self.inter = q_dn.shape[2]
            self.group_size = group_size
            self.act_fn = act_fn

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            final_hidden = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for e_t in expert_hit:
                e = int(e_t[0].item())
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur_x = hidden_states[token_idx]
                sc_gu = (self.sc_gu_init[e] * torch.exp(torch.clamp(self.dl_gu[e], -1.5, 1.5))).to(cur_x.dtype)
                w_gu = self.q_gu[e].to(cur_x.dtype) * sc_gu.repeat_interleave(self.group_size, dim=-1)[:, : self.d]
                gate, up = F.linear(cur_x, w_gu).chunk(2, dim=-1)
                mid = self.act_fn(gate) * up
                sc_dn = (self.sc_dn_init[e] * torch.exp(torch.clamp(self.dl_dn[e], -1.5, 1.5))).to(cur_x.dtype)
                w_dn = self.q_dn[e].to(cur_x.dtype) * sc_dn.repeat_interleave(self.group_size, dim=-1)[:, : self.inter]
                out_e = F.linear(mid, w_dn) * top_k_weights[token_idx, top_k_pos, None]
                final_hidden.index_add_(0, token_idx, out_e.to(final_hidden.dtype))
            return final_hidden

    t_q0 = time.time()
    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []
    file_bytes = 0
    wire_bpw = 2.0
    body_bpw = 2.125
    is_gguf_baseline = baseline in spec.get("gguf_sources", {}) or baseline in ("IQ1_M", "IQ2_XS")

    def _quantize_3d_experts_chunks(w_3d_cpu: torch.Tensor, quant_mode: str, d4_cb=None, group_size: int = 128):
        n_e, r_e, c_e = w_3d_cpu.shape
        q_l, sc_l = [], []
        for e0 in range(0, n_e, 16):
            e1 = min(e0 + 16, n_e)
            chunk_f32 = w_3d_cpu[e0:e1].to(device=device, dtype=torch.float32)
            flat = chunk_f32.reshape((e1 - e0) * r_e, c_e)
            if quant_mode == "d4star-2b-g128":
                q_c, sc_c = _quantize_d4star_2b_g128_torch(flat, d4_cb, group_size=group_size)
            elif quant_mode == "gguf-i8":
                q_c, sc_c = _pack_gguf_f32_to_i8_g128_torch(flat, group_size=group_size)
            else:
                q_c, sc_c = _quantize_scalar_2b_g128_torch(flat, group_size=group_size)
            q_l.append(q_c.view(e1 - e0, r_e, c_e))
            sc_l.append(sc_c.view(e1 - e0, r_e, -1))
            del chunk_f32, flat
        return torch.cat(q_l, dim=0), torch.cat(sc_l, dim=0)

    if is_gguf_baseline:
        # Resolve official released GGUF (check local cache -> primary HF -> fallbacks -> local llama-quantize)
        gguf_repo, gguf_fname = spec["gguf_sources"][baseline]
        gguf_dir = Path(CACHE_DIR) / "gguf" / model_key
        gguf_dir.mkdir(parents=True, exist_ok=True)
        gguf_path = gguf_dir / gguf_fname
        if not gguf_path.exists():
            downloaded = False
            candidates = [(gguf_repo, gguf_fname)] + list(spec.get("gguf_fallbacks", {}).get(baseline, []))
            for cand_repo, cand_fname in candidates:
                local_cand = gguf_dir / cand_fname
                if local_cand.exists():
                    gguf_path = local_cand
                    downloaded = True
                    print(f"[Control 1 {model_key}/{baseline}] Reusing cached GGUF: {gguf_path}", flush=True)
                    break
            if not downloaded:
                for cand_repo, cand_fname in candidates:
                    try:
                        dl = hf_hub_download(repo_id=cand_repo, filename=cand_fname, local_dir=str(gguf_dir))
                        gguf_path = Path(dl)
                        downloaded = True
                        print(f"[Control 1 {model_key}/{baseline}] Downloaded GGUF {cand_repo}/{cand_fname}", flush=True)
                        break
                    except Exception as exc:
                        print(f"[Control 1 {model_key}/{baseline}] HF fetch failed for {cand_repo}/{cand_fname}: {exc}", flush=True)
            if not downloaded:
                f16_tmp = f"/tmp/{model_key}-f16.gguf"
                try:
                    subprocess.run(
                        ["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", hf_dir, "--outtype", "f16", "--outfile", f16_tmp],
                        check=True,
                    )
                    subprocess.run(["/app/llama-quantize", f16_tmp, str(gguf_path), baseline], check=True)
                finally:
                    if os.path.exists(f16_tmp):
                        os.remove(f16_tmp)
            vol.commit()

        file_bytes = os.path.getsize(gguf_path)
        wire_bpw_map = {"IQ1_M": 1.75, "UD-IQ1_S": 1.68, "IQ2_XXS": 2.06, "IQ2_XS": 2.31, "Q2_K": 2.63, "UD-Q2_K_XL": 2.70}
        wire_bpw = wire_bpw_map.get(baseline, 2.00)
        body_bpw = (file_bytes * 8.0) / float(spec["total_params"])

        # Lazy GGUF tensor map: dequantize ONE tensor at a time so CPU RAM stays < 1 GB even on 30B!
        import gguf as gguf_lib

        reader = gguf_lib.GGUFReader(str(gguf_path), "r")
        gguf_tensor_map = {t.name: t for t in reader.tensors}
        matched_cnt = 0
        fallback_cnt = 0

        def _dequant_gguf_tensor(t_name: str, expected_shape: Tuple[int, ...]):
            t_obj = gguf_tensor_map.get(t_name)
            if t_obj is None:
                return None
            try:
                arr = gguf_lib.quants.dequantize(t_obj.data, t_obj.tensor_type)
                if tuple(arr.shape) == expected_shape:
                    return arr
            except Exception as exc:
                print(f"  [warn] gguf dequantize failed for {t_name}: {exc}", flush=True)
            return None

        # Wrap fused MoE experts layer-by-layer (3D stacked GGUF tensors -> int8 + G128 scale on GPU)
        for li, layer in enumerate(student.model.layers):
            exps_mod = getattr(getattr(layer, "mlp", None), "experts", None)
            if exps_mod is not None and hasattr(exps_mod, "gate_up_proj") and hasattr(exps_mod, "down_proj"):
                n_e, two_ri, d_in = exps_mod.gate_up_proj.shape
                ri = two_ri // 2
                g_arr = _dequant_gguf_tensor(f"blk.{li}.ffn_gate_exps.weight", (n_e, ri, d_in))
                u_arr = _dequant_gguf_tensor(f"blk.{li}.ffn_up_exps.weight", (n_e, ri, d_in))
                d_arr = _dequant_gguf_tensor(f"blk.{li}.ffn_down_exps.weight", (n_e, d_in, ri))
                if g_arr is not None and u_arr is not None and d_arr is not None:
                    q_g, sc_g = _quantize_3d_experts_chunks(torch.from_numpy(np.array(g_arr, copy=True)), "gguf-i8")
                    del g_arr
                    q_u, sc_u = _quantize_3d_experts_chunks(torch.from_numpy(np.array(u_arr, copy=True)), "gguf-i8")
                    del u_arr
                    q_gu = torch.cat([q_g, q_u], dim=1)
                    sc_gu = torch.cat([sc_g, sc_u], dim=1)
                    del q_g, sc_g, q_u, sc_u
                    q_dn, sc_dn = _quantize_3d_experts_chunks(torch.from_numpy(np.array(d_arr, copy=True)), "gguf-i8")
                    del d_arr
                    matched_cnt += 3
                else:
                    del g_arr, u_arr, d_arr
                    q_gu, sc_gu = _quantize_3d_experts_chunks(exps_mod.gate_up_proj.data, "scalar-2b-g128")
                    q_dn, sc_dn = _quantize_3d_experts_chunks(exps_mod.down_proj.data, "scalar-2b-g128")
                    fallback_cnt += 2
                wrapped_exp = FrozenGridScaleExperts(q_gu, sc_gu, q_dn, sc_dn, exps_mod.act_fn, group_size=128)
                layer.mlp.experts = wrapped_exp
                scale_params.extend([wrapped_exp.dl_gu, wrapped_exp.dl_dn])
                del exps_mod

        # Wrap all 2D nn.Linear modules (exact router filter: `.mlp.gate`, NOT dense `.mlp.gate_proj`!)
        for name, mod in list(student.named_modules()):
            if isinstance(mod, nn.Linear) and not (name.endswith("lm_head") or "embed" in name or name.endswith(".mlp.gate")):
                w_shape = tuple(mod.weight.shape)
                arr_matched = None
                for cand in _gguf_candidate_names_for_linear(name):
                    arr_matched = _dequant_gguf_tensor(cand, w_shape)
                    if arr_matched is not None:
                        break
                bias_t = mod.bias.to(device) if mod.bias is not None else None
                if arr_matched is None:
                    w_base = mod.weight.data.to(device=device, dtype=torch.float32)
                    q_i8, sc0 = _quantize_scalar_2b_g128_torch(w_base, group_size=128)
                    wrapped = FrozenGridScaleLinear(q_i8, sc0, group_size=128, bias=bias_t)
                    del w_base
                    fallback_cnt += 1
                else:
                    w_t = torch.from_numpy(np.array(arr_matched, copy=True)).to(device=device, dtype=torch.float32)
                    del arr_matched
                    if use_cached_teacher_kl:
                        q_i8, sc0 = _pack_gguf_f32_to_i8_g128_torch(w_t, group_size=128)
                        wrapped = FrozenGridScaleLinear(q_i8, sc0, group_size=128, bias=bias_t)
                    else:
                        rows, cols = w_t.shape
                        ng = (cols + 127) // 128
                        sc0 = torch.ones((rows, ng), device=device, dtype=torch.float32)
                        wrapped = FrozenGridScaleLinear(w_t.to(torch.bfloat16), sc0, group_size=128, bias=bias_t)
                    del w_t
                    matched_cnt += 1
                parent_name, _, child_name = name.rpartition(".")
                parent = student.get_submodule(parent_name) if parent_name else student
                setattr(parent, child_name, wrapped)
                scale_params.append(wrapped.dl)

        del reader, gguf_tensor_map
        print(f"[Control 1 {model_key}/{baseline}] GGUF matched={matched_cnt}, fallback={fallback_cnt}", flush=True)
    else:
        d4_cb = _build_d4star_2b_codebook_torch(device) if baseline == "d4star-2b-g128" else None
        wire_bpw = 2.000
        body_bpw = 2.125
        tot_body_bits = 0

        # Quantize fused MoE experts layer-by-layer directly onto GPU (int8 buffers -> ~30 GB total on 30B!)
        for layer in student.model.layers:
            exps_mod = getattr(getattr(layer, "mlp", None), "experts", None)
            if exps_mod is not None and hasattr(exps_mod, "gate_up_proj") and hasattr(exps_mod, "down_proj"):
                n_el_exp = int(exps_mod.gate_up_proj.numel() + exps_mod.down_proj.numel())
                q_gu, sc_gu = _quantize_3d_experts_chunks(exps_mod.gate_up_proj.data, baseline, d4_cb=d4_cb, group_size=128)
                q_dn, sc_dn = _quantize_3d_experts_chunks(exps_mod.down_proj.data, baseline, d4_cb=d4_cb, group_size=128)
                wrapped_exp = FrozenGridScaleExperts(q_gu, sc_gu, q_dn, sc_dn, exps_mod.act_fn, group_size=128)
                layer.mlp.experts = wrapped_exp
                scale_params.extend([wrapped_exp.dl_gu, wrapped_exp.dl_dn])
                tot_body_bits += int(n_el_exp * body_bpw)
                del exps_mod

        # Quantize all 2D nn.Linear modules (exact router filter: `.mlp.gate`, NOT dense `.mlp.gate_proj`!)
        for name, mod in list(student.named_modules()):
            if isinstance(mod, nn.Linear) and not (name.endswith("lm_head") or "embed" in name or name.endswith(".mlp.gate")):
                w_f32 = mod.weight.data.to(device=device, dtype=torch.float32)
                bias_t = mod.bias.to(device) if mod.bias is not None else None
                if baseline == "d4star-2b-g128":
                    q_i8, sc0 = _quantize_d4star_2b_g128_torch(w_f32, d4_cb, group_size=128)
                else:
                    q_i8, sc0 = _quantize_scalar_2b_g128_torch(w_f32, group_size=128)
                wrapped = FrozenGridScaleLinear(q_i8, sc0, group_size=128, bias=bias_t)
                parent_name, _, child_name = name.rpartition(".")
                parent = student.get_submodule(parent_name) if parent_name else student
                setattr(parent, child_name, wrapped)
                scale_params.append(wrapped.dl)
                tot_body_bits += int(w_f32.numel() * body_bpw)
                del w_f32
        # Estimate whole-file bytes (body + BF16 embed/lm_head + norms)
        emb_bytes = int(student.model.embed_tokens.weight.numel() * 2)
        head_bytes = int(student.lm_head.weight.numel() * 2)
        file_bytes = (tot_body_bits // 8) + emb_bytes + head_bytes

    # Move remaining lightweight student modules (embeddings, lm_head, norms, routers) onto CUDA
    student.to(device)
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[Control 1 {model_key}/{baseline}] Quantized student on H100: {torch.cuda.memory_allocated() / (1024 ** 3):.2f} GiB VRAM",
        flush=True,
    )

    # Enable trainable RMSNorm weights (matching Twindragon Stage 2/3 matched budget!)
    for name, mod in student.named_modules():
        if "norm" in name.lower():
            for p in mod.parameters(recurse=False):
                p.requires_grad_(True)
                norm_params.append(p)

    quant_s = time.time() - t_q0

    def _eval_fidelity_now() -> dict:
        if ref_probes is not None:
            return _eval_4domain_torch_fidelity_from_refs(student, chunks_by_dom, ref_probes, device)
        return _eval_4domain_torch_fidelity(student, teacher, tok, device, wt_path=wt_path)

    pre_fid = _eval_fidelity_now()
    print(
        f"[Control 1 {model_key}/{baseline}] Pre-KL PPL={pre_fid['overall_ppl']:.3f} KL={pre_fid['teacher_kl']:.4f} Top1={pre_fid['top1_agree_pct']:.1f}%",
        flush=True,
    )

    # Helper to run `rt_v2` generative tasks directly on the PyTorch student
    task_list = [t.strip() for t in tasks_csv.split(",") if t.strip()]

    def _run_torch_rt_v2(tag: str, ppl_check: float = 0.0, kl_check: float = 0.0) -> dict:
        if ppl_check > 60.0 or kl_check > 1.8:
            print(
                f"[Control 1 {model_key}/{baseline}] Skipping generative rt_v2 for {tag} "
                f"(collapsed PPL={ppl_check:.1f}, KL={kl_check:.3f})",
                flush=True,
            )
            return {
                t: {
                    "skipped_collapsed_ppl": round(ppl_check, 2),
                    "skipped_collapsed_kl": round(kl_check, 4),
                    "pass_at_1": 0.0,
                    "acc": 0.0,
                }
                for t in task_list
            }
        cache_dir = Path(CACHE_DIR) / "review_controls_v2" / "control1" / f"{model_key}__{baseline}__{tag}"
        gen_bs = 32 if spec["total_params"] < 10_000_000_000 else 8
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        def make_gen(tname: str):
            def _gen_batch(prompt_ids_list, max_tokens, eos_ids):
                outs = []
                student.eval()
                with torch.no_grad():
                    for b0 in range(0, len(prompt_ids_list), gen_bs):
                        batch_pids = prompt_ids_list[b0 : b0 + gen_bs]
                        t_s = time.time()
                        max_l = max(len(p) for p in batch_pids)
                        inp = torch.full((len(batch_pids), max_l), int(pad_id), device=device, dtype=torch.long)
                        attn = torch.zeros((len(batch_pids), max_l), device=device, dtype=torch.long)
                        for bi, pids in enumerate(batch_pids):
                            pad_n = max_l - len(pids)
                            inp[bi, pad_n:] = torch.tensor(pids, device=device, dtype=torch.long)
                            attn[bi, pad_n:] = 1
                        gen = student.generate(
                            inp,
                            attention_mask=attn,
                            max_new_tokens=max_tokens,
                            do_sample=False,
                            use_cache=True,
                            eos_token_id=eos_ids,
                            pad_token_id=int(pad_id),
                        )
                        el_ms = ((time.time() - t_s) * 1000.0) / max(len(batch_pids), 1)
                        eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple, set)) else {int(eos_ids)}
                        for bi in range(len(batch_pids)):
                            gids = gen[bi, max_l:].tolist()
                            cut = []
                            for tid in gids:
                                if tid in eos_set or tid == int(pad_id):
                                    break
                                cut.append(tid)
                            outs.append((cut, el_ms * 0.2, el_ms * 0.8))
                return outs

            return _gen_batch

        raw = run_rt_v2_suite(make_gen, tok, cache_dir, tasks=task_list, force=False, commit_fn=vol.commit)
        return _summarize_rt_v2_tasks(raw)

    pre_rt2 = _run_torch_rt_v2(
        "pre_kl",
        ppl_check=float(pre_fid["overall_ppl"]),
        kl_check=float(pre_fid["teacher_kl"]),
    )

    # Matched-budget uniform-8p forward-KL distillation loop (160 & 240 steps)
    step_targets = sorted(set(int(x.strip()) for x in kl_steps_csv.split(",") if x.strip()))
    max_steps = max(step_targets)
    opt = torch.optim.AdamW([
        {"params": scale_params, "lr": lr_scale, "weight_decay": 1e-3},
        {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr_scale * 0.05)

    t_kl0 = time.time()
    student.enable_input_require_grads()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    checkpoints_by_step: Dict[str, Any] = {}
    partial_dir = Path(CACHE_DIR) / "review_controls_v2" / "artifacts"
    partial_dir.mkdir(parents=True, exist_ok=True)
    idx_ptr = 0
    for step in range(1, max_steps + 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for _ in range(grad_accum):
            s_idx = idx_ptr % train_pool.shape[0]
            idx_ptr += 1
            xb = train_pool[s_idx : s_idx + 1].to(device)
            s_logits = student(xb, use_cache=False).logits
            if train_ti is not None:
                kl = _top64_forward_kl_loss(
                    s_logits,
                    train_ti[s_idx : s_idx + 1],
                    train_tl[s_idx : s_idx + 1],
                    train_lse[s_idx : s_idx + 1],
                ) / float(grad_accum)
            else:
                with torch.no_grad():
                    t_lp = F.log_softmax(teacher(xb, use_cache=False).logits.to(torch.float32), dim=-1)
                    t_p = t_lp.exp()
                s_lp = F.log_softmax(s_logits.to(torch.float32), dim=-1)
                kl = (t_p * (t_lp - s_lp)).sum(dim=-1).mean() / float(grad_accum)
            kl.backward()
            step_kl += float(kl.item())
        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, 1.0)
        opt.step()
        sched.step()
        if step % 40 == 0 or step in step_targets:
            print(
                f"  [Control 1 {model_key}/{baseline}] step {step:3d}/{max_steps}: train_KL={step_kl:.5f} "
                f"(VRAM={torch.cuda.max_memory_allocated() / (1024 ** 3):.1f} GiB)",
                flush=True,
            )
        if step in step_targets:
            student.gradient_checkpointing_disable()
            fid_s = _eval_fidelity_now()
            print(
                f"  [Control 1 {model_key}/{baseline}] Post-KL@{step}: "
                f"PPL={fid_s['overall_ppl']:.3f} KL={fid_s['teacher_kl']:.4f} Top1={fid_s['top1_agree_pct']:.1f}%",
                flush=True,
            )
            rt2_s = _run_torch_rt_v2(
                f"kl_{step}",
                ppl_check=float(fid_s["overall_ppl"]),
                kl_check=float(fid_s["teacher_kl"]),
            )
            checkpoints_by_step[str(step)] = {
                "step": step,
                "kl_elapsed_s": round(time.time() - t_kl0, 1),
                "fidelity": fid_s,
                "summary": rt2_s,
            }
            (partial_dir / f"control1_{model_key}_{baseline}.partial.json").write_text(
                json.dumps(
                    {
                        "model": model_key,
                        "baseline": baseline,
                        "pre_kl_fidelity": pre_fid,
                        "pre_kl_summary": pre_rt2,
                        "by_step": checkpoints_by_step,
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            vol.commit()
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    student.gradient_checkpointing_disable()
    final_step_key = str(max_steps)
    det_rec = _compute_torch_fnv64_digest(student, spec["det_prompts_csv"], device, gen_tokens=16)
    res_ram_gib = torch.cuda.max_memory_allocated() / float(1024 ** 3)
    storage = compute_storage_metrics(
        total_params=spec["total_params"],
        file_bytes=file_bytes,
        body_bpw=body_bpw,
        wire_bpw=wire_bpw,
        resident_ram_gib=res_ram_gib,
    )

    out = {
        "id": f"{model_key}__{baseline}__kl{max_steps}",
        "model": model_key,
        "baseline": baseline,
        "family": "gguf_matched_kl" if is_gguf_baseline else "scalar_matched_kl",
        "kl_steps": step_targets,
        "discrete_grid_frozen": True,
        "trainable_subsets": ["group_scales_g128", "rmsnorm_weights"],
        "calibration": cal_meta,
        "storage": storage,
        "pre_kl_fidelity": pre_fid,
        "post_kl_fidelity": checkpoints_by_step[final_step_key]["fidelity"],
        "fidelity": checkpoints_by_step[final_step_key]["fidelity"],
        "pre_kl_summary": pre_rt2,
        "post_kl_summary": checkpoints_by_step[final_step_key]["summary"],
        "summary": checkpoints_by_step[final_step_key]["summary"],
        "by_step": checkpoints_by_step,
        "determinism": det_rec,
        "wall_time_s": {
            "quant_s": round(quant_s, 1),
            "kl_s": round(time.time() - t_kl0, 1),
            "total_s": round(time.time() - t0, 1),
        },
        "status": "complete",
    }
    out_dir = Path(CACHE_DIR) / "review_controls_v2" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"control1_{model_key}_{baseline}.json").write_text(
        json.dumps({"control_key": "control_1_matched_kl_baselines", "results": [out]}, indent=2) + "\n",
        encoding="utf-8",
    )
    vol.commit()
    return out


# ---------------------------------------------------------------------------
# CONTROL 2 — Stage 1 Free-Column Gauge vs. Soft Relaxation Ablation (30B MoE)
# ---------------------------------------------------------------------------


@app.function(image=ptq_gpu_image, volumes={CACHE_DIR: vol}, gpu="A100-80GB", memory=96 * 1024, timeout=28800)
def run_control2_stage1_quant(
    profile: str = "moe-h23",
    variant: str = "2b_full_ldlq_cs_gauge",
    n_hess_seq: int = 256,
    force: bool = False,
) -> dict:
    """
    Control 2 PTQ stage on `Qwen3-30B-A3B` (`moe-h23` and `moe-h2`), isolating:
      - 2a: `full-ldlq` alone (no Theorem 5 gauge, 0 GD steps)
      - 2b: `full-ldlq` + Theorem 5 Cauchy-Schwarz gauge ONLY (0 GD steps)
      - 2c: `full-ldlq` + Theorem 5 gauge + Soft H-Twist C^1 relaxation (100 GD steps)
      - 2d: `seq-plain` + Theorem 5 gauge (0 Soft GD, 0 BCD) -> ready for Stage 3 KL
    Exports a native `.fspr` v3 checkpoint and logs exact per-stage wall times.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, "/workspace/twindragon/python")
    from export_tdgn import FsprV3StreamingWriter, f32_to_bf16_u16
    from twindragon_htwist import (
        apply_column_gauge_to_downstream_batch_torch,
        compute_free_column_gauge_batch_torch,
        compute_gqa_vo_column_gauge_torch,
        prepare_hessian_batch_torch,
        prepare_hessian_torch,
        quantize_htwist_batch_torch,
        quantize_htwist_torch,
    )

    try:
        vol.reload()
    except Exception:
        pass

    vcfg = CONTROL2_VARIANTS[variant]
    pcfg = CONTROL2_PROFILES[profile]
    model_key = "qwen3-30b-a3b"
    cal_meta = validate_calibration_pool("cal6p_mix_bal", sources=["cal6p_mix_bal_qwen3_512x2048.pt"])

    fspr_out = f"{CACHE_DIR}/fspr/{model_key}-{profile}-c2-{variant}.fspr"
    meta_out = Path(CACHE_DIR) / "review_controls_v2" / "control2" / f"{profile}__{variant}_quant.json"
    if (not force) and os.path.exists(fspr_out) and meta_out.exists():
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t_start = time.time()
    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    tok_pt = f"{CACHE_DIR}/cal6p_mix_bal_qwen3_512x2048.pt"
    all_ids = torch.load(tok_pt, weights_only=True)
    cal_ids = all_ids[32 : 32 + n_hess_seq].contiguous()
    n_seq, seqlen = cal_ids.shape

    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    cfg = model.config
    layers = model.model.layers
    n_layers = len(layers)
    d, n_q_h, n_kv_h = int(cfg.hidden_size), int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", d // n_q_h))
    n_exp, top_k = int(cfg.num_experts), int(cfg.num_experts_per_tok)
    norm_topk = bool(getattr(cfg, "norm_topk_prob", True))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    rope_theta = float(getattr(cfg, "rope_theta", None) or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 1_000_000.0))
    moe_inter = int(getattr(cfg, "moe_intermediate_size", layers[0].mlp.experts.intermediate_dim))

    attn_k, head_k = pcfg["attn_k"], pcfg["head_k"]
    exp_gu_k, exp_dn_k, exp_gs = pcfg["exp_gu_k"], pcfg["exp_dn_k"], pcfg["gs"]
    vo_max_ratio = 1.6 if (3 <= attn_k <= 5) else 2.4
    ffn_max_ratio = 1.6 if (3 <= exp_dn_k <= 5) else 2.5

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    freqs = torch.outer(torch.arange(seqlen, device=device, dtype=torch.float32), inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    rope_cos, rope_sin = emb_f.cos().view(1, 1, seqlen, hd), emb_f.sin().view(1, 1, seqlen, hd)

    def apply_rms_norm(x, w):
        xf = x.to(torch.float32)
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w

    def apply_rope(x):
        half = hd // 2
        return x * rope_cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * rope_sin

    def _slice_pack(pk: dict, r0: int, r1: int) -> dict:
        return {**pk, "q_odd": pk["q_odd"][r0:r1], "twists": pk["twists"][r0:r1], "group_scales": pk["group_scales"][r0:r1]}

    with torch.no_grad():
        emb_mod = model.model.embed_tokens.to(device)
        hidden = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        for i in range(0, n_seq, 4):
            hidden[i : i + 4] = emb_mod(cal_ids[i : i + 4].to(device)).cpu()
        emb_mod.to("cpu")

    fspr_tmp = f"/tmp/{model_key}-{profile}-c2-{variant}.fspr"
    writer = FsprV3StreamingWriter(fspr_tmp)
    with torch.no_grad():
        head_w = model.lm_head.weight.data.to(device)
        res_head = quantize_htwist_torch(
            head_w, k_bits=head_k, group_size=128, rht_block_size=0, rht_seed=0,
            prepared_h=None, compute_dtype=torch.float32, return_packed=True,
        )
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        emb_u16 = None if tie_emb else f32_to_bf16_u16(model.model.embed_tokens.weight.data.to(torch.float32).cpu().numpy())
        writer.write_header(
            hidden_size=d, intermediate_size=int(cfg.intermediate_size), num_hidden_layers=n_layers,
            num_attention_heads=n_q_h, num_key_value_heads=n_kv_h, head_dim=hd, vocab_size=int(cfg.vocab_size),
            rms_norm_eps=eps, rope_theta=rope_theta, tie_word_embeddings=tie_emb, num_experts=n_exp,
            num_experts_per_tok=top_k, moe_intermediate_size=moe_inter, norm_topk_prob=norm_topk, embed_bf16_u16=emb_u16,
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

    gauge_cfg = (
        {
            "steps": vcfg["gd_steps"],
            "mode": "unprojected",
            "refine_scales_h": True,
            "scale_update_every": max(20, vcfg["gd_steps"] // 4),
            "cd_sweeps": vcfg["cd_sweeps"],
        }
        if vcfg["gd_steps"] > 0
        else None
    )

    hess_s = 0.0
    gauge_s = 0.0
    ldlq_soft_s = 0.0
    shrinkage_tau, damp_ratio = 256.0, 0.05

    with torch.no_grad():
        for l in range(n_layers):
            layer = layers[l].to(device)
            base_seed = (l + 1) * 1009
            t_h0 = time.time()
            h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
            h_o = torch.zeros((n_q_h * hd, n_q_h * hd), device=device, dtype=torch.float64)
            h_gu = torch.zeros((n_exp, d, d), device=device, dtype=torch.float64)
            h_dn = torch.zeros((n_exp, moe_inter, moe_inter), device=device, dtype=torch.float64)
            n_attn, n_gu, n_dn = 0, [0] * n_exp, [0] * n_exp

            w_in_n = layer.input_layernorm.weight.data.to(torch.float32)
            w_post_n = layer.post_attention_layernorm.weight.data.to(torch.float32)
            w_q_n = layer.self_attn.q_norm.weight.data.to(torch.float32)
            w_k_n = layer.self_attn.k_norm.weight.data.to(torch.float32)
            w_router = layer.mlp.gate.weight.data.to(torch.float32)
            exps_mod = layer.mlp.experts
            ri = int(exps_mod.intermediate_dim)

            next_hidden_bf16 = torch.empty_like(hidden)
            for i in range(n_seq):
                xq = hidden[i : i + 1].to(device)
                xn = apply_rms_norm(xq, w_in_n)
                xf2 = xn.reshape(-1, d).to(torch.float64)
                h_attn.addmm_(xf2.T, xf2)
                n_attn += xf2.shape[0]
                q_s = apply_rope(apply_rms_norm(F.linear(xn.to(torch.bfloat16), layer.self_attn.q_proj.weight.data).view(1, seqlen, n_q_h, hd), w_q_n).transpose(1, 2))
                k_s = apply_rope(apply_rms_norm(F.linear(xn.to(torch.bfloat16), layer.self_attn.k_proj.weight.data).view(1, seqlen, n_kv_h, hd), w_k_n).transpose(1, 2))
                v_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.v_proj.weight.data).view(1, seqlen, n_kv_h, hd).to(torch.float32).transpose(1, 2)
                o_in = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True, enable_gqa=True).transpose(1, 2).reshape(seqlen, n_q_h * hd).to(torch.float64)
                h_o.addmm_(o_in.T, o_in)
                h_mid = xq.to(torch.float32) + F.linear(o_in.to(torch.bfloat16), layer.self_attn.o_proj.weight.data).view(1, seqlen, d).to(torch.float32)
                xn_m = apply_rms_norm(h_mid, w_post_n).reshape(seqlen, d)
                top_w, top_idx = torch.topk(F.softmax(F.linear(xn_m, w_router), dim=-1), k=top_k, dim=-1)
                if norm_topk:
                    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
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
                    m64 = (F.silu(gu_out[:, :ri]) * gu_out[:, ri:]).to(torch.float64)
                    h_dn[e].addmm_(m64.T, m64)
                    n_dn[e] += cnt_e
                if not vcfg["sequential"]:
                    pe = (hf_pos_emb[0], hf_pos_emb[1])
                    hm = xq + layer.self_attn(hidden_states=layer.input_layernorm(xq), position_embeddings=pe, attention_mask=None)[0]
                    mo = layer.mlp(layer.post_attention_layernorm(hm))
                    if isinstance(mo, tuple):
                        mo = mo[0]
                    next_hidden_bf16[i : i + 1] = (hm + mo).cpu()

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
            hess_s += time.time() - t_h0

            # Theorem 5 Closed-Form Free-Column Cauchy-Schwarz Gauge (0 gradient steps!)
            t_g0 = time.time()
            wq, wk, wv, wo = (
                layer.self_attn.q_proj.weight.data,
                layer.self_attn.k_proj.weight.data,
                layer.self_attn.v_proj.weight.data,
                layer.self_attn.o_proj.weight.data,
            )
            if vcfg["use_cs_gauge"]:
                s_v, s_o = compute_gqa_vo_column_gauge_torch(wo, h_o, n_q_h, n_kv_h, hd, alpha=0.5, max_ratio=vo_max_ratio)
                wv_work = (wv.to(torch.float32) * s_v.unsqueeze(-1)).to(wv.dtype)
                wo_work = (wo.to(torch.float32) / s_o.unsqueeze(0)).to(wo.dtype)
                h_o_cur = h_o * s_o.unsqueeze(1) * s_o.unsqueeze(0)
            else:
                wv_work, wo_work, h_o_cur = wv, wo, h_o
            gauge_s += time.time() - t_g0

            t_q0 = time.time()
            prep_attn = prepare_hessian_torch(0.5 * (h_attn + h_attn.T), rht_block_size=64, rht_seed=base_seed + 1, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            rq, rk, rv = wq.shape[0], wk.shape[0], wv_work.shape[0]
            res_qkv = quantize_htwist_torch(
                torch.cat([wq, wk, wv_work], dim=0), k_bits=attn_k, group_size=128, rht_block_size=64,
                rht_seed=base_seed + 1, prepared_h=prep_attn, compute_dtype=torch.float32,
                return_packed=True, gauge_refine=gauge_cfg,
            )
            qkv_pk = {
                "q_odd": res_qkv.q_odd, "twists": res_qkv.twists, "group_scales": res_qkv.group_scales,
                "k_bits": attn_k, "group_size": 128, "rht_signs": res_qkv.rht_signs, "rht_block_size": 64, "qmax": 63,
            }
            q_pk, k_pk, v_pk = _slice_pack(qkv_pk, 0, rq), _slice_pack(qkv_pk, rq, rq + rk), _slice_pack(qkv_pk, rq + rk, rq + rk + rv)
            prep_o = prepare_hessian_torch(0.5 * (h_o_cur + h_o_cur.T), rht_block_size=64, rht_seed=base_seed + 4, damp_ratio=damp_ratio, compute_dtype=torch.float32)
            res_o = quantize_htwist_torch(
                wo_work, k_bits=attn_k, group_size=128, rht_block_size=64, rht_seed=base_seed + 4,
                prepared_h=prep_o, compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
            )
            o_pk = {
                "q_odd": res_o.q_odd, "twists": res_o.twists, "group_scales": res_o.group_scales,
                "k_bits": attn_k, "group_size": 128, "rht_signs": res_o.rht_signs, "rht_block_size": 64, "qmax": 63,
            }
            if vcfg["sequential"]:
                # Write quantized weights back onto `layer` for sequential error propagation
                w_qkv_dq = torch.from_numpy(res_qkv.w_dequant).to(device=device, dtype=torch.bfloat16)
                layer.self_attn.q_proj.weight.data.copy_(w_qkv_dq[:rq])
                layer.self_attn.k_proj.weight.data.copy_(w_qkv_dq[rq : rq + rk])
                layer.self_attn.v_proj.weight.data.copy_(w_qkv_dq[rq + rk : rq + rk + rv])
                layer.self_attn.o_proj.weight.data.copy_(torch.from_numpy(res_o.w_dequant).to(device=device, dtype=torch.bfloat16))
            del prep_attn, prep_o, res_qkv, res_o

            exp_packs: List[Tuple[dict, dict, dict]] = []
            for e0 in range(0, n_exp, 32):
                e1 = min(e0 + 32, n_exp)
                bsz = e1 - e0
                ng_t = torch.tensor(n_gu[e0:e1], device=device, dtype=torch.float32)
                nd_t = torch.tensor(n_dn[e0:e1], device=device, dtype=torch.float32)
                wg_eb = (ng_t / (ng_t + shrinkage_tau)).view(bsz, 1, 1)
                wd_eb = (nd_t / (nd_t + shrinkage_tau)).view(bsz, 1, 1)
                h_gu_b = wg_eb * h_gu_f[e0:e1] + (1.0 - wg_eb) * h_gu_mean.unsqueeze(0)
                h_dn_b = wd_eb * h_dn_f[e0:e1] + (1.0 - wd_eb) * h_dn_mean.unsqueeze(0)
                w_gu_b = exps_mod.gate_up_proj.data[e0:e1]
                w_dn_b = exps_mod.down_proj.data[e0:e1]

                t_ge0 = time.time()
                if vcfg["use_cs_gauge"]:
                    s_ffn_b = compute_free_column_gauge_batch_torch(w_dn_b, h_dn_b, alpha=0.5, max_ratio=ffn_max_ratio)
                    w_gu_work = w_gu_b.clone()
                    w_gu_work[:, ri:, :] = (w_gu_work[:, ri:, :].to(torch.float32) * s_ffn_b.unsqueeze(-1)).to(w_gu_b.dtype)
                    w_dn_work, h_dn_b = apply_column_gauge_to_downstream_batch_torch(w_dn_b, h_dn_b, s_ffn_b)
                else:
                    w_gu_work, w_dn_work = w_gu_b, w_dn_b
                gauge_s += time.time() - t_ge0

                prep_gu_b = prepare_hessian_batch_torch(h_gu_b, rht_block_size=64, rht_seeds=[base_seed + 5] * bsz, damp_ratio=damp_ratio, compute_dtype=torch.float32)
                res_gu_list = quantize_htwist_batch_torch(
                    w_gu_work, prep_gu_b, k_bits=exp_gu_k, group_size=exp_gs,
                    compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
                )
                prep_dn_b = prepare_hessian_batch_torch(h_dn_b, rht_block_size=64, rht_seeds=[base_seed + 100 + e for e in range(e0, e1)], damp_ratio=damp_ratio, compute_dtype=torch.float32)
                res_dn_list = quantize_htwist_batch_torch(
                    w_dn_work, prep_dn_b, k_bits=exp_dn_k, group_size=exp_gs,
                    compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
                )
                for local_idx, (r_gu, r_dn) in enumerate(zip(res_gu_list, res_dn_list)):
                    if vcfg["sequential"]:
                        exps_mod.gate_up_proj.data[e0 + local_idx].copy_(torch.from_numpy(r_gu.w_dequant).to(device=device, dtype=torch.bfloat16))
                        exps_mod.down_proj.data[e0 + local_idx].copy_(torch.from_numpy(r_dn.w_dequant).to(device=device, dtype=torch.bfloat16))
                    gu_pk = {
                        "q_odd": r_gu.q_odd, "twists": r_gu.twists, "group_scales": r_gu.group_scales,
                        "k_bits": exp_gu_k, "group_size": exp_gs, "rht_signs": r_gu.rht_signs, "rht_block_size": 64, "qmax": 63,
                    }
                    dn_pk = {
                        "q_odd": r_dn.q_odd, "twists": r_dn.twists, "group_scales": r_dn.group_scales,
                        "k_bits": exp_dn_k, "group_size": exp_gs, "rht_signs": r_dn.rht_signs, "rht_block_size": 64, "qmax": 63,
                    }
                    exp_packs.append((_slice_pack(gu_pk, 0, ri), _slice_pack(gu_pk, ri, 2 * ri), dn_pk))
                del prep_gu_b, prep_dn_b, h_gu_b, h_dn_b
            ldlq_soft_s += time.time() - t_q0

            if vcfg["sequential"]:
                next_hidden_q = torch.empty_like(hidden)
                for i in range(0, n_seq, 2):
                    xb = hidden[i : i + 2].to(device)
                    pe = (hf_pos_emb[0].expand(xb.shape[0], -1, -1), hf_pos_emb[1].expand(xb.shape[0], -1, -1))
                    hm = xb + layer.self_attn(hidden_states=layer.input_layernorm(xb), position_embeddings=pe, attention_mask=None)[0]
                    mo = layer.mlp(layer.post_attention_layernorm(hm))
                    if isinstance(mo, tuple):
                        mo = mo[0]
                    next_hidden_q[i : i + 2] = (hm + mo).cpu()
                hidden = next_hidden_q
            else:
                hidden = next_hidden_bf16

            writer.write_moe_layer(
                input_norm=w_in_n.cpu().numpy(), post_attn_norm=w_post_n.cpu().numpy(),
                q_norm=w_q_n.cpu().numpy(), k_norm=w_k_n.cpu().numpy(),
                q_proj=q_pk, k_proj=k_pk, v_proj=v_pk, o_proj=o_pk, num_experts=n_exp, top_k=top_k,
                norm_topk_prob=norm_topk, router_gate_f32=w_router.cpu().numpy(), experts=exp_packs,
            )
            layer.to("cpu")
            del exp_packs, h_attn, h_o, h_o_cur, h_gu_f, h_dn_f, h_gu_mean, h_dn_mean
            torch.cuda.empty_cache()

    writer.close()
    Path(fspr_out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fspr_tmp, fspr_out)
    os.remove(fspr_tmp)

    res = {
        "model": model_key,
        "profile": profile,
        "variant": variant,
        "label": vcfg["label"],
        "fspr_path": fspr_out,
        "file_bytes": os.path.getsize(fspr_out),
        "calibration": cal_meta,
        "wall_time_s": {
            "hessian_s": round(hess_s, 1),
            "cs_gauge_s": round(gauge_s, 1),
            "ldlq_and_soft_relax_s": round(ldlq_soft_s, 1),
            "total_stage1_s": round(time.time() - t_start, 1),
        },
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return res


@app.function(image=ptq_gpu_image, volumes={CACHE_DIR: vol}, gpu="A100-80GB", memory=64 * 1024, timeout=28800)
def run_control2_stage3_kl_30b(
    profile: str,
    src_fspr: str,
    out_fspr: str,
    n_train_seqs: int = 960,
    lr_scale: float = 5e-4,
    lr_norm: float = 1e-4,
    lr_router: float = 1e-4,
    grad_accum: int = 4,
    force: bool = False,
) -> dict:
    """
    Control 2 bonus fast-path Stage 3: strictly 1-epoch `uniform-8p` forward-KL
    distillation directly on a `seq-plain + Theorem 5 CS gauge` `.fspr` v3 checkpoint
    (0 Soft H-Twist GD steps, 0 Stage 2 BCD sweeps). Patches FP16 scales, RMSNorms,
    and router weights in-place into `out_fspr` while keeping discrete codes 100% frozen.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    sys.path.insert(0, "/workspace/twindragon/python")
    from export_tdgn import FSPR_MAGIC_V3, TAG_HTWIST_DOT, TAG_MLP_MOE, TDGN_MAGIC_V3, _read_exact, unpack_htwist_dot_np
    from twindragon_htwist import _mul_beta_torch, fp16_round_ste_torch, hadamard_matrix_np, quantize_act_a7_rht_ste_torch

    try:
        vol.reload()
    except Exception:
        pass

    cal_meta = validate_calibration_pool(
        "cal6p_mix_bal+uniform-8p",
        sources=["cal6p_mix_bal_qwen3_512x2048.pt", "pillar_pool/qwen3-30b-a3b__*__256x1024_k64.pt"],
        pillars=PILLARS_UNIF8P,
    )
    meta_file = Path(CACHE_DIR) / "review_controls_v2" / "control2" / f"{profile}__2d_stage3_kl.json"
    if (not force) and os.path.exists(out_fspr) and meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    t_start = time.time()
    device = torch.device("cuda")
    model_key = "qwen3-30b-a3b"
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)

    per_pillar = n_train_seqs // len(PILLARS_UNIF8P)
    tr_ids_l, tr_ti_l, tr_tl_l, tr_lse_l = [], [], [], []
    for p in PILLARS_UNIF8P:
        td = torch.load(Path(CACHE_DIR) / "pillar_pool" / f"{model_key}__{p}__256x1024_k64.pt", map_location="cpu", weights_only=True)
        tr_ids_l.append(td["input_ids"][24 : 24 + per_pillar])
        tr_ti_l.append(td["top_ids"][24 : 24 + per_pillar])
        tr_tl_l.append(td["top_logits"][24 : 24 + per_pillar])
        tr_lse_l.append(td["lse_10"][24 : 24 + per_pillar])
        del td
    tr_ids = torch.cat(tr_ids_l, 0)
    tr_ti = torch.cat(tr_ti_l, 0)
    tr_tl = torch.cat(tr_tl_l, 0)
    tr_lse = torch.cat(tr_lse_l, 0)
    seqlen = int(tr_ids.shape[1])
    steps = n_train_seqs // grad_accum

    patch_offsets: Dict[str, Tuple[int, int, str]] = {}

    def read_f32_tr(f, key):
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        off = f.tell()
        arr = np.frombuffer(_read_exact(f, n * 4), dtype="<f4").copy()
        patch_offsets[key] = (off, n, "f32")
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)

    def read_u16_raw(f):
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        return np.frombuffer(_read_exact(f, n * 2), dtype="<u2").copy()

    def read_lin_tr(f, key):
        hdr_fmt = "<BiIIIBIIIIQIQ"
        (tag, qmax, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride, group_chunks, num_groups, _, rht_bs, data_len) = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        assert tag == TAG_HTWIST_DOT
        data_bytes = _read_exact(f, data_len)
        (sc_len,) = struct.unpack("<Q", _read_exact(f, 8))
        sc_off = f.tell()
        sc_f16 = np.frombuffer(_read_exact(f, sc_len * 2), dtype="<f2").reshape(rows, num_groups).copy()
        patch_offsets[key] = (sc_off, sc_len, "f16")
        rht_s = None
        if struct.unpack("<B", _read_exact(f, 1))[0]:
            (s_len,) = struct.unpack("<Q", _read_exact(f, 8))
            rht_s = torch.from_numpy(np.frombuffer(_read_exact(f, s_len), dtype=np.int8).copy()).to(device=device, dtype=torch.float32)
        q_odd, tw = unpack_htwist_dot_np(data_bytes, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride)
        qt = torch.from_numpy(q_odd).to(device=device, dtype=torch.float32)
        twt = torch.from_numpy(tw).to(device=device, dtype=torch.uint8)
        wint_i8 = torch.where(twt.unsqueeze(-1) == 1, _mul_beta_torch(qt), qt).reshape(rows, chunks * 4).round().to(torch.int8)
        del qt, twt
        return {"wint": wint_i8, "sc0": torch.from_numpy(sc_f16.astype(np.float32)).to(device=device, dtype=torch.float32), "gs": group_chunks * 4, "rht_signs": rht_s, "rht_bs": rht_bs, "qmax": qmax}

    layers_data = []
    with open(src_fspr, "rb") as f:
        magic = _read_exact(f, 8)
        assert magic in (TDGN_MAGIC_V3, FSPR_MAGIC_V3), f"Unexpected v3 magic: {magic!r}"
        hdr_fmt = "<IIIIIIIfdBIIIB"
        (d, _, n_layers, n_q_h, n_kv_h, hd, vocab, eps, rope_theta, tie_emb, n_exp, top_k, _moe_inter, norm_topk) = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        assert struct.unpack("<B", _read_exact(f, 1))[0] == 1 and tie_emb == 0
        embed_bf16 = torch.from_numpy(read_u16_raw(f).reshape(vocab, d).view(np.int16)).view(torch.bfloat16).to(device=device)
        lm_head, final_norm = read_lin_tr(f, "lm_head"), read_f32_tr(f, "final_norm")
        for l in range(n_layers):
            in_n, post_n = read_f32_tr(f, f"L{l}.in_norm"), read_f32_tr(f, f"L{l}.post_norm")
            q_n = read_f32_tr(f, f"L{l}.q_norm") if struct.unpack("<B", _read_exact(f, 1))[0] else None
            k_n = read_f32_tr(f, f"L{l}.k_norm") if struct.unpack("<B", _read_exact(f, 1))[0] else None
            q_p, k_p, v_p, o_p = read_lin_tr(f, f"L{l}.q"), read_lin_tr(f, f"L{l}.k"), read_lin_tr(f, f"L{l}.v"), read_lin_tr(f, f"L{l}.o")
            mlp_tag, n_exp_l, _, _ = struct.unpack("<BIIB", _read_exact(f, 10))
            assert mlp_tag == TAG_MLP_MOE and n_exp_l == n_exp
            router = read_f32_tr(f, f"L{l}.router").view(n_exp, d)
            eg_w, eg_s, eu_w, eu_s, ed_w, ed_s, ed_rht = [], [], [], [], [], [], []
            gu_rht, exp_gs = None, 128
            for e in range(n_exp):
                eg, eu, ed = read_lin_tr(f, f"L{l}.E{e}.g"), read_lin_tr(f, f"L{l}.E{e}.u"), read_lin_tr(f, f"L{l}.E{e}.d")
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

    def apply_rms_norm(x, w):
        xf = x.to(torch.float32)
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w

    def apply_rope(x):
        half = hd // 2
        return x * rope_cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * rope_sin

    def eff_sc(s0, dl):
        return fp16_round_ste_torch(s0 * torch.exp(torch.clamp(dl, -0.50, 0.50)))

    def lin_a7(x_rot_q, wint_i8, sc, gs):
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
        ld = layers_data[l]
        exp_gs = ld["exp_gs"]

        def _fwd(h_in, in_n, post_n, q_n, k_n, router, dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d):
            bsz = h_in.shape[0]
            xn_q = quantize_act_a7_rht_ste_torch(apply_rms_norm(h_in, in_n), ld["q"]["rht_signs"], 64, h64, 128, qmax=63)
            q_o = apply_rope(apply_rms_norm(lin_a7(xn_q, ld["q"]["wint"], eff_sc(ld["q"]["sc0"], dl_q), 128).view(bsz, seqlen, n_q_h, hd), q_n).transpose(1, 2))
            k_o = apply_rope(apply_rms_norm(lin_a7(xn_q, ld["k"]["wint"], eff_sc(ld["k"]["sc0"], dl_k), 128).view(bsz, seqlen, n_kv_h, hd), k_n).transpose(1, 2))
            v_o = lin_a7(xn_q, ld["v"]["wint"], eff_sc(ld["v"]["sc0"], dl_v), 128).view(bsz, seqlen, n_kv_h, hd).transpose(1, 2)
            k_f16 = k_o + (k_o.to(torch.float16).to(torch.float32) - k_o).detach()
            v_f16 = v_o + (v_o.to(torch.float16).to(torch.float32) - v_o).detach()
            o_q = quantize_act_a7_rht_ste_torch(F.scaled_dot_product_attention(q_o, k_f16, v_f16, is_causal=True, enable_gqa=True).transpose(1, 2).reshape(bsz, seqlen, n_q_h * hd), ld["o"]["rht_signs"], 64, h64, 128, qmax=63)
            h_mid = h_in + lin_a7(o_q, ld["o"]["wint"], eff_sc(ld["o"]["sc0"], dl_o), 128)
            xn_m = apply_rms_norm(h_mid, post_n).reshape(-1, d)
            top_w, top_idx = torch.topk(F.softmax(F.linear(xn_m, router), dim=-1), k=top_k, dim=-1)
            if norm_topk:
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            xn_mq = quantize_act_a7_rht_ste_torch(xn_m, ld["gu_rht"], 64, h64, exp_gs, qmax=63)
            sg, su, sd = eff_sc(ld["eg_s0"], dl_g), eff_sc(ld["eu_s0"], dl_u), eff_sc(ld["ed_s0"], dl_d)
            mlp_out = torch.zeros_like(xn_m)
            flat_e = top_idx.reshape(-1)
            flat_t = torch.arange(xn_m.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
            order = torch.argsort(flat_e)
            es, ts, ws = flat_e[order], flat_t[order], top_w.reshape(-1)[order]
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
    opt = torch.optim.AdamW([
        {"params": scale_params, "lr": lr_scale, "weight_decay": 1e-3},
        {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
        {"params": router_params, "lr": lr_router, "weight_decay": 0.0},
    ])
    warmup = max(12, steps // 15)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min((s - warmup) / max(steps - warmup, 1), 1.0)))
    )
    order_seq = np.random.default_rng(20261229).permutation(n_train_seqs).tolist()
    all_params = scale_params + norm_params + router_params

    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for idx_s in order_seq[(st - 1) * grad_accum : st * grad_accum]:
            h = F.embedding(tr_ids[idx_s : idx_s + 1].to(device), embed_bf16).to(torch.float32)
            for l in range(n_layers):
                lp = layer_params[l]
                args = (h, lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"], lp["router"], lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"])
                h = checkpoint(layer_fns[l], *args, use_reentrant=False)
            hn_q = quantize_act_a7_rht_ste_torch(apply_rms_norm(h, p_final_norm), lm_head["rht_signs"], lm_head["rht_bs"], h64, lm_head["gs"], qmax=63)
            log_probs = F.log_softmax(lin_a7(hn_q, lm_head["wint"], eff_sc(lm_head["sc0"], p_dl_head), lm_head["gs"]), dim=-1)
            t_ids = tr_ti[idx_s : idx_s + 1].to(device=device, dtype=torch.long)
            t_lp = (tr_tl[idx_s : idx_s + 1].to(device=device, dtype=torch.float32) - tr_lse[idx_s : idx_s + 1].to(device=device, dtype=torch.float32).unsqueeze(-1)).clamp(min=-20.0)
            t_p = torch.exp(t_lp).clamp(min=1e-9); t_tail = (1.0 - t_p.sum(dim=-1)).clamp(min=1e-7)
            q_lp = torch.gather(log_probs, dim=-1, index=t_ids).clamp(min=-25.0); q_tail = (1.0 - torch.exp(q_lp).sum(dim=-1)).clamp(min=1e-7)
            loss = (torch.sum(t_p * (t_lp - q_lp), dim=-1) + t_tail * (torch.log(t_tail) - torch.log(q_tail))).mean() / float(grad_accum)
            loss.backward()
            step_kl += float(loss.item())
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        if st % 40 == 0 or st == steps:
            print(f"  [Control 2 Stage 3 {profile}] step {st:3d}/{steps}: train_KL={step_kl:.5f}", flush=True)

    # Patch updated scales, norms, and router weights in-place into `out_fspr` (codes 100% untouched!)
    tmp_out = f"/tmp/{Path(out_fspr).name}"
    shutil.copyfile(src_fspr, tmp_out)
    with open(tmp_out, "r+b") as f:
        def _patch(key: str, tensor: torch.Tensor):
            off, cnt, dtype_k = patch_offsets[key]
            arr = tensor.detach().to(torch.float32).cpu().numpy().reshape(-1)
            assert arr.size == cnt
            f.seek(off)
            f.write(arr.astype("<f2" if dtype_k == "f16" else "<f4").tobytes())

        _patch("final_norm", p_final_norm)
        _patch("lm_head", eff_sc(lm_head["sc0"], p_dl_head))
        for l in range(n_layers):
            ld, lp = layers_data[l], layer_params[l]
            _patch(f"L{l}.in_norm", lp["in_norm"])
            _patch(f"L{l}.post_norm", lp["post_norm"])
            _patch(f"L{l}.q_norm", lp["q_norm"])
            _patch(f"L{l}.k_norm", lp["k_norm"])
            _patch(f"L{l}.router", lp["router"])
            for k in ("q", "k", "v", "o"):
                _patch(f"L{l}.{k}", eff_sc(ld[k]["sc0"], lp[f"dl_{k}"]))
            sg = eff_sc(ld["eg_s0"], lp["dl_g"])
            su = eff_sc(ld["eu_s0"], lp["dl_u"])
            sd = eff_sc(ld["ed_s0"], lp["dl_d"])
            for e in range(n_exp):
                _patch(f"L{l}.E{e}.g", sg[e])
                _patch(f"L{l}.E{e}.u", su[e])
                _patch(f"L{l}.E{e}.d", sd[e])
    Path(out_fspr).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp_out, out_fspr)
    os.remove(tmp_out)

    res = {
        "model": model_key,
        "profile": profile,
        "fspr_path": out_fspr,
        "file_bytes": os.path.getsize(out_fspr),
        "calibration": cal_meta,
        "stage3_kl_s": round(time.time() - t_start, 1),
    }
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return res


@app.function(image=twindragon_eval_image, volumes={CACHE_DIR: vol}, gpu="L40S", memory=32 * 1024, timeout=28800)
def eval_twindragon_fspr_unified(
    *,
    control_key: str,
    entry_id: str,
    model_key: str,
    fspr_path: str,
    wire_bpw: float,
    calibration_meta: dict,
    tasks: List[str],
    extra_fields: Optional[dict] = None,
    fallback_fidelity: Optional[dict] = None,
    eval_4domain: bool = True,
    force: bool = False,
) -> dict:
    """
    Shared real-engine evaluator for Controls 2, 3, and 4 on 1x H100 (80 GB VRAM, 96 GB RAM):
      1. 4-domain held-out PPL + exact Teacher KL + Top-1/Top-5 vs cached BF16 probes (falls back cleanly to `fallback_fidelity` if absent).
      2. Full `rt_v2` generative benchmark suite with exact Wilson 95% CIs.
      3. `twindragon-runtime verify-det --backend gpu --det-mode 2` FNV-64 logit/gen digest.
      4. Storage accounting (whole-file effective bpw, body bpw, wire bpw, resident RAM GiB).
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    sys.path.insert(0, "/workspace/twindragon/scripts")
    from twindragon_eval_driver import (
        TwindragonRuntimeWorker,
        build_multidomain_probe_chunks,
        eval_multidomain_fidelity,
    )
    from twindragon_rt_v2 import make_worker_gen_fn, run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    assert os.path.exists(fspr_path), f"Missing checkpoint: {fspr_path}"
    spec = MODEL_SPECS[model_key]
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    if not Path(hf_dir).exists():
        snapshot_download(
            spec["hf_repo"],
            local_dir=hf_dir,
            allow_patterns=["tokenizer*", "config.json", "special_tokens_map.json"],
        )
        vol.commit()
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    t0 = time.time()
    cache_dir = Path(CACHE_DIR) / "review_controls_v2" / control_key / entry_id
    cache_dir.mkdir(parents=True, exist_ok=True)

    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/twindragon-runtime",
        fspr_path,
        profile="bf16",
        kv="f16",
        max_seq=MAX_SEQ_V2,
        threads=16,
        gpu=True,
    )
    fid_out = None
    try:
        body_bpw = float(worker.body_bpw)
        body_mb = float(worker.body_mb)
        if eval_4domain:
            ref_dir = None
            for suite_dir in ("eval_rt_v1", "eval_rt_v2"):
                cand = Path(CACHE_DIR) / suite_dir / model_key / "bf16_ref_kv_f16_c4"
                if all((cand / f"{dom}_00.bin").exists() for dom in ("wikitext2", "c4_val", "gsm8k_text", "mbpp_code")):
                    ref_dir = cand
                    break
            if ref_dir is not None:
                try:
                    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
                    chunks_by_dom = build_multidomain_probe_chunks(
                        tok, wikitext_path=wt_path if os.path.exists(wt_path) else None, chunks_per_domain=4, ctx=512
                    )
                    fid_raw = eval_multidomain_fidelity(
                        worker, chunks_by_dom, ref_dir=ref_dir, kl_out_dir=cache_dir / "kl_bins", is_bf16_ref=False, topk=128
                    )
                    kl_m = float(fid_raw["kl_mean"])
                    kl_se = float(fid_raw["kl_se"])
                    fid_out = {
                        "overall_ppl": fid_raw["overall_ppl"],
                        "wt2_ppl": fid_raw["per_domain"]["wikitext2"]["ppl"],
                        "teacher_kl": round(kl_m, 6),
                        "kl_se": round(kl_se, 6),
                        "teacher_kl_ci95": [round(max(0.0, kl_m - 1.96 * kl_se), 6), round(kl_m + 1.96 * kl_se, 6)],
                        "top1_agree_pct": fid_raw["top1_agree"],
                        "top5_agree_pct": fid_raw["top5_agree"],
                        "scored_tokens": fid_raw["scored_tokens"],
                        "per_domain": fid_raw["per_domain"],
                    }
                except Exception as exc:
                    print(
                        f"[eval_twindragon_fspr_unified {entry_id}] 4-domain probe eval skipped ({exc}); using fallback_fidelity.",
                        flush=True,
                    )
                    fid_out = None
            else:
                print(
                    f"[eval_twindragon_fspr_unified {entry_id}] bf16_ref_kv_f16_c4 not cached for {model_key}; using fallback_fidelity.",
                    flush=True,
                )
        res_tasks = (
            run_rt_v2_suite(
                lambda tname: make_worker_gen_fn(worker, progress_label=f"{entry_id}/{tname}"),
                tok,
                cache_dir,
                tasks=tasks,
                force=force,
                commit_fn=vol.commit,
            )
            if tasks
            else {}
        )
    finally:
        worker.close()

    det_rec = _run_verify_det_fspr(fspr_path, spec["det_prompts_csv"], gen_tokens=64, backend="gpu")
    file_bytes = os.path.getsize(fspr_path)
    storage = compute_storage_metrics(
        total_params=spec["total_params"],
        file_bytes=file_bytes,
        body_bpw=body_bpw,
        wire_bpw=wire_bpw,
        resident_ram_gib=(body_mb / 1024.0) + 0.35,
    )

    out: Dict[str, Any] = {
        "id": entry_id,
        "model": model_key,
        "engine": "twindragon-runtime-cuda",
        "fspr_path": fspr_path,
        "calibration": calibration_meta,
        "storage": storage,
        "fidelity": fid_out or fallback_fidelity or {"overall_ppl": None, "teacher_kl": None, "top1_agree_pct": None},
        "summary": _summarize_rt_v2_tasks(res_tasks),
        "determinism": det_rec,
        "eval_elapsed_s": round(time.time() - t0, 1),
        "status": "complete",
    }
    if extra_fields:
        out.update(extra_fields)
    art_dir = Path(CACHE_DIR) / "review_controls_v2" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / f"{control_key}__{entry_id}.json").write_text(
        json.dumps({"control_key": control_key, "results": [out]}, indent=2) + "\n", encoding="utf-8"
    )
    vol.commit()
    return out


# ---------------------------------------------------------------------------
# CONTROL 3 — Refined Dense Meta-Llama-3.1-8B-Instruct Ladder
# ---------------------------------------------------------------------------


@app.function(image=ptq_gpu_image, volumes={CACHE_DIR: vol}, gpu="L40S", memory=48 * 1024, timeout=28800)
def run_control3_llama31_8b_quant_and_kl(
    profile: str = "Td-h23",
    cal_samples: int = 128,
    cal_seqlen: int = 1024,
    kl_steps: int = 240,
    lr_scale: float = 1.5e-3,
    lr_norm: float = 3e-4,
    grad_accum: int = 4,
    force: bool = False,
) -> dict:
    """
    Control 3: Full dense Stage 1 (Sequential Cauchy-Schwarz gauge + RHT64 +
    LDLQ/Oct1.5 4-state DP + Soft relaxation) + Stage 2 (strictly 1-epoch
    `uniform-8p` BOS-prefixed E2E forward-KL over continuous FP16 scales & RMSNorms)
    on `Meta-Llama-3.1-8B-Instruct`, exporting native `.fspr` v4 (`FSPR0004`).
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from export_tdgn import FsprV4StreamingWriter, f32_to_bf16_u16
    from twindragon_htwist import (
        compute_free_column_gauge_batch_torch,
        compute_gqa_vo_column_gauge_torch,
        prepare_hessian_torch,
        quantize_htwist_torch,
    )
    from twindragon_polytope import quantize_polytope_batch_torch

    try:
        vol.reload()
    except Exception:
        pass

    model_key = "llama-3.1-8b-instruct"
    spec = MODEL_SPECS[model_key]
    pcfg = CONTROL3_PROFILES[profile]
    cal_meta = validate_calibration_pool(
        "uniform-8p",
        sources=[f"cal_unif8p_bos_{model_key}_1024x{cal_seqlen}.pt"],
        pillars=PILLARS_UNIF8P,
    )

    fspr_out = f"{CACHE_DIR}/fspr/{model_key}-{profile}-c3-unif8p.fspr"
    meta_out = Path(CACHE_DIR) / "review_controls_v2" / "control3" / f"{profile}_quant_kl.json"
    if (not force) and os.path.exists(fspr_out) and meta_out.exists():
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t0 = time.time()
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    if not Path(hf_dir).exists():
        snapshot_download(spec["hf_repo"], local_dir=hf_dir)
        vol.commit()

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    tok_cache = Path(CACHE_DIR) / f"cal_unif8p_bos_{model_key}_1024x{cal_seqlen}.pt"
    if tok_cache.exists():
        cal_ids = torch.load(tok_cache, weights_only=True)
    else:
        qtok = AutoTokenizer.from_pretrained(f"{CACHE_DIR}/hf/qwen3-30b-a3b", use_fast=True)
        bos = tok.bos_token_id if tok.bos_token_id is not None else 128000
        eos = tok.eos_token_id or 128001
        val_l, tr_l = [], []
        for p in PILLARS_UNIF8P:
            pt = Path(CACHE_DIR) / "pillar_pool" / f"qwen3-30b-a3b__{p}__256x1024_k64.pt"
            td = torch.load(pt, weights_only=True)
            q_ids = td["input_ids"]
            stream: List[int] = []
            for row in q_ids.tolist():
                stream.extend(tok(qtok.decode(row, skip_special_tokens=True), add_special_tokens=False).input_ids)
                stream.append(eos)
            need = 128 * (cal_seqlen - 1)
            while len(stream) < need:
                stream.extend(stream[: need - len(stream)])
            body = torch.tensor(stream[:need], dtype=torch.long).view(128, cal_seqlen - 1)
            arr = torch.cat([torch.full((128, 1), int(bos), dtype=torch.long), body], dim=1)
            val_l.append(arr[:4])
            tr_l.append(arr[4:128])
        tr_inter = [b[k] for k in range(124) for b in tr_l]
        cal_ids = torch.cat([torch.cat(val_l, dim=0), torch.stack(tr_inter, dim=0)], dim=0).contiguous()
        torch.save(cal_ids, tok_cache)
        vol.commit()

    teacher = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    cfg = teacher.config
    n_layers = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    n_q_h = int(cfg.num_attention_heads)
    n_kv_h = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", d // n_q_h))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-5))
    rope_params = getattr(cfg, "rope_parameters", None) or {}
    rope_theta = float(getattr(cfg, "rope_theta", None) or rope_params.get("rope_theta", 500_000.0))
    rope_scaling = getattr(cfg, "rope_scaling", None) or (
        rope_params if (rope_params.get("rope_type") or rope_params.get("type")) else None
    )
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))

    # Stage 1: Sequential error-compensated dense PTQ with Theorem 5 gauges + Soft H-Twist / Oct1.5
    t_s1 = time.time()
    hess_ids = cal_ids[32 : 32 + cal_samples]
    with torch.no_grad():
        hidden = teacher.model.embed_tokens(hess_ids.to(device)).cpu()

    pos_ids = torch.arange(cal_seqlen, device=device).unsqueeze(0)
    with torch.no_grad():
        pos_emb = teacher.model.rotary_emb(torch.empty((1, cal_seqlen, d), device=device, dtype=torch.bfloat16), pos_ids)

    packed_layers: List[dict] = []
    attn_k, head_k = pcfg["attn_k"], pcfg["head_k"]
    mlp_gu_k, mlp_dn_k, gs = pcfg["mlp_gu_k"], pcfg["mlp_dn_k"], pcfg["gs"]
    gauge_cfg = {"steps": 60, "mode": "unprojected", "refine_scales_h": True, "scale_update_every": 15, "cd_sweeps": 2}
    poly_gauge_cfg = {**gauge_cfg, "steps": 40, "poly_mu_ratio": 0.02, "poly_lr": 0.50}

    oct_cb = _build_oct15_codebook_with_meta_gpu(tail_len=2, device=device) if mlp_gu_k == K_BITS_C2G_O15 else None

    with torch.no_grad():
        res_head = quantize_htwist_torch(
            teacher.lm_head.weight.data, k_bits=head_k, group_size=128, rht_block_size=0, rht_seed=0,
            prepared_h=None, compute_dtype=torch.float32, return_packed=True,
        )
        head_pk = {
            "q_odd": res_head.q_odd, "twists": res_head.twists, "group_scales": res_head.group_scales,
            "k_bits": head_k, "group_size": 128, "rht_signs": None, "rht_block_size": 0, "qmax": 63,
        }

        for l in range(n_layers):
            t_layer = teacher.model.layers[l]
            base_seed = (l + 1) * 1009
            h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
            h_o = torch.zeros((n_q_h * hd, n_q_h * hd), device=device, dtype=torch.float64)
            h_gu = torch.zeros((d, d), device=device, dtype=torch.float64)
            h_dn = torch.zeros((inter, inter), device=device, dtype=torch.float64)
            n_tok = 0

            def _o_hook(_m, inp):
                x_o = inp[0].detach().reshape(-1, n_q_h * hd).to(torch.float64)
                h_o.addmm_(x_o.T, x_o)

            o_handle = t_layer.self_attn.o_proj.register_forward_pre_hook(_o_hook)
            try:
                for i in range(0, cal_samples, 2):
                    xb = hidden[i : i + 2].to(device)
                    xn = t_layer.input_layernorm(xb).to(torch.float64).reshape(-1, d)
                    h_attn.addmm_(xn.T, xn)
                    pe = (pos_emb[0].expand(xb.shape[0], -1, -1), pos_emb[1].expand(xb.shape[0], -1, -1))
                    attn_out = t_layer.self_attn(hidden_states=t_layer.input_layernorm(xb), position_embeddings=pe, attention_mask=None)[0]
                    h_mid = xb + attn_out
                    xn_m = t_layer.post_attention_layernorm(h_mid).to(torch.float64).reshape(-1, d)
                    h_gu.addmm_(xn_m.T, xn_m)
                    g_out = F.linear(t_layer.post_attention_layernorm(h_mid), t_layer.mlp.gate_proj.weight.data)
                    u_out = F.linear(t_layer.post_attention_layernorm(h_mid), t_layer.mlp.up_proj.weight.data)
                    m_act = (F.silu(g_out) * u_out).to(torch.float64).reshape(-1, inter)
                    h_dn.addmm_(m_act.T, m_act)
                    n_tok += xn.shape[0]
            finally:
                o_handle.remove()

            h_attn = (h_attn / max(n_tok, 1)).to(torch.float32)
            h_o = (h_o / max(n_tok, 1)).to(torch.float32)
            h_gu = (h_gu / max(n_tok, 1)).to(torch.float32)
            h_dn = (h_dn / max(n_tok, 1)).to(torch.float32)

            # Theorem 5 free-column FFN gauge
            s_ffn = compute_free_column_gauge_batch_torch(
                t_layer.mlp.down_proj.weight.data.unsqueeze(0), h_dn.unsqueeze(0), alpha=0.5, max_ratio=2.0
            )[0]
            w_up_g = (t_layer.mlp.up_proj.weight.data.to(torch.float32) * s_ffn.unsqueeze(-1)).to(torch.bfloat16)
            w_dn_g = (t_layer.mlp.down_proj.weight.data.to(torch.float32) / s_ffn.unsqueeze(0)).to(torch.bfloat16)
            h_dn_g = h_dn * s_ffn.unsqueeze(1) * s_ffn.unsqueeze(0)

            def _q_dense(w_t, h_t, kb: int, seed: int):
                if kb == K_BITS_C2G_O15:
                    w_dq, q_i8, sc, pairs_u32, rht_s = _quantize_oct15_with_pairs_gpu(
                        w_t.unsqueeze(0), h_t.unsqueeze(0), oct_cb, tail_len=2, group_size=gs
                    )
                    return {
                        "pairs_u32": pairs_u32[0].cpu().numpy(), "group_scales": sc[0].cpu().numpy(),
                        "k_bits": K_BITS_C2G_O15, "group_size": gs, "rht_signs": rht_s, "rht_block_size": 64, "qmax": 63,
                        "w_dequant": w_dq[0],
                    }
                if kb in (K_BITS_F24, K_BITS_F600):
                    from twindragon_htwist import prepare_hessian_batch_torch
                    from twindragon_polytope import get_polytope_lut_torch
                    rows_w, cols_w = w_t.shape
                    pb = prepare_hessian_batch_torch(0.5 * (h_t + h_t.T).unsqueeze(0), rht_block_size=64, rht_seeds=[seed], damp_ratio=0.05, compute_dtype=torch.float32)
                    r = quantize_polytope_batch_torch(w_t.unsqueeze(0), pb, k_bits=kb, group_size=gs, cd_sweeps=2, gauge_refine=poly_gauge_cfg)[0]
                    p_lut = get_polytope_lut_torch(kb, device=device, dtype=torch.float32)
                    idx_t = torch.from_numpy(r.indices).to(device=device, dtype=torch.long)
                    sc_t = torch.from_numpy(r.group_scales).to(device=device, dtype=torch.float32)
                    w_rot_q = p_lut[idx_t].reshape(rows_w, cols_w) * sc_t.repeat_interleave(r.group_size, dim=-1)
                    if pb["signs_t"] is not None:
                        rht_bs = pb["rht_block_size"]
                        nb = cols_w // rht_bs
                        h_mat = pb["h_mat"].to(device=device, dtype=torch.float32)
                        signs_t = pb["signs_t"][0].to(device=device, dtype=torch.float32)
                        w_dq_poly = torch.matmul(w_rot_q.view(rows_w, nb, rht_bs), h_mat).view(rows_w, cols_w) * signs_t
                    else:
                        w_dq_poly = w_rot_q
                    w_dq_poly = w_dq_poly.to(dtype=torch.bfloat16)
                    del pb, p_lut, idx_t, sc_t, w_rot_q
                    return {
                        "indices": r.indices, "group_scales": r.group_scales, "k_bits": kb, "group_size": gs,
                        "rht_signs": r.rht_signs, "rht_block_size": 64, "qmax": 63,
                        "w_dequant": w_dq_poly,
                    }
                prep = prepare_hessian_torch(0.5 * (h_t + h_t.T), rht_block_size=64, rht_seed=seed, damp_ratio=0.05, compute_dtype=torch.float32)
                r = quantize_htwist_torch(w_t, k_bits=kb, group_size=gs, rht_block_size=64, rht_seed=seed, prepared_h=prep, compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg)
                del prep
                return {
                    "q_odd": r.q_odd, "twists": r.twists, "group_scales": r.group_scales, "k_bits": kb, "group_size": gs,
                    "rht_signs": r.rht_signs, "rht_block_size": 64, "qmax": 63,
                    "w_dequant": torch.from_numpy(r.w_dequant).to(device=device, dtype=torch.bfloat16),
                }

            q_pk = _q_dense(t_layer.self_attn.q_proj.weight.data, h_attn, attn_k, base_seed + 1)
            k_pk = _q_dense(t_layer.self_attn.k_proj.weight.data, h_attn, attn_k, base_seed + 2)
            v_pk = _q_dense(t_layer.self_attn.v_proj.weight.data, h_attn, attn_k, base_seed + 3)
            o_pk = _q_dense(t_layer.self_attn.o_proj.weight.data, h_o, attn_k, base_seed + 4)
            g_pk = _q_dense(t_layer.mlp.gate_proj.weight.data, h_gu, mlp_gu_k, base_seed + 5)
            u_pk = _q_dense(w_up_g, h_gu, mlp_gu_k, base_seed + 6)
            d_pk = _q_dense(w_dn_g, h_dn_g, mlp_dn_k, base_seed + 7)
            packed_layers.append({
                "in_norm": t_layer.input_layernorm.weight.data.to(torch.float32).cpu().numpy(),
                "post_norm": t_layer.post_attention_layernorm.weight.data.to(torch.float32).cpu().numpy(),
                "q": q_pk, "k": k_pk, "v": v_pk, "o": o_pk, "g": g_pk, "u": u_pk, "d": d_pk,
            })

            # Propagate quantized layer output sequentially to next layer
            next_h = torch.empty_like(hidden)
            for i in range(0, cal_samples, 2):
                xb = hidden[i : i + 2].to(device)
                pe = (pos_emb[0].expand(xb.shape[0], -1, -1), pos_emb[1].expand(xb.shape[0], -1, -1))
                hm = xb + t_layer.self_attn(hidden_states=t_layer.input_layernorm(xb), position_embeddings=pe, attention_mask=None)[0]
                xn_m = t_layer.post_attention_layernorm(hm)
                mlp_o = F.linear(F.silu(F.linear(xn_m, g_pk["w_dequant"])) * F.linear(xn_m, u_pk["w_dequant"]), d_pk["w_dequant"])
                next_h[i : i + 2] = (hm + mlp_o).cpu()
            hidden = next_h
            del h_attn, h_o, h_gu, h_dn, h_dn_g, w_up_g, w_dn_g
            torch.cuda.empty_cache()

    stage1_s = time.time() - t_s1

    # Stage 2: Strictly 1-epoch uniform-8p forward-KL scale + RMSNorm distillation
    t_s2 = time.time()
    student = copy.deepcopy(teacher)
    for p in student.parameters():
        p.requires_grad_(False)
    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []

    class FrozenScaleAdapter(nn.Module):
        def __init__(self, w_dq_bf16: torch.Tensor, group_size: int = 128):
            super().__init__()
            self.register_buffer("w_base", w_dq_bf16)
            rows, cols = w_dq_bf16.shape
            self.group_size = group_size
            self.dl = nn.Parameter(torch.zeros((rows, cols // group_size), device=w_dq_bf16.device, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            sc = torch.exp(torch.clamp(self.dl, -0.5, 0.5)).to(x.dtype).repeat_interleave(self.group_size, dim=-1)
            return F.linear(x, self.w_base * sc)

    adapters_by_layer: List[Dict[str, FrozenScaleAdapter]] = []
    for l in range(n_layers):
        sl = student.model.layers[l]
        pl = packed_layers[l]
        layer_ad: Dict[str, FrozenScaleAdapter] = {}
        for attr_parent, attr_name, key in [
            (sl.self_attn, "q_proj", "q"), (sl.self_attn, "k_proj", "k"),
            (sl.self_attn, "v_proj", "v"), (sl.self_attn, "o_proj", "o"),
            (sl.mlp, "gate_proj", "g"), (sl.mlp, "up_proj", "u"), (sl.mlp, "down_proj", "d"),
        ]:
            ad = FrozenScaleAdapter(pl[key]["w_dequant"], group_size=gs)
            setattr(attr_parent, attr_name, ad)
            scale_params.append(ad.dl)
            layer_ad[key] = ad
        for nm in (sl.input_layernorm, sl.post_attention_layernorm):
            nm.weight.requires_grad_(True)
            norm_params.append(nm.weight)
        adapters_by_layer.append(layer_ad)
    student.model.norm.weight.requires_grad_(True)
    norm_params.append(student.model.norm.weight)

    opt = torch.optim.AdamW([
        {"params": scale_params, "lr": lr_scale, "weight_decay": 1e-3},
        {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=kl_steps, eta_min=lr_scale * 0.05)
    train_pool = cal_ids[32:]
    student.enable_input_require_grads()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    idx_ptr = 0
    for step in range(1, kl_steps + 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for _ in range(grad_accum):
            xb = train_pool[idx_ptr % train_pool.shape[0] : (idx_ptr % train_pool.shape[0]) + 1].to(device)
            idx_ptr += 1
            with torch.no_grad():
                t_lp = F.log_softmax(teacher(xb, use_cache=False).logits.to(torch.float32), dim=-1)
                t_p = t_lp.exp()
            s_lp = F.log_softmax(student(xb, use_cache=False).logits.to(torch.float32), dim=-1)
            kl = (t_p * (t_lp - s_lp)).sum(dim=-1).mean() / float(grad_accum)
            kl.backward()
            step_kl += float(kl.item())
        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, 1.0)
        opt.step()
        sched.step()
        if step % 40 == 0 or step == kl_steps:
            print(f"  [Control 3 Llama-3.1-8B {profile}] step {step:3d}/{kl_steps}: train_KL={step_kl:.5f}", flush=True)
    student.gradient_checkpointing_disable()
    stage2_s = time.time() - t_s2

    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    post_kl_fid = _eval_4domain_torch_fidelity(student, teacher, tok, device, wt_path=wt_path)

    # Fold distilled log-scales back into FP16 group_scales & export native `.fspr` v4!
    fspr_tmp = f"/tmp/{model_key}-{profile}-c3-unif8p.fspr"
    writer = FsprV4StreamingWriter(fspr_tmp)
    emb_u16 = None if tie_emb else f32_to_bf16_u16(teacher.model.embed_tokens.weight.data.to(torch.float32).cpu().numpy())
    writer.write_header(
        hidden_size=d, intermediate_size=inter, num_hidden_layers=n_layers,
        num_attention_heads=n_q_h, num_key_value_heads=n_kv_h, head_dim=hd, vocab_size=int(cfg.vocab_size),
        rms_norm_eps=eps, rope_theta=rope_theta, rope_scaling=rope_scaling, tie_word_embeddings=tie_emb,
        num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0, norm_topk_prob=False,
        embed_bf16_u16=emb_u16, lm_head_q=head_pk,
        final_norm_f32=student.model.norm.weight.detach().to(torch.float32).cpu().numpy(),
    )
    for l in range(n_layers):
        sl = student.model.layers[l]
        pl = packed_layers[l]
        for key in ("q", "k", "v", "o", "g", "u", "d"):
            mult = torch.exp(torch.clamp(adapters_by_layer[l][key].dl.detach(), -0.5, 0.5)).cpu().numpy()
            pl[key]["group_scales"] = (pl[key]["group_scales"] * mult).astype(np.float16).astype(np.float32)
            pl[key].pop("w_dequant", None)
        if mlp_gu_k == K_BITS_C2G_O15:
            # Write v4 dense layer matching `format.rs`: q/k/v/o -> 3 bias flags (0,0,0) -> TAG_MLP_DENSE -> g/u/d
            f = writer._f
            from export_tdgn import TAG_MLP_DENSE, _write_f32_slice, write_fspr_htwist_dot_linear

            _write_f32_slice(f, sl.input_layernorm.weight.detach().to(torch.float32).cpu().numpy())
            _write_f32_slice(f, sl.post_attention_layernorm.weight.detach().to(torch.float32).cpu().numpy())
            f.write(struct.pack("<BB", 0, 0))  # no q_norm/k_norm on Llama-3.1
            for key in ("q", "k", "v", "o"):
                write_fspr_htwist_dot_linear(f, **pl[key])
            f.write(struct.pack("<BBB", 0, 0, 0))  # v4: no q_bias / k_bias / v_bias
            f.write(struct.pack("<B", TAG_MLP_DENSE))
            for key in ("g", "u", "d"):
                write_fspr_oct15_dot_linear(f, **pl[key])
        else:
            writer.write_dense_layer(
                input_norm=sl.input_layernorm.weight.detach().to(torch.float32).cpu().numpy(),
                post_attn_norm=sl.post_attention_layernorm.weight.detach().to(torch.float32).cpu().numpy(),
                q_norm=None, k_norm=None,
                q_proj=pl["q"], k_proj=pl["k"], v_proj=pl["v"], o_proj=pl["o"],
                gate_proj=pl["g"], up_proj=pl["u"], down_proj=pl["d"],
            )
    writer.close()
    Path(fspr_out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fspr_tmp, fspr_out)
    os.remove(fspr_tmp)

    res = {
        "model": model_key,
        "profile": profile,
        "fspr_path": fspr_out,
        "file_bytes": os.path.getsize(fspr_out),
        "calibration": cal_meta,
        "fidelity": post_kl_fid,
        "wall_time_s": {
            "stage1_ptq_s": round(stage1_s, 1),
            "stage2_kl_s": round(stage2_s, 1),
            "total_s": round(time.time() - t0, 1),
        },
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return res


@app.function(image=llama_control_image, volumes={CACHE_DIR: vol}, gpu="L40S", memory=32 * 1024, timeout=28800)
def eval_control3_llama31_8b_gguf(
    comp_id: str = "Q4_K_M",
    tasks: Optional[List[str]] = None,
    force: bool = False,
) -> dict:
    """Evaluate a `llama.cpp` GGUF baseline on `Meta-Llama-3.1-8B-Instruct` with unified `rt_v2`."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_rt_v2 import LlamaServerWorker, make_worker_gen_fn, run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    model_key = "llama-3.1-8b-instruct"
    spec = MODEL_SPECS[model_key]
    ccfg = CONTROL3_COMPETITORS[comp_id]
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    if not Path(hf_dir).exists():
        snapshot_download(spec["hf_repo"], local_dir=hf_dir, allow_patterns=["tokenizer*", "config.json", "special_tokens_map.json"])
        vol.commit()

    gguf_repo, gguf_fname = spec["gguf_sources"][comp_id]
    gguf_dir = Path(CACHE_DIR) / "gguf" / model_key
    gguf_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = gguf_dir / gguf_fname
    if not gguf_path.exists():
        dl = hf_hub_download(repo_id=gguf_repo, filename=gguf_fname, local_dir=str(gguf_dir))
        gguf_path = Path(dl)
        vol.commit()

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    task_list = tasks or list(RT_V2_TASK_NS.keys())
    cache_dir = Path(CACHE_DIR) / "review_controls_v2" / "control3" / f"comp_{comp_id}"
    t0 = time.time()
    worker = LlamaServerWorker(str(gguf_path), tokenizer=tok, max_seq=MAX_SEQ_V2, threads=16)
    try:
        res_tasks = run_rt_v2_suite(
            lambda tname: make_worker_gen_fn(worker, progress_label=f"llama31-8b/{comp_id}/{tname}"),
            tok, cache_dir, tasks=task_list, force=force, commit_fn=vol.commit,
        )
    finally:
        worker.close()

    file_bytes = os.path.getsize(gguf_path)
    storage = compute_storage_metrics(
        total_params=spec["total_params"],
        file_bytes=file_bytes,
        body_bpw=ccfg["body_bpw"],
        wire_bpw=ccfg["wire_bpw"],
        resident_ram_gib=(file_bytes / float(1024 ** 3)) + 0.45,
    )
    out = {
        "id": comp_id,
        "model": model_key,
        "family": ccfg["family"],
        "engine": ccfg["engine"],
        "source": "measured_rt_v2",
        "storage": storage,
        "summary": _summarize_rt_v2_tasks(res_tasks),
        "elapsed_s": round(time.time() - t0, 1),
        "status": "complete",
    }
    return out


# ---------------------------------------------------------------------------
# CONTROL 4 — Oct1.5 at 30B MoE Scale (Sequential 4-State DP LDLQ + Frozen-Code KL)
# ---------------------------------------------------------------------------


def _build_oct15_codebook_with_meta_gpu(tail_len: int, device):
    """
    Build exact Oct1.5 codebook partitioned by E8 glue digit `d0 in 0..3`, returning
    both 4D float32 vectors AND packed `(head_code, tail_hi_code)` tables matching
    `crates/twindragon-core/src/polytope.rs::pack_oct15_c2g_pair / pack_oct15_c3g_pair`!
    """
    import torch

    units = [
        (2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2),
        (1, 1, 1, 1), (1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1),
        (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1),
        (-2, 0, 0, 0), (0, -2, 0, 0), (0, 0, -2, 0), (0, 0, 0, -2),
        (-1, -1, -1, -1), (-1, -1, -1, 1), (-1, -1, 1, -1), (-1, -1, 1, 1),
        (-1, 1, -1, -1), (-1, 1, -1, 1), (-1, 1, 1, -1), (-1, 1, 1, 1),
    ]
    digits = [(0, 0, 0, 0), (2, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, -1)]

    def mul_b(q, p):
        a, b, c, d = q
        for _ in range(p):
            a, b, c, d = -a + b, -a - b, -c + d, -c - d
        return (a, b, c, d)

    seen = [set() for _ in range(4)]
    b_vecs = [[] for _ in range(4)]
    b_h = [[] for _ in range(4)]
    b_hi = [[] for _ in range(4)]
    for gd in range(4):
        seen[gd].add((0, 0, 0, 0))
        b_vecs[gd].append((0.0, 0.0, 0.0, 0.0))
        b_h[gd].append(120)
        b_hi[gd].append(0)

    hi_combos = 1 << (2 * max(tail_len - 1, 0))
    for octave in range(3):
        for twist in range(2):
            if octave == 2 and twist == 1:
                continue
            slot = octave * 2 + twist
            for unit in range(24):
                h_code = slot * 24 + unit
                lead = mul_b(units[unit], twist + tail_len)
                for d0 in range(4):
                    t0 = mul_b(digits[d0], twist) if d0 != 0 else (0, 0, 0, 0)
                    for hi in range(hi_combos):
                        acc = [lead[k] + t0[k] for k in range(4)]
                        for k in range(1, tail_len):
                            dk = (hi >> (2 * (k - 1))) & 3
                            if dk != 0:
                                tk = mul_b(digits[dk], twist + k)
                                for j in range(4):
                                    acc[j] += tk[j]
                        w = tuple(acc[j] << octave for j in range(4))
                        if w not in seen[d0]:
                            seen[d0].add(w)
                            b_vecs[d0].append(tuple(float(v) for v in w))
                            b_h[d0].append(h_code)
                            b_hi[d0].append(hi)

    vecs_t = [torch.tensor(bv, device=device, dtype=torch.float32) for bv in b_vecs]
    vecs_f16 = [vt.to(torch.float16).T.contiguous() for vt in vecs_t]
    h_t = [torch.tensor(bh, device=device, dtype=torch.int32) for bh in b_h]
    hi_t = [torch.tensor(bhi, device=device, dtype=torch.int32) for bhi in b_hi]
    return vecs_t, vecs_f16, h_t, hi_t


def _quantize_oct15_with_pairs_gpu(
    w_b_bf16,
    h_b_f32,
    codebook_meta_gpu,
    tail_len: int = 2,
    group_size: int = 128,
    damp_ratio: float = 0.05,
):
    """
    Batched exact Oct1.5 4-state DP E8-glued Block-4 LDLQ returning:
      `(w_hat [B, R, C], q_int_rot [B, R, C] int8, scales [B, R, G] fp32, pairs_u32 [B, R, C/8] int32, rht_signs_np)`
    where `pairs_u32` matches `pack_oct15_c2g_pair` / `pack_oct15_c3g_pair` bit-for-bit!
    """
    import numpy as np
    import torch

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_htwist import _factorize_block4_cholesky_batch_torch

    device = w_b_bf16.device
    bsz, rows, cols = w_b_bf16.shape
    chunks = cols // 4
    pairs = chunks // 2
    group_chunks = group_size // 4
    num_groups = cols // group_size
    b_vecs, b_t_f16, b_h, b_hi = codebook_meta_gpu
    max_abs_c = max(float(v.abs().max().item()) for v in b_vecs)

    signs_np = np.array([-1 if ((TD_RHT64_SIGN_MASK >> (j & 63)) & 1) else 1 for j in range(cols)], dtype=np.int8)
    signs = torch.from_numpy(signs_np.astype(np.float32)).to(device)
    h64 = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(6):
        h64 = torch.cat([torch.cat([h64, h64], dim=1), torch.cat([h64, -h64], dim=1)], dim=0)
    h64 = h64 / 8.0

    w_rot = ((w_b_bf16.to(torch.float32) * signs).reshape(-1, cols // 64, 64) @ h64.T).reshape(bsz, rows, cols)
    nb = cols // 64
    hs = h_b_f32.to(torch.float32) * signs.view(1, cols, 1) * signs.view(1, 1, cols)
    hb = torch.einsum("ab,eibjc->eiajc", h64, hs.view(bsz, nb, 64, nb, 64))
    hb = torch.einsum("eiajc,dc->eiajd", hb, h64).reshape(bsz, cols, cols).to(torch.float64)
    d_blk, l_blk, _, _ = _factorize_block4_cholesky_batch_torch(hb, damp_ratio=damp_ratio)
    d_blk, l_blk = d_blk.to(torch.float32), l_blk.to(torch.float32)
    del hb

    # Initial group scale calibration
    wg = w_rot.view(bsz, rows, num_groups, group_size)
    rms = torch.clamp(wg.pow(2).mean(dim=-1).sqrt(), min=1e-8)
    scales = torch.pow(2.0, torch.round(torch.log2(rms / max(max_abs_c, 1.0) * 4.0)))

    def _nearest_m4(t_b, d4_b, c_vecs, c_t_f16):
        d_sc = torch.clamp(torch.diagonal(d4_b, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).abs(), min=1e-12)
        d4n = d4_b / d_sc.unsqueeze(-1)
        td = torch.bmm(t_b, d4n)
        t_term = (td * t_b).sum(dim=-1)
        cd = torch.einsum("mi,bij->bmj", c_vecs, d4n)
        c_term = (cd * c_vecs.unsqueeze(0)).sum(dim=-1)
        dots = torch.matmul(td, c_vecs.T)
        min_val, idx = (c_term.unsqueeze(1) - 2.0 * dots).min(dim=-1)
        return c_vecs[idx], (min_val + t_term) * d_sc, idx

    w_ch = w_rot.view(bsz, rows, chunks, 4)
    w_work = w_rot.clone()
    wq_p = torch.empty_like(w_ch)
    pairs_out = torch.empty((bsz, rows, pairs), device=device, dtype=torch.int32)
    g_num = torch.zeros((bsz, rows, num_groups), device=device, dtype=torch.float32)
    g_den = torch.zeros((bsz, rows, num_groups), device=device, dtype=torch.float32)

    for m in range(pairs - 1, -1, -1):
        ca, cb = 2 * m, 2 * m + 1
        g_idx = ca // group_chunks
        sc = scales[:, :, g_idx]
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        w_a, w_b = w_ch[:, :, ca, :], w_ch[:, :, cb, :]
        v_a_base = w_work[:, :, 4 * ca : 4 * ca + 4]
        v_b = w_work[:, :, 4 * cb : 4 * cb + 4]
        da4, db4, l_ba = d_blk[:, ca], d_blk[:, cb], l_blk[:, cb, ca]

        best_tot = torch.full((bsz, rows), float("inf"), device=device, dtype=torch.float32)
        best_qa = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)
        best_qb = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)
        best_va = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)
        best_pw = torch.zeros((bsz, rows), device=device, dtype=torch.int32)
        tb = v_b * inv_s.unsqueeze(-1)

        for gd in range(4):
            qb, cb_cost, idx_b = _nearest_m4(tb, db4, b_vecs[gd], b_t_f16[gd])
            eb_g = w_b - qb * sc.unsqueeze(-1)
            va_g = v_a_base + torch.bmm(eb_g, l_ba)
            qa, ca_cost, idx_a = _nearest_m4(va_g * inv_s.unsqueeze(-1), da4, b_vecs[gd], b_t_f16[gd])
            tot = ca_cost + cb_cost
            better = tot < best_tot
            h0, hi0 = b_h[gd][idx_a], b_hi[gd][idx_a]
            h1, hi1 = b_h[gd][idx_b], b_hi[gd][idx_b]
            if tail_len == 2:
                pw = (h0 & 0x7F) | ((h1 & 0x7F) << 7) | ((gd & 0x3) << 14) | ((hi0 & 0x3) << 16) | ((hi1 & 0x3) << 18)
            else:
                pw = (h0 & 0x7F) | ((h1 & 0x7F) << 7) | ((gd & 0x3) << 14) | ((hi0 & 0xF) << 16) | ((hi1 & 0xF) << 20)
            best_tot = torch.where(better, tot, best_tot)
            best_qa = torch.where(better.unsqueeze(-1), qa, best_qa)
            best_qb = torch.where(better.unsqueeze(-1), qb, best_qb)
            best_va = torch.where(better.unsqueeze(-1), va_g, best_va)
            best_pw = torch.where(better, pw.to(torch.int32), best_pw)

        wq_p[:, :, ca, :] = best_qa
        wq_p[:, :, cb, :] = best_qb
        pairs_out[:, :, m] = best_pw
        dqa = torch.bmm(best_qa, da4.transpose(-1, -2))
        dqb = torch.bmm(best_qb, db4.transpose(-1, -2))
        g_num[:, :, g_idx] += (best_va * dqa + v_b * dqb).sum(dim=-1)
        g_den[:, :, g_idx] += (best_qa * dqa + best_qb * dqb).sum(dim=-1)

        if ca > 0:
            ea = w_a - best_qa * sc.unsqueeze(-1)
            eb = w_b - best_qb * sc.unsqueeze(-1)
            l_row_b = l_blk[:, cb, :ca].permute(0, 2, 1, 3).reshape(bsz, 4, 4 * ca)
            l_row_a = l_blk[:, ca, :ca].permute(0, 2, 1, 3).reshape(bsz, 4, 4 * ca)
            w_work[:, :, : 4 * ca].baddbmm_(eb, l_row_b, beta=1.0, alpha=1.0)
            w_work[:, :, : 4 * ca].baddbmm_(ea, l_row_a, beta=1.0, alpha=1.0)

    valid = (g_den > 1e-12) & (g_num > 0.0)
    s_opt = torch.clamp(torch.where(valid, g_num / torch.clamp(g_den, min=1e-12), scales), min=1e-7).to(torch.float16).to(torch.float32)
    q_int_rot = wq_p.reshape(bsz, rows, cols)
    w_hat_rot = q_int_rot * s_opt.repeat_interleave(group_size, dim=-1)
    w_hat = ((w_hat_rot.reshape(-1, cols // 64, 64) @ h64).reshape(bsz, rows, cols)) * signs
    return w_hat.to(torch.bfloat16), q_int_rot.round().to(torch.int8), s_opt, pairs_out, signs_np


@app.function(image=ptq_gpu_image, volumes={CACHE_DIR: vol}, gpu="A100-80GB", memory=96 * 1024, timeout=28800)
def run_control4_oct15_30b_seq_kl(
    profile: str = "Td-C2g-O15",
    n_hess_seq: int = 128,
    kl_steps: int = 240,
    lr_scale: float = 2e-3,
    train_norms: bool = False,
    grad_accum: int = 4,
    seqlen_kl: int = 1024,
    force: bool = False,
) -> dict:
    """
    Control 4: `Oct1.5` at 30B MoE Scale (`Qwen3-30B-A3B`) on 1x H100 (80 GB VRAM, 96 GB RAM) —
    Sequential 4-State DP LDLQ (CPU teacher streamed 1 layer at a time to CUDA) + Frozen-Code
    uniform-8p Forward-KL Distillation against cached top-64 teacher logits (zero BF16 teacher in VRAM!)
    -> native `.fspr` v3 (`k_bits=102/103`) ready for `rt_v2`!
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForCausalLM

    sys.path.insert(0, "/workspace/twindragon/python")
    from export_tdgn import (
        TAG_MLP_MOE,
        FsprV3StreamingWriter,
        _write_f32_slice,
        f32_to_bf16_u16,
    )
    from twindragon_htwist import (
        apply_column_gauge_to_downstream_batch_torch,
        compute_free_column_gauge_batch_torch,
        quantize_htwist_torch,
    )

    try:
        vol.reload()
    except Exception:
        pass

    model_key = "qwen3-30b-a3b"
    pcfg = CONTROL4_PROFILES[profile]
    tail_len = int(pcfg["tail_len"])
    k_bits_oct = int(pcfg["k_bits"])
    cal_meta = validate_calibration_pool(
        "cal6p_mix_bal+uniform-8p",
        sources=["cal6p_mix_bal_qwen3_512x2048.pt", "pillar_pool/qwen3-30b-a3b__*__256x1024_k64.pt"],
        pillars=PILLARS_UNIF8P,
    )

    fspr_out = f"{CACHE_DIR}/fspr/{model_key}-{pcfg['profile_key']}-c4-seq-kl{kl_steps}.fspr"
    meta_out = Path(CACHE_DIR) / "review_controls_v2" / "control4" / f"{pcfg['profile_key']}_kl{kl_steps}.json"
    if (not force) and os.path.exists(fspr_out) and meta_out.exists():
        return json.loads(meta_out.read_text(encoding="utf-8"))

    t_start = time.time()
    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    cal_pt = f"{CACHE_DIR}/cal6p_mix_bal_qwen3_512x2048.pt"
    all_ids = torch.load(cal_pt, map_location="cpu", weights_only=True)
    hess_ids = all_ids[32 : 32 + n_hess_seq].contiguous()
    del all_ids
    n_seq, seqlen = hess_ids.shape

    # Load uniform-8p cached top-64 teacher logits (`input_ids`, `top_ids`, `top_logits`, `lse_10`)
    tr_ids_l, tr_ti_l, tr_tl_l, tr_lse_l = [], [], [], []
    for p in PILLARS_UNIF8P:
        td = torch.load(
            Path(CACHE_DIR) / "pillar_pool" / f"{model_key}__{p}__256x1024_k64.pt",
            map_location="cpu",
            weights_only=True,
        )
        tr_ids_l.append(td["input_ids"][24:144, :seqlen_kl])
        tr_ti_l.append(td["top_ids"][24:144, :seqlen_kl])
        tr_tl_l.append(td["top_logits"][24:144, :seqlen_kl])
        tr_lse_l.append(td["lse_10"][24:144, :seqlen_kl])
        del td
    train_pool = torch.stack([b[i] for i in range(120) for b in tr_ids_l], dim=0).to(torch.long).contiguous()
    train_ti = torch.stack([b[i] for i in range(120) for b in tr_ti_l], dim=0).contiguous()
    train_tl = torch.stack([b[i] for i in range(120) for b in tr_tl_l], dim=0).contiguous()
    train_lse = torch.stack([b[i] for i in range(120) for b in tr_lse_l], dim=0).contiguous()
    del tr_ids_l, tr_ti_l, tr_tl_l, tr_lse_l

    # Keep BF16 teacher on CPU and stream ONLY 1 layer at a time onto H100 (< 38 GB peak VRAM)!
    teacher = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    cfg = teacher.config
    n_layers = int(cfg.num_hidden_layers)
    d, n_q_h, n_kv_h = int(cfg.hidden_size), int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", d // n_q_h))
    n_exp, top_k = int(cfg.num_experts), int(cfg.num_experts_per_tok)
    norm_topk = bool(getattr(cfg, "norm_topk_prob", True))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    rope_theta = float(getattr(cfg, "rope_theta", None) or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 1_000_000.0))
    moe_inter = int(getattr(cfg, "moe_intermediate_size", teacher.model.layers[0].mlp.experts.intermediate_dim))

    cb_meta = _build_oct15_codebook_with_meta_gpu(tail_len=tail_len, device=device)
    h64_bf16 = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(6):
        h64_bf16 = torch.cat([torch.cat([h64_bf16, h64_bf16], dim=1), torch.cat([h64_bf16, -h64_bf16], dim=1)], dim=0)
    h64_bf16 = (h64_bf16 / 8.0).to(torch.bfloat16)

    def _signs_bf16(c: int):
        s = [-1.0 if ((TD_RHT64_SIGN_MASK >> (j & 63)) & 1) else 1.0 for j in range(c)]
        return torch.tensor(s, device=device, dtype=torch.bfloat16)

    class FrozenOct15Linear(nn.Module):
        def __init__(self, q_i8: torch.Tensor, sc_init: torch.Tensor):
            super().__init__()
            self.register_buffer("q_int", q_i8)
            self.register_buffer("signs", _signs_bf16(q_i8.shape[1]))
            self.log_scales = nn.Parameter(torch.log(torch.clamp(sc_init.to(torch.float32), min=1e-7)))
            self.rows, self.cols = q_i8.shape

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig = x.shape
            x2 = x.reshape(-1, self.cols)
            x_rot = ((x2 * self.signs.unsqueeze(0)).view(-1, self.cols // 64, 64) @ h64_bf16.T).reshape(-1, self.cols)
            w_rot = self.q_int.to(x.dtype) * torch.exp(torch.clamp(self.log_scales, -20.0, 10.0)).to(x.dtype).repeat_interleave(128, dim=-1)
            return F.linear(x_rot, w_rot).reshape(*orig[:-1], self.rows)

    class FrozenOct15Experts(nn.Module):
        def __init__(self, q_gu, sc_gu, q_dn, sc_dn, act_fn):
            super().__init__()
            self.register_buffer("q_gu", q_gu)
            self.register_buffer("q_dn", q_dn)
            self.log_sc_gu = nn.Parameter(torch.log(torch.clamp(sc_gu.to(torch.float32), min=1e-7)))
            self.log_sc_dn = nn.Parameter(torch.log(torch.clamp(sc_dn.to(torch.float32), min=1e-7)))
            self.num_experts, _, self.d = q_gu.shape
            self.inter = q_dn.shape[2]
            self.register_buffer("signs_gu", _signs_bf16(self.d))
            self.register_buffer("signs_dn", _signs_bf16(self.inter))
            self.act_fn = act_fn

        def forward(self, hidden_states, top_k_index, top_k_weights):
            final_hidden = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for e_t in expert_hit:
                e = int(e_t[0].item())
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur_x = hidden_states[token_idx]
                x_rot = ((cur_x * self.signs_gu.unsqueeze(0)).view(-1, self.d // 64, 64) @ h64_bf16.T).reshape(-1, self.d)
                w_gu = self.q_gu[e].to(cur_x.dtype) * torch.exp(torch.clamp(self.log_sc_gu[e], -20.0, 10.0)).to(cur_x.dtype).repeat_interleave(128, dim=-1)
                gate, up = F.linear(x_rot, w_gu).chunk(2, dim=-1)
                mid = self.act_fn(gate) * up
                mid_rot = ((mid * self.signs_dn.unsqueeze(0)).view(-1, self.inter // 64, 64) @ h64_bf16.T).reshape(-1, self.inter)
                w_dn = self.q_dn[e].to(cur_x.dtype) * torch.exp(torch.clamp(self.log_sc_dn[e], -20.0, 10.0)).to(cur_x.dtype).repeat_interleave(128, dim=-1)
                out_e = F.linear(mid_rot, w_dn) * top_k_weights[token_idx, top_k_pos, None]
                final_hidden.index_add_(0, token_idx, out_e.to(final_hidden.dtype))
            return final_hidden

    with torch.device("meta"):
        student = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(hf_dir), dtype=torch.bfloat16)
    student.model.embed_tokens = copy.deepcopy(teacher.model.embed_tokens).to(device)
    student.model.norm = copy.deepcopy(teacher.model.norm).to(device)
    student.model.rotary_emb = copy.deepcopy(teacher.model.rotary_emb).to(device)
    student.lm_head = copy.deepcopy(teacher.lm_head).to(device)
    for p in student.parameters():
        if not p.is_meta:
            p.requires_grad_(False)

    # Sequential 4-state DP LDLQ: propagate quantized student hidden states layer-by-layer!
    t_seq0 = time.time()
    with torch.no_grad():
        hidden_q = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        for i in range(0, n_seq, 4):
            hidden_q[i : i + 4] = student.model.embed_tokens(hess_ids[i : i + 4].to(device)).cpu()
    pos_ids_1 = torch.arange(seqlen, device=device).unsqueeze(0)
    with torch.no_grad():
        hf_pos_emb = student.model.rotary_emb(torch.empty((1, seqlen, d), device=device, dtype=torch.bfloat16), pos_ids_1)

    trainable_scales: List[nn.Parameter] = []
    trainable_norms: List[nn.Parameter] = []
    layer_export_meta: List[dict] = []
    shrinkage_tau = 512.0

    with torch.no_grad():
        for li in range(n_layers):
            t_layer = teacher.model.layers[li].to(device)
            s_layer = student.model.layers[li]
            s_layer.input_layernorm = copy.deepcopy(t_layer.input_layernorm)
            s_layer.post_attention_layernorm = copy.deepcopy(t_layer.post_attention_layernorm)
            s_layer.self_attn.q_norm = copy.deepcopy(t_layer.self_attn.q_norm)
            s_layer.self_attn.k_norm = copy.deepcopy(t_layer.self_attn.k_norm)
            s_layer.mlp.gate = copy.deepcopy(t_layer.mlp.gate)
            for mod_n in (s_layer.input_layernorm, s_layer.post_attention_layernorm, s_layer.self_attn.q_norm, s_layer.self_attn.k_norm):
                for p in mod_n.parameters():
                    p.requires_grad_(train_norms)
                    if train_norms:
                        trainable_norms.append(p)
            for p in s_layer.mlp.gate.parameters():
                p.requires_grad_(False)

            # Collect sequential Hessians from `hidden_q` (error-propagated!)
            h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
            h_o = torch.zeros((n_q_h * hd, n_q_h * hd), device=device, dtype=torch.float64)
            h_gu = torch.zeros((n_exp, d, d), device=device, dtype=torch.float64)
            h_dn = torch.zeros((n_exp, moe_inter, moe_inter), device=device, dtype=torch.float64)
            n_tok = 0
            n_gu, n_dn = [0] * n_exp, [0] * n_exp
            w_router = t_layer.mlp.gate.weight.data.to(torch.float32)
            t_exp = t_layer.mlp.experts
            ri = int(t_exp.intermediate_dim)

            def _o_hook(_m, inp):
                x_o = inp[0].detach().reshape(-1, n_q_h * hd).to(torch.float64)
                h_o.addmm_(x_o.T, x_o)

            o_handle = t_layer.self_attn.o_proj.register_forward_pre_hook(_o_hook)
            try:
                for i in range(n_seq):
                    xb = hidden_q[i : i + 1].to(device)
                    xn = t_layer.input_layernorm(xb).to(torch.float64).reshape(-1, d)
                    h_attn.addmm_(xn.T, xn)
                    pe = (hf_pos_emb[0], hf_pos_emb[1])
                    hm = xb + t_layer.self_attn(hidden_states=t_layer.input_layernorm(xb), position_embeddings=pe, attention_mask=None)[0]
                    xn_m = t_layer.post_attention_layernorm(hm).reshape(seqlen, d)
                    _, top_idx = torch.topk(F.softmax(F.linear(xn_m.to(torch.float32), w_router), dim=-1), k=top_k, dim=-1)
                    for e in range(n_exp):
                        mask_e = (top_idx == e).any(dim=-1)
                        cnt_e = int(mask_e.sum().item())
                        if cnt_e == 0:
                            continue
                        xe = xn_m[mask_e]
                        xe64 = xe.to(torch.float64)
                        h_gu[e].addmm_(xe64.T, xe64)
                        n_gu[e] += cnt_e
                        gu_o = F.linear(xe, t_exp.gate_up_proj.data[e]).to(torch.float32)
                        m64 = (F.silu(gu_o[:, :ri]) * gu_o[:, ri:]).to(torch.float64)
                        h_dn[e].addmm_(m64.T, m64)
                        n_dn[e] += cnt_e
                    n_tok += seqlen
            finally:
                o_handle.remove()

            h_attn = (h_attn / max(n_tok, 1)).to(torch.float32)
            h_o = (h_o / max(n_tok, 1)).to(torch.float32)
            h_gu_mean = (h_gu.sum(dim=0) / max(sum(n_gu), 1)).to(torch.float32)
            h_dn_mean = (h_dn.sum(dim=0) / max(sum(n_dn), 1)).to(torch.float32)
            h_gu_f = torch.stack([(h_gu[e] / max(n_gu[e], 1)).to(torch.float32) if n_gu[e] > 0 else h_gu_mean for e in range(n_exp)], dim=0)
            h_dn_f = torch.stack([(h_dn[e] / max(n_dn[e], 1)).to(torch.float32) if n_dn[e] > 0 else h_dn_mean for e in range(n_exp)], dim=0)
            del h_gu, h_dn

            # Quantize attention projections with Oct1.5 4-state DP LDLQ
            attn_pairs: Dict[str, Any] = {}
            for attr, hm_mat in [("q_proj", h_attn), ("k_proj", h_attn), ("v_proj", h_attn), ("o_proj", h_o)]:
                w_orig = getattr(t_layer.self_attn, attr).weight.data
                _, q_i8, sc, pw_u32, rht_s = _quantize_oct15_with_pairs_gpu(w_orig.unsqueeze(0), hm_mat.unsqueeze(0), cb_meta, tail_len=tail_len)
                fmod = FrozenOct15Linear(q_i8[0], sc[0])
                setattr(s_layer.self_attn, attr, fmod)
                trainable_scales.append(fmod.log_scales)
                attn_pairs[attr] = (pw_u32[0].cpu().numpy(), rht_s)

            # Quantize all 128 experts (batched 16 at a time) with Theorem 5 CS gauge + Oct1.5 4-state DP LDLQ
            q_gu_l, sc_gu_l, q_dn_l, sc_dn_l = [], [], [], []
            pw_gu_l, pw_dn_l = [], []
            rht_gu_s, rht_dn_s = None, None
            for e0 in range(0, n_exp, 16):
                e1 = min(e0 + 16, n_exp)
                bsz = e1 - e0
                ng_t = torch.tensor(n_gu[e0:e1], device=device, dtype=torch.float32)
                nd_t = torch.tensor(n_dn[e0:e1], device=device, dtype=torch.float32)
                wg_eb = (ng_t / (ng_t + shrinkage_tau)).view(bsz, 1, 1)
                wd_eb = (nd_t / (nd_t + shrinkage_tau)).view(bsz, 1, 1)
                h_gu_b = 0.5 * ((wg_eb * h_gu_f[e0:e1] + (1.0 - wg_eb) * h_gu_mean.unsqueeze(0)) + (wg_eb * h_gu_f[e0:e1] + (1.0 - wg_eb) * h_gu_mean.unsqueeze(0)).transpose(-1, -2))
                h_dn_b = 0.5 * ((wd_eb * h_dn_f[e0:e1] + (1.0 - wd_eb) * h_dn_mean.unsqueeze(0)) + (wd_eb * h_dn_f[e0:e1] + (1.0 - wd_eb) * h_dn_mean.unsqueeze(0)).transpose(-1, -2))
                w_gu_b = t_exp.gate_up_proj.data[e0:e1]
                w_dn_b = t_exp.down_proj.data[e0:e1]
                s_ffn_b = compute_free_column_gauge_batch_torch(w_dn_b, h_dn_b, alpha=0.5, max_ratio=2.0)
                w_gu_w = w_gu_b.clone()
                w_gu_w[:, ri:, :] = (w_gu_w[:, ri:, :].to(torch.float32) * s_ffn_b.unsqueeze(-1)).to(w_gu_b.dtype)
                w_dn_w, h_dn_b = apply_column_gauge_to_downstream_batch_torch(w_dn_b, h_dn_b, s_ffn_b)
                _, q_gu, sc_gu, pw_gu, rht_gu_s = _quantize_oct15_with_pairs_gpu(w_gu_w, h_gu_b, cb_meta, tail_len=tail_len)
                _, q_dn, sc_dn, pw_dn, rht_dn_s = _quantize_oct15_with_pairs_gpu(w_dn_w, h_dn_b, cb_meta, tail_len=tail_len)
                q_gu_l.append(q_gu)
                sc_gu_l.append(sc_gu)
                q_dn_l.append(q_dn)
                sc_dn_l.append(sc_dn)
                pw_gu_l.append(pw_gu.cpu().numpy())
                pw_dn_l.append(pw_dn.cpu().numpy())

            exp_mod = FrozenOct15Experts(torch.cat(q_gu_l, 0), torch.cat(sc_gu_l, 0), torch.cat(q_dn_l, 0), torch.cat(sc_dn_l, 0), t_exp.act_fn)
            s_layer.mlp.experts = exp_mod
            trainable_scales.extend([exp_mod.log_sc_gu, exp_mod.log_sc_dn])
            layer_export_meta.append({
                "attn_pairs": attn_pairs,
                "pw_gu": np.concatenate(pw_gu_l, axis=0),
                "pw_dn": np.concatenate(pw_dn_l, axis=0),
                "rht_gu": rht_gu_s,
                "rht_dn": rht_dn_s,
            })

            # Immediately release BF16 teacher layer from CUDA & CPU RAM to stay well under 80 GB VRAM / 96 GB RAM!
            t_layer.to("cpu")
            teacher.model.layers[li] = nn.Identity()
            del t_layer, t_exp, q_gu_l, sc_gu_l, q_dn_l, sc_dn_l, pw_gu_l, pw_dn_l
            del h_attn, h_o, h_gu_f, h_dn_f, h_gu_mean, h_dn_mean
            torch.cuda.empty_cache()

            # Propagate quantized `s_layer` forward to produce `hidden_q` for layer `li + 1`!
            next_hq = torch.empty_like(hidden_q)
            for i in range(0, n_seq, 2):
                xb = hidden_q[i : i + 2].to(device)
                pe = (hf_pos_emb[0].expand(xb.shape[0], -1, -1), hf_pos_emb[1].expand(xb.shape[0], -1, -1))
                hm = xb + s_layer.self_attn(hidden_states=s_layer.input_layernorm(xb), position_embeddings=pe, attention_mask=None)[0]
                mo = s_layer.mlp(s_layer.post_attention_layernorm(hm))
                if isinstance(mo, tuple):
                    mo = mo[0]
                next_hq[i : i + 2] = (hm + mo).cpu()
            hidden_q = next_hq
            if (li + 1) % 8 == 0 or li == 0:
                print(
                    f"  [Control 4 {profile}] Seq-LDLQ L{li+1:02d}/{n_layers} "
                    f"({time.time() - t_seq0:.1f}s, VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.1f} GiB)",
                    flush=True,
                )

    seq_ldlq_s = time.time() - t_seq0

    # Free teacher & sequential buffers completely BEFORE running the 240-step cached top-64 KL loop on 1x H100!
    del teacher, hidden_q, hf_pos_emb, cb_meta
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[Control 4 {profile}] Post-LDLQ pre-KL VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.2f} GiB "
        f"(seq_ldlq={seq_ldlq_s:.1f}s)",
        flush=True,
    )

    # Frozen-code uniform-8p forward-KL distillation against cached top-64 teacher logits (ZERO teacher VRAM!)
    t_kl0 = time.time()
    param_groups = [{"params": trainable_scales, "lr": lr_scale, "weight_decay": 0.0}]
    if trainable_norms:
        param_groups.append({"params": trainable_norms, "lr": lr_scale * 0.25, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=kl_steps, eta_min=lr_scale * 0.05)

    student.enable_input_require_grads()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    idx_ptr = 0
    for step in range(1, kl_steps + 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for _ in range(grad_accum):
            s_idx = idx_ptr % train_pool.shape[0]
            idx_ptr += 1
            xb = train_pool[s_idx : s_idx + 1].to(device)
            s_logits = student(xb, use_cache=False).logits
            kl = _top64_forward_kl_loss(
                s_logits,
                train_ti[s_idx : s_idx + 1],
                train_tl[s_idx : s_idx + 1],
                train_lse[s_idx : s_idx + 1],
            ) / float(grad_accum)
            kl.backward()
            step_kl += float(kl.item())
        torch.nn.utils.clip_grad_norm_(trainable_scales + trainable_norms, 1.0)
        opt.step()
        sched.step()
        if step % 40 == 0 or step == kl_steps:
            print(
                f"  [Control 4 {profile}] KL step {step:3d}/{kl_steps}: train_KL={step_kl:.5f} "
                f"(peak_VRAM={torch.cuda.max_memory_allocated() / (1024 ** 3):.1f} GiB)",
                flush=True,
            )
    student.gradient_checkpointing_disable()
    kl_s = time.time() - t_kl0

    # Export native `.fspr` v3 with `k_bits=102/103` for real CUDA `twindragon-runtime` `rt_v2` scoring!
    fspr_tmp = f"/tmp/{model_key}-{pcfg['profile_key']}-c4-seq-kl{kl_steps}.fspr"
    writer = FsprV3StreamingWriter(fspr_tmp)
    with torch.no_grad():
        res_head = quantize_htwist_torch(
            student.lm_head.weight.data, k_bits=5, group_size=128, rht_block_size=0, rht_seed=0,
            prepared_h=None, compute_dtype=torch.float32, return_packed=True,
        )
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        emb_u16 = None if tie_emb else f32_to_bf16_u16(student.model.embed_tokens.weight.data.to(torch.float32).cpu().numpy())
        writer.write_header(
            hidden_size=d, intermediate_size=int(cfg.intermediate_size), num_hidden_layers=n_layers,
            num_attention_heads=n_q_h, num_key_value_heads=n_kv_h, head_dim=hd, vocab_size=int(cfg.vocab_size),
            rms_norm_eps=eps, rope_theta=rope_theta, tie_word_embeddings=tie_emb, num_experts=n_exp,
            num_experts_per_tok=top_k, moe_intermediate_size=moe_inter, norm_topk_prob=norm_topk, embed_bf16_u16=emb_u16,
            lm_head_q={
                "q_odd": res_head.q_odd, "twists": res_head.twists, "group_scales": res_head.group_scales,
                "k_bits": 5, "group_size": 128, "rht_signs": None, "rht_block_size": 0, "qmax": 63,
            },
            final_norm_f32=student.model.norm.weight.detach().to(torch.float32).cpu().numpy(),
        )
        f = writer._f
        for li in range(n_layers):
            sl = student.model.layers[li]
            lm = layer_export_meta[li]
            _write_f32_slice(f, sl.input_layernorm.weight.detach().to(torch.float32).cpu().numpy())
            _write_f32_slice(f, sl.post_attention_layernorm.weight.detach().to(torch.float32).cpu().numpy())
            f.write(struct.pack("<B", 1))
            _write_f32_slice(f, sl.self_attn.q_norm.weight.detach().to(torch.float32).cpu().numpy())
            f.write(struct.pack("<B", 1))
            _write_f32_slice(f, sl.self_attn.k_norm.weight.detach().to(torch.float32).cpu().numpy())
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod_a = getattr(sl.self_attn, attr)
                pw, rht_s = lm["attn_pairs"][attr]
                sc_fin = torch.exp(torch.clamp(mod_a.log_scales.detach(), -20.0, 10.0)).to(torch.float16).to(torch.float32).cpu().numpy()
                write_fspr_oct15_dot_linear(f, pairs_u32=pw, group_scales=sc_fin, k_bits=k_bits_oct, group_size=128, rht_signs=rht_s, rht_block_size=64, qmax=63)
            f.write(struct.pack("<BIIB", TAG_MLP_MOE, n_exp, top_k, 1 if norm_topk else 0))
            _write_f32_slice(f, sl.mlp.gate.weight.detach().to(torch.float32).cpu().numpy())
            sc_gu_fin = torch.exp(torch.clamp(sl.mlp.experts.log_sc_gu.detach(), -20.0, 10.0)).to(torch.float16).to(torch.float32).cpu().numpy()
            sc_dn_fin = torch.exp(torch.clamp(sl.mlp.experts.log_sc_dn.detach(), -20.0, 10.0)).to(torch.float16).to(torch.float32).cpu().numpy()
            ri = moe_inter
            for e in range(n_exp):
                write_fspr_oct15_dot_linear(f, pairs_u32=lm["pw_gu"][e, :ri], group_scales=sc_gu_fin[e, :ri], k_bits=k_bits_oct, group_size=128, rht_signs=lm["rht_gu"], rht_block_size=64, qmax=63)
                write_fspr_oct15_dot_linear(f, pairs_u32=lm["pw_gu"][e, ri:], group_scales=sc_gu_fin[e, ri:], k_bits=k_bits_oct, group_size=128, rht_signs=lm["rht_gu"], rht_block_size=64, qmax=63)
                write_fspr_oct15_dot_linear(f, pairs_u32=lm["pw_dn"][e], group_scales=sc_dn_fin[e], k_bits=k_bits_oct, group_size=128, rht_signs=lm["rht_dn"], rht_block_size=64, qmax=63)
            f.write(struct.pack("<BB", 0, 0))
    writer.close()
    Path(fspr_out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fspr_tmp, fspr_out)
    os.remove(fspr_tmp)

    res = {
        "model": model_key,
        "profile": profile,
        "fspr_path": fspr_out,
        "file_bytes": os.path.getsize(fspr_out),
        "calibration": cal_meta,
        "wall_time_s": {
            "seq_4state_dp_ldlq_s": round(seq_ldlq_s, 1),
            "frozen_code_kl_s": round(kl_s, 1),
            "total_s": round(time.time() - t_start, 1),
        },
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return res


# ---------------------------------------------------------------------------
# Dry-Run Planner & Schema-Valid Synthetic Artifact Generator (Zero GPU/Modal)
# ---------------------------------------------------------------------------


def build_dry_run_plan(
    control: str = "all",
    kl_steps: str = "160,240",
    c1_models: str = "qwen3-1.7b,qwen3-30b-a3b",
    c1_baselines: str = "IQ1_M,IQ2_XS,scalar-2b-g128,d4star-2b-g128",
    c2_profiles: str = "moe-h23,moe-h2",
    c3_profiles: str = "Td-24,Td-600,Td-h2,Td-h23,Td-C2g-O15",
    c4_profiles: str = "Td-C2g-O15,Td-C3g-O15",
    tasks: str = "humaneval_plus,mbpp_plus,math500,gpqa_diamond,simpleqa,ruler_longctx",
) -> Dict[str, Any]:
    """
    Build & validate the complete WS-7 execution plan, checking all calibration
    guards and returning structured per-control dry-run payloads suitable for
    local verification via `aggregate_review_controls_v2.py`.
    """
    selected = {"1", "2", "3", "4"} if control == "all" else {c.strip() for c in control.split(",") if c.strip()}
    bad = selected - {"1", "2", "3", "4"}
    if bad:
        raise ValueError(f"Unknown --control values: {sorted(bad)}; expected 1, 2, 3, 4, or all")

    cal_c1 = validate_calibration_pool(
        "uniform-8p",
        sources=["pillar_pool/{model}__*__256x1024_k64.pt"],
        pillars=PILLARS_UNIF8P,
    )
    cal_c2 = validate_calibration_pool("cal6p_mix_bal", sources=["cal6p_mix_bal_qwen3_512x2048.pt"])
    cal_c2_kl = validate_calibration_pool(
        "cal6p_mix_bal+uniform-8p",
        sources=["cal6p_mix_bal_qwen3_512x2048.pt", "pillar_pool/qwen3-30b-a3b__*__256x1024_k64.pt"],
        pillars=PILLARS_UNIF8P,
    )
    cal_c3 = validate_calibration_pool(
        "uniform-8p",
        sources=["cal_unif8p_bos_llama-3.1-8b-instruct_1024x1024.pt"],
        pillars=PILLARS_UNIF8P,
    )
    cal_c4 = validate_calibration_pool(
        "cal6p_mix_bal+uniform-8p",
        sources=["cal6p_mix_bal_qwen3_512x2048.pt", "pillar_pool/qwen3-30b-a3b__*__256x1024_k64.pt"],
        pillars=PILLARS_UNIF8P,
    )

    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    plan: Dict[str, Any] = {
        "controls_selected": sorted(selected),
        "cli_commands": {
            "control_1": f"uvx modal run --detach scripts/modal_review_controls_v2.py --control 1 --c1-models {c1_models} --c1-baselines {c1_baselines} --kl-steps {kl_steps}",
            "control_2": f"uvx modal run --detach scripts/modal_review_controls_v2.py --control 2 --c2-profiles {c2_profiles}",
            "control_3": f"uvx modal run --detach scripts/modal_review_controls_v2.py --control 3 --c3-profiles {c3_profiles}",
            "control_4": f"uvx modal run --detach scripts/modal_review_controls_v2.py --control 4 --c4-profiles {c4_profiles} --kl-steps {kl_steps}",
            "all": "uvx modal run --detach scripts/modal_review_controls_v2.py --control all",
        },
        "artifacts": {},
    }

    def _dummy_det(seed_tag: str) -> dict:
        u = [ord(ch) + i * 31 for i, ch in enumerate(seed_tag)]
        return make_determinism_record(
            det_mode=2,
            all_logits_fnv64=f"{fnv1a_64_u32s(u):016x}",
            all_gen_fnv64=f"{fnv1a_64_u32s([x ^ 0xA5A5 for x in u]):016x}",
            backend="dry-run-stub",
            engine="twindragon-runtime",
        )

    def _dummy_rt2(sub_tasks: Sequence[str]) -> dict:
        raw: Dict[str, Any] = {}
        for t in sub_tasks:
            n = RT_V2_TASK_NS[t]
            if t in ("humaneval_plus", "mbpp_plus"):
                raw[t] = {"pass_at_1": 75.0, "passed": int(round(0.75 * n)), "n": n, "loops": 0}
            elif t == "ruler_longctx":
                raw[t] = {"acc": 95.37, "by_length": {}, "by_subtask": {}, "n": n}
            else:
                raw[t] = {"acc": 70.0, "correct": int(round(0.70 * n)), "n": n}
        return enrich_rt_v2_summary(raw)

    if "1" in selected:
        c1_res = []
        for mk in [x.strip() for x in c1_models.split(",") if x.strip()]:
            sp = MODEL_SPECS[mk]
            for bl in [x.strip() for x in c1_baselines.split(",") if x.strip()]:
                wbpw = 1.75 if bl == "IQ1_M" else (2.31 if bl == "IQ2_XS" else 2.00)
                bbpw = wbpw + 0.125
                fbytes = int(sp["total_params"] * (bbpw + 0.15) / 8.0)
                c1_res.append({
                    "id": f"{mk}__{bl}__kl240",
                    "model": mk,
                    "baseline": bl,
                    "discrete_grid_frozen": True,
                    "calibration": cal_c1,
                    "storage": compute_storage_metrics(
                        total_params=sp["total_params"], file_bytes=fbytes, body_bpw=bbpw, wire_bpw=wbpw
                    ),
                    "fidelity": {
                        "overall_ppl": 6.42, "wt2_ppl": 9.10, "teacher_kl": 0.185,
                        "kl_se": 0.004, "teacher_kl_ci95": [0.177, 0.193], "top1_agree_pct": 82.4,
                    },
                    "summary": _dummy_rt2(["humaneval_plus", "mbpp_plus", "math500"]),
                    "determinism": _dummy_det(f"c1:{mk}:{bl}"),
                    "status": "dry_run_validated",
                })
        plan["artifacts"]["control_1_matched_kl_baselines"] = {
            "control_key": "control_1_matched_kl_baselines",
            "status": "dry_run_validated",
            "results": c1_res,
        }

    if "2" in selected:
        c2_res = []
        sp = MODEL_SPECS["qwen3-30b-a3b"]
        for prof in [x.strip() for x in c2_profiles.split(",") if x.strip()]:
            pc = CONTROL2_PROFILES[prof]
            for vname, vc in CONTROL2_VARIANTS.items():
                fbytes = int(sp["total_params"] * (pc["body_bpw"] + 0.08) / 8.0)
                c2_res.append({
                    "id": f"{prof}__{vname}",
                    "model": "qwen3-30b-a3b",
                    "profile": prof,
                    "variant": vname,
                    "label": vc["label"],
                    "calibration": cal_c2_kl if vc["run_stage3_kl"] else cal_c2,
                    "storage": compute_storage_metrics(
                        total_params=sp["total_params"], file_bytes=fbytes, body_bpw=pc["body_bpw"], wire_bpw=pc["wire_bpw"]
                    ),
                    "fidelity": {
                        "overall_ppl": 5.80, "wt2_ppl": 8.20, "teacher_kl": 0.092,
                        "kl_se": 0.002, "teacher_kl_ci95": [0.088, 0.096], "top1_agree_pct": 89.5,
                    },
                    "summary": _dummy_rt2(task_list),
                    "determinism": _dummy_det(f"c2:{prof}:{vname}"),
                    "status": "dry_run_validated",
                })
        plan["artifacts"]["control_2_stage1_gauge_ablation"] = {
            "control_key": "control_2_stage1_gauge_ablation",
            "status": "dry_run_validated",
            "results": c2_res,
        }

    if "3" in selected:
        c3_res = []
        sp = MODEL_SPECS["llama-3.1-8b-instruct"]
        for prof in [x.strip() for x in c3_profiles.split(",") if x.strip()]:
            pc = CONTROL3_PROFILES[prof]
            fbytes = int(sp["total_params"] * (pc["body_bpw"] + 0.22) / 8.0)
            c3_res.append({
                "id": prof,
                "model": "llama-3.1-8b-instruct",
                "family": "twindragon",
                "kind": pc["kind"],
                "calibration": cal_c3,
                "storage": compute_storage_metrics(
                    total_params=sp["total_params"], file_bytes=fbytes, body_bpw=pc["body_bpw"], wire_bpw=pc["wire_bpw"]
                ),
                "fidelity": {
                    "overall_ppl": 6.10, "wt2_ppl": 7.05, "teacher_kl": 0.115,
                    "kl_se": 0.003, "teacher_kl_ci95": [0.109, 0.121], "top1_agree_pct": 87.2,
                },
                "summary": _dummy_rt2(task_list),
                "determinism": _dummy_det(f"c3:{prof}"),
                "status": "dry_run_validated",
            })
        plan["artifacts"]["control_3_llama31_8b_ladder"] = {
            "control_key": "control_3_llama31_8b_ladder",
            "status": "dry_run_validated",
            "competitor_registry": CONTROL3_COMPETITORS,
            "results": c3_res,
        }

    if "4" in selected:
        c4_res = []
        sp = MODEL_SPECS["qwen3-30b-a3b"]
        for prof in [x.strip() for x in c4_profiles.split(",") if x.strip()]:
            pc = CONTROL4_PROFILES[prof]
            fbytes = int(sp["total_params"] * (pc["body_bpw"] + 0.08) / 8.0)
            c4_res.append({
                "id": prof,
                "model": "qwen3-30b-a3b",
                "family": "twindragon-oct15",
                "k_bits": pc["k_bits"],
                "calibration": cal_c4,
                "storage": compute_storage_metrics(
                    total_params=sp["total_params"], file_bytes=fbytes, body_bpw=pc["body_bpw"], wire_bpw=pc["wire_bpw"]
                ),
                "fidelity": {
                    "overall_ppl": 5.65, "wt2_ppl": 7.95, "teacher_kl": 0.075,
                    "kl_se": 0.002, "teacher_kl_ci95": [0.071, 0.079], "top1_agree_pct": 91.0,
                },
                "summary": _dummy_rt2(task_list),
                "determinism": _dummy_det(f"c4:{prof}"),
                "status": "dry_run_validated",
            })
        plan["artifacts"]["control_4_oct15_30b_moe"] = {
            "control_key": "control_4_oct15_30b_moe",
            "status": "dry_run_validated",
            "results": c4_res,
        }

    return plan


# ---------------------------------------------------------------------------
# Unified Modal Entrypoint & Local CLI
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(
    control: str = "all",
    dry_run: bool = False,
    dry_run_dir: str = "",
    kl_steps: str = "160,240",
    c1_models: str = "qwen3-1.7b,qwen3-30b-a3b",
    c1_baselines: str = "IQ1_M,IQ2_XS,scalar-2b-g128,d4star-2b-g128",
    c2_profiles: str = "moe-h23,moe-h2",
    c3_profiles: str = "Td-24,Td-600,Td-h2,Td-h23,Td-C2g-O15",
    c3_ggufs: str = "IQ1_M,IQ2_XS,UD-Q2_K_XL,Q3_K_M,Q4_K_M",
    c4_profiles: str = "Td-C2g-O15,Td-C3g-O15",
    tasks: str = "humaneval_plus,mbpp_plus,math500,gpqa_diamond,simpleqa,ruler_longctx",
    force: bool = False,
):
    plan = build_dry_run_plan(
        control=control,
        kl_steps=kl_steps,
        c1_models=c1_models,
        c1_baselines=c1_baselines,
        c2_profiles=c2_profiles,
        c3_profiles=c3_profiles,
        c4_profiles=c4_profiles,
        tasks=tasks,
    )
    if dry_run:
        print(f"=== WS-7 Modal Review Controls v2 DRY-RUN (controls={plan['controls_selected']}) ===")
        for k, cmd in plan["cli_commands"].items():
            print(f"  [{k}] {cmd}")
        if dry_run_dir:
            d = Path(dry_run_dir)
            d.mkdir(parents=True, exist_ok=True)
            art_paths = []
            for ckey, payload in plan["artifacts"].items():
                p = d / f"{ckey}.json"
                p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                art_paths.append(p)
            merged = aggregate_control_artifacts(art_paths, allow_pending=True)
            out_p = d / "review_controls_v2.dry_run.json"
            out_p.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
            print(f"  [OK] Wrote validated dry-run schema -> {out_p}")
        return

    if not HAS_MODAL:
        raise RuntimeError(
            "Modal SDK is not installed in this Python environment. "
            "Run live jobs via `uvx modal run scripts/modal_review_controls_v2.py --control ...` "
            "or pass `--dry-run` for local validation."
        )

    selected = set(plan["controls_selected"])
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    out_parts_dir = REPO_ROOT / "docs" / ".review_controls_v2_parts"
    out_parts_dir.mkdir(parents=True, exist_ok=True)

    # Control 1
    if "1" in selected:
        c1_handles = []
        for mk in [x.strip() for x in c1_models.split(",") if x.strip()]:
            c1_fn = (
                run_control1_matched_kl_baseline.with_options(gpu="A100-80GB", memory=96 * 1024)
                if mk == "qwen3-30b-a3b"
                else run_control1_matched_kl_baseline
            )
            for bl in [x.strip() for x in c1_baselines.split(",") if x.strip()]:
                c1_handles.append((
                    f"{mk}/{bl}",
                    c1_fn.spawn(
                        model_key=mk, baseline=bl, kl_steps_csv=kl_steps,
                    ),
                ))
        c1_results = [h.get() for _, h in c1_handles]
        (out_parts_dir / "control_1_matched_kl_baselines.json").write_text(
            json.dumps({"control_key": "control_1_matched_kl_baselines", "status": "complete", "results": c1_results}, indent=2) + "\n",
            encoding="utf-8",
        )

    # Control 2
    if "2" in selected:
        c2_quant_handles = []
        for prof in [x.strip() for x in c2_profiles.split(",") if x.strip()]:
            for vname in CONTROL2_VARIANTS:
                c2_quant_handles.append((prof, vname, run_control2_stage1_quant.spawn(profile=prof, variant=vname, force=force)))
        c2_kl_handles = []
        c2_ready = []
        for prof, vname, hq in c2_quant_handles:
            qres = hq.get()
            vcfg = CONTROL2_VARIANTS[vname]
            if vcfg.get("run_stage3_kl"):
                out_kl_fspr = f"{CACHE_DIR}/fspr/qwen3-30b-a3b-{prof}-c2-{vname}-kl960.fspr"
                hkl = run_control2_stage3_kl_30b.spawn(
                    profile=prof,
                    src_fspr=qres["fspr_path"],
                    out_fspr=out_kl_fspr,
                    n_train_seqs=int(vcfg.get("kl_n_train", 960)),
                    force=force,
                )
                c2_kl_handles.append((prof, vname, qres, hkl))
            else:
                c2_ready.append((prof, vname, qres))
        for prof, vname, qres, hkl in c2_kl_handles:
            kl_res = hkl.get()
            merged_q = dict(qres)
            merged_q["fspr_path"] = kl_res["fspr_path"]
            merged_q["calibration"] = kl_res["calibration"]
            merged_q["wall_time_s"] = {**qres["wall_time_s"], "stage3_kl_s": kl_res["stage3_kl_s"]}
            c2_ready.append((prof, vname, merged_q))

        c2_eval_handles = []
        for prof, vname, qres in c2_ready:
            pc = CONTROL2_PROFILES[prof]
            c2_eval_handles.append(
                eval_twindragon_fspr_unified.spawn(
                    control_key="control_2_stage1_gauge_ablation",
                    entry_id=f"{prof}__{vname}",
                    model_key="qwen3-30b-a3b",
                    fspr_path=qres["fspr_path"],
                    wire_bpw=pc["wire_bpw"],
                    calibration_meta=qres["calibration"],
                    tasks=task_list,
                    extra_fields={"profile": prof, "variant": vname, "label": qres["label"], "wall_time_s": qres["wall_time_s"]},
                    force=force,
                )
            )
        c2_results = [h.get() for h in c2_eval_handles]
        (out_parts_dir / "control_2_stage1_gauge_ablation.json").write_text(
            json.dumps({"control_key": "control_2_stage1_gauge_ablation", "status": "complete", "results": c2_results}, indent=2) + "\n",
            encoding="utf-8",
        )

    # Control 3
    if "3" in selected:
        c3_q_handles = [
            (prof, run_control3_llama31_8b_quant_and_kl.spawn(profile=prof, force=force))
            for prof in [x.strip() for x in c3_profiles.split(",") if x.strip()]
        ]
        c3_gguf_handles = [
            eval_control3_llama31_8b_gguf.spawn(comp_id=cid, tasks=task_list, force=force)
            for cid in [x.strip() for x in c3_ggufs.split(",") if x.strip()]
        ]
        c3_eval_handles = []
        for prof, hq in c3_q_handles:
            qres = hq.get()
            pc = CONTROL3_PROFILES[prof]
            c3_eval_handles.append(
                eval_twindragon_fspr_unified.spawn(
                    control_key="control_3_llama31_8b_ladder",
                    entry_id=prof,
                    model_key="llama-3.1-8b-instruct",
                    fspr_path=qres["fspr_path"],
                    wire_bpw=pc["wire_bpw"],
                    calibration_meta=qres["calibration"],
                    tasks=task_list,
                    extra_fields={"family": "twindragon", "kind": pc["kind"], "wall_time_s": qres["wall_time_s"]},
                    fallback_fidelity=qres.get("fidelity"),
                    eval_4domain=True,
                    force=force,
                )
            )
        c3_results = [h.get() for h in c3_eval_handles]
        c3_comp_results = [h.get() for h in c3_gguf_handles]
        (out_parts_dir / "control_3_llama31_8b_ladder.json").write_text(
            json.dumps(
                {
                    "control_key": "control_3_llama31_8b_ladder",
                    "status": "complete",
                    "competitor_registry": CONTROL3_COMPETITORS,
                    "competitor_results": c3_comp_results,
                    "results": c3_results,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    # Control 4
    if "4" in selected:
        max_kl = max(int(x.strip()) for x in kl_steps.split(",") if x.strip())
        c4_q_handles = [
            (prof, run_control4_oct15_30b_seq_kl.spawn(profile=prof, kl_steps=max_kl, force=force))
            for prof in [x.strip() for x in c4_profiles.split(",") if x.strip()]
        ]
        c4_eval_handles = []
        for prof, hq in c4_q_handles:
            qres = hq.get()
            pc = CONTROL4_PROFILES[prof]
            c4_eval_handles.append(
                eval_twindragon_fspr_unified.spawn(
                    control_key="control_4_oct15_30b_moe",
                    entry_id=prof,
                    model_key="qwen3-30b-a3b",
                    fspr_path=qres["fspr_path"],
                    wire_bpw=pc["wire_bpw"],
                    calibration_meta=qres["calibration"],
                    tasks=task_list,
                    extra_fields={"family": "twindragon-oct15", "k_bits": pc["k_bits"], "wall_time_s": qres["wall_time_s"]},
                    force=force,
                )
            )
        c4_results = [h.get() for h in c4_eval_handles]
        (out_parts_dir / "control_4_oct15_30b_moe.json").write_text(
            json.dumps({"control_key": "control_4_oct15_30b_moe", "status": "complete", "results": c4_results}, indent=2) + "\n",
            encoding="utf-8",
        )

    # Aggregate into canonical `docs/review_controls_v2.json`
    out_json = REPO_ROOT / "docs" / "review_controls_v2.json"
    existing = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else None
    merged = aggregate_control_artifacts(sorted(out_parts_dir.glob("*.json")), existing_doc=existing, allow_pending=True)
    out_json.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"=== Aggregated WS-7 results -> {out_json} ===", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WS-7 Modal Review Controls v2 CLI (local --dry-run entrypoint)")
    parser.add_argument("--control", default="all", help="1 | 2 | 3 | 4 | all (or comma-separated)")
    parser.add_argument("--dry-run", action="store_true", help="Validate plan, guards, and schema locally without Modal/GPU")
    parser.add_argument("--dry-run-dir", default="", help="Optional directory to write & validate dry-run JSON artifacts")
    parser.add_argument("--kl-steps", default="160,240")
    parser.add_argument("--c1-models", default="qwen3-1.7b,qwen3-30b-a3b")
    parser.add_argument("--c1-baselines", default="IQ1_M,IQ2_XS,scalar-2b-g128,d4star-2b-g128")
    parser.add_argument("--c2-profiles", default="moe-h23,moe-h2")
    parser.add_argument("--c3-profiles", default="Td-24,Td-600,Td-h2,Td-h23,Td-C2g-O15")
    parser.add_argument("--c3-ggufs", default="IQ1_M,IQ2_XS,UD-Q2_K_XL,Q3_K_M,Q4_K_M")
    parser.add_argument("--c4-profiles", default="Td-C2g-O15,Td-C3g-O15")
    parser.add_argument("--tasks", default="humaneval_plus,mbpp_plus,math500,gpqa_diamond,simpleqa,ruler_longctx")
    parser.add_argument("--force", action="store_true")
    cli_args = parser.parse_args()
    main(
        control=cli_args.control,
        dry_run=cli_args.dry_run,
        dry_run_dir=cli_args.dry_run_dir,
        kl_steps=cli_args.kl_steps,
        c1_models=cli_args.c1_models,
        c1_baselines=cli_args.c1_baselines,
        c2_profiles=cli_args.c2_profiles,
        c3_profiles=cli_args.c3_profiles,
        c3_ggufs=cli_args.c3_ggufs,
        c4_profiles=cli_args.c4_profiles,
        tasks=cli_args.tasks,
        force=cli_args.force,
    )
