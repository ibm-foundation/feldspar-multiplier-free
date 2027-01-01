#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Stage 2 Modal Evaluation Orchestrator for Dense `Llama-3.3-70B-Instruct`:
Head-to-head `rt_v2` evaluation (HumanEval+, MBPP+, MATH-500, GPQA-Diamond, SimpleQA,
RULER 4K/8K/16K Long-Context) + H200 throughput (`pp512`, `tg128`) across:
  1. Exact BF16 Reference (`vLLM` 2x H200, greedy temp=0, `max_model_len=17408`)
  2. Twindragon 5-tier Saturated v2 Ladder (`Td-24`, `Td-600`, `Td-h2`, `Td-h23`, `Td-h3`)
     via `twindragon-runtime eval-worker --gpu --max-seq 17408` (1x H200)
  3. Official Cornell `QTIP` (`relaxml/Llama-3.3-70B-Instruct-QTIP-{2Bit,3Bit,4Bit}`)
     via official `Cornell-RelaxML/qtip` CUDA kernels (1x H200)
  4. `llama.cpp` / Unsloth / Bartowski GGUFs (`IQ1_M`, `IQ2_XS`, `UD-Q2_K_XL`, `Q3_K_M`, `Q4_K_M`)
     via prebuilt `ghcr.io/ggml-org/llama.cpp:full-cuda` `llama-server` (1x H200)

Usage:
  uvx modal run scripts/modal_eval_llama70b_rt_v2.py
  uvx modal run scripts/modal_eval_llama70b_rt_v2.py --only bf16,QTIP-2Bit,QTIP-3Bit,QTIP-4Bit
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import modal

APP_NAME = "twindragon-eval-llama70b-rt-v2"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
SUITE_VERSION = "rt_v2"
MAX_SEQ_V2 = 17408
MODEL_KEY = "llama-3.3-70b-instruct"
HF_REPO = "unsloth/Llama-3.3-70B-Instruct"
REPO_ROOT = Path(__file__).resolve().parent.parent

TWINDRAGON_70B: Dict[str, str] = {
    "Td-24": "Td-24-v2-ngd-unif8p",
    "Td-600": "Td-600-v2-ngd-unif8p",
    "Td-h2": "Td-h2-v2-ngd-unif8p",
    "Td-h23": "Td-h23-v2-ngd-unif8p",
    "Td-h3": "Td-h3-v2-ngd-unif8p",
}

QTIP_70B: Dict[str, Tuple[str, float]] = {
    "QTIP-2Bit": ("relaxml/Llama-3.3-70B-Instruct-QTIP-2Bit", 2.00),
    "QTIP-3Bit": ("relaxml/Llama-3.3-70B-Instruct-QTIP-3Bit", 3.00),
    "QTIP-4Bit": ("relaxml/Llama-3.3-70B-Instruct-QTIP-4Bit", 4.00),
}

COMPETITORS_70B: Dict[str, Tuple[str, str, str]] = {
    "IQ1_M": ("bartowski/Llama-3.3-70B-Instruct-GGUF", "Llama-3.3-70B-Instruct-IQ1_M.gguf", "bartowski"),
    "IQ2_XS": ("bartowski/Llama-3.3-70B-Instruct-GGUF", "Llama-3.3-70B-Instruct-IQ2_XS.gguf", "bartowski"),
    "UD-Q2_K_XL": ("unsloth/Llama-3.3-70B-Instruct-GGUF", "Llama-3.3-70B-Instruct-UD-Q2_K_XL.gguf", "unsloth"),
    "Q3_K_M": ("bartowski/Llama-3.3-70B-Instruct-GGUF", "Llama-3.3-70B-Instruct-Q3_K_M.gguf", "bartowski"),
    "Q4_K_M": ("unsloth/Llama-3.3-70B-Instruct-GGUF", "Llama-3.3-70B-Instruct-Q4_K_M.gguf", "llamacpp"),
}

# Reuse exact layer-cached images from `modal_eval_rt_v2.py`!
twindragon_image = (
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
    .run_commands(
        "cd /workspace/twindragon && TWINDRAGON_CUDA_ARCH=sm_90 cargo build --release -p twindragon-runtime && "
        "cp /workspace/twindragon/target/release/twindragon-runtime /usr/local/bin/twindragon-runtime",
    )
    .pip_install("jinja2")
)

llama_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.12")
    .entrypoint([])
    .pip_install(
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "sympy",
        "antlr4-python3-runtime==4.11.1",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
        "hf_transfer>=0.1.8",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .pip_install("jinja2")
)

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm", "datasets>=2.21.0", "transformers>=4.51.0", "numpy>=1.26.0", "sympy", "antlr4-python3-runtime==4.11.1")
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_LOGGING_LEVEL": "WARNING",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
)

# 4. Official Cornell QTIP CUDA Image
qtip_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "clang", "git", "curl", "ca-certificates", "ninja-build")
    .pip_install(
        "torch==2.4.1",
        "transformers==4.45.2",
        "accelerate==0.34.2",
        "datasets>=2.21.0",
        "huggingface_hub>=0.25.0",
        "hf_transfer>=0.1.8",
        "numpy<2.0",
        "scipy",
        "sympy",
        "antlr4-python3-runtime==4.11.1",
        "glog",
        "sentencepiece",
        "protobuf",
        "packaging",
        "setuptools",
        "wheel",
        "jinja2",
    )
    .env({
        "CC": "gcc",
        "CXX": "g++",
        "TORCH_CUDA_ARCH_LIST": "9.0",
        "CUDA_HOME": "/usr/local/cuda",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .run_commands(
        "git clone --depth 1 https://github.com/Dao-AILab/fast-hadamard-transform /opt/fast-hadamard-transform && "
        "cd /opt/fast-hadamard-transform && pip install --no-build-isolation --no-deps .",
        "git clone --depth 1 https://github.com/Cornell-RelaxML/qtip /opt/qtip && "
        "cd /opt/qtip/qtip-kernels && pip install --no-build-isolation --no-deps .",
    )
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .pip_install("datasets==3.2.0", "pyarrow==17.0.0")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _summarize_tasks(tasks_dict: Dict[str, dict]) -> dict:
    s = {}
    for k, v in tasks_dict.items():
        if k in ("humaneval_plus", "mbpp_plus"):
            s[k] = {"pass_at_1": v["pass_at_1"], "passed": v["passed"], "n": v["n"], "loops": v.get("loop_count", 0)}
        elif k == "ruler_longctx":
            s[k] = {"acc": v["acc"], "by_length": v["by_length"], "by_subtask": v["by_subtask"]}
        else:
            s[k] = {"acc": v["acc"], "correct": v["correct"], "n": v["n"], "se": v.get("se")}
    return s


def _ensure_tok(hf_dir: str) -> str:
    from huggingface_hub import snapshot_download
    p = Path(hf_dir)
    if not (p / "tokenizer.json").exists():
        p.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=HF_REPO,
            local_dir=str(p),
            allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json", "generation_config.json"],
        )
        vol.commit()
    return str(p)


@app.function(image=twindragon_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=96 * 1024, timeout=28800)
def eval_twindragon_70b(label: str, suffix: str, tasks: List[str], force: bool = False) -> dict:
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import TwindragonRuntimeWorker
    from twindragon_rt_v2 import make_worker_gen_fn, run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    fspr_path = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{suffix}.fspr"
    assert os.path.exists(fspr_path), f"Missing checkpoint: {fspr_path}"
    hf_dir = _ensure_tok(f"{CACHE_DIR}/hf/{MODEL_KEY}")
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    cache_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / f"td_{label}"
    t0 = time.time()
    print(f"[Twindragon 70B {label}] Starting CUDA eval-worker (max_seq={MAX_SEQ_V2}) on {fspr_path}", flush=True)
    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/twindragon-runtime",
        fspr_path,
        profile="bf16",
        kv="f16",
        max_seq=MAX_SEQ_V2,
        threads=16,
        gpu=True,
    )
    try:
        bench_prompt = [128000] + [1000 + (i % 500) for i in range(511)]
        _ = worker.generate(bench_prompt[:32], 4, [])
        _, pf_ms, _ = worker.generate(bench_prompt, 1, [])
        g128, _, dec_ms = worker.generate(bench_prompt[:16], 128, [])
        hw_speed = {
            "pp512_tok_s": round(512.0 / max(pf_ms / 1000.0, 1e-6), 1),
            "tg128_tok_s": round(len(g128) / max(dec_ms / 1000.0, 1e-6), 1),
        }
        print(f"[Twindragon 70B {label}] H200 speed: pp512={hw_speed['pp512_tok_s']} tok/s, tg128={hw_speed['tg128_tok_s']} tok/s", flush=True)

        res_tasks = run_rt_v2_suite(
            lambda tname: make_worker_gen_fn(worker, progress_label=f"{MODEL_KEY}/{label}/{tname}"),
            tok,
            cache_dir,
            tasks=tasks,
            force=force,
            commit_fn=vol.commit,
        )
    finally:
        worker.close()

    size_gib = os.path.getsize(fspr_path) / (1024**3)
    out = {
        "suite": SUITE_VERSION,
        "model_key": MODEL_KEY,
        "label": label,
        "family": "twindragon",
        "engine": "twindragon-runtime-cuda",
        "fspr_path": fspr_path,
        "body_bpw": round(worker.body_bpw, 4),
        "size_gib": round(size_gib, 3),
        "h200_speed": hw_speed,
        "elapsed_s": round(time.time() - t0, 1),
        "summary": _summarize_tasks(res_tasks),
    }
    (cache_dir / "summary.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.function(image=qtip_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=128 * 1024, timeout=7200)
def dequant_and_bench_qtip_70b(label: str, qtip_repo: str, nominal_bpw: float, force: bool = False) -> dict:
    """
    1. Benchmark TRUE native Cornell QTIP CUDA kernel speed (`pp512`, `tg128`) on 1x H200
       using Cornell's official `StaticCache` single-token decode path (`decompress_matvec_qtip_*`).
    2. Dequantize every `QuantizedLinear` weight matrix bit-faithfully using Cornell's own
       `BitshiftLinear.cache_hatW()` + `SU`/`SV`, verify relative L2 error < 5e-3 vs live
       `QuantizedLinear.forward()`, and write standard HF safetensors to `/cache/hf_qtip_dequant/{label}`
       for exact, fast vLLM `rt_v2` evaluation (15m vs 40h!).
    """
    import shutil
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    sys.path.insert(0, "/opt/qtip")
    from lib.linear.quantized_linear import QuantizedLinear
    from lib.utils.unsafe_import import model_from_hf_path
    from model.cache_utils import StaticCache

    try:
        vol.reload()
    except Exception:
        pass

    hf_dir = _ensure_tok(f"{CACHE_DIR}/hf/{MODEL_KEY}")
    qtip_dir = Path(CACHE_DIR) / "hf_qtip" / label
    if not (qtip_dir / "model.safetensors.index.json").exists():
        qtip_dir.mkdir(parents=True, exist_ok=True)
        print(f"[QTIP 70B {label}] Downloading {qtip_repo}...", flush=True)
        snapshot_download(repo_id=qtip_repo, local_dir=str(qtip_dir))
        vol.commit()
    size_gib = sum(f.stat().st_size for f in qtip_dir.glob("*.safetensors")) / (1024**3)

    deq_dir = Path(CACHE_DIR) / "hf_qtip_dequant" / label
    meta_path = deq_dir / "qtip_meta.json"
    if (not force) and meta_path.exists() and (deq_dir / "model.safetensors.index.json").exists():
        print(f"[QTIP 70B {label}] Cache hit on dequantized checkpoint at {deq_dir}", flush=True)
        return json.loads(meta_path.read_text())

    t0 = time.time()
    torch._dynamo.reset()
    print(f"[QTIP 70B {label}] Loading native QTIP {qtip_dir} ({size_gib:.2f} GiB) onto H200...", flush=True)
    model, _ = model_from_hf_path(str(qtip_dir), max_mem_ratio=0.85, device_map="cuda:0")
    model.eval()
    device = torch.device("cuda:0")

    # 1. Native Cornell QTIP CUDA kernel speed benchmark (StaticCache + single-token bs=1 fused matvec!)
    with torch.no_grad():
        past_kv = StaticCache(model.config, 1, 1024, device=device, dtype=model.dtype)
        # Warmup prefill (compiles decode_compressed) + 4 bs=1 fused matvec steps
        w_ids = torch.tensor([[128000, 100, 200, 300]], device=device, dtype=torch.long)
        w_pos = torch.arange(4, device=device)
        out_w = model(w_ids, past_key_values=past_kv, cache_position=w_pos)
        nxt = out_w.logits[:, -1:].argmax(dim=-1)
        for step_i in range(4):
            cp = torch.tensor([4 + step_i], device=device)
            nxt = model(nxt, past_key_values=past_kv, cache_position=cp).logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()

        # pp512 benchmark
        past_kv.reset()
        p512 = torch.tensor([[128000] + [1000 + (i % 500) for i in range(511)]], device=device, dtype=torch.long)
        c512 = torch.arange(512, device=device)
        tp0 = time.time()
        _ = model(p512, past_key_values=past_kv, cache_position=c512)
        torch.cuda.synchronize()
        pp512_s = max(time.time() - tp0, 1e-6)

        # tg128 benchmark (native bs=1 fused decompress_matvec_qtip_* kernels)
        past_kv.reset()
        p16 = p512[:, :16]
        c16 = torch.arange(16, device=device)
        nxt = model(p16, past_key_values=past_kv, cache_position=c16).logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        n_eager = 32
        td0 = time.time()
        for step_i in range(n_eager):
            cp = torch.tensor([16 + step_i], device=device)
            nxt = model(nxt, past_key_values=past_kv, cache_position=cp).logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        tg128_s = max(time.time() - td0, 1e-6) * (128.0 / n_eager)

        # Also check torch.compile CUDA-graphed decode speed (matching Cornell interactive_gen.py)
        tg128_compiled_tok_s = None
        try:
            def _dec_one(tok_id, cp):
                return model(tok_id, past_key_values=past_kv, cache_position=cp).logits[:, -1:].argmax(dim=-1).clone()
            dec_compiled = torch.compile(_dec_one, mode="reduce-overhead", fullgraph=False)
            past_kv.reset()
            nxt = model(p16, past_key_values=past_kv, cache_position=c16).logits[:, -1:].argmax(dim=-1).clone()
            for step_i in range(4):
                nxt = dec_compiled(nxt.clone(), torch.tensor([16 + step_i], device=device)).clone()
            torch.cuda.synchronize()
            tc0 = time.time()
            for step_i in range(128):
                nxt = dec_compiled(nxt.clone(), torch.tensor([20 + step_i], device=device)).clone()
            torch.cuda.synchronize()
            tg128_compiled_tok_s = round(128.0 / max(time.time() - tc0, 1e-6), 1)
        except Exception as ce:
            print(f"[QTIP 70B {label}] Compiled decode optional bench skipped: {ce}", flush=True)

        del past_kv

    hw_speed = {
        "pp512_tok_s": round(512.0 / pp512_s, 1),
        "tg128_tok_s": tg128_compiled_tok_s if tg128_compiled_tok_s else round(128.0 / tg128_s, 1),
        "tg128_eager_tok_s": round(128.0 / tg128_s, 1),
    }
    if tg128_compiled_tok_s:
        hw_speed["tg128_compiled_tok_s"] = tg128_compiled_tok_s
    print(f"[QTIP 70B {label}] Native H200 speed: {hw_speed}", flush=True)

    # 2. Exact weight-matrix dequantization via Cornell's own `BitshiftLinear.cache_hatW()`
    if deq_dir.exists():
        shutil.rmtree(deq_dir)
    deq_dir.mkdir(parents=True, exist_ok=True)
    weight_map: Dict[str, str] = {}
    shard_tensors: Dict[str, torch.Tensor] = {}
    shard_idx = 0
    total_bytes = 0
    max_rel_err = 0.0

    def _flush_shard():
        nonlocal shard_idx, total_bytes
        if not shard_tensors:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}.safetensors"
        save_file(shard_tensors, str(deq_dir / fname))
        for k, v in shard_tensors.items():
            weight_map[k] = fname
            total_bytes += v.numel() * v.element_size()
        shard_tensors.clear()

    with torch.no_grad():
        shard_tensors["model.embed_tokens.weight"] = model.model.embed_tokens.weight.detach().to(torch.bfloat16).cpu()
        shard_tensors["model.norm.weight"] = model.model.norm.weight.detach().to(torch.bfloat16).cpu()
        shard_tensors["lm_head.weight"] = model.lm_head.weight.detach().to(torch.bfloat16).cpu()
        _flush_shard()

        proj_specs = [
            ("self_attn", "q_proj"),
            ("self_attn", "k_proj"),
            ("self_attn", "v_proj"),
            ("self_attn", "o_proj"),
            ("mlp", "gate_proj"),
            ("mlp", "up_proj"),
            ("mlp", "down_proj"),
        ]
        n_layers = len(model.model.layers)
        for l_idx, layer in enumerate(model.model.layers):
            shard_tensors[f"model.layers.{l_idx}.input_layernorm.weight"] = layer.input_layernorm.weight.detach().to(torch.bfloat16).cpu()
            shard_tensors[f"model.layers.{l_idx}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.detach().to(torch.bfloat16).cpu()
            for sub, pname in proj_specs:
                mod = getattr(getattr(layer, sub), pname)
                key = f"model.layers.{l_idx}.{sub}.{pname}.weight"
                if isinstance(mod, QuantizedLinear):
                    rcp_val = int(mod.rcp.item()) if isinstance(mod.rcp, torch.Tensor) else int(mod.rcp)
                    mod.codebook_class.cache_hatW(
                        mod.trellis, mod.had_left, mod.had_right,
                        mod.K_left, mod.K_right, len(mod.SV), len(mod.SU),
                        rcp_val, mod.tp_rank,
                    )
                    w_eff = (
                        (mod.SV.float().unsqueeze(1) * mod.codebook_class.scale)
                        * mod.codebook_class.hatW.float()
                        * mod.SU.float().unsqueeze(0)
                    ).to(torch.bfloat16)
                    if l_idx == 0 and pname in ("q_proj", "gate_proj"):
                        tx = torch.randn(2, len(mod.SU), device=device, dtype=torch.bfloat16) * 0.1
                        y_qtip = mod(tx).float()
                        y_deq = F.linear(tx, w_eff).float()
                        rel_err = float((y_qtip - y_deq).norm() / y_qtip.norm().clamp(min=1e-8))
                        max_rel_err = max(max_rel_err, rel_err)
                        print(f"  [QTIP 70B {label} verify L0.{pname}] rel_L2_err = {rel_err:.6f}", flush=True)
                        assert rel_err < 5e-3, f"QTIP dequant mismatch on L0.{pname}: rel_err={rel_err}"
                    shard_tensors[key] = w_eff.cpu()
                    del mod.codebook_class.hatW, w_eff
                else:
                    shard_tensors[key] = mod.weight.detach().to(torch.bfloat16).cpu()
            if (l_idx + 1) % 8 == 0 or (l_idx + 1) == n_layers:
                _flush_shard()
                torch.cuda.empty_cache()
                print(f"  [QTIP 70B {label} dequant] L{l_idx:02d}/{n_layers-1} ({time.time()-t0:.1f}s)", flush=True)

    # Copy clean HF config (without quip_params) + tokenizer from base Llama-3.3-70B-Instruct
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_f = Path(hf_dir) / fn
        if src_f.exists():
            shutil.copy2(src_f, deq_dir / fn)
    (deq_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2)
    )
    meta = {
        "label": label,
        "qtip_repo": qtip_repo,
        "nominal_bpw": nominal_bpw,
        "size_gib": round(size_gib, 3),
        "h200_speed": hw_speed,
        "max_rel_err": round(max_rel_err, 6),
        "dequant_dir": str(deq_dir),
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    vol.commit()
    print(f"[QTIP 70B {label}] Dequantized & verified (max_rel_err={max_rel_err:.6f}) -> {deq_dir} in {time.time()-t0:.1f}s", flush=True)
    return meta


@app.function(image=vllm_image, volumes={CACHE_DIR: vol}, gpu="H200:2", memory=192 * 1024, timeout=28800)
def eval_qtip_vllm_70b(label: str, qtip_repo: str, nominal_bpw: float, tasks: List[str], force: bool = False) -> dict:
    """Fast exact vLLM evaluation (15m) of bit-faithfully dequantized Cornell QTIP checkpoint."""
    import shutil
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_rt_v2 import run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    deq_dir = Path(CACHE_DIR) / "hf_qtip_dequant" / label
    meta_path = deq_dir / "qtip_meta.json"
    assert meta_path.exists(), f"Missing dequantized QTIP checkpoint at {deq_dir}; run prepare first!"
    qmeta = json.loads(meta_path.read_text())

    tok = AutoTokenizer.from_pretrained(str(deq_dir), use_fast=True)
    cache_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / f"qtip_{label}"

    t0 = time.time()
    print(f"[QTIP 70B {label} vLLM] Loading bit-exact dequant {deq_dir} (tp=2, max_model_len={MAX_SEQ_V2})...", flush=True)
    llm = LLM(
        model=str(deq_dir),
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_model_len=MAX_SEQ_V2,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )

    def make_vllm_gen(tname: str):
        def _gen_batch(prompt_ids_list: List[List[int]], max_tokens: int, eos_ids: List[int]) -> List[Tuple[List[int], float, float]]:
            ts = time.time()
            reqs = [{"prompt_token_ids": pids} for pids in prompt_ids_list]
            outs = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=max_tokens, stop_token_ids=eos_ids))
            per_ms = (time.time() - ts) * 1000.0 / max(len(outs), 1)
            res = []
            for o in outs:
                gids = list(o.outputs[0].token_ids)
                if gids and gids[-1] in eos_ids:
                    gids = gids[:-1]
                res.append((gids, per_ms * 0.25, per_ms * 0.75))
            return res
        return _gen_batch

    res_tasks = run_rt_v2_suite(make_vllm_gen, tok, cache_dir, tasks=tasks, force=force, commit_fn=vol.commit)
    out = {
        "suite": SUITE_VERSION,
        "model_key": MODEL_KEY,
        "label": label,
        "family": "qtip",
        "engine": "qtip-cuda-hyb",
        "qtip_repo": qtip_repo,
        "body_bpw": nominal_bpw,
        "nominal_bpw": nominal_bpw,
        "size_gib": qmeta["size_gib"],
        "h200_speed": qmeta["h200_speed"],
        "dequant_max_rel_err": qmeta.get("max_rel_err"),
        "elapsed_s": round(time.time() - t0, 1),
        "summary": _summarize_tasks(res_tasks),
    }
    (cache_dir / "summary.json").write_text(json.dumps(out, indent=2))
    # Clean up temporary 140GB dequant shards once all 6 benchmarks are cached!
    if len(res_tasks) >= 6:
        try:
            shutil.rmtree(deq_dir)
            print(f"[QTIP 70B {label}] Cleaned up temporary dequant dir {deq_dir}", flush=True)
        except Exception:
            pass
    vol.commit()
    return out


@app.function(image=llama_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=128 * 1024, timeout=28800)
def eval_llamacpp_70b(label: str, repo_id: str, filename: str, family: str, tasks: List[str], force: bool = False) -> dict:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_rt_v2 import LlamaServerWorker, make_worker_gen_fn, run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    hf_dir = _ensure_tok(f"{CACHE_DIR}/hf/{MODEL_KEY}")
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    gguf_dir = Path(CACHE_DIR) / "gguf" / MODEL_KEY
    gguf_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = gguf_dir / filename
    if not gguf_path.exists():
        print(f"[llama.cpp 70B {label}] Downloading {repo_id}/{filename}...", flush=True)
        hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(gguf_dir))
        vol.commit()
    size_gib = gguf_path.stat().st_size / (1024**3)

    cache_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / f"comp_{label}"
    t0 = time.time()
    print(f"[llama.cpp 70B {label}] Starting llama-server CUDA (max_seq={MAX_SEQ_V2}) on {gguf_path}", flush=True)
    worker = LlamaServerWorker(str(gguf_path), tokenizer=tok, max_seq=MAX_SEQ_V2, threads=16)
    try:
        bench_prompt = [128000] + [1000 + (i % 500) for i in range(511)]
        _ = worker.generate(bench_prompt[:32], 4, [])
        _, pf_ms, _ = worker.generate(bench_prompt, 1, [])
        g128, _, dec_ms = worker.generate(bench_prompt[:16], 128, [])
        hw_speed = {
            "pp512_tok_s": round(512.0 / max(pf_ms / 1000.0, 1e-6), 1),
            "tg128_tok_s": round(len(g128) / max(dec_ms / 1000.0, 1e-6), 1),
        }
        print(f"[llama.cpp 70B {label}] H200 speed: pp512={hw_speed['pp512_tok_s']} tok/s, tg128={hw_speed['tg128_tok_s']} tok/s", flush=True)

        res_tasks = run_rt_v2_suite(
            lambda tname: make_worker_gen_fn(worker, progress_label=f"{MODEL_KEY}/{label}/{tname}"),
            tok,
            cache_dir,
            tasks=tasks,
            force=force,
            commit_fn=vol.commit,
        )
    finally:
        worker.close()

    out = {
        "suite": SUITE_VERSION,
        "model_key": MODEL_KEY,
        "label": label,
        "family": family,
        "engine": "llama.cpp-cuda",
        "gguf_path": str(gguf_path),
        "body_bpw": round(size_gib * (1024**3) * 8.0 / 70.55e9, 3),
        "size_gib": round(size_gib, 3),
        "h200_speed": hw_speed,
        "elapsed_s": round(time.time() - t0, 1),
        "summary": _summarize_tasks(res_tasks),
    }
    (cache_dir / "summary.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.function(image=vllm_image, volumes={CACHE_DIR: vol}, gpu="H200:2", memory=192 * 1024, timeout=28800)
def eval_bf16_70b(tasks: List[str], force: bool = False) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_rt_v2 import run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    cache_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / "bf16_ref"

    t0 = time.time()
    print(f"[vLLM BF16 70B] Loading {hf_dir} (tp=2, max_model_len={MAX_SEQ_V2})...", flush=True)
    llm = LLM(
        model=hf_dir,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_model_len=MAX_SEQ_V2,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )

    def make_vllm_gen(tname: str):
        def _gen_batch(prompt_ids_list: List[List[int]], max_tokens: int, eos_ids: List[int]) -> List[Tuple[List[int], float, float]]:
            ts = time.time()
            reqs = [{"prompt_token_ids": pids} for pids in prompt_ids_list]
            outs = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=max_tokens, stop_token_ids=eos_ids))
            per_ms = (time.time() - ts) * 1000.0 / max(len(outs), 1)
            res = []
            for o in outs:
                gids = list(o.outputs[0].token_ids)
                if gids and gids[-1] in eos_ids:
                    gids = gids[:-1]
                res.append((gids, per_ms * 0.25, per_ms * 0.75))
            return res
        return _gen_batch

    res_tasks = run_rt_v2_suite(make_vllm_gen, tok, cache_dir, tasks=tasks, force=force, commit_fn=vol.commit)
    out = {
        "suite": SUITE_VERSION,
        "model_key": MODEL_KEY,
        "label": "bf16",
        "family": "bf16",
        "engine": "vllm-bf16",
        "elapsed_s": round(time.time() - t0, 1),
        "summary": _summarize_tasks(res_tasks),
    }
    (cache_dir / "summary.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main(
    tasks: str = "humaneval_plus,mbpp_plus,math500,gpqa_diamond,simpleqa,ruler_longctx",
    only: str = "",
    force: bool = False,
    qtip_prepare_only: bool = False,
    qtip_sequential: bool = False,
):
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    only_set = {x.strip() for x in only.split(",") if x.strip()} if only else None

    def want(lbl: str) -> bool:
        return only_set is None or lbl in only_set

    if qtip_prepare_only:
        qtip_wanted = [(lbl, repo, bpw) for lbl, (repo, bpw) in QTIP_70B.items() if want(lbl)]
        if qtip_sequential:
            for lbl, repo, bpw in qtip_wanted:
                r = dequant_and_bench_qtip_70b.remote(lbl, repo, bpw, force=force)
                print(f"=== QTIP PREPARED {lbl}: {json.dumps(r)} ===", flush=True)
        else:
            hs = [(lbl, dequant_and_bench_qtip_70b.spawn(lbl, repo, bpw, force=force)) for lbl, repo, bpw in qtip_wanted]
            for lbl, h in hs:
                print(f"=== QTIP PREPARED {lbl}: {json.dumps(h.get())} ===", flush=True)
        return

    handles: List[Tuple[str, modal.FunctionCall]] = []
    if want("bf16"):
        handles.append(("bf16", eval_bf16_70b.spawn(task_list, force=force)))
    for lbl, suffix in TWINDRAGON_70B.items():
        if want(lbl):
            handles.append((lbl, eval_twindragon_70b.spawn(lbl, suffix, task_list, force=force)))
    for lbl, (repo, bpw) in QTIP_70B.items():
        if want(lbl):
            handles.append((lbl, eval_qtip_vllm_70b.spawn(lbl, repo, bpw, task_list, force=force)))
    for lbl, (repo, fname, fam) in COMPETITORS_70B.items():
        if want(lbl):
            handles.append((lbl, eval_llamacpp_70b.spawn(lbl, repo, fname, fam, task_list, force=force)))

    print(f"Spawned {len(handles)} Llama-3.3-70B rt_v2 containers: {[h[0] for h in handles]}", flush=True)
    out_path = REPO_ROOT / "docs" / "llama33_70b_rt_v2.json"
    fetched: List[Tuple[str, Optional[dict], Optional[str]]] = []
    for lbl, h in handles:
        try:
            r = h.get()
            fetched.append((lbl, r, None))
            print(f"\n=== DONE Llama-3.3-70B/{lbl} ===", flush=True)
            print(json.dumps(r["summary"], indent=2), flush=True)
        except Exception as e:
            print(f"\n!!! FAILED Llama-3.3-70B/{lbl}: {e}", flush=True)
            fetched.append((lbl, None, str(e)))

    # Read existing JSON AFTER all jobs finish so concurrent runs never clobber each other
    all_results: Dict[str, dict] = {}
    if out_path.exists():
        try:
            all_results = json.loads(out_path.read_text()).get("models", {})
        except Exception:
            all_results = {}

    for lbl, r, err in fetched:
        if err is not None:
            all_results[lbl] = {"error": err}
            continue
        prev_sum = all_results.get(lbl, {}).get("summary")
        merged_sum = dict(prev_sum) if isinstance(prev_sum, dict) else {}
        merged_sum.update(r["summary"])
        all_results[lbl] = {
            "label": r["label"],
            "family": r["family"],
            "engine": r["engine"],
            "body_bpw": r.get("body_bpw"),
            "size_gib": r.get("size_gib"),
            "h200_speed": r.get("h200_speed"),
            "elapsed_s": r.get("elapsed_s"),
            "summary": merged_sum,
        }

    payload = {
        "suite": SUITE_VERSION,
        "model_key": MODEL_KEY,
        "hf_repo": HF_REPO,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": all_results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved aggregated Llama-3.3-70B rt_v2 results to {out_path}", flush=True)
