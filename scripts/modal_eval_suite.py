#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Real-Engine Modal Evaluation Suite for Twindragon (`twindragon-runtime` binary!).

NO fake-dequantized PyTorch weights! Compiles the ACTUAL Rust `twindragon-runtime` inference engine
(native AVX2/AVX-512 + OpenBLAS, bit-exact `HTwistDot` A7/A8 integer activations, online RHT,
quantized `lm_head`, real F16/I8 KV cache) and evaluates `.fspr` v3 checkpoints + HF BF16 directly
on Modal parallel CPU workers across:

  1. Real-Engine Multi-Domain PPL + Exact KL-Divergence vs Real-Engine BF16:
       - WikiText-2 test, C4 validation, GSM8K math, MBPP Python code (4 x 4 x 512 = 4,080 scored tok)
       - Exact per-token paired ΔKL ± 95% CI, paired win-rate, Top-1 & Top-5 token agreement
  2. Real-Engine Execution-Verified Python Coding (`HumanEval` — all 164 problems executed!)
       - Sharded across parallel workers per checkpoint; reports exact `pass@1`, loop rate, tok/s
  3. Real-Engine Generative Multi-Step Math (`GSM8K` — 128 problems, 3-shot CoT greedy decode)
       - Sharded across parallel workers; reports exact EM, paired McNemar, loop rate, tok/s
  4. Real-Engine 10-Choice Hard Reasoning (`MMLU-Pro` — 300 stratified questions, KV-cached!)
       - Sharded across parallel workers; reports exact accuracy ± SE + paired McNemar vs full-ldlq

Usage:
  uvx modal run scripts/modal_eval_suite.py --model qwen3-30b-a3b
  uvx modal run scripts/modal_eval_suite.py --model qwen3-30b-a3b --targets bf16,moe-h23-full-ldlq,moe-h23-gauge-ldlq
  uvx modal run scripts/modal_eval_suite.py --model qwen3-30b-a3b --tasks fidelity,humaneval
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import modal

APP_NAME = "twindragon-real-runtime-eval"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
SUITE_VERSION = "rt_v1"

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_QWEN30B_TARGETS = [
    "bf16",
    "moe-h34-mixed-full-ldlq",
    "moe-h34-mixed-gauge-ldlq",
    "moe-h3-mixed-full-ldlq",
    "moe-h3-mixed-gauge-ldlq",
    "moe-h23-mixed-full-ldlq",
    "moe-h23-mixed-gauge-ldlq",
    "moe-h2-mixed-gauge-ldlq",
]

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "build-essential",
        "curl",
        "pkg-config",
        "libopenblas-dev",
    )
    .pip_install(
        "numpy>=1.26.0",
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "huggingface_hub>=0.25.0",
        "sentencepiece",
        "protobuf",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
        "TWINDRAGON_USE_OPENBLAS": "1",
    })
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
    )
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/workspace/twindragon",
        copy=True,
        ignore=[
            "target",
            ".git",
            ".DS_Store",
            "**/.DS_Store",
            "*.fspr",
            "*.gguf",
            "*.safetensors",
            "paper",
        ],
    )
    .run_commands(
        "PATH=/root/.cargo/bin:$PATH RUSTFLAGS='-C target-feature=+avx2,+fma,+f16c' "
        "TWINDRAGON_USE_OPENBLAS=1 cargo build --release -p twindragon-runtime "
        "--manifest-path /workspace/twindragon/Cargo.toml && "
        "cp /workspace/twindragon/target/release/twindragon-runtime /usr/local/bin/twindragon-runtime",
    )
)

app = modal.App(APP_NAME, image=cpu_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _build_twindragon_runtime(threads: int) -> Tuple[str, dict]:
    env = os.environ.copy()
    env["PATH"] = f"/root/.cargo/bin:{env.get('PATH', '')}"
    env["TWINDRAGON_USE_OPENBLAS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = str(threads)

    bin_path = "/usr/local/bin/twindragon-runtime"
    if not os.path.exists(bin_path):
        raise RuntimeError(f"Prebuilt binary missing at {bin_path}")
    return bin_path, env


def _resolve_model_path(model_key: str, target: str) -> Tuple[str, str]:
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    if target == "bf16":
        return hf_dir, "bf16"
    fspr = f"{CACHE_DIR}/fspr/{model_key}-{target}.fspr"
    if not os.path.exists(fspr):
        raise FileNotFoundError(f"Missing .fspr checkpoint on volume: {fspr}")
    return fspr, "bf16"


@app.function(volumes={CACHE_DIR: vol}, cpu=32.0, memory=96 * 1024, timeout=7200)
def eval_fidelity_worker(
    model_key: str,
    target: str,
    kv: str = "f16",
    chunks_per_domain: int = 4,
    force: bool = False,
) -> dict:
    """Run real-engine multi-domain PPL + exact KL/Top-1/Top-5 vs real-engine BF16."""
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import (
        TwindragonRuntimeWorker,
        build_multidomain_probe_chunks,
        eval_multidomain_fidelity,
    )

    try:
        vol.reload()
    except Exception:
        pass

    out_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key / target / f"kv_{kv}"
    res_file = out_dir / "fidelity.json"
    ref_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key / f"bf16_ref_kv_{kv}_c{chunks_per_domain}"

    if (not force) and res_file.exists():
        if target != "bf16" or (ref_dir / "wikitext2_00.bin").exists():
            cached = json.loads(res_file.read_text())
            print(f"[cache hit] {target} fidelity -> PPL={cached['overall_ppl']} KL={cached['kl_mean']}", flush=True)
            return cached

    threads = 16
    bin_path, env = _build_twindragon_runtime(threads)
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    model_path, prof = _resolve_model_path(model_key, target)

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    chunks = build_multidomain_probe_chunks(tok, wikitext_path=wt_path, chunks_per_domain=chunks_per_domain, ctx=512)

    t0 = time.time()
    worker = TwindragonRuntimeWorker(
        bin_path, model_path, profile=prof, kv=kv, max_seq=600, threads=threads, env=env
    )
    try:
        res = eval_multidomain_fidelity(
            worker,
            chunks,
            ref_dir=ref_dir,
            kl_out_dir=out_dir / "kl_vecs",
            is_bf16_ref=(target == "bf16"),
            topk=128,
        )
        res["target"] = target
        res["body_bpw"] = worker.body_bpw
        res["body_mb"] = worker.body_mb
        res["kv"] = kv
        res["elapsed_s"] = round(time.time() - t0, 1)
    finally:
        worker.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(
        f"[{target}] REAL-ENGINE Fidelity ({res['elapsed_s']}s): "
        f"WT2={res['per_domain']['wikitext2']['ppl']} C4={res['per_domain']['c4_val']['ppl']} "
        f"GSM={res['per_domain']['gsm8k_text']['ppl']} Code={res['per_domain']['mbpp_code']['ppl']} | "
        f"KL={res['kl_mean']:.5f} Top1={res['top1_agree']}% Top5={res['top5_agree']}%",
        flush=True,
    )
    return res


@app.function(volumes={CACHE_DIR: vol}, cpu=32.0, memory=96 * 1024, timeout=7200)
def eval_task_shard(
    model_key: str,
    target: str,
    task: str,
    shard_idx: int,
    num_shards: int,
    kv: str = "f16",
    limit: int = 0,
    force: bool = False,
) -> dict:
    """Run one sharded real-engine benchmark (`humaneval`, `gsm8k`, or `mmlu_pro`) via `twindragon-runtime`."""
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import (
        TwindragonRuntimeWorker,
        eval_gsm8k_gen,
        eval_humaneval,
        eval_mmlu_pro,
    )

    try:
        vol.reload()
    except Exception:
        pass

    out_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key / target / f"kv_{kv}" / "shards"
    shard_file = out_dir / f"{task}_lim{limit}_s{shard_idx}of{num_shards}.json"
    if (not force) and shard_file.exists():
        cached = json.loads(shard_file.read_text())
        print(f"[cache hit] {target} {task} shard {shard_idx}/{num_shards}", flush=True)
        return cached

    threads = 16
    bin_path, env = _build_twindragon_runtime(threads)
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    model_path, prof = _resolve_model_path(model_key, target)
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    t0 = time.time()
    worker = TwindragonRuntimeWorker(
        bin_path, model_path, profile=prof, kv=kv, max_seq=2048, threads=threads, env=env
    )
    try:
        if task == "humaneval":
            res = eval_humaneval(worker, tok, max_tokens=256, shard_idx=shard_idx, num_shards=num_shards)
        elif task == "gsm8k":
            res = eval_gsm8k_gen(
                worker, tok, limit=limit if limit > 0 else 128, max_tokens=224,
                shard_idx=shard_idx, num_shards=num_shards,
            )
        elif task == "mmlu_pro":
            res = eval_mmlu_pro(
                worker, tok, limit=limit if limit > 0 else 300,
                shard_idx=shard_idx, num_shards=num_shards,
            )
        else:
            raise ValueError(f"Unknown task {task}")
        res["target"] = target
        res["elapsed_s"] = round(time.time() - t0, 1)
    finally:
        worker.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    shard_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"[{target}] {task} shard {shard_idx}/{num_shards} finished in {res['elapsed_s']}s", flush=True)
    return res


@app.function(volumes={CACHE_DIR: vol}, cpu=4.0, memory=8 * 1024, timeout=300)
def compute_paired_kl(model_key: str, kv: str, pairs: List[Tuple[str, str]]) -> List[dict]:
    import numpy as np

    try:
        vol.reload()
    except Exception:
        pass

    base_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key
    out = []
    for base_t, cand_t in pairs:
        fb = base_dir / base_t / f"kv_{kv}" / "kl_vecs" / "all_kl.npy"
        fc = base_dir / cand_t / f"kv_{kv}" / "kl_vecs" / "all_kl.npy"
        if not (fb.exists() and fc.exists()):
            continue
        kb = np.load(fb).astype(np.float64)
        kc = np.load(fc).astype(np.float64)
        diff = kc - kb
        mean_d = float(diff.mean())
        se_d = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        out.append({
            "baseline": base_t,
            "candidate": cand_t,
            "base_kl": round(float(kb.mean()), 5),
            "cand_kl": round(float(kc.mean()), 5),
            "delta_kl": round(mean_d, 5),
            "ci95": round(1.96 * se_d, 5),
            "rel_change_pct": round(100.0 * mean_d / max(float(kb.mean()), 1e-12), 2),
            "z_score": round(mean_d / max(se_d, 1e-12), 2),
            "cand_token_win_pct": round(float((kc < kb).mean()) * 100.0, 2),
            "n_tokens": int(len(diff)),
        })
    return out


def _merge_shards(task: str, shards: List[dict]) -> dict:
    all_items = []
    for s in shards:
        all_items.extend(s["items"])
    n = len(all_items)
    if task == "humaneval":
        ok = sum(1 for x in all_items if x["passed"])
        loops = sum(1 for x in all_items if x["looped"])
        p = ok / max(n, 1)
        return {
            "n": n,
            "passed": ok,
            "pass_at_1": round(100.0 * p, 2),
            "se": round(100.0 * math.sqrt(p * (1.0 - p) / max(n, 1)), 2),
            "loops": loops,
            "decode_tok_s": round(sum(s["decode_tok_s"] for s in shards) / max(len(shards), 1), 2),
            "items": all_items,
        }
    elif task == "gsm8k":
        ok = sum(1 for x in all_items if x["correct"])
        loops = sum(1 for x in all_items if x["looped"])
        p = ok / max(n, 1)
        return {
            "n": n,
            "correct": ok,
            "em": round(100.0 * p, 2),
            "se": round(100.0 * math.sqrt(p * (1.0 - p) / max(n, 1)), 2),
            "loops": loops,
            "decode_tok_s": round(sum(s["decode_tok_s"] for s in shards) / max(len(shards), 1), 2),
            "items": all_items,
        }
    else:
        ok = sum(1 for x in all_items if x["correct"])
        p = ok / max(n, 1)
        return {
            "n": n,
            "correct": ok,
            "acc": round(100.0 * p, 2),
            "se": round(100.0 * math.sqrt(p * (1.0 - p) / max(n, 1)), 2),
            "items": all_items,
        }


def _paired_mcnemar(base_items: List[dict], cand_items: List[dict], key_id: str, key_ok: str) -> dict:
    bmap = {x[key_id]: bool(x[key_ok]) for x in base_items}
    cmap = {x[key_id]: bool(x[key_ok]) for x in cand_items}
    common = sorted(set(bmap) & set(cmap))
    cand_wins = sum(1 for k in common if cmap[k] and not bmap[k])
    base_wins = sum(1 for k in common if bmap[k] and not cmap[k])
    both_ok = sum(1 for k in common if bmap[k] and cmap[k])
    discordant = cand_wins + base_wins
    z = (cand_wins - base_wins) / math.sqrt(max(discordant, 1))
    return {
        "n": len(common),
        "both_ok": both_ok,
        "cand_only_ok": cand_wins,
        "base_only_ok": base_wins,
        "delta_pct": round(100.0 * (cand_wins - base_wins) / max(len(common), 1), 2),
        "mcnemar_z": round(z, 2),
    }


@app.function(volumes={CACHE_DIR: vol}, cpu=32.0, memory=96 * 1024, timeout=600)
def diag_runtime_speed(model_key: str = "qwen3-30b-a3b") -> None:
    """Quick 30s timing diagnostic for twindragon-runtime on Modal CPU."""
    import platform

    print(f"CPU count={os.cpu_count()} arch={platform.machine()}", flush=True)
    for ob_t in (1, 8, 16, 32):
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = str(ob_t)
        t0 = time.time()
        p = subprocess.run(
            ["/usr/local/bin/twindragon-runtime", "bench", "--threads", "16", "--layers", "4", "--prompt-len", "128", "--gen", "16"],
            env=env, text=True, capture_output=True, timeout=60,
        )
        print(f"[bench OPENBLAS={ob_t}] rc={p.returncode} ({time.time()-t0:.2f}s)\n{p.stdout.strip()}", flush=True)
        if p.stderr.strip():
            print(f"  stderr: {p.stderr.strip()[:300]}", flush=True)

    # Test real Qwen3-30B-A3B .fspr 1 chunk of 128 tokens + 16 gen tokens!
    fspr = f"{CACHE_DIR}/fspr/{model_key}-moe-h23-gauge-ldlq.fspr"
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    for ob_t, rt_t in ((1, 16), (16, 16), (16, 32)):
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = str(ob_t)
        t0 = time.time()
        p = subprocess.run(
            [
                "/usr/local/bin/twindragon-runtime", "ppl", fspr,
                "--corpus", wt_path, "--tokenizer", f"{hf_dir}/tokenizer.json",
                "--chunks", "1", "--ctx", "256", "--threads", str(rt_t),
            ],
            env=env, text=True, capture_output=True, timeout=180,
        )
        print(f"[fspr ppl OPENBLAS={ob_t} threads={rt_t}] rc={p.returncode} ({time.time()-t0:.2f}s)\n{p.stdout.strip()}\n{p.stderr.strip()}", flush=True)


@app.local_entrypoint()
def main(
    model: str = "qwen3-30b-a3b",
    targets: str = "",
    tasks: str = "fidelity,humaneval,gsm8k,mmlu_pro",
    kv: str = "f16",
    shards: int = 4,
    gsm8k_limit: int = 128,
    mmlu_pro_limit: int = 300,
    force: bool = False,
    diag: bool = False,
    out_tag: str = "mixed",
):
    if diag:
        diag_runtime_speed.remote(model)
        return
    target_list = (
        [t.strip() for t in targets.split(",") if t.strip()]
        if targets.strip()
        else DEFAULT_QWEN30B_TARGETS
    )
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]

    print(f"=== TWINDRAGON REAL-ENGINE EVAL SUITE ({SUITE_VERSION}) ===")
    print(f"Engine: ACTUAL Rust `twindragon-runtime` binary (KV={kv}, real A7/A8 activations + RHT)")
    print(f"Model: {model} | Targets ({len(target_list)}): {target_list}")
    print(f"Tasks: {task_list} | Shards/task: {shards}")

    fid_results: Dict[str, dict] = {}
    if "fidelity" in task_list:
        # 1. Build real-engine BF16 reference probe first so all quantized checkpoints compare against it!
        if "bf16" in target_list:
            fid_results["bf16"] = eval_fidelity_worker.remote(model, "bf16", kv=kv, force=force)
        else:
            eval_fidelity_worker.remote(model, "bf16", kv=kv, force=False)

        fid_calls = {
            t: eval_fidelity_worker.spawn(model, t, kv=kv, force=force)
            for t in target_list
            if t != "bf16"
        }
        for t, call in fid_calls.items():
            fid_results[t] = call.get()

    # 2. Fan out sharded real-engine generation & reasoning tasks in parallel across Modal CPUs!
    task_calls: Dict[Tuple[str, str], List] = {}
    for t in target_list:
        for task in task_list:
            if task == "fidelity":
                continue
            lim = gsm8k_limit if task == "gsm8k" else (mmlu_pro_limit if task == "mmlu_pro" else 0)
            task_calls[(t, task)] = [
                eval_task_shard.spawn(model, t, task, s, shards, kv=kv, limit=lim, force=force)
                for s in range(shards)
            ]

    merged_by_target: Dict[str, dict] = {t: {"target": t, "kv": kv} for t in target_list}
    for t in target_list:
        if t in fid_results:
            merged_by_target[t]["fidelity"] = fid_results[t]
            merged_by_target[t]["body_bpw"] = fid_results[t].get("body_bpw", 16.0)
            merged_by_target[t]["body_mb"] = fid_results[t].get("body_mb", 0.0)
        for task in task_list:
            if task == "fidelity":
                continue
            sh_res = [c.get() for c in task_calls[(t, task)]]
            merged_by_target[t][task] = _merge_shards(task, sh_res)

    # 3. Paired statistical comparisons (gauge-ldlq / blockwise-a7 / bw-e2e-a7 vs baselines)
    pairs = []
    tset = set(target_list)
    for tag in ("", "-mixed"):
        for prof in ("moe-h34", "moe-h3", "moe-h23", "moe-h2"):
            b_t, c_t = f"{prof}{tag}-full-ldlq", f"{prof}{tag}-gauge-ldlq"
            if b_t in tset and c_t in tset:
                pairs.append((b_t, c_t))
    for prof in ("moe-h34", "moe-h3", "moe-h23", "moe-h2"):
        for base_suf, cand_suf in (
            ("mixed-full-ldlq", "mixed-blockwise-a7"),
            ("mixed-gauge-ldlq", "mixed-blockwise-a7"),
            ("mixed-full-ldlq", "mixed-e2e-kl-a7"),
            ("mixed-gauge-ldlq", "mixed-e2e-kl-a7"),
            ("mixed-blockwise-a7", "mixed-bw-e2e-a7"),
            ("mixed-gauge-ldlq", "mixed-bw-e2e-a7"),
        ):
            b_t, c_t = f"{prof}-{base_suf}", f"{prof}-{cand_suf}"
            if b_t in tset and c_t in tset:
                pairs.append((b_t, c_t))

    paired_kl = compute_paired_kl.remote(model, kv, pairs) if ("fidelity" in task_list and pairs) else []
    paired_tasks = []
    for b_t, c_t in pairs:
        entry: Dict[str, object] = {"baseline": b_t, "candidate": c_t}
        for task, kid, kok in (
            ("humaneval", "task_id", "passed"),
            ("gsm8k", "idx", "correct"),
            ("mmlu_pro", "idx", "correct"),
        ):
            if task in merged_by_target[b_t] and task in merged_by_target[c_t]:
                entry[task] = _paired_mcnemar(
                    merged_by_target[b_t][task]["items"],
                    merged_by_target[c_t][task]["items"],
                    kid,
                    kok,
                )
        paired_tasks.append(entry)

    # Strip per-item lists in compact summary while saving full details
    compact_rows = []
    for t in target_list:
        r = {k: v for k, v in merged_by_target[t].items() if k not in ("humaneval", "gsm8k", "mmlu_pro")}
        for task in ("humaneval", "gsm8k", "mmlu_pro"):
            if task in merged_by_target[t]:
                r[task] = {k: v for k, v in merged_by_target[t][task].items() if k != "items"}
        compact_rows.append(r)

    summary = {
        "suite_version": SUITE_VERSION,
        "engine": "twindragon-runtime (real binary, A7/A8 + online RHT + quantized lm_head)",
        "model": model,
        "kv": kv,
        "results": compact_rows,
        "paired_kl": paired_kl,
        "paired_tasks": paired_tasks,
    }
    tag_str = f"_{out_tag}" if out_tag else ""
    out_path = REPO_ROOT / "docs" / f"{model.replace('-', '')}_real_runtime_eval_{SUITE_VERSION}{tag_str}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved REAL-ENGINE evaluation suite -> {out_path}")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
