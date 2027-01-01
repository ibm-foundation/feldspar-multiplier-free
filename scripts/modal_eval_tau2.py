#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Twindragon τ²-bench (Sierra Research) Multi-Turn Agentic Tool-Use Eval Suite on Modal.

Evaluates BF16 (vLLM), Twindragon (`twindragon-runtime serve --gpu`), and llama.cpp GGUF
competitors (`llama-server --jinja`) verbatim on the official `sierra-research/tau2-bench`
dual-control domains (`airline`, `retail`, `telecom` = 278 tasks total).

User simulator:
  By default, uses a self-hosted fixed `Qwen3-235B-A22B-Instruct-2507` BF16 `vLLM` server
  (with `--enable-auto-tool-choice --tool-call-parser hermes` for `telecom` dual-control
  user tools) exposed via Modal web_server, so every model under test interacts with the
  exact same deterministic (`temperature=0.0`) simulator with zero external API keys.
  Optionally accepts `--user-llm` + `--user-api-base` to use any OpenAI/LiteLLM endpoint.

Usage:
  # 1. Quick 2-task smoke test (verifies serve + tool_calls + tau2 grading end-to-end):
  uvx modal run scripts/modal_eval_tau2.py --model 235b --domains airline --num-tasks 2 --td-only Td-h2 --no-include-comp

  # 2. Full 235B ladder (airline + retail + telecom = 278 tasks, num_trials=1):
  uvx modal run scripts/modal_eval_tau2.py --model 235b

  # 3. Full 30B ladder:
  uvx modal run scripts/modal_eval_tau2.py --model 30b
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-tau2-bench"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MAX_SEQ_TAU2 = 24576
REPO_ROOT = Path(__file__).resolve().parent.parent

# Reuse the exact checkpoint catalogs from modal_eval_rt_v2.py
TWINDRAGON_30B: Dict[str, str] = {
    "Td-24": "moe-f24-sat-unif8p-lr4e4-960",
    "Td-600": "moe-f600-sat-unif8p-960",
    "Td-h2": "moe-h2-ladder-unif8p-960",
    "Td-h23": "moe-h23-ladder-unif8p-960",
    "Td-h3": "moe-h3-ladder-unif8p-960",
}

TWINDRAGON_235B: Dict[str, str] = {
    "Td-24": "moe-f24-v2-ngd-unif8p",
    "Td-600": "moe-f600-v2-ngd-unif8p",
    "Td-h2": "moe-h2-v2-ngd-unif8p",
    "Td-h23": "moe-h23-v2-ngd-unif8p",
    "Td-h3": "moe-h3-mixed-bw-e2e-kl-a7",
}

COMPETITORS_30B: Dict[str, Tuple[str, str, str]] = {
    "Q4_K_M": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf", "llamacpp"),
    "MXFP4_MOE": ("local", "Qwen3-30B-A3B-MXFP4_MOE.gguf", "mxfp4"),
    "UD-Q2_K_XL": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-Q2_K_XL.gguf", "unsloth"),
    "IQ2_XXS": ("bartowski/Qwen_Qwen3-30B-A3B-GGUF", "Qwen_Qwen3-30B-A3B-IQ2_XXS.gguf", "bartowski"),
}

COMPETITORS_235B: Dict[str, Tuple[str, str, str]] = {
    "Q4_K_M": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "Q4_K_M", "llamacpp"),
    "UD-Q2_K_XL": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "UD-Q2_K_XL", "unsloth"),
    "IQ2_XS": ("bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ2_XS", "bartowski"),
    "IQ1_M": ("bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ1_M", "bartowski"),
}

TAU2_INSTALL_CMD = (
    "python3 -c \"import urllib.request, zipfile; "
    "urllib.request.urlretrieve('https://github.com/sierra-research/tau2-bench/archive/refs/heads/main.zip', '/tmp/tau2.zip'); "
    "zipfile.ZipFile('/tmp/tau2.zip').extractall('/opt')\" && "
    "mv /opt/tau2-bench-main /opt/tau2-bench && rm -f /tmp/tau2.zip && "
    "(command -v uv >/dev/null 2>&1 && uv pip install --system --no-cache -e /opt/tau2-bench || pip install --no-cache-dir -e /opt/tau2-bench)"
)

# 1. Twindragon Rust+CUDA Image + tau2-bench (reuses cached base + Rust/CUDA build layers!)
twindragon_tau2_image = (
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
    .run_commands(TAU2_INSTALL_CMD)
    .env({"TAU2_DATA_DIR": "/opt/tau2-bench/data", "LITELLM_LOG": "ERROR"})
)

# 2. llama.cpp Prebuilt CUDA Image + tau2-bench
llama_tau2_image = (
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
    .run_commands(TAU2_INSTALL_CMD)
    .env({"TAU2_DATA_DIR": "/opt/tau2-bench/data", "LITELLM_LOG": "ERROR"})
)

# 3. vLLM BF16 Reference + User Simulator Image + tau2-bench
vllm_tau2_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm", "datasets>=2.21.0", "transformers>=4.51.0", "numpy>=1.26.0", "sympy", "antlr4-python3-runtime==4.11.1")
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "FLASHINFER_WORKSPACE_DIR": f"{CACHE_DIR}/flashinfer_cache",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_LOGGING_LEVEL": "WARNING",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .run_commands(TAU2_INSTALL_CMD)
    .env({"TAU2_DATA_DIR": "/opt/tau2-bench/data", "LITELLM_LOG": "ERROR"})
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# =============================================================================
# Shared Fixed User Simulator (Qwen3-235B-A22B-Instruct-2507 BF16 via vLLM)
# =============================================================================
@app.cls(
    image=vllm_tau2_image,
    volumes={CACHE_DIR: vol},
    gpu="H200:4",
    memory=256 * 1024,
    scaledown_window=600,
    timeout=21600,
)
@modal.concurrent(max_inputs=64)
class UserSim235B:
    @modal.web_server(port=8000, startup_timeout=1200)
    def serve(self):
        hf_dir = f"{CACHE_DIR}/hf/qwen3-235b-a22b-instruct-2507"
        cmd = [
            "vllm",
            "serve",
            hf_dir,
            "--host", "0.0.0.0",
            "--port", "8000",
            "--dtype", "bfloat16",
            "--tensor-parallel-size", "4",
            "--max-model-len", str(MAX_SEQ_TAU2),
            "--gpu-memory-utilization", "0.90",
            "--enforce-eager",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "hermes",
            "--served-model-name", "user-sim",
        ]
        print("[UserSim235B] Launching vLLM:", " ".join(cmd), flush=True)
        subprocess.Popen(cmd)


# =============================================================================
# Helpers: wait for local/remote OpenAI server + run `tau2 run` & parse results
# =============================================================================
def _wait_for_http(url: str, timeout_s: float = 600.0, proc: Optional[subprocess.Popen] = None, log_path: Optional[str] = None) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = ""
            if log_path and os.path.exists(log_path):
                tail = Path(log_path).read_text(errors="replace")[-3000:]
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                if 200 <= resp.status < 300:
                    return
        except Exception as e:
            last_err = str(e)
        time.sleep(2.0)
    tail = Path(log_path).read_text(errors="replace")[-2000:] if (log_path and os.path.exists(log_path)) else ""
    raise TimeoutError(f"Server at {url} did not become ready in {timeout_s}s (last={last_err})\n{tail}")


def _extract_tau2_metrics(result_json_path: Path) -> dict:
    """Parse tau2-bench saved simulation JSON into clean pass^1 + reward summary."""
    raw = json.loads(result_json_path.read_text())
    sims = raw.get("simulations", [])
    n = len(sims)
    rewards = []
    passed = 0
    errors = 0
    total_turns = 0
    for s in sims:
        ri = s.get("reward_info") or {}
        r = float(ri.get("reward", 0.0))
        rewards.append(r)
        if r >= 0.999:
            passed += 1
        tr = str(s.get("termination_reason", "")).lower()
        if "error" in tr or "max_steps" in tr:
            errors += 1
        total_turns += len(s.get("messages", []))
    acc = round(100.0 * passed / max(n, 1), 2)
    avg_reward = round(100.0 * sum(rewards) / max(n, 1), 2)
    return {
        "n": n,
        "passed": passed,
        "pass_at_1": acc,
        "avg_reward": avg_reward,
        "error_or_maxstep": errors,
        "avg_messages": round(total_turns / max(n, 1), 1),
    }


def _run_tau2_domains(
    model_key: str,
    cand_id: str,
    family: str,
    agent_model_name: str,
    agent_api_base: str,
    user_llm: str,
    user_api_base: str,
    domains: List[str],
    num_trials: int,
    num_tasks: Optional[int],
    max_concurrency: int,
    force: bool,
) -> dict:
    cache_dir = Path(CACHE_DIR) / "eval_tau2" / model_key / cand_id
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Make sure user simulator is awake before launching domains
    if user_api_base and user_api_base.startswith("http"):
        health_u = user_api_base.rstrip("/")
        if health_u.endswith("/v1"):
            health_u = health_u[:-3]
        print(f"[{model_key}/{cand_id}] Waiting for user simulator at {health_u}/health...", flush=True)
        _wait_for_http(f"{health_u}/health", timeout_s=1200.0)

    agent_args = json.dumps({
        "api_base": agent_api_base,
        "api_key": "dummy",
        "temperature": 0.0,
        "max_tokens": 2048,
    })
    user_args_dict = {"temperature": 0.0, "max_tokens": 512}
    if user_api_base:
        user_args_dict["api_base"] = user_api_base
        user_args_dict["api_key"] = "dummy"
    user_args = json.dumps(user_args_dict)

    t0 = time.time()
    domain_summaries: Dict[str, dict] = {}
    env = os.environ.copy()
    env["TAU2_DATA_DIR"] = "/opt/tau2-bench/data"
    env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY", "dummy")

    for dom in domains:
        tag = f"{dom}_t{num_trials}" + (f"_n{num_tasks}" if num_tasks else "")
        out_dir = cache_dir / f"{tag}"
        out_json = out_dir / "results.json"
        sum_json = cache_dir / f"{tag}_summary.json"
        if (not force) and sum_json.exists() and out_json.exists():
            cached = json.loads(sum_json.read_text())
            domain_summaries[dom] = cached
            print(f"  [tau2 cache hit] {model_key}/{cand_id}/{dom}: pass@1={cached['pass_at_1']}% (n={cached['n']})", flush=True)
            continue

        if out_dir.exists():
            import shutil as _sh
            if out_dir.is_dir():
                _sh.rmtree(out_dir)
            else:
                out_dir.unlink()

        cmd = [
            "tau2", "run",
            "--domain", dom,
            "--agent-llm", f"openai/{agent_model_name}",
            "--agent-llm-args", agent_args,
            "--user-llm", user_llm,
            "--user-llm-args", user_args,
            "--num-trials", str(num_trials),
            "--max-concurrency", str(max_concurrency),
            "--max-steps", "100",
            "--seed", "42",
            "--save-to", str(out_dir),
        ]
        if num_tasks is not None:
            cmd.extend(["--num-tasks", str(num_tasks)])

        print(f"  [tau2 RUN] {model_key}/{cand_id}/{dom} (conc={max_concurrency}, tasks={num_tasks or 'all'})...", flush=True)
        td0 = time.time()
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        el = round(time.time() - td0, 1)
        if proc.returncode != 0:
            print(f"  [tau2 ERR] {dom} rc={proc.returncode}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}", flush=True)
            raise RuntimeError(f"tau2 run failed on {model_key}/{cand_id}/{dom} (rc={proc.returncode})")

        # tau2 writes <save_to>/results.json (or a direct JSON file in older versions)
        if out_dir.is_file():
            target_json = out_dir
        elif out_json.exists():
            target_json = out_json
        else:
            cands = sorted(out_dir.rglob("*.json")) if out_dir.is_dir() else []
            if not cands:
                cands = sorted(Path("/opt/tau2-bench/data/simulations").rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                target_json = cands[0]
            else:
                raise FileNotFoundError(f"Expected tau2 output JSON under {out_dir} not found.\nSTDOUT tail:\n{proc.stdout[-1500:]}")

        metrics = _extract_tau2_metrics(target_json)
        metrics["elapsed_s"] = el
        sum_json.write_text(json.dumps(metrics, indent=2))
        vol.commit()
        domain_summaries[dom] = metrics
        print(
            f"  [tau2 DONE] {model_key}/{cand_id}/{dom}: pass@1={metrics['pass_at_1']}% "
            f"({metrics['passed']}/{metrics['n']}, err={metrics['error_or_maxstep']}, {el}s)",
            flush=True,
        )

    tot_n = sum(v["n"] for v in domain_summaries.values())
    tot_p = sum(v["passed"] for v in domain_summaries.values())
    overall = round(100.0 * tot_p / max(tot_n, 1), 2)
    macro = round(sum(v["pass_at_1"] for v in domain_summaries.values()) / max(len(domain_summaries), 1), 2)
    out = {
        "model": model_key,
        "id": cand_id,
        "family": family,
        "domains": domain_summaries,
        "overall_micro": overall,
        "overall_macro": macro,
        "total_passed": tot_p,
        "total_n": tot_n,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cache_dir / "summary.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


# =============================================================================
# Twindragon Workers (`twindragon-runtime serve --gpu`)
# =============================================================================
def _run_td_tau2_impl(
    model_key: str,
    label: str,
    suffix: str,
    user_llm: str,
    user_api_base: str,
    domains: List[str],
    num_trials: int,
    num_tasks: Optional[int],
    force: bool,
) -> dict:
    try:
        vol.reload()
    except Exception:
        pass
    fspr_path = f"{CACHE_DIR}/fspr/{model_key}-{suffix}.fspr"
    tok_json = f"{CACHE_DIR}/hf/{model_key}/tokenizer.json"
    if not os.path.exists(fspr_path):
        raise FileNotFoundError(f"Missing checkpoint: {fspr_path}")

    log_path = f"/tmp/twindragon_serve_{label}.log"
    cmd = [
        "/usr/local/bin/twindragon-runtime",
        "serve",
        fspr_path,
        "--tokenizer", tok_json,
        "--gpu",
        "--kv", "f16",
        "--max-seq", str(MAX_SEQ_TAU2),
        "--max-tokens", "2048",
        "--model-id", "twindragon",
        "--host", "127.0.0.1",
        "--port", "8080",
    ]
    print(f"[{model_key} {label}] Starting twindragon-runtime serve: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        _wait_for_http("http://127.0.0.1:8080/health", timeout_s=300.0, proc=proc, log_path=log_path)
        return _run_tau2_domains(
            model_key, f"td_{label}", "twindragon", "twindragon", "http://127.0.0.1:8080/v1",
            user_llm, user_api_base, domains, num_trials, num_tasks, max_concurrency=1, force=force,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()


@app.function(image=twindragon_tau2_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=14400)
def eval_td_tau2_30b(label: str, suffix: str, user_llm: str, user_api_base: str, domains: List[str], num_trials: int, num_tasks: Optional[int], force: bool) -> dict:
    return _run_td_tau2_impl("qwen3-30b-a3b", label, suffix, user_llm, user_api_base, domains, num_trials, num_tasks, force)


@app.function(image=twindragon_tau2_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=28800)
def eval_td_tau2_235b(label: str, suffix: str, user_llm: str, user_api_base: str, domains: List[str], num_trials: int, num_tasks: Optional[int], force: bool) -> dict:
    return _run_td_tau2_impl("qwen3-235b-a22b-instruct-2507", label, suffix, user_llm, user_api_base, domains, num_trials, num_tasks, force)


# =============================================================================
# Competitor GGUF Workers (`llama-server --jinja`)
# =============================================================================
def _run_llama_tau2_impl(
    model_key: str,
    comp_id: str,
    gguf_path: str,
    family: str,
    user_llm: str,
    user_api_base: str,
    domains: List[str],
    num_trials: int,
    num_tasks: Optional[int],
    force: bool,
) -> dict:
    import shutil

    server_bin = None
    for cand in ("/app/llama-server", "/usr/local/bin/llama-server", shutil.which("llama-server")):
        if cand and os.path.exists(cand):
            server_bin = cand
            break
    if not server_bin:
        raise FileNotFoundError("llama-server binary not found in container")

    log_path = f"/tmp/llama_serve_{comp_id}.log"
    cmd = [
        server_bin,
        "-m", gguf_path,
        "-ngl", "99",
        "-c", str(MAX_SEQ_TAU2 * 2),
        "-np", "2",
        "-fa", "on",
        "--jinja",
        "--alias", "llamacpp",
        "--host", "127.0.0.1",
        "--port", "8080",
    ]
    print(f"[{model_key} {comp_id}] Starting llama-server: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        _wait_for_http("http://127.0.0.1:8080/health", timeout_s=1200.0, proc=proc, log_path=log_path)
        return _run_tau2_domains(
            model_key, f"comp_{comp_id}", family, "llamacpp", "http://127.0.0.1:8080/v1",
            user_llm, user_api_base, domains, num_trials, num_tasks, max_concurrency=2, force=force,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()


@app.function(image=llama_tau2_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=14400)
def eval_comp_tau2_30b(comp_id: str, user_llm: str, user_api_base: str, domains: List[str], num_trials: int, num_tasks: Optional[int], force: bool) -> dict:
    from huggingface_hub import hf_hub_download

    try:
        vol.reload()
    except Exception:
        pass
    hf_repo, filename, family = COMPETITORS_30B[comp_id]
    gguf_dir = Path(CACHE_DIR) / "gguf" / "qwen3-30b-a3b"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = gguf_dir / filename
    if not gguf_path.exists():
        if hf_repo == "local":
            alt = Path(CACHE_DIR) / "gguf" / filename
            if alt.exists():
                gguf_path = alt
            else:
                raise FileNotFoundError(f"Missing local GGUF: {gguf_path} (and {alt})")
        else:
            dl = hf_hub_download(repo_id=hf_repo, filename=filename, local_dir=str(gguf_dir), local_dir_use_symlinks=False)
            gguf_path = Path(dl)
            vol.commit()
    return _run_llama_tau2_impl("qwen3-30b-a3b", comp_id, str(gguf_path), family, user_llm, user_api_base, domains, num_trials, num_tasks, force)


def _eval_comp_tau2_235b_impl(comp_id: str, user_llm: str, user_api_base: str, domains: List[str], num_trials: int, num_tasks: Optional[int], force: bool) -> dict:
    from huggingface_hub import snapshot_download

    try:
        vol.reload()
    except Exception:
        pass
    hf_repo, subdir, family = COMPETITORS_235B[comp_id]
    tmp_dir = Path(f"/tmp/gguf_235b_{comp_id}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=hf_repo, allow_patterns=[f"{subdir}/*.gguf"], local_dir=str(tmp_dir))
    shards = sorted((tmp_dir / subdir).glob("*.gguf"))
    if not shards:
        raise FileNotFoundError(f"No shards in {tmp_dir / subdir}")
    return _run_llama_tau2_impl("qwen3-235b-a22b-instruct-2507", comp_id, str(shards[0]), family, user_llm, user_api_base, domains, num_trials, num_tasks, force)


@app.function(image=llama_tau2_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=28800)
def eval_comp_tau2_235b(comp_id: str, user_llm: str, user_api_base: str, domains: List[str], num_trials: int, num_tasks: Optional[int], force: bool) -> dict:
    return _eval_comp_tau2_235b_impl(comp_id, user_llm, user_api_base, domains, num_trials, num_tasks, force)


@app.function(image=llama_tau2_image, volumes={CACHE_DIR: vol}, gpu="H200:2", memory=256 * 1024, timeout=28800)
def eval_comp_tau2_235b_2gpu(comp_id: str, user_llm: str, user_api_base: str, domains: List[str], num_trials: int, num_tasks: Optional[int], force: bool) -> dict:
    return _eval_comp_tau2_235b_impl(comp_id, user_llm, user_api_base, domains, num_trials, num_tasks, force)


# =============================================================================
# BF16 Reference Workers (`vllm serve --enable-auto-tool-choice`)
# =============================================================================
def _run_bf16_tau2_impl(
    model_key: str,
    tp: int,
    user_llm: str,
    user_api_base: str,
    domains: List[str],
    num_trials: int,
    num_tasks: Optional[int],
    force: bool,
) -> dict:
    try:
        vol.reload()
    except Exception:
        pass
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    log_path = f"/tmp/vllm_serve_{model_key}.log"
    cmd = [
        "vllm", "serve", hf_dir,
        "--host", "127.0.0.1",
        "--port", "8080",
        "--dtype", "bfloat16",
        "--tensor-parallel-size", str(tp),
        "--max-model-len", str(MAX_SEQ_TAU2),
        "--gpu-memory-utilization", "0.90",
        "--enforce-eager",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "hermes",
        "--served-model-name", "bf16",
    ]
    print(f"[{model_key} BF16] Starting vLLM serve: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        _wait_for_http("http://127.0.0.1:8080/health", timeout_s=1200.0, proc=proc, log_path=log_path)
        # If evaluating 235B BF16 with the default 235B BF16 user simulator, reuse our own local vLLM!
        eff_user_llm = "openai/bf16" if (model_key == "qwen3-235b-a22b-instruct-2507" and user_llm == "openai/user-sim") else user_llm
        eff_user_base = "http://127.0.0.1:8080/v1" if (model_key == "qwen3-235b-a22b-instruct-2507" and user_llm == "openai/user-sim") else user_api_base
        return _run_tau2_domains(
            model_key, "bf16_ref", "bf16", "bf16", "http://127.0.0.1:8080/v1",
            eff_user_llm, eff_user_base, domains, num_trials, num_tasks, max_concurrency=8, force=force,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()


@app.function(image=vllm_tau2_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=14400)
def eval_bf16_tau2_30b(user_llm: str, user_api_base: str, domains: List[str], num_trials: int, num_tasks: Optional[int], force: bool) -> dict:
    return _run_bf16_tau2_impl("qwen3-30b-a3b", 1, user_llm, user_api_base, domains, num_trials, num_tasks, force)


@app.function(image=vllm_tau2_image, volumes={CACHE_DIR: vol}, gpu="H200:4", memory=256 * 1024, timeout=14400)
def eval_bf16_tau2_235b(user_llm: str, user_api_base: str, domains: List[str], num_trials: int, num_tasks: Optional[int], force: bool) -> dict:
    return _run_bf16_tau2_impl("qwen3-235b-a22b-instruct-2507", 4, user_llm, user_api_base, domains, num_trials, num_tasks, force)


@app.local_entrypoint()
def main(
    model: str = "235b",
    domains: str = "airline,retail,telecom",
    num_trials: int = 1,
    num_tasks: int = 0,
    include_bf16: bool = True,
    include_td: bool = True,
    include_comp: bool = True,
    td_only: str = "",
    comp_only: str = "",
    user_llm: str = "openai/user-sim",
    user_api_base: str = "",
    force: bool = False,
):
    domain_list = [d.strip() for d in domains.split(",") if d.strip()]
    nt = num_tasks if num_tasks > 0 else None

    if not user_api_base and user_llm == "openai/user-sim":
        base_url = UserSim235B().serve.get_web_url()
        user_api_base = base_url.rstrip("/") + "/v1"
        print(f"=== Self-hosted Qwen3-235B BF16 User Simulator: {user_api_base} ===", flush=True)

    handles = []
    if model == "30b":
        model_key = "qwen3-30b-a3b"
        if include_bf16:
            handles.append(("BF16", eval_bf16_tau2_30b.spawn(user_llm, user_api_base, domain_list, num_trials, nt, force)))
        if include_td:
            sel = [x.strip() for x in td_only.split(",") if x.strip()] if td_only else list(TWINDRAGON_30B.keys())
            for lbl in sel:
                handles.append((lbl, eval_td_tau2_30b.spawn(lbl, TWINDRAGON_30B[lbl], user_llm, user_api_base, domain_list, num_trials, nt, force)))
        if include_comp:
            sel = [x.strip() for x in comp_only.split(",") if x.strip()] if comp_only else list(COMPETITORS_30B.keys())
            for cid in sel:
                handles.append((cid, eval_comp_tau2_30b.spawn(cid, user_llm, user_api_base, domain_list, num_trials, nt, force)))
        out_path = REPO_ROOT / "docs" / "qwen3_30b_tau2.json"
    elif model == "235b":
        model_key = "qwen3-235b-a22b-instruct-2507"
        if include_bf16:
            handles.append(("BF16", eval_bf16_tau2_235b.spawn(user_llm, user_api_base, domain_list, num_trials, nt, force)))
        if include_td:
            sel = [x.strip() for x in td_only.split(",") if x.strip()] if td_only else list(TWINDRAGON_235B.keys())
            for lbl in sel:
                handles.append((lbl, eval_td_tau2_235b.spawn(lbl, TWINDRAGON_235B[lbl], user_llm, user_api_base, domain_list, num_trials, nt, force)))
        if include_comp:
            sel = [x.strip() for x in comp_only.split(",") if x.strip()] if comp_only else list(COMPETITORS_235B.keys())
            for cid in sel:
                fn = eval_comp_tau2_235b_2gpu if cid == "Q4_K_M" else eval_comp_tau2_235b
                handles.append((cid, fn.spawn(cid, user_llm, user_api_base, domain_list, num_trials, nt, force)))
        out_path = REPO_ROOT / "docs" / "qwen3_235b_tau2.json"
    else:
        raise ValueError(f"Unknown model={model!r}; expected '30b' or '235b'")

    print(f"=== Spawned {len(handles)} parallel tau2-bench jobs for {model_key}: {[h[0] for h in handles]} ===", flush=True)
    results = []
    for name, h in handles:
        try:
            r = h.get()
            results.append(r)
            print(
                f"=== FINISHED tau2 {model_key} {name} ({r['elapsed_s']}s) -> "
                f"micro={r['overall_micro']}% macro={r['overall_macro']}% {json.dumps(r['domains'])} ===",
                flush=True,
            )
        except Exception as e:
            print(f"!!! FAILED tau2 {model_key} {name}: {e}", flush=True)

    prev_by_id = {}
    if out_path.exists():
        try:
            for item in json.loads(out_path.read_text()).get("results", []):
                prev_by_id[item["id"]] = item
        except Exception:
            pass
    for r in results:
        rid = r["id"]
        if rid in prev_by_id and isinstance(prev_by_id[rid].get("domains"), dict):
            merged = dict(prev_by_id[rid]["domains"])
            merged.update(r.get("domains", {}))
            r_m = dict(prev_by_id[rid])
            r_m.update(r)
            r_m["domains"] = merged
            tot_n = sum(v["n"] for v in merged.values())
            tot_p = sum(v["passed"] for v in merged.values())
            r_m["total_n"] = tot_n
            r_m["total_passed"] = tot_p
            r_m["overall_micro"] = round(100.0 * tot_p / max(tot_n, 1), 2)
            r_m["overall_macro"] = round(sum(v["pass_at_1"] for v in merged.values()) / max(len(merged), 1), 2)
            prev_by_id[rid] = r_m
        else:
            prev_by_id[rid] = r

    all_doms = []
    for item in prev_by_id.values():
        for dk in item.get("domains", {}).keys():
            if dk not in all_doms:
                all_doms.append(dk)
    payload = {
        "model": model_key,
        "suite": "tau2-bench",
        "domains": all_doms or domain_list,
        "num_trials": num_trials,
        "user_llm": user_llm,
        "results": list(prev_by_id.values()),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved tau2-bench results -> {out_path}", flush=True)
