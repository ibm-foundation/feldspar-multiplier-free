#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Twindragon `rt_v2` Publication-Grade Evaluation Suite.

Engine-agnostic benchmark suite shared verbatim across:
  - Twindragon real CUDA engine (`twindragon-runtime eval-worker --gpu --max-seq 17408`)
  - llama.cpp real CUDA engine (`llama-eval-worker --gpu --max-seq 17408`)
  - Exact BF16 reference (`vLLM` greedy temperature=0, `max_model_len=17408`)

Benchmarks (zero overlap with calibration corpora):
  1. EvalPlus HumanEval+ (n=164, chat-templated, full EvalPlus edge-case tests)
  2. EvalPlus MBPP+      (n=378, chat-templated, full EvalPlus edge-case tests)
  3. MATH-500            (n=500, CoT max_tokens=4096, symbolic + normalized \\boxed{} grading)
  4. GPQA-Diamond        (n=198, CoT max_tokens=4096, strict A/B/C/D answer extraction)
  5. SimpleQA            (n=500 deterministic stratified factual recall, strict + normalized grading)
  6. RULER Long-Context  (4K, 8K, 16K x 36 probes = 108 probes: S-NIAH, MK-NIAH, Multi-Hop VT)
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# Batch generator interface:
#   gen_batch(prompt_ids_list, max_tokens, eos_ids) -> List[(gen_token_ids, pf_ms, dec_ms)]
GenBatchFn = Callable[[List[List[int]], int, List[int]], List[Tuple[List[int], float, float]]]


def get_eos_ids(tokenizer) -> List[int]:
    cands = [tokenizer.eos_token_id]
    # Qwen3 (<|im_end|>, <|endoftext|>) and Llama-3 (<|eot_id|>, <|end_of_text|>)
    for tok_str in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                cands.append(tid)
        except Exception:
            pass
    return sorted(set(x for x in cands if isinstance(x, int) and x >= 0))


def format_chat_ids(tokenizer, system_msg: str, user_msg: str) -> List[int]:
    """Apply the model's native chat template with thinking disabled (for Qwen3-30B-A3B)."""
    messages = []
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    messages.append({"role": "user", "content": user_msg})
    if getattr(tokenizer, "chat_template", None):
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return tokenizer(text, add_special_tokens=False).input_ids
    # Fallback for base models without chat template
    raw = (f"System: {system_msg}\n\n" if system_msg else "") + f"User: {user_msg}\n\nAssistant:"
    return tokenizer(raw, add_special_tokens=True).input_ids


def has_repetition_loop(text: str) -> bool:
    if len(text) < 160:
        return False
    tail = text[-160:]
    for w in (12, 20, 32):
        seg = tail[-w:]
        if tail.count(seg) >= 4:
            return True
    return False


def make_worker_gen_fn(worker, progress_label: str = "") -> GenBatchFn:
    """Wrap a sequential `TwindragonRuntimeWorker` or `LlamaServerWorker` into a `GenBatchFn`."""
    def _gen_batch(
        prompt_ids_list: List[List[int]], max_tokens: int, eos_ids: List[int]
    ) -> List[Tuple[List[int], float, float]]:
        out: List[Tuple[List[int], float, float]] = []
        n = len(prompt_ids_list)
        t0 = time.time()
        for i, pids in enumerate(prompt_ids_list):
            gids, pf_ms, dec_ms = worker.generate(pids, max_tokens, eos_ids)
            out.append((gids, pf_ms, dec_ms))
            if progress_label and ((i + 1) % max(1, min(25, n // 4)) == 0 or (i + 1) == n):
                el = time.time() - t0
                tot_dec = sum(len(x[0]) for x in out)
                tot_dms = sum(x[2] for x in out)
                tps = tot_dec / max(tot_dms / 1000.0, 1e-6)
                print(
                    f"  [{progress_label}] {i+1}/{n} ({el:.1f}s, avg dec={tps:.1f} tok/s)",
                    flush=True,
                )
        return out
    return _gen_batch


class LlamaServerWorker:
    """Drop-in `llama-server` CUDA backend using prebuilt `ghcr.io/ggml-org/llama.cpp:full-cuda`."""

    def __init__(
        self,
        gguf_path: str,
        tokenizer=None,
        *,
        max_seq: int = 17408,
        threads: int = 16,
        port: int = 8089,
    ) -> None:
        import glob
        import shutil
        import urllib.request

        self.tokenizer = tokenizer
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.body_bpw = 0.0

        # Compute total GGUF size (summing multi-shard files if `-00001-of-` split)
        gp = Path(gguf_path)
        m_sh = re.match(r"^(.*)-\d{5}-of-\d{5}\.gguf$", gp.name)
        if m_sh:
            shards = glob.glob(str(gp.parent / f"{m_sh.group(1)}-*-of-*.gguf"))
            tot_bytes = sum(os.path.getsize(s) for s in shards)
        else:
            tot_bytes = os.path.getsize(gguf_path)
        self.body_mb = tot_bytes / (1024.0 * 1024.0)

        server_bin = None
        for cand in ("/app/llama-server", "/usr/local/bin/llama-server", shutil.which("llama-server")):
            if cand and os.path.exists(cand):
                server_bin = cand
                break
        if not server_bin:
            raise FileNotFoundError("llama-server binary not found in container")

        cmd = [
            server_bin,
            "-m", gguf_path,
            "-ngl", "99",
            "-c", str(max_seq),
            "-np", "1",
            "-fa", "on",
            "-t", str(threads),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--no-webui",
        ]
        self._log_file = tempfile.NamedTemporaryFile(mode="w+", prefix="llama_srv_", suffix=".log", delete=False)
        self._proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT)

        # Wait for /health == 200
        t0 = time.time()
        while time.time() - t0 < 600.0:
            if self._proc.poll() is not None:
                self._log_file.flush()
                self._log_file.seek(0)
                tail = self._log_file.read()[-2000:]
                raise RuntimeError(f"llama-server exited early (code={self._proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.5)
        self.close()
        raise TimeoutError("llama-server did not become healthy within 600s")

    def generate(
        self, prompt_ids: List[int], max_tokens: int, eos_ids: Optional[List[int]] = None
    ) -> Tuple[List[int], float, float]:
        import urllib.request

        payload_dict = {
            "prompt": prompt_ids,
            "n_predict": int(max_tokens),
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
            "return_tokens": True,
        }
        if eos_ids and self.tokenizer is not None:
            stops = []
            for tid in eos_ids:
                try:
                    s = self.tokenizer.decode([tid], skip_special_tokens=False)
                    if s and s not in stops:
                        stops.append(s)
                except Exception:
                    pass
            if stops:
                payload_dict["stop"] = stops
        payload = json.dumps(payload_dict).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=600.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.time() - t0) * 1000.0

        toks = data.get("tokens")
        if isinstance(toks, list) and toks:
            gids = [int(t) for t in toks]
        elif self.tokenizer is not None and data.get("content"):
            gids = self.tokenizer(data["content"], add_special_tokens=False).input_ids
        else:
            gids = []

        if eos_ids:
            eos_set = set(eos_ids)
            for idx, tid in enumerate(gids):
                if tid in eos_set:
                    gids = gids[:idx]
                    break

        tim = data.get("timings") or {}
        pf_ms = float(tim.get("prompt_ms") or max(wall_ms * 0.2, 0.1))
        dec_ms = float(tim.get("predicted_ms") or max(wall_ms - pf_ms, 0.1))
        return gids, pf_ms, dec_ms

    def close(self) -> None:
        if getattr(self, "_proc", None) is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=10)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if getattr(self, "_log_file", None) is not None:
            try:
                self._log_file.close()
                os.unlink(self._log_file.name)
            except Exception:
                pass
            self._log_file = None


# =============================================================================
# 1 & 2. EvalPlus HumanEval+ (n=164) & MBPP+ (n=378) — Chat-Templated
# =============================================================================


def _extract_python_code(text: str) -> str:
    """Extract clean Python code from a chat response (fenced block or raw code)."""
    # Strip any accidental <think>...</think> blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    # Prefer ```python ... ``` or ```py ... ``` or ``` ... ``` blocks
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1)
    # If fence opened but truncated at max_tokens without closing ```
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.S | re.I)
    if m2:
        return m2.group(1)
    return text


def _build_humaneval_program(prompt: str, raw_text: str, entry_point: str, test_code: str) -> str:
    code = _extract_python_code(raw_text)
    # If the model wrote the full function definition (def entry_point...), include prompt imports
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.M):
        # Extract top-level imports/helpers before `def entry_point` from prompt
        m_def = re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", prompt, flags=re.M)
        header = prompt[: m_def.start()] if m_def else ""
        solution = f"{header}\n{code}\n"
    else:
        # Model returned only the indented body continuation
        lines = code.splitlines()
        if lines and lines[0].strip() and not lines[0].startswith((" ", "\t")):
            code = "\n".join(("    " + ln if ln.strip() else ln) for ln in lines)
        solution = f"{prompt}{code}\n"
    return f"{solution}\n\n{test_code}\n\ncheck({entry_point})\n"


def _exec_python_program(program: str, timeout_s: float = 15.0) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(program)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def eval_humaneval_plus(
    gen_batch: GenBatchFn,
    tokenizer,
    *,
    max_tokens: int = 1024,
    limit: Optional[int] = None,
) -> dict:
    from datasets import load_dataset

    ds = list(load_dataset("evalplus/humanevalplus", split="test"))
    if limit is not None:
        ds = ds[:limit]
    eos_ids = get_eos_ids(tokenizer)
    sys_msg = "You are an expert Python programmer. Complete the requested function cleanly inside a single ```python``` code block with no extra commentary."
    prompts = [
        format_chat_ids(
            tokenizer,
            sys_msg,
            f"Complete the following Python function:\n\n```python\n{r['prompt']}\n```",
        )
        for r in ds
    ]

    t0 = time.time()
    outs = gen_batch(prompts, max_tokens, eos_ids)
    raw_texts = [tokenizer.decode(gids, skip_special_tokens=True) for gids, _, _ in outs]
    programs = [
        _build_humaneval_program(r["prompt"], txt, r["entry_point"], r["test"])
        for r, txt in zip(ds, raw_texts)
    ]

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        passed_list = list(ex.map(_exec_python_program, programs))

    n = len(ds)
    passed = sum(1 for x in passed_list if x)
    loops = sum(1 for txt in raw_texts if has_repetition_loop(txt))
    tot_pf_tok = sum(len(p) for p in prompts)
    tot_pf_ms = sum(x[1] for x in outs)
    tot_dec_tok = sum(len(x[0]) for x in outs)
    tot_dec_ms = sum(x[2] for x in outs)

    return {
        "benchmark": "humaneval_plus",
        "n": n,
        "passed": passed,
        "pass_at_1": round(100.0 * passed / max(n, 1), 2),
        "loop_count": loops,
        "prefill_tok_s": round(tot_pf_tok / max(tot_pf_ms / 1000.0, 1e-6), 2),
        "decode_tok_s": round(tot_dec_tok / max(tot_dec_ms / 1000.0, 1e-6), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "items": [
            {"task_id": r["task_id"], "passed": bool(ok), "gen_tokens": len(o[0])}
            for r, ok, o in zip(ds, passed_list, outs)
        ],
    }


def eval_mbpp_plus(
    gen_batch: GenBatchFn,
    tokenizer,
    *,
    max_tokens: int = 1024,
    limit: Optional[int] = None,
) -> dict:
    from datasets import load_dataset

    ds = list(load_dataset("evalplus/mbppplus", split="test"))
    if limit is not None:
        ds = ds[:limit]
    eos_ids = get_eos_ids(tokenizer)
    sys_msg = "You are an expert Python programmer. Write clean, self-contained Python code inside a single ```python``` code block with no extra commentary."
    prompts = []
    for r in ds:
        example_assert = r["test_list"][0] if r.get("test_list") else ""
        user_msg = (
            f"Write a Python function to solve the following task:\n{r['prompt']}\n\n"
            f"Your code should pass this test:\n```python\n{example_assert}\n```"
        )
        prompts.append(format_chat_ids(tokenizer, sys_msg, user_msg))

    t0 = time.time()
    outs = gen_batch(prompts, max_tokens, eos_ids)
    raw_texts = [tokenizer.decode(gids, skip_special_tokens=True) for gids, _, _ in outs]
    programs = []
    for r, txt in zip(ds, raw_texts):
        code = _extract_python_code(txt)
        imports = "\n".join(r.get("test_imports") or [])
        programs.append(f"{imports}\n{code}\n\n{r['test']}\n")

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        passed_list = list(ex.map(_exec_python_program, programs))

    n = len(ds)
    passed = sum(1 for x in passed_list if x)
    loops = sum(1 for txt in raw_texts if has_repetition_loop(txt))
    tot_pf_tok = sum(len(p) for p in prompts)
    tot_pf_ms = sum(x[1] for x in outs)
    tot_dec_tok = sum(len(x[0]) for x in outs)
    tot_dec_ms = sum(x[2] for x in outs)

    return {
        "benchmark": "mbpp_plus",
        "n": n,
        "passed": passed,
        "pass_at_1": round(100.0 * passed / max(n, 1), 2),
        "loop_count": loops,
        "prefill_tok_s": round(tot_pf_tok / max(tot_pf_ms / 1000.0, 1e-6), 2),
        "decode_tok_s": round(tot_dec_tok / max(tot_dec_ms / 1000.0, 1e-6), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "items": [
            {"task_id": r["task_id"], "passed": bool(ok), "gen_tokens": len(o[0])}
            for r, ok, o in zip(ds, passed_list, outs)
        ],
    }


# =============================================================================
# 3. MATH-500 (n=500, CoT max_tokens=4096)
# =============================================================================


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last \\boxed{...} with balanced brace matching."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + 6
    else:
        start = idx + 7
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return text[start:].strip()


def _strip_math_units(s: str) -> str:
    """Strip common trailing unit/text wrappers (e.g. \\mbox{ cm}^2, \\text{ cents}, 12^{\\mathrm{th}} \\text{ grade})."""
    # Normalize ordinals like 12^{\mathrm{th}} or 12^{\text{th}} -> 12
    s = re.sub(r"(\d+)\s*\^\s*\{\s*\\(?:mathrm|text|mbox)\s*\{\s*(?:st|nd|rd|th)\s*\}\s*\}", r"\1", s)
    s = re.sub(r"(\d+)\s*\^\s*\{\s*(?:st|nd|rd|th)\s*\}", r"\1", s)
    # Strip trailing \mbox{...}^k or \text{...}^k unit expressions when preceded by a numeric/math expression
    s = re.sub(r"(?<=[\d\}\)a-zA-Z])\s*\\(?:mbox|text|mathrm)\s*\{[^}]*\}(?:\s*\^\s*\{?\d+\}?)?\s*$", "", s)
    return s.strip()


def _strip_var_assignment_prefix(s: str) -> str:
    """Strip leading 'x =', '(a, b) =', '\\mathbf{v} =', '-\\mathbf{I} =', or 'x \\in ' prefixes."""
    s = s.strip()
    # Handle 'x \in [-2, 7]' -> '[-2, 7]'
    m_in = re.match(r"^[a-zA-Z](?:_[a-zA-Z0-9\{\}]+)?\s*\\in\s*(.+)$", s)
    if m_in:
        return m_in.group(1).strip()
    # Handle LHS = RHS where LHS is a variable, bold symbol, or tuple of variables (not an equation answer)
    if "=" in s and not s.startswith("\\begin"):
        lhs, rhs = s.split("=", 1)
        lhs_clean = re.sub(r"\\(?:mathbf|mathrm|vec|hat|text)\s*\{([^}]*)\}", r"\1", lhs).strip()
        lhs_clean = re.sub(r"\s+", "", lhs_clean)
        # Accept simple var (x, C, -I, z_1), tuple of vars ((a,b), (p,q,r)), or f(x)
        if re.fullmatch(
            r"-?(?:[a-zA-Z](?:_[a-zA-Z0-9\{\}]+)?|[a-zA-Z]\([a-zA-Z0-9,]+\)|\([a-zA-Z](?:_[a-zA-Z0-9]+)?(?:,[a-zA-Z](?:_[a-zA-Z0-9]+)?)+\))",
            lhs_clean,
        ):
            return rhs.strip()
    return s


def _normalize_inline_fracs(s: str) -> str:
    """Convert inline integer fractions like -1/3 or 16/49 inside matrices/expressions to -\\frac{1}{3}."""
    return re.sub(r"(?<![a-zA-Z0-9\\\}])(-?)(\d+)/(\d+)(?![a-zA-Z0-9/])", r"\1\\frac{\2}{\3}", s)


def _normalize_math_expr(s: str) -> str:
    s = s.strip()
    s = s.replace("\\$", "").replace("$", "")
    s = _strip_var_assignment_prefix(s)
    s = _strip_math_units(s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    # Remove single LaTeX explicit space '\ ' without eating row breaks '\\ ' inside matrices
    s = re.sub(r"(?<!\\)\\ ", "", s)
    s = s.replace("\\quad", "").replace("\\qquad", "")
    s = s.replace("\\%", "%")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\(?:text|mbox|mathrm|mathbf)\{([^}]*)\}", r"\1", s)
    # Handle all \frac shorthand variants: \frac 59, \frac9{19}, \frac{9}1, \frac59
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*(\{[^{}]*\})", r"\\frac{\1}\2", s)
    s = re.sub(r"\\frac\s*(\{[^{}]*\})\s*([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\frac\1{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # Normalize single-token subscripts/superscripts: _{5} -> _5, ^{2} -> ^2
    s = re.sub(r"_\{([0-9a-zA-Z])\}", r"_\1", s)
    s = re.sub(r"\^\{([0-9a-zA-Z])\}", r"^\1", s)
    # Normalize matrix/vector inline fractions (e.g. -1/3 -> -\frac{1}{3})
    s = _normalize_inline_fracs(s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    # Remove degree symbols
    s = s.replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    # Canonicalize negative sign placement inside \frac{-a}{b} -> -\frac{a}{b}
    s = re.sub(r"\\frac\{-([^{}]+)\}\{([^{}]+)\}", r"-\\frac{\1}{\2}", s)
    # Canonicalize parenthesized single choice letter (C) -> C
    m_ch = re.fullmatch(r"\(([A-Za-z])\)", s)
    if m_ch:
        s = m_ch.group(1)
    # Unwrap singleton braced set \{-4\} -> -4 when it contains no comma
    if s.startswith("\\{") and s.endswith("\\}") and "," not in s:
        s = s[2:-2]
    return s


def _split_top_level_commas(s: str) -> List[str]:
    """Split a string by commas not enclosed in (), [], {}, or \\begin...\\end."""
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _expand_pm_elements(elems: List[str]) -> List[str]:
    """Expand 'a\\pm b' into ['a+b', 'a-b'] for unordered set comparison."""
    out: List[str] = []
    for e in elems:
        if "\\pm" in e:
            a, b = e.split("\\pm", 1)
            out.append(f"{a}+{b}" if a else b)
            out.append(f"{a}-{b}")
        elif "\\mp" in e:
            a, b = e.split("\\mp", 1)
            out.append(f"{a}-{b}")
            out.append(f"{a}+{b}" if a else b)
        else:
            out.append(e)
    return out


def _try_float(s: str) -> Optional[float]:
    s_clean = s.replace(",", "")
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s_clean)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = float(m.group(3))
        if den != 0:
            return sign * float(m.group(2)) / den
    m2 = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s_clean)
    if m2:
        den = float(m2.group(2))
        if den != 0:
            return float(m2.group(1)) / den
    try:
        return float(s_clean)
    except Exception:
        return None


def _math_equiv_scalar(p: str, g: str) -> bool:
    if p == g:
        return True
    # Strip trailing % if gold has none or vice versa
    if p.rstrip("%") == g.rstrip("%") and p.rstrip("%"):
        return True
    # Also compare stripping thousands-separator commas for plain integers (e.g. 1,234 vs 1234)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", p) or re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", g):
        if p.replace(",", "") == g.replace(",", ""):
            return True
    fp, fg = _try_float(p), _try_float(g)
    if fp is not None and fg is not None:
        return abs(fp - fg) <= 1e-4 * max(1.0, abs(fg))
    # Sympy algebraic equivalence fallback on normalized expressions
    try:
        import sympy
        from sympy.parsing.latex import parse_latex

        ep = parse_latex(p)
        eg = parse_latex(g)
        if sympy.simplify(ep - eg) == 0:
            return True
    except Exception:
        pass
    return False


def _math_equiv(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    p = _normalize_math_expr(pred)
    g = _normalize_math_expr(gold)
    if _math_equiv_scalar(p, g):
        return True
    # Also try raw expressions directly with sympy in case normalization altered syntax
    try:
        import sympy
        from sympy.parsing.latex import parse_latex

        ep = parse_latex(_strip_var_assignment_prefix(pred).strip())
        eg = parse_latex(_strip_var_assignment_prefix(gold).strip())
        if sympy.simplify(ep - eg) == 0:
            return True
    except Exception:
        pass
    # Unordered set comparison: \{a, b, c\} or top-level comma-separated root lists (not tuples/intervals!)
    p_set, g_set = p, g
    is_braced_set = (
        p_set.startswith("\\{") and p_set.endswith("\\}")
        and g_set.startswith("\\{") and g_set.endswith("\\}")
    )
    if is_braced_set:
        p_set = p_set[2:-2]
        g_set = g_set[2:-2]
    # Only compare as unordered list if NOT an ordered tuple/interval like (a,b) or [a,b]
    p_parts = _split_top_level_commas(p_set)
    g_parts = _split_top_level_commas(g_set)
    if is_braced_set or (len(p_parts) > 1 or len(g_parts) > 1):
        # Guard against thousands separators like "1,000"
        if not (re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", p_set) or re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", g_set)):
            pe = _expand_pm_elements([x for x in p_parts if x])
            ge = _expand_pm_elements([x for x in g_parts if x])
            if len(pe) == len(ge) and len(pe) > 1:
                used = [False] * len(ge)
                all_ok = True
                for x in pe:
                    found = False
                    for j, y in enumerate(ge):
                        if not used[j] and _math_equiv_scalar(x, y):
                            used[j] = True
                            found = True
                            break
                    if not found:
                        all_ok = False
                        break
                if all_ok:
                    return True
    return False


def eval_math500(
    gen_batch: GenBatchFn,
    tokenizer,
    *,
    max_tokens: int = 8192,
    limit: Optional[int] = None,
) -> dict:
    from datasets import load_dataset

    ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    if limit is not None:
        ds = ds[:limit]
    eos_ids = get_eos_ids(tokenizer)
    sys_msg = "You are a skilled mathematician. Solve the problem step by step, concisely and accurately. Put your final answer inside \\boxed{}."
    prompts = [
        format_chat_ids(
            tokenizer,
            sys_msg,
            f"Problem:\n{r['problem']}\n\nShow your reasoning briefly and put your final answer inside \\boxed{{}}.",
        )
        for r in ds
    ]

    t0 = time.time()
    outs = gen_batch(prompts, max_tokens, eos_ids)
    raw_texts = [tokenizer.decode(gids, skip_special_tokens=True) for gids, _, _ in outs]

    correct = 0
    loops = 0
    by_level: Dict[str, List[int]] = {}
    items = []
    for r, txt, o in zip(ds, raw_texts, outs):
        pred = _extract_last_boxed(txt)
        if pred is None:
            # Fallback: look for explicit "Final Answer:" on the last matching line (preserve decimals!)
            matches = list(re.finditer(r"(?:final answer|the answer is|answer:)\s*[:$]?\s*([^\n]+)", txt, flags=re.I))
            if matches:
                cand = matches[-1].group(1).strip().rstrip(".")
                if len(cand) <= 80:
                    pred = cand
        ok = _math_equiv(pred, r["answer"])
        if ok:
            correct += 1
        if has_repetition_loop(txt):
            loops += 1
        lv = str(r.get("level", "?"))
        by_level.setdefault(lv, [0, 0])
        by_level[lv][0] += int(ok)
        by_level[lv][1] += 1
        items.append({
            "unique_id": r.get("unique_id", ""),
            "level": lv,
            "gold": r["answer"],
            "pred": pred,
            "correct": bool(ok),
            "gen_tokens": len(o[0]),
        })

    n = len(ds)
    p_acc = correct / max(n, 1)
    tot_pf_tok = sum(len(p) for p in prompts)
    tot_pf_ms = sum(x[1] for x in outs)
    tot_dec_tok = sum(len(x[0]) for x in outs)
    tot_dec_ms = sum(x[2] for x in outs)

    return {
        "benchmark": "math500",
        "n": n,
        "correct": correct,
        "acc": round(100.0 * p_acc, 2),
        "se": round(100.0 * math.sqrt(p_acc * (1.0 - p_acc) / max(n, 1)), 2),
        "by_level": {k: round(100.0 * v[0] / max(v[1], 1), 2) for k, v in sorted(by_level.items())},
        "loop_count": loops,
        "prefill_tok_s": round(tot_pf_tok / max(tot_pf_ms / 1000.0, 1e-6), 2),
        "decode_tok_s": round(tot_dec_tok / max(tot_dec_ms / 1000.0, 1e-6), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "items": items,
    }


# =============================================================================
# 4. GPQA-Diamond (n=198, CoT max_tokens=4096)
# =============================================================================


def _extract_mcq_letter(text: str) -> Optional[str]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    # 1. Explicit "Final Answer: X", "Answer: (X)", or "\\boxed{X}" — keep ([A-D]) CASE-SENSITIVE
    # so prose like "the answer is a complex..." never false-matches choice A!
    patterns = [
        r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm)\{)?\s*\(?([A-D])\)?\s*\}?\s*\}",
        r"(?i:final\s+answer|the\s+correct\s+answer|correct\s+option|answer)\s*(?i:is|:)\s*\*?\*?\(?([A-D])\)?\*?\*?(?:\b|\.|,|\s|$)",
        r"\*\*([A-D])\*\*\s*\.?\s*$",
        r"(?:^|\n)\s*\(?([A-D])\)?[\.\)]?\s*$",
    ]
    for pat in patterns:
        matches = list(re.finditer(pat, text))
        if matches:
            return matches[-1].group(1)
    # Last resort: standalone uppercase A/B/C/D in final lines
    last_lines = "\n".join(text.splitlines()[-3:])
    m = list(re.finditer(r"\b([A-D])\b", last_lines))
    if m:
        return m[-1].group(1)
    return None


def eval_gpqa_diamond(
    gen_batch: GenBatchFn,
    tokenizer,
    *,
    max_tokens: int = 8192,
    limit: Optional[int] = None,
) -> dict:
    from datasets import load_dataset

    ds = list(load_dataset("fingertap/GPQA-Diamond", split="test"))
    if limit is not None:
        ds = ds[:limit]
    eos_ids = get_eos_ids(tokenizer)
    sys_msg = (
        "You are a PhD-level scientist. Reason carefully and concisely through the question, "
        "then conclude with a line of the exact form 'Final Answer: X' where X is A, B, C, or D."
    )
    prompts = [
        format_chat_ids(
            tokenizer,
            sys_msg,
            f"{r['question']}\n\nReason step by step and end with 'Final Answer: X' (where X is A, B, C, or D).",
        )
        for r in ds
    ]

    t0 = time.time()
    outs = gen_batch(prompts, max_tokens, eos_ids)
    raw_texts = [tokenizer.decode(gids, skip_special_tokens=True) for gids, _, _ in outs]

    correct = 0
    loops = 0
    items = []
    for idx, (r, txt, o) in enumerate(zip(ds, raw_texts, outs)):
        gold = str(r["answer"]).strip().upper()[:1]
        pred = _extract_mcq_letter(txt)
        ok = pred == gold
        if ok:
            correct += 1
        if has_repetition_loop(txt):
            loops += 1
        items.append({
            "idx": idx,
            "gold": gold,
            "pred": pred,
            "correct": bool(ok),
            "gen_tokens": len(o[0]),
        })

    n = len(ds)
    p_acc = correct / max(n, 1)
    tot_pf_tok = sum(len(p) for p in prompts)
    tot_pf_ms = sum(x[1] for x in outs)
    tot_dec_tok = sum(len(x[0]) for x in outs)
    tot_dec_ms = sum(x[2] for x in outs)

    return {
        "benchmark": "gpqa_diamond",
        "n": n,
        "correct": correct,
        "acc": round(100.0 * p_acc, 2),
        "se": round(100.0 * math.sqrt(p_acc * (1.0 - p_acc) / max(n, 1)), 2),
        "loop_count": loops,
        "prefill_tok_s": round(tot_pf_tok / max(tot_pf_ms / 1000.0, 1e-6), 2),
        "decode_tok_s": round(tot_dec_tok / max(tot_dec_ms / 1000.0, 1e-6), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "items": items,
    }


# =============================================================================
# 5. SimpleQA Factual Recall (n=500 deterministic stratified, max_tokens=64)
# =============================================================================


def _norm_fact(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    s = re.sub(r"^(?:the|a|an)\s+", "", s)
    # Strip English ordinal suffixes on numbers (e.g. 'June 24th, 1896' -> 'june 24 1896')
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _grade_simpleqa(pred_raw: str, gold_raw: str) -> bool:
    pred_clean = re.sub(r"<think>.*?</think>", "", pred_raw, flags=re.S).strip()
    # Take first non-empty line if multi-line
    first_line = next((ln.strip() for ln in pred_clean.splitlines() if ln.strip()), pred_clean)
    p = _norm_fact(first_line)
    g = _norm_fact(gold_raw)
    if not g or not p:
        return False
    if p == g:
        return True
    # Exact word-boundary containment inside a concise answer (<= 24 words)
    if len(p.split()) <= 24 and re.search(rf"(?:^|\s){re.escape(g)}(?:\s|$)", p):
        return True
    # High token F1 (>= 0.85) for multi-token entities/dates (also ignoring connector 'to'/'and' in ranges)
    pt, gt = set(p.split()), set(g.split())
    if gt and pt:
        inter = len(pt & gt)
        if inter > 0:
            prec = inter / len(pt)
            rec = inter / len(gt)
            f1 = 2 * prec * rec / (prec + rec)
            if f1 >= 0.85:
                return True
    return False


def eval_simpleqa(
    gen_batch: GenBatchFn,
    tokenizer,
    *,
    limit: int = 500,
    max_tokens: int = 64,
) -> dict:
    from datasets import load_dataset

    ds_all = list(load_dataset("basicv8vc/SimpleQA", split="test"))
    if limit < len(ds_all):
        step = len(ds_all) / float(limit)
        ds = [ds_all[int(i * step)] for i in range(limit)]
    else:
        ds = ds_all

    eos_ids = get_eos_ids(tokenizer)
    sys_msg = (
        "Answer the factual question as concisely as possible with ONLY the exact answer "
        "(a name, date, number, or short phrase). Do not add explanation."
    )
    prompts = [format_chat_ids(tokenizer, sys_msg, r["problem"]) for r in ds]

    t0 = time.time()
    outs = gen_batch(prompts, max_tokens, eos_ids)
    raw_texts = [tokenizer.decode(gids, skip_special_tokens=True) for gids, _, _ in outs]

    correct = 0
    items = []
    for idx, (r, txt, o) in enumerate(zip(ds, raw_texts, outs)):
        ok = _grade_simpleqa(txt, r["answer"])
        if ok:
            correct += 1
        items.append({
            "idx": idx,
            "problem": r["problem"],
            "gold": r["answer"],
            "pred": txt.strip(),
            "correct": bool(ok),
        })

    n = len(ds)
    p_acc = correct / max(n, 1)
    tot_pf_tok = sum(len(p) for p in prompts)
    tot_pf_ms = sum(x[1] for x in outs)
    tot_dec_tok = sum(len(x[0]) for x in outs)
    tot_dec_ms = sum(x[2] for x in outs)

    return {
        "benchmark": "simpleqa",
        "n": n,
        "correct": correct,
        "acc": round(100.0 * p_acc, 2),
        "se": round(100.0 * math.sqrt(p_acc * (1.0 - p_acc) / max(n, 1)), 2),
        "prefill_tok_s": round(tot_pf_tok / max(tot_pf_ms / 1000.0, 1e-6), 2),
        "decode_tok_s": round(tot_dec_tok / max(tot_dec_ms / 1000.0, 1e-6), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "items": items,
    }


# =============================================================================
# 6. RULER Long-Context Suite (4K, 8K, 16K: S-NIAH, MK-NIAH, Multi-Hop VT)
# =============================================================================

_HAYSTACK_PARAS = [
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    "Across the valley, an old stone bridge spans the shallow river where travelers pause to rest "
    "before climbing the terraced hillside toward the northern ridge.",
    "In coastal observatories, barometers and tide gauges record subtle daily oscillations driven "
    "by lunar gravity and shifting offshore winds. Archivists transcribe the weekly tables into "
    "linen-bound ledgers stored in cool cedar cabinets.",
    "During autumn harvests, orchardists sort crates of apples by firmness and sugar content, "
    "reserving the crispest varieties for winter cellars while pressing the remainder into bright "
    "cider that ferments slowly in oak barrels.",
    "Cartographers survey mountain passes with brass theodolites, triangulating granite peaks "
    "against distant church spires to refine contour intervals on newly engraved copper plates.",
    "Botanists cataloging alpine meadows note how snowmelt timing governs the blooming sequence "
    "of gentians, saxifrages, and dwarf willows along wind-scoured moraines.",
    "Librarians repairing nineteenth-century atlases reinforce brittle spines with Japanese "
    "mulberry paper and wheat-starch paste, preserving hand-tinted coastal soundings for future readers.",
]


def _build_ruler_probes(
    tokenizer,
    lengths: Sequence[int] = (4096, 8192, 16384),
    probes_per_subtask: int = 12,
    seed: int = 2026,
) -> List[dict]:
    """Deterministic RULER-style long-context probe suite across S-NIAH, MK-NIAH, and Variable Tracking."""
    rng = random.Random(seed)
    # Pre-tokenize haystack paragraphs once to control token budget accurately
    para_lens = [len(tokenizer(p + "\n", add_special_tokens=False).input_ids) for p in _HAYSTACK_PARAS]
    avg_para_toks = sum(para_lens) / len(para_lens)
    sys_msg = "You are a precise reading-comprehension assistant. Answer with ONLY the exact requested number or code, nothing else."

    probes: List[dict] = []
    for ctx_len in lengths:
        # Leave ~220 tokens for chat framing + instructions + needles + generation
        target_hay_toks = max(512, ctx_len - 240)
        n_paras = max(10, int(target_hay_toks / avg_para_toks))
        depths = [(i + 0.5) / probes_per_subtask for i in range(probes_per_subtask)]

        # Subtask A: Single-Key Needle-in-a-Haystack (S-NIAH)
        for di, depth in enumerate(depths):
            key_name = f"KEY_{rng.randint(100, 999)}"
            secret = str(rng.randint(1000000, 9999999))
            needle = f"IMPORTANT RECORD: The special magic number for {key_name} is {secret}."
            paras = [_HAYSTACK_PARAS[(di * 7 + j) % len(_HAYSTACK_PARAS)] for j in range(n_paras)]
            pos = max(1, min(n_paras - 1, int(depth * n_paras)))
            paras.insert(pos, needle)
            user_msg = (
                "Read the following document carefully and find the special magic number.\n\n"
                + "\n".join(paras)
                + f"\n\nQuestion: What is the special magic number for {key_name}? Reply with only the 7-digit number."
            )
            pids = format_chat_ids(tokenizer, sys_msg, user_msg)
            probes.append({
                "ctx_len": ctx_len,
                "subtask": "s_niah",
                "depth": round(depth, 3),
                "gold": secret,
                "prompt_ids": pids,
            })

        # Subtask B: Multi-Key Needle-in-a-Haystack (MK-NIAH, 4 keys -> query 1)
        for di, depth in enumerate(depths):
            keys = [f"ALPHA_{rng.randint(100,999)}", f"BETA_{rng.randint(100,999)}",
                    f"GAMMA_{rng.randint(100,999)}", f"DELTA_{rng.randint(100,999)}"]
            vals = [str(rng.randint(1000000, 9999999)) for _ in range(4)]
            target_idx = di % 4
            paras = [_HAYSTACK_PARAS[(di * 11 + j + 2) % len(_HAYSTACK_PARAS)] for j in range(n_paras)]
            # Place the 4 needles spread across the document, with target at `depth`
            positions = sorted([
                max(1, min(n_paras - 1, int(((depth + k * 0.23) % 0.94 + 0.03) * n_paras)))
                for k in range(4)
            ])
            order = list(range(4))
            # Ensure target needle lands at the slot closest to `depth`
            target_slot = min(range(4), key=lambda s: abs(positions[s] / n_paras - depth))
            order[target_slot], order[target_idx] = order[target_idx], order[target_slot]
            for offset, (slot_pos, kidx) in enumerate(zip(positions, order)):
                paras.insert(slot_pos + offset, f"VAULT ENTRY: The passcode for {keys[kidx]} is {vals[kidx]}.")
            user_msg = (
                "Read the following document containing multiple vault passcodes.\n\n"
                + "\n".join(paras)
                + f"\n\nQuestion: What is the passcode for {keys[target_idx]}? Reply with only the 7-digit number."
            )
            pids = format_chat_ids(tokenizer, sys_msg, user_msg)
            probes.append({
                "ctx_len": ctx_len,
                "subtask": "mk_niah",
                "depth": round(depth, 3),
                "gold": vals[target_idx],
                "prompt_ids": pids,
            })

        # Subtask C: Multi-Hop Variable Tracking (VT: 4-hop chain scattered across context)
        for di, depth in enumerate(depths):
            base_val = str(rng.randint(10000, 99999))
            tag = rng.randint(10, 99)
            v0, v1, v2, v3 = f"X{tag}", f"Y{tag}", f"Z{tag}", f"W{tag}"
            hops = [
                f"MEMO: Assign variable {v0} = {base_val}.",
                f"MEMO: Assign variable {v1} = {v0}.",
                f"MEMO: Assign variable {v2} = {v1}.",
                f"MEMO: Assign variable {v3} = {v2}.",
            ]
            paras = [_HAYSTACK_PARAS[(di * 13 + j + 4) % len(_HAYSTACK_PARAS)] for j in range(n_paras)]
            # Monotonically ordered positions across the haystack
            start_frac = 0.05 + 0.20 * (di / max(probes_per_subtask - 1, 1))
            hop_fracs = [start_frac + k * 0.22 for k in range(4)]
            for offset, (hf, stmt) in enumerate(zip(hop_fracs, hops)):
                p_idx = max(1, min(len(paras) - 1, int(hf * n_paras) + offset))
                paras.insert(p_idx, stmt)
            user_msg = (
                "Track the variable assignments scattered through the following text.\n\n"
                + "\n".join(paras)
                + f"\n\nQuestion: What is the final integer value of variable {v3}? Reply with only the 5-digit number."
            )
            pids = format_chat_ids(tokenizer, sys_msg, user_msg)
            probes.append({
                "ctx_len": ctx_len,
                "subtask": "var_track",
                "depth": round(depth, 3),
                "gold": base_val,
                "prompt_ids": pids,
            })

    return probes


def eval_ruler_longctx(
    gen_batch: GenBatchFn,
    tokenizer,
    *,
    lengths: Sequence[int] = (4096, 8192, 16384),
    probes_per_subtask: int = 12,
    max_tokens: int = 32,
) -> dict:
    probes = _build_ruler_probes(tokenizer, lengths=lengths, probes_per_subtask=probes_per_subtask)
    eos_ids = get_eos_ids(tokenizer)
    prompts = [p["prompt_ids"] for p in probes]

    t0 = time.time()
    outs = gen_batch(prompts, max_tokens, eos_ids)
    raw_texts = [tokenizer.decode(gids, skip_special_tokens=True) for gids, _, _ in outs]

    by_len: Dict[str, dict] = {}
    by_sub: Dict[str, List[int]] = {}
    tot_ok = 0
    items = []
    for p, txt, o in zip(probes, raw_texts, outs):
        clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        ok = bool(re.search(rf"(?<!\d){re.escape(p['gold'])}(?!\d)", clean))
        tot_ok += int(ok)
        lk = str(p["ctx_len"])
        by_len.setdefault(lk, {"ok": 0, "n": 0, "pf_tok": 0, "pf_ms": 0.0, "sub": {}})
        by_len[lk]["ok"] += int(ok)
        by_len[lk]["n"] += 1
        by_len[lk]["pf_tok"] += len(p["prompt_ids"])
        by_len[lk]["pf_ms"] += o[1]
        by_len[lk]["sub"].setdefault(p["subtask"], [0, 0])
        by_len[lk]["sub"][p["subtask"]][0] += int(ok)
        by_len[lk]["sub"][p["subtask"]][1] += 1
        by_sub.setdefault(p["subtask"], [0, 0])
        by_sub[p["subtask"]][0] += int(ok)
        by_sub[p["subtask"]][1] += 1
        items.append({
            "ctx_len": p["ctx_len"],
            "actual_toks": len(p["prompt_ids"]),
            "subtask": p["subtask"],
            "depth": p["depth"],
            "gold": p["gold"],
            "pred": clean[:80],
            "correct": bool(ok),
            "pf_ms": round(o[1], 1),
        })

    n = len(probes)
    summary_by_len = {}
    for lk, d in by_len.items():
        summary_by_len[lk] = {
            "acc": round(100.0 * d["ok"] / max(d["n"], 1), 2),
            "correct": d["ok"],
            "n": d["n"],
            "prefill_tok_s": round(d["pf_tok"] / max(d["pf_ms"] / 1000.0, 1e-6), 1),
            "by_subtask": {sk: round(100.0 * sv[0] / max(sv[1], 1), 2) for sk, sv in d["sub"].items()},
        }

    return {
        "benchmark": "ruler_longctx",
        "n": n,
        "correct": tot_ok,
        "acc": round(100.0 * tot_ok / max(n, 1), 2),
        "by_length": summary_by_len,
        "by_subtask": {sk: round(100.0 * sv[0] / max(sv[1], 1), 2) for sk, sv in by_sub.items()},
        "elapsed_s": round(time.time() - t0, 1),
        "items": items,
    }


# =============================================================================
# Unified Suite Runner with Per-Task Incremental Caching
# =============================================================================

ALL_RT_V2_TASKS = ("humaneval_plus", "mbpp_plus", "math500", "gpqa_diamond", "simpleqa", "ruler_longctx")


def run_rt_v2_suite(
    gen_fn_factory: Callable[[str], GenBatchFn],
    tokenizer,
    cache_dir: Path,
    *,
    tasks: Sequence[str] = ALL_RT_V2_TASKS,
    force: bool = False,
    commit_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, dict] = {}
    for tname in tasks:
        tfile = cache_dir / f"{tname}.json"
        if (not force) and tfile.exists():
            cached = json.loads(tfile.read_text())
            results[tname] = cached
            metric = cached.get("pass_at_1", cached.get("acc"))
            print(f"  [rt_v2 cache hit] {tname}: {metric}%", flush=True)
            continue

        gen_batch = gen_fn_factory(tname)
        print(f"  [rt_v2] Running {tname}...", flush=True)
        if tname == "humaneval_plus":
            res = eval_humaneval_plus(gen_batch, tokenizer)
        elif tname == "mbpp_plus":
            res = eval_mbpp_plus(gen_batch, tokenizer)
        elif tname == "math500":
            res = eval_math500(gen_batch, tokenizer)
        elif tname == "gpqa_diamond":
            res = eval_gpqa_diamond(gen_batch, tokenizer)
        elif tname == "simpleqa":
            res = eval_simpleqa(gen_batch, tokenizer, limit=500)
        elif tname == "ruler_longctx":
            res = eval_ruler_longctx(gen_batch, tokenizer, lengths=(4096, 8192, 16384), probes_per_subtask=12)
        else:
            raise ValueError(f"Unknown rt_v2 task: {tname}")

        tfile.write_text(json.dumps(res, indent=2))
        if commit_fn is not None:
            commit_fn()
        results[tname] = res
        metric = res.get("pass_at_1", res.get("acc"))
        print(f"  [rt_v2 DONE] {tname}: {metric}% ({res.get('elapsed_s')}s)", flush=True)
    return results
