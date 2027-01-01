#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Real-Engine Evaluation Driver for `twindragon-runtime eval-worker`.

Drives the ACTUAL compiled Rust `twindragon-runtime` inference engine (bit-exact `HTwistDot` A7/A8
integer activations, online RHT, quantized `lm_head`, F16/I8 KV cache — CPU AVX2/AVX-512/NEON
or Apple Silicon `--gpu` Metal!) with ZERO fake-dequantized PyTorch weights:

  1. Multi-Domain Held-Out PPL + Exact Real-Engine KL-Divergence vs Real-Engine BF16:
       - WikiText-2 test, C4 validation, GSM8K math, MBPP Python code
       - Exact top-128 + tail-bucket KL, Top-1 & Top-5 agreement, per-token KL vectors for paired CI
  2. Execution-Verified Coding (`HumanEval` — 164 Python problems actually executed against unit tests!)
  3. Generative Multi-Step Math (`GSM8K` — 3-shot CoT greedy decode + repetition/loop check)
  4. Hard 10-Choice Reasoning (`MMLU-Pro` — KV-cached single-prefill-per-question loglikelihood)

Can run standalone locally (including `--gpu` on Apple Silicon Metal!) or sharded across Modal CPUs.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class TwindragonRuntimeWorker:
    """Persistent subprocess client for `twindragon-runtime eval-worker`."""

    def __init__(
        self,
        bin_path: str,
        model_path: str,
        *,
        profile: str = "bf16",
        kv: str = "f16",
        max_seq: int = 2048,
        threads: int = 8,
        gpu: bool = False,
        env: Optional[dict] = None,
    ) -> None:
        cmd = [
            bin_path,
            "eval-worker",
            model_path,
            "--profile",
            profile,
            "--kv",
            kv,
            "--max-seq",
            str(max_seq),
            "--threads",
            str(threads),
        ]
        if gpu:
            cmd.append("--gpu")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY "):
            rc = self.proc.poll()
            raise RuntimeError(f"twindragon-runtime eval-worker failed to start (rc={rc}): {ready!r}")
        parts = ready.split()
        self.body_bpw = float(parts[1])
        self.body_mb = float(parts[2])
        self.vocab_size = int(parts[3])

    def _send(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK"):
            raise RuntimeError(f"eval-worker error on `{line[:40]}...`: {resp!r}")
        return resp

    def loglik(self, ctx_ids: Sequence[int], cont_ids: Sequence[int]) -> Tuple[float, bool]:
        all_ids = list(ctx_ids) + list(cont_ids)
        resp = self._send(f"LOGLIK {len(ctx_ids)} " + " ".join(str(x) for x in all_ids))
        parts = resp.split()
        return float(parts[1]), parts[2] == "1"

    def generate(
        self, prompt_ids: Sequence[int], max_tokens: int, eos_ids: Sequence[int]
    ) -> Tuple[List[int], float, float]:
        eos_part = " ".join(str(x) for x in eos_ids)
        prompt_part = " ".join(str(x) for x in prompt_ids)
        line = f"GEN {max_tokens} {len(eos_ids)}"
        if eos_part:
            line += f" {eos_part}"
        line += f" -- {prompt_part}"
        resp = self._send(line)
        parts = resp.split()
        pf_ms = float(parts[1])
        dec_ms = float(parts[2])
        gen_ids = [int(x) for x in parts[3:]]
        return gen_ids, pf_ms, dec_ms

    def save_probe(
        self, out_bin: str, score_start: int, topk: int, token_ids: Sequence[int]
    ) -> Tuple[float, int]:
        resp = self._send(
            f"SAVE_PROBE {out_bin} {score_start} {topk} " + " ".join(str(x) for x in token_ids)
        )
        parts = resp.split()
        return float(parts[1]), int(parts[2])

    def eval_probe(
        self, ref_bin: str, kl_out_bin: str, score_start: int, token_ids: Sequence[int]
    ) -> Tuple[float, int, float, float, float]:
        resp = self._send(
            f"EVAL_PROBE {ref_bin} {kl_out_bin} {score_start} "
            + " ".join(str(x) for x in token_ids)
        )
        parts = resp.split()
        return float(parts[1]), int(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])

    def nll(self, score_start: int, token_ids: Sequence[int]) -> Tuple[float, int]:
        resp = self._send(f"NLL {score_start} " + " ".join(str(x) for x in token_ids))
        parts = resp.split()
        return float(parts[1]), int(parts[2])

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.wait(timeout=10)


# -----------------------------------------------------------------------------
# Multi-Domain Held-Out Corpora (Zero overlap with C4-train calibration!)
# -----------------------------------------------------------------------------


def build_multidomain_probe_chunks(
    tokenizer,
    wikitext_path: Optional[str] = None,
    chunks_per_domain: int = 4,
    ctx: int = 512,
) -> Dict[str, List[List[int]]]:
    from datasets import load_dataset

    need = chunks_per_domain * ctx
    domains: Dict[str, List[int]] = {}

    if wikitext_path and os.path.exists(wikitext_path):
        wt_text = Path(wikitext_path).read_text(encoding="utf-8")
    else:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_text = "\n\n".join(ds["text"])
    domains["wikitext2"] = tokenizer(wt_text, add_special_tokens=False).input_ids[:need]

    c4_toks: List[int] = []
    ds_c4 = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    for row in ds_c4:
        txt = row.get("text", "")
        if len(txt) < 200:
            continue
        c4_toks.extend(tokenizer(txt, add_special_tokens=False).input_ids)
        if len(c4_toks) >= need:
            break
    domains["c4_val"] = c4_toks[:need]

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_text = "\n\n".join(f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_gsm)
    domains["gsm8k_text"] = tokenizer(gsm_text, add_special_tokens=False).input_ids[:need]

    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    mbpp_text = "\n\n".join(f"# {r['text']}\n{r['code']}" for r in ds_mbpp)
    domains["mbpp_code"] = tokenizer(mbpp_text, add_special_tokens=False).input_ids[:need]

    out: Dict[str, List[List[int]]] = {}
    for dom, ids in domains.items():
        n_ch = len(ids) // ctx
        out[dom] = [ids[c * ctx : (c + 1) * ctx] for c in range(n_ch)]
    return out


def eval_multidomain_fidelity(
    worker: TwindragonRuntimeWorker,
    chunks_by_dom: Dict[str, List[List[int]]],
    ref_dir: Path,
    kl_out_dir: Optional[Path],
    is_bf16_ref: bool,
    topk: int = 128,
) -> dict:
    """
    Run multi-domain PPL + exact real-engine KL-Divergence / Top-1 / Top-5 vs real-engine BF16.
    """
    ref_dir.mkdir(parents=True, exist_ok=True)
    if kl_out_dir is not None:
        kl_out_dir.mkdir(parents=True, exist_ok=True)

    per_domain: Dict[str, dict] = {}
    all_kl_chunks: List[np.ndarray] = []
    tot_nll = 0.0
    tot_cnt = 0
    tot_t1 = 0.0
    tot_t5 = 0.0

    for dom, chunk_list in chunks_by_dom.items():
        d_nll = 0.0
        d_cnt = 0
        d_kl_list: List[np.ndarray] = []
        d_t1 = 0.0
        d_t5 = 0.0
        for ci, ch in enumerate(chunk_list):
            t_ch = time.time()
            score_start = len(ch) // 2
            ref_bin = str(ref_dir / f"{dom}_{ci:02d}.bin")
            if is_bf16_ref:
                nll, cnt = worker.save_probe(ref_bin, score_start, topk, ch)
                d_nll += nll
                d_cnt += cnt
                d_t1 += cnt
                d_t5 += cnt
                d_kl_list.append(np.zeros(cnt, dtype=np.float32))
            else:
                kl_bin = str(kl_out_dir / f"{dom}_{ci:02d}.f32") if kl_out_dir else "-"
                nll, cnt, _klm, t1, t5 = worker.eval_probe(ref_bin, kl_bin, score_start, ch)
                d_nll += nll
                d_cnt += cnt
                d_t1 += t1 * cnt
                d_t5 += t5 * cnt
                if kl_out_dir is not None:
                    d_kl_list.append(np.fromfile(kl_bin, dtype="<f4"))
                else:
                    d_kl_list.append(np.full(cnt, _klm, dtype=np.float32))
            print(
                f"    chunk {dom}[{ci}] ({len(ch)} tok) done in {time.time() - t_ch:.2f}s "
                f"(PPL={math.exp(nll / max(cnt, 1)):.3f})",
                flush=True,
            )

        d_kl = np.concatenate(d_kl_list, axis=0) if d_kl_list else np.zeros(1, dtype=np.float32)
        all_kl_chunks.append(d_kl)
        tot_nll += d_nll
        tot_cnt += d_cnt
        tot_t1 += d_t1
        tot_t5 += d_t5
        per_domain[dom] = {
            "ppl": round(math.exp(d_nll / max(d_cnt, 1)), 4),
            "kl": round(float(d_kl.mean()), 5),
            "top1": round(100.0 * d_t1 / max(d_cnt, 1), 2),
            "top5": round(100.0 * d_t5 / max(d_cnt, 1), 2),
            "tokens": d_cnt,
        }
        print(
            f"  [fidelity] {dom}: PPL={per_domain[dom]['ppl']:.4f} "
            f"KL={per_domain[dom]['kl']:.5f} Top1={per_domain[dom]['top1']:.2f}%",
            flush=True,
        )

    all_kl = np.concatenate(all_kl_chunks, axis=0)
    if kl_out_dir is not None:
        np.save(kl_out_dir / "all_kl.npy", all_kl.astype(np.float32))

    return {
        "overall_ppl": round(math.exp(tot_nll / max(tot_cnt, 1)), 4),
        "kl_mean": round(float(all_kl.mean()), 5),
        "kl_se": round(float(all_kl.std(ddof=1) / math.sqrt(max(len(all_kl), 1))), 5),
        "top1_agree": round(100.0 * tot_t1 / max(tot_cnt, 1), 2),
        "top5_agree": round(100.0 * tot_t5 / max(tot_cnt, 1), 2),
        "scored_tokens": tot_cnt,
        "per_domain": per_domain,
    }


# -----------------------------------------------------------------------------
# Execution-Verified HumanEval Coding Benchmark (Real Autoregressive Decode!)
# -----------------------------------------------------------------------------


def _truncate_humaneval_completion(text: str) -> str:
    """Stop cleanly at the first top-level definition / class / comment block."""
    stop_markers = ["\ndef ", "\nclass ", "\nif __name__", "\n# Test", "\nprint(", "\nassert ", "```"]
    cut = len(text)
    for m in stop_markers:
        idx = text.find(m)
        if idx != -1 and idx < cut:
            cut = idx
    return text[:cut]


def _has_repetition_loop(text: str) -> bool:
    """Detect degenerate low-bit repetition loops (>= 4 consecutive identical 20-char windows)."""
    if len(text) < 120:
        return False
    tail = text[-120:]
    for w in (12, 20, 30):
        seg = tail[-w:]
        if tail.count(seg) >= 4:
            return True
    return False


def _exec_humaneval_solution(prompt: str, completion: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> bool:
    program = f"{prompt}{completion}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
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


def eval_humaneval(
    worker: TwindragonRuntimeWorker,
    tokenizer,
    *,
    max_tokens: int = 256,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict:
    from datasets import load_dataset

    ds = list(load_dataset("openai/openai_humaneval", split="test"))
    eos_ids = [x for x in (tokenizer.eos_token_id, 151645, 151643) if x is not None]
    eos_ids = sorted(set(eos_ids))

    items = [row for idx, row in enumerate(ds) if idx % num_shards == shard_idx]
    results = []
    pf_toks = 0
    pf_ms_sum = 0.0
    dec_toks = 0
    dec_ms_sum = 0.0
    loops = 0

    for row in items:
        prompt = row["prompt"]
        p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        gen_ids, pf_ms, dec_ms = worker.generate(p_ids, max_tokens=max_tokens, eos_ids=eos_ids)
        raw_comp = tokenizer.decode(gen_ids, skip_special_tokens=True)
        comp = _truncate_humaneval_completion(raw_comp)
        passed = _exec_humaneval_solution(prompt, comp, row["test"], row["entry_point"])
        looped = _has_repetition_loop(raw_comp)
        if looped:
            loops += 1
        pf_toks += len(p_ids)
        pf_ms_sum += pf_ms
        dec_toks += len(gen_ids)
        dec_ms_sum += dec_ms
        results.append({
            "task_id": row["task_id"],
            "passed": passed,
            "gen_tokens": len(gen_ids),
            "looped": looped,
        })
        if len(results) % 10 == 0 or len(results) == len(items):
            np_now = sum(1 for r in results if r["passed"])
            dts = dec_toks / max(dec_ms_sum * 1e-3, 1e-6)
            print(
                f"  [humaneval s{shard_idx}/{num_shards}] {len(results)}/{len(items)} "
                f"pass={np_now}/{len(results)} ({100.0*np_now/len(results):.1f}%) dec={dts:.1f} tok/s",
                flush=True,
            )

    n = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    return {
        "benchmark": "humaneval",
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "n": n,
        "passed": n_pass,
        "pass_at_1": round(100.0 * n_pass / max(n, 1), 2),
        "loop_count": loops,
        "prefill_tok_s": round(pf_toks / max(pf_ms_sum * 1e-3, 1e-6), 2),
        "decode_tok_s": round(dec_toks / max(dec_ms_sum * 1e-3, 1e-6), 2),
        "items": results,
    }


# -----------------------------------------------------------------------------
# Generative 3-Shot CoT GSM8K Math Benchmark (Real Autoregressive Decode!)
# -----------------------------------------------------------------------------

GSM8K_FEWSHOT = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. #### 6

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. #### 39

"""


def _extract_gsm8k_num(text: str) -> Optional[str]:
    # Stop at next Question: if model kept generating
    q_idx = text.find("\nQuestion:")
    if q_idx != -1:
        text = text[:q_idx]
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = re.findall(r"-?\d(?:[\d,]*\d)?(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return None


def _nums_equal(a: Optional[str], b: Optional[str]) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) <= 1e-6
    except ValueError:
        return False


def eval_gsm8k_gen(
    worker: TwindragonRuntimeWorker,
    tokenizer,
    *,
    limit: int = 128,
    max_tokens: int = 224,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict:
    from datasets import load_dataset

    ds = list(load_dataset("openai/gsm8k", "main", split="test"))
    if limit > 0:
        # Deterministic evenly spaced subset across full test split
        step = max(1, len(ds) // limit)
        ds = ds[::step][:limit]

    eos_ids = [x for x in (tokenizer.eos_token_id, 151645, 151643) if x is not None]
    eos_ids = sorted(set(eos_ids))

    items = [(idx, row) for idx, row in enumerate(ds) if idx % num_shards == shard_idx]
    results = []
    pf_toks = 0
    pf_ms_sum = 0.0
    dec_toks = 0
    dec_ms_sum = 0.0
    loops = 0

    for idx, row in items:
        prompt = f"{GSM8K_FEWSHOT}Question: {row['question']}\nAnswer:"
        p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        gen_ids, pf_ms, dec_ms = worker.generate(p_ids, max_tokens=max_tokens, eos_ids=eos_ids)
        out_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        gold = _extract_gsm8k_num(row["answer"])
        pred = _extract_gsm8k_num(out_txt)
        ok = _nums_equal(gold, pred)
        looped = _has_repetition_loop(out_txt)
        if looped:
            loops += 1
        pf_toks += len(p_ids)
        pf_ms_sum += pf_ms
        dec_toks += len(gen_ids)
        dec_ms_sum += dec_ms
        results.append({
            "idx": idx,
            "correct": ok,
            "gold": gold,
            "pred": pred,
            "gen_tokens": len(gen_ids),
            "looped": looped,
        })
        if len(results) % 10 == 0 or len(results) == len(items):
            ok_now = sum(1 for r in results if r["correct"])
            dts = dec_toks / max(dec_ms_sum * 1e-3, 1e-6)
            print(
                f"  [gsm8k s{shard_idx}/{num_shards}] {len(results)}/{len(items)} "
                f"EM={ok_now}/{len(results)} ({100.0*ok_now/len(results):.1f}%) dec={dts:.1f} tok/s",
                flush=True,
            )

    n = len(results)
    n_ok = sum(1 for r in results if r["correct"])
    return {
        "benchmark": "gsm8k_gen",
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "n": n,
        "correct": n_ok,
        "em": round(100.0 * n_ok / max(n, 1), 2),
        "loop_count": loops,
        "prefill_tok_s": round(pf_toks / max(pf_ms_sum * 1e-3, 1e-6), 2),
        "decode_tok_s": round(dec_toks / max(dec_ms_sum * 1e-3, 1e-6), 2),
        "items": results,
    }


# -----------------------------------------------------------------------------
# Hard 10-Choice Reasoning: MMLU-Pro (Single Prefill per Question via KV Cache!)
# -----------------------------------------------------------------------------


def eval_mmlu_pro(
    worker: TwindragonRuntimeWorker,
    tokenizer,
    *,
    limit: int = 300,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict:
    from datasets import load_dataset

    ds = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    # Deterministic stratified selection across all categories
    if limit > 0 and limit < len(ds):
        step = len(ds) / float(limit)
        ds = [ds[int(i * step)] for i in range(limit)]

    letters = "ABCDEFGHIJ"
    letter_toks = [tokenizer(f" {ch}", add_special_tokens=False).input_ids for ch in letters]
    items = [(idx, row) for idx, row in enumerate(ds) if idx % num_shards == shard_idx]
    results = []

    for idx, row in items:
        opts = row["options"]
        lines = [f"Question: {row['question']}", "Options:"]
        for i, opt in enumerate(opts):
            lines.append(f"{letters[i]}. {opt}")
        lines.append("Answer:")
        ctx_str = "\n".join(lines)
        ctx_ids = tokenizer(ctx_str, add_special_tokens=False).input_ids
        if len(ctx_ids) > 1800:
            ctx_ids = ctx_ids[-1800:]

        best_i = 0
        best_lp = -1e30
        for i in range(len(opts)):
            lp, _ = worker.loglik(ctx_ids, letter_toks[i])
            if lp > best_lp:
                best_lp = lp
                best_i = i
        gold_i = int(row["answer_index"])
        results.append({
            "idx": idx,
            "category": row.get("category", ""),
            "correct": best_i == gold_i,
            "pred": best_i,
            "gold": gold_i,
        })
        if len(results) % 15 == 0 or len(results) == len(items):
            ok_now = sum(1 for r in results if r["correct"])
            print(
                f"  [mmlu_pro s{shard_idx}/{num_shards}] {len(results)}/{len(items)} "
                f"acc={ok_now}/{len(results)} ({100.0*ok_now/len(results):.1f}%)",
                flush=True,
            )

    n = len(results)
    n_ok = sum(1 for r in results if r["correct"])
    p = n_ok / max(n, 1)
    se = math.sqrt(p * (1.0 - p) / max(n, 1))
    return {
        "benchmark": "mmlu_pro",
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "n": n,
        "correct": n_ok,
        "acc": round(100.0 * p, 2),
        "se": round(100.0 * se, 2),
        "items": results,
    }


def main() -> None:
    """Standalone local CLI (e.g., Apple Silicon Metal GPU `--gpu` or CPU)."""
    import argparse
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description="Real-Engine Twindragon Runtime Eval Driver")
    p.add_argument("--bin", required=True, help="Path to compiled `twindragon-runtime` binary")
    p.add_argument("--model", required=True, help="Path to `.fspr` checkpoint or HF BF16 dir")
    p.add_argument("--tokenizer", required=True, help="HF model dir or repo ID for tokenizer")
    p.add_argument("--profile", default="bf16")
    p.add_argument("--kv", default="f16", choices=["f32", "f16", "i8"])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu", action="store_true", help="Use Apple Silicon Metal GPU")
    p.add_argument("--tasks", default="fidelity,humaneval,gsm8k,mmlu_pro")
    p.add_argument("--ref-dir", default="/tmp/twindragon_real_eval_ref")
    p.add_argument("--is-bf16-ref", action="store_true")
    p.add_argument("--out", default="")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    worker = TwindragonRuntimeWorker(
        args.bin,
        args.model,
        profile=args.profile,
        kv=args.kv,
        max_seq=2048,
        threads=args.threads,
        gpu=args.gpu,
    )
    out: Dict[str, object] = {
        "model": args.model,
        "body_bpw": worker.body_bpw,
        "body_mb": worker.body_mb,
        "kv": args.kv,
        "gpu": args.gpu,
    }
    try:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        if "fidelity" in tasks:
            chunks = build_multidomain_probe_chunks(tok)
            out["fidelity"] = eval_multidomain_fidelity(
                worker, chunks, Path(args.ref_dir), None, is_bf16_ref=args.is_bf16_ref
            )
        if "humaneval" in tasks:
            out["humaneval"] = eval_humaneval(worker, tok)
        if "gsm8k" in tasks:
            out["gsm8k"] = eval_gsm8k_gen(worker, tok, limit=128)
        if "mmlu_pro" in tasks:
            out["mmlu_pro"] = eval_mmlu_pro(worker, tok, limit=300)
    finally:
        worker.close()

    txt = json.dumps(out, indent=2)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt)


if __name__ == "__main__":
    main()
