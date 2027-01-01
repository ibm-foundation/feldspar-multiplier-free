#!/usr/bin/env python3
"""Stock-serving GPU baseline rows via vLLM: bf16 and fp8, single-stream.

The comparand-of-record set for the GPU serving line (David,
2026-09-06): regular non-bit-exact inference at normal precisions,
ALWAYS listing bf16, fp8, and NVFP4. This script measures the vLLM
rows (the serving stack people actually use — raw transformers rows
come from bench_hf_baseline.py as a secondary point) and prints the
NVFP4 status line explicitly so tables carry the full ladder with
honest per-row status (r3).

Rows (greppable "RESULT vllm_baseline"):
  - prefill_tok_s: SEQLEN-token prompt, max_tokens=1, median of RUNS.
  - decode_tok_s: difference between (1 + DECODE_N) and (1) new-token
    generates on a PROMPT_N-token prompt, greedy.

Precision via VLB_PRECISION: "bf16" (dtype=bfloat16) or "fp8"
(vLLM quantization="fp8" — stock on-the-fly W8A8-fp8 on H100).
Run each precision in its OWN process (GPU memory is not released
reliably between LLM instances).

These rows are SPEED comparands only — none of this is bit-exact
serving.
"""
import os
import time

MODEL = os.environ.get("VLB_MODEL", "example-org/dense-model")
PRECISION = os.environ.get("VLB_PRECISION", "bf16")
SEQLEN = int(os.environ.get("VLB_SEQLEN", "512"))
RUNS = int(os.environ.get("VLB_RUNS", "5"))
DECODE_N = int(os.environ.get("VLB_DECODE_N", "64"))
PROMPT_N = int(os.environ.get("VLB_PROMPT_N", "16"))


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def main():
    import random

    import vllm
    from vllm import LLM, SamplingParams

    kwargs = dict(model=MODEL, max_model_len=max(SEQLEN + DECODE_N + 8, 1024),
                  gpu_memory_utilization=0.85)
    if PRECISION == "fp8":
        kwargs["quantization"] = "fp8"
    else:
        kwargs["dtype"] = "bfloat16"
    llm = LLM(**kwargs)
    print(f"vllm_baseline: vllm={vllm.__version__} model={MODEL} "
          f"precision={PRECISION} kwargs={kwargs}", flush=True)

    rng = random.Random(11)
    # token-id prompts avoid tokenizer variance; sample from the vocab
    vocab = llm.get_tokenizer().vocab_size
    prompt = {"prompt_token_ids":
              [rng.randrange(1, vocab - 1) for _ in range(SEQLEN)]}
    one = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)

    llm.generate([prompt], one)                     # warmup
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        llm.generate([prompt], one)
        ts.append(time.perf_counter() - t0)
    pt = median(ts)
    print(f"RESULT vllm_baseline precision={PRECISION} "
          f"prefill_tok_s={SEQLEN / pt:.1f} seqlen={SEQLEN} batch=1 "
          f"runs={RUNS} median_s={pt:.4f} model={MODEL}", flush=True)

    short = {"prompt_token_ids":
             [rng.randrange(1, vocab - 1) for _ in range(PROMPT_N)]}
    long_p = SamplingParams(max_tokens=1 + DECODE_N, temperature=0.0,
                            ignore_eos=True)

    def gen_time(sp):
        t0 = time.perf_counter()
        llm.generate([short], sp)
        return time.perf_counter() - t0

    gen_time(long_p)                                # warmup
    t_short = median([gen_time(one) for _ in range(3)])
    t_long = median([gen_time(long_p) for _ in range(3)])
    dt = t_long - t_short
    print(f"RESULT vllm_baseline precision={PRECISION} "
          f"decode_tok_s={DECODE_N / dt:.2f} decode_n={DECODE_N} "
          f"prompt_n={PROMPT_N} batch=1 diff_s={dt:.4f} model={MODEL}",
          flush=True)
    print("RESULT nvfp4_baseline status=not-run "
          "reason=nvfp4-tensor-cores-are-blackwell;-no-blackwell-node-"
          "reachable (listed per the comparand-set rule)", flush=True)


if __name__ == "__main__":
    main()
