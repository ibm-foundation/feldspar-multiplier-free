#!/usr/bin/env python3
"""Status-quo GPU serving baseline: HF transformers, bf16, one H100.

Produces the NAMED comparand rows the GPU serving line's claims are
measured against (D-great-3 discipline: no win claimed from format
arithmetic — the status quo gets measured on the same node + model).

Rows (greppable "RESULT hf_baseline" lines):
  - prefill_tok_s: batch-1 forward over a SEQLEN prompt, use_cache on,
    median of RUNS timed with cuda synchronize around the call.
  - decode_tok_s: greedy generate; timed as the DIFFERENCE between
    (PROMPT + 1 + DECODE_N new tokens) and (PROMPT + 1) generates, so
    the prompt's prefill and the constant setup cancel.

Deliberately plain: stock transformers attention (sdpa default), no
torch.compile, no speculative tricks — the honest "what you get today"
row, with the config printed so the label travels. bf16 is NOT
bit-exact serving; these rows are the SPEED comparand only.
"""
import os
import time

import torch
from transformers import AutoModelForCausalLM

MODEL = os.environ.get("HFB_MODEL", "example-org/dense-model")
SEQLEN = int(os.environ.get("HFB_SEQLEN", "512"))
PREFILL_RUNS = int(os.environ.get("HFB_RUNS", "5"))
DECODE_N = int(os.environ.get("HFB_DECODE_N", "64"))
PROMPT_N = int(os.environ.get("HFB_PROMPT_N", "16"))


def sync():
    torch.cuda.synchronize()


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def main():
    assert torch.cuda.is_available(), "GPU baseline needs a CUDA device"
    dev = "cuda"
    torch.manual_seed(11)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
    V = model.config.vocab_size
    attn = getattr(model.config, "_attn_implementation", "default")
    print(f"hf_baseline: model={MODEL} dtype=bf16 attn={attn} "
          f"device={torch.cuda.get_device_name(0)}", flush=True)

    ids = torch.randint(0, V, (1, SEQLEN), device=dev)
    with torch.no_grad():
        model(ids[:, :8])                     # warmup / lazy init
        sync()
        ts = []
        for _ in range(PREFILL_RUNS):
            t0 = time.perf_counter()
            model(ids, use_cache=True)
            sync()
            ts.append(time.perf_counter() - t0)
    pt = median(ts)
    print(f"RESULT hf_baseline prefill_tok_s={SEQLEN / pt:.1f} "
          f"seqlen={SEQLEN} batch=1 runs={PREFILL_RUNS} "
          f"median_s={pt:.4f} model={MODEL} dtype=bf16", flush=True)

    prompt = torch.randint(0, V, (1, PROMPT_N), device=dev)

    def gen_time(new_tokens):
        sync()
        t0 = time.perf_counter()
        out = model.generate(prompt, max_new_tokens=new_tokens,
                             min_new_tokens=new_tokens, do_sample=False,
                             pad_token_id=0)
        sync()
        # early-EOS truncation silently inflated a decode row once
        # (job 1442394: 1690 tok/s on a dense 3B, 5x above the memory
        # ceiling) — assert the tokens were actually generated.
        assert out.shape[1] == PROMPT_N + new_tokens, out.shape
        return time.perf_counter() - t0

    with torch.no_grad():
        gen_time(4)                           # warmup
        t_short = median([gen_time(1) for _ in range(3)])
        t_long = median([gen_time(1 + DECODE_N) for _ in range(3)])
    dt = t_long - t_short
    print(f"RESULT hf_baseline decode_tok_s={DECODE_N / dt:.2f} "
          f"decode_n={DECODE_N} prompt_n={PROMPT_N} batch=1 "
          f"diff_s={dt:.4f} model={MODEL} dtype=bf16", flush=True)


if __name__ == "__main__":
    main()
