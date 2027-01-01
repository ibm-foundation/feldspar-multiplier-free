#!/usr/bin/env python3
"""Emit the `arch.json` architecture record a container needs to be served.

The C engine (runtime/engines/mup) refuses to start without this file,
on purpose: MuP's four muP scalars have no safe defaults. A missing
attention_multiplier silently becomes 1/sqrt(head_dim), the model still
runs, and every number it produces is quietly wrong. Better to stop.

This tool does no inference and no guessing — it copies fields straight
across from an HF config.json, and FAILS listing what is absent. If a
field is missing from the source config, that is a fact about the source
that a human has to resolve, not something to paper over.

  python3 tools/ptq/write_arch.py --config path/to/config.json --out DIR
  python3 tools/ptq/write_arch.py --model example-org/dense-model --out DIR

muP dense and 4.2 share one architecture across 3B/8B/30B, so the three
sizes are three records and zero code changes. MuP MoE (MoE) and the sliding-window MoE
(MoE + sliding-window) add the expert and sliding-window fields below; they are
copied through and declared today even though the engine's forward path
for them is a later slice — the record is not the blocker.
"""
import argparse
import json
import os
import sys

# (arch.json key, HF config.json key, required?)
FIELDS = [
    ("hidden_size",            "hidden_size",            True),
    ("num_hidden_layers",      "num_hidden_layers",      True),
    ("num_attention_heads",    "num_attention_heads",    True),
    ("num_key_value_heads",    "num_key_value_heads",    True),
    ("intermediate_size",      "intermediate_size",      True),
    ("vocab_size",             "vocab_size",             True),
    # The four muP scalars: required, never defaulted. See module docstring.
    ("embedding_multiplier",   "embedding_multiplier",   True),
    ("attention_multiplier",   "attention_multiplier",   True),
    ("residual_multiplier",    "residual_multiplier",    True),
    ("logits_scaling",         "logits_scaling",         True),
    # Optional: real defaults exist for these and are documented in the spec
    # of the architecture, so silence is not dangerous.
    ("head_dim",               "head_dim",               False),
    ("rms_norm_eps",           "rms_norm_eps",           False),
    ("rope_theta",             "rope_theta",             False),
    ("tie_word_embeddings",    "tie_word_embeddings",    False),
    # MoE (MuP MoE) and sliding window
    ("num_local_experts",      "num_local_experts",      False),
    ("num_experts_per_tok",    "num_experts_per_tok",    False),
    ("shared_intermediate_size", "shared_intermediate_size", False),
    ("sliding_window",         "sliding_window",         False),
]

ARCH_BY_MODEL_TYPE = {
    "mup":          "mup-dense",
    "mupmoe":       "mup-moe",
    "mupmoeshared": "mup-moe",
    "mupmoe_swa":   "mup-moe-swa",
    "mup_swa":      "mup-moe-swa",
}


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="path to an HF config.json")
    src.add_argument("--model", help="HF repo id; reads its config.json")
    ap.add_argument("--out", required=True, help="container directory")
    ap.add_argument("--arch", help="override the arch string")
    args = ap.parse_args()

    if args.config:
        cfg = json.load(open(args.config))
        origin = args.config
    else:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(args.model, "config.json")
        cfg = json.load(open(p))
        origin = args.model

    model_type = cfg.get("model_type", "")
    arch = args.arch or ARCH_BY_MODEL_TYPE.get(model_type)
    if not arch:
        sys.exit(f"unrecognised model_type {model_type!r}; pass --arch "
                 f"explicitly if you know what this is "
                 f"(known: {', '.join(sorted(ARCH_BY_MODEL_TYPE))})")

    out = {"arch": arch}
    missing = []
    for dst, srck, required in FIELDS:
        if srck in cfg and cfg[srck] is not None:
            out[dst] = cfg[srck]
        elif required:
            missing.append(srck)
    if missing:
        sys.exit(
            f"{origin} has no " + ", ".join(missing) + ".\n"
            "These have no safe default — a wrong muP scalar or shape "
            "produces plausible numbers that are silently incorrect. "
            "Resolve them from the model card or the modelling code and "
            "add them to the source config, rather than letting this tool "
            "invent them.")

    out["_origin"] = origin
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "arch.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}: arch={arch} "
          f"L={out['num_hidden_layers']} D={out['hidden_size']} "
          f"H={out['num_attention_heads']}/{out['num_key_value_heads']} "
          f"FF={out['intermediate_size']} V={out['vocab_size']}")
    if out.get("num_local_experts"):
        print(f"  MoE: {out['num_local_experts']} experts, "
              f"top-{out.get('num_experts_per_tok')}, "
              f"shared FF {out.get('shared_intermediate_size', 0)}")
    if out.get("sliding_window"):
        print(f"  sliding window: {out['sliding_window']}")


if __name__ == "__main__":
    main()
