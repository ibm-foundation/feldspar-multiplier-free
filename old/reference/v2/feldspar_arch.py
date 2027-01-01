"""Architecture descriptors, tensor-role rules, and a fake weight source.

One config space covers every model the codec must handle, across two
families and a fake/real weight axis:

  family "dense"    : tok/pos(+learned) embeddings, LayerNorm, GELU 2-matrix
                      MLP, full softmax attention, optional RoPE.
  family "moe_swa"  : mup-moe-swa — RoPE, RMSNorm, SwiGLU experts + shared
                      expert, sliding-window attention + learnable sinks, muP.

Sizes are points in this space (see ARCH). A weight source is either a real
checkpoint or `fake_state_dict(name, seed)` — random weights at the exact
shapes, for perf/plumbing at any scale with no checkpoint or GPU.

`tensor_role(name, shape)` classifies each tensor for the codec:
  "coded"   2D matmul weight -> feldspar codebook (multiplier-free)
  "coded3d" stacked experts [E,out,in] -> code each slice
  "fp"      embeddings (lookups), norm/affine, biases, sinks, router
"""
from __future__ import annotations

ARCH = {
    # trivial: the CPU-trainable sandbox (matches tiny_gpt.pt)
    "trivial": dict(family="dense", d=128, nl=4, nh=4, vocab=65, ctx=96,
                    pos="learned", norm="layernorm", norm_bias=True,
                    mlp="gelu2", ffn_mult=4),
    # 70-150M dense, pythia-class (RoPE, no learned pos)
    "pythia-70m": dict(family="dense", d=512, nl=6, nh=8, vocab=50304,
                       ctx=2048, pos="rope", norm="layernorm", norm_bias=True,
                       mlp="gelu2", ffn_mult=4),
    "pythia-160m": dict(family="dense", d=768, nl=12, nh=12, vocab=50304,
                        ctx=2048, pos="rope", norm="layernorm",
                        norm_bias=True, mlp="gelu2", ffn_mult=4),
    # the real targets: mup-moe-swa MoE
}


def _full_attn_layers(nl):
    return {0} | set(range(3, nl, 4))


def tensor_role(name, shape):
    nd = len(shape)
    if name.endswith(".mask"):
        return "skip"                     # attention causal buffer, not a param
    if nd == 1:
        return "fp"                       # norms, biases, sinks
    if "embed" in name or name.endswith(("tok.weight", "pos.weight")):
        return "embed"                    # lookups -> int8 rows, multiplier-free
    if "router" in name:
        return "fp"                       # tiny + sensitive; keep fp for now
    if nd == 3:
        return "coded3d"                  # stacked experts [E, out, in]
    if nd == 2 and shape[1] % 4 == 0:
        return "coded"                    # qkv/proj/up/down/head/expert-lin
    return "fp"


def param_count(name):
    c = ARCH[name]
    if c["family"] == "dense":
        d, nl, v, ff = c["d"], c["nl"], c["vocab"], c["d"] * c["ffn_mult"]
        emb = v * d + (c["ctx"] * d if c["pos"] == "learned" else 0)
        per = 4 * d * d + 2 * d * ff       # qkv(3d*d)+proj(d*d)=4dd ; up+down
        return emb + nl * per + v * d
    d, nl, v = c["d"], c["nl"], c["vocab"]
    kv = c["kv"] * c["head_dim"]
    attn = 2 * d * d + 2 * kv * d
    shared = 3 * c["shared_ffn"] * d
    experts = c["experts"] * 3 * c["expert_ffn"] * d
    return v * d + nl * (attn + shared + experts + c["experts"] * d)


def fake_tensors(name, seed=0):
    """Lazily yield (tensor_name, tensor) at the exact shapes for `name`.

    Streaming so 3B/20B fake models are never materialized whole — the codec
    consumes one tensor at a time.
    """
    import torch
    g = torch.Generator().manual_seed(seed)
    c = ARCH[name]
    d, nl, v = c["d"], c["nl"], c["vocab"]

    def rnd(*shape, std=0.02):
        return torch.randn(*shape, generator=g) * std

    if c["family"] == "dense":
        ff = d * c["ffn_mult"]
        yield "tok.weight", rnd(v, d)
        if c["pos"] == "learned":
            yield "pos.weight", rnd(c["ctx"], d)
        for l in range(nl):
            p = f"blocks.{l}."
            for ln in ("ln1", "ln2"):
                yield p + ln + ".weight", torch.ones(d)
                if c["norm_bias"]:
                    yield p + ln + ".bias", torch.zeros(d)
            yield p + "qkv.weight", rnd(3 * d, d)
            yield p + "proj.weight", rnd(d, d)
            yield p + "up.weight", rnd(ff, d)
            yield p + "down.weight", rnd(d, ff)
        yield "lnf.weight", torch.ones(d)
        if c["norm_bias"]:
            yield "lnf.bias", torch.zeros(d)
        yield "head.weight", rnd(v, d)
        return

    # moe_swa (mup-moe-swa HF names)
    kv = c["kv"] * c["head_dim"]
    E, ff, sh = c["experts"], c["expert_ffn"], c["shared_ffn"]
    yield "model.embed_tokens.weight", rnd(v, d)
    yield "model.norm.weight", torch.ones(d)
    for l in range(nl):
        p = f"model.layers.{l}."
        yield p + "input_layernorm.weight", torch.ones(d)
        yield p + "post_attention_layernorm.weight", torch.ones(d)
        yield p + "self_attn.q_proj.weight", rnd(d, d)
        yield p + "self_attn.k_proj.weight", rnd(kv, d)
        yield p + "self_attn.v_proj.weight", rnd(kv, d)
        yield p + "self_attn.o_proj.weight", rnd(d, d)
        if c["sinks"]:
            yield p + "self_attn.sinks", torch.zeros(c["nh"])
        yield p + "block_sparse_moe.router.weight", rnd(E, d)
        yield p + "block_sparse_moe.experts.gate_up_proj", rnd(E, 2 * ff, d)
        yield p + "block_sparse_moe.experts.down_proj", rnd(E, d, ff)
        yield p + "shared_mlp.input_linear.weight", rnd(2 * sh, d)
        yield p + "shared_mlp.output_linear.weight", rnd(d, sh)


def fake_state_dict(name, seed=0):
    """Materialize the whole fake model — small descriptors only."""
    return {k: v for k, v in fake_tensors(name, seed)}


if __name__ == "__main__":
    SMALL = {"trivial", "pythia-70m", "pythia-160m"}
    for n in ARCH:
        pc = param_count(n) / 1e6
        if n in SMALL:                      # safe to materialize + classify
            roles = {}
            for k, t in fake_tensors(n):
                roles[tensor_role(k, tuple(t.shape))] = \
                    roles.get(tensor_role(k, tuple(t.shape)), 0) + 1
            r = " ".join(f"{k}:{v}" for k, v in sorted(roles.items()))
        else:                               # analytic only (3B/20B would OOM)
            r = "(analytic; streamed at codec time)"
        print(f"{n:16s} {ARCH[n]['family']:8s} {pc:9.1f}M  {r}")
