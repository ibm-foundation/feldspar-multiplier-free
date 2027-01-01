#!/usr/bin/env python3
"""An INDEPENDENT reference forward, to check the C engine against.

Why this exists. Kernel parity compares the engine to itself: it proves
that swapping the coded-GEMV datapath does not move a logit, which is a
real and necessary property — and completely blind to the things most
likely to be wrong. A muP scalar applied in the wrong place, MoE gating
softmaxed before top-k instead of after, a sliding window off by one, a
sink using the unmasked log-sum-exp: every one of those is bit-identical
across kernels and wrong in every one of them.

So this is a second implementation, in numpy, written from the
architecture description rather than transliterated from the C. It reads
the same container, runs the same fixed token sequence, and compares
logits.

WHAT IT CAN AND CANNOT CATCH. It is not a bit-exactness check and does
not pretend to be: the engine accumulates in fp32 and this accumulates in
float64, so the two legitimately differ in the last few bits. It is a
STRUCTURAL check. The errors it exists to catch move logits by whole
percent, not by 1e-7 — a dropped residual_multiplier changes every
downstream activation; the wrong gating order reweights whole experts.
The default tolerance is chosen well below that and well above fp noise,
and the report prints the actual margin so the gap is visible rather
than assumed.

The declared activation grid (§10) IS replicated here, because it is part
of what the engine is specified to compute, not an artifact of it.

Usage:
  python3 tools/ptq/ref_forward.py --container DIR --logits DUMP.f32
  python3 tools/ptq/ref_forward.py --container DIR --logits DUMP.f32 \\
        --negative-control residual_multiplier
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "reference", "v3"))
from fspec3.container import read_container            # noqa: E402
from fspec3.fastenc import decode_tensor               # noqa: E402
from fspec3.encode import encode_rows, decode_rows     # noqa: E402


class Container:
    """Decoded weights in MODEL column order, plus the side tensors.

    fsc 2: `dyad` side tensors arrive as float32 (exact — every dyad a
    producer wrote from an f32 is f32-representable), `i32` perms as ints;
    embedding tables are coded tensors. Legacy fs3c 1 fp32 sidecars come
    through the same view (read-only support)."""

    def __init__(self, path):
        coded, fp, _attn = read_container(path)
        self.fp = fp
        self.W = {}
        for name, (rows, rc, menu) in coded.items():
            M = decode_tensor(rows, rc, menu)             # (out, coded-in)
            perm = fp.get(name + ".perm")
            if perm is not None:
                # Coded column j holds model column perm[j]; undo it so the
                # rest of this file can think in model order.
                out = np.zeros_like(M)
                out[:, perm.astype(int)] = M
                M = out
            self.W[name] = M

    def mat(self, name):
        if name not in self.W:
            raise KeyError(f"container has no coded tensor {name!r}")
        return self.W[name]

    def vec(self, name):
        if name not in self.fp:
            raise KeyError(f"container has no side tensor {name!r}")
        return self.fp[name].astype(np.float64)

    def table(self, name, rows, cols):
        """A coded tensor (embedding/head, fsc 2), or a dyad side tensor
        (router) — either is a declared table."""
        if name in self.fp:
            return self.fp[name].astype(np.float64).reshape(rows, cols)
        return self.mat(name)


def grid_quant(x, cap):
    """The engine's declared per-vector power-of-two activation grid.

    Replicated exactly, including round-half-to-even (C lrintf under the
    default rounding mode) and the clamp, because it is part of the
    specified computation. Returns (q, 2**e)."""
    amax = np.max(np.abs(x))
    if amax == 0.0:
        return np.zeros_like(x), 0.0
    e = int(np.ceil(np.log2(amax / cap)))
    q = np.rint(x * 2.0 ** (-e))
    q = np.clip(q, -cap, cap)
    return q, 2.0 ** e


def gemv(C, name, x, cap):
    q, scale = grid_quant(x, cap)
    return C.mat(name) @ q * scale


def rms_norm(x, g, eps):
    return x / np.sqrt(np.mean(x * x) + eps) * g


def rope(v, n_heads, dh, pos, theta):
    v = v.reshape(n_heads, dh).copy()
    half = dh // 2
    i = np.arange(half)
    ang = pos * theta ** (-2.0 * i / dh)
    c, s = np.cos(ang), np.sin(ang)
    a, b = v[:, :half].copy(), v[:, half:].copy()
    v[:, :half] = a * c - b * s
    v[:, half:] = b * c + a * s
    return v.reshape(-1)


# --- spec §8 coded attention, the reference way -------------------------
#
# The engine's coded variant (runtime/lm-rs/src/ops.rs AttnCoded over
# runtime/lm-rs/coded) is checked here by an INDEPENDENT construction: the
# reference encoder fspec3.encode.encode_rows (the exact weighted argmin
# the spec's §8.1 "ordinary rate-class object" means), decode_rows for the
# denotation 2^(e+o) V, and plain float64 numpy for the score, softmax,
# pow2 rounding and AV. Everything the engine does in integers is exact by
# its own tests; this catches what integer identities cannot — the WRONG
# operand encoded, a mis-indexed cache slot, the wrong reading window, an
# unapplied muP scalar, the sink gate in the wrong place.
def coded_vec(x, rc):
    """One head vector -> its dequantized coded value (float64, exact)."""
    rows = encode_rows(np.asarray(x, dtype=np.float64)[None, :], rc)
    return decode_rows(rows)[0]


def pow2_weights(p, floor_log2):
    """§8.3: nearest power of two in log2; below 2^floor -> 0; NO renorm."""
    w = np.zeros_like(p)
    live = p > 0
    l = np.log2(np.where(live, p, 1.0))
    keep = live & (l >= floor_log2)
    w[keep] = np.exp2(np.round(l[keep]))
    return w


def silu(x):
    return x / (1.0 + np.exp(-x))


def forward(C, cfg, tokens, cap, attn="fp32", attn_class="C2", pow2_floor=-16):
    D, H, KVH = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    DH = cfg.get("head_dim", D // H)
    FF, V, L = cfg["intermediate_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
    eps = cfg.get("rms_norm_eps", 1e-5)
    theta = cfg.get("rope_theta", 10000.0)
    emb_m = cfg.get("embedding_multiplier", 1.0)
    res_m = cfg.get("residual_multiplier", 1.0)
    log_s = cfg.get("logits_scaling", 1.0)
    attn_m = cfg.get("attention_multiplier", 1.0 / np.sqrt(DH))
    n_exp = cfg.get("num_local_experts", 0)
    top_k = cfg.get("num_experts_per_tok", 0)
    sh_ff = cfg.get("shared_intermediate_size", 0)
    window = cfg.get("sliding_window", 0)
    sliding = cfg.get("layer_sliding", [1] * L if window else [0] * L)
    sinks_on = bool(cfg.get("attention_sinks", False))
    grp = H // KVH

    emb = C.table("embed_tokens", V, D)
    head = C.table("lm_head", V, D) if "lm_head" in C.fp or "lm_head" in C.W else emb
    norm_f = C.vec("norm.weight")

    kc = np.zeros((L, len(tokens), KVH, DH))
    vc = np.zeros((L, len(tokens), KVH, DH))
    out_logits = []

    for pos, tok in enumerate(tokens):
        h = emb[tok] * emb_m
        for l in range(L):
            p = f"layers.{l}."
            xn = rms_norm(h, C.vec(p + "input_layernorm.weight"), eps)
            q = gemv(C, p + "self_attn.q_proj", xn, cap)
            k = gemv(C, p + "self_attn.k_proj", xn, cap)
            v = gemv(C, p + "self_attn.v_proj", xn, cap)
            q = rope(q, H, DH, pos, theta)
            k = rope(k, KVH, DH, pos, theta)
            k = k.reshape(KVH, DH)
            v = v.reshape(KVH, DH)
            if attn == "coded":
                # K and V go on the codebook at WRITE, once (§8.2); the
                # engine's f32 projections are re-quantized from float64
                # of the same values, so encode from f32-rounded inputs.
                k = np.stack([coded_vec(k[i].astype(np.float32), attn_class) for i in range(KVH)])
                v = np.stack([coded_vec(v[i].astype(np.float32), attn_class) for i in range(KVH)])
            kc[l, pos] = k
            vc[l, pos] = v

            lo = 0
            if window and sliding[l]:
                lo = max(0, pos - window + 1)
            att = np.zeros(H * DH)
            qh = q.reshape(H, DH)
            if attn == "coded":
                qh = np.stack([coded_vec(qh[hh].astype(np.float32), attn_class) for hh in range(H)])
            for hh in range(H):
                kvh = hh // grp
                s = kc[l, lo:pos + 1, kvh] @ qh[hh] * attn_m
                mx = s.max()
                ex = np.exp(s - mx)
                den = ex.sum()
                if attn == "coded":
                    o = pow2_weights(ex / den, pow2_floor) @ vc[l, lo:pos + 1, kvh]
                else:
                    o = (ex / den) @ vc[l, lo:pos + 1, kvh]
                if sinks_on:
                    lse = mx + np.log(den)
                    o = o / (1.0 + np.exp(-(lse - C.vec(p + "self_attn.sinks")[hh])))
                att[hh * DH:(hh + 1) * DH] = o
            h = h + res_m * gemv(C, p + "self_attn.o_proj", att, cap)

            xn = rms_norm(h, C.vec(p + "post_attention_layernorm.weight"), eps)
            if n_exp:
                logits_r = C.table(p + "block_sparse_moe.router", n_exp, D) @ xn
                # top-k FIRST, then softmax over the selected logits only.
                idx = np.argsort(-logits_r, kind="stable")[:top_k]
                if cfg.get("_gating_softmax_first"):
                    all_g = np.exp(logits_r - logits_r.max())
                    g = (all_g / all_g.sum())[idx]      # negative control
                else:
                    sel = logits_r[idx]
                    g = np.exp(sel - sel.max())
                    g = g / g.sum()
                mlp = np.zeros(D)
                for gi, e in zip(g, idx):
                    q_ = p + f"block_sparse_moe.experts.{e}."
                    a_ = silu(gemv(C, q_ + "gate_proj", xn, cap))
                    b_ = gemv(C, q_ + "up_proj", xn, cap)
                    mlp += gi * gemv(C, q_ + "down_proj", a_ * b_, cap)
                if sh_ff:
                    q_ = p + "shared_mlp."
                    a_ = silu(gemv(C, q_ + "gate_proj", xn, cap))
                    b_ = gemv(C, q_ + "up_proj", xn, cap)
                    mlp += gemv(C, q_ + "down_proj", a_ * b_, cap)
            else:
                a_ = silu(gemv(C, p + "mlp.gate_proj", xn, cap))
                b_ = gemv(C, p + "mlp.up_proj", xn, cap)
                mlp = gemv(C, p + "mlp.down_proj", a_ * b_, cap)
            h = h + res_m * mlp

        out_logits.append(head @ rms_norm(h, norm_f, eps) / log_s)
    return np.array(out_logits)


# Realistic structural bugs, each returning a human description. These are
# the mistakes this whole architecture-record design exists to prevent, so
# they are the right thing to prove the check can see.
def _nc_attn_mult(cfg):
    dh = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    cfg["attention_multiplier"] = float(1.0 / np.sqrt(dh))
    return ("attention_multiplier replaced by the classical 1/sqrt(head_dim) "
            "— the exact silent default the engine refuses to apply")


def _nc_res_mult(cfg):
    cfg["residual_multiplier"] = 1.0
    return "residual_multiplier dropped to 1.0 (muP scalar not applied)"


def _nc_logit_scale(cfg):
    cfg["logits_scaling"] = 1.0
    return "logits_scaling dropped to 1.0"


def _nc_gating(cfg):
    cfg["_gating_softmax_first"] = True
    return "MoE gating softmaxed over ALL experts, then truncated to top-k"


def _nc_no_window(cfg):
    cfg["sliding_window"] = 0
    return "sliding window disabled (every layer attends to the full prefix)"


NEGATIVE_CONTROLS = {
    "attn-mult": _nc_attn_mult,
    "res-mult": _nc_res_mult,
    "logit-scale": _nc_logit_scale,
    "gating-order": _nc_gating,
    "no-window": _nc_no_window,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--logits", required=True,
                    help="float32 dump from FC_DUMP_LOGITS")
    ap.add_argument("--agrid", type=int, default=32767,
                    help="must match FC_AGRID used by the engine")
    ap.add_argument("--tol", type=float, default=5e-4,
                    help="max allowed relative deviation. Chosen as roughly "
                         "the geometric mean of the two measured bounds: the "
                         "worst observed fp32-vs-float64 noise across the "
                         "families is 4.2e-5 (llama, whose residual "
                         "multiplier is 1 so activations do not damp), and "
                         "the WEAKEST negative control lands at 5.4e-3. "
                         "5e-4 sits ~12x above the noise and ~11x below the "
                         "weakest real bug. Re-derive both numbers before "
                         "moving it; a tolerance set by taste rather than "
                         "by measurement is how a check quietly stops "
                         "checking.")
    ap.add_argument("--attn", choices=("fp32", "coded"), default="fp32",
                    help="attention treatment the engine ran with: fp32 "
                         "(default) or the spec §8 coded variant "
                         "(FC_ATTN=coded); the reference reproduces it "
                         "with fspec3's own encoder")
    ap.add_argument("--attn-class", default="C2",
                    help="operand rate class (engine FC_ATTN_CLASS)")
    ap.add_argument("--pow2-floor", type=int, default=-16,
                    help="log2 floor below which an attention weight is 0 "
                         "(engine FC_ATTN_POW2_FLOOR)")
    ap.add_argument("--negative-control", metavar="BUG",
                    choices=sorted(NEGATIVE_CONTROLS),
                    help="inject a REALISTIC structural bug and require the "
                         "check to fail. A check that cannot fail is not a "
                         "check. These are deliberately not 1%% nudges — a "
                         "small perturbation can sit under any sane "
                         "tolerance and prove nothing; these are the "
                         "mistakes people actually make. Choices: "
                         + ", ".join(sorted(NEGATIVE_CONTROLS)))
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.container, "arch.json")))
    if args.negative_control:
        name = args.negative_control
        why = NEGATIVE_CONTROLS[name](cfg)
        print(f"NEGATIVE CONTROL '{name}': {why} — this run MUST fail")

    got = np.fromfile(args.logits, dtype=np.float32)
    V = cfg["vocab_size"]
    if got.size % V:
        sys.exit(f"dump size {got.size} is not a multiple of vocab {V}")
    got = got.reshape(-1, V).astype(np.float64)
    tokens = [t % V for t in range(got.shape[0])]

    C = Container(args.container)
    want = forward(C, cfg, tokens, args.agrid, attn=args.attn,
                   attn_class=args.attn_class, pow2_floor=args.pow2_floor)

    scale = max(np.abs(want).max(), 1e-30)
    absdiff = np.abs(want - got)
    rel = absdiff.max() / scale
    # Rank agreement is the property that actually matters for generation.
    argmax_match = int((want.argmax(1) == got.argmax(1)).sum())

    print(f"positions {got.shape[0]}  vocab {V}  arch {cfg.get('arch')}  "
          f"attention {args.attn}"
          + (f" (class {args.attn_class}, pow2 floor 2^{args.pow2_floor})"
             if args.attn == "coded" else ""))
    print(f"max |Δ| {absdiff.max():.3e}   relative {rel:.3e}   "
          f"tolerance {args.tol:.1e}")
    print(f"argmax agreement {argmax_match}/{got.shape[0]}")
    print(f"margin: {args.tol / rel:.1f}x inside tolerance" if rel > 0
          else "margin: exact")

    ok = rel <= args.tol and argmax_match == got.shape[0]
    if args.negative_control:
        if ok:
            print("NEGATIVE CONTROL PASSED THE CHECK — the comparison is not "
                  "sensitive enough to be worth anything")
            return 1
        print("negative control correctly FAILED: the check has teeth")
        return 0
    print("REFERENCE AGREEMENT: ok" if ok else "REFERENCE AGREEMENT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
