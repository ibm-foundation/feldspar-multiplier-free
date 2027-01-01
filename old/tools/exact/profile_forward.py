#!/usr/bin/env python3
"""EXACT-PROFILE forward (spec v4.5 §12–§15) — the GENERATING reference.

Every intermediate value is an exact dyadic (Fraction with a power-of-two
denominator); weights are the coded streams decoded exactly; side tensors
are the container's exact dyads; the nonlinear ops are the PINNED
procedures of fspec3.profile (Newton reciprocal / rsqrt at the declared
accumulator width, exact base-2 exponential from the pinned constants,
exact SiLU on the folded pre-activation, codebook rotors for position).
NO floating point, NO requantization of any activation: the forward is
bit-reproducible from the token ids. Output: the exact logits per
position as normalized dyadics (odd mantissa in hex, exponent) — the
object an engine must reproduce bit for bit (G10).

Reads an EXACT-PROFILE checkpoint (tools/ptq/make_test_container.py
--profile: export folds applied before coding, arch.json "profile" block).

  /usr/bin/python3 tools/exact/profile_forward.py --container DIR --positions 6 --dump OUT.tsv
        [--compare ENGINE.tsv]     # bit-exact comparison with an engine's dump
"""
import argparse
import json
import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "reference", "v3"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fspec3 import profile as P                      # noqa: E402
from fspec3.profile import Dy                        # noqa: E402  (the pinned-width dyadic)
from exact_forward import ExactContainer            # noqa: E402  (exact container reading)


def dy(m, e):
    return Dy(m, e)


def profile_matrix(rows, perm, out_cols):
    """Coded rows -> (i16-range weights in MODEL column order, per-row
    exponent): weight = codeword coordinate << octave, row exponent =
    e_r − 1, so value = w · 2^E_r. Mirrors runtime/lm-rs/src/profile.rs
    `pmat` exactly — the same small integers, the same row scales, so the
    two GEMVs renormalize at the same points (that is what bit-identity
    needs; a globally aligned integer matrix does NOT: its big weights get
    truncated by the pinned width)."""
    from fspec3.codeword import value_d, ZERO
    W, E = [], []
    for row in rows:
        r = [0] * out_cols
        for c, (o, cw) in enumerate(row.syms):
            v = value_d(cw) if cw is not ZERO else (0, 0, 0, 0)
            for i in range(4):
                j = 4 * c + i
                col = int(perm[j]) if perm is not None else j
                r[col] = v[i] << o
        W.append(r)
        E.append(row.e - 1)
    return W, E


def vec_frac(ints, e):
    return [Dy(v, e) for v in ints]


def gemv(W, x, b=None):
    """y_r = Σ_j w_rj x_j · 2^{E_r} (+ b_r) at the PINNED WIDTH — the same
    procedure the engine runs (profile.rs::gemv_ib): align the activations to
    max(e)−32, accumulate exactly in integers, emit at PREC bits with the
    row's own exponent."""
    Wm, We = W
    live = [d.e for d in x if d.m != 0]
    hi = max(live) if live else 0
    e0 = hi - 32                      # GUARD = 32, same rule as the engine
    xm = [((d.m << (d.e - e0)) if d.e >= e0 else (d.m >> (e0 - d.e))) for d in x]
    out = []
    for r, row in enumerate(Wm):
        acc = 0
        for wij, xj in zip(row, xm):
            if wij:
                acc += xj * wij
        y = Dy(acc, e0 + We[r])
        out.append(y if b is None else y.add(b[r]))
    return out


def norm_dyadic(d):
    """Dy → (odd mantissa, exponent)."""
    return d.norm()


def attach_pmat(C):
    """Give the container a profile-format matrix accessor (per-row exponents)."""
    def pmat(self, name):
        rows, rc, menu = self._coded[name]
        perm = self.i32.get(name + ".perm")
        if perm is None and self.legacy:
            p32 = self.fp32.get(name + ".perm")
            perm = None if p32 is None else p32.astype(int)
        return profile_matrix(rows, perm, 4 * len(rows[0].syms))
    import types
    C.pmat = types.MethodType(pmat, C)
    return C


def forward(C, arch, tokens, W_acc):
    prof = arch["profile"]
    D = arch["hidden_size"]; H = arch["num_attention_heads"]; KVH = arch["num_key_value_heads"]
    DH = arch["head_dim"]; L = arch["num_hidden_layers"]; V = arch["vocab_size"]
    grp = H // KVH
    eps_d = Dy(int(prof["eps_d_m"]), int(prof["eps_d_e"]))
    emb_m = Dy(int(prof["embedding_multiplier"]), 0)
    a_log2 = prof["attention_scale_log2"]
    l_log2 = prof["logits_scale_log2"]
    position = prof["position"]
    gens = prof.get("rotor_generators")       # [head][chunk] (rotors)
    rope = None
    if position == "rope":
        f_r = int(prof["rope_f_r"]); npos = int(prof["rope_positions"])
        cs_int, cs_e = C._side("rope_cs")     # exact dyads (k · 2^-12)
        csf = vec_frac(cs_int, cs_e)
        rope = [[(csf[(pp * (DH // 2) + i) * 2], csf[(pp * (DH // 2) + i) * 2 + 1]) for i in range(DH // 2)] for pp in range(npos)]
    else:
        assert position == "rotors"
    embM, embE = C.pmat("embed_tokens")
    headW = C.pmat("lm_head") if C.has("lm_head") else (embM, embE)
    norm_f = vec_frac(*C._side("norm.weight"))
    layers = []
    for li in range(L):
        p = f"layers.{li}."
        def bias_of(name):
            return vec_frac(*C._side(p + name + ".bias")) if C.has(p + name + ".bias") else None
        layers.append(dict(
            qb=bias_of("self_attn.q_proj"), kb=bias_of("self_attn.k_proj"), vb=bias_of("self_attn.v_proj"), ob=bias_of("self_attn.o_proj"),
            gb=bias_of("mlp.gate_proj"), ub=bias_of("mlp.up_proj"), db=bias_of("mlp.down_proj"),
            ln1=vec_frac(*C._side(p + "input_layernorm.weight")),
            ln2=vec_frac(*C._side(p + "post_attention_layernorm.weight")),
            q=C.pmat(p + "self_attn.q_proj"), k=C.pmat(p + "self_attn.k_proj"),
            v=C.pmat(p + "self_attn.v_proj"), o=C.pmat(p + "self_attn.o_proj"),
            gate=C.pmat(p + "mlp.gate_proj"), up=C.pmat(p + "mlp.up_proj"),
            down=C.pmat(p + "mlp.down_proj")))
    kc = [[] for _ in range(L)]

    def rmsnorm(x, g):
        v = Dy(0, 0)
        for xi in x:
            v = v.add(xi.mul(xi))
        alpha = P.rsqrt(v.add(eps_d), W_acc)
        return [xi.mul(alpha).mul(gi) for xi, gi in zip(x, g)]

    def rotors(x, nheads, pos):
        if rope is not None:                  # §12 path (c): pinned table, rotate-half pairs, exact products
            out = list(x)
            half = DH // 2
            for hh in range(nheads):
                for i in range(half):
                    c, s_ = rope[pos][i]
                    a0, b0 = x[hh * DH + i], x[hh * DH + half + i]
                    out[hh * DH + i] = a0.mul(c).sub(b0.mul(s_))
                    out[hh * DH + half + i] = b0.mul(c).add(a0.mul(s_))
            return out
        out = []
        for hh in range(nheads):
            for c in range(DH // 4):
                base = hh * DH + 4 * c
                out.extend(P.rotor_apply(gens[hh][c], pos, x[base:base + 4]))
        return out

    logits_all = []
    for pos, tok in enumerate(tokens):
        h = [Dy(v, embE[tok]).mul(emb_m) for v in embM[tok]]
        for li in range(L):
            lay = layers[li]
            xn = rmsnorm(h, lay["ln1"])
            q_pre = gemv(lay["q"], xn, lay["qb"])
            if os.environ.get("FC_PROFILE_TRACE"):
                def hx2(x):
                    m, e = norm_dyadic(x); s_ = format(m, "x") if m >= 0 else "-" + format(-m, "x"); return f"{s_[:16]}·2^{e}"
                print(f"TRACE pos {pos} layer {li}: tok {tok} xn0 {hx2(xn[0])} qpre0 {hx2(q_pre[0])} gen00 {gens[0][0]} pow {P.unit_power(gens[0][0], pos)}", flush=True)
            q = rotors(q_pre, H, pos)
            k = rotors(gemv(lay["k"], xn, lay["kb"]), KVH, pos)
            v = gemv(lay["v"], xn, lay["vb"])
            kc[li].append((k, v))
            att = []
            for hh in range(H):
                kvi = hh // grp
                qh = q[hh * DH:(hh + 1) * DH]
                scores = []
                for t in range(pos + 1):
                    kh = kc[li][t][0][kvi * DH:(kvi + 1) * DH]
                    s = Dy(0, 0)
                    for a_, b_ in zip(qh, kh):
                        s = s.add(a_.mul(b_))
                    scores.append(s.shl(a_log2))
                w = P.softmax2(scores, W_acc)
                o = [Dy(0, 0)] * DH
                for t in range(pos + 1):
                    vh = kc[li][t][1][kvi * DH:(kvi + 1) * DH]
                    for i in range(DH):
                        o[i] = o[i].add(w[t].mul(vh[i]))
                att.extend(o)
            ao = gemv(lay["o"], att, lay["ob"])   # residual multiplier folded at export
            h = [a_.add(b_) for a_, b_ in zip(h, ao)]
            if os.environ.get("FC_PROFILE_TRACE"):
                def hx(x):
                    m, e = norm_dyadic(x); s_ = format(m, "x") if m >= 0 else "-" + format(-m, "x"); return f"{s_[:16]}·2^{e}"
                print(f"TRACE pos {pos} layer {li}: q0 {hx(q[0])} k0 {hx(k[0])} att0 {hx(att[0])} h0 {hx(h[0])}", flush=True)
            xn2 = rmsnorm(h, lay["ln2"])
            g = gemv(lay["gate"], xn2, lay["gb"])   # 1/ln2 folded
            u = gemv(lay["up"], xn2, lay["ub"])     # ln2 folded
            m = [P.silu2(gi, W_acc).mul(ui) for gi, ui in zip(g, u)]
            dn = gemv(lay["down"], m, lay["db"])
            h = [a_.add(b_) for a_, b_ in zip(h, dn)]
        xf = rmsnorm(h, norm_f)
        lg = gemv(headW, xf)
        lg = [x.shl(-l_log2) for x in lg]
        logits_all.append(lg)
        best = 0
        for i in range(1, V):
            if lg[i].cmp(lg[best]) > 0:
                best = i
        print(f"  pos {pos}: argmax {best}  (exact; logit ≈ {lg[best].approx():.9g} shown as float for eyes only)", flush=True)
    return logits_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--positions", type=int, default=6)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--compare", default=None, help="engine dump: pos\\tidx\\tmant_hex\\texp")
    args = ap.parse_args()
    C = attach_pmat(ExactContainer(args.container))
    arch = json.load(open(os.path.join(args.container, "arch.json")))
    assert "profile" in arch, "not an EXACT-PROFILE checkpoint (no arch.profile)"
    W_acc = int(arch["profile"].get("acc_width", P.W_ACC))
    tokens = list(range(args.positions))
    print(f"exact-profile forward: {arch['arch']}  positions {args.positions}  W_acc={W_acc}  "
          f"position={arch['profile']['position']}  base-2 softmax  NO FLOATING POINT, NO REQUANT", flush=True)
    lg = forward(C, arch, tokens, W_acc)
    rows = []
    for pos, l in enumerate(lg):
        for i, x in enumerate(l):
            m, e = norm_dyadic(x)
            rows.append((pos, i, format(m, "x") if m >= 0 else "-" + format(-m, "x"), e))
    if args.dump:
        with open(args.dump, "w") as f:
            for r in rows:
                f.write("\t".join(map(str, r)) + "\n")
        print(f"wrote {len(rows)} exact logits to {args.dump}", flush=True)
    if args.compare:
        eng = {}
        for ln in open(args.compare):
            p, i, m, e = ln.rstrip("\n").split("\t")
            eng[(int(p), int(i))] = (m, int(e))
        bad = 0
        for (p, i, m, e) in rows:
            if eng.get((p, i)) != (m, e):
                bad += 1
                if bad <= 5:
                    print(f"  MISMATCH pos {p} idx {i}: reference {m}·2^{e} vs engine {eng.get((p, i))}")
        print(f"G10 bit-identity: {len(rows) - bad}/{len(rows)} logits identical"
              f"{' — BIT-EXACT' if bad == 0 else ' — NOT bit-exact'}", flush=True)
        return 0 if bad == 0 else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
