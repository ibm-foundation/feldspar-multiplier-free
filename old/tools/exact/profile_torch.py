#!/usr/bin/env python3
"""The EXACT PROFILE forward (spec v4.5 §12–§15) in TORCH — the training-time
mirror. Op for op the same forward as tools/exact/profile_forward.py (the
generating reference) and runtime/lm-rs/src/profile.rs (the engine), so
that PTQ evaluation and QAT training SEE THE SERVED MODEL: folded weights,
codebook rotors or the pinned rope table, exact-SiLU form on the folded
pre-activation, base-2 softmax, the pinned Newton reciprocal / rsqrt with
their seed tables and exactly two iterations, coded tables and head, dyad
biases, exact-dyadic side tensors.

WHAT THIS IS NOT: bit-exact. It runs in float64 with straight-through
estimators through the pinned truncations (trunc_W = floor to W fractional
bits, applied in the forward, identity in the backward), so its numbers are
a float64 APPROXIMATION of the exact procedures — declared, measured against
the reference on the fixtures (relative agreement ~1e-12, see
`--check`). The exact model is the reference/engine; this is what
gradients flow through. It never claims exactness.

API:
  fwd = ProfileTorch(cfg_profile, arch, device)          # cfg from arch.json
  logits = fwd(params, side, ids)                        # [T, V] float64
    params: {"layers.0.self_attn.q_proj": W (out,in) FOLDED, ..., "embed_tokens": E, "lm_head": Wh}
    side:   {"layers.0.input_layernorm.weight": g (sqrt(D) folded), ..., "norm.weight": g,
             "rope_cs": [npos*(dh/2)*2] (path c) ; ".bias" entries optional}
  ProfileTorch.from_container(dir) -> (fwd, params, side)  # decoded exactly from an fsc container

  /usr/bin/python3 tools/exact/profile_torch.py --container DIR --check REF.tsv --positions 4
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from fspec3 import profile as P                     # noqa: E402  (tables + unit_power)
from fspec3.units import UNITS_D                    # noqa: E402

DT = torch.float64


def _decode_one(args):
    """Worker: decode ONE coded tensor from its own container file.
    Same certified fspec3 code as the serial path — parallelism adds no
    new decode semantics; determinism makes outputs bitwise identical.
    (D-great-3-adjacent speedup, 2026-09-05: serial decode of a 3.66B
    container measured ~35-55 min; embarrassingly parallel per tensor.)"""
    path, rel, name, menu = args
    from fspec3.stream import read_fs3
    from fspec3.fastenc import decode_tensor_mixed
    with open(os.path.join(path, rel), "rb") as sf:
        rows, rc, menu2, _ = read_fs3(sf.read())
    assert menu2 == menu
    return name, decode_tensor_mixed(rows, rc, menu)


class _TruncSTE(torch.autograd.Function):
    """floor to W fractional bits in the forward (the op's pinned width),
    identity in the backward."""
    @staticmethod
    def forward(ctx, x, w):
        s = 2.0 ** w
        return torch.floor(x * s) / s

    @staticmethod
    def backward(ctx, g):
        return g, None


def trunc(x, w):
    # The W-bit floor is meaningful only when the dtype can hold x*2^W with
    # fractional resolution: float64 (53-bit mantissa) yes; float32 (24-bit)
    # the floor is already identity below 2^-24; float16/bfloat16 OVERFLOW
    # x*2^48 to inf. So: float64 -> pinned floor; anything narrower -> identity
    # (the training surrogate's declared approximation; STE backward unchanged).
    if x.dtype != torch.float64:
        return x
    return _TruncSTE.apply(x, w)


def Wd_big(t):
    return t.numel() > 50_000_000


class ProfileTorch:
    def __init__(self, arch, device="cpu", dtype=None):
        # dtype: the mirror's working precision. float64 (default) = the eval
        # mirror (~1e-14 from the exact engine). float32/bfloat16 = a TRAINING
        # surrogate (David 2026-08-19: "zero reason to be doing this in fp64"):
        # same structure (folds, rope table, base-2 softmax, exact-SiLU form,
        # Newton recip/rsqrt), but the W=48-bit pinned truncation is below the
        # dtype's resolution and degenerates to identity — declared. Gradients
        # only need to point the right way; every ACCEPT is gated by the exact
        # float64/engine eval, so training precision never touches a claim.
        self.DT = dtype if dtype is not None else DT
        # per-layer recompute-in-backward for TRAINING memory (identical
        # replayed math; inert under no_grad, so scoring paths never change).
        # The QAT harness turns it on; default off.
        self.grad_ckpt = False
        prof = arch["profile"]
        self.arch = arch
        self.prof = prof
        self.dev = device
        self.D = arch["hidden_size"]; self.H = arch["num_attention_heads"]; self.KVH = arch["num_key_value_heads"]
        self.DH = arch["head_dim"]; self.L = arch["num_hidden_layers"]; self.V = arch["vocab_size"]
        self.W = int(prof.get("acc_width", P.W_ACC))
        self.eps_d = float(int(prof["eps_d_m"])) * 2.0 ** int(prof["eps_d_e"])
        self.emb_m = float(prof["embedding_multiplier"])
        self.a_scale = 2.0 ** int(prof["attention_scale_log2"])
        self.l_scale = 2.0 ** (-int(prof["logits_scale_log2"]))
        self.position = prof["position"]
        # seed tables as float64 (exact: 16-bit dyadics)
        rs, rr = P._seeds()
        f = lambda x: x.approx() if hasattr(x, "approx") else float(x)     # pinned-width Dy or Fraction
        self.rsqrt_seed = torch.tensor([f(x) for x in rs], dtype=self.DT, device=device)
        self.recip_seed = torch.tensor([f(x) for x in rr], dtype=self.DT, device=device)
        # exp2 constants c_k (40-bit dyadics, exact in float64)
        self.c = torch.tensor([f(x) for x in P._consts()], dtype=self.DT, device=device)
        # rotor generators -> unit quaternion per (head, chunk, position) built lazily
        self.gens = prof.get("rotor_generators")
        self._rot_cache = {}
        self.ideal = False    # skip the pinned-precision truncations (full-precision procedures, same STRUCTURE)
        self.exact_rope = False   # use cos/sin from rope_theta (quantized to self.rope_fr bits; None = exact) instead of the container's f_r=12 table
        self.rope_fr = None       # fractional bits when exact_rope; None = full float64
        self.theta = float(arch.get("rope_theta", 10000.0))

    # ---------------------------------------------------- pinned procedures
    def recip(self, d):
        """Pinned Newton reciprocal, elementwise on positive d (float64 mirror)."""
        # guard for narrow dtypes: a 0/denormal d gives log2=-inf -> nan index
        # -> device-side assert (seen fp32, job 1031322); float64 never hits it
        d = torch.clamp(d, min=torch.finfo(d.dtype).tiny, max=torch.finfo(d.dtype).max)
        e = torch.floor(torch.log2(d))                 # d = d' 2^e, d' in [1,2)
        dp = d / (2.0 ** e)
        if self.ideal:
            return 1.0 / d
        j = torch.clamp(torch.floor((dp - 1.0) * 256.0), 0, 255).nan_to_num(0.0).long().clamp_(0, 255)
        y = self.recip_seed[j]
        for _ in range(2):
            y = trunc(y * (2.0 - trunc(dp * y, self.W)), self.W)
        return y / (2.0 ** e)

    def rsqrt(self, v):
        """Pinned reciprocal square root, elementwise on positive v."""
        v = torch.clamp(v, min=torch.finfo(v.dtype).tiny, max=torch.finfo(v.dtype).max)   # same guard as recip
        e = torch.floor(torch.log2(v))
        k = torch.floor(e / 2.0)                       # v = v' 4^k, v' in [1,4)
        vp = v / (4.0 ** k)
        if self.ideal:
            return v ** -0.5
        j = torch.clamp(torch.floor(vp * 64.0), 64, 255).nan_to_num(64.0).long().clamp_(0, 255)
        y = self.rsqrt_seed[j]
        for _ in range(2):
            y2 = trunc(y * y, self.W)
            t = trunc(vp * y2, self.W)
            y = trunc(y * (3.0 - t), self.W) / 2.0
        return y / (2.0 ** k)

    def exp2(self, x):
        """Base-2 exponential: 2^x = exp(x·ln2) in float64, the training-time
        surrogate of the pinned constant-product (2^n exact · Π c_k at width
        W). Declared approximation; the served op is the pinned one.
        (NB: torch.exp2 is broken on this CUDA build — RuntimeError 'invalid
        argument' at launch — so use exp(x·ln2); identical true 2^x to ~1 ulp,
        and CPU/GPU agree; see the cluster-operational-gotchas.)
        Narrow dtypes: clamp the argument at the dtype's overflow bound —
        silu2's exp2(-u) overflows fp32 to inf for u < -128 (-> recip(inf)
        -> nan, probe 1031455); the clamp gives the CORRECT limit (silu(-big)
        = 0, softmax weight -> saturation). float64 bound 1022 is never hit."""
        B = 1022.0 if x.dtype == torch.float64 else 126.0
        return torch.exp(x.clamp(min=-B, max=B) * math.log(2.0))

    def softmax2(self, s, mask=None):
        # s: [..., T]; masked entries -> -inf
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        m = s.max(dim=-1, keepdim=True).values
        num = self.exp2(s - m)
        z = num.sum(dim=-1, keepdim=True)
        return num * self.recip(z)

    def silu2(self, u):
        return u * self.recip(1.0 + self.exp2(-u))

    # ------------------------------------------------------------ position
    def _rotor_units(self, pos, nheads):
        key = (pos, nheads)
        if key not in self._rot_cache:
            nch = self.DH // 4
            u = torch.zeros((nheads, nch, 4), dtype=self.DT, device=self.dev)
            for hh in range(nheads):
                for c in range(nch):
                    idx = P.unit_power(self.gens[hh][c], pos)
                    u[hh, c] = torch.tensor([x / 2.0 for x in UNITS_D[idx]], dtype=self.DT)
            self._rot_cache[key] = u
        return self._rot_cache[key]

    @staticmethod
    def _qmul_left(u, x):
        """LEFT-multiply chunk quaternions x[..., 4] by unit u[..., 4] (broadcast)."""
        a0, a1, a2, a3 = u.unbind(-1)
        b0, b1, b2, b3 = x.unbind(-1)
        return torch.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0], dim=-1)

    def position_op(self, x, nheads, pos, side):
        """x: [T, nheads*DH] for positions 0..T-1 (pos gives the offset)."""
        T = x.shape[0]
        if self.position == "rope":
            half = self.DH // 2
            if self.exact_rope:
                p_ = torch.arange(pos, pos + T, dtype=self.DT, device=self.dev)[:, None]
                i_ = torch.arange(half, dtype=self.DT, device=self.dev)[None, :]
                ang = p_ * (self.theta ** (-2.0 * i_ / self.DH))               # [T, half]
                c = torch.cos(ang); s_ = torch.sin(ang)
                if self.rope_fr is not None:                                    # quantize to f_r fractional bits (round)
                    q = 2.0 ** self.rope_fr
                    c = torch.round(c * q) / q; s_ = torch.round(s_ * q) / q
                c = c[:, None, :]; s_ = s_[:, None, :]
            else:
                tab = side["rope_cs"].to(self.DT).reshape(-1, half, 2)
                assert pos + T <= tab.shape[0], f"rope table covers {tab.shape[0]} positions, need {pos + T}"
                cs = tab[pos:pos + T]
                c = cs[:, None, :, 0]; s_ = cs[:, None, :, 1]
            xh = x.reshape(T, nheads, self.DH)
            a, b = xh[..., :half], xh[..., half:]
            return torch.cat([a * c - b * s_, b * c + a * s_], dim=-1).reshape(T, -1)
        out = []
        for t in range(T):
            u = self._rotor_units(pos + t, nheads)                            # [nheads, nch, 4]
            xc = x[t].reshape(nheads, self.DH // 4, 4)
            out.append(self._qmul_left(u, xc).reshape(-1))
        return torch.stack(out)

    # ------------------------------------------------------------- forward
    def rmsnorm(self, x, g):
        v = (x * x).sum(dim=-1, keepdim=True)
        return x * self.rsqrt(v + self.eps_d) * g

    def __call__(self, params, side, ids, return_hidden=False, row_scale=None):
        """ids: LongTensor [T]. Returns logits [T, V] (float64).
        row_scale: optional {tensor name: (R,) multiplier} applied per OUTPUT row
        of that tensor — identical to scaling its weight rows (the per-row 2^e of
        the codec) but O(R) memory, so row-exponent settling never materializes a
        second model copy. Applied before the bias (bias is in the output frame)."""
        T = ids.shape[0]
        hidden = []
        rs = row_scale or {}
        E = params["embed_tokens"]
        h = E[ids].to(self.DT) * self.emb_m
        if "embed_tokens" in rs:
            h = h * rs["embed_tokens"].to(self.DT)[ids][:, None]
        grp = self.H // self.KVH
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=self.dev))
        def layer_body(li, h):
            p = f"layers.{li}."
            def lin(name, x):
                ind = side.get(p + name + ".indiag")        # optional per-INPUT-channel dyad
                if ind is not None:                          # (juice probe 2026-08-19; engine support owed)
                    x = x * ind.to(self.DT)[None, :]
                y = x @ params[p + name].to(self.DT).T
                r = rs.get(p + name)
                if r is not None:
                    y = y * r.to(self.DT)[None, :]
                b = side.get(p + name + ".bias")
                return y if b is None else y + b.to(self.DT)
            xn = self.rmsnorm(h, side[p + "input_layernorm.weight"].to(self.DT))
            q = self.position_op(lin("self_attn.q_proj", xn), self.H, 0, side)
            k = self.position_op(lin("self_attn.k_proj", xn), self.KVH, 0, side)
            v = lin("self_attn.v_proj", xn)
            qh = q.reshape(T, self.H, self.DH).transpose(0, 1)                    # [H, T, DH]
            kh = k.reshape(T, self.KVH, self.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
            vh = v.reshape(T, self.KVH, self.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
            s = (qh @ kh.transpose(-1, -2)) * self.a_scale                    # [H, T, T]
            w = self.softmax2(s, causal[None])
            o = (w @ vh).transpose(0, 1).reshape(T, -1)
            h = h + lin("self_attn.o_proj", o)
            xn2 = self.rmsnorm(h, side[p + "post_attention_layernorm.weight"].to(self.DT))
            g = lin("mlp.gate_proj", xn2)
            u = lin("mlp.up_proj", xn2)
            return h + lin("mlp.down_proj", self.silu2(g) * u)
        for li in range(self.L):
            if self.grad_ckpt and torch.is_grad_enabled():
                # per-layer recompute-in-backward: the replayed forward runs
                # the identical kernels in the identical order, so grads and
                # values match the unckpointed graph bit-for-bit; resident
                # graph drops from all-layers to one layer's
                h = torch.utils.checkpoint.checkpoint(
                    layer_body, li, h, use_reentrant=False)
            else:
                h = layer_body(li, h)
            if return_hidden:
                hidden.append(h.detach().clone())
        xf = self.rmsnorm(h, side["norm.weight"].to(self.DT))
        Wh = params.get("lm_head", params["embed_tokens"])
        lg = (xf @ Wh.to(self.DT).T) * self.l_scale
        hb = side.get("lm_head.bias")                        # optional per-vocab dyad prior
        if hb is not None:                                   # (juice probe 2026-08-19; engine support owed)
            lg = lg + hb.to(self.DT)[None, :]
        hk = "lm_head" if "lm_head" in params else "embed_tokens"
        if hk in rs:
            lg = lg * rs[hk].to(self.DT)[None, :]
        if return_hidden:
            return lg, hidden
        return lg

    def nll(self, params, side, ids, row_scale=None):
        """mean nll in NATS over next-token predictions of the sequence (the
        eval protocol's number; the profile's own metric is bits — divide by ln 2)."""
        lg = self(params, side, ids[:-1], row_scale=row_scale)
        lp = torch.log_softmax(lg, dim=-1)
        return -lp[torch.arange(len(ids) - 1), ids[1:]].mean()

    # ------------------------------------------------------- from container
    @staticmethod
    def from_container(path, device="cpu", drop_map=None, centroid=False):
        """Decode an EXACT-PROFILE fsc container exactly into float64 tensors.

        drop_map / centroid (D-great-5, 2026-09-06): truncation-served
        operating points. drop_map is {role_suffix: m} — every coded
        tensor whose name ends with role_suffix is served with its m
        finest tail digits dropped (elastic demotion), longest suffix
        winning; centroid adds the bias correction. None/empty = exact
        decode (today's behavior)."""
        from fspec3.container import iter_coded, read_side
        from fspec3.fastenc import decode_tensor_mixed
        import time as _t
        drop_map = drop_map or {}
        def _drop_for(name):
            best, m = "", 0
            for role, mm in drop_map.items():
                if name.endswith(role) and len(role) >= len(best):
                    best, m = role, mm
            return m
        t0 = _t.time()
        c = read_side(path)                                     # dyad/i32/attn only — cheap
        print(f"[from_container] side tensors read ({len(c.dyad)} dyad, {len(c.i32)} i32) in {_t.time()-t0:.0f}s; streaming coded tensors…", flush=True)
        arch = json.load(open(os.path.join(path, "arch.json")))
        params, side = {}, {}
        n_par = 0
        # STREAM one tensor at a time: rows are freed after each decode, so peak
        # memory is one tensor's rows, not the whole model's (3B: ~150 GB otherwise)
        # PT_DECODE_WORKERS: "auto" (default) = min(8, cpus) parallel
        # worker processes running the SAME certified decoder per tensor
        # (bitwise identical by determinism); "0"/"1" = the original
        # serial path. PT_DECODE_VERIFY=n (default 2): n randomly chosen
        # tensors are re-decoded serially in-process and compared
        # BITWISE against the worker output — any mismatch aborts loudly
        # (never a silent fallback).
        wenv = os.environ.get("PT_DECODE_WORKERS", "auto")
        nw = (min(8, os.cpu_count() or 1) if wenv == "auto" else int(wenv))
        # UNTESTED COMBINATION (Sleepy's review of merge 99ee748, 2026-09-12):
        # drop_map + magtree together (truncated directions x tree magnitudes)
        # has no active path today — no caller passes drop_map to a magtree
        # container. The first elastic-serving-of-a-tree-container attempt
        # owns validating it; the serial loop below would run both, unvalidated.
        if drop_map or getattr(c, "magtree", None):
            # per-tensor drop (D-great-5 truncation-serving) and the
            # magtree magnitude decode (spec v4.11 §7) both live ONLY on
            # the serial path — the parallel _decode_one worker applies
            # neither, so a container needing either must decode serially
            # (parallel would silently miss the tree magnitudes / the drop).
            nw = 1
        if nw > 1:
            import multiprocessing as _mp
            with open(os.path.join(path, "manifest.tsv")) as f:
                entries = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
            coded = [(p[1], p[2], int(p[3]) * int(p[4]), int(p[6]))
                     for p in entries[1:] if p[0] == "coded"]
            coded.sort(key=lambda e: -e[2])          # big first: load balance
            work = [(path, rel, name, menu) for name, rel, _, menu in coded]
            print(f"[from_container] parallel decode: {len(work)} tensors, "
                  f"{nw} workers", flush=True)
            with _mp.get_context("fork").Pool(nw) as pool:
                for i, (name, Wd) in enumerate(
                        pool.imap_unordered(_decode_one, work), 1):
                    if f"{name}.perm" in c.i32:
                        perm = c.i32[f"{name}.perm"].astype(np.int64)
                        Wu = np.empty_like(Wd); Wu[:, perm] = Wd; Wd = Wu
                    params[name] = torch.tensor(Wd, dtype=DT, device=device)
                    n_par += Wd.size
                    del Wd
                    if i % 40 == 0:
                        print(f"[from_container] {i}/{len(work)}  cum "
                              f"{n_par/1e9:.2f}B params  {_t.time()-t0:.0f}s",
                              flush=True)
            nver = int(os.environ.get("PT_DECODE_VERIFY", "2"))
            if nver > 0:
                import random as _rnd
                for name, rel, _, menu in _rnd.Random(0).sample(
                        coded, min(nver, len(coded))):
                    _, Wref = _decode_one((path, rel, name, menu))
                    if f"{name}.perm" in c.i32:
                        perm = c.i32[f"{name}.perm"].astype(np.int64)
                        Wu = np.empty_like(Wref); Wu[:, perm] = Wref; Wref = Wu
                    got = params[name].cpu().numpy()
                    if not (got.shape == Wref.shape and
                            np.array_equal(got, Wref)):
                        raise RuntimeError(
                            f"parallel decode verify FAILED on {name} — "
                            f"refusing to serve numbers from it")
                print(f"[from_container] verify: {min(nver, len(coded))} "
                      f"tensors re-decoded serially, bitwise equal", flush=True)
        else:
            for i, (name, rows, rc, menu) in enumerate(iter_coded(path), 1):
                m = _drop_for(name)
                Wd = decode_tensor_mixed(rows, rc, menu, drop=m,
                                         centroid=centroid)       # float64, coded column order
                if m and i <= 3:
                    print(f"[from_container] truncation-serve {name} drop={m}"
                          f" centroid={centroid}", flush=True)
                del rows
                # mag_field=tree variant (spec v4.11 §7): the stream carries the
                # DIRECTION lattice points; multiply in the tree magnitudes +
                # root scale in the CODED frame, before the un-permute.
                if getattr(c, "magtree", None) and name in c.magtree:
                    R_, C_ = Wd.shape
                    m_ = C_ // 4
                    mult = np.ones((R_, m_))
                    b_ = 1
                    for idxL, Pv in c.magtree[name]:
                        k_ = Pv.shape[1]
                        nb_ = m_ // b_
                        mult = mult * np.repeat(Pv[idxL].reshape(R_, nb_), b_, axis=1)
                        b_ *= k_
                    Wd = (Wd.reshape(R_, m_, 4) * mult[..., None]).reshape(R_, C_)
                    ts = c.dyad.get(f"{name}.tree_scale")
                    if ts is not None:
                        from fspec3.container import dyad_to_f32
                        Wd = Wd * dyad_to_f32(ts).astype(np.float64)[:, None]
                if f"{name}.perm" in c.i32:
                    perm = c.i32[f"{name}.perm"].astype(np.int64)
                    Wu = np.empty_like(Wd); Wu[:, perm] = Wd; Wd = Wu
                params[name] = torch.tensor(Wd, dtype=DT, device=device)
                n_par += Wd.size
                del Wd
                if i % 20 == 0:
                    print(f"[from_container] {i} {name} {tuple(params[name].shape)} {rc}  cum {n_par/1e9:.2f}B params  {_t.time()-t0:.0f}s", flush=True)
        print(f"[from_container] done: {len(params)} coded tensors, {n_par/1e9:.2f}B params, {_t.time()-t0:.0f}s", flush=True)
        for k, v in c.side().items():
            if k.endswith((".perm", ".gauge", ".diag_e", ".had4")):
                continue
            side[k] = torch.tensor(np.asarray(v, dtype=np.float64), dtype=DT, device=device)
        return ProfileTorch(arch, device), params, side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--positions", type=int, default=4)
    ap.add_argument("--check", default=None, help="reference dump (profile_forward.py --dump) to compare against")
    args = ap.parse_args()
    fwd, params, side = ProfileTorch.from_container(args.container)
    ids = torch.arange(args.positions)
    with torch.no_grad():
        lg = fwd(params, side, ids)
    print(f"profile-torch forward: {fwd.arch['arch']} positions {args.positions} position={fwd.position} "
          f"[float64 mirror of the exact profile; STE truncations; NOT bit-exact by construction]")
    for pp in range(args.positions):
        print(f"  pos {pp}: argmax {int(lg[pp].argmax())}  logit {float(lg[pp].max()):.9g}")
    if args.check:
        ref = {}
        for ln in open(args.check):
            p_, i, m, e = ln.rstrip("\n").split("\t")
            mm = int(m, 16); ee = int(e)
            # exact dyadic with a huge mantissa -> float64: scale the integer down first
            bl = abs(mm).bit_length()
            sh = max(0, bl - 60)
            ref[(int(p_), int(i))] = math.ldexp(float(mm >> sh) if mm >= 0 else -float((-mm) >> sh), ee + sh)
        maxrel = 0.0; argmax_ok = 0
        for pp in range(args.positions):
            r = np.array([ref[(pp, i)] for i in range(fwd.V)])
            t = lg[pp].numpy()
            maxrel = max(maxrel, float(np.max(np.abs(t - r)) / max(1e-30, np.max(np.abs(r)))))
            argmax_ok += int(np.argmax(r) == np.argmax(t))
        print(f"vs exact reference: max relative |Δ| {maxrel:.3e}; argmax agreement {argmax_ok}/{args.positions}  "
              f"[measured; float64 mirror, expected ~1e-12]")
        return 0 if maxrel < 1e-9 and argmax_ok == args.positions else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
