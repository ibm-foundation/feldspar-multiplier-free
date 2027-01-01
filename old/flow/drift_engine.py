"""drift_engine.py — sigma-delta drift proposal engine, drop-in for r0_radical.py (R1).

Port of the feldspar-flow v2 engine (gap 0.120-0.124 on C0-micro, beat the STE-masters
ceiling), generalized over the code space so it serves both harnesses:

  IntGrid(bmax)  — R0's per-weight signed integer lattice, bit-depth anneal
                   (prefix anneal = LSB truncation: level l => codes multiples of 2^l).
  Lattice48()    — feldspar-flow's 4D chunk codebook (193 codes), level anneal L0/L1/L2
                   (requires codec.py alongside).

Per pass (replaces R0 v0's rho-subset sign-flip best-of-4 block):
  1. caller backwards at the dequant point (grads used ONLY for proposals + heal)
  2. eng.update_drift(name, grad, level)   # D += -kappa*pitch*ghat, |D| <= 2*pitch
  3. moves = eng.propose(level)            # virtual-target boundary crossings
  4. undo  = metropolis_commit(eng, moves, eval_fn, E0, beta, gen)
  5. eng.consume(undo)                     # D -= realized dw (sigma-delta feedback)
  6. caller heals continuous set from the same backward

No fp masters: D stores desired *displacement*, bounded by 2 pitches.
"""
import math, os, torch

# Fractional-depth audit hook (docs/fractional-depth-audit-spec-v0_1.pdf,
# tools/qat/fractional_depth_audit.py): FLOW_LOG_INCREMENTS=<path.npz>
# records, per update_drift call, the increment the engine ACTUALLY
# integrates — kappa * pitch * g/rms per chunk (L2 norm over the chunk's
# vec coordinates) — and the pitch. Written at interpreter exit as
# delta [passes, chunks] + pitch [chunks] + hooked (string). One tensor
# registered = one column block; passes are assumed to call update_drift
# once per registered tensor in a fixed order.
_INC_PATH = os.environ.get("FLOW_LOG_INCREMENTS", "")
_INC = {"passes": [], "cur": {}, "pitch": {}, "order": []}


def _inc_record(name, inc, vec, pitch):
    if not _INC_PATH:
        return
    a = inc.reshape(-1, vec).norm(dim=1) if vec > 1 else inc.reshape(-1).abs()
    if name in _INC["cur"]:                  # next pass began
        _INC["passes"].append(dict(_INC["cur"]))
        _INC["cur"] = {}
    if name not in _INC["order"]:
        _INC["order"].append(name)
    _INC["cur"][name] = a.detach().float().cpu().numpy()
    # pitch: a scalar, or a per-row tensor [rows] (chunks are row-major,
    # so each row's pitch repeats a.numel()//rows times)
    if torch.is_tensor(pitch) and pitch.numel() > 1:
        rep = a.numel() // pitch.numel()
        _INC["pitch"][name] = pitch.detach().float().reshape(-1, 1).expand(-1, rep).reshape(-1).cpu().numpy()
    else:
        _INC["pitch"][name] = float(pitch)


def _inc_flush():
    if not _INC_PATH or not _INC["order"]:
        return
    import numpy as np
    if _INC["cur"]:
        _INC["passes"].append(dict(_INC["cur"]))
    names = _INC["order"]
    full = [p for p in _INC["passes"] if all(n in p for n in names)]
    delta = np.stack([np.concatenate([p[n] for n in names]) for p in full])
    pitch = np.concatenate([np.asarray(_INC["pitch"][n]).reshape(-1) if np.ndim(_INC["pitch"][n]) else np.full(full[-1][n].shape, _INC["pitch"][n]) for n in names])
    np.savez_compressed(_INC_PATH, delta=delta, pitch=pitch,
                        hooked=np.array("flow drift_engine.update_drift: kappa*pitch*g/rms per chunk (L2 norm), the increment the sigma-delta accumulator integrates; pitch = space.pitch at the last level"),
                        tensors=np.array(names), chunks_per_tensor=np.array([full[-1][n].size for n in names]))
    print(f"[drift_engine] increments logged -> {_INC_PATH}: {delta.shape[0]} passes x {delta.shape[1]} chunks", flush=True)


if _INC_PATH:
    import atexit
    atexit.register(_inc_flush)


class IntGrid:
    """w = s*q, q signed b-bit. Coarse level l: q restricted to multiples of 2^l."""
    vec = 1

    def __init__(self, bmax=4):
        self.bmax = bmax

    def _bounds(self, level):
        b = self.bmax
        return -(2 ** (b - 1)), 2 ** (b - 1) - 1

    def dequant(self, codes, scale):
        return codes.float() * scale

    def pitch(self, scale, level):
        s = float(scale.mean()) if torch.is_tensor(scale) else float(scale)
        return s * (2 ** level)

    def truncate(self, codes, level):
        if level == 0: return codes.clone()
        step = 2 ** level
        lo, hi = self._bounds(level)
        lo2, hi2 = math.ceil(lo / step), math.floor(hi / step)
        return (torch.round(codes.float() / step).clamp(lo2, hi2) * step).long()

    def nearest(self, t, scale, level):
        step = 2 ** level
        lo, hi = self._bounds(level)
        lo2, hi2 = math.ceil(lo / step), math.floor(hi / step)
        return (torch.round(t / (scale * step)).clamp(lo2, hi2) * step).long()

    def gain(self, w, w_new, t):          # per-weight squared distance improvement
        return (w_new - t) ** 2 - (w - t) ** 2

    def clamp_D(self, D, cap):
        return D.clamp_(-cap, cap)

    def realized_dw(self, old_c, new_c, scale_elem):
        return (new_c - old_c) * scale_elem


class TernaryPlanes:
    """Ternary tensor-class profile (reference/v3/fspec3/ternary.py; design
    note docs/feldspar-ternary-profile-design-v0_1.md), the sibling of
    IntGrid the proposal names (sec 4, "one new CodeSpace (TernaryPlanes)").

    A weight is a depth-d signed-digit string over base 2, w = s * sum_k
    t_k 2^(1-k), t_k in {-1,0,+1}, serialized in non-adjacent form (NAF).
    Engine state here is the VALUE, as an integer code in units of the
    finest plane:  w = s * code * 2^(1-d),  code in the NAF-representable
    set at depth d, which is every integer with |code| <= M_d,
    M_d = floor((2^(d+1) - 1) / 3)  (M_1 = 1, M_2 = 2, M_3 = 5, M_4 = 10).
    Canonical NAF strings are a function of the value (to_naf), so the
    state carries no redundant digits and canonicalization is only a
    serialization step — the bounded LSB-first carry of proposal risk 3
    never runs off the top because `nearest` clamps to M_{d-level}.

    Level l = the l finest planes dropped (the truncation-ladder anneal):
    codes restricted to multiples of 2^l with |code| <= M_{d-l} 2^l — the
    same LSB-truncation shape as IntGrid with the NAF bound in place of the
    two's-complement one. Move menu = nearest NAF value to the virtual
    target (per-plane trit edits are the pieces of that move; the engine's
    proposal is the value). Pitch at level l = s 2^(1-d) 2^l."""
    vec = 1

    def __init__(self, depth=2):
        assert 1 <= depth <= 6
        self.depth = depth
        self.unit = 2.0 ** (1 - depth)             # value of one code unit

    @staticmethod
    def naf_bound(depth):
        return ((1 << (depth + 1)) - 1) // 3

    def _bounds(self, level):
        d = self.depth - level
        assert d >= 1, "level drops every plane"
        M = self.naf_bound(d) << level
        return -M, M

    def dequant(self, codes, scale):
        return codes.float() * (scale * self.unit)

    def pitch(self, scale, level):
        s = float(scale.mean()) if torch.is_tensor(scale) else float(scale)
        return s * self.unit * (2 ** level)

    def truncate(self, codes, level):
        if level == 0: return codes.clone()
        step = 2 ** level
        lo, hi = self._bounds(level)
        lo2, hi2 = math.ceil(lo / step), math.floor(hi / step)
        return (torch.round(codes.float() / step).clamp(lo2, hi2) * step).long()

    def nearest(self, t, scale, level):
        step = 2 ** level
        lo, hi = self._bounds(level)
        lo2, hi2 = math.ceil(lo / step), math.floor(hi / step)
        return (torch.round(t / (scale * self.unit * step)).clamp(lo2, hi2) * step).long()

    def gain(self, w, w_new, t):
        return (w_new - t) ** 2 - (w - t) ** 2

    def clamp_D(self, D, cap):
        return D.clamp_(-cap, cap)

    def realized_dw(self, old_c, new_c, scale_elem):
        return (new_c - old_c) * scale_elem * self.unit

    # ---- serialization seam (canonical NAF; fspec3.ternary is the reference)
    def to_naf(self, code):
        """Integer code -> depth-d NAF trit tuple (MSB first). Raises if the
        value is not representable at this depth (never rounds)."""
        n = int(code); out = []
        m = n
        while m != 0:
            if m & 1:
                z = 2 - (m & 3); m -= z
            else:
                z = 0
            out.append(z); m >>= 1
        if len(out) > self.depth:
            raise ValueError(f"code {n} needs {len(out)} planes, depth {self.depth}")
        out += [0] * (self.depth - len(out))
        return tuple(reversed(out))

    def init_scale_exp(self, W, search=range(-4, 2)):
        """Per-row pow2 exponent minimizing SSE of nearest-NAF quantization
        (the reference encoder's rule, encode_rows), no operating constant."""
        rms = W.pow(2).mean(1).sqrt().clamp_min(1e-8)
        e0 = torch.round(torch.log2(rms))
        best_e, best_c = None, None
        for de_ in search:
            e = e0 + de_
            s = (2.0 ** e)[:, None]
            q = self.nearest(W, s, 0)
            cost = (self.dequant(q, s) - W).pow(2).sum(1)
            if best_c is None:
                best_e, best_c = e.clone(), cost
            else:
                better = cost < best_c
                best_e = torch.where(better, e, best_e); best_c = torch.minimum(cost, best_c)
        return best_e.long()


class Lattice48:
    """4D chunk codebook from codec.py. codes [..., cpr]; D and targets [..., cpr, 4]."""
    vec = 4

    def __init__(self):
        import codec
        self.codec = codec

    def dequant(self, codes, scale):      # scale broadcastable over chunk dims
        return self.codec.CB[codes] * scale

    def pitch(self, scale, level):
        s = float(scale.mean()) if torch.is_tensor(scale) else float(scale)
        return s

    def truncate(self, codes, level):
        return self.codec.truncate(codes, level)

    def nearest(self, t, scale, level):
        return self.codec.assign((t / scale).reshape(-1, 4), level).reshape(t.shape[:-1])

    def gain(self, w, w_new, t):          # per-chunk
        return (w_new - t).pow(2).sum(-1) - (w - t).pow(2).sum(-1)

    def clamp_D(self, D, cap):
        n = D.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return D.mul_(torch.clamp(cap / n, max=1.0))

    def realized_dw(self, old_c, new_c, scale_elem):
        return (self.codec.CB[new_c] - self.codec.CB[old_c]) * scale_elem


class DriftEngine:
    def __init__(self, space, kappa=0.125, clamp_mult=2.0, move_frac=0.05):
        self.space, self.kappa, self.clamp_mult, self.move_frac = space, kappa, clamp_mult, move_frac
        self.state = {}

    def register(self, name, codes, scale=None, scale_exp=None):
        """codes: live long tensor (commits mutate it in place).
        Either scale (scalar/tensor broadcastable to dequant, fixed) or scale_exp
        (long per-row pow2 exponents, searchable via exp+/-1 row moves)."""
        st = {"codes": codes, "scale_exp": scale_exp}
        st["scale"] = self._scale(st) if scale_exp is not None else scale
        st["D"] = torch.zeros_like(self.space.dequant(codes, st["scale"]))
        self.state[name] = st

    def _scale(self, st):
        e = st["scale_exp"].float()
        return (2.0 ** e).reshape(-1, *([1] * (st["codes"].dim() - 1 + (self.space.vec > 1))))

    def update_drift(self, name, grad, level=0):
        st = self.state[name]
        g = grad.reshape(st["D"].shape)
        rms = g.pow(2).mean().sqrt().clamp_min(1e-12)
        p = self.space.pitch(st["scale"], level)
        inc = self.kappa * p * (g / rms)
        _inc_record(name, inc, self.space.vec, p)
        st["D"] -= inc
        self.space.clamp_D(st["D"], self.clamp_mult * p)

    def propose(self, level=0):
        """Virtual-target boundary crossings, capped at move_frac by gain."""
        moves = []
        for name, st in self.state.items():
            w = self.space.dequant(st["codes"], st["scale"])
            t = w + st["D"]
            cand = self.space.nearest(t, st["scale"], level)
            cur = st["codes"]
            changed = cand != cur
            if not changed.any():
                continue
            w_new = self.space.dequant(cand, st["scale"])
            gain = self.space.gain(w, w_new, t).masked_fill(~changed, float("inf"))
            flat, cflat = gain.flatten(), cand.flatten()
            k = max(1, int(self.move_frac * flat.numel()))
            top = torch.topk(-flat, min(k, flat.numel()))
            sel = top.indices[torch.isfinite(top.values) & (top.values > 0)]
            moves += [("code", name, i, int(cflat[i]), float(flat[i])) for i in sel.tolist()]
        return moves

    def propose_scales(self, level=0):
        """Row scale exp +/-1 moves scored by row-sum distance-to-target improvement."""
        moves = []
        for name, st in self.state.items():
            if st["scale_exp"] is None:
                continue
            w = self.space.dequant(st["codes"], st["scale"])
            t = w + st["D"]
            d2c = self.space.gain(w, w, t)  # zeros; need |w-t|^2 per elem:
            base = (w - t).pow(2).sum(-1) if self.space.vec > 1 else (w - t).pow(2)
            for delta in (+1, -1):
                r = 2.0 ** delta
                wr = w * r
                d2 = (wr - t).pow(2).sum(-1) if self.space.vec > 1 else (wr - t).pow(2)
                rowgain = (d2 - base).reshape(st["scale_exp"].numel(), -1).sum(1)
                for ridx in torch.nonzero(rowgain < 0).squeeze(1).tolist():
                    moves.append(("scale", name, ridx, delta, float(rowgain[ridx])))
        return moves

    def apply(self, moves):
        undo = []
        for m in moves:
            if m[0] == "code":
                _, name, i, c, _ = m
                fc = self.state[name]["codes"].flatten()
                undo.append(("code", name, i, int(fc[i])))
                fc[i] = c
            else:
                _, name, ridx, delta, _ = m
                st = self.state[name]
                undo.append(("scale", name, ridx, -delta))
                st["scale_exp"][ridx] += delta
                st["scale"] = self._scale(st)
        return undo

    def revert(self, undo):
        for m in reversed(undo):
            if m[0] == "code":
                _, name, i, c = m
                self.state[name]["codes"].flatten()[i] = c
            else:
                _, name, ridx, delta = m
                st = self.state[name]
                st["scale_exp"][ridx] += delta
                st["scale"] = self._scale(st)

    def _scale_elem(self, st, i):
        s = st["scale"]
        if not torch.is_tensor(s) or s.numel() == 1:
            return s if not torch.is_tensor(s) else float(s)
        # per-row scale broadcast over trailing chunk/weight dims
        codes = st["codes"]
        row = i // (codes.numel() // s.numel())
        return float(s.flatten()[row])

    def consume(self, committed_undo):
        for m in committed_undo:
            if m[0] == "code":
                _, name, i, old_c = m
                st = self.state[name]
                new_c = int(st["codes"].flatten()[i])
                dw = self.space.realized_dw(old_c, new_c, self._scale_elem(st, i))
                if self.space.vec == 1:
                    st["D"].flatten()[i] -= dw
                else:
                    st["D"].reshape(-1, self.space.vec)[i] -= dw
            else:
                _, name, ridx, neg_delta = m
                st = self.state[name]
                r = 2.0 ** (-neg_delta)          # committed delta
                s_new = float(st["scale"].flatten()[ridx]) if torch.is_tensor(st["scale"]) else st["scale"]
                s_old = s_new / r
                row_codes = st["codes"].reshape(st["scale_exp"].numel(), -1)[ridx]
                w_old = self.space.dequant(row_codes, s_old)
                w_new = self.space.dequant(row_codes, s_new)
                Drow = st["D"].reshape(st["scale_exp"].numel(), -1, self.space.vec) if self.space.vec > 1                     else st["D"].reshape(st["scale_exp"].numel(), -1)
                Drow[ridx] -= (w_new - w_old).reshape(Drow[ridx].shape)


def metropolis_commit(engine, moves, eval_fn, E0, beta, gen, retries=1):
    """Exact-eval Metropolis with halving retry. eval_fn() evaluates the batch loss at
    the CURRENT codes (caller rebuilds dequant weights inside). Returns committed
    undo-list ([] if nothing stuck); caller then engine.consume(result)."""
    trial = moves
    for _ in range(retries + 1):
        if not trial:
            return []
        undo = engine.apply(trial)
        dE = eval_fn() - E0
        if dE <= 0 or torch.rand(1, generator=gen).item() < math.exp(-beta * dE):
            return undo
        engine.revert(undo)
        trial = trial[: max(1, len(trial) // 2)]
    return []
