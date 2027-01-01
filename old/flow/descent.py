"""Masterless in-codebook discrete descent, v2: sigma-delta drift proposals.
Bug fixed from v1: fixed trust-region eta made the quad term dominate ~80x at lattice
pitch, so zero moves were ever proposed. v2 integrates gradient signal across passes:
per-chunk desired-displacement accumulator D (pitch-fraction kappa per pass, RMS-normed
grads), virtual target t = w + D, candidates scored by distance-to-target; commit
consumes realized displacement from D (sigma-delta error feedback pointed at training).
Exact-eval Metropolis commit unchanged; heal post-commit from same backward.
"""
import torch, torch.nn.functional as F, math, codec, os
_INC_HOOK = None
if os.environ.get("FLOW_LOG_INCREMENTS"):
    from drift_engine import _inc_record as _INC_HOOK   # registers the atexit flush
from model import TiedMoE

# ---------- data ----------
def load_data(path="data.txt", seq=64):
    text = open(path).read()
    chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(ids))
    return ids[:n], ids[n:], len(chars)

def get_batch(ids, bs, seq, gen):
    ix = torch.randint(0, len(ids) - seq - 1, (bs,), generator=gen)
    x = torch.stack([ids[i:i + seq] for i in ix])
    y = torch.stack([ids[i + 1:i + seq + 1] for i in ix])
    return x, y

def make_val_batches(val_ids, bs, seq, n_batches=8):
    g = torch.Generator().manual_seed(1234)
    return [get_batch(val_ids, bs, seq, g) for _ in range(n_batches)]

@torch.no_grad()
def evaluate(model, val_batches):
    model.rebuild(requires_grad=False)
    return sum(model(x, y).item() for x, y in val_batches) / len(val_batches)

# ---------- control ----------
def train_control(cfg, train_ids, val_batches, vocab, seed=0):
    torch.manual_seed(seed)
    model = TiedMoE(vocab, **cfg["arch"], quant=False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    log = []
    for t in range(cfg["steps"]):
        x, y = get_batch(train_ids, cfg["bs"], cfg["seq"], g)
        loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if (t + 1) % cfg["eval_every"] == 0:
            log.append({"pass": t + 1, "val": evaluate(model, val_batches)})
    return model, log

# ---------- drift proposal engine ----------
def drift_update(q, D, kappa):
    """D += -kappa * s_row * ghat, |D| clamped to 2*pitch (pitch ~ s)."""
    g = q.W.grad.reshape(q.out_f, q.cpr, 4)
    rms = g.pow(2).mean().sqrt().clamp_min(1e-12)
    s = q.scales().squeeze(1)
    inc = kappa * s[:, None, None] * (g / rms)
    if _INC_HOOK:                       # fractional-depth audit logging (see drift_engine.py)
        _INC_HOOK(f"q{id(q)}", inc, 4, s)   # pitch = per-row scale (row-major chunks)
    D -= inc
    cap = (2.0 * s)[:, None, None]
    n = D.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    D.mul_(torch.clamp(cap / n, max=1.0))
    return D

def chunk_gains(q, D, level):
    """dist2 to virtual target for every candidate code; gain = dist2_j - dist2_cur."""
    s = q.scales().squeeze(1)
    w = codec.CB[q.codes] * s[:, None, None]          # [out,cpr,4] current chunk vectors
    t = w + D
    tv = torch.einsum("ocd,jd->ocj", t, codec.CB)     # t . v_j
    d2 = (s[:, None, None] ** 2) * codec.CB.pow(2).sum(1)[None, None, :] - 2 * s[:, None, None] * tv
    d2 = d2.masked_fill(~codec.LEVEL_MASKS[level][None, None, :], float("inf"))
    d2c = d2.gather(2, q.codes[..., None]).squeeze(2)
    return d2 - d2c[..., None], t

def sample_candidates(gain, beta_p):
    flat = gain.reshape(-1, gain.shape[-1])
    sc = flat[torch.isfinite(flat)].abs().median().clamp_min(1e-12)
    probs = F.softmax(-beta_p * flat / sc, dim=-1)
    cand = torch.multinomial(probs, 1).squeeze(1)
    gv = flat.gather(1, cand[:, None]).squeeze(1)
    return cand.reshape(gain.shape[:2]), gv.reshape(gain.shape[:2])

def scale_row_gains(q, t, level, joint):
    """Scale exp +/-1 moves scored on distance to target. joint=True re-picks codes (P1-row)."""
    out = []
    s = q.scales().squeeze(1)
    Nj = codec.CB.pow(2).sum(1)
    tv = torch.einsum("ocd,jd->ocj", t, codec.CB)
    mask = ~codec.LEVEL_MASKS[level][None, None, :]
    d2_cur = ((s[:, None, None] ** 2) * Nj[None, None, :] - 2 * s[:, None, None] * tv) \
        .gather(2, q.codes[..., None]).squeeze(2)      # [out,cpr]
    for r, sgn in ((2.0, +1), (0.5, -1)):
        sp = s * r
        d2 = (sp[:, None, None] ** 2) * Nj[None, None, :] - 2 * sp[:, None, None] * tv
        d2 = d2.masked_fill(mask, float("inf"))
        if joint:
            best_d2, best_j = d2.min(-1)
            rowgain = (best_d2 - d2_cur).sum(1)
            for ridx in torch.nonzero(rowgain < 0).squeeze(1).tolist():
                out.append(("row", q, ridx, sgn, best_j[ridx].clone(), float(rowgain[ridx])))
        else:
            d2_same = d2.gather(2, q.codes[..., None]).squeeze(2)
            rowgain = (d2_same - d2_cur).sum(1)
            for ridx in torch.nonzero(rowgain < 0).squeeze(1).tolist():
                out.append(("scale", q, ridx, sgn, float(rowgain[ridx])))
    return out

def apply_moves(ms, undo):
    for m in ms:
        kind = m[0]
        if kind == "code":
            _, q, i, c, _ = m
            o, cc = divmod(i, q.cpr)
            if undo is not None: undo.append(("code", q, i, q.codes[o, cc].item()))
            q.codes[o, cc] = c
        elif kind == "scale":
            _, q, ridx, sgn, _ = m
            if undo is not None: undo.append(("scale", q, ridx, -sgn))
            q.scale_exp[ridx] = int(q.scale_exp[ridx]) + sgn
        elif kind == "row":
            _, q, ridx, sgn, codes_new, _ = m
            if undo is not None:
                undo.append(("row_undo", q, ridx, -sgn, q.codes[ridx].clone()))
            q.scale_exp[ridx] = int(q.scale_exp[ridx]) + sgn
            q.codes[ridx] = codes_new

def revert_moves(undo):
    for m in reversed(undo):
        kind = m[0]
        if kind == "code":
            _, q, i, c = m; o, cc = divmod(i, q.cpr); q.codes[o, cc] = c
        elif kind == "scale":
            _, q, ridx, sgn = m; q.scale_exp[ridx] = int(q.scale_exp[ridx]) + sgn
        elif kind == "row_undo":
            _, q, ridx, sgn, codes_old = m
            q.scale_exp[ridx] = int(q.scale_exp[ridx]) + sgn
            q.codes[ridx] = codes_old

def consume_drift(committed_moves, Dmap):
    """Sigma-delta: subtract realized displacement from D for moved chunks/rows."""
    for m in committed_moves:
        kind = m[0]; q = m[1]; D = Dmap[id(q)]
        s = q.scales().squeeze(1)
        if kind == "code":
            i, c_new = m[2], m[3]
            o, cc = divmod(i, q.cpr)
            # realized dw = s*(v_new - v_old); v_old unknown here -> recompute from undo not needed:
            # store handled by caller passing (old_code) via m[5] if present
        # handled explicitly in trainer with old codes; kept simple there
    # (logic lives in trainer for access to old codes)

def masterless_pass(model, Dmap, heal_opt, cfg, x, y, level, beta, kappa, gen, row_moves=False):
    """One full P0/P1 pass. Returns (E0, committed_move_count)."""
    model.rebuild(requires_grad=True)
    loss = model(x, y); loss.backward()
    E0 = loss.item()
    moves = []
    for q in model.qlinears():
        if q.W.grad is None:
            continue  # e.g. expert untouched by this batch: no signal this pass
        D = drift_update(q, Dmap[id(q)], kappa)
        gain, t = chunk_gains(q, D, level)
        cand, gv = sample_candidates(gain, cfg["beta_p"])
        gv = gv.masked_fill(cand == q.codes, float("inf"))
        k = max(1, int(cfg["move_frac"] * cand.numel()))
        top = torch.topk(-gv.flatten(), k)
        sel = top.indices[torch.isfinite(top.values) & (top.values > 0)]
        for i in sel.tolist():
            moves.append(("code", q, i, int(cand.flatten()[i]), float(gv.flatten()[i])))
        rmoves = scale_row_gains(q, t, level, joint=row_moves)
        rmoves.sort(key=lambda m: m[-1])
        moves += rmoves[: max(1, int(cfg["move_frac"] * q.out_f))]
    committed = []
    if moves:
        moves.sort(key=lambda m: m[-1])
        touched, clean = set(), []
        for m in moves:
            if m[0] == "code":
                key = (id(m[1]), m[2] // m[1].cpr)
                if key in touched: continue
                clean.append(m)
            else:
                key = (id(m[1]), m[2])
                if key in touched: continue
                touched.add(key); clean.append(m)
        trial = clean
        for _ in range(2):
            undo = []
            # record old state for drift consumption
            olds = []
            for m in trial:
                q = m[1]
                if m[0] == "code":
                    o, cc = divmod(m[2], q.cpr)
                    olds.append(("code", q, m[2], q.codes[o, cc].item(), m[3]))
                elif m[0] == "scale":
                    olds.append(("scale", q, m[2], m[3]))
                else:
                    olds.append(("row", q, m[2], m[3], q.codes[m[2]].clone(), m[4]))
            apply_moves(trial, undo)
            model.rebuild(requires_grad=False)
            with torch.no_grad():
                E1 = model(x, y).item()
            if (E1 - E0) <= 0 or torch.rand(1, generator=gen).item() < math.exp(-beta * (E1 - E0)):
                committed = olds; break
            revert_moves(undo)
            trial = trial[: max(1, len(trial) // 2)]
    # sigma-delta consumption
    for m in committed:
        q = m[1]; D = Dmap[id(q)]; s = float(q.scales().squeeze(1)[0])  # per-row below
        srow = q.scales().squeeze(1)
        if m[0] == "code":
            _, q, i, old_c, new_c = m
            o, cc = divmod(i, q.cpr)
            dw = (codec.CB[new_c] - codec.CB[old_c]) * srow[o]
            D[o, cc] -= dw
        elif m[0] == "scale":
            _, q, ridx, sgn = m
            r = 2.0 if sgn > 0 else 0.5
            s_old = srow[ridx] / r
            dw = (r - 1) * s_old * codec.CB[q.codes[ridx]]
            D[ridx] -= dw
        else:
            _, q, ridx, sgn, old_codes, new_codes = m
            r = 2.0 if sgn > 0 else 0.5
            s_old = srow[ridx] / r
            dw = srow[ridx] * codec.CB[new_codes] - s_old * codec.CB[old_codes]
            D[ridx] -= dw
    heal_opt.step(); heal_opt.zero_grad()
    return E0, len(committed)

def train_masterless(cfg, train_ids, val_batches, vocab, seed=0, anneal=False, row_moves=False):
    import time, os
    torch.manual_seed(seed)
    model = TiedMoE(vocab, **cfg["arch"], quant=cfg.get("quant", True))
    qls = model.qlinears()
    if anneal:
        for q in qls: q.codes.copy_(codec.truncate(q.codes, 0))
    ckpt = cfg.get("ckpt"); t_start = 0; ck = None
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, weights_only=False)
        for q, (c, se) in zip(qls, ck["state"]):
            q.codes.copy_(c); q.scale_exp.copy_(se)
        t_start = ck["t"]
    Dmap = {id(q): torch.zeros(q.out_f, q.cpr, 4) for q in qls}
    if ck is not None:
        for q, d in zip(qls, ck["D"]): Dmap[id(q)].copy_(d)
    model.rebuild(requires_grad=True)
    cps = model.continuous_params()
    if cps:
        heal_opt = torch.optim.AdamW(cps, lr=cfg["heal_lr"], weight_decay=0.01)
    else:
        class _Noop:
            def step(self): pass
            def zero_grad(self): pass
        heal_opt = _Noop()
    g = torch.Generator().manual_seed(seed)
    T = cfg["steps"]; log = []; commit_total = 0
    if ck is not None:
        g.set_state(ck["gen"]); log = ck["log"]; commit_total = ck["commits"]
        if cps and "heal" in ck: heal_opt.load_state_dict(ck["heal"])
    budget = cfg.get("time_budget_s"); wall0 = time.time()
    def save_ck(t):
        if not ckpt: return
        torch.save({"t": t, "state": [(q.codes.clone(), q.scale_exp.clone()) for q in qls],
                    "D": [Dmap[id(q)].clone() for q in qls], "gen": g.get_state(),
                    "log": log, "commits": commit_total,
                    **({"heal": heal_opt.state_dict()} if cps else {})}, ckpt)
    for t in range(t_start, T):
        if budget and time.time() - wall0 > budget:
            save_ck(t)
            return model, (log if log else [{"pass": t, "val": evaluate(model, val_batches), "partial": True}])
        frac = t / T
        level = 2 if not anneal else (0 if frac < 0.25 else (1 if frac < 0.55 else 2))
        beta = cfg["beta0"] * (cfg["beta1"] / cfg["beta0"]) ** frac
        x, y = get_batch(train_ids, cfg["bs"], cfg["seq"], g)
        E0, ncommit = masterless_pass(model, Dmap, heal_opt, cfg, x, y, level, beta,
                                      cfg["kappa"], g, row_moves=row_moves)
        commit_total += ncommit
        if (t + 1) % cfg["eval_every"] == 0:
            log.append({"pass": t + 1, "val": evaluate(model, val_batches), "level": level,
                        "beta": beta, "commits_cum": commit_total})
    save_ck(T)
    return model, log

# ---------- STE ceiling (in-codebook WITH masters) ----------
def train_ste(cfg, train_ids, val_batches, vocab, seed=0):
    torch.manual_seed(seed)
    model = TiedMoE(vocab, **cfg["arch"], quant=False)
    blk = model.block
    lattice = [blk.qkv.lin, blk.proj.lin] + [m.lin for m in blk.w1] + [m.lin for m in blk.w2]
    def project(w):
        rms = w.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
        exp = torch.round(torch.log2(rms / 0.9)).clamp(-8, 8)
        s = 2.0 ** exp
        codes = codec.assign((w / s).reshape(-1, 4), 2)
        return (codec.CB[codes].reshape(w.shape)) * s
    hooks = []
    for lin in lattice:
        def pre(mod, inp):
            w = mod.weight
            mod._w_orig = w
            wq = w + (project(w.detach()) - w).detach()
            del mod.weight
            mod.weight = wq
        def post(mod, inp, out):
            del mod.weight
            mod.weight = mod._w_orig
        hooks.append(lin.register_forward_pre_hook(pre))
        hooks.append(lin.register_forward_hook(post))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    log = []
    for t in range(cfg["steps"]):
        x, y = get_batch(train_ids, cfg["bs"], cfg["seq"], g)
        loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if (t + 1) % cfg["eval_every"] == 0:
            with torch.no_grad():
                log.append({"pass": t + 1, "val": sum(model(vx, vy).item() for vx, vy in val_batches) / len(val_batches)})
    for h in hooks: h.remove()
    return model, log
