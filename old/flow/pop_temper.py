"""Variant (b): population tempering along the precision axis.
Replicas at rungs r in {0,1,2} = level-restricted P0 chains at rung-specific beta.
Exchange every k passes between adjacent rungs: demotion = truncation (exact projection,
free); promotion = identity embedding (coarse codes are valid fine codes; the learned
suffix in-fill is the P2 upgrade slot). Driven descent, not equilibrium sampling:
truncation is lossy, detailed balance intentionally broken. Includes replica-overlap
diagnostic q = per-chunk code agreement between configs (glassiness readout).
"""
import torch, math, codec, descent
from model import TiedMoE

def snapshot(model):
    return [(q.codes.clone(), q.scale_exp.clone()) for q in model.qlinears()]

def restore(model, snap):
    for q, (c, s) in zip(model.qlinears(), snap):
        q.codes.copy_(c); q.scale_exp.copy_(s)

def overlap(snap_a, snap_b, level=2):
    """q-overlap: fraction of chunks with identical codes (after truncating both to level)."""
    same = tot = 0
    for (ca, _), (cb, _) in zip(snap_a, snap_b):
        ta, tb = codec.truncate(ca, level), codec.truncate(cb, level)
        same += (ta == tb).sum().item(); tot += ta.numel()
    return same / tot

def null_overlap(snap_a, level=2, n=4, seed=0):
    """Chance agreement under code-marginal shuffles of the same config."""
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n):
        shuf = []
        for c, s in snap_a:
            perm = torch.randperm(c.numel(), generator=g)
            shuf.append((c.flatten()[perm].reshape(c.shape), s))
        vals.append(overlap(snap_a, shuf, level))
    return sum(vals) / len(vals)

def masterless_pass(model, Dmap, heal_opt, cfg, x, y, level, beta, kappa, gen):
    return descent.masterless_pass(model, Dmap, heal_opt, cfg, x, y, level, beta, kappa, gen)

def train_population(cfg, train_ids, val_batches, vocab, seed=0, exchange_every=25):
    """Three-rung population. Rung betas scale with precision (hot coarse, cold fine)."""
    torch.manual_seed(seed)
    rungs = [0, 1, 2]
    betas_mult = {0: 0.25, 1: 0.5, 2: 1.0}
    models, heals, Dmaps = [], [], []
    for r in rungs:
        m = TiedMoE(vocab, **cfg["arch"], quant=True)
        for q in m.qlinears(): q.codes.copy_(codec.truncate(q.codes, r))
        m.rebuild(requires_grad=True)
        models.append(m)
        heals.append(torch.optim.AdamW(m.continuous_params(), lr=cfg["heal_lr"], weight_decay=0.01))
        Dmaps.append({id(q): torch.zeros(q.out_f, q.cpr, 4) for q in m.qlinears()})
    g = torch.Generator().manual_seed(seed)
    T = cfg["steps"]; log = []; xchg_acc = xchg_try = 0
    for t in range(T):
        frac = t / T
        beta_base = cfg["beta0"] * (cfg["beta1"] / cfg["beta0"]) ** frac
        x, y = descent.get_batch(train_ids, cfg["bs"], cfg["seq"], g)
        for r, m, h, Dm in zip(rungs, models, heals, Dmaps):
            masterless_pass(m, Dm, h, cfg, x, y, r, beta_base * betas_mult[r], cfg["kappa"], g)
        if (t + 1) % exchange_every == 0:
            # adjacent exchanges, top-down: fine config demoted by truncation, coarse promoted by embedding
            for r in (1, 0):
                xchg_try += 1
                fine, coarse = models[r + 1], models[r]
                with torch.no_grad():
                    fine.rebuild(False); coarse.rebuild(False)
                    E_f, E_c = fine(x, y).item(), coarse(x, y).item()
                s_f, s_c = snapshot(fine), snapshot(coarse)
                # candidate: coarse gets truncate(fine), fine gets embed(coarse)
                restore(coarse, [(codec.truncate(c, r), s) for c, s in s_f])
                restore(fine, s_c)
                with torch.no_grad():
                    fine.rebuild(False); coarse.rebuild(False)
                    E_f2, E_c2 = fine(x, y).item(), coarse(x, y).item()
                dtot = (E_f2 + E_c2) - (E_f + E_c)
                if dtot <= 0 or torch.rand(1, generator=g).item() < math.exp(-beta_base * dtot):
                    xchg_acc += 1
                else:
                    restore(fine, s_f); restore(coarse, s_c)
        if (t + 1) % cfg["eval_every"] == 0:
            v = descent.evaluate(models[2], val_batches)
            log.append({"pass": t + 1, "val": v, "xchg_rate": xchg_acc / max(1, xchg_try)})
    return models[2], log
