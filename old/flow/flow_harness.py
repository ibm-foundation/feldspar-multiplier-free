"""Flow harness (rebuilt to the R0 spec) + drift-engine training loop, runner-agnostic.
R2: kappa x move_frac sweep of the drift engine on the flow harness (rebuilt to the
R0 spec; carries its OWN FP twin — internal comparisons only). Canonical engine =
drift_engine.py from feldspar-flow (settles the code-level reconciliation: this file
imports it verbatim). CPU containers, detached; results -> Volume depthbench-hf-cache /r2/.

Arch (R0 record): entry 2xSWA(fp) -> flow core xK=10 (shared SWA attn + shared expert
w/ per-step gate offsets + flat pool E=24 top-2, router=R_base+per-step bias, per-step
LN gains) -> exit 2xSWA(fp). Quantized set: core attn qkv/proj + shared expert w1/w2 +
pool w1/w2, IntGrid b=4 with searchable per-row pow2 scales. Anneal b4 -> b3 -> b2 by
truncation; dense eval windows around both boundaries (fixes the 50-step cadence caveat).
"""
import math, json, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

D, K, E_POOL, TOPK = 96, 10, 24, 2
INTER_SH, INTER_PO, WIN, HEADS = 192, 64, 48, 2
SEQ, BS = 96, 24

# ---------------------------------------------------------------- data
def load_data(path):
    text = open(path).read()
    chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(ids))
    return ids[:n], ids[n:], len(chars)

def get_batch(ids, gen):
    ix = torch.randint(0, len(ids) - SEQ - 1, (BS,), generator=gen)
    return (torch.stack([ids[i:i + SEQ] for i in ix]),
            torch.stack([ids[i + 1:i + SEQ + 1] for i in ix]))

# ---------------------------------------------------------------- modules
# The code space of the quantized set. Selected per run by cfg["space"]:
#   "intgrid" (default, IntGrid b=4 — the R1/R2 space of record)
#   "t1" / "t2" (TernaryPlanes depth 1 / 2 — the ternary tensor-class profile,
#   docs/feldspar-ternary-profile-design-v0_1.md; drift_engine.TernaryPlanes)
def make_space(name):
    import drift_engine as de
    name = (name or "intgrid").lower()
    if name == "intgrid": return de.IntGrid(bmax=4)
    if name in ("t1", "ternary1"): return de.TernaryPlanes(depth=1)
    if name in ("t2", "ternary2"): return de.TernaryPlanes(depth=2)
    raise ValueError(f"unknown code space {name!r}")

class QLin(nn.Module):
    """Code-space-quantized linear: codes long + per-row pow2 exp; W rebuilt per pass.
    space=None keeps the IntGrid b=4 init rule of record (grid rms ~2 at b=4);
    a TernaryPlanes space inits its exponent by SSE-optimal search."""
    def __init__(self, in_f, out_f, bmax=4, space=None):
        super().__init__()
        w = torch.empty(out_f, in_f); nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.space = space
        if space is None or not hasattr(space, "init_scale_exp"):
            rms = w.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
            exp = torch.round(torch.log2(rms.squeeze(1) / 2.0)).clamp(-10, 4)  # grid rms ~2 at b=4
            self.scale_exp = exp.long()
            s = (2.0 ** exp.float())[:, None]
            self.codes = torch.round(w / s).clamp(-(2 ** (bmax - 1)), 2 ** (bmax - 1) - 1).long()
        else:
            self.scale_exp = space.init_scale_exp(w)
            s = (2.0 ** self.scale_exp.float())[:, None]
            self.codes = space.nearest(w, s, 0)
        self.bias = nn.Parameter(torch.zeros(out_f))
        self.W = None
    def rebuild(self, rg):
        s = (2.0 ** self.scale_exp.float())[:, None]
        if self.space is None:
            self.W = (self.codes.float() * s).detach().requires_grad_(rg)
        else:
            self.W = self.space.dequant(self.codes, s).detach().requires_grad_(rg)
    def forward(self, x):
        return F.linear(x, self.W, self.bias)

def swa_mask(T, win):
    i = torch.arange(T)
    return (i[None, :] > i[:, None]) | (i[:, None] - i[None, :] >= win)

class SWAAttn(nn.Module):
    def __init__(self, Lin):
        super().__init__()
        self.qkv, self.proj = Lin(D, 3 * D), Lin(D, D)
    def forward(self, x, mask):
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        q, k, v = qkv
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // HEADS)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        return self.proj((att @ v).transpose(1, 2).reshape(B, T, D))

class FPBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = SWAAttn(lambda i, o: nn.Linear(i, o))
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.SiLU(), nn.Linear(4 * D, D))
    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.mlp(self.ln2(x))

class FlowCore(nn.Module):
    """One shared block applied K times, step-conditioned."""
    def __init__(self, quant, space=None):
        super().__init__()
        Lin = ((lambda i, o: QLin(i, o, space=space)) if quant
               else (lambda i, o: nn.Linear(i, o)))
        self.attn = SWAAttn(Lin)
        self.sh_w1, self.sh_w2 = Lin(D, INTER_SH), Lin(INTER_SH, D)
        self.po_w1 = nn.ModuleList([Lin(D, INTER_PO) for _ in range(E_POOL)])
        self.po_w2 = nn.ModuleList([Lin(INTER_PO, D) for _ in range(E_POOL)])
        self.router = nn.Linear(D, E_POOL, bias=False)
        self.r_bias = nn.Parameter(torch.zeros(K, E_POOL))
        self.gate_off = nn.Parameter(torch.zeros(K, INTER_SH))
        self.ln1g = nn.Parameter(torch.ones(K, D)); self.ln2g = nn.Parameter(torch.ones(K, D))
    def forward(self, x, mask):
        for k in range(K):
            h = F.layer_norm(x, (D,)) * self.ln1g[k]
            x = x + self.attn(h, mask)
            z = F.layer_norm(x, (D,)) * self.ln2g[k]
            sh = self.sh_w2(F.silu(self.sh_w1(z)) + self.gate_off[k])
            logits = self.router(z) + self.r_bias[k]
            wts, idx = logits.softmax(-1).topk(TOPK, -1)
            wts = wts / wts.sum(-1, keepdim=True)
            po = torch.zeros_like(z)
            for e in range(E_POOL):
                m = (idx == e)
                if not m.any(): continue
                gate = (wts * m).sum(-1, keepdim=True); tok = m.any(-1)
                po[tok] += gate[tok] * self.po_w2[e](F.silu(self.po_w1[e](z[tok])))
            x = x + sh + po
        return x

class FlowNet(nn.Module):
    def __init__(self, vocab, quant, space=None):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.pos = nn.Parameter(torch.zeros(256, D))
        self.entry = nn.ModuleList([FPBlock() for _ in range(2)])
        self.core = FlowCore(quant, space)
        self.exit = nn.ModuleList([FPBlock() for _ in range(2)])
        self.lnf = nn.LayerNorm(D); self.head = nn.Linear(D, vocab)
    def qlins(self):
        return [(n, m) for n, m in self.named_modules() if isinstance(m, QLin)]
    def rebuild(self, rg=True):
        for _, m in self.qlins(): m.rebuild(rg)
    def continuous_params(self):
        qw = {id(m.W) for _, m in self.qlins() if m.W is not None}
        return [p for p in self.parameters() if id(p) not in qw]
    def forward(self, x, y=None):
        B, T = x.shape
        mask = swa_mask(T, WIN)
        h = self.emb(x) + self.pos[:T]
        for b in self.entry: h = b(h, mask)
        h = self.core(h, mask)
        for b in self.exit: h = b(h, mask)
        logits = self.head(self.lnf(h))
        if y is None: return logits
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

# ---------------------------------------------------------------- training
def eval_points(steps, ann1, ann2):
    pts = set(range(50, steps + 1, 50)) | {steps}
    for a in (ann1, ann2):
        pts |= set(range(max(0, a - 10), min(steps, a + 150) + 1, 10))
    return pts

@torch.no_grad()
def evaluate(model, vb):
    model.rebuild(False)
    return sum(model(x, y).item() for x, y in vb) / len(vb)

def train_fp(cfg, tr, vb, vocab):
    torch.manual_seed(cfg["seed"])
    m = FlowNet(vocab, quant=False)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(cfg["seed"])
    ep = eval_points(cfg["steps"], cfg["ann1"], cfg["ann2"]); hist = []
    for t in range(1, cfg["steps"] + 1):
        x, y = get_batch(tr, g)
        loss = m(x, y); opt.zero_grad(); loss.backward(); opt.step()
        if t in ep: hist.append([t, float(sum(m(vx, vy).item() for vx, vy in vb) / len(vb))])
    return {"hist": hist, "val_nats": hist[-1][1]}

def train_drift(cfg, tr, vb, vocab):
    import drift_engine as de
    torch.manual_seed(cfg["seed"])
    space = make_space(cfg.get("space"))
    m = FlowNet(vocab, quant=True, space=None if isinstance(space, de.IntGrid) else space)
    eng = de.DriftEngine(space, kappa=cfg["kappa"], clamp_mult=2.0, move_frac=cfg["move_frac"])
    for name, q in m.qlins():
        eng.register(name, q.codes, scale_exp=q.scale_exp)
        q.scale_exp = eng.state[name]["scale_exp"]  # shared tensor
    m.rebuild(True)
    heal = torch.optim.AdamW(m.continuous_params(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(cfg["seed"])
    ep = eval_points(cfg["steps"], cfg["ann1"], cfg["ann2"]); hist = []
    level = 0; commits = 0
    adaptive = cfg.get("adaptive_beta", False)
    tgt = cfg.get("target_accept", 0.35); beta_ad = 100.0; acc_ema = tgt
    for t in range(1, cfg["steps"] + 1):
        if t == cfg["ann1"] or t == cfg["ann2"]:
            level += 1
            for name, q in m.qlins():
                q.codes.copy_(space.truncate(q.codes, level))  # D absorbs the residual
        beta = beta_ad if adaptive else 100.0 * 20.0 ** (t / cfg["steps"])
        x, y = get_batch(tr, g)
        m.rebuild(True)
        loss = m(x, y); loss.backward()
        E0 = float(loss.detach())
        for name, q in m.qlins():
            if q.W.grad is not None:              # unrouted pool experts get no signal this pass
                eng.update_drift(name, q.W.grad, level)
        moves = eng.propose(level) + eng.propose_scales(level)
        moves.sort(key=lambda mv: mv[-1])
        def eval_fn():
            m.rebuild(False)
            with torch.no_grad(): return float(m(x, y))
        undo = de.metropolis_commit(eng, moves, eval_fn, E0, beta, g)
        eng.consume(undo); commits += len(undo)
        if adaptive:                      # multiplicative controller on batch accept rate
            acc_ema = 0.98 * acc_ema + 0.02 * (1.0 if undo else 0.0)
            beta_ad *= 1.02 if acc_ema > tgt else 0.98
            beta_ad = min(max(beta_ad, 10.0), 1e5)
        for name, q in m.qlins():
            q.scale_exp.copy_(eng.state[name]["scale_exp"]) if q.scale_exp is not eng.state[name]["scale_exp"] else None
        heal.step(); heal.zero_grad()
        if t in ep: hist.append([t, evaluate(m, vb), level, commits])
    n_cont = sum(p.numel() for p in m.continuous_params())
    return {"hist": hist, "val_nats": hist[-1][1], "commits": commits, "n_cont": n_cont}

def train_ste2(cfg, tr, vb, vocab):
    """STE ceiling at fixed b: fp masters + straight-through IntGrid projection on the
    same designated set the drift arms quantize. Bounds capacity at that bit depth."""
    torch.manual_seed(cfg["seed"])
    m = FlowNet(vocab, quant=False)
    b = cfg.get("ste_bits", 2); lo, hi = -(2 ** (b - 1)), 2 ** (b - 1) - 1
    core = m.core
    lat = [core.attn.qkv, core.attn.proj, core.sh_w1, core.sh_w2] + list(core.po_w1) + list(core.po_w2)
    def project(w):
        rms = w.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
        s_ = 2.0 ** torch.round(torch.log2(rms / (0.5 * hi)))
        return torch.round(w / s_).clamp(lo, hi) * s_
    hooks = []
    for lin in lat:
        def pre(mod, inp):
            w = mod.weight; mod._w0 = w
            wq = w + (project(w.detach()) - w).detach()
            del mod.weight; mod.weight = wq
        def post(mod, inp, out):
            del mod.weight; mod.weight = mod._w0
        hooks.append(lin.register_forward_pre_hook(pre)); hooks.append(lin.register_forward_hook(post))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(cfg["seed"])
    ep = eval_points(cfg["steps"], cfg["ann1"], cfg["ann2"]); hist = []
    for t in range(1, cfg["steps"] + 1):
        x, y = get_batch(tr, g)
        loss = m(x, y); opt.zero_grad(); loss.backward(); opt.step()
        if t in ep:
            with torch.no_grad():
                hist.append([t, float(sum(m(vx, vy).item() for vx, vy in vb) / len(vb))])
    for h in hooks: h.remove()
    return {"hist": hist, "val_nats": hist[-1][1]}

def run_arm(cfg, data_path, out_dir):
    torch.set_num_threads(int(os.environ.get("NTHREADS", "8")))
    tr, va, vocab = load_data(data_path)
    gv = torch.Generator().manual_seed(1234)
    vb = [get_batch(va, gv) for _ in range(6)]
    t0 = time.time()
    res = (train_fp(cfg, tr, vb, vocab) if cfg["mode"] == "FP"
           else train_ste2(cfg, tr, vb, vocab) if cfg["mode"] == "STE"
           else train_drift(cfg, tr, vb, vocab))
    res.update(cfg, wall_s=round(time.time() - t0, 1))
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(f"{out_dir}/{cfg['name']}.json", "w"), indent=1)
    print(f"{cfg['name']}: {res['val_nats']:.4f} nats ({res['wall_s']}s)", flush=True)
    return res

def arms(steps=1600):
    a1, a2 = 1000, 1300
    A = [dict(name="FP", mode="FP", kappa=0, move_frac=0, steps=steps, ann1=a1, ann2=a2, seed=0)]
    for kp, mf in ((0.125, .05), (0.25, .05), (0.5, .05), (0.125, .15), (0.25, .15)):
        A.append(dict(name=f"k{kp}_m{mf}", mode="drift", kappa=kp, move_frac=mf,
                      steps=steps, ann1=a1, ann2=a2, seed=0))
    A.append(dict(name="long_k0.25_m0.10", mode="drift", kappa=0.25, move_frac=0.10,
                  steps=2 * steps, ann1=2000, ann2=2600, seed=0))
    return A

def ternary_arms(steps=1600, seeds=(0,)):
    """Ternary tensor-class profile arms on THIS harness (d96 flow, drift
    engine, same heal set, same beta schedule): the code space is the only
    variable. NOT gate G-T2 as pre-registered (that names the C0-micro
    harness, the 48-cell/octave code, and mixrate rate-matching, none of
    which this harness has); it is the same-machinery comparison this
    harness CAN run: IntGrid b=4 (the R2 anchor) vs TernaryPlanes d=2 vs
    d=1 at the R2 anchor knobs, plus the FP twin. Anneal points are unused
    by the ternary spaces at level 0 (set beyond the horizon)."""
    A = []
    for sd in seeds:
        A.append(dict(name=f"FP_s{sd}", mode="FP", kappa=0, move_frac=0, steps=steps,
                      ann1=10**9, ann2=10**9, seed=sd))
        for sp in ("intgrid", "t2", "t1"):
            A.append(dict(name=f"{sp}_k0.125_m0.05_s{sd}", mode="drift", space=sp,
                          kappa=0.125, move_frac=0.05, steps=steps,
                          ann1=10**9, ann2=10**9, seed=sd))
    return A
