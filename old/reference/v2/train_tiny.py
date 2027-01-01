#!/usr/bin/env python3
"""train_tiny.py — GB2 sandbox model: character-level transformer on
tiny-Shakespeare. Deliberately small (CPU, 1 core). Saves checkpoint + config."""
import math, time, json, os
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(20260716)
torch.set_num_threads(1)

# ---- data ----
text = open("shakespeare.txt").read()
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.95 * len(data))
train_d, val_d = data[:n], data[n:]

CFG = dict(d=128, nl=4, nh=4, T=96, vocab=V, dropout=0.1)
BATCH, STEPS, LR = 16, 2400, 3e-4

def get_batch(split, B, T):
    d = train_d if split == "train" else val_d
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i+T] for i in ix])
    y = torch.stack([d[i+1:i+T+1] for i in ix])
    return x, y

# ---- model ----
class Block(nn.Module):
    def __init__(s, d, nh, T, p):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d, bias=False)
        s.proj = nn.Linear(d, d, bias=False)
        s.up = nn.Linear(d, 4 * d, bias=False)
        s.down = nn.Linear(4 * d, d, bias=False)
        s.nh, s.drop = nh, nn.Dropout(p)
        s.register_buffer("mask", torch.tril(torch.ones(T, T)).view(1, 1, T, T))
    def forward(s, x):
        B, T, d = x.shape
        h = s.ln1(x)
        q, k, v = s.qkv(h).split(d, dim=2)
        q = q.view(B, T, s.nh, -1).transpose(1, 2)
        k = k.view(B, T, s.nh, -1).transpose(1, 2)
        v = v.view(B, T, s.nh, -1).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        att = att.masked_fill(s.mask[:, :, :T, :T] == 0, float("-inf")).softmax(-1)
        x = x + s.drop(s.proj((att @ v).transpose(1, 2).reshape(B, T, d)))
        x = x + s.drop(s.down(F.gelu(s.up(s.ln2(x)))))
        return x

class GPT(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.tok = nn.Embedding(c["vocab"], c["d"])
        s.pos = nn.Embedding(c["T"], c["d"])
        s.blocks = nn.ModuleList([Block(c["d"], c["nh"], c["T"], c["dropout"]) for _ in range(c["nl"])])
        s.lnf = nn.LayerNorm(c["d"])
        s.head = nn.Linear(c["d"], c["vocab"], bias=False)
    def forward(s, idx, targets=None):
        B, T = idx.shape
        x = s.tok(idx) + s.pos(torch.arange(T))
        for b in s.blocks:
            x = b(x)
        logits = s.head(s.lnf(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

@torch.no_grad()
def evaluate(model, iters=40):
    model.eval()
    tot = 0.0
    for _ in range(iters):
        x, y = get_batch("val", BATCH, CFG["T"])
        _, l = model(x, y)
        tot += l.item()
    model.train()
    return tot / iters

model = GPT(CFG)
nparams = sum(p.numel() for p in model.parameters())
print(f"params: {nparams/1e6:.3f}M vocab={V}", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)

t0 = time.time()
for step in range(1, STEPS + 1):
    x, y = get_batch("train", BATCH, CFG["T"])
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 200 == 0 or step == 1:
        vl = evaluate(model)
        print(f"step {step:5d}  train {loss.item():.4f}  val {vl:.4f}  {(time.time()-t0)/step:.2f}s/step", flush=True)

vl = evaluate(model, 80)
print(f"FINAL val loss {vl:.4f}", flush=True)
torch.save({"model": model.state_dict(), "cfg": CFG, "val": vl, "chars": chars},
           "tiny_gpt.pt")
json.dump({"val": vl, "params": nparams, "cfg": CFG}, open("train_result.json", "w"))
print("saved tiny_gpt.pt", flush=True)
