"""C0-mini TIED char-MoE. quant modes:
  False  - fp control twin
  True   - partial: attn qkv/proj + expert w1/w2 in-lattice; embed/pos/head/router/LN/bias continuous
  "full" - EVERYTHING in codec: embeddings, positional, head, router, LN gains+biases, all biases
           (QTable storage, per-row pow2 scale; cols padded to /4, sliced on use). Heal set empty.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math, codec

class QTable(nn.Module):
    """Generic in-codebook tensor [rows, cols]: codes [rows, cpr] + per-row pow2 scale.
    cols padded up to a multiple of 4 internally; .W is the rebuilt (padded) dequant tensor."""
    def __init__(self, init):
        super().__init__()
        rows, cols = init.shape
        self.rows, self.cols = rows, cols
        self.cols_pad = ((cols + 3) // 4) * 4
        self.out_f, self.cpr = rows, self.cols_pad // 4   # descent-engine facing names
        w = torch.zeros(rows, self.cols_pad); w[:, :cols] = init
        rms = w.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-4)
        exp = torch.round(torch.log2(rms.squeeze(1) / 0.9)).clamp(-8, 8)
        self.register_buffer("scale_exp", exp.to(torch.int8))
        chunks = (w / (2.0 ** exp)[:, None]).reshape(-1, 4)
        self.register_buffer("codes", codec.assign(chunks, 2).reshape(rows, self.cpr))
        self.W = None
    def scales(self):
        return (2.0 ** self.scale_exp.float())[:, None]
    def dequant(self):
        return (codec.CB[self.codes].reshape(self.rows, self.cols_pad)) * self.scales()
    def rebuild(self, requires_grad):
        self.W = self.dequant().detach().requires_grad_(requires_grad)
    def val(self):
        W = self.W if self.W is not None else self.dequant()
        return W[:, :self.cols]

def _kaiming(out_f, in_f):
    w = torch.empty(out_f, in_f); nn.init.kaiming_uniform_(w, a=math.sqrt(5)); return w

class QLinear(nn.Module):
    def __init__(self, in_f, out_f, full=False):
        super().__init__()
        self.table = QTable(_kaiming(out_f, in_f))
        if full:
            self.qbias = QTable(torch.zeros(1, out_f)); self.bias = None
        else:
            self.bias = nn.Parameter(torch.zeros(out_f)); self.qbias = None
    def forward(self, x):
        b = self.qbias.val()[0] if self.qbias is not None else self.bias
        return F.linear(x, self.table.val(), b)

class DenseLinear(nn.Module):
    def __init__(self, in_f, out_f, full=False):
        super().__init__()
        self.lin = nn.Linear(in_f, out_f)
    def forward(self, x): return self.lin(x)

class QLayerNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.gain = QTable(torch.ones(1, d))
        self.qbias = QTable(torch.zeros(1, d))
    def forward(self, x):
        return F.layer_norm(x, (self.d,), self.gain.val()[0], self.qbias.val()[0])

class QEmbedding(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.table = QTable(torch.randn(vocab, d) * 0.02)
    def forward(self, idx): return self.table.val()[idx]

class Block(nn.Module):
    def __init__(self, d, heads, n_exp, inter, topk, Lin, full):
        super().__init__()
        self.d, self.h, self.topk = d, heads, topk
        LN = QLayerNorm if full else nn.LayerNorm
        self.ln1, self.ln2 = LN(d), LN(d)
        self.qkv, self.proj = Lin(d, 3 * d, full), Lin(d, d, full)
        if full:
            self.router = QLinear(d, n_exp, full=False)  # weight in-codebook; no bias
            self.router.bias = None
            self.router.forward = lambda x, s=self.router: F.linear(x, s.table.val())
        else:
            self.router = nn.Linear(d, n_exp, bias=False)
        self.w1 = nn.ModuleList([Lin(d, inter, full) for _ in range(n_exp)])
        self.w2 = nn.ModuleList([Lin(inter, d, full) for _ in range(n_exp)])
    def attn(self, x):
        B, T, d = x.shape; h = self.h
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, h, d // h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // h)
        att = att.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d)
        return self.proj(y)
    def moe(self, x):
        z = self.ln2(x)
        logits = self.router(z)
        w, idx = logits.softmax(-1).topk(self.topk, -1)
        w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(z)
        for e in range(len(self.w1)):
            m = (idx == e)
            if not m.any(): continue
            gate = (w * m).sum(-1, keepdim=True)
            tok = m.any(-1)
            out[tok] += gate[tok] * self.w2[e](F.silu(self.w1[e](z[tok])))
        return out
    def forward(self, x):
        x = x + self.attn(x)
        return x + self.moe(x)

class TiedMoE(nn.Module):
    def __init__(self, vocab, d=48, heads=2, iters=4, n_exp=4, inter=96, topk=2, quant=True):
        super().__init__()
        full = (quant == "full")
        Lin = QLinear if quant else DenseLinear
        self.full = full
        if full:
            self.emb = QEmbedding(vocab, d)
            self.pos_t = QTable(torch.zeros(256, d))
            self.head = QLinear(d, vocab, full=True)
            self.lnf = QLayerNorm(d)
        else:
            self.emb = nn.Embedding(vocab, d)
            self.pos = nn.Parameter(torch.zeros(256, d))
            self.head = nn.Linear(d, vocab)
            self.lnf = nn.LayerNorm(d)
        self.iters = iters
        self.block = Block(d, heads, n_exp, inter, topk, Lin, full)
    def qtables(self):
        return [m for m in self.modules() if isinstance(m, QTable)]
    def qlinears(self):  # back-compat name used by descent engine
        return self.qtables()
    def rebuild(self, requires_grad=True):
        for q in self.qtables(): q.rebuild(requires_grad)
    def continuous_params(self):
        return [p for p in self.parameters()]
    def forward(self, x, y=None):
        B, T = x.shape
        pos = self.pos_t.val()[:T] if self.full else self.pos[:T]
        h = self.emb(x) + pos
        for _ in range(self.iters):
            h = self.block(h)
        logits = self.head(self.lnf(h))
        if y is None: return logits
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
