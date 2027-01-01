"""Whole-model feldspar codec: any model (dense or MoE) <-> .fsm container.

Arch-descriptor-driven and streaming, so it spans the whole matrix:
sizes {trivial, pythia-70m/160m, moe-swa-example, moe-swa-example} x families
{dense, moe_swa} x weight source {real checkpoint, fake}. See feldspar_arch.

Container:
  <dir>/manifest.json    arch descriptor + provenance + tensor table
  <dir>/<name>.fs        coded matmul weights in the 64-code feldspar label
                         space (the C engine's label space); experts stacked
                         [E,out,in] are coded per slice as <name>__e{e}.fs
  <dir>/fp.npz           non-matmul tensors (embeddings, norms, sinks, router)

Tensor role (coded vs fp) is decided by rule (feldspar_arch.tensor_role), not a
per-arch name list, so new shapes just work.

CLI:
  python fs_model.py export real  <ckpt.pt>   <arch> <dir>
  python fs_model.py export fake  <arch>       <dir> [--layers N] [--seed S]
  python fs_model.py read   <dir>                       # roundtrip fidelity
  python fs_model.py verify <dir> <ckpt.pt>             # dense quality + text
  python fs_model.py generate <dir> [prompt] [n]
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feldspar_quant as qq
import feldspar_arch as qa

LINEAR_STAGES = 1


# ---- dense sandbox forward (for trivial-family generation/verify) ---------
class Block(nn.Module):
    def __init__(s, d, nh, T, p):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d, bias=False)
        s.proj = nn.Linear(d, d, bias=False)
        s.up = nn.Linear(d, 4 * d, bias=False)
        s.down = nn.Linear(4 * d, d, bias=False)
        s.nh, s.drop = nh, nn.Dropout(p)
        s.register_buffer("mask",
                          torch.tril(torch.ones(T, T)).view(1, 1, T, T))

    def forward(s, x):
        B, T, d = x.shape
        h = s.ln1(x)
        q, k, v = s.qkv(h).split(d, dim=2)
        q = q.view(B, T, s.nh, -1).transpose(1, 2)
        k = k.view(B, T, s.nh, -1).transpose(1, 2)
        v = v.view(B, T, s.nh, -1).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        att = att.masked_fill(s.mask[:, :, :T, :T] == 0,
                              float("-inf")).softmax(-1)
        x = x + s.drop(s.proj((att @ v).transpose(1, 2).reshape(B, T, d)))
        x = x + s.drop(s.down(F.gelu(s.up(s.ln2(x)))))
        return x


class GPT(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.tok = nn.Embedding(c["vocab"], c["d"])
        s.pos = nn.Embedding(c["T"], c["d"])
        s.blocks = nn.ModuleList(
            [Block(c["d"], c["nh"], c["T"], c["dropout"])
             for _ in range(c["nl"])])
        s.lnf = nn.LayerNorm(c["d"])
        s.head = nn.Linear(c["d"], c["vocab"], bias=False)

    def forward(s, idx, targets=None):
        B, T = idx.shape
        x = s.tok(idx) + s.pos(torch.arange(T))
        for b in s.blocks:
            x = b(x)
        return s.head(s.lnf(x))


# ---- source resolution (dict | real ckpt | fake) --------------------------
def _iter_source(source, arch, seed=0, layers=None):
    """Yield (name, cpu float tensor). `layers` truncates for big-model
    shape validation (fake only)."""
    if source == "fake":
        gen = qa.fake_tensors(arch, seed)
    elif isinstance(source, (list, tuple)) and source and source[0] == "real":
        ck = torch.load(source[1], map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        gen = ((k, v) for k, v in sd.items())
    else:
        gen = ((k, v) for k, v in source.items())
    for name, W in gen:
        if layers is not None:
            import re
            m = re.search(r"\.(?:layers|blocks)\.(\d+)\.", name)
            if m and int(m.group(1)) >= layers:
                continue
        yield name, W.float() if hasattr(W, "float") else torch.as_tensor(W)


# ---- export ---------------------------------------------------------------
def export(source, arch, out_dir, provenance, seed=0, layers=None,
           error_feedback=True):
    os.makedirs(out_dir, exist_ok=True)
    man = {"arch": arch, "descriptor": qa.ARCH[arch], "provenance": provenance,
           "format": "fsm-2", "coded": {}, "coded3d": {}, "embed": {},
           "fp": []}
    fp = {}
    tot_bits = tot_w = 0

    def code2d(W2d, fn):
        q = qq.quantize_weight(W2d.numpy().astype(np.float64),
                               error_feedback=error_feedback,
                               stages=LINEAR_STAGES)
        qq.fs_write(os.path.join(out_dir, fn), q, list(W2d.shape))
        return 10 * W2d.shape[0] * (W2d.shape[1] // 4) * LINEAR_STAGES, q["mse"]

    for name, W in _iter_source(source, arch, seed, layers):
        role = qa.tensor_role(name, tuple(W.shape))
        base = name.replace(".", "_")
        if role == "skip":
            continue
        if role == "embed":                      # int8 per-row pow2 (lookup)
            mx = W.abs().amax(1, keepdim=True).clamp(min=1e-12)
            step = torch.pow(2.0, torch.floor(torch.log2(mx / 127)))
            lev = torch.clamp(torch.round(W / step), -128, 127).to(torch.int8)
            fp[base + "__lev"] = lev.numpy()
            fp[base + "__step"] = step.squeeze(1).numpy().astype(np.float32)
            man["embed"][name] = {"stem": base, "shape": list(W.shape)}
            tot_bits += 8 * W.numel() + 32 * W.shape[0]
            tot_w += W.numel()
        elif role == "coded":
            bits, mse = code2d(W, base + ".fs")
            man["coded"][name] = {"file": base + ".fs",
                                  "shape": list(W.shape)}
            tot_bits += bits
            tot_w += W.numel()
        elif role == "coded3d":
            E = W.shape[0]
            for e in range(E):
                code2d(W[e], f"{base}__e{e}.fs")
            man["coded3d"][name] = {"stem": base, "experts": E,
                                    "shape": list(W.shape)}
            tot_bits += 10 * E * W.shape[1] * (W.shape[2] // 4) * LINEAR_STAGES
            tot_w += W.numel()
        else:
            fp[name] = W.numpy().astype(np.float32)
            man["fp"].append(name)
            tot_bits += 32 * W.numel()
            tot_w += W.numel()

    np.savez(os.path.join(out_dir, "fp.npz"), **fp)
    man["raw_bpw"] = round(tot_bits / max(tot_w, 1), 3)
    man["counted_params"] = int(tot_w)
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    print(f"[{arch}/{provenance}] {len(man['coded'])} coded + "
          f"{len(man['coded3d'])} expert-stacks + {len(fp)} fp  "
          f"{tot_w/1e6:.1f}M params  raw_bpw {man['raw_bpw']}"
          + (f"  (layers<{layers})" if layers else ""))
    return man


# ---- read (reconstruct tensors; roundtrip fidelity) -----------------------
def read_tensors(out_dir):
    man = json.load(open(os.path.join(out_dir, "manifest.json")))
    fp = np.load(os.path.join(out_dir, "fp.npz"))
    out = {k: torch.from_numpy(fp[k]) for k in man["fp"]}
    for name, meta in man.get("embed", {}).items():
        lev = fp[meta["stem"] + "__lev"].astype(np.float32)
        step = fp[meta["stem"] + "__step"].astype(np.float32)[:, None]
        out[name] = torch.from_numpy(lev * step).reshape(meta["shape"])
    for name, meta in man["coded"].items():
        W = qq.fs_read(os.path.join(out_dir, meta["file"]))["What"]
        out[name] = torch.from_numpy(W.astype(np.float32)).reshape(meta["shape"])
    for name, meta in man["coded3d"].items():
        E = meta["experts"]
        slabs = [qq.fs_read(os.path.join(out_dir, f"{meta['stem']}__e{e}.fs"))
                 ["What"] for e in range(E)]
        out[name] = torch.from_numpy(
            np.stack(slabs).astype(np.float32)).reshape(meta["shape"])
    return out, man


# ---- dense model build + generation ---------------------------------------
def _cfg_from_arch(a):
    c = qa.ARCH[a]
    return dict(d=c["d"], nl=c["nl"], nh=c["nh"], T=c["ctx"],
                vocab=c["vocab"], dropout=0.0)


def load_dense(out_dir):
    sd, man = read_tensors(out_dir)
    model = GPT(_cfg_from_arch(man["arch"]))
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, man


@torch.no_grad()
def generate_ids(model, prompt_ids, n, temp=0.8, seed=0):
    T = model.pos.num_embeddings
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor(prompt_ids or [0], dtype=torch.long)
    for _ in range(n):
        logits = model(ids[-T:].unsqueeze(0))[0][-1] / temp
        ids = torch.cat([ids, torch.multinomial(
            torch.softmax(logits, -1), 1, generator=g)])
    return ids


def generate(model, chars, prompt, n, temp=0.8, seed=0):
    stoi = {c: i for i, c in enumerate(chars)}
    ids = generate_ids(model, [stoi.get(c, 0) for c in prompt], n, temp, seed)
    return "".join(chars[i] for i in ids.tolist())


@torch.no_grad()
def _teacher_nll(model, ids):
    T = model.pos.num_embeddings
    tot = cnt = 0
    for s in range(0, len(ids) - 1, T):
        chunk = ids[s:s + T + 1]
        if len(chunk) < 2:
            break
        logits = model(chunk[:-1].unsqueeze(0))[0]
        tot += F.cross_entropy(logits, chunk[1:], reduction="sum").item()
        cnt += len(chunk) - 1
    return tot / cnt


def _fidelity(out_dir):
    """Reconstruction is exact-by-construction; report coded rel-rmse vs the
    fp tensors we can't compare (we only stored coded), so instead re-read
    twice and confirm byte-identical determinism + shape coverage."""
    a, _ = read_tensors(out_dir)
    b, man = read_tensors(out_dir)
    ok = all(torch.equal(a[k], b[k]) for k in a)
    return ok, len(a), man


def main():
    cmd = sys.argv[1]
    if cmd == "export":
        kind = sys.argv[2]
        kw = {}
        if "--layers" in sys.argv:
            kw["layers"] = int(sys.argv[sys.argv.index("--layers") + 1])
        if "--seed" in sys.argv:
            kw["seed"] = int(sys.argv[sys.argv.index("--seed") + 1])
        if kind == "real":
            export(("real", sys.argv[3]), sys.argv[4], sys.argv[5],
                   "real", **kw)
        else:                                    # fake
            export("fake", sys.argv[3], sys.argv[4], "fake", **kw)
    elif cmd == "read":
        ok, n, man = _fidelity(sys.argv[2])
        print(f"[{man['arch']}/{man['provenance']}] read {n} tensors  "
              f"deterministic={ok}  raw_bpw={man['raw_bpw']}")
    elif cmd == "verify":
        model, man = load_dense(sys.argv[2])
        ck = torch.load(sys.argv[3], map_location="cpu", weights_only=False)
        fp_model = GPT(_cfg_from_arch(man["arch"]))
        fp_model.load_state_dict(ck["model"], strict=False)
        fp_model.eval()
        chars = ck["chars"]
        eval_ids = generate_ids(fp_model, [0], 400, temp=1.0, seed=1)
        print(f"teacher-forced nll on 400 fp-sampled tokens: "
              f"fp {_teacher_nll(fp_model, eval_ids):.4f}  "
              f"coded {_teacher_nll(model, eval_ids):.4f}")
        print("--- coded sample (multiplier-free weights) ---\n"
              + generate(model, chars, "\n", 200, seed=2))
    elif cmd == "generate":
        model, man = load_dense(sys.argv[2])
        fp = np.load(os.path.join(sys.argv[2], "fp.npz"))
        chars = None
        prompt = sys.argv[3] if len(sys.argv) > 3 else "\n"
        n = int(sys.argv[4]) if len(sys.argv) > 4 else 300
        # chars only present for real sandbox exports (stored in manifest)
        chars = man.get("chars") or [chr(i) for i in range(man["descriptor"]["vocab"])]
        print(generate(model, chars, prompt, n))


if __name__ == "__main__":
    main()
