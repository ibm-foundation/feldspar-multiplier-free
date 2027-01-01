#!/usr/bin/env python3
"""outlier-survey-001 attention branch: does a head-dim Hadamard rotation of
q and k (QK-invariant; adds and sign flips only) remove the angular
concentration that step 0 measured (top-1 dim carries 37-47 % of a head
vector's energy on muP dense) and thereby cut the cost of coding K (and
Q) per (position, head) vector in the codec (spec §8.3 KV format)?

Weights are left in fp32 (isolates the attention-operand effect from
weight coding; the interaction is a later step). Per arm, at every layer
and every attention call, the post-RoPE k (per KV head) and optionally q
(per head) are (a) rotated by the normalized Sylvester Hadamard H_D
(orthogonal, symmetric; for D=64 the 1/sqrt(D) is a shift, so the
rotation is exactly adds+shifts), (b) coded per vector at rate class RC:
per-vector exponent from the same 5-entry menu the 008 harness uses,
per-4-chunk codeword by exact argmin (fspec3 codebook), decoded, and
(c) used in the ordinary eager attention (fp32 softmax, V untouched — the
survey found V tame). Scores are invariant to H when nothing is coded, so
every difference between an arm and its H twin is the coding error.

Arms (AH_ARMS, comma list): fp | K_<RC> | K_<RC>_H | QK_<RC> | QK_<RC>_H
with RC in {C0, C1, C2, C3, C4}, or int4 / int8 (per-vector asymmetric
min-max integer KV-cache CONTROL, fp32 scale+zero per vector; not a codec
artifact), or B<lo>-<hi> (G7 probe: C4 codewords restricted to radius
[lo, hi], magnitude once per vector as fp16 — see band_vals). Reported per arm: nll/tok over the
eval windows (per-window kept for PAIRED reads), and for the K-coded
arms the K error decomposition per layer: RMS angle (degrees) between
coded and true head vectors, angular fraction of the error energy
(component orthogonal to the true vector), and the same per 4-block
(G7's unit) — averaged over layers, worst layer reported.

Multiplier-free note: H_D is ±2^-3 for D=64 (exact); for other D the
1/D normalization is folded into `scaling` (both q and k get the
UNNORMALIZED ±1 Hadamard, scores × 1/D) so no non-pow2 multiply exists.

Env: AH_MODEL, AH_IDS (fixture with 'eval'), AH_ARMS, AH_OUT, AH_CTX (512),
AH_EVAL_TOKENS (16384). One GPU.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

REPO = os.environ.get("P2_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
from fspec3.fastenc import _codebook  # noqa: E402

DEV = "cuda"
MODEL = os.environ["AH_MODEL"]
IDS = os.environ["AH_IDS"]
ARMS = os.environ.get("AH_ARMS", "fp,K_C0,K_C0_H,K_C1,K_C1_H,K_C2,K_C2_H,QK_C0,QK_C0_H,QK_C2,QK_C2_H").split(",")
OUT = os.environ.get("AH_OUT", ".")
CTX = int(os.environ.get("AH_CTX", "512"))
EVAL_TOKENS = int(os.environ.get("AH_EVAL_TOKENS", "16384"))
os.makedirs(OUT, exist_ok=True)
tag = MODEL.rstrip("/").replace("/", "-")

EVAL = np.load(IDS)["eval"][:EVAL_TOKENS].astype(np.int64)

_VALS = {}


def vals_of(rc):
    if rc not in _VALS:
        v, _, _, _ = _codebook(rc, 0)
        _VALS[rc] = torch.tensor(v, device=DEV, dtype=torch.float32)
    return _VALS[rc]


def code_rows(W, rc, e_menu=(-3, -2, -1, 0, 1)):
    """Exact argmin encode of (R, C) rows (008 harness's code_rows): per-row
    e over the declared menu, per-chunk symbol from the rc codebook."""
    vals = vals_of(rc)
    R, C = W.shape
    n = C // 4
    n2 = (vals * vals).sum(1)
    out = torch.empty_like(W)
    blk = max(1, (1 << 27) // (n * len(vals)))
    for r0 in range(0, R, blk):
        Wb = W[r0:r0 + blk]
        Rb = len(Wb)
        rms = Wb.pow(2).mean(1).sqrt().clamp_min(1e-30)
        e0 = torch.round(torch.log2(rms))
        z = Wb.reshape(Rb, n, 4)
        best_cost = torch.full((Rb,), float("inf"), device=DEV)
        best_dec = torch.empty_like(Wb)
        for de in e_menu:
            scale = torch.ldexp(torch.ones_like(e0), (e0 + de).int()).clamp(2.0 ** -30, 2.0 ** 30)
            zz = z / scale[:, None, None]
            cost = n2[None, None, :] - 2.0 * torch.einsum("rnc,kc->rnk", zz, vals)
            idx = cost.argmin(2)
            dec = (vals[idx] * scale[:, None, None]).reshape(Rb, C)
            c = (dec - Wb).pow(2).sum(1)
            better = c < best_cost
            best_cost = torch.where(better, c, best_cost)
            best_dec[better] = dec[better]
        out[r0:r0 + blk] = best_dec
    return out


_BAND = {}


def band_vals(lo, hi):
    """G7 probe — a near-angle-only class built as a §7 support restriction of
    the C4 codebook: only codewords with radius in [lo, hi] (row-scale
    units). Magnitude is carried ONCE per vector (fp16 scale that maps the
    vector's RMS chunk norm to the band centre), so the codeword bits go to
    direction; the residual per-chunk radius variation inside the vector
    becomes radial error (small after the Hadamard, large without it).
    Rate = log2(#points)/4 per weight + 16/D per vector, an IDEAL support-
    aware rate (the v4.2 serialization does not exploit support
    restriction; labelled as such)."""
    key = (lo, hi)
    if key not in _BAND:
        v, _, _, _ = _codebook("C4", 0)
        r = np.sqrt((v ** 2).sum(1))
        keep = (r >= lo) & (r <= hi)
        _BAND[key] = (torch.tensor(v[keep], device=DEV, dtype=torch.float32), int(keep.sum()))
    return _BAND[key]


def band_rows(W, lo, hi):
    vals, _ = band_vals(lo, hi)
    R, C = W.shape
    n = C // 4
    z = W.reshape(R, n, 4)
    rms_chunk = z.norm(dim=2).pow(2).mean(1).sqrt().clamp_min(1e-30)   # (R,)
    scale = (rms_chunk / (0.5 * (lo + hi))).to(torch.float16).float()  # fp16 magnitude, once per vector
    n2 = (vals * vals).sum(1)
    out = torch.empty_like(W)
    blk = max(1, (1 << 27) // (n * len(vals)))
    for r0 in range(0, R, blk):
        zz = z[r0:r0 + blk] / scale[r0:r0 + blk, None, None]
        cost = n2[None, None, :] - 2.0 * torch.einsum("rnc,kc->rnk", zz, vals)
        idx = cost.argmin(2)
        out[r0:r0 + blk] = (vals[idx] * scale[r0:r0 + blk, None, None]).reshape(-1, C)
    return out


def int_rows(W, bits):
    """Integer KV-cache control: per-row (= per position, head vector)
    asymmetric min-max uniform quantization, fp32 scale+zero per row —
    the textbook per-token-per-head int KV cache. Not a codec artifact."""
    lo = W.amin(1, keepdim=True); hi = W.amax(1, keepdim=True)
    q = (2 ** bits) - 1
    scale = ((hi - lo) / q).clamp_min(1e-12)
    return torch.round((W - lo) / scale).clamp(0, q) * scale + lo


def hadamard(D):
    """Sylvester Hadamard H_D with entries ±1 (D a power of two)."""
    assert D & (D - 1) == 0, f"head_dim {D} is not a power of two"
    H = torch.ones(1, 1)
    while H.shape[0] < D:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H.to(DEV)


# ---- error accounting -------------------------------------------------------
ERR = {}   # layer -> accumulators


def err_acc(li, true, dec):
    """true, dec: (N, D) per (position, head) vectors. Accumulate vector-level
    and 4-block-level angle^2 and angular/radial error energies."""
    e = dec - true
    tn = true.norm(dim=1).clamp_min(1e-30)
    rad = ((e * true).sum(1) / tn)                              # signed radial component
    ang_en = (e.pow(2).sum(1) - rad ** 2).clamp_min(0)
    cosang = ((dec * true).sum(1) / (dec.norm(dim=1).clamp_min(1e-30) * tn)).clamp(-1, 1)
    ang2 = torch.acos(cosang).pow(2)
    # per 4-block
    tb = true.reshape(-1, 4); db = dec.reshape(-1, 4); eb = db - tb
    tbn = tb.norm(dim=1).clamp_min(1e-30)
    radb = (eb * tb).sum(1) / tbn
    angb_en = (eb.pow(2).sum(1) - radb ** 2).clamp_min(0)
    cosb = ((db * tb).sum(1) / (db.norm(dim=1).clamp_min(1e-30) * tbn)).clamp(-1, 1)
    ang2b = torch.acos(cosb).pow(2)
    a = ERR.setdefault(li, {"n": 0, "ang2": 0.0, "err": 0.0, "ang_en": 0.0, "sig": 0.0,
                            "nb": 0, "ang2b": 0.0, "errb": 0.0, "angb_en": 0.0})
    a["n"] += true.shape[0]; a["ang2"] += float(ang2.sum()); a["err"] += float(e.pow(2).sum())
    a["ang_en"] += float(ang_en.sum()); a["sig"] += float(true.pow(2).sum())
    a["nb"] += tb.shape[0]; a["ang2b"] += float(ang2b.sum()); a["errb"] += float(eb.pow(2).sum())
    a["angb_en"] += float(angb_en.sum())


def err_summary():
    rows = []
    for li in sorted(ERR):
        a = ERR[li]
        rows.append({"layer": li, "rms_angle_deg": math.degrees(math.sqrt(a["ang2"] / a["n"])),
                     "angular_frac": a["ang_en"] / max(a["err"], 1e-30),
                     "rel_err": math.sqrt(a["err"] / max(a["sig"], 1e-30)),
                     "rms_angle_deg_4blk": math.degrees(math.sqrt(a["ang2b"] / a["nb"])),
                     "angular_frac_4blk": a["angb_en"] / max(a["errb"], 1e-30)})
    keys = [k for k in rows[0] if k != "layer"]
    return {"per_layer": rows,
            "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
            "worst": {k: float(np.max([r[k] for r in rows])) for k in keys}}


# ---- attention patch ----------------------------------------------------------
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402
from transformers.models.mup.modeling_mup import repeat_kv  # noqa: E402

CFG = {"code_k": False, "code_q": False, "rc": "C2", "had": False, "H": None, "acc": False}


def coded_heads(x, rc, li, acc):
    B, Hh, T, D = x.shape
    flat = x.permute(0, 2, 1, 3).reshape(B * T * Hh, D).float()
    if rc.startswith("int"):
        dec = int_rows(flat, int(rc[3:]))
    elif rc.startswith("B"):
        lo, hi = (float(x) for x in rc[1:].split("-"))
        dec = band_rows(flat, lo, hi)
    else:
        dec = code_rows(flat, rc)
    if acc:
        err_acc(li, flat, dec)
    return dec.reshape(B, T, Hh, D).permute(0, 2, 1, 3).to(x.dtype)


def fcs_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    li = module.layer_idx
    if CFG["had"]:
        H = CFG["H"]                                        # (D, D), ±1
        D = query.shape[-1]
        query = query @ H
        key = key @ H
        scaling = scaling / D                               # (Hq)·(Hk) = D q·k
    if CFG["code_k"]:
        key = coded_heads(key, CFG["rc"], li, CFG["acc"])
    if CFG["code_q"]:
        query = coded_heads(query, CFG["rc"], li, False)
    ks = repeat_kv(key, module.num_key_value_groups)
    vs = repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, ks.transpose(2, 3)) * scaling
    if attention_mask is None:
        Tq, Tk = w.shape[-2], w.shape[-1]
        causal = torch.ones(Tq, Tk, dtype=torch.bool, device=w.device).tril(Tk - Tq)
        w = w.masked_fill(~causal, torch.finfo(w.dtype).min)
    elif attention_mask.dtype == torch.bool:
        w = w.masked_fill(~attention_mask, torch.finfo(w.dtype).min)
    else:
        w = w + attention_mask
    w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(w, vs).transpose(1, 2).contiguous()
    return out, w


ALL_ATTENTION_FUNCTIONS["fcs_hadamard_ab"] = fcs_attn
# transformers builds the causal mask per registered attention-implementation
# NAME; an attention function without a mask registration receives
# attention_mask=None and the model sees the future (first launch of this
# script: fp nll 0.29 instead of 2.31). Register the eager mask under our
# name AND fall back to an explicit causal mask inside fcs_attn.
try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
    ALL_MASK_ATTENTION_FUNCTIONS.register("fcs_hadamard_ab", eager_mask)
except Exception as ex:   # older transformers: no registry; the fallback below covers it
    print(f"mask registry unavailable ({ex}); using the in-function causal mask", flush=True)


def nll(model, ids):
    tot, n, per = 0.0, 0, []
    with torch.no_grad():
        for i in range(0, len(ids) - CTX, CTX):
            w = torch.tensor(ids[i:i + CTX], device=DEV)[None]
            out = model(w, labels=w)
            tot += float(out.loss) * (CTX - 1); n += CTX - 1
            per.append(float(out.loss))
    return tot / n, per


def main():
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").to(DEV).eval()
    D = model.config.hidden_size // model.config.num_attention_heads
    CFG["H"] = hadamard(D)
    try:
        model.set_attn_implementation("fcs_hadamard_ab")
    except Exception:
        model.config._attn_implementation = "fcs_hadamard_ab"
    print(f"loaded {MODEL} fp32 D={D} in {time.time()-t0:.0f}s; arms {ARMS}", flush=True)
    results = {"model": MODEL, "D": D, "ctx": CTX, "arms": {}}
    for arm in ARMS:
        parts = arm.split("_")
        CFG["code_k"] = parts[0] in ("K", "QK")
        CFG["code_q"] = parts[0] == "QK"
        CFG["rc"] = parts[1] if len(parts) > 1 else "C2"
        CFG["had"] = parts[-1] == "H"
        CFG["acc"] = CFG["code_k"]
        ERR.clear()
        ta = time.time()
        m, per = nll(model, EVAL)
        rec = {"nll": m, "per_window": per, "sem": float(np.std(per, ddof=1) / len(per) ** 0.5)}
        line = f"{arm:10s} nll/tok = {m:.4f}  (s.e.m. {rec['sem']:.4f} over {len(per)} windows)"
        if CFG["rc"].startswith("B"):
            lo, hi = (float(x) for x in CFG["rc"][1:].split("-"))
            _, npts = band_vals(lo, hi)
            rec["band_points"] = npts
            rec["ideal_bits_per_weight"] = math.log2(npts) / 4 + 16.0 / D
            line += f"  [band {npts} pts, ideal {rec['ideal_bits_per_weight']:.2f} b/w incl. fp16 scale]"
        if CFG["code_k"]:
            rec["k_error"] = err_summary()
            e = rec["k_error"]
            line += (f"  K-err: angle {e['mean']['rms_angle_deg']:.1f}° (worst {e['worst']['rms_angle_deg']:.1f}°) "
                     f"angular-frac {e['mean']['angular_frac']:.2f}  4blk angle {e['mean']['rms_angle_deg_4blk']:.1f}° "
                     f"angular-frac {e['mean']['angular_frac_4blk']:.2f}  rel-err {e['mean']['rel_err']:.3f}")
        print(line + f"  [{time.time()-ta:.0f}s]", flush=True)
        results["arms"][arm] = rec
        if arm == "fp" and os.environ.get("AH_FP_REF"):
            ref = float(os.environ["AH_FP_REF"])
            assert abs(m - ref) < 0.01, f"fp arm {m:.4f} != harness reference {ref:.4f}: attention path is NOT faithful (mask?)"
        json.dump(results, open(os.path.join(OUT, f"attn_hadamard_ab_{tag}.json"), "w"), indent=1)
    if "fp" in results["arms"]:
        fp = results["arms"]["fp"]["per_window"]
        print("\nPAIRED vs fp (delta ± s.e.m.):")
        for arm, r in results["arms"].items():
            d = [a - b for a, b in zip(r["per_window"], fp)]
            print(f"  {arm:10s} {np.mean(d):+.4f} ± {np.std(d, ddof=1)/len(d)**0.5:.4f}")
        print("\nPAIRED H vs no-H:")
        for arm, r in results["arms"].items():
            if arm.endswith("_H") and arm[:-2] in results["arms"]:
                d = [a - b for a, b in zip(r["per_window"], results["arms"][arm[:-2]]["per_window"])]
                print(f"  {arm:10s} - {arm[:-2]:8s} {np.mean(d):+.4f} ± {np.std(d, ddof=1)/len(d)**0.5:.4f}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
