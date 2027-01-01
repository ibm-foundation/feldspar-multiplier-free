"""Truncation probe (deep-qat 003 follow-on, David 2026-08-21): is a
QAT-trained high-rate artifact still good after per-chunk rate demotion?

Reads a C2-matmul exact-profile container (the banked qat30-A2 artifact),
demotes every matmul chunk C2 -> C1 two ways, and evals both through the
float64 profile mirror (same slice/protocol as the QAT harness, verified
all day against artifact numbers at 4dp):

  trunc   — spec §6 suffix truncation: drop the finest tail digit
            (value_d drop=1). Exact-value-matched into the C1 book (the
            β-algebra maps t=0 -> t=1 same octave, t=1 -> t=0 octave+1;
            octave-overflow falls back to nearest).
  nearest — round: argmin over the C1 book of the FULL C2 value.

Embeds/head (wte/wpe/embed_tokens/lm_head) and any non-C2 row pass through
unchanged, matching the prof1 config (matmuls C1, embeds C2, head C4).
EVAL-ONLY: the numbers decide whether allocate-after-QAT lives; containers
are serialized by a follow-up run only if it wins. Payload rate delta is
the C2->C1 class step (-2 bits/chunk = -0.5 bpw on the matmuls).

Env: TP_CONTAINER (the artifact), TP_REPO. 1 GPU; ~90 min (single parse).
"""
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.environ.get("TP_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
sys.path.insert(0, os.path.join(REPO, "tools", "exact"))

from fspec3.container import iter_coded, read_side          # noqa: E402
from fspec3.fastenc import _codebook                        # noqa: E402
from fspec3.codeword import value_d, ZERO                   # noqa: E402
from fspec3.encode import RowEncoding                       # noqa: E402
from fspec3.fastenc import decode_tensor_mixed              # noqa: E402
from profile_torch import ProfileTorch                      # noqa: E402

CONTAINER = os.environ["TP_CONTAINER"]
DEV = "cuda"
CTX = 512
EMBED_KEYS = ("wte", "wpe", "embed_tokens", "lm_head")


def build_maps(menu):
    """C2-book index -> (trunc C1 index, nearest C1 index)."""
    vals2, syms2, _, _ = _codebook("C2", menu)
    vals1, syms1, _, _ = _codebook("C1", menu)
    v2, v1 = np.asarray(vals2), np.asarray(vals1)
    # nearest: round the full C2 value to the C1 book
    d = ((v2[:, None, :] - v1[None, :, :]) ** 2).sum(2)
    Mn = d.argmin(1)
    # trunc: spec §6 drop=1 value, exact-matched into the C1 book
    key1 = {tuple(np.round(v1[i], 9)): i for i in range(len(v1))}
    Mt = np.empty(len(v2), np.int64)
    n_exact = 0
    for i, (o, cw) in enumerate(syms2):
        if cw is ZERO:
            tv = np.zeros(4)
        else:
            tv = np.asarray(value_d(cw, drop=1), dtype=np.float64) / 2.0 * (2.0 ** o)
        j = key1.get(tuple(np.round(tv, 9)))
        if j is None:                       # octave overflow etc.: nearest to the truncated value
            j = int(((v1 - tv) ** 2).sum(1).argmin())
        else:
            n_exact += 1
        Mt[i] = j
    print(f"maps: {len(v2)} C2 codes -> C1 {len(v1)}; trunc exact-matched {n_exact} "
          f"({100.0*n_exact/len(v2):.1f}%), rest nearest-of-truncated", flush=True)
    return Mt, Mn, syms1


def main():
    t0 = time.time()
    side_c = read_side(CONTAINER)
    arch = json.load(open(os.path.join(CONTAINER, "arch.json")))
    maps = {}                               # menu -> (Mt, Mn, syms1, index2)
    params_t, params_n = {}, {}
    for name, rows, rc, menu in iter_coded(CONTAINER):
        passthrough = name in EMBED_KEYS or rc != "C2"
        if passthrough:
            Wd = decode_tensor_mixed(rows, rc, menu)
        else:
            if menu not in maps:
                Mt, Mn, syms1 = build_maps(menu)
                _, syms2, _, _ = _codebook("C2", menu)
                index2 = {s: i for i, s in enumerate(syms2)}
                maps[menu] = (Mt, Mn, syms1, index2)
            Mt, Mn, syms1, index2 = maps[menu]
            rows_t, rows_n = [], []
            for r in rows:
                ii = [index2[s] for s in r.syms]
                rows_t.append(RowEncoding(e=r.e, syms=[syms1[Mt[i]] for i in ii], rc=None))
                rows_n.append(RowEncoding(e=r.e, syms=[syms1[Mn[i]] for i in ii], rc=None))
            Wd_t = decode_tensor_mixed(rows_t, "C1", menu)
            Wd_n = decode_tensor_mixed(rows_n, "C1", menu)
        del rows
        perm = side_c.i32.get(f"{name}.perm")
        def unperm(W):
            if perm is None:
                return W
            Wu = np.empty_like(W)
            Wu[:, perm.astype(np.int64)] = W
            return Wu
        if passthrough:
            W = unperm(Wd)
            params_t[name] = torch.tensor(W, dtype=torch.float64)
            params_n[name] = params_t[name]          # shared, unchanged
        else:
            params_t[name] = torch.tensor(unperm(Wd_t), dtype=torch.float64)
            params_n[name] = torch.tensor(unperm(Wd_n), dtype=torch.float64)
        if len(params_t) % 40 == 0:
            print(f"[{time.time()-t0:.0f}s] {len(params_t)} tensors mapped+decoded", flush=True)
    print(f"[{time.time()-t0:.0f}s] all tensors done", flush=True)

    side = {k: torch.tensor(np.asarray(v, dtype=np.float64), dtype=torch.float64, device=DEV)
            for k, v in side_c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    ids = np.load(os.path.join(REPO, "tools", "fixtures", "token_ids_mup_train.npz"))["eval"][:16384].astype(np.int64)
    mirror = ProfileTorch(arch, DEV)

    for tag, cpu_params in (("trunc", params_t), ("nearest", params_n)):
        params = {k: v.to(DEV) for k, v in cpu_params.items()}
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(ids) - CTX, CTX):
                seq = torch.tensor(ids[i:i + CTX], device=DEV)
                tot += float(mirror.nll(params, side, seq)) * (CTX - 1)
                n += CTX - 1
        del params
        torch.cuda.empty_cache()
        print(f"RESULT {tag}: nll/tok = {tot/n:.4f}  delta_fp = {tot/n - 2.3071:+.4f}  "
              f"[C2->C1 matmuls, embeds/head unchanged; eval-only, {time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
