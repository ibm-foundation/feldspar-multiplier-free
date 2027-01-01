"""Feldspar C0-mini codec: 48-cell (24-cell ∪ dual) x pow2 shells + zero, 4D chunks.
Nested prefix ladder L0 ⊂ L1 ⊂ L2 with truncation-as-projection (anneal = suffix truncation).
Exactness note: float codebook here; integer-exact datapath inherited from feldspar-silicon, not re-proven.
"""
import torch, itertools, math

def _vertices():
    V = []
    # 24-cell: perms of (±1,±1,0,0), norm sqrt2
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (1, -1):
                for sj in (1, -1):
                    v = [0.0] * 4; v[i] = si; v[j] = sj; V.append(v)
    axis_start = len(V)
    # dual 24-cell part A: axis orbit ±e_i (8), scaled to norm sqrt2
    s = math.sqrt(2.0)
    for i in range(4):
        for si in (1, -1):
            v = [0.0] * 4; v[i] = si * s; V.append(v)
    # dual part B: (±1,±1,±1,±1)/sqrt2 (16), norm sqrt2
    for signs in itertools.product((1, -1), repeat=4):
        V.append([x / s for x in signs])
    return torch.tensor(V, dtype=torch.float32), axis_start

VERTS, AXIS_START = _vertices()          # [48,4], all norm sqrt2
SHELLS = torch.tensor([0.5, 1.0, 2.0, 4.0])

def build_codebook():
    """Returns CB [193,4]: index 0 = zero code, then vertex v * shell s (v-major)."""
    cb = [torch.zeros(1, 4)]
    for s in SHELLS:
        cb.append(VERTS * s)
    return torch.cat(cb, 0)

CB = build_codebook()
NCODES = CB.shape[0]

def _level_masks():
    """L0: zero + 8 axis dirs @ shell 1.0 (9 codes). L1: L0 ∪ 24-cell @ shells {1,2} (57). L2: all."""
    m0 = torch.zeros(NCODES, dtype=torch.bool); m0[0] = True
    sh1 = 1 + 1 * 48   # start of shell-1.0 block
    m0[sh1 + AXIS_START: sh1 + AXIS_START + 8] = True
    m1 = m0.clone()
    for sblock in (1, 2):  # shells 1.0 and 2.0
        st = 1 + sblock * 48
        m1[st: st + 24] = True  # 24-cell vertices are first 24
    m2 = torch.ones(NCODES, dtype=torch.bool)
    return [m0, m1, m2]

LEVEL_MASKS = _level_masks()

def _ancestors():
    """Truncation projections: for each code, nearest code in each coarser level (Euclidean)."""
    anc = []
    for m in LEVEL_MASKS:
        idx = torch.nonzero(m).squeeze(1)
        d = torch.cdist(CB, CB[idx])
        anc.append(idx[d.argmin(1)])
    return torch.stack(anc)  # [3, NCODES]

ANCESTOR = _ancestors()

def truncate(codes, level):
    return ANCESTOR[level][codes]

def assign(x, level=2):
    """Nearest-code assignment of chunks x [N,4] within level mask."""
    idx = torch.nonzero(LEVEL_MASKS[level]).squeeze(1)
    d = torch.cdist(x, CB[idx])
    return idx[d.argmin(1)]

def bits_per_weight():
    return math.log2(NCODES) / 4.0
