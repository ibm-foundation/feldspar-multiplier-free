#!/usr/bin/env python3
"""007 — QAT from a serialized PTQ container, rate structure frozen.

Two modes (P7_MODE):
  ste   — shadow fp weights, straight-through projection each forward
          (exact per-chunk argmin onto the row's frozen class at the
          frozen e); AdamW on shadows + fp sidecars.
  metro — Metropolis drift entirely in-codec: state is the symbol
          indices; paired-minibatch accept/reject of batched nearest-
          neighbor codeword moves under an annealed temperature.
  drift — the flow drift engine (flow/DRIFT-ENGINE-SPEC.md, v2 semantics)
          on fspec3 state: sigma-delta displacement accumulator D per
          chunk (float, v2), fed kappa*pitch*g/rms from the gradient at the
          dequant point; proposals = nearest codeword to w + D for the
          chunks with |D| >= P7_DRIFT_THETA*pitch, top P7_MOVE_FRAC by
          gain; exact-eval Metropolis commit (beta geometric P7_BETA0 ->
          P7_BETA1, halving retries); D -= realized displacement; heal set
          (every non-coded fp param) by AdamW. Weights are ALWAYS on the
          codebook: no projection, every eval is a valid container.
  fp    — the FP TWIN: same data/steps/eval, plain AdamW on the fp32
          model (container ignored). The yardstick for domain adaptation.

Serve path == train path (decode -> fp32 torch forward, X1-declared),
so this is serving-faithful within the artifact's declared scope.
Step-0 eval must reproduce the container's artifact number.
Best-to-date is printed at every eval; the container is re-serialized
on every new best.
"""
import math
import os
import sys
import time

import numpy as np
import torch
import hashlib as _hashlib_names   # for the bounded-name helpers below (module-level hashlib may be imported later)


def _short_name(base, keep=120):
    """Bounded artifact basename. Chain segments accrete '-007-ste-from-<parent>'
    per generation and overflowed NAME_MAX (255) at depth 6 (job 1646209,
    2026-09-14: OSError File name too long at the qatcache path). Names that
    fit stay verbatim; longer ones keep a prefix + sha8 of the full name
    (lineage stays in the container's provenance record and the job logs).
    Re-applying per generation bounds the tag at ~180 chars."""
    if len(base) <= keep:
        return base
    return base[:keep] + "-" + _hashlib_names.sha256(base.encode()).hexdigest()[:8]


def _cache_base(container):
    """qatcache basename for a container dir: the full name when
    '<name>.qatcache-<16hex>.npz' fits NAME_MAX (existing caches stay valid),
    else the bounded name. training_bridge mirrors this rule."""
    b = os.path.basename(os.path.normpath(container))
    return b if len(b) + 27 <= 255 else _short_name(b)

REPO = os.environ.get("P7_REPO",
                      "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))

from fspec3.container import (iter_coded, read_side,          # noqa: E402
                              write_container)
from fspec3.encode import RowEncoding                         # noqa: E402
from fspec3.fastenc import _codebook                          # noqa: E402

DEV = os.environ.get("P7_DEV", "cuda")
MODE = os.environ.get("P7_MODE", "ste")
# P7_FORWARD=profile (2026-08-18): train and evaluate through the EXACT-PROFILE
# forward's torch mirror (tools/exact/profile_torch.py: folded weights, base-2
# softmax, exact-SiLU form, pinned Newton reciprocal/rsqrt with STE through
# their truncations, rotors or the rope table) instead of the HF fp32 forward
# — so QAT sees the served model. Requires an EXACT-PROFILE container
# (arch.json with a "profile" block, e.g. gpu_ptq_search P2_PROFILE=1).
# "hf" = the previous behaviour (fp32 torch forward: base-e softmax, torch
# SiLU/RMSNorm — NOT the served model under the profile).
FORWARD = os.environ.get("P7_FORWARD", "hf")
MODEL = os.environ.get("P7_MODEL", "gpt2")
CONTAINER = os.environ["P7_CONTAINER"]
STEPS = int(os.environ.get("P7_STEPS", "20000"))
LR = float(os.environ.get("P7_LR", "5e-5"))
CLIP = float(os.environ.get("P7_CLIP", "1.0"))     # global grad-norm clip; 0 disables
WARMUP = int(os.environ.get("P7_WARMUP", "0"))     # linear lr warmup steps; 0 disables
KD_DIR = os.environ.get("P7_KD", "")               # teacher soft-target dir (tools/qat/teacher_logits.py); "" = off
KD_ALPHA = float(os.environ.get("P7_KD_ALPHA", "1.0"))  # loss = (1-a)*CE + a*KL(teacher||student)
KD_LIVE = os.environ.get("P7_KD_LIVE", "0") == "1"
TRAIN_HEAD = os.environ.get("P7_TRAIN_HEAD", "0") == "1"  # lm_head trains as a coded shadow (C4) instead of frozen passthrough (D12 suspect 2)  # in-loop bf16 teacher, FULL-vocab KL (no top-K truncation, no window cap; D12 suspect 3)
KD_TAU = float(os.environ.get("P7_KD_TAU", "1.0"))      # only tau=1 implemented (truncated-support KL is exact there)
DECAY = os.environ.get("P7_DECAY", "none")         # lr schedule after warmup: none | cosine (to 0 at STEPS) | exp (geometric to FLOOR*LR)
DECAY_FLOOR = float(os.environ.get("P7_DECAY_FLOOR", "1e-3"))  # exp: final lr ratio; equal time per lr OCTAVE (the SA-pure cooling)
E_RESEARCH = int(os.environ.get("P7_E_RESEARCH", "0"))
assert E_RESEARCH == 0 or MODE == "ste", \
    "P7_E_RESEARCH is ste-only: other coded modes lack the pre-serialize re-projection (snug review)"  # every K steps re-search each row's scale exponent
                                                        # against the current shadows (BitNet lesson: scales
                                                        # adapt during training; 0 = frozen, the prior behavior).
                                                        # Rate-invariant by construction (e is a header field).
                                                   # the anneal test: lr ~ temperature over the code lattice;
                                                   # constant lr orbits (code churn), decay freezes (settle)
BATCH = int(os.environ.get("P7_BATCH", "8"))
CTX = int(os.environ.get("P7_CTX", "512"))
EVAL_EVERY = int(os.environ.get("P7_EVAL_EVERY", "1000"))
EVAL_TOKENS = int(os.environ.get("P7_EVAL_TOKENS", "16384"))
M_CHUNKS = int(os.environ.get("P7_M", "32768"))
KAPPA = float(os.environ.get("P7_KAPPA", "0.125"))          # drift: increment = kappa*pitch*g/rms (flow operating point)
MOVE_FRAC = float(os.environ.get("P7_MOVE_FRAC", "0.05"))   # drift: max fraction of chunks moved per pass
DRIFT_THETA = float(os.environ.get("P7_DRIFT_THETA", "0.5"))  # drift: only chunks with |D| >= theta*pitch are candidates (argmin cost)
CLAMP_MULT = float(os.environ.get("P7_CLAMP", "2.0"))       # drift: |D| <= clamp*pitch
BETA0 = float(os.environ.get("P7_BETA0", "100"))
BETA1 = float(os.environ.get("P7_BETA1", "2000"))
RETRIES = int(os.environ.get("P7_RETRIES", "4"))
PROPOSE = os.environ.get("P7_PROPOSE", "stencil")   # drift: stencil (86-offset adjacency alphabet, tools/qat/stencil.py) | argmin (full-book search)
ADAPT_BUDGET = os.environ.get("P7_ADAPT_BUDGET", "1") == "1"
BUDGET_CAP = float(os.environ.get("P7_BUDGET_CAP", "0.01"))
TEST_BATCHES = int(os.environ.get("P7_TEST_BATCHES", "1"))   # drift: fresh batches averaged for the Metropolis dE (noise ~ 1/sqrt(k))
ROW_MOVES = os.environ.get("P7_ROW_MOVES", "0") == "1"       # drift: row-exponent +-1 moves (flow propose_scales): rescale a whole row, all chunks at once   # drift: adaptive budget ceiling as a fraction of chunks per pass   # drift: accept-rate-targeted move budget (grow x1.25 on first-try accept, shrink to the accepted size on retry)
T0 = float(os.environ.get("P7_T0", "3e-3"))
TMIN = float(os.environ.get("P7_TMIN", "1e-5"))
OUT = os.environ.get("P7_OUT", ".")
SEED = int(os.environ.get("P7_SEED", "7"))

IDS = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "fixtures", os.environ.get("P7_IDS",
                                          "token_ids_train_gpt2.npz")))
TRAIN = IDS["train"].astype(np.int64)
EVAL = IDS["eval"][:EVAL_TOKENS].astype(np.int64)

torch.manual_seed(SEED)
np.random.seed(SEED)


def arch_root(model):
    return model.transformer if hasattr(model, "transformer") \
        else model.model


def param_of(model, key):
    # the untied head hangs off the top-level model (audit 2026-08-15)
    mod = model if key.split(".")[0] == "lm_head" else arch_root(model)
    for part in key.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod if torch.is_tensor(mod) else mod.weight


def module_of(model, name):
    # untied head hangs off the top-level model, like param_of
    mod = model if name.split(".")[0] == "lm_head" else arch_root(model)
    for part in name.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def nll(model, ids):
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - CTX, CTX):
            w = torch.tensor(ids[i:i + CTX], device=DEV)[None]
            out = model(w, labels=w)
            tot += float(out.loss) * (CTX - 1)
            n += CTX - 1
    return tot / n


MENU_OVERRIDE = os.environ.get("P7_MENU", "")   # spec §7 menu id for the projector (deep-qat 003 arm B): the
                                                # support-restricted-QAT translation of the 0.8M Track T recipe.
                                                # "" = the container's menu (no restriction).


IDX_DEV = "cpu" if os.environ.get("P7_MODE", "ste") == "ste" else None
# ^ symbol-index home. In STE mode st.idx (int64, R x n — 6.3 GB at 3.66B
# params) is only WRITTEN at re-projection (every PROJECT_EVERY forwards)
# and READ at decode/serialize, so it lives on CPU: smoke6 OOMed in the
# forward at 77.3 GB resident and this is the largest semantics-free cut.
# metro/drift mutate idx per move — those keep it on the GPU (None = DEV).


def gpumem(tag):
    """Greppable GPU-memory marker (rank 0): allocated + high-water mark."""
    a = torch.cuda.memory_allocated() / 2**30
    m = torch.cuda.max_memory_allocated() / 2**30
    print(f"  [mem] {tag}: {a:.1f} GB allocated, {m:.1f} GB peak", flush=True)


def _parse_one_coded(job):
    """Pool worker for the parallel first-parse: one tensor's stream file
    -> compact arrays (the decode-cache representation)."""
    container, rel, name = job
    from fspec3.stream import read_fs3
    with open(os.path.join(container, rel), "rb") as fh:
        rows, rc_name, menu, _ = read_fs3(fh.read())
    e_np, cls_np, idx_np = _rows_to_arrays(rows, rc_name, menu)
    return name, e_np, cls_np, idx_np, rc_name, int(menu)


def _rows_to_arrays(rows, rc_name, menu):
    """Parsed-rows -> (e int8[R], cls uint8[R], idx int32[R,n]): container-
    frame symbol indices into each row's own class book. The full coded state
    of a tensor in ~9 bytes/chunk — what the decode cache stores."""
    from fspec3.stream import CLASS_IDS
    R, n = len(rows), len(rows[0].syms)
    e = np.empty(R, np.int8)
    cls = np.empty(R, np.uint8)
    idx = np.empty((R, n), np.int32)
    inds = {}
    for r, row in enumerate(rows):
        cn = row.rc or rc_name
        e[r] = row.e
        cls[r] = CLASS_IDS[cn]
        ind = inds.get(cn)
        if ind is None:
            ind = {s: i for i, s in enumerate(_codebook(cn, menu)[1])}
            inds[cn] = ind
        idx[r] = [ind[s] for s in row.syms]
    return e, cls, idx


def _table_from_arrays(e_np, cls_np, idx_np, menu):
    """Decode an embed/head table from cached arrays (float32 on DEV);
    equals decode_tensor on the parsed rows."""
    from fspec3.stream import CLASS_IDS
    _cname = {v: k for k, v in CLASS_IDS.items()}
    R, n = idx_np.shape
    W = torch.zeros(R, n * 4, device=DEV)
    for cid in np.unique(cls_np):
        cn = _cname[int(cid)]
        vals_np, _, _, _ = _codebook(cn, menu)
        rsel = np.nonzero(cls_np == cid)[0]
        v = torch.tensor(vals_np, device=DEV, dtype=torch.float32)
        ii = torch.tensor(idx_np[rsel].astype(np.int64), device=DEV)
        sc = torch.tensor(2.0 ** e_np[rsel].astype(np.float64), device=DEV).float()
        W[torch.tensor(rsel, device=DEV)] = (v[ii] * sc[:, None, None]).reshape(len(rsel), -1)
    return W


class TensorState:
    """Frozen rate structure + codebooks + frame maps for one tensor."""

    def __init__(self, name, mod, rows, rc_name, menu, perm, arrays=None):
        # arrays: (e int8[R], cls uint8[R], idx int32[R,n]) from the decode
        # cache — container-frame; skips the rows parse entirely.
        self.name, self.mod = name, mod
        self.rc_name, self.menu = rc_name, menu
        self.n_remapped = 0                    # chunks moved by the step-0 menu projection (support-arm init cost)
        if MENU_OVERRIDE != "" and int(MENU_OVERRIDE) != menu:
            from fspec3.rateclass import MENUS
            assert int(MENU_OVERRIDE) in MENUS, f"P7_MENU={MENU_OVERRIDE} not a spec §7 menu"
            self.menu = int(MENU_OVERRIDE)     # serialized artifact declares the projector menu (§7 sub-menu, structural)
        w = mod.weight
        # (in,out) Conv1D vs (out,in) Linear — decided by CLASS, not shape:
        # gpt2's square 768x768 attn.c_proj defeated the shape test (found
        # 2026-08-16: init nll 8.26 vs artifact 3.64)
        try:
            from transformers.pytorch_utils import Conv1D as _Conv1D
        except Exception:                      # older transformers
            from transformers.modeling_utils import Conv1D as _Conv1D
        self.conv1d = isinstance(mod, _Conv1D)
        _R = len(arrays[0]) if arrays is not None else len(rows)
        assert (w.shape[1] if self.conv1d else w.shape[0]) == _R, \
            f"{name}: rows {_R} vs weight {tuple(w.shape)} conv1d={self.conv1d}"
        self.R = _R
        self.n = arrays[2].shape[1] if arrays is not None else len(rows[0].syms)
        C = 4 * self.n
        if arrays is not None:
            _e_np, _cls_np, _idx_np = arrays
            from fspec3.stream import CLASS_IDS as _CIDS
            _cname = {v: k for k, v in _CIDS.items()}
            self.e = torch.tensor(_e_np.astype(np.int64), device=DEV)
            self.row_cls = [_cname[int(c)] for c in _cls_np]
        else:
            self.e = torch.tensor([r.e for r in rows], device=DEV)
            self.row_cls = [r.rc or rc_name for r in rows]
        # §7 support menus are a Hurwitz-book concept; the ternary
        # tensor-class profile has none (menu byte pinned 0). A menu
        # override on ternary rows REFUSES — never a silent no-op
        # (sleepy-clarke review, 2026-08-23: silent no-op is the
        # claims-drift pattern).
        if MENU_OVERRIDE != "":
            from fspec3.rateclass import CLASSES as _CLS
            tern = sorted({c for c in self.row_cls if _CLS[c].ternary})
            assert not tern, (
                f"{name}: P7_MENU={MENU_OVERRIDE} requested on ternary "
                f"rows (classes {tern}) — support menus do not apply to "
                f"the ternary profile; refusing rather than ignoring")
        self.scale = (2.0 ** self.e.double()).float()
        # coded col j lives at model col perm[j]
        self.perm = torch.tensor(
            perm.astype(np.int64) if perm is not None
            else np.arange(C), device=DEV)
        self.colidx = self.perm.reshape(self.n, 4)       # (n,4) model cols
        # per-class codebooks + row groups + current symbol indices
        self.groups = {}
        self.idx = torch.zeros(self.R, self.n, dtype=torch.long,
                               device=IDX_DEV or DEV)
        for cn in sorted(set(self.row_cls)):
            from fspec3.rateclass import CLASSES
            assert not CLASSES[cn].glue, \
                f"{name}: glue class {cn} — free chunk moves would " \
                "break the shared-finest-digit constraint"
            vals_np, syms, _, _ = _codebook(cn, self.menu)
            index = {s: i for i, s in enumerate(syms)}
            rsel = [r for r in range(self.R) if self.row_cls[r] == cn]
            if arrays is not None:
                ii = torch.tensor(_idx_np[rsel].astype(np.int64))
                if self.menu != menu:
                    # arm-B remap, vectorized: one book-to-book map (exact
                    # where the symbol survives the menu, nearest by chunk
                    # value where it does not), then a gather
                    vals_f, syms_f, _, _ = _codebook(cn, menu)
                    vf = torch.tensor(vals_f, device=DEV, dtype=torch.float32)
                    vr = torch.tensor(vals_np, device=DEV, dtype=torch.float32)
                    blk = max(1, (1 << 26) // max(1, len(vals_np)))
                    near = torch.empty(len(vals_f), dtype=torch.long, device=DEV)
                    for k0 in range(0, len(vals_f), blk):
                        near[k0:k0 + blk] = torch.cdist(vf[k0:k0 + blk], vr).argmin(1)
                    M = near.cpu()
                    miss = torch.ones(len(vals_f), dtype=torch.bool)
                    for k, s_ in enumerate(syms_f):
                        j = index.get(s_)
                        if j is not None:
                            M[k] = j
                            miss[k] = False
                    self.n_remapped += int(miss[ii].sum())
                    ii = M[ii]
                self.idx[torch.tensor(rsel)] = ii.to(self.idx.device)
            elif self.menu != menu:
                # step-0 support projection (deep-qat 003 arm B): container
                # codes live in the container menu's book; map each code not
                # in the restricted book to its nearest restricted code by
                # chunk value. This IS the prune step of the scaled Track T
                # recipe — done once, at QAT time, exactly as the 124M
                # verdict prescribed ("pruning returns as a support-
                # preserving QAT question"). Init nll will NOT reproduce
                # the artifact number in this arm; main() reports the
                # remapped-chunk fraction and the measured init cost.
                vals_f, syms_f, _, _ = _codebook(cn, menu)
                index_f = {s: i for i, s in enumerate(syms_f)}
                vf = torch.tensor(vals_f, device=DEV, dtype=torch.float32)
                vr = torch.tensor(vals_np, device=DEV, dtype=torch.float32)
                blk = max(1, (1 << 26) // max(1, len(vals_np)))
                near = torch.empty(len(vals_f), dtype=torch.long, device=DEV)
                for k0 in range(0, len(vals_f), blk):
                    near[k0:k0 + blk] = torch.cdist(vf[k0:k0 + blk], vr).argmin(1)
                near_cpu = near.cpu()
                for r in rsel:
                    ii = []
                    for s in rows[r].syms:
                        j = index.get(s)
                        if j is None:
                            self.n_remapped += 1
                            j = int(near_cpu[index_f[s]])
                        ii.append(j)
                    self.idx[r] = torch.tensor(ii, device=self.idx.device)
            else:
                for r in rsel:
                    self.idx[r] = torch.tensor(
                        [index[s] for s in rows[r].syms], device=self.idx.device)
            self.groups[cn] = (
                torch.tensor(rsel, device=DEV),
                torch.tensor(vals_np, device=DEV, dtype=torch.float32),
                syms)
        # static nearest-neighbor tables (metro proposal moves) — built
        # lazily: the C4 book's 49k x 49k cdist is ~10 GB
        self.nbrs = {}
        if MODE == "metro":
            for cn, (_, vals, _) in self.groups.items():
                d = torch.cdist(vals, vals)
                d.fill_diagonal_(float("inf"))
                self.nbrs[cn] = d.topk(8, largest=False).indices

    def decode_coded(self):
        """Current codeword values, coded frame, (R, C)."""
        W = torch.zeros(self.R, self.n * 4, device=DEV)
        for cn, (rsel, vals, _) in self.groups.items():
            ii = (self.idx[rsel.cpu()].to(vals.device)
                  if self.idx.device.type == "cpu" else self.idx[rsel])
            W[rsel] = (vals[ii]
                       * self.scale[rsel, None, None]).reshape(
                           len(rsel), -1)
        return W

    def to_model_frame(self, Wc):
        Wm = torch.empty_like(Wc)
        Wm[:, self.perm] = Wc
        return Wm.T.contiguous() if self.conv1d else Wm

    def project(self, Wm):
        """Model-frame W -> (projected model-frame Q, symbol idx)."""
        W = Wm.T if self.conv1d else Wm
        Wc = W[:, self.perm]                          # coded frame
        Q = torch.empty_like(Wc)
        idx = torch.empty(self.R, self.n, dtype=torch.long, device=DEV)
        z = Wc.reshape(self.R, self.n, 4)
        for cn, (rsel, vals, _) in self.groups.items():
            zz = z[rsel] / self.scale[rsel, None, None]   # (Rc,n,4)
            n2 = (vals * vals).sum(1)
            # row-blocked: the (rows, n, K) cost tensor is 29 GB for a
            # 768x3072 tensor at C4 (K = 49k codewords) — block rows so
            # the argmin scratch stays ~1 GB (2026-08-16)
            blk = max(1, (1 << 28) // max(1, self.n * len(vals)))
            ii = torch.empty(len(rsel), self.n, dtype=torch.long, device=DEV)
            for r0 in range(0, len(rsel), blk):
                cost = n2[None, None, :] - 2.0 * torch.einsum(
                    "rnc,kc->rnk", zz[r0:r0 + blk], vals)
                ii[r0:r0 + blk] = cost.argmin(2)
                del cost
            idx[rsel] = ii
            Q[rsel] = (vals[ii]
                       * self.scale[rsel, None, None]).reshape(
                           len(rsel), -1)
        Qm = torch.empty_like(Q)
        Qm[:, self.perm] = Q
        return (Qm.T.contiguous() if self.conv1d else Qm), idx.to(self.idx.device)

    def project_rows(self, Wm_rows, rows):
        """Row-subset projection (2026-09-15): the same math as project() on
        the tensor's rows `rows` (global row ids, LongTensor, any order) given
        their model-frame values Wm_rows (len(rows), C). Returns
        (Qm_rows, idx_rows) — codes identical to project()'s for those rows
        (per-row scale/class; argmin is row-local). Lets a rank project only
        its own FSDP row shard: the wall-clock attribution of 2026-09-15 put
        83-89% of QAT wall in every rank re-projecting ALL tensors. Linear
        modules only (the bridge's shims are never Conv1D)."""
        assert not self.conv1d, "project_rows: Conv1D layout not supported"
        rows = torch.as_tensor(rows, dtype=torch.long, device=DEV)
        Wc = Wm_rows[:, self.perm]
        Q = torch.empty_like(Wc)
        idx = torch.empty(len(rows), self.n, dtype=torch.long, device=DEV)
        z = Wc.reshape(len(rows), self.n, 4)
        if not hasattr(self, "_row_group"):
            self._row_group = torch.full((self.R,), -1, dtype=torch.long, device=DEV)
            for gi, (cn, (rsel, vals, _)) in enumerate(self.groups.items()):
                self._row_group[rsel] = gi
        rg = self._row_group[rows]
        for gi, (cn, (rsel, vals, _)) in enumerate(self.groups.items()):
            loc = (rg == gi).nonzero(as_tuple=True)[0]
            if loc.numel() == 0:
                continue
            glob = rows[loc]
            zz = z[loc] / self.scale[glob, None, None]
            n2 = (vals * vals).sum(1)
            blk = max(1, (1 << 28) // max(1, self.n * len(vals)))
            ii = torch.empty(len(loc), self.n, dtype=torch.long, device=DEV)
            for r0 in range(0, len(loc), blk):
                cost = n2[None, None, :] - 2.0 * torch.einsum("rnc,kc->rnk", zz[r0:r0 + blk], vals)
                ii[r0:r0 + blk] = cost.argmin(2)
                del cost
            idx[loc] = ii
            Q[loc] = (vals[ii] * self.scale[glob, None, None]).reshape(len(loc), -1)
        Qm = torch.empty_like(Q)
        Qm[:, self.perm] = Q
        return Qm, idx

    def research_e(self, Wm, span=2):
        # Safe with serialization because prof_params() accesses the
        # PARAMETRIZED st.mod.weight, which consumes the force flag and
        # re-projects idx at the new scales before anything is scored or
        # serialized (snug review 2026-08-23); ste-only — see the startup
        # assert.
        """Re-search each row's scale exponent over e+-span against Wm
        (the current shadows), using reconstruction error at the row's own
        class book. Returns rows-changed count; updates e/scale/idx/Qm-
        consistency is the caller's job (call project() after)."""
        W = Wm.T if self.conv1d else Wm
        Wc = W[:, self.perm]
        e0 = self.e.clone()
        s0 = self.scale
        try:
            best_err = torch.full((self.R,), float("inf"), device=DEV)
            best_e = e0.clone()
            for de in range(-span, span + 1):
                self.e = e0 + de
                self.scale = (2.0 ** self.e.double()).float()
                Q, _ = self.project(Wm)
                Qc = (Q.T if self.conv1d else Q)[:, self.perm]
                err = (Wc - Qc).pow(2).sum(1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_e = torch.where(better, self.e, best_e)
            changed = int((best_e != e0).sum())
            self.e = best_e
            self.scale = (2.0 ** self.e.double()).float()
            return changed
        except Exception:
            self.e = e0            # never leave a candidate scale in place
            self.scale = s0
            raise

    def rows_enc(self):
        out = []
        symtab = {cn: g[2] for cn, g in self.groups.items()}
        idx = self.idx.cpu().numpy()
        for r in range(self.R):
            cn = self.row_cls[r]
            out.append(RowEncoding(
                e=int(self.e[r]),
                syms=[symtab[cn][i] for i in idx[r]],
                rc=cn if cn != self.rc_name else None))
        return out


MIRROR_EVAL_PATH = "float64 exact-profile mirror (base-2 softmax, pinned procedures)"
HF_EVAL_PATH = "HF fp32 torch forward (base-e softmax)"
STREAM_NOTE_MAX = 255          # fspec3.stream.write_fs3: u8 note_len


def qat_attn_redeclare(attn, tag, step, eval_path):
    """X1 RE-DECLARATION at QAT serialize time (2026-09-15). The three path
    codes are the SERVE-path declaration (decode -> fp32 torch forward) and
    QAT does not change them; the NOTE used to be copied from the parent
    verbatim, so every chain container carried the PTQ record's story
    ("PTQ record seq=1 damp=mean: attn fp32 torch ...") as its own while its
    quality of record came from the exact-profile float64 mirror (found by
    reading d9r6-step1700.fsc's manifest against the leaderboard prose).
    Codes kept; note = what THIS container is, the eval path its numbers
    were measured on, and the parent's note trimmed. One line, no tabs
    (manifest.tsv field)."""
    from fspec3.conformance import AttnTreatment as _AT
    parent = " ".join((attn.note or "").split())
    _step = f" step {step}" if str(step) != "" else ""      # the bridge's out_tag already carries the step
    head = (f"QAT {tag}{_step}: serve path as declared ({attn.qk_path} torch, mf={attn.mf_covers_attn}); "
            f"eval: {eval_path}; parent: ")
    # The note lives in EVERY coded stream header too (stream.py: u8 note_len,
    # < 256 bytes) — bound it there, trimming the parent's note to fit.
    room = STREAM_NOTE_MAX - len(head.encode())
    assert room >= 24, f"X1 note head too long ({len(head.encode())} bytes) for tag {tag!r}"
    note = head + parent.encode()[:room].decode(errors="ignore")
    assert len(note.encode()) <= STREAM_NOTE_MAX
    return _AT(attn.qk_path, attn.av_path, attn.kv_cache, attn.mf_covers_attn, note)


def serialize(states, fp, attn, model, tag, passthrough=None, dist_encode=False, eval_path=None):
    """passthrough: the parent's coded tensors that QAT does not train
    (embedding tables, the coded head) — copied through UNCHANGED so the
    output is a complete container. Before 2026-08-17 they were dropped."""
    # X1 re-declaration FIRST (2026-09-15, self-caught defect): the note is
    # written into every stream header by write_fs3 below AND into the
    # manifest — one object for both, built before any encode.
    if eval_path is None:                       # the harness's own mode; the bridge passes MIRROR_EVAL_PATH explicitly
        eval_path = MIRROR_EVAL_PATH if FORWARD == "profile" else HF_EVAL_PATH
    attn = qat_attn_redeclare(attn, tag, globals().get("_SER_STEP", ""), eval_path)
    coded_out = {}
    for k, v in (passthrough or {}).items():
        if isinstance(v, tuple) and len(v) == 6 and v[0] == "arrays":
            # cache-loaded embed/head: rebuild RowEncoding lists from the
            # stored arrays via the class symbol tables (same mechanism as
            # rows_enc) so they round-trip UNCHANGED into the output
            _, e_np, cls_np, idx_np, rc_name, menu = v
            from fspec3.stream import CLASS_IDS as _CIDS
            _cname = {i: n_ for n_, i in _CIDS.items()}
            symtab = {}
            rows_out = []
            for r in range(len(e_np)):
                cn = _cname[int(cls_np[r])]
                stb = symtab.get(cn)
                if stb is None:
                    stb = _codebook(cn, menu)[1]
                    symtab[cn] = stb
                rows_out.append(RowEncoding(
                    e=int(e_np[r]),
                    syms=[stb[i] for i in idx_np[r]],
                    rc=cn if cn != rc_name else None))
            coded_out[k] = (rows_out, rc_name, menu)
        else:
            coded_out[k] = v
    for st in states:
        coded_out[st.name] = ("state", st)          # encoded below (possibly on another rank)
    if dist_encode:
        # RANK-PARALLEL ENCODE (2026-09-15): rows_enc + write_fs3 are pure
        # Python and per-tensor independent — the 1596 s serialize at world 8
        # was one rank doing all 282 tensors while 7 spun. Each rank encodes a
        # disjoint subset to a staging dir; rank 0 assembles. The bytes are
        # exactly what the serial loop would write (write_fs3 is deterministic),
        # certified by the stream-identity smoke at world 2.
        import torch.distributed as _dist
        from fspec3.stream import write_fs3 as _wfs3
        from fspec3.container import _safe as _safe_name
        world = _dist.get_world_size(); rank = _dist.get_rank()
        names = sorted(coded_out)
        stage = os.path.join(OUT, f".stage-{tag}")
        if rank == 0:
            os.makedirs(stage, exist_ok=True)
        _dist.barrier()
        _t_enc = time.time()
        for name in names[rank::world]:
            entry = coded_out[name]
            if entry[0] == "state":
                rows, rc_name, menu = entry[1].rows_enc(), entry[1].rc_name, entry[1].menu
            else:
                rows, rc_name, menu = entry
            blob = _wfs3(rows, rc_name, attn=attn, menu_id=menu)
            with open(os.path.join(stage, f"{_safe_name(name)}.blob"), "wb") as fh:
                fh.write(blob)
            with open(os.path.join(stage, f"{_safe_name(name)}.meta"), "w") as fh:
                fh.write(f"{rc_name}\t{menu}\t{len(rows)}\t{4 * len(rows[0].syms)}\n")
            del rows, blob
        _dist.barrier()
        print(f"  [serialize] rank-parallel encode: {len(names)} tensors over {world} ranks, "
              f"{time.time()-_t_enc:.0f}s", flush=True)
        if rank != 0:
            return None
        for name in names:
            with open(os.path.join(stage, f"{_safe_name(name)}.blob"), "rb") as fh:
                blob = fh.read()
            rc_name, menu, nrows, cols = open(os.path.join(stage, f"{_safe_name(name)}.meta")).read().split("\t")
            coded_out[name] = ("blob", blob, rc_name, int(menu), int(nrows), int(cols))
        import shutil as _sh
        _sh.rmtree(stage, ignore_errors=True)
    else:
        for name, entry in list(coded_out.items()):
            if entry[0] == "state":
                coded_out[name] = (entry[1].rows_enc(), entry[1].rc_name, entry[1].menu)
    fp_out = {}
    helper = (".perm", ".had4", ".gauge", ".diag_e")
    for key, val in fp.items():
        if key.endswith(helper) or key in ("rope_cs",):
            fp_out[key] = val                       # bookkeeping / pinned constants: copied through unchanged
        else:
            try:
                fp_out[key] = param_of(model, key).detach().cpu().numpy()
            except AttributeError:
                fp_out[key] = val                   # side tensor with no model parameter: unchanged
    if globals().get("_FROZEN_SHA") is not None:
        import hashlib as _hl
        _now = _hl.sha1(b"".join(
            p_.detach().cpu().numpy().tobytes()
            for n_, p_ in sorted(model.named_parameters()) if not p_.requires_grad)).hexdigest()
        assert _now == _FROZEN_SHA, \
            "FROZEN PARAMS DRIFTED since load — the artifact would not match the eval state; refusing to serialize"
        print("  [ser-check] frozen tables bit-identical to load (sha ok)", flush=True)
    path = os.path.join(OUT, f"{tag}.fsc")     # fsc 2: floats -> exact dyad, ints -> i32, no fp32
    from fspec3 import provenance as _pv
    knobs = {k: v for k, v in globals().items()
             if k.isupper() and isinstance(v, (str, int, float, bool)) and k not in ("REPO", "OUT", "DEV", "CONTAINER")}
    prov = _pv.collect(REPO, f"tools/qat/qat_incodec.py mode={MODE} (flow/DRIFT-ENGINE-SPEC.md v1.0)", knobs,
                       model=MODEL, fixture=os.path.join(REPO, "tools", "fixtures", os.environ.get("P7_IDS", "token_ids_train_gpt2.npz")),
                       parent_container=CONTAINER, extra={"container_tag": tag, "step": str(globals().get("_SER_STEP", ""))})
    write_container(path, coded_out, fp_out, attn=attn, provenance=prov)   # attn re-declared at the top
    src_arch = os.path.join(CONTAINER, "arch.json")
    if os.path.exists(src_arch):                    # exact-profile checkpoints carry their arch/profile record
        import shutil
        shutil.copy(src_arch, os.path.join(path, "arch.json"))
    # CHAIN-LOAD FIX (David 2026-09-06, "just make it faster"): every
    # continuation segment loads a NEW container, so chains always paid
    # the ~47 min first-parse. The serializer already holds the parsed
    # arrays — write the child's decode cache NOW, so the next segment's
    # load is seconds. Same key scheme as the loader (manifest sha).
    try:
        import hashlib as _hl2
        from fspec3.stream import CLASS_IDS as _CIDS2
        _k2 = _hl2.sha256(open(os.path.join(path, "manifest.tsv"), "rb")
                          .read()).hexdigest()[:16]
        _cache2 = os.path.join(os.path.dirname(os.path.normpath(path)),
                               f"{_cache_base(path)}.qatcache-{_k2}.npz")
        if not os.path.exists(_cache2):
            _co, _names = {}, []
            for st in states:
                _names.append(st.name)
                _co[st.name + ":e"] = st.e.cpu().numpy().astype(np.int8)
                _co[st.name + ":c"] = np.array(
                    [_CIDS2[c] for c in st.row_cls], np.uint8)
                _co[st.name + ":i"] = st.idx.cpu().numpy().astype(np.int32)
                _co[st.name + ":m"] = np.array(
                    [_CIDS2[st.rc_name], st.menu], np.int64)
            for k, v in (passthrough or {}).items():
                if isinstance(v, tuple) and len(v) == 6 and v[0] == "arrays":
                    _, e_np, cls_np, idx_np, rc_name, menu = v
                elif isinstance(v, tuple) and len(v) == 3:
                    rows, rc_name, menu = v
                    e_np, cls_np, idx_np = _rows_to_arrays(rows, rc_name, menu)
                else:
                    continue
                _names.append(k)
                _co[k + ":e"] = e_np; _co[k + ":c"] = cls_np
                _co[k + ":i"] = idx_np
                _co[k + ":m"] = np.array([_CIDS2[rc_name], menu], np.int64)
            _co["__names__"] = np.array(_names)
            _tmp2 = _cache2 + f".{os.getpid()}.tmp"
            with open(_tmp2, "wb") as _fh2:
                np.savez_compressed(_fh2, **_co)
            import glob as _gl2
            for _old in _gl2.glob(os.path.join(
                    os.path.dirname(_cache2),
                    f"{_cache_base(path)}.qatcache-*.npz")):
                if _old != _cache2:
                    os.remove(_old)     # each new best re-keys the cache; keep ONE
            os.replace(_tmp2, _cache2)
            print(f"  [serialize] child decode cache written "
                  f"({os.path.basename(_cache2)}) — next segment loads in "
                  f"seconds", flush=True)
    except Exception as _ce:                        # cache is an optimization,
        print(f"  [serialize] child cache write FAILED (non-fatal): {_ce}",
              flush=True)                           # never a correctness gate
    return path


PROJECT_EVERY = int(os.environ.get("P7_PROJECT_EVERY", "1"))   # STE re-projection cadence (forward calls); >1 = stale-Q STE (cheaper; exact at eval/serialize)


FLIPS = [0, 0]          # (chunks flipped at re-projection, chunks projected) since last step print


class STEQ(torch.nn.Module):
    def __init__(self, st):
        super().__init__()
        self.st = st
        self.calls = 0
        self.Qm = None
        self.force = False        # set True before eval/serialize to project exactly
        self._proj_at = -1        # call count at the last cadence projection (once per boundary, not per access)

    def forward(self, Wm):
        # Cadence projection fires ONCE per boundary call count. The bare
        # `calls % PROJECT_EVERY == 0` re-fired on EVERY access while calls was
        # frozen (evals tick nothing — the 2026-09-06 rank-skew fix), and every
        # eval lands on a boundary (EVAL_EVERY is a multiple of PROJECT_EVERY):
        # 282 tensors x 32 windows = ~9k projections = the 3635 s step-100
        # eval (comb-r30e 1636766, 2026-09-14). Same failure class as the
        # sticky-force bug below; same cure: once.
        if (self.force or self.Qm is None
                or (self.calls % PROJECT_EVERY == 0 and self._proj_at != self.calls)):
            self._proj_at = self.calls
            with torch.no_grad():
                Qm, idx = self.st.project(Wm)
                if self.Qm is not None:            # code-flip telemetry (anneal test):
                    FLIPS[0] += int((idx != self.st.idx).sum())
                    FLIPS[1] += idx.numel()        # flip rate ~ lr/pitch predicts churn->freeze under decay
                self.st.idx = idx
                self.Qm = Qm
            self.force = False   # force = "project fresh for THIS eval": once is
                                 # exact (weights frozen under the no-grad eval).
                                 # Leaving it sticky re-projected every weight
                                 # access of every eval sequence: 282 tensors x
                                 # 32 sequences = the 11407s eval in smoke8.
        if torch.is_grad_enabled():
            # TRAINING accesses only: rank 0 alone runs evals, so counting
            # no-grad accesses ran rank 0's cadence thousands ahead — its
            # Qm refreshed at different STEPS than other ranks', skewing
            # its forward (Adam path, masked by the owner-broadcast) and
            # its drift clamp anchor (caught by the divergence tripwire,
            # job 1445756 step 200: sums -88.6184 vs -88.5898)
            self.calls += 1
        return Wm + (self.Qm - Wm).detach()


def main():
    t0 = time.time()
    # ---- data-parallel across GPUs (torchrun --nproc_per_node=N). Each rank
    # holds a FULL model replica (DDP replicates; it does not shard) and trains
    # on its own data shard; gradients are averaged before every opt.step, so
    # the effective batch is P7_BATCH * world_size. We do NOT use
    # nn.DistributedDataParallel: the training forward is the custom exact-profile
    # mirror (prof_fwd.nll), which never calls DDP.forward, so DDP's gradient
    # all-reduce hooks would never fire. The all-reduce below IS the DDP step,
    # done by hand — correct for any forward. Rank 0 alone evaluates/serializes.
    global DEV
    RANK = int(os.environ.get("RANK", "0"))
    WORLD = int(os.environ.get("WORLD_SIZE", "1"))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
    dist = None
    if WORLD > 1:
        import datetime
        import torch.distributed as dist
        torch.cuda.set_device(LOCAL_RANK)
        DEV = f"cuda:{LOCAL_RANK}"
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=360))
        # 6 h: rank 0 alone evaluates AND serializes (Python re-encode of the
        # whole container on a new best) while ranks 1..N wait at the next
        # all_reduce; smoke7 hit the default-ish 30 min watchdog there
    IS_MAIN = (RANK == 0)
    np.random.seed(SEED + RANK)         # distinct data shard per rank; model is
    #                                     container-decoded (deterministic) so
    #                                     replicas start identical regardless
    def rprint(*a, **k):                # setup/step logging: rank 0 only
        if IS_MAIN:
            print(*a, **k)
    os.makedirs(OUT, exist_ok=True)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32).to(DEV)
    model.eval()

    # STREAMING container read (iter_coded yields one tensor's rows at a time):
    # read_container_ex would hold every coded tensor as Python objects at once
    # — ~150 GB at 3.66B params (fspec3.container f3b2b59), and DDP loads a full
    # replica PER RANK, so 4x that. read_side is cheap (dyad/i32/attn only);
    # coded tensors stream below and each tensor's rows are freed after its
    # TensorState is built.
    _cs = read_side(CONTAINER)                    # legacy fs3c 1 read-only; fsc 2 native
    fp = _cs.side(); attn = _cs.attn
    coded_names = set()                           # cheap manifest peek: coded tensor names
    with open(os.path.join(CONTAINER, "manifest.tsv")) as _mf:
        for _ln in _mf:
            _p = _ln.rstrip("\n").split("\t")
            if _p and _p[0] == "coded":
                coded_names.add(_p[1])
    if ("lm_head" in fp or "lm_head" in coded_names) and hasattr(model, "lm_head"):
        # the container carries an UNTIED head (fsc 2: coded lm_head; legacy
        # fs3c 1: fp32/int16-dyadic sidecar): break the HF weight tie first,
        # or installing the coded embedding table would also overwrite the
        # head (the "+19.7 nats" failure mode measured 2026-08-10)
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    for key, val in fp.items():
        if key.endswith((".perm", ".had4", ".gauge", ".diag_e")) or key in ("rope_cs",):
            continue                                  # bookkeeping / pinned constants: not model parameters
        if key.endswith(".bias"):
            mod = module_of(model, key[:-len(".bias")])
            if getattr(mod, "bias", None) is None:   # no-bias arch: the PTQ harness materialized a bias for centering
                mod.bias = torch.nn.Parameter(torch.zeros(val.shape, dtype=torch.float32, device=DEV))
        param_of(model, key).data = torch.tensor(
            val, dtype=torch.float32, device=DEV)
    states = []
    EMBED_KEYS = ("wte", "wpe", "embed_tokens", "lm_head")
    embed_passthrough = {}                         # original coded embed/head state, re-emitted UNCHANGED at serialize
    from fspec3.fastenc import decode_tensor
    from fspec3.stream import CLASS_IDS as _CIDS
    import hashlib
    _t_load = time.time()
    # DECODE CACHE: the pure-Python stream parse of ~790M chunks costs ~53 min
    # per load (measured, smokes 5-9); the parsed arrays (row exponent, row
    # class, symbol index — see _rows_to_arrays) fully determine the coded
    # state at ~3.3 GB. Rank 0 writes them next to the container keyed by the
    # manifest hash; every later load of the same artifact starts in seconds.
    # The cache stores CONTAINER-frame indices: the arm-B menu remap applies
    # on READ (vectorized), and only plain loads (no P7_MENU) WRITE a cache.
    _key = hashlib.sha256(open(os.path.join(CONTAINER, "manifest.tsv"), "rb").read()).hexdigest()[:16]
    _cbase = _cache_base(CONTAINER)
    CACHE = os.path.join(os.path.dirname(os.path.normpath(CONTAINER)),
                         f"{_cbase}.qatcache-{_key}.npz")
    # PARALLEL FIRST-PARSE (David 2026-09-06, "just make it faster"): the
    # serial pure-Python stream parse cost ~47 min per new container and
    # every rank paid it. Now: when the cache is missing, LOCAL rank 0
    # pool-parses tensors (Great's per-tensor-parallel pattern, ~P7_LOAD_
    # WORKERS x speedup), writes the cache atomically, everyone barriers,
    # and ALL ranks take the fast cache path below. Menu override applies
    # on read as before (only PLAIN state is cached).
    if not os.path.exists(CACHE):
        _local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if _local_rank == 0:
            import multiprocessing as _mp
            _jobs = []
            with open(os.path.join(CONTAINER, "manifest.tsv")) as _mf:
                for _ln in _mf:
                    _p = _ln.rstrip("\n").split("\t")
                    if _p and _p[0] == "coded":
                        _jobs.append((CONTAINER, _p[2], _p[1]))
            _nw = int(os.environ.get("P7_LOAD_WORKERS", "12"))
            if IS_MAIN:
                print(f"  [load] no cache — parallel first-parse: "
                      f"{len(_jobs)} tensors x {_nw} workers", flush=True)
            _co2, _nm2 = {}, []
            with _mp.get_context("spawn").Pool(_nw) as _pool:
                for name, e_np, cls_np, idx_np, rc_name, menu in \
                        _pool.imap_unordered(_parse_one_coded, _jobs):
                    _nm2.append(name)
                    _co2[name + ":e"] = e_np; _co2[name + ":c"] = cls_np
                    _co2[name + ":i"] = idx_np
                    _co2[name + ":m"] = np.array([_CIDS[rc_name], menu],
                                                 np.int64)
                    if IS_MAIN and len(_nm2) % 50 == 0:
                        print(f"  [load] parsed {len(_nm2)} tensors, "
                              f"{time.time()-_t_load:.0f}s", flush=True)
            _co2["__names__"] = np.array(_nm2)
            _tmpc = CACHE + f".{os.getpid()}.tmp"
            with open(_tmpc, "wb") as _fh:      # file HANDLE: savez appends
                np.savez_compressed(_fh, **_co2)  # .npz to string paths
            os.replace(_tmpc, CACHE)
            if IS_MAIN:
                print(f"  [load] parallel parse done + cache written, "
                      f"{time.time()-_t_load:.0f}s", flush=True)
        if WORLD > 1:
            dist.barrier()                 # non-local-0 ranks wait for the cache
    if os.path.exists(CACHE):
        _z = np.load(CACHE, mmap_mode="r", allow_pickle=False)
        _cname_g = {v: k for k, v in _CIDS.items()}
        for name in [str(x) for x in _z["__names__"]]:
            e_np = np.asarray(_z[name + ":e"])
            cls_np = np.asarray(_z[name + ":c"])
            idx_np = np.asarray(_z[name + ":i"])
            rc_name = _cname_g[int(_z[name + ":m"][0])]
            menu = int(_z[name + ":m"][1])
            if name in EMBED_KEYS and not (TRAIN_HEAD and name == "lm_head"):
                param_of(model, name).data = _table_from_arrays(e_np, cls_np, idx_np, menu)
                embed_passthrough[name] = ("arrays", e_np, cls_np, idx_np, rc_name, menu)
                continue
            mod = module_of(model, name)
            st = TensorState(name, mod, None, rc_name, menu,
                             fp.get(f"{name}.perm"), arrays=(e_np, cls_np, idx_np))
            mod.weight.data = st.to_model_frame(st.decode_coded())
            states.append(st)
        if IS_MAIN:
            print(f"  [load] decode cache HIT ({os.path.basename(CACHE)}): "
                  f"{len(states)} trainable, {time.time()-_t_load:.0f}s", flush=True)
        _n_dec = len(states) + len(embed_passthrough)
    else:
      _n_dec = 0
      _cache_names, _cache_out = [], {}

      def _stash(name, rc_name, menu, e_np, cls_np, idx_np):
          _cache_names.append(name)
          _cache_out[name + ":e"] = e_np
          _cache_out[name + ":c"] = cls_np
          _cache_out[name + ":i"] = idx_np
          _cache_out[name + ":m"] = np.array([_CIDS[rc_name], menu], np.int64)

      for name, rows, rc_name, menu in iter_coded(CONTAINER):   # each rank decodes the full container
        if IS_MAIN and _n_dec % 25 == 0:
            print(f"  [load] decoded {_n_dec} tensors, {len(states)} trainable, "
                  f"{time.time()-_t_load:.0f}s", flush=True)
        _n_dec += 1
        if name in EMBED_KEYS and not (TRAIN_HEAD and name == "lm_head"):
            # coded embeddings and the coded head (fsc 2): install the
            # decoded table, but do not train/log it here — an embedding's
            # gradient is sparse rows, not a matmul weight, and the head's
            # rate class is a separate quality-first question; the drift
            # design targets the matmuls. The tables round-trip UNCHANGED
            # into the QAT output (serialize() copies coded entries it
            # does not train from the parent, see below).
            param_of(model, name).data = torch.tensor(
                decode_tensor(rows, rc_name), dtype=torch.float32, device=DEV)
            embed_passthrough[name] = (rows, rc_name, menu)
            if IS_MAIN and MENU_OVERRIDE == "":
                _stash(name, rc_name, menu, *_rows_to_arrays(rows, rc_name, menu))
            continue
        mod = module_of(model, name)
        st = TensorState(name, mod, rows, rc_name, menu,
                         fp.get(f"{name}.perm"))
        mod.weight.data = st.to_model_frame(st.decode_coded())
        states.append(st)
        if IS_MAIN and MENU_OVERRIDE == "":
            _stash(name, st.rc_name, st.menu,
                   st.e.cpu().numpy().astype(np.int8),
                   np.array([_CIDS[c] for c in st.row_cls], np.uint8),
                   st.idx.cpu().numpy().astype(np.int32))
      if IS_MAIN and MENU_OVERRIDE == "" and not os.path.exists(CACHE):
          _tmp = CACHE + f".{os.getpid()}.tmp"
          with open(_tmp, "wb") as _cf:
              np.savez(_cf, __names__=np.array(_cache_names), **_cache_out)
          os.replace(_tmp, CACHE)
          print(f"  [load] decode cache written: {CACHE}", flush=True)
      del _cache_out
    if IS_MAIN:
        _rm = sum(st.n_remapped for st in states)
        _tc = sum(st.R * st.n for st in states)
        _menu_note = (f", menu {MENU_OVERRIDE} projection remapped {_rm}/{_tc} chunks "
                      f"({100.0*_rm/max(1,_tc):.1f}%)" if MENU_OVERRIDE != "" else "")
        print(f"  [load] done: {_n_dec} tensors, {len(states)} trainable, "
              f"{time.time()-_t_load:.0f}s total decode{_menu_note}", flush=True)
        gpumem("post-load")

    prof_fwd = None
    if FORWARD == "profile":
        import json as _json
        sys.path.insert(0, os.path.join(REPO, "tools", "exact"))
        from profile_torch import ProfileTorch
        arch_p = os.path.join(CONTAINER, "arch.json")
        assert os.path.exists(arch_p), "P7_FORWARD=profile needs an EXACT-PROFILE container (arch.json with 'profile')"
        arch = _json.load(open(arch_p))
        assert "profile" in arch, "P7_FORWARD=profile: arch.json has no 'profile' block"
        # Training mirror precision (P7_MIRROR_DTYPE, default float32): the mirror
        # used to cast every fp32 weight to float64 per forward (a second 3B
        # copy + fp64 activations/graph -> OOM on 80 GB, job 1027016). Gradients
        # only steer; every ACCEPT/eval is gated by the float64 mirror below.
        _mdt = getattr(torch, os.environ.get("P7_MIRROR_DTYPE", "float32"))
        prof_fwd = ProfileTorch(arch, device=DEV, dtype=_mdt)                  # training surrogate
        # Per-layer recompute-in-backward (default ON): the 3B training graph
        # peaked at 73.6 GB with all 40 layers' intermediates resident (live
        # -smoke2, job 1424478 OOM) — checkpointing holds one layer's. The
        # replayed math is identical; eval mirror runs under no_grad, unaffected.
        prof_fwd.grad_ckpt = os.environ.get("P7_CKPT", "1") == "1"
        if IS_MAIN:
            print(f"mirror grad-checkpointing: {'ON' if prof_fwd.grad_ckpt else 'OFF'}"
                  f" (P7_CKPT; recompute-in-backward, identical math)", flush=True)
        prof_fwd_eval = ProfileTorch(arch, device=DEV)                         # float64 exact gate
        teacher = None
        if KD_LIVE:
            assert not KD_DIR, "P7_KD_LIVE and P7_KD (table KD) are mutually exclusive"
            from transformers import AutoModelForCausalLM as _AM
            teacher = _AM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
            for _tp in teacher.parameters():
                _tp.requires_grad_(False)
            if IS_MAIN:
                print(f"KD-LIVE: teacher {MODEL} bf16 in-loop; FULL-vocab KL"
                      f", alpha {KD_ALPHA}; batch windows random over TRAIN"
                      f" (no table cap)", flush=True)
        side_t = {k: torch.tensor(np.asarray(v, dtype=np.float64), dtype=torch.float64, device=DEV)
                  for k, v in fp.items() if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
        print(f"P7_MIRROR_DTYPE={_mdt}: training forward/backward in {_mdt}; eval gate float64", flush=True)

        def prof_params():
            pr = {st.name: st.mod.weight for st in states}                  # STE-projected FOLDED weights (parametrized attribute)
            pr["embed_tokens"] = param_of(model, "embed_tokens")
            if hasattr(model, "lm_head"):
                pr["lm_head"] = model.lm_head.weight
            return pr

        def prof_loss(w):                                                     # w: LongTensor [B, CTX]
            tot = 0.0
            for b in range(w.shape[0]):
                tot = tot + prof_fwd.nll(prof_params(), side_t, w[b])
            return tot / w.shape[0]

        def prof_eval(ids):
            tot, n = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(ids) - CTX, CTX):
                    seq = torch.tensor(ids[i:i + CTX + 1], device=DEV)
                    tot += float(prof_fwd_eval.nll(prof_params(), side_t, seq)) * CTX   # float64 gate
                    n += CTX
            return tot / n
        print("P7_FORWARD=profile: loss and eval through the exact-profile torch mirror (float64, STE through pinned truncations); "
              "the served model, not the HF fp32 forward", flush=True)

    q0 = prof_eval(EVAL) if prof_fwd is not None else nll(model, EVAL)
    print(f"init nll/tok = {q0:.4f}  [{'profile-torch mirror of the container' if prof_fwd is not None else 'must equal the container artifact number (HF fp32 forward)'}]", flush=True)
    if IS_MAIN:
        gpumem("post-init-eval")
    best = q0
    tag = (f"{MODEL.replace('/', '-')}-007-{MODE}"
           f"-from-{_short_name(os.path.splitext(os.path.basename(CONTAINER.rstrip('/')))[0])}")

    def maybe_eval(step):
        nonlocal best
        if not IS_MAIN:                 # replicas are identical (averaged grads,
            return                      # deterministic start); rank 0 is the
        #                                representative evaluator/serializer
        for m_ in model.modules():
            if isinstance(m_, STEQ):
                m_.force = True
        _t_ev = time.time()
        q = prof_eval(EVAL) if prof_fwd is not None else nll(model, EVAL)
        print(f"  [time] eval: {time.time()-_t_ev:.0f}s", flush=True)
        for m_ in model.modules():
            if isinstance(m_, STEQ):
                m_.force = False
        mark = ""
        if q < best - 1e-6:
            best = q
            # serialize throttle (P7_SER_MIN_S, default 0 = every new best):
            # rank 0's serialize is a full-container Python re-encode while
            # ranks 1..N wait at the next collective; at deep rate the early
            # evals are ALL new bests, so unthrottled serialization multiplies
            # that stall. The final in-schedule eval (step >= STEPS) always
            # serializes a new best; a best inside the last throttle window
            # that is then not beaten is lost — accepted, window-bounded.
            _thr = float(os.environ.get("P7_SER_MIN_S", "0"))
            _since = time.time() - globals().get("_LAST_SER_T", 0.0)
            if _since >= _thr or step >= STEPS:
                for st in states:
                    if MODE == "ste":
                        with torch.no_grad():
                            _, st.idx = st.project(
                                st.mod.weight.detach())
                globals()["_SER_STEP"] = step
                _t_ser = time.time()
                path = serialize(states, fp, attn, model, tag,
                                 passthrough=embed_passthrough)
                print(f"  [time] serialize: {time.time()-_t_ser:.0f}s", flush=True)
                globals()["_LAST_SER_T"] = time.time()
                mark = f"  NEW BEST -> {os.path.basename(path)}"
            else:
                mark = (f"  new best (serialize throttled, "
                        f"{int(_thr - _since)}s to window)")
        print(f"step {step}: eval nll = {q:.4f}  "
              f"best-to-date = {best:.4f}  "
              f"({time.time()-t0:.0f}s){mark}", flush=True)

    KD_SCHED = KD_IDX = KD_VAL = KD_LOGZ = None
    _kd_gidx = []
    if KD_DIR:
        # Distillation (ingest 2026-08-21 item 4, the recovery channel):
        # precomputed fp32-teacher top-K logits + full-vocab logz
        # (tools/qat/teacher_logits.py). Batches come from the teacher's
        # explicit window schedule — global window ((step-1)*WORLD+RANK)*BATCH+b
        # — so every rank trains on exactly the windows the teacher scored.
        assert KD_TAU == 1.0, "only tau=1 implemented (exact truncated-support KL)"
        KD_SCHED = np.load(os.path.join(KD_DIR, "schedule.npy"))
        KD_IDX = np.load(os.path.join(KD_DIR, "topk_idx.npy"), mmap_mode="r")
        KD_VAL = np.load(os.path.join(KD_DIR, "topk_val.npy"), mmap_mode="r")
        KD_LOGZ = np.load(os.path.join(KD_DIR, "logz.npy"), mmap_mode="r")
        assert STEPS * WORLD * BATCH <= len(KD_SCHED), \
            f"teacher schedule too small: {len(KD_SCHED)} < {STEPS*WORLD*BATCH}"
        if IS_MAIN:
            print(f"KD: teacher {KD_DIR}  windows {len(KD_SCHED)}  K {KD_IDX.shape[-1]}  "
                  f"alpha {KD_ALPHA}  tau {KD_TAU}", flush=True)

    def batch(step=None):
        nonlocal _kd_gidx
        if KD_DIR and step is not None:
            base = ((step - 1) * WORLD + RANK) * BATCH
            _kd_gidx = list(range(base, base + BATCH))
            starts = KD_SCHED[_kd_gidx]
        else:
            starts = np.random.randint(0, len(TRAIN) - CTX - 1, size=BATCH)
        w = np.stack([TRAIN[s:s + CTX] for s in starts])
        assert w.shape == (BATCH, CTX), (
            f"batch(): window shape {w.shape} != ({BATCH},{CTX}) — a KD "
            f"schedule start ({int(np.max(starts))}) walked past the ids "
            f"corpus (len {len(TRAIN)}). Wrong P7_IDS for this KD table? "
            f"(the 1135503 failure class: empty windows crash later as a "
            f"reshape [0,-1] in the rotary op)")
        return torch.tensor(w, device=DEV)

    if MODE == "ste":
        from torch.nn.utils import parametrize
        for st in states:
            parametrize.register_parametrization(
                st.mod, "weight", STEQ(st), unsafe=True)
        model.train()
        # FREEZE INVARIANT (2026-08-22, the serialize-defect root cause):
        # prof_params() feeds embed_tokens/lm_head — live Parameters — into
        # the graph, and nothing froze them, so AdamW trained ~514M
        # embed/head params in raw fp at zero rate cost while serialize
        # passed the PARENT's coded tables through unchanged. Every in-run
        # eval was flattered by fp capacity the artifact cannot carry
        # (deflation grew with the step of the best: +0.0015 @300,
        # +0.10 @700). The design intent was always tables-unchanged
        # (see EMBED_KEYS comment): train the CODED SHADOWS, nothing else.
        for p_ in model.parameters():
            p_.requires_grad_(False)
        for st in states:
            st.mod.parametrizations.weight.original.requires_grad_(True)
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(trainable) == len(states), \
            f"trainable {len(trainable)} != coded states {len(states)}"
        if IS_MAIN:
            print(f"  [freeze] trainable = {len(trainable)} coded shadows"
                  f"{' incl. lm_head (P7_TRAIN_HEAD)' if TRAIN_HEAD else ''} "
                  f"({sum(p_.numel() for p_ in trainable)/1e9:.2f}B params); "
                  f"embeds/head/sides FROZEN "
                  f"({sum(p_.numel() for p_ in model.parameters() if not p_.requires_grad)/1e9:.2f}B params)",
                  flush=True)
        # load-time fingerprint of every frozen param; serialize asserts it
        import hashlib as _hl
        global _FROZEN_SHA
        _FROZEN_SHA = _hl.sha1(b"".join(
            p_.detach().cpu().numpy().tobytes()
            for n_, p_ in sorted(model.named_parameters()) if not p_.requires_grad)).hexdigest()
        # ZeRO-1 by hand: AdamW state is 2x params (~29 GB at 3.66B fp32) and
        # its lazy allocation at the FIRST opt.step was the smoke-5 OOM
        # (77.4 GB already resident). Shard it: params round-robined to ranks
        # by size (greedy, deterministic — same construction order on every
        # rank), each rank's AdamW holds state ONLY for its shard, non-owned
        # grads are dropped after the all_reduce, and owners broadcast their
        # updated params after the step. Exact AdamW semantics, state/4 and
        # 3/4 of grads gone at the step peak.
        # lm_head trains in its OWN param group at P7_HEAD_LR x LR (default
        # 0.1): the head's rows see ~vocab-sparse gradients per window and the
        # shared-lr head arm was flagged unstable before any real launch. The
        # schedule scales each group from its own base_lr, so the ratio holds
        # through warmup/decay.
        HEAD_LR_MULT = float(os.environ.get("P7_HEAD_LR", "0.1"))
        head_p = (model.lm_head.parametrizations.weight.original
                  if TRAIN_HEAD else None)
        if TRAIN_HEAD and IS_MAIN:
            print(f"  [head] own param group: lr = {LR} x {HEAD_LR_MULT} "
                  f"(P7_HEAD_LR)", flush=True)

        # P7_OPT=drift (revival step b, regime-confirmed 2026-09-06:
        # sub-pitch persistent increments, pitch-crossing 13-57 steps):
        # the MASTERLESS update from flow/drift_engine.update_drift for
        # the coded matmul shadows — the shadow is the drift TARGET
        # t = dequant(codes) + D: per step it moves by the normalized
        # increment kappa * pitch_row * g / rms(g_tensor) (NO Adam, no
        # moments), clamped to within CLAMP_MULT * pitch of the current
        # decode (bounded state, sigma-delta semantics); the existing
        # PROJECT_EVERY projection IS the nearest-codeword commit. The
        # head (if training) stays on AdamW at its own lr — the flow
        # design of record keeps the heal set continuous. v1 twin
        # simplifications vs the flow engine, declared: commit-all at
        # cadence (no move_frac cap, no gain Metropolis), constant kappa
        # (no schedule), global grad-clip skipped for drift tensors
        # (the per-tensor rms normalization replaces it).
        OPT_MODE = os.environ.get("P7_OPT", "adam")
        DRIFT_K = float(os.environ.get("P7_DRIFT_KAPPA", "0.125"))
        CLAMP_MULT = float(os.environ.get("P7_DRIFT_CLAMP", "2.0"))
        drift_set = set()
        if OPT_MODE == "drift":
            for st in states:
                p_ = st.mod.parametrizations.weight.original
                if p_ is not head_p:
                    drift_set.add(id(p_))
            if IS_MAIN:
                print(f"  [drift] masterless update on {len(drift_set)} coded "
                      f"shadows: kappa={DRIFT_K} clamp={CLAMP_MULT}*pitch, "
                      f"commit at PROJECT_EVERY={PROJECT_EVERY}; "
                      f"head {'AdamW' if head_p is not None else 'frozen'}; "
                      f"NO Adam moments for drift tensors", flush=True)

        def _groups(ps):
            ps = [p for p in ps if id(p) not in drift_set]
            main = [p for p in ps if p is not head_p]
            gs = []
            if main:
                gs.append({"params": main, "lr": LR, "base_lr": LR})
            if head_p is not None and any(p is head_p for p in ps):
                gs.append({"params": [head_p], "lr": LR * HEAD_LR_MULT,
                           "base_lr": LR * HEAD_LR_MULT})
            return gs
        owner = {}
        if WORLD > 1:
            loads = [0] * WORLD
            for p in sorted(trainable, key=lambda q: -q.numel()):
                r = loads.index(min(loads))
                owner[id(p)] = r
                loads[r] += p.numel()
            opt = torch.optim.AdamW(
                _groups([p for p in trainable if owner[id(p)] == RANK])
                or [{"params": [torch.zeros(1, device=DEV, requires_grad=True)],
                     "lr": LR, "base_lr": LR}])   # rank owns only drift tensors
        else:
            opt = torch.optim.AdamW(_groups(trainable)
                or [{"params": [torch.zeros(1, device=DEV, requires_grad=True)],
                     "lr": LR, "base_lr": LR}])

        def drift_update():
            """After all-reduce: deterministic identical update on every
            rank. CORRECTED framing (Snug's determinism review, 790aadf):
            the owner-broadcast below still covers drift tensors and is
            what actually syncs replicas — determinism makes it a no-op,
            not unnecessary. Dropping the drift-tensor broadcast (the
            real saving) is allowed ONLY with the cross-rank checksum
            assert below proving bit-identity first."""
            with torch.no_grad():
                for st in states:
                    p_ = st.mod.parametrizations.weight.original
                    if id(p_) not in drift_set or p_.grad is None:
                        continue
                    g = p_.grad
                    rms = g.pow(2).mean().sqrt().clamp_min(1e-12)
                    pitch = st.scale                       # (R,) per coded row
                    if st.conv1d:
                        p_ -= (DRIFT_K / rms) * g * pitch[None, :]
                        q = st.mod.parametrizations.weight[0].Qm
                        lim = (CLAMP_MULT * pitch)[None, :]
                    else:
                        p_ -= (DRIFT_K / rms) * g * pitch[:, None]
                        q = st.mod.parametrizations.weight[0].Qm
                        lim = (CLAMP_MULT * pitch)[:, None]
                    if q is not None:                      # bounded state: |t - decode| <= clamp
                        torch.clamp_(p_.data, q - lim, q + lim)
        # Fractional-depth audit hook (docs/fractional-depth-audit-spec-
        # v0_1.pdf): P7_LOG_INCREMENTS=<path.npz> logs, per step, the DRIFT
        # ENGINE's increment for a fixed random sample of chunks — the same
        # quantity flow/drift_engine.update_drift integrates:
        #     inc = kappa * pitch_row * g_chunk / rms(g_tensor)   (4-vector)
        # with g the gradient at the dequant point (STE gives it on the shadow
        # weights), pitch = the row's 2^e, kappa = P7_AUDIT_KAPPA (0.125, flow's
        # operating point; it only shifts r by a constant). Vector increments
        # are kept (fp16) so output 4 (sign consistency) is valid.
        # P7_LOG_CHUNKS = chunks sampled per tensor (default 2000).
        LOG_INC = os.environ.get("P7_LOG_INCREMENTS", "")
        AUD_K = float(os.environ.get("P7_AUDIT_KAPPA", "0.125"))
        NCH = int(os.environ.get("P7_LOG_CHUNKS", "2000"))
        inc_states, inc_sel, inc_pitch = [], [], []
        if LOG_INC and IS_MAIN:            # single writer for the audit log
            g_ = torch.Generator().manual_seed(0)
            for st in states:
                tot = st.R * st.n
                sel = torch.randperm(tot, generator=g_)[:min(NCH, tot)]
                inc_states.append(st); inc_sel.append(sel.to(DEV))
                inc_pitch.append(st.scale[:, None].expand(st.R, st.n).reshape(-1)[sel.to(DEV)].cpu())
        inc_log = []
        for step in range(1, STEPS + 1):
            _t_st = time.time()
            _PHASE = os.environ.get("P7_PHASE_STAMPS", "0") == "1"
            _ph = [("start", _t_st)] if _PHASE else None
            w = batch(step)
            opt.zero_grad(set_to_none=True)
            if prof_fwd is not None:
                # per-sequence backward = gradient accumulation over the batch:
                # only ONE sequence's activation graph is alive at a time
                # (summing the batch into one graph held 8x that at once and was
                # the OOM, not the fp64 copy). Grads accumulate into the shadows.
                B = w.shape[0]
                loss = 0.0
                for b in range(B):
                    if KD_LIVE:
                        # Live-teacher KL over the FULL vocabulary: exact KL,
                        # no top-K support truncation, no remainder bucket.
                        # Teacher runs FIRST: its forward needs ~7 GB headroom
                        # that does not exist once the student's fp32 graph is
                        # alive (OOM, job 1228745) — peaks must not overlap.
                        with torch.no_grad():
                            t_lg = teacher(w[b][None, :-1]).logits[0].float()
                        lg = prof_fwd(prof_params(), side_t, w[b][:-1])
                        logp = torch.log_softmax(lg.float(), dim=-1)
                        ce = -logp[torch.arange(CTX - 1, device=DEV), w[b][1:]].mean()
                        t_logp = torch.log_softmax(t_lg, dim=-1)
                        kd = (t_logp.exp() * (t_logp - logp)).sum(-1).mean()
                        l = ((1.0 - KD_ALPHA) * ce + KD_ALPHA * kd) / B
                    elif KD_DIR:
                        # KL(teacher||student) on the teacher's top-K support,
                        # exactly normalized (full-vocab logz stored), with one
                        # remainder bucket; plus (1-alpha)*CE on the hard labels
                        lg = prof_fwd(prof_params(), side_t, w[b][:-1])
                        logp = torch.log_softmax(lg.float(), dim=-1)
                        ce = -logp[torch.arange(CTX - 1, device=DEV), w[b][1:]].mean()
                        g = _kd_gidx[b]
                        ti = torch.tensor(np.asarray(KD_IDX[g], dtype=np.int64), device=DEV)
                        tv = torch.tensor(np.asarray(KD_VAL[g], dtype=np.float32), device=DEV)
                        lz = torch.tensor(np.asarray(KD_LOGZ[g], dtype=np.float32), device=DEV)
                        t_logp = tv - lz[:, None]
                        tp = t_logp.exp()                              # [511, K]
                        s_sel = logp.gather(1, ti)
                        p_rest = (1.0 - tp.sum(1)).clamp_min(1e-9)
                        s_rest = torch.log((1.0 - torch.logsumexp(s_sel, 1).exp()).clamp_min(1e-12))
                        kd = ((tp * (t_logp - s_sel)).sum(1)
                              + p_rest * (p_rest.log() - s_rest)).mean()
                        l = ((1.0 - KD_ALPHA) * ce + KD_ALPHA * kd) / B
                    else:
                        l = prof_fwd.nll(prof_params(), side_t, w[b]) / B
                    l.backward()
                    loss += float(l)
            else:
                loss = model(w, labels=w).loss
                loss.backward()
                if _PHASE:
                    torch.cuda.synchronize(); _ph.append(("backward", time.time()))
            if step == 1 and IS_MAIN:
                gpumem("step1 post-backward")
            if WORLD > 1:                      # DDP-by-hand: average grads across
                for p in trainable:            # ranks -> effective batch B*WORLD
                    if p.grad is not None:
                        dist.all_reduce(p.grad)
                        p.grad /= WORLD
            # Global grad clip (P7_CLIP; 0 disables), on the AVERAGED grads
            # (identical on every rank) before the owner shards step: the
            # first 3B deep-rate runs (jobs 1060546/47/76/77) exploded within
            # ~50 steps at lr 5e-5 unclipped -- evals 2.6 -> 8. Deep books
            # have ~4x the pitch of C4, so the STE gradient mismatch that was
            # benign in the 4-bit smoke is not benign here.
            _clip_set = [p for p in trainable if id(p) not in drift_set]
            gnorm = (float(torch.nn.utils.clip_grad_norm_(_clip_set, CLIP))
                     if CLIP > 0 and _clip_set else -1.0)
            if drift_set:
                drift_update()      # BEFORE the ZeRO grad-drop (needs grads)
                # cross-rank divergence tripwire (Snug's review): bit-identity
                # of the drift update is asserted, not assumed — loud, so a
                # future broadcast-drop can be trusted
                if WORLD > 1 and step % 100 == 0:
                    st0 = next(st for st in states
                               if id(st.mod.parametrizations.weight.original)
                               in drift_set)
                    v = st0.mod.parametrizations.weight.original.detach().sum()
                    lo, hi = v.clone(), v.clone()
                    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
                    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
                    assert float(lo) == float(hi), \
                        f"drift replicas DIVERGED at step {step}: {float(lo)} != {float(hi)}"
            if WORLD > 1:
                for p in trainable:
                    if owner[id(p)] != RANK and not inc_states:
                        p.grad = None          # ZeRO-1: only the owner steps it
                                               # (kept when the audit log wants
                                               # all grads on rank 0)
            if WARMUP > 0 or DECAY != "none":  # same schedule on every rank
                _ws = min(1.0, step / WARMUP) if WARMUP > 0 else 1.0
                if DECAY == "cosine" and step > WARMUP:
                    _pr = min(1.0, (step - WARMUP) / max(1, STEPS - WARMUP))
                    _ws *= 0.5 * (1.0 + math.cos(math.pi * _pr))
                elif DECAY == "exp" and step > WARMUP:
                    _pr = min(1.0, (step - WARMUP) / max(1, STEPS - WARMUP))
                    _ws *= DECAY_FLOOR ** _pr
                for _g in opt.param_groups:
                    _g["lr"] = _g.get("base_lr", LR) * _ws
            opt.step()
            if _PHASE:
                torch.cuda.synchronize(); _ph.append(("opt.step", time.time()))
            if WORLD > 1:                      # owners publish their updated shard
                for p in trainable:
                    dist.broadcast(p.data, src=owner[id(p)])
            if E_RESEARCH > 0 and step % E_RESEARCH == 0:
                nch = 0
                with torch.no_grad():
                    for st in states:
                        Wm = st.mod.parametrizations.weight.original.detach()
                        nch += st.research_e(Wm)
                        if WORLD > 1:      # identical inputs -> identical result,
                            dist.broadcast(st.e, src=0)   # broadcast anyway: ties
                            st.scale = (2.0 ** st.e.double()).float()
                        # refresh the cached projection at the new scales
                        for m_ in st.mod.parametrizations.weight:
                            if isinstance(m_, STEQ):
                                m_.force = True
                if IS_MAIN:
                    print(f"  [e-search] step {step}: {nch} row scales moved", flush=True)
            if step == 1 and IS_MAIN:
                gpumem("step1 post-opt-step")
            if torch.cuda.is_available():
                torch.cuda.synchronize()   # EVERY step (not only printed ones): the timed value must be the true step time
            # Stamp every step for the first 200, then every 10th. The old cadence
            # (1-6, then every 10th) made unprinted steps unattributable: r35g
            # 1646427 showed 241 s of wall for steps 7-10 with only step 10
            # printed (31.4 s = the [e-search] re-projection) — 2026-09-14.
            if IS_MAIN and (step <= 200 or step % 10 == 0):
                _ff = f"  flips {FLIPS[0]/FLIPS[1]:.4f} ({int(FLIPS[0])})" if FLIPS[1] else ""   # raw count: 4-dp fraction hides ~1e5 flips on 3.66B weights
                print(f"  [{time.strftime('%H:%M:%S')}] step {step}: {time.time()-_t_st:.1f}s  "
                      f"train loss {float(loss):.4f}  gnorm {gnorm:.2e}{_ff}", flush=True)
                if _PHASE and _ph:
                    _ph.append(("end", time.time()))
                    _seg = "  ".join(f"{b}:{t1-t0:.1f}s" for (a,t0),(b,t1) in zip(_ph, _ph[1:]))
                    print(f"  [phase] {_seg}", flush=True)
                FLIPS[0] = FLIPS[1] = 0
            if inc_states:
                row = []
                with torch.no_grad():
                    for i, st in enumerate(inc_states):
                        g = st.mod.parametrizations.weight.original.grad
                        g = g.T if st.conv1d else g                  # (R, C) coded-frame rows
                        rms = g.pow(2).mean().sqrt().clamp_min(1e-12)
                        gc = g[:, st.perm].reshape(st.R * st.n, 4)[inc_sel[i]]        # (S, 4)
                        inc = AUD_K * inc_pitch[i].to(DEV)[:, None] * (gc / rms)
                        row.append(inc.half().cpu())
                inc_log.append(torch.cat(row).numpy())
                if step % 50 == 0:            # partial flush: a wall-clock kill keeps what ran
                    np.savez_compressed(LOG_INC + ".partial.npz", delta=np.stack(inc_log),
                                        pitch=torch.cat(inc_pitch).numpy(), hooked=np.array("PARTIAL: see final"))
            if step % EVAL_EVERY == 0 or step == STEPS:
                model.eval()
                maybe_eval(step)
                model.train()
        if inc_states:
            pitch = torch.cat(inc_pitch).numpy()
            np.savez_compressed(LOG_INC, delta=np.stack(inc_log), pitch=pitch,
                                hooked=np.array(f"qat_incodec STE on {MODEL}: drift-engine increment kappa*pitch*g/rms per 4-chunk (VECTOR, fp16), "
                                                f"kappa={AUD_K}, pitch=row 2^e, {NCH} sampled chunks/tensor, gradient at the dequant point via STE"),
                                tensors=np.array([st.name for st in inc_states]),
                                chunks_per_tensor=np.array([len(s_) for s_ in inc_sel]))
            print(f"increments logged -> {LOG_INC} ({len(inc_log)} steps x {len(pitch)} chunks x 4); "
                  f"run tools/qat/fractional_depth_audit.py on it", flush=True)
    elif MODE == "fp":                      # FP twin: plain fine-tune of the fp32 model
        from transformers import AutoModelForCausalLM as _A
        model = _A.from_pretrained(MODEL, torch_dtype=torch.float32).to(DEV)
        model.eval()
        q0 = nll(model, EVAL); best = q0        # eval mode: dropout off (gpt2 has 0.1)
        print(f"fp twin init nll/tok = {q0:.4f} [fp32 model, no container]", flush=True)
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
        for step in range(1, STEPS + 1):
            w = batch()
            loss = model(w, labels=w).loss
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % EVAL_EVERY == 0 or step == STEPS:
                model.eval(); q = nll(model, EVAL); model.train()
                best = min(best, q)
                print(f"step {step}: eval nll = {q:.4f}  best-to-date = {best:.4f}  ({time.time()-t0:.0f}s)  [fp twin]", flush=True)
    elif MODE == "drift":
        # ---- flow drift engine v2 on fspec3 state (flow/DRIFT-ENGINE-SPEC.md §3)
        coded_params = {id(st.mod.weight) for st in states}
        heal_params = [p for p in model.parameters() if id(p) not in coded_params]
        for st in states:
            st.mod.weight.requires_grad_(True)
            st.D = torch.zeros(st.R, st.n, 4, device=DEV)      # displacement accumulator (v2: float)
        heal = torch.optim.AdamW(heal_params, lr=LR)
        n_heal = sum(p.numel() for p in heal_params)
        total_chunks = sum(st.R * st.n for st in states)
        if PROPOSE == "stencil":
            from stencil import neighbour_table
            for st in states:
                st.nbr = {}
                for cn in st.groups:
                    nb, cnt = neighbour_table(cn, st.menu)
                    st.nbr[cn] = torch.tensor(nb, device=DEV)
            print(f"drift: stencil move alphabet — neighbours per codeword (C4): "
                  f"{int(np.median(neighbour_table('C4', 0)[1]))} median, 86 max", flush=True)
        budget = MOVE_FRAC * total_chunks
        print(f"drift: {len(states)} coded tensors, {total_chunks} chunks; heal set {n_heal/1e6:.2f}M params "
              f"(norms/biases/embeddings/head as installed); kappa={KAPPA} move_frac={MOVE_FRAC} theta={DRIFT_THETA} "
              f"beta {BETA0}->{BETA1} retries={RETRIES}; transient state = 4x fp32 per chunk (v2 float accumulator)", flush=True)
        model.eval()      # deterministic loss for the Metropolis comparison (dropout off); grads still flow
        commits = 0; proposed_total = 0; accepted_passes = 0
        for step in range(1, STEPS + 1):
            beta = BETA0 * (BETA1 / BETA0) ** ((step - 1) / max(1, STEPS - 1))
            w = batch()
            loss = model(w, labels=w).loss
            heal.zero_grad(set_to_none=True)
            for st in states:
                st.mod.weight.grad = None
            loss.backward()
            # PAIRED MINIBATCH: the Metropolis test uses a FRESH batch, not the
            # one whose gradient built the proposals (same-batch acceptance is
            # biased: 2026-08-16 stencil run accepted 1.3M moves/pass at 100%
            # while held-out nll rose 3.16 -> 3.95)
            w2s = [batch() for _ in range(TEST_BATCHES)]
            def E_test():
                return sum(float(model(b_, labels=b_).loss) for b_ in w2s) / len(w2s)
            with torch.no_grad():
                E0 = E_test()
            moves = []               # (st, rows, cols, old_idx, new_idx, w_old(4), w_new(4), gain)
            with torch.no_grad():
                for st in states:
                    g = st.mod.weight.grad
                    g = g.T if st.conv1d else g
                    g = g[:, st.perm].reshape(st.R, st.n, 4)
                    rms = g.pow(2).mean().sqrt().clamp_min(1e-12)
                    pitch = st.scale[:, None, None]
                    st.D -= KAPPA * pitch * (g / rms)
                    nrm = st.D.norm(dim=2, keepdim=True).clamp_min(1e-12)
                    st.D.mul_(torch.clamp(CLAMP_MULT * pitch / nrm, max=1.0))
                    # candidates: |D| >= theta * pitch
                    cand = (nrm[..., 0] >= DRIFT_THETA * st.scale[:, None])
                    if not cand.any():
                        continue
                    for cn, (rsel, vals, _) in st.groups.items():
                        cm = cand[rsel]                       # (Rc, n)
                        if not cm.any():
                            continue
                        rr_l, cc_l = cm.nonzero(as_tuple=True)
                        rows = rsel[rr_l]; cols = cc_l
                        old = st.idx[rows, cols]
                        sc = st.scale[rows][:, None]
                        w_old = vals[old] * sc                # (m,4)
                        t = w_old + st.D[rows, cols]
                        z = t / sc
                        if PROPOSE == "stencil":
                            # move alphabet = the codeword's stencil neighbours (<= 86)
                            nb = st.nbr[cn][old]                                   # (m, 86), -1 padded
                            valid = nb >= 0
                            cand_v = vals[nb.clamp_min(0)]                         # (m, 86, 4)
                            d2 = (cand_v - z[:, None, :]).pow(2).sum(2)
                            d2 = torch.where(valid, d2, torch.full_like(d2, float("inf")))
                            bi = d2.argmin(1)                      # NOT `best` — that is main()'s best-to-date
                            new = nb.gather(1, bi[:, None])[:, 0]
                            cur_d2 = (vals[old] - z).pow(2).sum(1)
                            changed = (new >= 0) & (d2.gather(1, bi[:, None])[:, 0] < cur_d2)
                            new = torch.where(changed, new, old)
                        else:
                            # nearest codeword to the virtual target (row-blocked argmin over the full book)
                            blk = max(1, (1 << 27) // max(1, len(vals)))
                            new = torch.empty_like(old)
                            n2 = (vals * vals).sum(1)
                            for r0 in range(0, len(z), blk):
                                cost = n2[None, :] - 2.0 * (z[r0:r0 + blk] @ vals.T)
                                new[r0:r0 + blk] = cost.argmin(1)
                            changed = new != old
                        if not changed.any():
                            continue
                        rows, cols, old, new, w_old, t = rows[changed], cols[changed], old[changed], new[changed], w_old[changed], t[changed]
                        w_new = vals[new] * st.scale[rows][:, None]
                        gain = (w_new - t).pow(2).sum(1) - (w_old - t).pow(2).sum(1)   # < 0 = improvement
                        keep = gain < 0
                        if keep.any():
                            order = torch.argsort(gain[keep])          # best (most negative) first: halving keeps the best half
                            sel_ = keep.nonzero(as_tuple=True)[0][order]
                            moves.append((st, rows[sel_], cols[sel_], old[sel_], new[sel_], w_old[sel_], w_new[sel_], gain[sel_]))
                # cap at the move budget (adaptive or fixed) by best gain
                if moves:
                    allg = torch.cat([m[7] for m in moves])
                    k = max(1, int(budget))
                    if len(allg) > k:
                        thr = torch.topk(-allg, k).values.min()
                        moves = [tuple(x[m[7] <= -thr] if torch.is_tensor(x) and x.dim() > 0 and x.shape[0] == m[7].shape[0] else x for x in m) for m in moves]
                        moves = [m for m in moves if m[1].numel() > 0]
                proposed = sum(m[1].numel() for m in moves)
                proposed_total += proposed

                def apply(mv, use_new):
                    for st, rows, cols, old, new, w_old, w_new, _ in mv:
                        Wm = st.mod.weight.data
                        colsm = st.colidx[cols]                       # (m,4) model cols
                        val = w_new if use_new else w_old
                        if st.conv1d:
                            Wm[colsm, rows[:, None]] = val
                        else:
                            Wm[rows[:, None], colsm] = val
                        st.idx[rows, cols] = new if use_new else old

                committed = []
                trial = moves
                for attempt in range(RETRIES + 1):
                    if not trial:
                        break
                    apply(trial, True)
                    E1 = E_test()
                    dE = E1 - E0
                    if dE <= 0 or np.random.rand() < math.exp(max(-50.0, -beta * dE)):
                        committed = trial; accepted_passes += 1
                        if ADAPT_BUDGET:
                            n_acc = sum(m[1].numel() for m in trial)
                            budget = min(BUDGET_CAP * total_chunks, budget * 1.25) if attempt == 0 else max(64.0, float(n_acc))
                        break
                    apply(trial, False)
                    # halve: keep the better half of every tensor's moves
                    trial = [tuple(x[: max(1, m[1].numel() // 2)] if torch.is_tensor(x) and x.dim() > 0 and x.shape[0] == m[1].shape[0] else x for x in m) for m in trial]
                    if sum(m[1].numel() for m in trial) == sum(m[1].numel() for m in moves):
                        break
                if not committed and moves and ADAPT_BUDGET:
                    budget = max(64.0, budget / 2)                   # nothing stuck: shrink
                for st, rows, cols, old, new, w_old, w_new, _ in committed:
                    st.D[rows, cols] -= (w_new - w_old)              # sigma-delta feedback
                    commits += rows.numel()
            if ROW_MOVES:
                # row-exponent +-1 moves (flow propose_scales): for each row, the
                # scale change that reduces the row's distance to its virtual
                # target t = w + D; applied as one batch, tested on the fresh
                # batches, D consumes the realized change. Cheap: no argmin.
                with torch.no_grad():
                    rmoves = []
                    for st in states:
                        Wc = st.decode_coded().reshape(st.R, st.n, 4)       # current values, coded frame
                        t = Wc + st.D
                        base = (Wc - t).pow(2).sum((1, 2))
                        best_gain = torch.zeros(st.R, device=DEV); best_d = torch.zeros(st.R, dtype=torch.long, device=DEV)
                        for d_ in (1, -1):
                            g_ = ((Wc * (2.0 ** d_)) - t).pow(2).sum((1, 2)) - base
                            better = g_ < best_gain
                            best_gain = torch.where(better, g_, best_gain); best_d = torch.where(better, torch.full_like(best_d, d_), best_d)
                        rows = (best_d != 0).nonzero(as_tuple=True)[0]
                        if rows.numel():
                            rmoves.append((st, rows, best_d[rows], best_gain[rows]))
                    if rmoves:
                        # cap: at most 0.5% of rows per pass, best gains first
                        allg = torch.cat([m[3] for m in rmoves]); k = max(1, int(0.005 * sum(st.R for st in states)))
                        if len(allg) > k:
                            thr = torch.topk(-allg, k).values.min()
                            rmoves = [(st, r[g <= -thr], d[g <= -thr], g[g <= -thr]) for st, r, d, g in rmoves]
                            rmoves = [m for m in rmoves if m[1].numel() > 0]
                    def apply_rows(mv, sign):
                        for st, rows, d_, _ in mv:
                            st.e[rows] += sign * d_
                            st.scale = (2.0 ** st.e.double()).float()
                            Wm = st.to_model_frame(st.decode_coded())
                            st.mod.weight.data.copy_(Wm)
                    if rmoves:
                        E0r = E_test() if committed else E0       # chunk commits changed the model
                        before = {id(st): st.decode_coded().clone() for st, _, _, _ in rmoves}
                        apply_rows(rmoves, +1)
                        E1 = E_test()
                        if (E1 - E0r) <= 0 or np.random.rand() < math.exp(max(-50.0, -beta * (E1 - E0r))):
                            for st, rows, _, _ in rmoves:
                                after = st.decode_coded()
                                st.D[rows] -= (after - before[id(st)]).reshape(st.R, st.n, 4)[rows]
                            row_commits = sum(m[1].numel() for m in rmoves)
                            commits_rows = globals().get("_cr", 0) + row_commits; globals()["_cr"] = commits_rows
                        else:
                            apply_rows(rmoves, -1)
            heal.step()
            if step % EVAL_EVERY == 0 or step == STEPS:
                if ROW_MOVES:
                    print(f"step {step}: row-exponent moves committed total={globals().get('_cr', 0)}", flush=True)
                print(f"step {step}: beta={beta:.0f} proposed/step={proposed_total/step:.0f} budget={budget:.0f} "
                      f"committed total={commits} ({commits/total_chunks:.2%} of chunks) accepted passes={accepted_passes/step:.0%}", flush=True)
                maybe_eval(step)
    else:                                   # metro
        total_chunks = sum(st.R * st.n for st in states)
        T = T0
        decay = (TMIN / T0) ** (1.0 / STEPS)
        acc = 0
        with torch.no_grad():
            for step in range(1, STEPS + 1):
                w = batch()
                L0 = float(model(w, labels=w).loss)
                undo = []
                for st in states:
                    m = max(1, round(M_CHUNKS * st.R * st.n
                                     / total_chunks))
                    flat = torch.randperm(st.R * st.n,
                                          device=DEV)[:m]
                    rr, cc = flat // st.n, flat % st.n
                    Wm = st.mod.weight.data
                    for cn, (rsel_t, vals, _) in st.groups.items():
                        inset = torch.isin(rr, rsel_t)
                        if not inset.any():
                            continue
                        r_s, c_s = rr[inset], cc[inset]
                        old = st.idx[r_s, c_s]
                        nbr = st.nbrs[cn][
                            old, torch.randint(0, 8, (len(old),),
                                               device=DEV)]
                        newv = vals[nbr] * st.scale[r_s, None]
                        oldv = vals[old] * st.scale[r_s, None]
                        cols = st.colidx[c_s]
                        if st.conv1d:
                            Wm[cols, r_s[:, None]] = newv
                        else:
                            Wm[r_s[:, None], cols] = newv
                        st.idx[r_s, c_s] = nbr
                        undo.append((st, r_s, c_s, old, oldv, cols))
                L1 = float(model(w, labels=w).loss)
                dL = L1 - L0
                if dL < 0 or np.random.rand() < math.exp(
                        max(-50.0, -dL / T)):
                    acc += 1
                else:
                    for st, r_s, c_s, old, oldv, cols in undo:
                        Wm = st.mod.weight.data
                        if st.conv1d:
                            Wm[cols, r_s[:, None]] = oldv
                        else:
                            Wm[r_s[:, None], cols] = oldv
                        st.idx[r_s, c_s] = old
                T *= decay
                if step % EVAL_EVERY == 0 or step == STEPS:
                    print(f"step {step}: T={T:.2e} "
                          f"accept={acc/step:.2%}", flush=True)
                    maybe_eval(step)

    rprint(f"done: best {best:.4f} (init {q0:.4f}, "
           f"recovered {q0-best:+.4f}) in {time.time()-t0:.0f}s",
           flush=True)
    if WORLD > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
