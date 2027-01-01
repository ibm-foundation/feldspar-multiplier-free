"""THE fold table helper (single source; 2026-09-06). The exact
profile stores matmul weights FOLDED (arch.json profile.folds:
1/ln2, ln2, sqrt(D), residual_multiplier=, 1/logits_scaling=);
HF-frame = container-frame / fold. Three earlier per-file copies
exist in frozen/VOID-stamped probes (magtree_race, subst_* — kept as
records, not callers); every NEW caller imports from here (r30).
An unrecognized fold spec is a LOUD error — the silent-1.0 default
cost a diagnosis once (the +0.97 identity-probe hunt, 2026-09-05)."""
import numpy as np

FOLD_VAL = {"1/ln2": 1.0 / np.log(2.0), "ln2": float(np.log(2.0))}


def fold_factor(key, folds, hidden_size):
    """Multiplier taking HF-frame -> container-frame for tensor `key`
    under the arch.json `folds` dict. 1.0 only for keys matching NO
    fold suffix; a matching suffix with an unparseable spec raises."""
    for suffix, spec in folds.items():
        if key.endswith(suffix):
            if spec in FOLD_VAL:
                return FOLD_VAL[spec]
            if spec == "sqrt(D)":
                return float(np.sqrt(hidden_size))
            if spec.startswith("residual_multiplier="):
                return float(spec.split("=")[1])
            if spec.startswith("1/logits_scaling"):
                return 1.0 / float(spec.split("=")[1])
            raise ValueError(f"unrecognized fold spec {spec!r} for {key!r} "
                             f"— extend fold_utils, never default silently")
    return 1.0
