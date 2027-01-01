import torch, json, time, sys, argparse
import descent

CFG = {
    "arch": dict(d=48, heads=2, iters=4, n_exp=4, inter=96, topk=2),
    "bs": 16, "seq": 64, "steps": 1000, "eval_every": 100,
    "lr": 3e-3, "heal_lr": 3e-3,
    "beta0": 100.0, "beta1": 2000.0, "beta_p": 4.0,
    "move_frac": 0.05, "kappa": 0.125,
    "accum_K": 4, "n_commit": 16, "retries": 4,
}

ARMS = {
    "control":   lambda cfg, tr, vb, V, s: descent.train_control(cfg, tr, vb, V, seed=s),
    "ste":       lambda cfg, tr, vb, V, s: descent.train_ste(cfg, tr, vb, V, seed=s),
    "heal_only": lambda cfg, tr, vb, V, s: descent.train_masterless(cfg, tr, vb, V, seed=s, heal_only=True),
    "p0_flat":   lambda cfg, tr, vb, V, s: descent.train_masterless(cfg, tr, vb, V, seed=s),
    "p0_anneal": lambda cfg, tr, vb, V, s: descent.train_masterless(cfg, tr, vb, V, seed=s, anneal=True),
    "p1_row":    lambda cfg, tr, vb, V, s: descent.train_masterless(cfg, tr, vb, V, seed=s, anneal=True, row_moves=True),
    "p0_full":   lambda cfg, tr, vb, V, s: descent.train_masterless(dict(cfg, quant="full", ckpt="results/ck_p0_full.pt", time_budget_s=210), tr, vb, V, seed=s),
    "p0_full_anneal": lambda cfg, tr, vb, V, s: descent.train_masterless(dict(cfg, quant="full", ckpt="results/ck_p0_full_anneal.pt", time_budget_s=210), tr, vb, V, seed=s, anneal=True),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="*", default=list(ARMS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/run.json")
    a = ap.parse_args()
    cfg = dict(CFG)
    if a.steps: cfg["steps"] = a.steps
    cfg["eval_every"] = min(cfg["eval_every"], max(1, cfg["steps"] // 3))
    torch.set_num_threads(1)
    tr, va, V = descent.load_data(seq=cfg["seq"])
    vb = descent.make_val_batches(va, cfg["bs"], cfg["seq"])
    import os
    if os.path.exists(a.out):
        results = json.load(open(a.out))
    else:
        results = {"cfg": {k: v for k, v in cfg.items() if k != "arch"}, "arch": cfg["arch"], "seed": a.seed, "arms": {}}
    for arm in (a.arms or list(ARMS)):
        t0 = time.time()
        model, log = ARMS[arm](cfg, tr, vb, V, a.seed)
        dt = time.time() - t0
        results["arms"][arm] = {"log": log, "final_val": log[-1]["val"], "wall_s": round(dt, 1)}
        print(f"{arm}: final val {log[-1]['val']:.4f} nats/char  ({dt:.0f}s)", flush=True)
        json.dump(results, open(a.out, "w"), indent=1)
