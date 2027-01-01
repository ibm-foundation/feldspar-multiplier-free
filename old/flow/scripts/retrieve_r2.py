"""Pull R2 results from the Modal Volume and score vs the FP twin.
Needs a Modal token (never commit one). Usage: python scripts/retrieve_r2.py"""
import json, subprocess, pathlib

VOL, REMOTE, LOCAL = "depthbench-hf-cache", "r2", pathlib.Path("results/r2")

def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    names = subprocess.run(["modal", "volume", "ls", VOL, REMOTE],
                           capture_output=True, text=True).stdout.split()
    for n in names:
        if n.endswith(".json"):
            subprocess.run(["modal", "volume", "get", VOL, n, str(LOCAL), "--force"])
    res = {p.stem: json.load(open(p)) for p in LOCAL.glob("*.json")}
    if "FP" not in res:
        print(f"retrieved {list(res)} — FP twin not landed yet"); return
    fp = res["FP"]["val_nats"]
    print(f"FP {fp:.4f}")
    for k, v in sorted(res.items()):
        if k == "FP": continue
        print(f"{k:20s} {v['val_nats']:.4f}  gap {v['val_nats']-fp:+.4f}  "
              f"commits={v.get('commits')}  wall={v.get('wall_s')}s")

if __name__ == "__main__":
    main()
