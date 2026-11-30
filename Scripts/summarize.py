import json, glob, os
import numpy as np

d = r"C:\Haadia AI Project\Processed\fleet"
for f in sorted(glob.glob(d + r"\*results_*.jsonl")):
    name = os.path.basename(f)
    if name.startswith("smoke_"):
        continue
    r = [json.loads(l) for l in open(f) if l.strip()]
    g = lambda k: np.array([x[k] for x in r], float)
    sd = lambda a: a.std(ddof=1) if len(a) > 1 else float("nan")   # sample std
    seeds = sorted(x["seed"] for x in r)
    dup = " DUPLICATE SEEDS!" if len(set(seeds)) != len(seeds) else ""
    print(f"{name:30s} n={len(r)} seeds={seeds}{dup}\n"
          f"   MAPE {g('mape').mean():.2f} ± {sd(g('mape')):.2f} | RMSE {g('rmse').mean():.2f} ± {sd(g('rmse')):.2f} | "
          f"MaxErr {g('maxerr').mean():.1f} | low-SOH MAPE {g('mape_low').mean():.2f} | {g('seconds').mean():.0f} s/run")