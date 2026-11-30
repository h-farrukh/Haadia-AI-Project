"""novelty.py - is M0's protocol-B error vehicle-level bias? Uses saved preds only (no training)."""
import time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from palette import *
apply_mpl()

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "axes.axisbelow": True, "font.size": 11, "axes.titleweight": "bold"})

ROOT = Path(r"C:\Haadia AI Project"); FLEET = ROOT / "Processed" / "fleet"
OUT = ROOT / "Graphs"; OUT.mkdir(exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)

NAME = {"m0": "M0 (3-modal)", "2mod": "2-modal", "1mod": "1-modal", "2dsort": "2D-sorted"}
tag = lambda v: "" if v == "m0" else v + "_"
vall = np.load(FLEET / "train_cache.npz")["v"]          # loads only the vehicle array
log(f"{len(vall)} samples, {len(set(vall))} vehicles")

def load(var, proto):
    parts = []
    for f in sorted(FLEET.glob(f"{tag(var)}preds_{proto}_warmup_s*.npz")):
        z = np.load(f); y, p, te = z["y"], z["p"], z["te"]
        parts.append(pd.DataFrame(dict(seed=int(f.stem.rsplit("_s", 1)[1]), vin=vall[te],
                                       y=y, e=(p - y) / y * 100)))
    return pd.concat(parts, ignore_index=True) if parts else None

def stats(d):
    bias = d.groupby(["seed", "vin"]).e.transform("mean")
    share = (bias ** 2).sum() / (d.e ** 2).sum()          # share of MSE explained by per-vehicle offset
    top5 = []
    for _, g in d.assign(a=d.e.abs()).groupby("seed"):
        pv = g.groupby("vin").a.sum().sort_values(ascending=False)
        top5.append(pv.iloc[:5].sum() / pv.sum())
    return dict(n_seeds=d.seed.nunique(), MAPE=d.e.abs().mean(), bias_share=share, top5_share=np.mean(top5))

D, rows = {}, []
for var in NAME:
    for proto in "AB":
        d = load(var, proto)
        if d is None: continue
        D[(var, proto)] = d
        rows.append(dict(model=NAME[var], protocol=proto, **stats(d)))
t = pd.DataFrame(rows).round(3); t.to_csv(OUT / "novelty_table.csv", index=False)
print(t.to_string(index=False))

# paired: same seed + vehicle, M0 vs 1-modal and vs 2-modal (protocol B)
def vmape(d): return d.assign(a=d.e.abs()).groupby(["seed", "vin"]).a.mean()
for other in ("1mod", "2mod", "2dsort"):
    if ("m0", "B") in D and (other, "B") in D:
        a, b = vmape(D[("m0", "B")]), vmape(D[(other, "B")])
        j = a.index.intersection(b.index)
        print(f"\nB: M0 worse than {other} on {(a[j] > b[j]).mean() * 100:.0f}% of (seed, vehicle) pairs "
              f"({len(j)} pairs, same seeds only)")

# figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
x = np.arange(len(NAME))
for j, (p, c) in enumerate([("A", "tab:blue"), ("B", "tab:red")]):
    ax[0].bar(x + (j - .5) * .38, [t[(t.model == NAME[v]) & (t.protocol == p)].bias_share.mean() for v in NAME], .38,
              color=c, label=f"Protocol {p}")
ax[0].set_xticks(x); ax[0].set_xticklabels(NAME.values()); ax[0].set_ylabel("Share of squared error from per-vehicle bias")
ax[0].set_title("How much error is a vehicle-level offset?"); ax[0].legend(fontsize=8, ncol=2, loc="upper right"); ax[0].set_ylim(0, 5.6); ax[0].grid(axis="y", alpha=.3)
for key, c, lab in [(("m0", "B"), "tab:red", "M0, B"), (("1mod", "B"), "tab:green", "1-modal, B"), (("2dsort", "B"), "tab:purple", "2D-sorted, B")]:    
    if key not in D: continue
    pv = D[key].groupby("vin").agg(bias=("e", "mean"), soh=("y", "mean"))
    ax[1].scatter(pv.soh * 100, pv.bias, s=14, alpha=.6, c=c, label=lab)
ax[1].axhline(0, c="k", lw=.8); ax[1].set_xlabel("Vehicle mean true SOH (%)"); ax[1].set_ylabel("Vehicle mean signed error (%)")
ax[1].set_title("Per-vehicle bias vs SOH level"); ax[1].legend()
for key, c, lab in [(("m0", "A"), "tab:blue", "M0, A"), (("m0", "B"), "tab:red", "M0, B"), (("1mod", "B"), "tab:green", "1-modal, B")]:
    if key in D:
        ax[2].hist(D[key].groupby(["seed", "vin"]).e.mean(), bins=60, range=(-12, 12), alpha=.5, color=c, label=lab, density=True)
ax[2].set_xlabel("Per-vehicle mean signed error (%)"); ax[2].set_title("Spread of vehicle-level bias"); ax[2].legend()
fig.tight_layout(); fig.savefig(OUT / "fig_novelty_vehicle_bias.png", dpi=160)
log(f"done -> {OUT}")