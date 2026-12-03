# tail_vehicles.py  [ASSUMPTION: pooled_clean.csv has vin, idx, soh; preds_*.npz has p, te]
import argparse, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
G = Path(r"C:\Haadia AI Project\Graphs"); FLEET = r"C:\Haadia AI Project\Processed\fleet"
ap = argparse.ArgumentParser()
ap.add_argument("--fleet", default=FLEET); ap.add_argument("--thr", type=float, default=0.70)
ap.add_argument("--k", type=int, default=8); ap.add_argument("--vin", nargs="+")
ap.add_argument("--pred", help='glob of preds files, e.g. "preds_B_warmup_s*.npz"')
a = ap.parse_args(); F = Path(a.fleet)

R = []
for vin, g in pd.read_csv(F / "pooled_clean.csv").groupby("vin", sort=False):
    z = np.load(F / f"{vin}.npz"); i = g["idx"].to_numpy()
    R.append(pd.DataFrame(dict(vin=str(vin), soh=g["soh"].to_numpy(), odo=z["odo"][i], day=z["day"][i], s0=z["soc_start"][i])))
m = pd.concat(R, ignore_index=True)

v = m.groupby("vin").agg(n=("soh", "size"), med=("soh", "median"), lo=("soh", lambda s: (s < a.thr).mean()),
                         odo0=("odo", "min"), odo1=("odo", "max"), d0=("day", "min"), d1=("day", "max"), s0=("s0", "mean"))
print(f"labels/vehicle: min {v.n.min()}, median {v.n.median():.0f}, max {v.n.max()}")
print(f"share of labels < {a.thr}: {(m.soh < a.thr).mean():.3f} | vehicles with any: {(v.lo > 0).sum()} | with >50%: {(v.lo > .5).sum()}")
print(v.sort_values("lo", ascending=False).head(15).round(3).to_string())
print("\nmean SOH by start-SOC bin:\n", m.groupby(pd.cut(m.s0, [0, 20, 30, 40, 50, 60]), observed=True).soh.agg(["mean", "size"]).round(3))
print(f"\nrows with day<0: {(m.day < 0).sum()} in {m[m.day < 0].vin.nunique()} vehicles")

if a.pred:
    fs = glob.glob(str(F / a.pred)); te = np.concatenate([np.load(f)["te"] for f in fs])
    p = pd.Series(np.concatenate([np.load(f)["p"] for f in fs])).groupby(te).mean()
    m["pred"] = p.reindex(range(len(m))).to_numpy()   # seeds where the row was in test, averaged

fleet_med = m.soh.median()
typ = list(v.index[(v.med - fleet_med).abs().to_numpy().argsort()[:2]])
tail = a.vin or list(v[v.n >= 20].sort_values("lo", ascending=False).index[:a.k])
vs = tail + [t for t in typ if t not in tail]
nc = 4; nr = -(-len(vs) // nc); fig, ax = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.4 * nr), squeeze=False)
for x, vin in zip(ax.ravel(), vs):
    g = m[m.vin == vin].sort_values("day")
    sc = x.scatter(g.day, g.soh, c=g.s0, cmap="viridis", vmin=10, vmax=50, s=10)
    if "pred" in g and g.pred.notna().any(): x.scatter(g.day, g.pred, marker="x", c="r", s=14, label="pred")
    x.set_ylim(.45, 1.05); x.set_title(f"{vin} {'(typical)' if vin in typ and vin not in tail else ''}\nn={len(g)}, odo {g.odo.min():.0f}-{g.odo.max():.0f}", fontsize=9)
for x in ax.ravel()[len(vs):]: x.axis("off")
fig.colorbar(sc, ax=ax, label="start SOC (%)", shrink=.6); fig.supxlabel("day"); fig.supylabel("SOH label (dots), prediction (red x)")
plt.savefig(G / "fig_tail_vehicles.png", dpi=180, bbox_inches="tight"); plt.close()

plt.figure(figsize=(7, 4)); plt.hist(v.med, 40); plt.xlabel("per-vehicle median SOH label"); plt.ylabel("# vehicles")
plt.axvline(a.thr, color="r", ls="--"); plt.savefig(G / "fig_vehicle_median_hist.png", dpi=180, bbox_inches="tight")