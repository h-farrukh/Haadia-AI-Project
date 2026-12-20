# tail_vehicles_v2.py - copy of tail_vehicles.py with per-vehicle test-seed counts and tidy titles.
# Writes only NEW files: Graphs/fig_tail_vehicles_v2.png, Graphs/fig_tail_vehicles_info.txt
import argparse, glob, re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
G = Path(r"C:\Haadia AI Project\Graphs"); FLEET = r"C:\Haadia AI Project\Processed\fleet"
ap = argparse.ArgumentParser()
ap.add_argument("--fleet", default=FLEET); ap.add_argument("--thr", type=float, default=0.70)
ap.add_argument("--k", type=int, default=8); ap.add_argument("--vin", nargs="+")
ap.add_argument("--pred", required=True, help='glob, e.g. "preds_B_warmup_s*.npz"')
a = ap.parse_args(); F = Path(a.fleet)

R = []
for vin, g in pd.read_csv(F / "pooled_clean.csv").groupby("vin", sort=False):
    z = np.load(F / f"{vin}.npz"); i = g["idx"].to_numpy()
    R.append(pd.DataFrame(dict(vin=str(vin), soh=g["soh"].to_numpy(), odo=z["odo"][i], day=z["day"][i], s0=z["soc_start"][i])))
m = pd.concat(R, ignore_index=True)
v = m.groupby("vin").agg(n=("soh", "size"), med=("soh", "median"), lo=("soh", lambda s: (s < a.thr).mean()))

fs = sorted(glob.glob(str(F / a.pred)))
seeds = [int(re.search(r"_s(\d+)\.npz$", f).group(1)) for f in fs]
tes = [np.load(f)["te"] for f in fs]
assert max(t.max() for t in tes) < len(m), "te index exceeds pooled_clean rows"
vin_arr = m.vin.to_numpy()
cnt = pd.Series(0, index=v.index)
for t in tes:
    for vin in np.unique(vin_arr[t]): cnt[vin] += 1
p = pd.Series(np.concatenate([np.load(f)["p"] for f in fs])).groupby(np.concatenate(tes)).mean()
m["pred"] = p.reindex(range(len(m))).to_numpy()

fleet_med = m.soh.median()
typ = list(v.index[(v.med - fleet_med).abs().to_numpy().argsort()[:2]])
tail = a.vin or list(v[v.n >= 20].sort_values("lo", ascending=False).index[:a.k])
vs = tail + [t for t in typ if t not in tail]
nc = 4; nr = -(-len(vs) // nc)
fig, ax = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.6 * nr), squeeze=False, constrained_layout=True)
for x, vin in zip(ax.ravel(), vs):
    g = m[m.vin == vin].sort_values("day")
    sc = x.scatter(g.day, g.soh, c=g.s0, cmap="viridis", vmin=10, vmax=50, s=10)
    if g.pred.notna().any(): x.scatter(g.day, g.pred, marker="x", c="r", s=14)
    x.set_ylim(.45, 1.05)
    x.set_title(f"{vin}{' (typical)' if vin in typ and vin not in tail else ''}, n={len(g)}\nn seeds in test = {cnt[vin]}", fontsize=8)
for x in ax.ravel()[len(vs):]: x.axis("off")
fig.colorbar(sc, ax=ax, label="start SOC (%)", shrink=.6); fig.supxlabel("day"); fig.supylabel("SOH label (dots), prediction (red x)")
fig.savefig(G / "fig_tail_vehicles_v2.png", dpi=180); plt.close(fig)

L = [f"glob: {a.fleet}\\{a.pred}", f"files: {[Path(f).name for f in fs]}", f"seeds used: {seeds}",
     f"tail threshold: soh<{a.thr}, k={a.k}, vehicles with n>=20 ranked by share below threshold",
     f"vehicles plotted: {vs}", "", "vehicle  n_labels  seeds_in_test  has_pred  share<thr"]
L += [f"{vin:8s} {int(v.n[vin]):8d} {int(cnt[vin]):10d} {str(bool(m[m.vin==vin].pred.notna().any())):9s} {v.lo[vin]:.3f}" for vin in vs]
L += ["", f"fleet: {len(v)} vehicles; seeds-in-test distribution: {cnt.value_counts().sort_index().to_dict()}"]
(G / "fig_tail_vehicles_info.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
