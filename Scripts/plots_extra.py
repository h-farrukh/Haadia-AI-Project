# plots_extra.py  -  python plots_extra.py data|pred ...
import argparse, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
G = Path(r"C:\Haadia AI Project\Graphs")
FLEET = r"C:\Haadia AI Project\Processed\fleet"

def meta(fleet):
    f = Path(fleet); R = []; pc = f / "pooled_clean.csv"
    if pc.exists():
        for vin, g in pd.read_csv(pc).groupby("vin", sort=False):
            z = np.load(f / f"{vin}.npz"); i = g["idx"].to_numpy()
            R.append(pd.DataFrame(dict(vin=str(vin), soh=g["soh"].to_numpy(), odo=z["odo"][i],
                                       day=z["day"][i], s0=z["soc_start"][i])))
    else:  # [ASSUMPTION] fallback filter
        for p in sorted(f.glob("vin*.npz")):
            z = np.load(p); k = (z["outlier"] == 0) & (z["soh"] > .5) & (z["soh"] < 1.1)
            R.append(pd.DataFrame(dict(vin=p.stem, soh=z["soh"][k], odo=z["odo"][k],
                                       day=z["day"][k], s0=z["soc_start"][k])))
    m = pd.concat(R, ignore_index=True)
    m["yr"] = ((m.day - m.groupby("vin").day.transform("min")) // 365).astype(int)
    return m

def cmd_data(a):
    m = meta(a.fleet); t = a.tag
    print(m[["soh", "odo", "day", "s0"]].describe().round(3))
    print("vehicles by #years covered:", m.groupby("vin").yr.nunique().value_counts().sort_index().to_dict())
    tr = m.groupby(pd.cut(m.odo, 30), observed=True).agg(x=("odo", "mean"), y=("soh", "mean"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    ax[0].scatter(m.odo, m.soh, s=1, alpha=.12, rasterized=True); ax[0].set_title(f"{t}: SOH label vs mileage")
    ms = m.sample(frac=1, random_state=0)
    sc = ax[1].scatter(ms.odo, ms.soh, s=1, alpha=.35, c=ms.s0, cmap="viridis", rasterized=True)
    plt.colorbar(sc, ax=ax[1], label="start SOC (%)"); ax[1].set_title("coloured by start SOC")
    for x in ax: x.plot(tr.x, tr.y, "r", lw=2.5, label="fleet mean"); x.set_xlabel("mileage (km)")
    ax[0].set_ylabel("SOH label"); ax[0].legend()
    plt.tight_layout(); plt.savefig(G / f"fig_soh_vs_mileage_{t}.png", dpi=200); plt.close()

    y = m.groupby(["vin", "yr"]).soh.agg(med="median", n="size").reset_index()
    y = y[y.n >= a.min_n]; ys = sorted(y.yr.unique())
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for _, g in y.groupby("vin"):
        if len(g) > 1: ax[0].plot(g.yr, g.med, "-o", lw=.5, ms=2, alpha=.3, color="C0")
    mm = y.groupby("yr").med.mean(); ax[0].plot(mm.index, mm.values, "r-o", lw=3, label="fleet mean")
    ax[0].set(xlabel="year since vehicle's first label", ylabel="SOH (yearly median)", title=f"{t}: per-vehicle"); ax[0].legend()
    ax[1].boxplot([y[y.yr == k].med for k in ys]); ax[1].set_xticklabels(ys); ax[1].set_xlabel("year")
    plt.tight_layout(); plt.savefig(G / f"fig_soh_vs_year_{t}.png", dpi=200); plt.close()
    print("fleet mean SOH by year:", mm.round(4).to_dict())

def cmd_pred(a):
    m = meta(a.fleet); thr = m.soh.quantile(.10); E = np.array(a.edges); R = {}
    for spec in a.models:
        name, pat = spec.split("=", 1); fs = sorted(glob.glob(str(Path(a.fleet) / pat)))
        if not fs: print("NO FILES:", name, pat); continue
        z = [np.load(f) for f in fs]
        R[name] = {k: np.concatenate([q[k] for q in z]) for k in ("y", "p", "te")} | dict(ns=len(fs))
        te = R[name]["te"]; ok = te.max() < len(m) and np.abs(m.soh.to_numpy()[te] - R[name]["y"]).max() < 1e-4
        R[name]["s0"] = m.s0.to_numpy()[te] if ok else None
        if not ok: print(f"WARN {name}: row order mismatch, no SOC colouring")
        print(f"{name}: {len(fs)} seeds pooled, n={len(te)}")
    lo, hi = E[0], E[-1]
    for col in (False, True):
        n = len(R); fig, ax = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
        for x, (name, r) in zip(ax[0], R.items()):
            y, p = r["y"], r["p"]; mape = np.mean(abs(y - p) / y) * 100; rec = ((p < thr) & (y < thr)).sum() / max((y < thr).sum(), 1)
            if col and r["s0"] is not None:
                o = np.random.RandomState(0).permutation(len(y))
                sc = x.scatter(y[o], p[o], s=1, alpha=.4, c=r["s0"][o], cmap="viridis", rasterized=True)
            else: x.scatter(y, p, s=1, alpha=.15, rasterized=True)
            x.plot([lo, hi], [lo, hi], "k--"); x.axvspan(lo, thr, color="red", alpha=.07); x.set_xlim(lo, hi); x.set_ylim(lo, hi)
            x.set(xlabel="true SOH", ylabel="predicted", title=f"{name}\nMAPE {mape:.2f}% | low-SOH recall {rec:.2f}")
        if col: plt.colorbar(sc, ax=ax[0].tolist(), label="start SOC (%)")
        else: plt.tight_layout()
        plt.savefig(G / f"fig_pred_scatter_{a.tag}{'_socColour' if col else ''}.png", dpi=200); plt.close()
    lab = [f"{E[i]:.2f}-{E[i+1]:.2f}" for i in range(len(E) - 1)]; rows = []
    for name, r in R.items():
        y, p = r["y"], r["p"]; b = np.digitize(y, E) - 1
        for k, l in enumerate(lab):
            s = b == k
            if s.sum() >= a.min_bin:
                rows.append(dict(model=name, bin=l, n_per_seed=int(s.sum() / r["ns"]),
                                 mape=np.mean(abs(y[s] - p[s]) / y[s]) * 100, bias_pp=np.mean(p[s] - y[s]) * 100))
    t = pd.DataFrame(rows); t.to_csv(G / f"table_by_sohbin_{a.tag}.csv", index=False); print(t.round(2).to_string())
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for x, c, tt in zip(ax, ("mape", "bias_pp"), ("MAPE (%) by true SOH bin", "mean (pred - true), SOH points")):
        pv = t.pivot(index="bin", columns="model", values=c).reindex([l for l in lab if l in set(t.bin)])
        pv.plot.bar(ax=x, rot=0); x.set_title(tt); x.axhline(0, color="k", lw=.6)
    cnt = t.groupby("bin").n_per_seed.first(); ax[1].set_xticklabels([f"{b}\nn/seed={cnt[b]}" for b in pv.index])
    plt.tight_layout(); plt.savefig(G / f"fig_pred_by_sohbin_{a.tag}.png", dpi=200)

ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
d = sp.add_parser("data"); d.add_argument("--fleet", default=FLEET); d.add_argument("--tag", required=True)
d.add_argument("--min-n", type=int, default=3)
q = sp.add_parser("pred"); q.add_argument("--fleet", default=FLEET); q.add_argument("--tag", required=True)
q.add_argument("--models", nargs="+", required=True); q.add_argument("--min-bin", type=int, default=20)
q.add_argument("--edges", type=float, nargs="+", default=[0.5, 0.8, 0.85, 0.9, 0.95, 1.1])  # [ASSUMPTION] adjust to your SOH range
a = ap.parse_args(); {"data": cmd_data, "pred": cmd_pred}[a.cmd](a)