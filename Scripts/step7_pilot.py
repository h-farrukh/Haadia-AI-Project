import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

FLEET = Path(r"C:\Haadia AI Project\Processed\fleet")
V = []
for f in sorted(FLEET.glob("vin*.npz")):
    d = np.load(f)
    V.append(dict(vin=str(d["vin"]), pts=d["pts"], soh=d["soh"], odo=d["odo"],
                  day=d["day"], outl=d["outlier"].astype(bool)))
print(f"{len(V)} vehicles loaded\n")

# ------------------------------------------------------------------ per-vehicle summary
rows = [dict(vin=v["vin"], n=len(v["soh"]), soh_mean=v["soh"].mean(), soh_std=v["soh"].std(),
             soh_min=v["soh"].min(), soh_max=v["soh"].max(), km_min=v["odo"].min() / 1000,
             km_max=v["odo"].max() / 1000, span_days=v["day"].max() - v["day"].min(),
             outliers=int(v["outl"].sum())) for v in V]
print(pd.DataFrame(rows).round(3).to_string(index=False))

X = np.vstack([v["pts"] for v in V]).astype(np.float64)
y = np.concatenate([v["soh"] for v in V]).astype(np.float64)
g = np.concatenate([np.full(len(v["soh"]), k) for k, v in enumerate(V)])
outl = np.concatenate([v["outl"] for v in V])
good = np.isfinite(X).all(1) & np.isfinite(y)
print(f"\ndropping {int((~good).sum())} samples with non-finite values")
X, y, g, outl = X[good], y[good], g[good], outl[good]

means = np.array([y[g == k].mean() for k in range(len(V))])
between = sum((g == k).sum() * (means[k] - y.mean()) ** 2 for k in range(len(V))) / len(y)
print(f"pooled SOH mean {y.mean():.3f}, std {y.std():.3f} | "
      f"share of SOH variance BETWEEN vehicles: {100 * between / y.var():.0f}%")

# ------------------------------------------------------------------ models
mape = lambda a, p: np.mean(np.abs(a - p) / a) * 100


def models():
    scaled = lambda m: TransformedTargetRegressor(make_pipeline(StandardScaler(), m), transformer=StandardScaler())
    return {
        "naive": (DummyRegressor(), slice(None)),
        "mileage": (LinearRegression(), [0]),
        "RFR": (RandomForestRegressor(300, random_state=0, n_jobs=-1), slice(None)),
        "SVR": (scaled(SVR(C=3, epsilon=0.1)), slice(None)),
    }


names = list(models())

# ---- protocol B: leave-one-vehicle-out (train on clean labels of the other vehicles)
res = {n: [] for n in names}
oracle, n_te = [], []
for k, v in enumerate(V):
    te = g == k
    tr = ~te & ~outl
    for name, (model, cols) in models().items():
        model.fit(X[tr][:, cols], y[tr])
        res[name].append(mape(y[te], model.predict(X[te][:, cols])))
    oracle.append(mape(y[te], np.full(te.sum(), y[te].mean())))      # predicts the vehicle's OWN mean
    n_te.append(int(te.sum()))
    print(f"  held out {v['vin']:<8} done", flush=True)

tab = pd.DataFrame({n: res[n] for n in names}, index=[v["vin"] for v in V])
tab["oracle: own mean"] = oracle
tab.insert(0, "n", n_te)
print("\nLEAVE-ONE-VEHICLE-OUT, MAPE % on the held-out vehicle (test includes flagged outliers)")
print(tab.round(2).to_string())
print("\nmean over vehicles:   ", {c: round(float(tab[c].mean()), 2) for c in tab.columns[1:]})
print("sample-weighted mean: ", {c: round(float(np.average(tab[c], weights=tab["n"])), 2) for c in tab.columns[1:]})

# ---- protocol A: pooled random 80/20 split, 10 seeds (the paper's protocol)
resA = {n: [] for n in names}
for seed in range(10):
    p = np.random.RandomState(seed).permutation(len(y))
    cut = int(0.8 * len(y))
    tr, te = p[:cut][~outl[p[:cut]]], p[cut:]
    for name, (model, cols) in models().items():
        model.fit(X[tr][:, cols], y[tr])
        resA[name].append(mape(y[te], model.predict(X[te][:, cols])))
print("\nRANDOM 80/20 SPLIT (paper-style, same vehicles in train and test), 10 seeds")
for n in names:
    print(f"  {n:<8}{np.mean(resA[n]):6.2f} +/- {np.std(resA[n]):.2f} %")

# ------------------------------------------------------------------ plot
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
cm = plt.cm.tab20(np.linspace(0, 1, len(V)))
for k, v in enumerate(V):
    ax[0].scatter(v["odo"] / 1000, v["soh"], s=7, color=cm[k], label=v["vin"])
ax[0].set(xlabel="odometer (1000 km)", ylabel="SOH label", title="SOH vs mileage, all vehicles (cf. paper Fig. 2h)")
ax[0].legend(fontsize=7, ncol=2)
ax[1].boxplot([v["soh"] for v in V], showfliers=True)
ax[1].set_xticks(range(1, len(V) + 1))
ax[1].set_xticklabels([v["vin"] for v in V], rotation=60)
ax[1].set(ylabel="SOH label", title="SOH distribution per vehicle")
plt.tight_layout()
fig.savefig(FLEET / "step7_pilot.png", dpi=120)
plt.show()