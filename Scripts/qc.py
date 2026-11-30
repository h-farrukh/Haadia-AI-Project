"""qc.py - fleet label QC + pooled 15-HI table + quick RFR sanity MAPE (not the full baselines)."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GroupShuffleSplit

ap = argparse.ArgumentParser()
ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet")
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
FLEET = Path(a.fleet)
HI = ["Mileage", "T_ave", "Q_ave", "Q_med", "Q_std", "Q_ran", "dV_ave", "dV_med", "dV_std", "dV_ran",
      "C_max", "C_ave", "V_end", "T_min", "T_min_ave"]

# ---- load only light keys (np.load is lazy, so maps are never read) ----
rows = []
for f in sorted(FLEET.glob("vin*.npz")):
    if f.name.endswith(".tmp.npz"):
        continue
    z = np.load(f)
    n = len(z["soh"])
    if n == 0:
        continue
    d = pd.DataFrame(z["pts"], columns=HI)
    d["soh"], d["day"], d["odo"] = z["soh"], z["day"], z["odo"]
    d["outlier"], d["vin"], d["idx"] = z["outlier"], str(z["vin"]), np.arange(n)
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
print(f"vehicles with samples: {D.vin.nunique()} | total samples: {len(D)}")

# ---- filters ----
bad_nan = ~np.isfinite(D[HI + ["soh"]].to_numpy()).all(1)
bad_out = D.outlier == 1
bad_rng = (D.soh < 0.5) | (D.soh > 1.1)
print(f"drop: nonfinite {bad_nan.sum()} | outlier {bad_out.sum()} | soh range {bad_rng.sum()}")
C = D[~(bad_nan | bad_out | bad_rng)].reset_index(drop=True)
print(f"kept: {len(C)} samples, {C.vin.nunique()} vehicles ({100*len(C)/len(D):.1f}%)")

# ---- label sanity ----
print("\nSOH percentiles:\n", C.soh.quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]).round(3).to_string())
print(f"share SOH<0.85: {100*(C.soh<0.85).mean():.1f}%  (low-SOH test set size matters for the 4.69% benchmark)")
C["odo_bin"] = pd.cut(C.Mileage, [0, 2e4, 5e4, 1e5, 1.5e5, 2e5, 3e5, 1e7])
print("\nSOH vs mileage (km):\n", C.groupby("odo_bin", observed=True).soh.agg(["count", "median", "std"]).round(3).to_string())
print(f"global Spearman(SOH, mileage) = {spearmanr(C.soh, C.Mileage)[0]:.3f}")
v = C.groupby("vin").filter(lambda g: len(g) >= 20).groupby("vin").apply(lambda g: spearmanr(g.day, g.soh)[0])
print(f"per-vehicle Spearman(SOH, time): median {v.median():.3f} | share<0: {100*(v<0).mean():.0f}% (n={len(v)})")
print("per-vehicle within-vehicle SOH std (median):", round(C.groupby('vin').soh.std().median(), 4))

C.drop(columns="odo_bin").to_csv(FLEET / "pooled_clean.csv", index=False)
print(f"saved {FLEET / 'pooled_clean.csv'}")

# ---- quick sanity MAPE: RFR on 15 HIs, paper protocol (A) vs vehicle split (B) ----
X, y, g = C[HI].to_numpy(), C.soh.to_numpy(), C.vin.to_numpy()
mape = lambda t, p: 100 * np.mean(np.abs(t - p) / t)
rf = lambda s: RandomForestRegressor(200, n_jobs=-1, random_state=s)   # [ASSUMPTION] hyperparams unstated in paper
A, B = [], []
for s in range(a.seeds):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=s)
    A.append(mape(y[te], rf(s).fit(X[tr], y[tr]).predict(X[te])))
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=s).split(X, y, g))
    B.append(mape(y[te], rf(s).fit(X[tr], y[tr]).predict(X[te])))
print(f"\nRFR MAPE  A (random sample split): {np.mean(A):.2f} +- {np.std(A):.2f} %   [paper RFR: 3.10]")
print(f"RFR MAPE  B (vehicle-level split): {np.mean(B):.2f} +- {np.std(B):.2f} %")