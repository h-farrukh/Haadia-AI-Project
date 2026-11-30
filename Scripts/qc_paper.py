"""
qc_paper.py - build pooled_clean.csv for the paper-style fleet (no outlier / vmax_end filters).
  python qc_paper.py [--fleet "C:\\Haadia AI Project\\Processed\\fleet_paper"]
Drops only: SOH outside 0.5-1.1 [ASSUMPTION], non-finite SOH or HI points (would break MSE / training).
Output: pooled_clean.csv (vin, idx, soh, soc_start, odo + 15 HI columns), same layout train.py/baselines.py expect.
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd

T0 = time.time()
HI = ["Mileage", "T_ave", "Q_ave", "Q_med", "Q_std", "Q_ran", "dV_ave", "dV_med", "dV_std", "dV_ran",
      "C_max", "C_ave", "V_end", "T_min", "T_min_ave"]
LO, HI_SOH = 0.5, 1.1


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet_paper")
fleet = Path(ap.parse_args().fleet)

files = sorted(p for p in fleet.glob("vin*.npz") if ".tmp" not in p.name)
log(f"{len(files)} vehicle files in {fleet}")

rows, n_raw, drop_range, drop_nan = [], 0, 0, 0
for p in files:
    z = np.load(p)
    soh, pts = z["soh"].astype(np.float64), z["pts"]
    n = len(soh); n_raw += n
    ok_range = (soh >= LO) & (soh <= HI_SOH)
    ok_fin = np.isfinite(soh) & np.isfinite(pts).all(1)
    keep = ok_range & ok_fin
    drop_range += int((~ok_range).sum()); drop_nan += int((~ok_fin).sum())
    if not keep.any():
        continue
    d = pd.DataFrame(pts[keep], columns=HI)
    d.insert(0, "soh", soh[keep]); d.insert(0, "idx", np.flatnonzero(keep)); d.insert(0, "vin", p.stem)
    d["soc_start"], d["odo"] = z["soc_start"][keep], z["odo"][keep]
    rows.append(d)

df = pd.concat(rows, ignore_index=True)
df.to_csv(fleet / "pooled_clean.csv", index=False)

y, per = df.soh.to_numpy(), df.groupby("vin").size()
print(f"\nvehicles with samples : {df.vin.nunique()} / {len(files)}")
print(f"samples raw -> kept   : {n_raw} -> {len(df)}  (out of 0.5-1.1: {drop_range}, non-finite: {drop_nan})")
print(f"samples per vehicle   : median {per.median():.0f} | min {per.min()} | max {per.max()}")
print(f"SOH mean {y.mean():.3f} | std {y.std():.3f} | q10 {np.quantile(y, .1):.3f} | share<0.85 {(y < 0.85).mean():.1%}")
print(f"start SOC mean {df.soc_start.mean():.1f}% | share >50%: {(df.soc_start > 50).mean():.1%}")
print(f"corr(SOH, mileage)    : {np.corrcoef(y, df.Mileage)[0, 1]:.3f}")
print(f"naive-mean MAPE       : {(np.abs(y - y.mean()) / y).mean() * 100:.2f}%  (any model must beat this)")
log(f"wrote {fleet / 'pooled_clean.csv'}")