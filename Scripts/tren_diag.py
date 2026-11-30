"""trend_diag.py - within-vehicle SOH slope + slope by start-SOC bin. python trend_diag.py"""
import numpy as np, pandas as pd
from pathlib import Path
F = Path(r"C:\Haadia AI Project\Processed\fleet")
df = pd.read_csv(F / "pooled_clean.csv"); R = []
for vin, g in df.groupby("vin", sort=False):
    z = np.load(F / f"{vin}.npz"); i = g["idx"].to_numpy()
    R.append(pd.DataFrame(dict(vin=vin, odo=z["odo"][i] / 1e5, soh=g["soh"].to_numpy(), s0=z["soc_start"][i])))
D = pd.concat(R); D = D[np.isfinite(D.odo) & (D.odo >= 0)]

def slopes(d):
    out = []
    for _, g in d.groupby("vin"):
        if len(g) >= 30 and np.ptp(g.odo) >= 0.2:          # >=30 samples, >=20,000 km span
            out.append(np.polyfit(g.odo, g.soh, 1)[0])
    return np.array(out)

s = slopes(D)
print(f"within-vehicle slope per 1e5 km: n={len(s)} median {np.median(s):+.4f} mean {s.mean():+.4f} "
      f"| negative {np.mean(s < 0):.0%} | IQR {np.percentile(s, 25):+.4f}..{np.percentile(s, 75):+.4f}")
for lo, hi in [(10, 20), (20, 30), (30, 40), (40, 50)]:
    s = slopes(D[(D.s0 > lo) & (D.s0 <= hi)])
    if len(s):
        print(f"start SOC {lo}-{hi}%: n={len(s)} median slope {np.median(s):+.4f}")