"""fig2ghj.py - Fig 2g, h, j (i = placeholder). python fig2ghj.py [--vin vin1]"""
import argparse, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import UnivariateSpline
from extract import open_csv, RAW_DIR, log

FLEET = Path(r"C:\Haadia AI Project\Processed\fleet")
OUT = Path(r"C:\Haadia AI Project\Graphs"); OUT.mkdir(exist_ok=True)
TEAL, ORANGE = "#5BC0BE", "#F28E2B"
ap = argparse.ArgumentParser(); ap.add_argument("--vin", default="vin1"); ap.add_argument("--n", type=int, default=1750)
a = ap.parse_args()

# ---------------- raw vehicle -> charge runs (same run definition + filter as fleet_stats/fig2)
COLS = ["terminaltime", "soc", "totalcurrent", "chargestatus", "maxvoltagebattery"]
parts = []
with open_csv(RAW_DIR / f"{a.vin}.rar") as (f, _):
    for ch in pd.read_csv(f, encoding="utf-8-sig", chunksize=500_000, usecols=COLS):
         parts.append(ch[COLS].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64))
X = np.vstack(parts); X = X[~np.isnan(X[:, 0])]
X = X[np.argsort(X[:, 0], kind="stable")]; X = X[np.r_[True, np.diff(X[:, 0]) > 0]]
t, soc, cur, cs, vm = X.T
chg = cs == 1
brk = np.r_[True, chg[1:] != chg[:-1]] | np.r_[True, np.diff(t) > 600]
st = np.flatnonzero(chg & brk); en = np.flatnonzero(chg & np.r_[brk[1:], True])
runs = []
for s, e in zip(st, en):
    if e - s < 2 or np.isnan(soc[s:e + 1]).any() or np.isnan(cur[s:e + 1]).any():
        continue
    if soc[e] - soc[s] < 5 or t[e] - t[s] < 300 or np.abs(cur[s:e + 1]).max() > 600:   # [ASSUMPTION] same filter as panel e
        continue
    runs.append((s, e))
log(f"{a.vin}: {len(runs)} valid charge runs")

# ---------------- g: SOC of consecutive charges + partial charging capacity at the start of each
fig = plt.figure(figsize=(16, 9)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
ag = fig.add_subplot(gs[0, :]); bg = ag.twinx()
K, x0 = 50, 0                                   # [ASSUMPTION] each charge resampled to 50 points
for s, e in runs:
    if x0 + K > a.n:
        break
    idx = np.linspace(s, e, K).round().astype(int)
    ag.scatter(np.arange(x0, x0 + K), soc[idx], s=4, color=TEAL)
    ah = -np.trapezoid(cur[s:e + 1], t[s:e + 1]) / 3600
    bg.vlines(x0, 0, ah, color=ORANGE, lw=2)
    x0 += K
ag.set_xlabel("Sample"); ag.set_ylabel("SOC (%)", color=TEAL); bg.set_ylabel("Partial charging capacity (Ah)", color=ORANGE)
ag.set_title(f"(g) {a.vin}, {x0 // K} charges, each resampled to {K} points", loc="left")

# ---------------- h: SOH vs mileage + cubic spline [ASSUMPTION: spline through 25 binned medians]
df = pd.read_csv(FLEET / "pooled_clean.csv"); mil, soh = [], []
for vin, g in df.groupby("vin", sort=False):
    z = np.load(FLEET / f"{vin}.npz"); mil.append(z["odo"][g["idx"].to_numpy()]); soh.append(g["soh"].to_numpy())
mil, soh = np.concatenate(mil), np.concatenate(soh)
ok = np.isfinite(mil) & (mil >= 0) & np.isfinite(soh)
mil, soh = mil[ok], soh[ok]
ah_ = fig.add_subplot(gs[1, 0]); ah_.scatter(mil, soh, s=2, color=TEAL, alpha=.4)
edges = np.quantile(mil, np.linspace(0, 1, 26)); b = np.clip(np.digitize(mil, edges[1:-1]), 0, 24)
xc = np.array([np.median(mil[b == k]) for k in range(25)]); yc = np.array([np.median(soh[b == k]) for k in range(25)])
xs = np.linspace(mil.min(), mil.max(), 300)
c = np.polyfit(mil / 1e5, soh, 1)                     # [ASSUMPTION] least-squares line; use deg 3 for a cubic
ah_.plot(xs, np.polyval(c, xs / 1e5), color=ORANGE, ls="--", lw=3, label="Linear fit")
ah_.set_xlabel("Mileage (km)"); ah_.set_ylabel("SOH"); ah_.legend(); ah_.set_title("(h)  BMS-SOC labels, no OCV correction", loc="left")
ah_.set_xlim(0, 250000); ah_.set_xticks(range(0, 250001, 50000))
ah_.set_ylim(0.68, 1.1); ah_.set_yticks([0.8, 1.0])
sl = np.polyfit(mil, soh, 1)[0] * 1e5
log(f"h: n={len(soh):,} | linear slope {sl:+.4f} SOH per 1e5 km | SOH med {np.median(soh):.3f}")

# ---------------- i: not reproducible
#ai = fig.add_subplot(gs[1, 1]); ai.axis("off")
#ai.text(.5, .5, "(i)  Not reproduced:\nneeds the OEM OCV-SOC table\n(BMS SOC vs OCV-corrected SOC)", ha="center", va="center", fontsize=13)

# ---------------- j: dQ/dV of ~20 charges from one vehicle [ASSUMPTION: max cell voltage, 10 mV grid, no smoothing]
aj = fig.add_subplot(gs[1, 1], projection="3d"); Vg = np.arange(3.60, 4.201, 0.01); k = 0
for s, e in runs:
    if not (vm[s] <= 3.68 and vm[e] >= 4.15) or np.isnan(vm[s:e + 1]).any():
        continue
    Q = np.concatenate([[0], np.cumsum(-0.5 * (cur[s + 1:e + 1] + cur[s:e]) * np.diff(t[s:e + 1]) / 3600)])
    d = np.gradient(np.interp(Vg, np.maximum.accumulate(vm[s:e + 1]), Q), Vg)
    aj.plot(Vg, np.full_like(Vg, k), d, lw=1); k += 1
    if k >= 20:
        break
aj.set_xlabel("Voltage (V)"); aj.set_ylabel("Sample"); aj.set_zlabel("dQ/dV (Ah/V)"); aj.set_title(f"(j)  {k} charges", loc="left")
log(f"j: {k} charges spanning <=3.68 V to >=4.15 V")

plt.tight_layout(); plt.savefig(OUT / "fig2_ghj.png", dpi=200); log(f"saved {OUT / 'fig2_ghj.png'}")