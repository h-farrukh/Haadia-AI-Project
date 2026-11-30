from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(r"C:\Haadia AI Project\Processed\vin1")
RATED_AH, REST_GAP_S, MAX_FRAME_GAP_S = 155.0, 3600, 60

df = pd.read_pickle(OUT / "df.pkl")
df["row"] = np.arange(len(df))
df = df.loc[~df["terminaltime"].duplicated()].reset_index(drop=True)

t = df["terminaltime"].values.astype(float)
soc = df["soc"].values.astype(float)
cur = df["totalcurrent"].values.astype(float)
vmax = df["maxvoltagebattery"].values.astype(float)
vmin = df["minvoltagebattery"].values.astype(float)
odo = df["totalodometer"].values.astype(float)
cs = df["chargestatus"].values
rows = df["row"].values

bad = (cur < -400) | (cur > 600) | (vmin < 2.0) | (cs == 255)
bad_cum = np.concatenate([[0], np.cumsum(bad)])
dt = np.diff(t, prepend=t[0])
gap_idx = np.flatnonzero(dt > REST_GAP_S)                     # wake-ups
idx100 = np.flatnonzero(soc >= 100)
charge_idx = np.flatnonzero((cs == 1) & (np.r_[0, cs[:-1]] != 1))   # starts of charging runs


def find(starts, max_start_soc, min_vmax_end, min_charge_frac):
    best = {}                                                  # end row -> segment (keep earliest start)
    for s in starts:
        if soc[s] > max_start_soc:
            continue
        g = np.searchsorted(gap_idx, s, side="right")          # next rest gap after s
        nxt = gap_idx[g] if g < len(gap_idx) else len(t)
        j = np.searchsorted(idx100, s)
        if j >= len(idx100) or idx100[j] >= nxt:
            continue
        e = idx100[j]
        if e <= s + 1 or dt[s + 1:e + 1].max() > MAX_FRAME_GAP_S or bad_cum[e + 1] - bad_cum[s] > 0:
            continue
        if vmax[e] < min_vmax_end:
            continue
        i = cur[s:e + 1]
        if (i < 2.0).mean() < min_charge_frac:                 # mostly charging, not mixed with driving
            continue
        ah = -np.sum(0.5 * (i[1:] + i[:-1]) * np.diff(t[s:e + 1])) / 3600.0
        cap = ah / ((100.0 - soc[s]) / 100.0)
        if ah <= 0 or not (0.3 * RATED_AH < cap < 1.5 * RATED_AH):
            continue
        seg = dict(row_s=int(rows[s]), row_e=int(rows[e]), day=t[s] / 86400, odo_km=odo[s],
                   soc_start=soc[s], capacity=cap, soh=cap / RATED_AH, vmax_end=vmax[e])
        if e not in best or soc[s] < best[e]["soc_start"]:
            best[e] = seg
    return pd.DataFrame(sorted(best.values(), key=lambda d: d["row_s"]))


configs = [
    ("A rest  start<=60 no V filter ", gap_idx,    60, 0.0,  0.0),
    ("B rest  start<=60 vmax>=4.20  ", gap_idx,    60, 4.20, 0.0),
    ("C rest  start<=80 vmax>=4.20  ", gap_idx,    80, 4.20, 0.0),
    ("D chrg  start<=60 vmax>=4.20  ", charge_idx, 60, 4.20, 0.9),
    ("E chrg  start<=80 vmax>=4.20  ", charge_idx, 80, 4.20, 0.9),
]

print(f"{'config':<32}{'n':>5}{'cap mean':>10}{'cap std':>9}{'jitter':>9}{'corr odo':>10}{'corr V':>8}")
for name, starts, ms, mv, mf in configs:
    seg = find(starts, ms, mv, mf)
    if len(seg) < 3:
        print(f"{name:<32}{len(seg):>5}  (too few)")
        continue
    jitter = np.median(np.abs(np.diff(seg["soh"].values)))
    print(f"{name:<32}{len(seg):>5}{seg['capacity'].mean():>10.1f}{seg['capacity'].std():>9.1f}"
          f"{jitter:>9.3f}{seg['capacity'].corr(seg['odo_km']):>10.2f}{seg['capacity'].corr(seg['vmax_end']):>8.2f}")
    seg.to_csv(OUT / f"segments_{name[0]}.csv", index=False)
print("\n(jitter = median |SOH change| between consecutive labels; lower = smoother)")