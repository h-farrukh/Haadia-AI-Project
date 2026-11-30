from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(r"C:\Haadia AI Project\Processed\vin1")
V_HI = np.arange(3900, 4051) / 1000.0            # 151 points, volts
MIN_GOOD_FRAMES = 20                              # min usable frames in the window (map is interpolated to 96)
MIN_GOOD_FRAC = 0.8                               # min share of window frames with complete cell+temp data

df = pd.read_pickle(OUT / "df.pkl")
cells = np.load(OUT / "cells.npy", mmap_mode="r")
temps = np.load(OUT / "temps.npy", mmap_mode="r")

seg = pd.read_csv(OUT / "segments_D.csv").sort_values("day")
seg = seg[(seg["soc_start"] > 10) & (seg["soc_start"] <= 50) & (seg["vmax_end"] >= 4.22)].reset_index(drop=True)
trend = seg["soh"].rolling(31, center=True, min_periods=10).median()
seg["outlier"] = ((seg["soh"] - trend).abs() / trend * 100 > 8).astype(int)
print(f"{len(seg)} label segments after final filters ({int(seg['outlier'].sum())} flagged outliers)")

WIN_FRAMES = []                                   # frames inside the window, for diagnostics


def interp_rows(a, n_out):
    """Linear interpolation along axis 0 (frames) to n_out rows. Works for 1-D or 2-D input."""
    pos = np.linspace(0, len(a) - 1, n_out)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(a) - 1)
    f = pos - lo
    if a.ndim == 2:
        f = f[:, None]
    return a[lo] * (1 - f) + a[hi] * f


def extract_hi(r):
    sl = slice(int(r.row_s), int(r.row_e) + 1)
    d = df.iloc[sl]
    keep = ~d["terminaltime"].duplicated().values
    d = d[keep]
    c, tp = np.asarray(cells[sl])[keep], np.asarray(temps[sl])[keep]
    t = d["terminaltime"].values.astype(float)
    cur = -d["totalcurrent"].values.astype(float)                  # charge positive
    vm = d["maxvoltagebattery"].values.astype(float)

    above = np.flatnonzero(vm >= V_HI[0])
    if len(above) == 0:
        return None, "never reaches 3.900 V"
    i1 = above[0]
    top = np.flatnonzero(vm[i1:] >= V_HI[-1])
    if len(top) == 0:
        return None, "never reaches 4.050 V"
    i2 = i1 + top[0]
    if vm[i1] > V_HI[0] + 0.01:
        return None, "charge starts above window"
    w = slice(i1, i2 + 1)
    n_win = i2 - i1 + 1
    WIN_FRAMES.append(n_win)
    if np.diff(t[w]).max() > 60:
        return None, "frame gap inside window"

    # charge capacity vs max cell voltage (integrate over ALL frames, interpolate onto V_HI)
    q = np.concatenate([[0], np.cumsum(0.5 * (cur[w][1:] + cur[w][:-1]) * np.diff(t[w]) / 3600.0)])
    q_hi = np.interp(V_HI, np.maximum.accumulate(vm[w]), q)

    ok = ~np.isnan(c[w]).any(1) & ~np.isnan(tp[w]).any(1)          # frames with complete cell + temp data
    if ok.sum() < MIN_GOOD_FRAMES or ok.sum() < MIN_GOOD_FRAC * n_win:
        return None, "too few good frames"
    cw, tw = c[w][ok], tp[w][ok]
    if cw.min() < 2.0:
        return None, "implausible cell voltage"

    vmap = interp_rows(cw, 96)                                     # (96 frames, 96 cells)
    tavg = tw.mean(1)
    t_hi = interp_rows(tavg, 151)
    dv = (cw.max(1) - cw.min(1)) * 1000.0                          # mV
    tmin = d["mintemperaturevalue"].values.astype(float)
    c_chg = cur[cur > 0]

    pts = [d["totalodometer"].iloc[0], tavg.mean(),
           q_hi.mean(), np.median(q_hi), q_hi.std(), np.ptp(q_hi),
           dv.mean(), np.median(dv), dv.std(), np.ptp(dv),
           c_chg.max(), c_chg.mean(), r.vmax_end, tmin.min(), tmin.mean()]
    return (vmap.astype("float32"), np.stack([q_hi, t_hi]).astype("float32"),
            np.array(pts, dtype="float32")), "ok"


maps, seqs, pts, keep_rows, skips = [], [], [], [], {}
for k, r in enumerate(seg.itertuples()):
    res, why = extract_hi(r)
    if res is None:
        skips[why] = skips.get(why, 0) + 1
        continue
    maps.append(res[0]); seqs.append(res[1]); pts.append(res[2]); keep_rows.append(k)
    if (k + 1) % 100 == 0:
        print(f"  {k + 1}/{len(seg)} segments done")

wf = np.array(WIN_FRAMES)
print(f"\nframes inside the 3.900-4.050 V window: median {np.median(wf):.0f}, "
      f"10th pct {np.percentile(wf, 10):.0f}, 90th pct {np.percentile(wf, 90):.0f}, min {wf.min()}")

s = seg.iloc[keep_rows].reset_index(drop=True)
maps, seqs, pts = np.array(maps), np.array(seqs), np.array(pts)
print(f"usable samples: {len(s)}/{len(seg)} | skipped: {skips}")
print("shapes:", maps.shape, seqs.shape, pts.shape)
np.savez_compressed(OUT / "hi_vin1.npz", maps=maps, seqs=seqs, pts=pts, soh=s["soh"].values.astype("float32"),
                    day=s["day"].values, odo=s["odo_km"].values, outlier=s["outlier"].values)

names = ["Mileage", "Tave", "Qave", "Qmed", "Qstd", "Qran", "dVave", "dVmed", "dVstd", "dVran",
         "Cmax", "Cave", "Vend", "Tmin", "Tmin_ave"]
print("\ncorrelation of each HI point with the SOH label:")
for n, col in zip(names, pts.T):
    print(f"  {n:<9}{np.corrcoef(col, s['soh'])[0, 1]:>7.2f}")

# ---- plots: 6 samples spread across the vehicle's life
pick = np.linspace(0, len(s) - 1, 6).round().astype(int)
fig, ax = plt.subplots(1, 4, figsize=(20, 4.8))
cm = plt.cm.viridis(np.linspace(0, 1, 6))
for c_, i in zip(cm, pick):
    ax[0].plot(V_HI, seqs[i, 0], color=c_, label=f"{s['odo_km'][i] / 1000:.0f}k km, SOH {s['soh'][i]:.2f}")
    ax[1].plot(V_HI, seqs[i, 1], color=c_)
ax[0].set(xlabel="max cell voltage (V)", ylabel="charge capacity Q (Ah)", title="Q_HI")
ax[0].legend(fontsize=8)
ax[1].set(xlabel="max cell voltage (V)", ylabel="avg temperature (C)", title="T_HI")
for a, i, ttl in [(ax[2], pick[0], "HI map, early life"), (ax[3], pick[-1], "HI map, late life")]:
    im = a.imshow(maps[i], aspect="auto", cmap="viridis")
    a.set(xlabel="cell", ylabel="frame (voltage rising)", title=ttl)
    plt.colorbar(im, ax=a, label="cell V")
plt.tight_layout()
fig.savefig(OUT / "step4_hi.png", dpi=120)
plt.show()