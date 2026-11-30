import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(r"C:\Haadia AI Project\Processed\vin1")
RATED_AH = 155.0
REST_GAP_S = 3600        # gap > 1 h = vehicle was resting, next frame is the wake-up (ts)
MAX_START_SOC = 60       # paper skips segments starting above 60 %
MAX_FRAME_GAP_S = 60     # any bigger gap inside a segment = dropped frames -> unreliable (Supp. Note 2c)

t0 = time.time()
df = pd.read_pickle(OUT / "df.pkl")
print(f"loaded {len(df):,} rows in {time.time() - t0:.1f}s")

# ---- cleaning: drop duplicate timestamps; keep the ORIGINAL row number so cells.npy can be indexed later
df["row"] = np.arange(len(df))
df = df.loc[~df["terminaltime"].duplicated()].reset_index(drop=True)
print(f"after dropping duplicate timestamps: {len(df):,} rows")

t = df["terminaltime"].values.astype(float)
soc = df["soc"].values.astype(float)
cur = df["totalcurrent"].values.astype(float)           # + discharge, - charge
vmax = df["maxvoltagebattery"].values.astype(float)
vmin = df["minvoltagebattery"].values.astype(float)
odo = df["totalodometer"].values.astype(float)

# frames with impossible values (sentinels such as -1000 A, 0.0 V min cell, status 255) are invalid
bad = (cur < -400) | (cur > 600) | (vmin < 2.0) | (df["chargestatus"].values == 255)
print(f"invalid frames (sentinel values): {int(bad.sum()):,}")

dt = np.diff(t, prepend=t[0])
gap_idx = np.flatnonzero(dt > REST_GAP_S)                # wake-up frames
print(f"rest gaps > 1 h (candidate starts): {len(gap_idx)}")

idx100 = np.flatnonzero(soc >= 100)                      # frames where BMS SOC is 100
bad_cum = np.concatenate([[0], np.cumsum(bad)])          # fast "any invalid in [s,e]?" check

# ---- walk through each wake-up
segs, skipped = [], dict(start_soc_high=0, no_full_charge=0, frame_gaps=0, invalid_frames=0, bad_capacity=0)
for k, s in enumerate(gap_idx):
    if soc[s] > MAX_START_SOC:
        skipped["start_soc_high"] += 1
        continue
    nxt = gap_idx[k + 1] if k + 1 < len(gap_idx) else len(t)     # segment may not run past the next rest
    j = np.searchsorted(idx100, s)
    if j >= len(idx100) or idx100[j] >= nxt:
        skipped["no_full_charge"] += 1
        continue
    e = idx100[j]
    if dt[s + 1:e + 1].max() > MAX_FRAME_GAP_S:
        skipped["frame_gaps"] += 1
        continue
    if bad_cum[e + 1] - bad_cum[s] > 0:
        skipped["invalid_frames"] += 1
        continue
    i, tt = cur[s:e + 1], t[s:e + 1]
    ah = -np.sum(0.5 * (i[1:] + i[:-1]) * np.diff(tt)) / 3600.0  # net charge in Ah (charge current is negative)
    d_soc = (100.0 - soc[s]) / 100.0
    cap = ah / d_soc
    if ah <= 0 or not (0.3 * RATED_AH < cap < 1.5 * RATED_AH):
        skipped["bad_capacity"] += 1
        continue
    segs.append(dict(row_s=int(df["row"].iloc[s]), row_e=int(df["row"].iloc[e]),
                     day=t[s] / 86400, odo_km=odo[s], soc_start=soc[s], d_soc=d_soc,
                     duration_min=(t[e] - t[s]) / 60, ah=ah, capacity=cap, soh=cap / RATED_AH,
                     vmax_end=vmax[e], max_frame_gap=dt[s + 1:e + 1].max()))

seg = pd.DataFrame(segs)
print("\nskipped:", skipped, "| kept:", len(seg))
if len(seg):
    pd.set_option("display.width", 200)
    print("\nfirst 15 segments:")
    print(seg.head(15).round(2).to_string())
    print("\ncapacity (Ah):", seg["capacity"].describe().round(1).to_dict())
    print("SOH:", seg["soh"].describe().round(3).to_dict())
    print("start SOC distribution:", seg["soc_start"].describe().round(1).to_dict())
    print("vmax at end of segment (V):", seg["vmax_end"].describe().round(3).to_dict())
    seg.to_csv(OUT / "segments.csv", index=False)
    print(f"\nsaved {OUT / 'segments.csv'}")