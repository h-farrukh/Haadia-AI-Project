from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(r"C:\Haadia AI Project\Processed\vin1")
seg = pd.read_csv(OUT / "segments_D.csv").sort_values("day").reset_index(drop=True)

# trend from the FULL set, so every filter is judged against the same reference
trend = seg["soh"].rolling(31, center=True, min_periods=10).median()
seg["rel_err"] = (seg["soh"] - trend).abs() / trend * 100       # % deviation from trend
rsd = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))


def stats(s):
    return len(s), s["rel_err"].mean(), s["rel_err"].median(), (s["rel_err"] > 8).mean() * 100


print("noise by start-SOC bin")
print(f"{'bin':<10}{'n':>5}{'mean %':>9}{'median %':>10}{'>8% share':>11}")
for lo, hi in [(0, 15), (15, 25), (25, 35), (35, 45), (45, 52), (52, 60)]:
    s = seg[(seg["soc_start"] > lo) & (seg["soc_start"] <= hi)]
    if len(s):
        n, m, md, sh = stats(s)
        print(f"{lo:>3}-{hi:<6}{n:>5}{m:>9.2f}{md:>10.2f}{sh:>10.1f}%")

print("\nnoise by end-voltage bin")
for lo, hi in [(4.20, 4.22), (4.22, 4.24), (4.24, 4.30)]:
    s = seg[(seg["vmax_end"] >= lo) & (seg["vmax_end"] < hi)]
    if len(s):
        n, m, md, sh = stats(s)
        print(f"{lo:.2f}-{hi:.2f} {n:>5}{m:>9.2f}{md:>10.2f}{sh:>10.1f}%")

print("\nfilter grid  (start SOC <= X, vmax_end >= Y, then drop labels > 8% off trend)")
print(f"{'maxSOC':>7}{'minV':>7}{'n':>6}{'mean %':>9}{'median %':>10}{'n after cut':>13}{'mean after %':>14}")
for ms in [30, 40, 45, 50, 60]:
    for mv in [4.20, 4.22, 4.24]:
        s = seg[(seg["soc_start"] <= ms) & (seg["vmax_end"] >= mv)]
        if len(s) < 20:
            continue
        c = s[s["rel_err"] <= 8]
        print(f"{ms:>7}{mv:>7.2f}{len(s):>6}{s['rel_err'].mean():>9.2f}{s['rel_err'].median():>10.2f}"
              f"{len(c):>13}{c['rel_err'].mean():>14.2f}")