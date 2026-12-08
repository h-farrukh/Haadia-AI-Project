"""cells_diag.py - is the leading (highest-V) cell stable across the window? Also checks map axis order."""
import argparse, time
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet")
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--transpose", action="store_true")
a = ap.parse_args()
t0 = time.time(); ts = lambda: time.strftime("%H:%M:%S")
z = np.load(Path(a.fleet) / "train_cache.npz")
y_all = z["y"]; sel = np.sort(np.random.RandomState(0).permutation(len(y_all))[:a.n])
x = z["m"][sel].astype(np.float32); y = y_all[sel]
if a.transpose: x = x.transpose(0, 2, 1)
print(f"[{ts()}] loaded {x.shape}")

# axis check: mean curve along rows should rise if rows = voltage/time
for ax, name in ((2, "rows (mean over cols)"), (1, "cols (mean over rows)")):
    c = x.mean((0, ax)); print(f"  mean-curve along {name}: {(np.diff(c) > 0).mean()*100:.0f}% increasing steps")
print("  -> rows should be ~100% increasing; if cols are, rerun with --transpose")

hi = x.argmax(2); lo = x.argmin(2)            # (n,96) cell id per time row
sw_hi = (np.diff(hi, axis=1) != 0).sum(1); sw_lo = (np.diff(lo, axis=1) != 0).sum(1)
same_hi = (hi[:, 0] == hi[:, -1]).mean(); same_lo = (lo[:, 0] == lo[:, -1]).mean()
nuniq = np.array([len(np.unique(r)) for r in hi])
def top5(r): return np.argpartition(-r, 5, axis=1)[:, :5]
a5, b5 = top5(x[:, 0]), top5(x[:, -1])
ov = np.array([len(set(p) & set(q)) for p, q in zip(a5, b5)])
print(f"[{ts()}] highest-V cell: median #switches {np.median(sw_hi):.0f}/95 | same at first & last row {same_hi*100:.0f}% | unique ids median {np.median(nuniq):.0f}")
print(f"  lowest-V cell : median #switches {np.median(sw_lo):.0f}/95 | same at first & last row {same_lo*100:.0f}%")
print(f"  top-5 highest-V cells overlap first vs last row: mean {ov.mean():.2f}/5")
spread = x[:, -1].max(1) - x[:, -1].min(1)
r = spearmanr(spread, y)[0]; print(f"  Spearman(end-of-window spread, SOH) = {r:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(sw_hi, 40); ax[0].set_title("# identity switches of highest-V cell"); ax[0].set_xlabel("switches (max 95)")
ax[1].hist(ov, bins=np.arange(-.5, 6.5), rwidth=.8); ax[1].set_title("top-5 overlap, first vs last row")
ax[2].hexbin(spread * 0.3 * 1000, y, gridsize=40, mincnt=1, bins="log"); ax[2].set_xlabel("end-window spread (mV)"); ax[2].set_ylabel("SOH")
plt.tight_layout(); out = Path(a.fleet) / "cells_diag.png"; plt.savefig(out, dpi=150); print(f"[{ts()}] saved {out} ({time.time()-t0:.0f}s)")