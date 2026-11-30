"""
ocv_diag.py - why are there no OCV anchors? Reads Processed\\ocv_pilot\\*.npz (no raw data needed).
  python ocv_diag.py
"""
import time
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Haadia AI Project")
IN_DIR = ROOT / "Processed" / "ocv_pilot"
GRAPHS = ROOT / "Graphs" / "ocv"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


D = {k: [] for k in ["rest_s", "i_start", "v_start", "i_prev", "v_prev", "soc_start", "vmax_end", "tmin_start"]}
vins = []
for f in sorted(IN_DIR.glob("vin*.npz")):
    z = np.load(f)
    for k in D:
        D[k].append(z[k].astype(float))
    vins.append(str(z["vin"]))
D = {k: np.concatenate(v) for k, v in D.items()}
n = len(D["rest_s"])
log(f"{len(vins)} vehicles, {n} segments")

r, i0, ip = D["rest_s"], D["i_start"], D["i_prev"]
pct = lambda m: f"{m.sum():6d} ({100 * m.mean():5.1f}%)"
print("\n-- conditions --")
for name, m in [("rest_s >= 3600", r >= 3600), ("rest_s >= 1800", r >= 1800), ("rest_s >= 600", r >= 600),
                ("|i_start| < 2 A", np.abs(i0) < 2), ("|i_start| < 10 A", np.abs(i0) < 10),
                ("|i_prev| < 2 A", np.abs(ip) < 2),
                ("rest>=3600 & |i_start|<2", (r >= 3600) & (np.abs(i0) < 2)),
                ("rest>=3600 & |i_start|<10", (r >= 3600) & (np.abs(i0) < 10))]:
    print(f"{name:28s} {pct(m)}")

q = [0, 5, 25, 50, 75, 95, 100]
print("\n-- quantiles", q)
print("rest_s   :", np.round(np.percentile(r, q), 0))
print("i_start  :", np.round(np.percentile(i0, q), 1))
print("i_prev   :", np.round(np.percentile(ip, q), 1))
print("v_start  :", np.round(np.percentile(D["v_start"], q), 3))
print("soc_start:", np.round(np.percentile(D["soc_start"], q), 1))

print("\n-- v_start by BMS soc_start bin (all segments) --")
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60.01)]:
    m = (D["soc_start"] >= lo) & (D["soc_start"] < hi)
    if m.sum() > 5:
        v = D["v_start"][m]
        print(f"soc {lo:2d}-{hi:2.0f}: n={m.sum():5d}  v_start median {np.median(v):.3f}  IQR {np.percentile(v, 25):.3f}-{np.percentile(v, 75):.3f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    GRAPHS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(D["soc_start"], D["v_start"], s=4, c=np.clip(np.abs(i0), 0, 100), cmap="viridis")
    ax[0].set(xlabel="BMS soc_start (%)", ylabel="v_start = vmax[s] (V)", title="colour = |i_start| (A, capped 100)")
    ax[1].hist(np.log10(np.maximum(r, 1)), bins=60)
    ax[1].set(xlabel="log10(rest_s)", title="gap before first charging frame")
    fig.tight_layout()
    fig.savefig(GRAPHS / "anchor_diag.png", dpi=130)
    log(f"saved {GRAPHS / 'anchor_diag.png'}")
except ImportError:
    log("matplotlib missing, skipped plot")