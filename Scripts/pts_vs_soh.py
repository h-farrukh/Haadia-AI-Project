"""pts_vs_soh.py - each of the 15 HI points vs SOH: scatter + Spearman + partial (|mileage) + permutation importance."""
import argparse, time
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

NAMES = ["Mileage","T_ave","Q_ave","Q_med","Q_std","Q_ran","dV_ave","dV_med","dV_std","dV_ran",
         "C_max","C_ave","V_end","T_min","T_min_ave"]
ap = argparse.ArgumentParser(); ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet")
ap.add_argument("--n", type=int, default=40000); a = ap.parse_args()
t0 = time.time(); fleet = Path(a.fleet)
z = np.load(fleet / "train_cache.npz"); sel = np.sort(np.random.RandomState(0).permutation(len(z["y"]))[:a.n])
P, y, v = z["p"][sel].astype(np.float64), z["y"][sel].astype(np.float64), z["v"][sel]
print(f"[{time.strftime('%H:%M:%S')}] N={len(y)}")

rho = np.array([spearmanr(P[:, j], y)[0] for j in range(15)])
rm = rankdata(P[:, 0]); ry = rankdata(y)
def resid(r): b = np.polyfit(rm, r, 1); return r - np.polyval(b, rm)
prho = np.array([np.corrcoef(resid(rankdata(P[:, j])), resid(ry))[0, 1] if j else np.nan for j in range(15)])

tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(P, groups=v))
rf = RandomForestRegressor(200, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(P[tr], y[tr])
pi = permutation_importance(rf, P[te][:10000], y[te][:10000], n_repeats=3, random_state=0, n_jobs=-1)
print(f"{'feature':10s} {'rho':>7s} {'rho|mil':>8s} {'perm_imp':>9s}")
for j in np.argsort(-np.abs(rho)): print(f"{NAMES[j]:10s} {rho[j]:7.3f} {prho[j]:8.3f} {pi.importances_mean[j]:9.5f}")

fig, ax = plt.subplots(3, 5, figsize=(20, 11))
for j, a_ in enumerate(ax.ravel()):
    a_.hexbin(P[:, j], y, gridsize=35, mincnt=1, bins="log", cmap="viridis")
    a_.set_title(f"{NAMES[j]}  rho={rho[j]:.2f}", fontsize=10); a_.set_ylabel("SOH" if j % 5 == 0 else "")
plt.tight_layout(); p1 = fleet / "pts_vs_soh_scatter.png"; plt.savefig(p1, dpi=130); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(15, 5)); o = np.argsort(np.abs(rho))
ax[0].barh(np.array(NAMES)[o], rho[o]); ax[0].set_title("Spearman rho vs SOH")
ax[1].barh(np.array(NAMES)[o], np.nan_to_num(prho[o])); ax[1].set_title("Partial rho (mileage removed)")
ax[2].barh(np.array(NAMES)[np.argsort(pi.importances_mean)], np.sort(pi.importances_mean)); ax[2].set_title("RF permutation importance (vehicle-held-out)")
plt.tight_layout(); p2 = fleet / "pts_vs_soh_importance.png"; plt.savefig(p2, dpi=130)
print(f"[{time.strftime('%H:%M:%S')}] saved {p1}, {p2} ({time.time()-t0:.0f}s)")