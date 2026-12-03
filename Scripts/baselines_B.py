"""baselines_B.py - SVR/RFR/GPR on the 15 HI points, Protocol B (same split as train4.py)."""
import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C

def safe_path(p):
    k, q = 2, p
    while q.exists():
        q = p.with_name(f"{p.stem}_v{k}{p.suffix}"); k += 1
    return q

def metrics(y, p, thr):
    e = np.abs(y - p) / y * 100; lo = y <= thr
    return dict(mape=e.mean(), rmse=np.sqrt(np.mean((y - p) ** 2)) * 100, maxerr=e.max(),
                mape_low=e[lo].mean() if lo.any() else np.nan, n_test=len(y))

ap = argparse.ArgumentParser()
ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet")
ap.add_argument("--seeds", default="0-4")
ap.add_argument("--models", nargs="+", default=["rfr", "svr", "gpr"])
ap.add_argument("--gpr-n", type=int, default=3000)   # [ASSUMPTION] GPR is O(n^3): train on a random subsample
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args()

fleet = Path(a.fleet)
z = np.load(fleet / "train_cache.npz")
P, Y, V = z["p"].astype(np.float64), z["y"].astype(np.float64), z["v"]
assert np.isfinite(P).all() and np.isfinite(Y).all()
thr = float(np.quantile(Y, 0.10))
lo, _, hi = a.seeds.partition("-"); seeds = range(int(lo), int(hi or lo) + 1)
out = safe_path(fleet / "cap_baselines_B.jsonl")
print(f"N={len(Y)} thr={thr:.3f} -> {out}", flush=True)

for sd in seeds:
    idx = np.arange(len(Y))
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=sd).split(idx, groups=V))
    p0 = P[tr].min(0); pr = np.maximum(P[tr].max(0) - p0, 1e-6)     # min-max, fit on train only
    Xtr, Xte = (P[tr] - p0) / pr, (P[te] - p0) / pr
    for name in a.models:
        t0 = time.time(); xt, yt = Xtr, Y[tr]
        if name == "rfr":    # [ASSUMPTION] sklearn-ish defaults; paper hyperparameters unstated
            m = RandomForestRegressor(n_estimators=200, n_jobs=a.jobs, random_state=sd)
        elif name == "svr":  # [ASSUMPTION] RBF, C=10, epsilon=0.005
            m = SVR(kernel="rbf", C=10, epsilon=0.005)
        else:                # [ASSUMPTION] RBF + white noise, subsampled
            s = np.random.RandomState(sd).permutation(len(tr))[:a.gpr_n]; xt, yt = Xtr[s], Y[tr][s]
            m = GaussianProcessRegressor(C(1.0) * RBF(np.ones(15)) + WhiteKernel(1e-3),
                                         normalize_y=True, random_state=sd)
        m.fit(xt, yt)
        r = dict(model=name, protocol="B", seed=sd, seconds=round(time.time() - t0),
                 **{k: float(v) for k, v in metrics(Y[te], m.predict(Xte), thr).items()})
        with open(out, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(f"[{time.strftime('%H:%M:%S')}] ==> {r}", flush=True)