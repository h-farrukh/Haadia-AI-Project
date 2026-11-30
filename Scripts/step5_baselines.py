
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HI = ["Mileage","T_ave","Q_ave","Q_med","Q_std","Q_ran","dV_ave","dV_med","dV_std","dV_ran",
      "C_max","C_ave","V_end","T_min","T_min_ave"]
D = pd.read_csv(r"C:\Haadia AI Project\Processed\fleet\pooled_clean.csv")   # already outlier-filtered
X, y, g = D[HI].to_numpy(), D.soh.to_numpy(), D.vin.to_numpy()
n = len(y); GPR_N = 2000            # [ASSUMPTION] GPR trained on a 2000-sample subset (O(n^3))
print(f"{n} samples, {len(set(g))} vehicles | SOH mean {y.mean():.3f} | share <0.85: {(y<0.85).mean():.0%}")

mape = lambda a, b: np.mean(np.abs(a - b) / a) * 100

def make_models(seed):
    sc = lambda m: TransformedTargetRegressor(make_pipeline(StandardScaler(), m), transformer=StandardScaler())
    return {
        "naive: train mean": (DummyRegressor(), slice(None)),
        "linear on mileage": (LinearRegression(), [0]),
        "RFR": (RandomForestRegressor(300, random_state=seed, n_jobs=-1), slice(None)),   # [ASSUMPTION]
 #       "SVR": (sc(SVR(C=3, epsilon=0.1)), slice(None)),                                  # [ASSUMPTION]
 #       "GPR": (sc(GaussianProcessRegressor(ConstantKernel() * RBF(1.0) + WhiteKernel())), slice(None)),
    }

def fit_eval(tr, te, seed):
    res, rf = {}, None
    low = y[te] < 0.85
    for name, (m, cols) in make_models(seed).items():
        t = np.random.RandomState(seed).choice(tr, GPR_N, replace=False) if name == "GPR" else tr
        m.fit(X[t][:, cols], y[t])
        p = m.predict(X[te][:, cols])
        res[name] = (mape(y[te], p), mape(y[te][low], p[low]))
        if name == "RFR": rf = m
    return res, rf

R = {"A": {}, "B": {}}
for seed in range(10):
    p = np.random.RandomState(seed).permutation(n); cut = int(0.8 * n)
    rA, _ = fit_eval(p[:cut], p[cut:], seed)                                   # A: random sample split (paper)
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y, g))
    rB, rf = fit_eval(tr, te, seed)                                            # B: vehicle-level split
    for P, r in (("A", rA), ("B", rB)):
        for k, v in r.items(): R[P].setdefault(k, []).append(v)
    print("seed", seed, "done", flush=True)

print(f"\n{'model':<20}{'A all':>16}{'A <85%':>16}{'B all':>16}{'B <85%':>16}")
for k in R["A"]:
    f = lambda P, i: (lambda a: f"{a.mean():.2f}+-{a.std():.2f}")(np.array(R[P][k])[:, i])
    print(f"{k:<20}{f('A',0):>16}{f('A',1):>16}{f('B',0):>16}{f('B',1):>16}")
imp = rf.feature_importances_
print("\nRFR top features (B):", [(HI[i], round(float(imp[i]), 2)) for i in np.argsort(-imp)[:5]])