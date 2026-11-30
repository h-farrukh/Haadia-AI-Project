"""
noise_check.py - T1/T2: is SOH-label noise ~ 1/(1 - soc_start)?  (P1 of our derivation)
READ-ONLY on the fleet .npz files. Writes ONLY new files:
  Processed/noise_check/{pairs_*.npz, noise_check_stats.json, summary.txt}
  Graphs/noise_check_T1T2.png

  python noise_check.py --max_veh 20     # quick test
  python noise_check.py                  # full fleet
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")          # stay light while train.py is running
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as tdist, rankdata

ROOT = Path(r"C:\Haadia AI Project")
FLEET = ROOT / "Processed" / "fleet"
OUT = ROOT / "Processed" / "noise_check"
GRAPHS = ROOT / "Graphs"
SOH_OK = (0.5, 1.1)       # same plausibility range as qc step
MAX_GAP_D = 2.0           # [ASSUMPTION] two charges <= 2 days apart share the same true capacity
DF = 5                    # [ASSUMPTION] Student-t df for heavy-tailed label noise
PT_TAVE, PT_CAVE = 1, 11  # pts column indices: T_ave, C_ave (Table 1 order)
FEATS = ["A = 1/(1-s) term", "C_ave", "|dT|", "T_ave", "gap_days"]
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def load_pairs(fleet, drop_outliers, max_veh, max_dT=None):
    """Non-overlapping same-vehicle pairs of consecutive charges <= MAX_GAP_D days apart."""
    files = [f for f in sorted(Path(fleet).glob("vin*.npz")) if ".tmp" not in f.name]
    if max_veh:
        files = files[:max_veh]
    P = {k: [] for k in ("v", "ai", "aj", "d", "gap", "c", "dT", "T")}
    for vi, f in enumerate(files):
        with np.load(f) as z:                      # lazy: maps/seqs are never read
            soh = z["soh"].astype(float); s = z["soc_start"].astype(float) / 100.0
            day = z["day"].astype(float); pts = z["pts"]; out = z["outlier"]
        ok = np.isfinite(soh) & (soh > SOH_OK[0]) & (soh < SOH_OK[1]) & (s > 0) & (s < 1)
        if drop_outliers:
            ok &= out == 0
        idx = np.flatnonzero(ok)
        idx = idx[np.argsort(day[idx], kind="stable")]
        i = 0
        while i + 1 < len(idx):
            a, b = idx[i], idx[i + 1]
            if day[b] - day[a] <= MAX_GAP_D and (max_dT is None or abs(pts[a, PT_TAVE] - pts[b, PT_TAVE]) <= max_dT):
                P["v"].append(vi)
                P["d"].append((soh[a] - soh[b]) / (0.5 * (soh[a] + soh[b])))
                P["ai"].append(1 / (1 - s[a])); P["aj"].append(1 / (1 - s[b]))
                P["gap"].append(day[b] - day[a])
                P["c"].append(0.5 * (pts[a, PT_CAVE] + pts[b, PT_CAVE]))
                P["T"].append(0.5 * (pts[a, PT_TAVE] + pts[b, PT_TAVE]))
                P["dT"].append(abs(pts[a, PT_TAVE] - pts[b, PT_TAVE]))
                i += 2
            else:
                i += 1
    P = {k: np.asarray(v, dtype=float) for k, v in P.items()}
    P["v"] = P["v"].astype(int)
    log(f"  {len(files)} vehicles -> {len(P['d']):,} pairs (outliers dropped={drop_outliers})")
    return P


def scale_fn(model, th, ai, aj):
    if model == "M0":                                        # constant noise
        return np.exp(th[0]) * np.ones_like(ai)
    if model == "M1":                                        # pure SOC_s noise, std ~ 1/(1-s)
        return np.exp(th[0]) * np.sqrt(ai ** 2 + aj ** 2)
    if model == "M2":                                        # SOC_s noise + constant floor
        return np.sqrt(np.exp(2 * th[0]) * (ai ** 2 + aj ** 2) + np.exp(2 * th[1]))
    if model == "Mp":                                        # free exponent: std ~ (1-s)^-p
        return np.exp(th[0]) * np.sqrt(ai ** (2 * th[1]) + aj ** (2 * th[1]))


def fit(model, ai, aj, d, x0=None):
    l0 = np.log(1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9)
    if x0 is None:
        x0 = {"M0": [l0], "M1": [l0 - 0.5], "M2": [l0 - 0.5, l0 - 1], "Mp": [l0 - 0.5, 1.0]}[model]

    def nll(th):
        sc = scale_fn(model, th, ai, aj)
        if not np.all(np.isfinite(sc)) or np.any(sc <= 0):
            return 1e18
        return -(tdist.logpdf(d / sc, DF) - np.log(sc)).sum()
    r = minimize(nll, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-3, maxiter=2000))
    return r.x, float(r.fun)


def rank_ols(P):
    """Standardised rank regression of |d| on candidate noise drivers (partial Spearman-like)."""
    A = np.sqrt(P["ai"] ** 2 + P["aj"] ** 2)
    X = np.column_stack([A, P["c"], P["dT"], P["T"], P["gap"]])
    X = np.column_stack([(rankdata(c) - 0.5 * (len(c) + 1)) / len(c) for c in X.T])
    y = rankdata(np.abs(P["d"])); y = (y - y.mean()) / len(y)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def binned(P, nb=10):
    A = np.sqrt(P["ai"] ** 2 + P["aj"] ** 2)
    edges = np.quantile(A, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(edges, A, side="right") - 1, 0, nb - 1)
    xs, ys = [], []
    for k in range(nb):
        m = b == k
        if m.sum() >= 30:
            d = P["d"][m]
            xs.append(np.median(A[m])); ys.append(1.4826 * np.median(np.abs(d - np.median(d))))
    xs, ys = np.array(xs), np.array(ys)
    slope = np.polyfit(np.log(xs), np.log(ys), 1)[0] if len(xs) >= 3 else np.nan
    return xs, ys, float(slope)


def boot(P, th_p, B, seed=0):
    """Vehicle-cluster bootstrap for exponent p and rank-OLS coefficients."""
    rng = np.random.RandomState(seed)
    order = np.argsort(P["v"], kind="stable")
    _, start = np.unique(P["v"][order], return_index=True)
    groups = np.split(order, start[1:])
    ps, bs = [], []
    for b in range(B):
        ix = np.concatenate([groups[k] for k in rng.randint(0, len(groups), len(groups))])
        Q = {k: P[k][ix] for k in ("ai", "aj", "d", "c", "dT", "T", "gap")}
        ps.append(fit("Mp", Q["ai"], Q["aj"], Q["d"], x0=th_p)[0][1])
        bs.append(rank_ols(Q))
        if (b + 1) % 25 == 0:
            log(f"    bootstrap {b + 1}/{B}")
    return np.array(ps), np.array(bs)


def analyse(P, B):
    ai, aj, d = P["ai"], P["aj"], P["d"]
    res, nll = {}, {}
    for m in ("M0", "M1", "M2", "Mp"):
        th, f = fit(m, ai, aj, d)
        res[m], nll[m] = th, f
    k = {"M0": 1, "M1": 1, "M2": 2, "Mp": 2}
    aic = {m: 2 * k[m] + 2 * nll[m] for m in res}
    s1, tau = np.exp(res["M2"][0]), np.exp(res["M2"][1])
    soc_var = s1 ** 2 * (ai ** 2 + aj ** 2)
    xs, ys, slope = binned(P)
    ps, bs = boot(P, res["Mp"], B) if B else (np.array([np.nan]), np.zeros((1, len(FEATS))))
    beta = rank_ols(P)
    out = dict(
        n_pairs=int(len(d)), n_vehicles=int(len(np.unique(P["v"]))),
        d_robust_sigma=float(1.4826 * np.median(np.abs(d - np.median(d)))),
        dAIC_vs_M0={m: float(aic[m] - aic["M0"]) for m in ("M1", "M2", "Mp")},
        p_hat=float(res["Mp"][1]), p_ci95=[float(np.nanpercentile(ps, 2.5)), float(np.nanpercentile(ps, 97.5))],
        P1_predicts_p=1.0,
        M2_sigma_soc=float(s1), M2_tau_floor=float(tau),
        M2_soc_variance_share_median=float(np.median(soc_var / (soc_var + tau ** 2))),
        binned_loglog_slope=slope, binned_A=xs.tolist(), binned_sigma=ys.tolist(),
        rank_ols={f: dict(beta=float(beta[i]), ci95=[float(np.percentile(bs[:, i], 2.5)),
                                                    float(np.percentile(bs[:, i], 97.5))])
                  for i, f in enumerate(FEATS)})
    return out


def plot(results, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.2), squeeze=False)
    for a, (name, r) in zip(ax[0], results.items()):
        x, y = np.array(r["binned_A"]), np.array(r["binned_sigma"])
        a.loglog(x, y, "o-", label="observed (robust sigma of pair diff)")
        a.loglog(x, y[0] * x / x[0], "k--", label="slope 1 (P1 prediction)")
        a.set_xlabel("A = sqrt(a_i^2 + a_j^2),  a = 1/(1-soc_start)"); a.set_ylabel("robust sigma of relative SOH diff")
        a.set_title(f"{name}: slope={r['binned_loglog_slope']:.2f}, p={r['p_hat']:.2f} {r['p_ci95']}", fontsize=9)
        a.legend(fontsize=7); a.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default=str(FLEET)); ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--graphs", default=str(GRAPHS))
    ap.add_argument("--max_veh", type=int); ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--max_dT", type=float)    # [ASSUMPTION] try 2 (deg C)
    a = ap.parse_args()
    tag = f"_dT{a.max_dT:g}" if a.max_dT else ""
    out, graphs = Path(a.out), Path(a.graphs)
    assert out.resolve() != Path(a.fleet).resolve(), "refusing to write into the fleet folder"
    out.mkdir(parents=True, exist_ok=True); graphs.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, drop in (("all_plausible", False), ("no_flagged_outliers", True)):
        log(f"variant: {name}")
        P = load_pairs(a.fleet, drop, a.max_veh, a.max_dT)
        if len(P["d"]) < 200:
            log("  too few pairs, skipping"); continue
        np.savez_compressed(out / f"pairs_{name}{tag}.npz", **P)
        results[name] = analyse(P, a.boot)
    (out / f"noise_check_stats{tag}.json").write_text(json.dumps(results, indent=2))
    plot(results, graphs / f"noise_check_T1T2{tag}.png")

    lines = []
    for name, r in results.items():
        lines += [f"== {name}: {r['n_pairs']:,} pairs, {r['n_vehicles']} vehicles, robust sigma(d)={r['d_robust_sigma']:.4f}",
                  f"  dAIC vs constant-noise M0 (negative = better): {r['dAIC_vs_M0']}",
                  f"  exponent p = {r['p_hat']:.2f}  95% CI {r['p_ci95']}   (P1 predicts 1; ~0 = not SOC-driven)",
                  f"  binned log-log slope = {r['binned_loglog_slope']:.2f}",
                  f"  M2: sigma_soc={r['M2_sigma_soc']:.4f}  floor tau={r['M2_tau_floor']:.4f}  "
                  f"median SOC-variance share={r['M2_soc_variance_share_median']:.2f}",
                  "  rank-OLS (std. beta [95% CI]) on |d|:"]
        lines += [f"    {f:18s} {v['beta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for f, v in r["rank_ols"].items()]
    (out / f"summary{tag}.txt").write_text("\n".join(lines))
    print("\n".join(lines))
    log(f"saved to {out} and {graphs / f'noise_check_T1T2{tag}.png'}")


if __name__ == "__main__":
    main()