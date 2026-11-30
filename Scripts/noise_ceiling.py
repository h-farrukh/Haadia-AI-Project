"""
noise_ceiling.py - T3 (label-noise ceiling) + T4 (weighted vs unweighted RFR), vehicle-level out-of-fold.
READ-ONLY on fleet .npz and Processed/noise_check. Writes ONLY new files:
  Processed/noise_ceiling/{oof_seed*.npz, ceiling_stats.json, summary.txt}
  Graphs/noise_ceiling_T3T4.png

  python Scripts\\noise_ceiling.py --max_veh 30 --seeds 1     # quick timing test
  python Scripts\\noise_ceiling.py                            # full (resumable per seed)
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")          # stay light while train.py is running
import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(r"C:\Haadia AI Project")
FLEET = ROOT / "Processed" / "fleet"
OUT = ROOT / "Processed" / "noise_ceiling"
GRAPHS = ROOT / "Graphs"
T1_JSON = ROOT / "Processed" / "noise_check" / "noise_check_stats_dT2.json"
SOH_OK = (0.5, 1.1)
DF = 5                 # same Student-t df as noise_check (for T1 comparison)
LOW_S = 0.25           # [ASSUMPTION] pseudo-clean subset: soc_start <= 25%
W_POW = 2              # weight = (1 - s)^2  (inverse-variance under P1)
S_EDGES = (0.2, 0.3, 0.4)
S_LABELS = ["10-20", "20-30", "30-40", "40-50"]
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def load(fleet, keep_outliers, max_veh):
    files = [f for f in sorted(Path(fleet).glob("vin*.npz")) if ".tmp" not in f.name]
    if max_veh:
        files = files[:max_veh]
    X, y, s, v = [], [], [], []
    for vi, f in enumerate(files):
        with np.load(f) as z:                       # lazy: maps/seqs never read
            soh = z["soh"].astype(float); ss = z["soc_start"].astype(float) / 100.0
            pts = z["pts"].astype(np.float32); out = z["outlier"]
        ok = np.isfinite(soh) & (soh > SOH_OK[0]) & (soh < SOH_OK[1]) & (ss > 0) & (ss < 1) & np.isfinite(pts).all(1)
        if not keep_outliers:                       # [ASSUMPTION] drop flagged outliers (qc plan)
            ok &= out == 0
        X.append(pts[ok]); y.append(soh[ok]); s.append(ss[ok]); v.append(np.full(int(ok.sum()), vi))
    return np.vstack(X), np.concatenate(y), np.concatenate(s), np.concatenate(v)


def make_rf(a, seed):
    # [UNSTATED IN PAPER - DEFAULT CHOICE] RFR hyperparameters
    return RandomForestRegressor(n_estimators=a.n_est, min_samples_leaf=a.min_leaf, max_features=0.5,
                                 max_samples=0.5, n_jobs=a.n_jobs, random_state=seed)


def oof(X, y, s, v, seed, a):
    """Vehicle-level K-fold. Returns OOF predictions: unweighted p0 and weighted p1."""
    rng = np.random.RandomState(seed)
    uv = np.unique(v)
    lut = np.zeros(v.max() + 1, dtype=int)
    lut[rng.permutation(uv)] = np.arange(len(uv)) % a.folds
    fold = lut[v]
    w = (1.0 - s) ** W_POW
    p0, p1 = np.zeros(len(y)), np.zeros(len(y))
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        t = time.time()
        m = make_rf(a, seed).fit(X[tr], y[tr]); p0[te] = m.predict(X[te])
        m = make_rf(a, seed).fit(X[tr], y[tr], sample_weight=w[tr]); p1[te] = m.predict(X[te])
        log(f"  seed {seed} fold {k + 1}/{a.folds}: train {tr.sum():,} / test {te.sum():,}  ({time.time() - t:.0f}s for 2 fits)")
    return p0, p1


def vsum(v, nv, *cols):
    return np.stack([np.bincount(v, weights=c, minlength=nv) for c in cols], 1)   # (nv, ncols)


def t3_from_totals(S):
    n, Sa, Sr, Saa, Sar = S
    ma, mr = Sa / n, Sr / n
    beta = (Sar / n - ma * mr) / (Saa / n - ma * ma)
    alpha = mr - beta * ma
    return alpha, beta, beta * ma / mr          # floor, slope (label-noise variance per a^2), noise share f


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default=str(FLEET)); ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--graphs", default=str(GRAPHS)); ap.add_argument("--max_veh", type=int)
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n_est", type=int, default=100); ap.add_argument("--min_leaf", type=int, default=3)
    ap.add_argument("--n_jobs", type=int, default=1); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--keep_outliers", action="store_true")
    a = ap.parse_args()
    out, graphs = Path(a.out), Path(a.graphs)
    assert out.resolve() != Path(a.fleet).resolve(), "refusing to write into the fleet folder"
    out.mkdir(parents=True, exist_ok=True); graphs.mkdir(parents=True, exist_ok=True)

    X, y, s, v = load(a.fleet, a.keep_outliers, a.max_veh)
    nv = int(v.max()) + 1
    log(f"{len(y):,} samples, {len(np.unique(v))} vehicles")

    P0, P1 = [], []
    for seed in range(a.seeds):
        f = out / f"oof_seed{seed}.npz"
        cfg = f"{len(y)}|{a.folds}|{a.n_est}|{a.min_leaf}|{a.keep_outliers}|{seed}"
        if f.exists():
            with np.load(f) as z:
                if str(z["cfg"]) == cfg:
                    P0.append(z["p0"]); P1.append(z["p1"]); log(f"seed {seed}: loaded cached OOF"); continue
        p0, p1 = oof(X, y, s, v, seed, a)
        np.savez_compressed(f, p0=p0, p1=p1, cfg=np.array(cfg))
        P0.append(p0); P1.append(p1)

    P0, P1 = np.array(P0), np.array(P1)
    mape = lambda P: 100 * np.mean(np.abs(P - y) / y, axis=1)       # per seed
    ape0, ape1 = np.mean(np.abs(P0 - y) / y, 0), np.mean(np.abs(P1 - y) / y, 0)   # seed-averaged per sample
    r2 = np.mean(((P0 - y) / y) ** 2, 0)                                           # seed-averaged, unweighted model
    a2 = 1.0 / (1.0 - s) ** 2
    rng = np.random.RandomState(0)
    uv = np.unique(v)

    # ---- T3: r^2 = alpha + beta * a^2 ; noise share f ; vehicle-cluster bootstrap
    S3 = vsum(v, nv, np.ones_like(y), a2, r2, a2 * a2, a2 * r2)
    alpha, beta, f_share = t3_from_totals(S3.sum(0))
    bt = np.array([t3_from_totals(S3[uv[rng.randint(0, len(uv), len(uv))]].sum(0)) for _ in range(a.boot)])
    t1_beta = None
    if T1_JSON.exists():
        j = json.loads(T1_JSON.read_text()).get("no_flagged_outliers") or json.loads(T1_JSON.read_text()).get("all_plausible")
        t1_beta = float((j["M2_sigma_soc"] ** 2) * DF / (DF - 2))
    T3 = dict(floor_alpha=float(alpha), beta_label_noise_var_per_a2=float(beta), beta_ci95=ci(bt[:, 1]),
              noise_share_f=float(f_share), f_ci95=ci(bt[:, 2]), T1_implied_beta=t1_beta,
              mean_r2=float(r2.mean()), rmse_pct=float(100 * np.sqrt(r2.mean())),
              rmse_pct_if_noise_removed=float(100 * np.sqrt(max(alpha, 0) + 0.0)) if alpha > 0 else None)
    sb = np.digitize(s, S_EDGES)
    T3["mape_by_soc_start_bin_unweighted"] = {S_LABELS[k]: dict(n=int((sb == k).sum()), mape=float(100 * ape0[sb == k].mean()))
                                              for k in range(4) if (sb == k).any()}

    # ---- T4: weighted - unweighted, per subset, paired vehicle bootstrap
    d = ape1 - ape0
    T4 = dict(mape_unweighted_per_seed=mape(P0).tolist(), mape_weighted_per_seed=mape(P1).tolist(), subsets={})
    for name, mask in (("all", np.ones(len(y), bool)), ("low_s<=25", s <= LOW_S), ("high_s>25", s > LOW_S)):
        S4 = vsum(v, nv, mask * d, mask.astype(float))
        pick = lambda: uv[rng.randint(0, len(uv), len(uv))]
        bd = np.array([(lambda p: S4[p, 0].sum() / S4[p, 1].sum())(pick()) for _ in range(a.boot)])
        T4["subsets"][name] = dict(n=int(mask.sum()), mape_unw=float(100 * ape0[mask].mean()), mape_w=float(100 * ape1[mask].mean()),
                                   delta_mape_pp=float(100 * d[mask].mean()), ci95_pp=[100 * x for x in ci(bd)])
    sb_w = {S_LABELS[k]: float(100 * ape1[sb == k].mean()) for k in range(4) if (sb == k).any()}
    T4["mape_by_soc_start_bin_weighted"] = sb_w

    res = dict(config=vars(a), n_samples=int(len(y)), T3=T3, T4=T4)
    (out / "ceiling_stats.json").write_text(json.dumps(res, indent=2, default=str))

    L = [f"samples={len(y):,}  vehicles={len(uv)}  seeds={a.seeds}  folds={a.folds}  (vehicle-level OOF, RFR [UNSTATED IN PAPER - DEFAULT CHOICE])",
         f"MAPE unweighted per seed: {np.round(mape(P0), 3).tolist()}   weighted: {np.round(mape(P1), 3).tolist()}",
         f"== T3  r^2 = alpha + beta*a^2   (a = 1/(1-s))",
         f"  floor alpha={alpha:.2e}   beta={beta:.2e} {np.round(ci(bt[:, 1]), 6).tolist()}   T1-implied beta={t1_beta}",
         f"  noise share f = {f_share:.2f}  95% CI {np.round(ci(bt[:, 2]), 3).tolist()}   (rule of thumb: >=0.20 pursue, <0.10 drop) [ASSUMPTION]",
         f"  RMSE (pct) = {T3['rmse_pct']:.2f}",
         "  MAPE by soc_start bin (unweighted): " + ", ".join(f"{k}: {v_['mape']:.2f}% (n={v_['n']})" for k, v_ in T3["mape_by_soc_start_bin_unweighted"].items()),
         "  MAPE by soc_start bin (weighted):   " + ", ".join(f"{k}: {x:.2f}%" for k, x in sb_w.items()),
         "== T4  weighted - unweighted (negative = weighting helps), paired vehicle bootstrap"]
    L += [f"  {k:10s} n={r_['n']:,}  unw={r_['mape_unw']:.3f}  w={r_['mape_w']:.3f}  delta={r_['delta_mape_pp']:+.3f} pp  CI {np.round(r_['ci95_pp'], 3).tolist()}"
          for k, r_ in T4["subsets"].items()]
    (out / "summary.txt").write_text("\n".join(L)); print("\n".join(L))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = np.quantile(a2, np.linspace(0, 1, 9)); qb = np.clip(np.searchsorted(q, a2, side="right") - 1, 0, 7)
    ma = np.array([a2[qb == k].mean() for k in range(8)]); mr = np.array([r2[qb == k].mean() for k in range(8)])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ma, mr * 1e4, "o"); ax[0].plot(ma, (alpha + beta * ma) * 1e4, "k--")
    ax[0].set_xlabel("a^2 = 1/(1-s)^2"); ax[0].set_ylabel("mean relative squared error (x1e-4)"); ax[0].set_title(f"T3: noise share f={f_share:.2f}")
    ks = [k for k in range(4) if (sb == k).any()]
    ax[1].bar(np.arange(len(ks)) - 0.2, [100 * ape0[sb == k].mean() for k in ks], 0.4, label="unweighted")
    ax[1].bar(np.arange(len(ks)) + 0.2, [100 * ape1[sb == k].mean() for k in ks], 0.4, label="weighted (1-s)^2")
    ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels([S_LABELS[k] for k in ks]); ax[1].set_xlabel("soc_start bin (%)")
    ax[1].set_ylabel("MAPE (%)"); ax[1].legend(); ax[1].set_title("T4")
    fig.tight_layout(); fig.savefig(graphs / "noise_ceiling_T3T4.png", dpi=140); plt.close(fig)
    log(f"saved to {out} and {graphs / 'noise_ceiling_T3T4.png'}")


if __name__ == "__main__":
    main()