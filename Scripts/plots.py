"""plots.py - Table 2, Fig 4/5, low-SOH, LR comparison, SOH vs mileage, example HIs -> Graphs\\"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from palette import *
apply_mpl()

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "axes.axisbelow": True, "font.size": 11, "axes.titleweight": "bold"})

ROOT = Path(r"C:\Haadia AI Project"); FLEET = ROOT / "Processed" / "fleet"
OUT = ROOT / "Graphs"; OUT.mkdir(exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)

VAR = ["m0", "2dsort", "2mod", "1mod", "cnn", "fnn", "lstm", "rnn"]
NAME = {"m0": "M0 3-modal ResNet", "2mod": "2-modal (no 2D)", "1mod": "1-modal (points)",
        "cnn": "CNN (no shortcut)", "fnn": "FNN swap", "lstm": "LSTM swap", "rnn": "RNN swap", "2dsort": "2D-sorted cells (ours)",}
PAPER = {"m0": 2.83, "2mod": 3.81, "1mod": 4.66, "cnn": 3.76, "fnn": 3.21, "lstm": 3.29, "rnn": 3.09, "2dsort": float("nan"),}
PAPER_LR = {"warmup": 2.83, "exp": 2.95, "fixed": 6.28}
RFR = {"A": 1.66, "B": 2.04}      # from handoff (baselines.py); verify before reporting

def tag(v): return "" if v == "m0" else v + "_"
def res(v, proto, lr="warmup"):
    f = FLEET / f"{tag(v)}results_{proto}_{lr}.jsonl"
    return pd.DataFrame([json.loads(l) for l in open(f) if l.strip()]) if f.exists() else None
def ms(df, k):
    return (df[k].mean(), df[k].std(ddof=1) if len(df) > 1 else 0.0)
def safe(fn):
    try: fn(); log(f"ok  {fn.__name__}")
    except Exception as e: log(f"FAIL {fn.__name__}: {e!r}")

# ---------- Table 2 ----------
def table():
    rows = []
    for v in VAR:
        for p in "AB":
            d = res(v, p)
            if d is None: continue
            rows.append(dict(model=NAME[v], protocol=p, n=len(d),
                             MAPE=f"{ms(d,'mape')[0]:.2f} ± {ms(d,'mape')[1]:.2f}",
                             RMSE=f"{ms(d,'rmse')[0]:.2f} ± {ms(d,'rmse')[1]:.2f}",
                             MaxErr=f"{ms(d,'maxerr')[0]:.1f} ± {ms(d,'maxerr')[1]:.1f}",
                             MAPE_lowSOH=f"{ms(d,'mape_low')[0]:.2f}",
                             paper_MAPE=PAPER[v] if p == "A" else "", sec_per_run=round(d.seconds.mean())))
    for lr in ("exp", "fixed"):
        d = res("m0", "A", lr)
        if d is not None:
            rows.append(dict(model=f"M0 LR={lr}", protocol="A", n=len(d), MAPE=f"{ms(d,'mape')[0]:.2f} ± {ms(d,'mape')[1]:.2f}",
                             RMSE=f"{ms(d,'rmse')[0]:.2f}", MaxErr=f"{ms(d,'maxerr')[0]:.1f}",
                             MAPE_lowSOH=f"{ms(d,'mape_low')[0]:.2f}", paper_MAPE=PAPER_LR[lr], sec_per_run=round(d.seconds.mean())))
    t = pd.DataFrame(rows); t.to_csv(OUT / "table2.csv", index=False)
    print(t.to_string(index=False))

# ---------- Fig 5: ablations A vs B (+ low-SOH) ----------
def fig5():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, (k, ttl) in zip(ax, [("mape", "MAPE (%)"), ("mape_low", "Low-SOH MAPE (%)")]):
        vs = [v for v in VAR if res(v, "A") is not None or res(v, "B") is not None]
        x = np.arange(len(vs))
        for j, (p, c) in enumerate([("A", "tab:blue"), ("B", "tab:red")]):
            m, s = [], []
            for v in vs:
                d = res(v, p)
                m.append(ms(d, k)[0] if d is not None else np.nan); s.append(ms(d, k)[1] if d is not None else 0)
            a.bar(x + (j - .5) * .38, m, .38, yerr=s, capsize=3, color=c,
                  label=f"Protocol {p} ({'random sample' if p=='A' else 'by vehicle'})")
        if k == "mape":
            a.scatter(x - .19, [PAPER[v] for v in vs], marker="D", c="k", zorder=5, label="Paper (protocol A)")
            a.axhline(RFR["B"], ls="--", c="tab:red", lw=1, label="RFR, B")
            a.axhline(RFR["A"], ls="--", c="tab:blue", lw=1, label="RFR, A")
        a.set_xticks(x); a.set_xticklabels([NAME[v] for v in vs], rotation=30, ha="right"); a.set_ylabel(ttl)
        a.grid(axis="y", alpha=.3)
    ax[0].legend(fontsize=8); ax[0].set_title("Ablations: random split vs vehicle split"); ax[1].set_title("Low-SOH subset (bottom 10%)")
    fig.tight_layout(); fig.savefig(OUT / "fig5_ablation_A_vs_B.png", dpi=160); plt.close(fig)

# ---------- Fig 4: true vs pred + error distribution (M0, seed 0) ----------
def fig4():
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for r, p in enumerate("AB"):
        z = np.load(FLEET / f"preds_{p}_warmup_s0.npz"); y, pr = z["y"] * 100, z["p"] * 100
        e = (pr - y) / y * 100
        ax[r, 0].scatter(y, pr, s=2, alpha=.25); lim = [y.min(), y.max()]
        ax[r, 0].plot(lim, lim, "k--", lw=1); ax[r, 0].set_xlabel("True SOH (%)"); ax[r, 0].set_ylabel("Predicted SOH (%)")
        ax[r, 0].set_title(f"Protocol {p}, seed 0: MAPE {np.abs(e).mean():.2f}%")
        ax[r, 1].hist(e, bins=80, range=(-15, 15)); ax[r, 1].set_xlabel("Relative error (%)"); ax[r, 1].set_ylabel("Count")
        ax[r, 1].set_title(f"Error distribution (mean {e.mean():+.2f}%, std {e.std():.2f}%)")
    fig.tight_layout(); fig.savefig(OUT / "fig4_true_vs_pred.png", dpi=160); plt.close(fig)

# ---------- LR comparison ----------
def fig_lr():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, 101)
    ax[0].plot(ep, np.where(ep <= 10, ep * 1e-5 + 1e-5, 1.1e-4 * np.exp(-0.05 * (ep - 10))), label="warmup + exp")
    ax[0].plot(ep, 1e-4 * np.exp(-0.05 * (ep - 1)), label="exp only"); ax[0].plot(ep, np.full(100, 2e-5), label="fixed")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("LR"); ax[0].legend(); ax[0].set_title("Schedules (Supp. Eq. S3)")
    lrs = [l for l in ("warmup", "exp", "fixed") if res("m0", "A", l) is not None]
    m = [ms(res("m0", "A", l), "mape") for l in lrs]
    ax[1].bar(lrs, [a for a, _ in m], yerr=[b for _, b in m], capsize=3, label="Ours (n in table2.csv)")
    ax[1].scatter(lrs, [PAPER_LR[l] for l in lrs], c="k", marker="D", zorder=5, label="Paper")
    ax[1].set_ylabel("MAPE (%)"); ax[1].legend(); ax[1].set_title("LR schedule, protocol A")
    fig.tight_layout(); fig.savefig(OUT / "fig_lr_comparison.png", dpi=160); plt.close(fig)

# ---------- Fig 2h + example HIs (from train cache) ----------
def fig_data():
    z = np.load(FLEET / "train_cache.npz")
    p, y = z["p"], z["y"] * 100
    km = p[:, 0]
    sel = np.random.RandomState(0).permutation(len(y))[:10000]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(km[sel], y[sel], s=2, alpha=.2)
    b = pd.qcut(km, 20, duplicates="drop"); g = pd.DataFrame(dict(km=km, y=y)).groupby(b, observed=True).median()
    ax.plot(g.km, g.y, "r-", lw=2, label="binned median"); ax.set_xlabel("Mileage (km)"); ax.set_ylabel("SOH (%)")
    ax.set_title("SOH vs mileage (Fig 2h analogue)"); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "fig2h_soh_vs_mileage.png", dpi=160); plt.close(fig)
    s = z["s"]; m = z["m"]
    hi, lo = int(np.argmax(y)), int(np.argmin(y))
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for a, i, n in [(ax[0, 0], hi, "highest"), (ax[0, 1], lo, "lowest")]:
        im = a.imshow(m[i].astype(np.float32) * 0.3 + 3.8, aspect="auto", origin="lower")
        a.set_title(f"2D cell-voltage map, {n} SOH ({y[i]:.1f}%)"); a.set_xlabel("Cell #"); a.set_ylabel("Time step (voltage rising)")
        fig.colorbar(im, ax=a, label="V")
    v = np.linspace(3.900, 4.050, 151)
    for i, n in [(hi, "high SOH"), (lo, "low SOH")]:
        ax[1, 0].plot(v, s[i, 0], label=n); ax[1, 1].plot(v, s[i, 1], label=n)
    ax[1, 0].set_title("Q_HI (Ah)"); ax[1, 1].set_title("T_HI (°C)")
    for a in ax[1]: a.set_xlabel("Max cell voltage (V)"); a.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_example_HI.png", dpi=160); plt.close(fig)

if __name__ == "__main__":
    for f in (table, fig5, fig4, fig_lr, fig_data): safe(f)
    log(f"done -> {OUT}")