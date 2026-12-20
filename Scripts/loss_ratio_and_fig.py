"""loss_ratio_and_fig.py - test-to-train loss ratio table and one 3-panel loss figure for D3.

Reads only the hist .npz files that train4.py already saved:
    {prefix}{variant}hist_{proto}_warmup_s{seed}.npz   (hist: epoch, train, val, test; final_test_mse)
Writes new files only:
    <out>/loss_ratios.csv        one row per variant and seed
    <out>/loss_ratios_summary.txt  min to max per variant, for the [VERIFY: ...] tags in the tex
    <out>/fig_loss_curves_s<seed>.png   three panels, same y-range

Ratio definitions (both are printed, the tex sentence says which one it uses):
    final_ratio = test MSE at the last logged epoch / train MSE at the last logged epoch
    ckpt_ratio  = test MSE of the best-validation checkpoint / train MSE at the last logged epoch

Example (Windows):
    python Scripts\\loss_ratio_and_fig.py --dir "C:\\Haadia AI Project\\Processed\\fleet" ^
        --out "C:\\Haadia AI Project\\Graphs" --seeds 0 1 2 --fig_seed 2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARIANTS = {"M0": "", "M0 + sorted 2D map": "2dsort_", "2-modal": "2mod_"}

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True, help="folder that holds the hist .npz files")
ap.add_argument("--out", required=True, help="folder for the csv, txt and png")
ap.add_argument("--prefix", default="cap_amp_gval_", help="run tag used by the grouped-validation runs")
ap.add_argument("--proto", default="B")
ap.add_argument("--mode", default="warmup")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--fig_seed", type=int, default=2)
a = ap.parse_args()

src, out = Path(a.dir), Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def path(var_tag, seed):
    return src / f"{a.prefix}{var_tag}hist_{a.proto}_{a.mode}_s{seed}.npz"


rows, curves = [], {}
for name, tag in VARIANTS.items():
    for s in a.seeds:
        p = path(tag, s)
        if not p.exists():
            print(f"missing: {p}")
            continue
        z = np.load(p)
        h = np.asarray(z["hist"], dtype=float)
        if h.shape[1] < 4:
            print(f"skip {p.name}: no test column (shape {h.shape})")
            continue
        ep, tr, va, te = h[-1, 0], h[-1, 1], h[-1, 2], h[-1, 3]
        ck = float(z["final_test_mse"])
        rows.append(dict(variant=name, seed=s, last_epoch=int(ep), train_mse=tr, val_mse=va,
                         test_mse_last=te, test_mse_ckpt=ck,
                         final_ratio=te / tr, ckpt_ratio=ck / tr,
                         best_val_epoch=int(h[np.argmin(h[:, 2]), 0])))
        curves[(name, s)] = (h, ck)

if not rows:
    raise SystemExit("no hist files found; check --dir and --prefix")

df = pd.DataFrame(rows)
df.to_csv(out / "loss_ratios.csv", index=False)

lines = [f"prefix={a.prefix} proto={a.proto} mode={a.mode} seeds={a.seeds}", ""]
for name in VARIANTS:
    d = df[df.variant == name]
    if d.empty:
        continue
    lines.append(f"{name}: n={len(d)} seeds {sorted(d.seed.tolist())}")
    lines.append(f"  final-epoch test/train: {d.final_ratio.min():.1f} to {d.final_ratio.max():.1f}"
                 f"  (mean {d.final_ratio.mean():.1f})")
    lines.append(f"  best-val-checkpoint test / final train: {d.ckpt_ratio.min():.1f} to {d.ckpt_ratio.max():.1f}")
    lines.append(f"  best-val epoch: {d.best_val_epoch.tolist()}")
txt = "\n".join(lines)
(out / "loss_ratios_summary.txt").write_text(txt, encoding="utf-8")
print(txt)
print(df.round(5).to_string(index=False))

# figure: same y-range in all panels
have = [n for n in VARIANTS if (n, a.fig_seed) in curves]
if have:
    allv = np.concatenate([curves[(n, a.fig_seed)][0][:, 1:4].ravel() for n in have])
    lo, hi = np.nanmin(allv[allv > 0]) * 0.7, np.nanmax(allv) * 1.5
    fig, ax = plt.subplots(1, len(have), figsize=(4.6 * len(have), 3.8), sharey=True, squeeze=False)
    for x, n in zip(ax[0], have):
        h, ck = curves[(n, a.fig_seed)]
        x.plot(h[:, 0], h[:, 1], lw=2, color="#1f77b4", label="Train")
        x.plot(h[:, 0], h[:, 2], lw=1.4, color="#ff7f0e", label="Validation")
        x.plot(h[:, 0], h[:, 3], lw=1.4, color="#2ca02c", label="Test (not used for selection)")
        x.axhline(ck, color="#d62728", ls="--", lw=1.2, label="Test at best-validation checkpoint")
        x.set_yscale("log"); x.set_ylim(lo, hi)
        x.set_title(n, fontsize=10); x.set_xlabel("Epoch"); x.grid(True, which="both", alpha=.25)
    ax[0][0].set_ylabel("MSE (log scale, lower is better)")
    ax[0][0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / f"fig_loss_curves_s{a.fig_seed}.png", dpi=200)
    print(f"saved {out / f'fig_loss_curves_s{a.fig_seed}.png'}")
else:
    print(f"no complete curves for seed {a.fig_seed}; figure skipped")
