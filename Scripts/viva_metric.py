from pathlib import Path
import numpy as np

base_dir = Path(r"C:\Haadia AI Project\Processed")
files = sorted((base_dir / "fleet").glob("preds_B_warmup_s*.npz"))
if not files:
    files = sorted(base_dir.rglob("preds_B_warmup_s*.npz"))
if not files:
    raise FileNotFoundError(f"No preds_B_warmup_s*.npz files found under {base_dir}")

print(f"Found {len(files)} prediction files. Evaluating first 3:\n")

for f in files[:3]:
    z = np.load(f)
    # Handle standard y/p keys safely
    y = z["y"].ravel()
    p = z["p"].ravel()
    e = p - y
    ape = np.abs(e) / np.maximum(np.abs(y), 1e-8) * 100

    # Split low-SOH (< 0.85) vs higher-SOH (>= 0.85) to quantify relative penalty asymmetry
    low = y < 0.85
    low_str = (
        f"lowSOH(<0.85) MAPE={ape[low].mean():.2f}% (MAE={np.abs(e[low]).mean()*100:.2f}%)"
        if low.any() else "lowSOH=none"
    )
    hi_str = (
        f"hiSOH(>=0.85) MAPE={ape[~low].mean():.2f}% (MAE={np.abs(e[~low]).mean()*100:.2f}%)"
        if (~low).any() else ""
    )

    print(
        f"{f.name:28s} | "
        f"MAPE {ape.mean():.2f}% | medAPE {np.median(ape):.2f}% | "
        f"RMSE% {np.sqrt((e**2).mean())*100:.2f}% | MAE% {np.abs(e).mean()*100:.2f}% | "
        f"p95 {np.percentile(ape, 95):.2f}% | max {ape.max():.1f}% | bias {e.mean()*100:+.2f}%"
    )
    print(f"   -> Tail/Median ratio: {ape.max()/np.median(ape):.1f}x | {low_str} vs {hi_str}\n")