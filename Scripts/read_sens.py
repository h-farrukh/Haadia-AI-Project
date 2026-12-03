import glob
import json
from pathlib import Path
import pandas as pd

files = sorted(glob.glob(r"..\Processed\fleet\sens_*results_B_warmup*.jsonl"))
print(f"Found {len(files)} sensitivity files:", [Path(f).name for f in files], "\n")

rows = []
for f in files:
    tag = Path(f).name.split("results")[0].rstrip("_")
    with open(f) as fh:
        for line in fh:
            rows.append(dict(tag=tag, **json.loads(line)))

df = pd.DataFrame(rows)

# Summary table grouped by hyperparameter tag
summary = df.groupby("tag")[["mape", "mape_low", "rmse", "seconds"]].agg(["mean", "std"]).round(3)
print("=== PART 3: HYPERPARAMETER SENSITIVITY SUMMARY (30 EPOCHS, PROTOCOL B) ===")
print(summary.to_string())

# Compare every sweep setting against sens_base_amp (2x baseline seed std rule)
base_tag = [t for t in summary.index if "sens_base" in t][0]
base_mean = summary.loc[base_tag, ("mape", "mean")]
base_std = summary.loc[base_tag, ("mape", "std")]
threshold = 2 * base_std

print(f"\n=== SENSITIVITY CHECK VS {base_tag} (mean={base_mean:.3f}%, seed_std={base_std:.3f}%, 2x_std={threshold:.3f} pts) ===")
for tag in summary.index:
    if tag == base_tag:
        continue
    m = summary.loc[tag, ("mape", "mean")]
    diff = m - base_mean
    flag = "SENSITIVE (>2x seed std)" if abs(diff) > threshold else "Robust (<=2x seed std)"
    print(f"{tag:18s} | MAPE = {m:.3f}% | delta = {diff:+.3f} pts | {flag}")