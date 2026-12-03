import pandas as pd
import glob
import json
from pathlib import Path
from scipy import stats

files = sorted(glob.glob(r"..\Processed\fleet\abl30_*results_*.jsonl"))
print("Found files:", [Path(f).name for f in files])

rows = []
for f in files:
    fn = Path(f).name
    var = "2mod" if "2mod" in fn else "m0"
    with open(f) as fh:
        for line in fh:
            rows.append(dict(file=fn, variant=var, **json.loads(line)))

df = pd.DataFrame(rows)
print("\n=== PER-SEED RESULTS ===")
print(df[["variant", "protocol", "seed", "mape", "rmse", "mape_low", "seconds"]].to_string(index=False))

piv = df.groupby(["variant", "protocol"])["mape"].agg(["mean", "std", "count"]).unstack()
print("\n=== SUMMARY (MEAN & STD) ===")
print(piv.round(3))

print("\n=== GENERALIZATION GAP (B - A) ===")
for v in piv.index:
    b_mean = piv.loc[v, ("mean", "B")]
    a_mean = piv.loc[v, ("mean", "A")]
    print(f"{v:5s}: B ({b_mean:.3f}) - A ({a_mean:.3f}) = {b_mean - a_mean:+.3f} pts")

p_m0 = df[df.variant == "m0"].pivot(index="seed", columns="protocol", values="mape")
p_2m = df[df.variant == "2mod"].pivot(index="seed", columns="protocol", values="mape")
if {"A", "B"}.issubset(p_m0.columns) and {"A", "B"}.issubset(p_2m.columns):
    gap_m0 = p_m0["B"] - p_m0["A"]
    gap_2m = p_2m["B"] - p_2m["A"]
    t_res = stats.ttest_rel(gap_m0, gap_2m)
    print(f"\nPaired gap reduction (m0 vs 2mod): {gap_m0.mean():.3f} -> {gap_2m.mean():.3f} (p={t_res.pvalue:.3g})")