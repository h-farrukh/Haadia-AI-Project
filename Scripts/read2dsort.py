from pathlib import Path
import pandas as pd
from scipy import stats

d = pd.read_csv(r"..\Processed\all_results_union.csv")
d["fname"] = d["File"].apply(lambda p: Path(p).name.lower())

# Exclude backup folders and short smoke/testcurve runs
is_backup = d["File"].str.contains(r"\\backup\\", case=False, regex=True)
is_smoke = d["fname"].str.startswith(("smoke_", "testcurve_", "curve_"))
is_full = (d["epochs"] >= 50) | (d["model"].notna())
d = d[(~is_backup) & (~is_smoke) & is_full].copy()

def get_pipeline(row):
    f = row["File"].lower()
    if "fleet_paper" in f or "paper_amp" in f:
        return "paper_amp"
    if "cap_amp_gval" in f:
        return "cap_amp_gval"
    if "gval_" in row["fname"]:
        return "gval"
    return "fleet_base"

def get_model(row):
    if pd.notna(row["model"]):
        return str(row["model"]).lower()
    fn = row["fname"]
    for tag in ("2dsort", "2mod", "1mod", "cnn", "fnn", "lstm", "rnn"):
        if tag in fn:
            return tag
    if pd.notna(row["cfg"]):
        return str(row["cfg"]).lower()
    return "m0"

d["pipeline"] = d.apply(get_pipeline, axis=1)
d["variant"] = d.apply(get_model, axis=1)
d["lr_clean"] = d["lr"].fillna("none")
d = d.drop_duplicates(subset=["pipeline", "variant", "protocol", "lr_clean", "seed"])

# 1. All 2dsort per-seed rows
s2d = d[d["variant"] == "2dsort"].sort_values(["pipeline", "protocol", "seed"])
print("=== ALL 2DSORT PER-SEED RESULTS ===")
print(s2d[["pipeline", "protocol", "seed", "epochs", "mape", "rmse", "mape_low", "seconds"]].to_string(index=False))

# 2. Head-to-head comparison: m0 vs 2dsort vs 2mod
comp = d[(d["variant"].isin(["m0", "2dsort", "2mod"])) & (d["lr_clean"] == "warmup")]
piv = comp.groupby(["pipeline", "variant", "protocol"])["mape"].agg(["mean", "std", "count"]).unstack()
print("\n=== HEAD-TO-HEAD SUMMARY (m0 vs 2dsort vs 2mod) ===")
print(piv.round(3).to_string())

# 3. Welch t-tests: 2dsort vs m0
print("\n=== WELCH T-TEST: 2dsort vs m0 ===")
for pipe in ["fleet_base", "cap_amp_gval", "gval"]:
    for proto in ["A", "B"]:
        a = comp[(comp.pipeline == pipe) & (comp.variant == "m0") & (comp.protocol == proto)]["mape"]
        b = comp[(comp.pipeline == pipe) & (comp.variant == "2dsort") & (comp.protocol == proto)]["mape"]
        if len(a) > 1 and len(b) > 1:
            pval = stats.ttest_ind(a, b, equal_var=False).pvalue
            print(f"{pipe:12s} | Proto {proto} | 2dsort ({b.mean():.3f}) vs m0 ({a.mean():.3f}) | diff = {b.mean()-a.mean():+.3f} pts | p = {pval:.3g}")