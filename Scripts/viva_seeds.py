from pathlib import Path
import pandas as pd
from scipy import stats

d = pd.read_csv(r"..\Processed\all_results_union.csv")
d["fname"] = d["File"].apply(lambda p: Path(p).name.lower())

# 1. Exclude backup folder, smoke tests, and short testcurve runs
is_backup = d["File"].str.contains(r"\\backup\\", case=False, regex=True)
is_smoke = d["fname"].str.startswith(("smoke_", "testcurve_", "curve_"))
is_full = (d["epochs"] >= 50) | (d["model"].notna())
d = d[(~is_backup) & (~is_smoke) & is_full].copy()

# 2. Tag pipeline / dataset variant from path & filename
def get_pipeline(row):
    f = row["File"].lower()
    if "fleet_paper" in f or "paper_amp" in f:
        return "paper_amp"
    if "cap_amp_gval" in f:
        return "cap_amp_gval"
    if "gval_" in row["fname"]:
        return "gval"
    if "\\m1\\" in f:
        return "m1_dir"
    if "\\m2\\" in f:
        return "m2_dir"
    if "\\m3\\" in f:
        return "m3_dir"
    return "fleet_base"

# 3. Extract model variant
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

# Deduplicate any identical (pipeline, variant, protocol, lr_clean, seed)
d = d.drop_duplicates(subset=["pipeline", "variant", "protocol", "lr_clean", "seed"])

print("=== CLEAN SUMMARY TABLE (NO BACKUPS, DEDUPLICATED SEEDS) ===")
g = d.groupby(["pipeline", "variant", "protocol", "lr_clean"]).mape.agg(["mean", "std", "count"]).round(3)
print(g.to_string())

PAPER = 2.83
print("\n=== GAP VS PAPER (2.83) FOR m0 ===")
for (pipe, m, p, l), r in g.iterrows():
    if m == "m0":
        gap = r["mean"] - PAPER
        ratio = f"{gap/r['std']:.1f}" if pd.notna(r["std"]) and r["std"] > 0 else "n/a"
        print(f"{pipe:12s} | {m}/{p} ({l:6s}): mean={r['mean']:.3f}, std={r['std']:.3f} (n={int(r['count'])}), gap={gap:+.2f} pts ({gap/PAPER*100:+.0f}%), gap/seed_std={ratio}")

print("\n=== WITHIN-PIPELINE WELCH T-TESTS VS m0 ===")
for pipe in d["pipeline"].unique():
    for p in ("A", "B"):
        a = d[(d.pipeline == pipe) & (d.variant == "m0") & (d.protocol == p) & (d.lr_clean == "warmup")].mape
        if len(a) < 2:
            continue
        for v in ("2mod", "1mod", "2dsort", "cnn", "fnn", "lstm", "m1", "m3"):
            b = d[(d.pipeline == pipe) & (d.variant == v) & (d.protocol == p) & (d.lr_clean == "warmup")].mape
            if len(b) > 1:
                pval = stats.ttest_ind(a, b, equal_var=False).pvalue
                print(f"{pipe:12s} | Proto {p} | {v:6s} vs m0: {b.mean():.3f} vs {a.mean():.3f} (p={pval:.3g})")