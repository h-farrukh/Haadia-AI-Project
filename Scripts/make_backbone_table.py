"""make_backbone_table.py - backbone table (M0, CNN, RNN, LSTM, FNN) from Processed/fleet_paper/paper_amp_*results_{A,B}_warmup*.jsonl
(including _vN files). Sample SD (ddof=1). Writes NEW files only: Processed/tables_new/tab_backbone.tex and backbone_table.csv.
  python Scripts\\make_backbone_table.py"""
import glob, json, re
from pathlib import Path
import pandas as pd
D = Path(r"C:\Haadia AI Project\Processed\fleet_paper"); O = Path(r"C:\Haadia AI Project\Processed\tables_new"); O.mkdir(exist_ok=True)
NAMES = [("m0", "M0 (ResNet 1D + 2D)"), ("cnn", "CNN (no shortcuts)"), ("rnn", "RNN"), ("lstm", "LSTM"), ("fnn", "FNN")]
rows = []
for key, _ in NAMES:
    pat = "paper_amp_results_*" if key == "m0" else f"paper_amp_{key}_results_*"
    for f in sorted(glob.glob(str(D / (pat + ".jsonl")))):
        for l in open(f):
            if l.strip(): rows.append({**json.loads(l), "variant": key, "file": Path(f).name})
df = pd.DataFrame(rows).drop_duplicates(["variant", "protocol", "seed"], keep="last")
out = []
for key, lab in NAMES:
    r = dict(variant=key, label=lab)
    for P in "AB":
        d = df[(df.variant == key) & (df.protocol == P)]
        for c in ("mape", "rmse", "maxerr", "mape_low"):
            r[f"{P}_{c}"], r[f"{P}_{c}_sd"] = d[c].mean(), d[c].std(ddof=1)
        r[f"{P}_n"] = len(d); r[f"{P}_seeds"] = sorted(d.seed.tolist())
    out.append(r)
t = pd.DataFrame(out); t.to_csv(O / "backbone_table.csv", index=False)
f = lambda m, s, n: f"{m:.2f}" + (f" $\\pm$ {s:.2f}" if n > 1 else "") + ("$^\\dagger$" if n < 3 else "")
L = ["\\begin{tabular}{lcccc}", "\\toprule", "Backbone & MAPE A (\\%) & MAPE B (\\%) & Low-SOH MAPE B (\\%) & Max err B (\\%) \\\\", "\\midrule"]
for _, r in t.iterrows():
    L.append(f"{r.label} & {f(r.A_mape, r.A_mape_sd, r.A_n)} & {f(r.B_mape, r.B_mape_sd, r.B_n)} & {f(r.B_mape_low, r.B_mape_low_sd, r.B_n)} & {f(r.B_maxerr, r.B_maxerr_sd, r.B_n)} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(O / "tab_backbone.tex").write_text("\n".join(L), encoding="utf-8")
print(t[["variant", "A_n", "A_seeds", "A_mape", "A_mape_sd", "B_n", "B_seeds", "B_mape", "B_mape_sd", "B_mape_low", "B_maxerr"]].round(3).to_string(index=False))
print("\n".join(L))
