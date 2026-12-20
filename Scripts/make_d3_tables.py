"""make_d3_tables.py -- regenerates the D3 result tables (LaTeX, cas-sc style) from raw result files.

Usage:
    python make_d3_tables.py --union all_results_union.csv --baselines baselines_B_log.txt --quant-b results_quant_B.jsonl \\
        --quant-a results_quant_A_v2.jsonl --report runs_report_compact.jsonl --params params.json --out tables/

Conventions
    * SD is the sample SD (ddof=1) over seeds. runs_report_compact.jsonl stores the population SD (ddof=0),
      so any SD taken from it is rescaled by sqrt(n/(n-1)).
    * Rows with n < 3 seeds are printed with a dagger: not a result under the D3 rule.
    * A missing quantity is printed as "--". Nothing is estimated.
"""
import argparse, ast, json, math
from pathlib import Path
import numpy as np, pandas as pd

# ---- which result file feeds which row (matched on the tail of the File path) -------------------
ROWS_B = [  # label, file suffix, key in params.json
    ("M0, 3-modal, unsorted 2D map (baseline)", r"Processed\fleet\results_B_warmup.jsonl", "m0"),
    ("M0 + sorted 2D map (ours)",               r"Processed\fleet\2dsort_results_B_warmup.jsonl", "2dsort"),
    ("2-modal, no 2D map",                      r"Processed\fleet\2mod_results_B_warmup.jsonl", "2mod"),
    ("1-modal, 15 points only",                 r"Processed\fleet\1mod_results_B_warmup.jsonl", "1mod"),
]
ROWS_AB = [  # label, Protocol A file suffix (None = quant file), Protocol B file suffix (None = quant file)
    ("M0, 3-modal (baseline)",      r"Processed\fleet\results_A_warmup.jsonl",       r"Processed\fleet\results_B_warmup.jsonl"),
    ("M0 + sorted 2D map (ours)",   r"Processed\fleet\2dsort_results_A_warmup.jsonl", r"Processed\fleet\2dsort_results_B_warmup.jsonl"),
    ("Extreme-cell channels (ours)", None, None),
    ("2-modal, no 2D map",          r"Processed\fleet\2mod_results_A_warmup.jsonl",  r"Processed\fleet\2mod_results_B_warmup.jsonl"),
    ("1-modal, 15 points only",     r"Processed\fleet\1mod_results_A_warmup.jsonl",  r"Processed\fleet\1mod_results_B_warmup.jsonl"),
]
SENS = [  # group, label, model name in the compact report
    ("LR scale (peak $1.1\\times10^{-4}$)", "0.25", "sens_lr0.25_amp_preds_B_warmup"), ("", "0.5", "sens_lr0.5_amp_preds_B_warmup"),
    ("", "1 (base)", "sens_base_amp_preds_B_warmup"), ("", "2", "sens_lr2_amp_preds_B_warmup"), ("", "4", "sens_lr4_amp_preds_B_warmup"),
    ("Batch size", "32", "sens_bs32_amp_preds_B_warmup"), ("", "64 (base)", "sens_base_amp_preds_B_warmup"),
    ("", "128", "sens_bs128_amp_preds_B_warmup"), ("", "256", "sens_bs256_amp_preds_B_warmup"),
    ("Training length and validation", "30 epochs, base otherwise", "abl30_amp_preds_B_warmup"),
    ("", "100 epochs, vehicle-grouped validation", "gval_preds_B_warmup"),
]
ROWS_A = [  # our extraction, Protocol A
    ("M0, 3-modal",              r"Processed\fleet\results_A_warmup.jsonl",   2.83, 0.093),
    ("2-modal, no 2D map",       r"Processed\fleet\2mod_results_A_warmup.jsonl", 3.81, 0.170),
    ("1-modal, 15 points only",  r"Processed\fleet\1mod_results_A_warmup.jsonl", 4.66, 0.498),
]
PAPER_STYLE_A = r"Processed\fleet_paper\amp_results_A_warmup.jsonl"
BASE_FILE = "cap_baselines_B_v2.jsonl"   # SVR / RFR / GPR on the 15 HI points, Protocol B
QUANT_B = "novelty2\\preds_quant_B"      # name in runs_report_compact.jsonl


def read_rows(p):
    """Rows from a .jsonl file or from a console log containing lines '==> {...}' / one JSON object per line."""
    rows = []
    raw = open(p, "rb").read()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"   # PowerShell '>' writes UTF-16
    for l in raw.decode(enc, errors="ignore").splitlines():
        l = l.strip()
        if "==> {" in l:
            rows.append(ast.literal_eval(l.split("==> ", 1)[1]))
        elif l.startswith("{"):
            rows.append(json.loads(l))
    return pd.DataFrame(rows).drop_duplicates(subset=[c for c in ("model", "seed") if c in pd.DataFrame(rows).columns])


def load_union(p):
    df = pd.read_csv(p)
    df["f"] = df["File"].str.replace("C:\\Haadia AI Project\\", "", regex=False)
    return df


def agg(d):
    n = len(d)
    sd = lambda c: d[c].std(ddof=1) if n > 1 else float("nan")
    return dict(n=n, mape=d.mape.mean(), sd=sd("mape"), rmse=d.rmse.mean(), rsd=sd("rmse"),
                mx=d.maxerr.mean(), low=d.mape_low.mean(), sec=d.seconds.mean())


def pm(m, s, dec=2):
    if m is None or (isinstance(m, float) and math.isnan(m)): return "--"
    if s is None or (isinstance(s, float) and math.isnan(s)): return f"{m:.{dec}f}"
    return f"{m:.{dec}f} $\\pm$ {s:.{dec}f}"


def cell(v, dec=2):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{dec}f}"


def seeds(n):
    return f"{n}" if n >= 3 else f"{n}$^{{\\dagger}}$"


def table_B(df, base, quant, par):
    lines = []
    for lab, suf, pk in ROWS_B:
        d = df[(df.f == suf) & (df.epochs == 100)]
        a = agg(d)
        lines.append(f"{lab} & {seeds(a['n'])} & {pm(a['mape'], a['sd'])} & {pm(a['rmse'], a['rsd'])} & "
                     f"{cell(a['mx'], 1)} & {cell(a['low'])} & {cell(par[pk], 2)} & {cell(a['sec'], 0)} \\\\")
    q = agg(quant[quant.epochs == 100])
    lines.append(f"Extreme-cell channels (ours) & {seeds(q['n'])} & {pm(q['mape'], q['sd'])} & {pm(q['rmse'], q['rsd'])} & "
                 f"{cell(q['mx'], 1)} & {cell(q['low'])} & {cell(par['quant'], 2)} & {cell(q['sec'], 0)} \\\\")
    lines.append("\\midrule")
    for key, lab in [("svr", "SVR, 15 points"), ("rfr", "RFR, 15 points"), ("gpr", "GPR, 15 points")]:
        a = agg(base[base.model == key])
        lines.append(f"{lab} & {seeds(a['n'])} & {pm(a['mape'], a['sd'])} & {pm(a['rmse'], a['rsd'])} & "
                     f"{cell(a['mx'], 1)} & {cell(a['low'])} & -- & {cell(a['sec'], 0)} \\\\")
    return lines


def table_A(df):
    lines = []
    for lab, suf, p_m, p_s in ROWS_A:
        a = agg(df[(df.f == suf) & (df.epochs == 100)])
        lines.append(f"{lab} & {pm(p_m, p_s, 2) if p_s else cell(p_m)} & {seeds(a['n'])} & {pm(a['mape'], a['sd'])} & "
                     f"{cell(a['mape'] - p_m)} \\\\")
    a = agg(df[(df.f == PAPER_STYLE_A) & (df.epochs == 100)])
    lines.append("\\midrule")
    lines.append(f"M0, 3-modal, paper-style filter & {pm(2.83, 0.093)} & {seeds(a['n'])} & {pm(a['mape'], a['sd'])} & "
                 f"{cell(a['mape'] - 2.83)} \\\\")
    return lines


def table_AB(df, quant_a, quant_b):
    lines = []
    for lab, fa, fb in ROWS_AB:
        a = agg(quant_a[quant_a.epochs == 100]) if fa is None else agg(df[(df.f == fa) & (df.epochs == 100)])
        b = agg(quant_b[quant_b.epochs == 100]) if fb is None else agg(df[(df.f == fb) & (df.epochs == 100)])
        lines.append(f"{lab} & {seeds(a['n'])} & {pm(a['mape'], a['sd'])} & {seeds(b['n'])} & {pm(b['mape'], b['sd'])} & {b['mape']/a['mape']:.2f} \\\\")
    return lines


def table_sens(report):
    rep = {r["model"]: r for r in report if r.get("type") == "run"}
    lines, first = [], True
    for grp, lab, key in SENS:
        r = rep[key]; n = len(r["seeds"]); sd = r["mape_std"] * math.sqrt(n / (n - 1))
        if grp and not first: lines.append("\\midrule")
        first = False
        lines.append(f"{grp} & {lab} & {n} & {pm(r['mape'], sd)} \\\\")
    return lines


HEAD_B = r"""\begin{table}[width=\linewidth,cols=8,pos=t]
\caption{Test error and training cost on \emph{unseen vehicles} (Protocol~B). Mean $\pm$ sample SD over random vehicle splits;
lower is better for every error column. MAPE and RMSE are in \% of rated capacity; max error is the largest single-sample
absolute percentage error; low-SOH MAPE is the MAPE on the bottom 10\,\% of SOH labels. Time is wall-clock seconds for
100 epochs on one RTX 4060 laptop or desktop GPU [VERIFY: laptop or desktop, and whether amp was used for each row]. Params (M) is the trainable-parameter count from \texttt{count\_params.py}. Dataset: 296-vehicle fleet of Liu et al.}\label{tab:main_B}
\begin{tabular*}{\tblwidth}{@{}LCCCCCCC@{}}
\toprule
Method & Seeds & MAPE (\%) & RMSE (\%) & Max err. (\%) & Low-SOH MAPE (\%) & Params (M) & Time (s) \\
\midrule
"""
HEAD_A = r"""\begin{table}[width=\linewidth,cols=5,pos=t]
\caption{Reproduction against the original paper, random sample-level split (Protocol~A). MAPE in \%, lower is better,
mean $\pm$ sample SD over seeds. The paper reports 10 runs. $\Delta$ is ours minus paper (negative means ours is lower).
Upper block: our own SOH-label and input filtering. Lower block: paper-style input filter.}\label{tab:repro_A}
\begin{tabular*}{\tblwidth}{@{}LCCCC@{}}
\toprule
Method & Paper & Seeds & Ours & $\Delta$ (pp) \\
\midrule
"""
HEAD_AB = r"""\begin{table}[width=\linewidth,cols=6,pos=t]
\caption{The same models under the two splits. Protocol~A holds out random samples, so test vehicles also appear in training.
Protocol~B holds out whole vehicles. MAPE in \%, mean $\pm$ sample SD over seeds, lower is better. The last column is the Protocol~B
MAPE divided by the Protocol~A MAPE (1.00 means the split does not matter). Fleet of Liu et al., own filtering.}\label{tab:AB}
\begin{tabular*}{\tblwidth}{@{}LCCCCC@{}}
\toprule
Method & Seeds (A) & MAPE A (\%) & Seeds (B) & MAPE B (\%) & Ratio B/A \\
\midrule
"""
HEAD_S = r"""\begin{table}[width=\linewidth,cols=4,pos=t]
\caption{Sensitivity of M0 (unsorted 2D map) on unseen vehicles (Protocol~B). MAPE in \%, mean $\pm$ sample SD over 3 seeds, lower is better.
One setting changes per row, all other settings as in the base run (amp, 100 epochs, batch size 64, warm-up schedule) [VERIFY: batch size and
amp of the 30-epoch run]. The base row is repeated in both groups. Every difference between rows is smaller than one seed SD.}\label{tab:sens}
\begin{tabular*}{\tblwidth}{@{}LLCC@{}}
\toprule
Setting & Value & Seeds & MAPE (\%) \\
\midrule
"""
FOOT = r"""\bottomrule
\end{tabular*}
\par\smallskip{\footnotesize %s}
\end{table}
"""

NOTE_B = ("$^{\\dagger}$ Fewer than three seeds: not a result under the three-seed rule (no row below uses it). "
          "Neural rows: 5 splits, except 2-modal and extreme-cell channels (3). Classical rows: 5 splits, same vehicle splits as the neural rows; "
          "their time is CPU time, the neural time is GPU time.")
NOTE_AB = "$^{\\dagger}$ Fewer than three seeds: not a result under the three-seed rule; read the ratio as indicative only."
NOTE_S = ("The 30-epoch row and the vehicle-grouped-validation row come from the compact run report. "
          "The vehicle-grouped row (gval) was run without amp.")
NOTE_A = ("The paper's label pipeline uses the OEM OCV--SOC table; ours uses BMS SOC. "
          "Ours is lower than the paper on every row, so the reproduction is not tight: see the text for the label-noise explanation.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union", required=True); ap.add_argument("--baselines", required=True)
    ap.add_argument("--quant-b", required=True); ap.add_argument("--quant-a", required=True)
    ap.add_argument("--report", required=True); ap.add_argument("--params", default="params.json"); ap.add_argument("--out", default="tables")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    df = load_union(a.union)
    base, quant = read_rows(a.baselines), read_rows(a.quant_b)
    quant_a = read_rows(a.quant_a); par = json.load(open(a.params))
    report = [json.loads(l) for l in open(a.report, encoding="utf-8") if l.strip()]
    (out / "tab_main_B.tex").write_text(HEAD_B + "\n".join(table_B(df, base, quant, par)) + "\n" + FOOT % NOTE_B, encoding="utf-8")
    (out / "tab_AB.tex").write_text(HEAD_AB + "\n".join(table_AB(df, quant_a, quant)) + "\n" + FOOT % NOTE_AB, encoding="utf-8")
    (out / "tab_sens.tex").write_text(HEAD_S + "\n".join(table_sens(report)) + "\n" + FOOT % NOTE_S, encoding="utf-8")
    (out / "tab_repro_A.tex").write_text(HEAD_A + "\n".join(table_A(df)) + "\n" + FOOT % NOTE_A, encoding="utf-8")
    print("wrote", list(out.glob("*.tex")))


if __name__ == "__main__":
    main()
