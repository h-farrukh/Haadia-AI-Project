import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_results_txt(filepath: Path) -> pd.DataFrame:
    """Parse sectioned JSON-lines text file into a tidy DataFrame."""
    records = []
    current_exp = "default"

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                row = json.loads(line)
                row["experiment"] = current_exp
                records.append(row)
            else:
                current_exp = line

    df = pd.DataFrame(records)
    df["label"] = df.apply(
        lambda r: r["experiment"]
        if f"_{r['protocol']}_" in r["experiment"]
        else f"{r['experiment']} ({r['protocol']})",
        axis=1,
    )
    return df


def print_summary(df: pd.DataFrame) -> None:
    summary = (
        df.groupby(["protocol", "experiment"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            mape_mean=("mape", "mean"),
            mape_std=("mape", "std"),
            rmse_mean=("rmse", "mean"),
            mape_low_mean=("mape_low", "mean"),
            maxerr_max=("maxerr", "max"),
            sec_mean=("seconds", "mean"),
        )
        .sort_values(["protocol", "mape_mean"])
    )
    print("\n=== RANKED SUMMARY (BY PROTOCOL & MEAN MAPE) ===")
    print(summary.round(3).to_string(index=False))


def plot_all(df: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "ggplot")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Aggregate stats ordered by mean MAPE ascending (best at top)
    agg = (
        df.groupby(["label", "protocol"], as_index=False)
        .agg(
            mape_mean=("mape", "mean"),
            mape_std=("mape", "std"),
            mape_low_mean=("mape_low", "mean"),
            mape_low_std=("mape_low", "std"),
            sec_mean=("seconds", "mean"),
            maxerr_max=("maxerr", "max"),
        )
        .sort_values("mape_mean", ascending=False)  # ascending=False puts lowest error at top of barh
        .reset_index(drop=True)
    )

    colors = {"A": "#2b5c8f", "B": "#d95f02"}
    bar_colors = [colors.get(p, "#555555") for p in agg["protocol"]]
    y_pos = np.arange(len(agg))
    label_to_y = dict(zip(agg["label"], y_pos))

    # --- 1. Overall MAPE (Mean ± SD + seed dots) ---
    ax = axes[0, 0]
    ax.barh(
        y_pos, agg["mape_mean"], xerr=agg["mape_std"].fillna(0),
        color=bar_colors, alpha=0.85, capsize=4, edgecolor="none"
    )
    for _, row in df.iterrows():
        ax.scatter(row["mape"], label_to_y[row["label"]], color="black", s=22, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(agg["label"], fontsize=9)
    ax.set_xlabel("MAPE (%) — lower is better")
    ax.set_title("1. Overall MAPE (Mean ± SD & Seeds)", fontweight="bold")

    # --- 2. Low-Regime MAPE (mape_low) ---
    ax = axes[0, 1]
    ax.barh(
        y_pos, agg["mape_low_mean"], xerr=agg["mape_low_std"].fillna(0),
        color=bar_colors, alpha=0.85, capsize=4, edgecolor="none"
    )
    for _, row in df.iterrows():
        ax.scatter(row["mape_low"], label_to_y[row["label"]], color="black", s=22, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel("MAPE Low (%) — lower is better")
    ax.set_title("2. Low-Regime MAPE (mape_low)", fontweight="bold")

    # --- 3. Pareto Tradeoff: MAPE vs. Training Runtime ---
    ax = axes[1, 0]
    for proto, grp in agg.groupby("protocol"):
        ax.scatter(
            grp["sec_mean"], grp["mape_mean"],
            label=f"Protocol {proto}", color=colors.get(proto, "#555555"), s=110
        )
    for _, r in agg.iterrows():
        ax.annotate(
            r["label"], (r["sec_mean"], r["mape_mean"]),
            xytext=(5, 4), textcoords="offset points", fontsize=8
        )
    ax.set_xlabel("Mean Training Runtime (seconds)")
    ax.set_ylabel("Mean MAPE (%)")
    ax.set_title("3. Pareto Tradeoff: MAPE vs. Runtime", fontweight="bold")
    ax.legend(frameon=True)

    # --- 4. Worst-Case Tail Error (maxerr per seed) ---
    ax = axes[1, 1]
    grouped_maxerr = [
        df.loc[df["label"] == lbl, "maxerr"].values for lbl in agg["label"]
    ]
    bp = ax.boxplot(
        grouped_maxerr, positions=y_pos, vert=False, widths=0.55,
        patch_artist=True, showfliers=False
    )
    for patch, c in zip(bp["boxes"], bar_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    for _, row in df.iterrows():
        ax.scatter(
            row["maxerr"], label_to_y[row["label"]],
            color=colors.get(row["protocol"], "black"), s=30, zorder=4
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.set_xlabel("Max Error — lower is better")
    ax.set_title("4. Tail Error Distribution (maxerr across seeds)", fontweight="bold")

    # Legend for protocols on panel 1
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors["A"], alpha=0.85, label="Protocol A"),
        plt.Rectangle((0, 0), 1, 1, color=colors["B"], alpha=0.85, label="Protocol B"),
    ]
    axes[0, 0].legend(handles=handles, loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved figure to: {out_path.resolve()}")
    plt.show()


if __name__ == "__main__":
    txt_path = Path(r"C:\Haadia AI Project\Processed\All Logs.txt")
    out_img = txt_path.with_name("results_summary.png")

    df = parse_results_txt(txt_path)
    print_summary(df)
    plot_all(df, out_path=out_img)