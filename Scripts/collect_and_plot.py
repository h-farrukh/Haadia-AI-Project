import json
import re
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET_DIRS = [
    Path(r"C:\Haadia AI Project\Processed\fleet"),
    Path(r"C:\Haadia AI Project\Processed\fleet_paper"),
]
OUT_DIR = Path(r"C:\Haadia AI Project\Summary_Reports")
OUT_DIR.mkdir(exist_ok=True)


def infer_metadata(folder: Path, rel_path: Path, row: dict) -> dict:
    """Extract dataset folder, variant, and run flags from file path."""
    fname = rel_path.stem.lower()
    dataset = folder.name

    known_variants = ["2dsort", "1mod", "2mod", "cnn", "rnn", "lstm", "fnn", "m0"]
    variant = row.get("variant")
    if not variant:
        for v in known_variants:
            if re.search(rf"(^|_){v}(_|$)", fname):
                variant = v
                break
        if not variant:
            variant = "m0"

    return {
        "source_file": rel_path.name,
        "relative_path": f"{dataset}/{rel_path}",
        "dataset": dataset,
        "variant": variant,
        "is_smoke": "smoke" in fname,
        "is_gval": "gval" in fname,
    }


def load_target_jsons(folders: list[Path]) -> pd.DataFrame:
    records = []
    for folder in folders:
        if not folder.exists():
            print(f"[WARN] Folder not found: {folder}")
            continue

        files = sorted(list(folder.rglob("*.jsonl")) + list(folder.rglob("*.json")))
        for fp in files:
            rel_path = fp.relative_to(folder)
            try:
                text = fp.read_text(encoding="utf-8").strip()
                if not text:
                    continue

                if fp.suffix.lower() == ".jsonl":
                    items = [json.loads(line) for line in text.splitlines() if line.strip()]
                else:
                    parsed = json.loads(text)
                    items = parsed if isinstance(parsed, list) else [parsed]

                for item in items:
                    if not isinstance(item, dict):
                        item = {"value": item}
                    meta = infer_metadata(folder, rel_path, item)
                    records.append({**meta, **item})

            except Exception as e:
                print(f"[SKIP] {folder.name}/{rel_path}: {e}")

    return pd.DataFrame(records)


def make_plots(df: pd.DataFrame, out_dir: Path):
    if df.empty or "mape" not in df.columns:
        print("No 'mape' column found — skipping plots.")
        return

    clean = df[~df["is_smoke"]].copy() if (~df["is_smoke"]).any() else df.copy()
    clean["mape"] = pd.to_numeric(clean["mape"], errors="coerce")
    clean = clean.dropna(subset=["mape"])

    if clean.empty:
        print("No valid numeric MAPE entries to plot.")
        return

    # 1. Protocol A vs Protocol B MAPE by Variant (side-by-side per dataset)
    if "protocol" in clean.columns:
        grp = (
            clean.groupby(["dataset", "variant", "protocol"])["mape"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        datasets = sorted(grp["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5), squeeze=False)

        for idx, ds in enumerate(datasets):
            ax = axes[0, idx]
            sub = grp[grp["dataset"] == ds]
            piv = sub.pivot(index="variant", columns="protocol", values="mean")
            err = sub.pivot(index="variant", columns="protocol", values="std").fillna(0)

            piv.plot(kind="bar", yerr=err, capsize=3, ax=ax, color=["#1f77b4", "#ff7f0e"], edgecolor="black", alpha=0.88)
            ax.set_title(f"{ds}: Mean MAPE (%) — Protocol A vs B")
            ax.set_ylabel("MAPE (%)")
            ax.set_xlabel("Model Variant")
            ax.grid(axis="y", alpha=0.3)
            ax.tick_params(axis="x", rotation=30)

        plt.tight_layout()
        p1 = out_dir / "plot1_protocol_A_vs_B_mape.png"
        plt.savefig(p1, dpi=200)
        plt.close()
        print(f"Saved -> {p1}")

    # 2. fleet vs fleet_paper Comparison per Protocol
    if clean["dataset"].nunique() > 1 and "protocol" in clean.columns:
        for proto in sorted(clean["protocol"].dropna().unique()):
            sub = clean[clean["protocol"] == proto]
            piv = sub.pivot_table(index="variant", columns="dataset", values="mape", aggfunc="mean")
            if piv.empty:
                continue

            ax = piv.plot(kind="bar", figsize=(8, 4.8), color=["#2ca02c", "#9467bd"], edgecolor="black", alpha=0.88)
            ax.set_title(f"Protocol {proto}: Mean MAPE (%) — fleet vs fleet_paper")
            ax.set_ylabel("Mean MAPE (%)")
            ax.set_xlabel("Model Variant")
            ax.grid(axis="y", alpha=0.3)
            ax.tick_params(axis="x", rotation=30)
            plt.tight_layout()
            p2 = out_dir / f"plot2_fleet_vs_paper_proto_{proto}.png"
            plt.savefig(p2, dpi=200)
            plt.close()
            print(f"Saved -> {p2}")

    # 3. RMSE vs MAPE Scatter
    if "rmse" in clean.columns:
        clean["rmse"] = pd.to_numeric(clean["rmse"], errors="coerce")
        sc = clean.dropna(subset=["rmse", "mape"])
        if not sc.empty:
            plt.figure(figsize=(7.5, 5.2))
            for var, g in sc.groupby("variant"):
                plt.scatter(g["mape"], g["rmse"], label=var, s=55, alpha=0.8, edgecolors="k", linewidths=0.4)
            plt.xlabel("MAPE (%)")
            plt.ylabel("RMSE (%)")
            plt.title("RMSE vs. MAPE Across All Non-Smoke Runs")
            plt.legend(title="Variant", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            p3 = out_dir / "plot3_rmse_vs_mape.png"
            plt.savefig(p3, dpi=200)
            plt.close()
            print(f"Saved -> {p3}")


def main():
    df = load_target_jsons(TARGET_DIRS)
    if df.empty:
        print("No JSON/JSONL records found in target folders.")
        return

    csv_out = OUT_DIR / "all_results_consolidated.csv"
    json_out = OUT_DIR / "all_results_consolidated.json"

    df.to_csv(csv_out, index=False)
    df.to_json(json_out, orient="records", indent=2)

    print(f"Collected {len(df)} rows from {df['relative_path'].nunique()} files.")
    print(f"Saved CSV  -> {csv_out}")
    print(f"Saved JSON -> {json_out}\n")

    if {"dataset", "variant", "protocol", "mape"}.issubset(df.columns):
        non_smoke = df[~df["is_smoke"]] if (~df["is_smoke"]).any() else df
        summary = (
            non_smoke.groupby(["dataset", "protocol", "variant"])["mape"]
            .agg(runs="count", mean_mape="mean", std_mape="std", min_mape="min")
            .round(3)
        )
        print("=== SUMMARY TABLE (Non-Smoke Runs) ===")
        print(summary.to_string())
        print()

    make_plots(df, OUT_DIR)


if __name__ == "__main__":
    main()