# export_runs_jsonl.py
import os
import re
import json
import hashlib
from collections import defaultdict
from itertools import combinations
import numpy as np

ROOT_DIR = r"C:\Haadia AI Project"
OUTPUT_JSONL = os.path.join(ROOT_DIR, "runs_report.jsonl")

IGNORE_FOLDER_KEYWORDS = ("backup", ".git", "__pycache__")
IGNORE_FILE_KEYWORDS = ("smoke",)


def should_ignore_folder(folder_name: str) -> bool:
    name = folder_name.lower()
    return any(kw in name for kw in IGNORE_FOLDER_KEYWORDS)


def should_ignore_file(file_name: str) -> bool:
    name = file_name.lower()
    return any(kw in name for kw in IGNORE_FILE_KEYWORDS)


def array_fingerprint(arr: np.ndarray) -> str:
    """Short hash of the test indices/target array so an LLM can tell which runs share identical test sets."""
    arr_c = np.ascontiguousarray(arr)
    return hashlib.sha1(arr_c.tobytes()).hexdigest()[:10]


def calc_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    abs_err = np.abs(y - p)
    mape = float(np.mean(abs_err / np.clip(np.abs(y), 1e-8, None)) * 100.0)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    return {
        "mape_pct": round(mape, 4),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "n_samples": int(len(y)),
    }


def main():
    records = []
    single_records = []
    # Group by run_group_id -> {seed: (te, y, p, rel_path, te_hash)}
    runs = defaultdict(dict)

    for dirpath, dirnames, filenames in os.walk(ROOT_DIR):
        # Prune backup folders so os.walk skips them completely
        dirnames[:] = [d for d in dirnames if not should_ignore_folder(d)]

        for fname in sorted(filenames):
            if not fname.lower().endswith(".npz"):
                continue
            if should_ignore_file(fname):
                continue

            full_path = os.path.join(dirpath, fname)
            try:
                with np.load(full_path, allow_pickle=False) as z:
                    if not {"te", "y", "p"}.issubset(z.files):
                        continue
                    te, y, p = z["te"], z["y"], z["p"]
            except Exception as e:
                records.append({
                    "record_type": "skipped_file_error",
                    "file": os.path.relpath(full_path, ROOT_DIR),
                    "error": str(e),
                })
                continue

            rel_path = os.path.relpath(full_path, ROOT_DIR)
            seed_match = re.search(r"_s(\d+)", fname)
            seed = int(seed_match.group(1)) if seed_match else None

            # Group seeds of the same experiment together by stripping _s<seed>
            run_group = re.sub(r"_s\d+", "", rel_path)
            te_hash = array_fingerprint(te)
            metrics = calc_metrics(y, p)

            single_records.append({
                "record_type": "single_file",
                "file": rel_path,
                "folder": os.path.dirname(rel_path) or ".",
                "filename": fname,
                "run_group": run_group,
                "seed": seed,
                "test_set_id": te_hash,
                "metrics": metrics,
            })

            if seed is not None:
                runs[run_group][seed] = (te, y, p, rel_path, te_hash)

    # Sort single files best (lowest MAPE) to worst
    single_records.sort(key=lambda r: r["metrics"]["mape_pct"])
    for rank, rec in enumerate(single_records, start=1):
        rec["overall_mape_rank"] = rank

    # 2. Run-level summaries (aggregated across seeds for the same run_group)
    summary_records = []
    for run_group, seed_dict in runs.items():
        mapes = [calc_metrics(y, p)["mape_pct"] for (_, y, p, _, _) in seed_dict.values()]
        maes = [calc_metrics(y, p)["mae"] for (_, y, p, _, _) in seed_dict.values()]
        rmses = [calc_metrics(y, p)["rmse"] for (_, y, p, _, _) in seed_dict.values()]
        te_hashes = sorted({th for (_, _, _, _, th) in seed_dict.values()})

        summary_records.append({
            "record_type": "run_summary",
            "run_group": run_group,
            "seeds": sorted(seed_dict.keys()),
            "num_seeds": len(seed_dict),
            "test_set_ids": te_hashes,
            "mean_mape_pct": round(float(np.mean(mapes)), 4),
            "std_mape_pct": round(float(np.std(mapes)), 4),
            "min_mape_pct": round(float(np.min(mapes)), 4),
            "max_mape_pct": round(float(np.max(mapes)), 4),
            "mean_mae": round(float(np.mean(maes)), 6),
            "mean_rmse": round(float(np.mean(rmses)), 6),
        })

    summary_records.sort(key=lambda r: r["mean_mape_pct"])
    for rank, rec in enumerate(summary_records, start=1):
        rec["group_mape_rank"] = rank

    # 3. Pairwise 50/50 ensemble comparisons on matching seeds & identical test sets
    ensemble_records = []
    for r1, r2 in combinations(sorted(runs.keys()), 2):
        common_seeds = sorted(set(runs[r1]) & set(runs[r2]))
        if not common_seeds:
            continue

        per_seed = []
        for s in common_seeds:
            ta, y, pa, file_a, th_a = runs[r1][s]
            tb, _, pb, file_b, th_b = runs[r2][s]
            if not np.array_equal(ta, tb):
                continue
            m_a = calc_metrics(y, pa)["mape_pct"]
            m_b = calc_metrics(y, pb)["mape_pct"]
            m_ens = calc_metrics(y, (pa + pb) / 2.0)["mape_pct"]
            per_seed.append({
                "seed": s,
                "file_a": file_a,
                "file_b": file_b,
                "mape_a_pct": m_a,
                "mape_b_pct": m_b,
                "ensemble_mape_pct": m_ens,
                "gain_vs_best_single_pct": round(min(m_a, m_b) - m_ens, 4),
            })

        if per_seed:
            mean_a = round(float(np.mean([x["mape_a_pct"] for x in per_seed])), 4)
            mean_b = round(float(np.mean([x["mape_b_pct"] for x in per_seed])), 4)
            mean_ens = round(float(np.mean([x["ensemble_mape_pct"] for x in per_seed])), 4)
            ensemble_records.append({
                "record_type": "pairwise_ensemble",
                "model_a": r1,
                "model_b": r2,
                "shared_seeds_count": len(per_seed),
                "mean_mape_a_pct": mean_a,
                "mean_mape_b_pct": mean_b,
                "mean_ensemble_mape_pct": mean_ens,
                "mean_gain_vs_best_single_pct": round(min(mean_a, mean_b) - mean_ens, 4),
                "improves_over_both": mean_ens < min(mean_a, mean_b),
                "per_seed_breakdown": per_seed,
            })

    ensemble_records.sort(key=lambda r: r["mean_ensemble_mape_pct"])

    # Combine metadata + all records
    meta = {
        "record_type": "metadata",
        "root_dir": ROOT_DIR,
        "rules": {
            "ignored_folder_substrings": list(IGNORE_FOLDER_KEYWORDS),
            "ignored_filename_substrings": list(IGNORE_FILE_KEYWORDS),
            "primary_metric": "mape_pct (lower is better)",
            "test_set_id_note": "Runs with identical test_set_id evaluated on the exact same test samples and can be validly compared or ensembled.",
        },
        "counts": {
            "total_single_files": len(single_records),
            "total_run_groups": len(summary_records),
            "total_valid_ensembles": len(ensemble_records),
        },
    }

    all_output = [meta] + summary_records + single_records + ensemble_records + records

    with open(OUTPUT_JSONL, "w", encoding="utf-8") as out_f:
        for obj in all_output:
            line = json.dumps(obj, ensure_ascii=False)
            out_f.write(line + "\n")
            print(line)

    print(f"\n# Saved {len(all_output)} JSONL records to: {OUTPUT_JSONL}", file=os.sys.stderr)


if __name__ == "__main__":
    main()