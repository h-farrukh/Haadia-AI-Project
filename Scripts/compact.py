import json

input_file = r"C:\Haadia AI Project\runs_report.jsonl"
output_file = r"C:\Haadia AI Project\runs_report_compact.jsonl"

def clean_path(p):
    return p.replace("Processed\\fleet\\", "").replace(".npz", "")

with open(input_file, "r", encoding="utf-8") as infile, open(output_file, "w", encoding="utf-8") as outfile:
    for line in infile:
        if not line.strip():
            continue
        rec = json.loads(line)
        rtype = rec.get("record_type")

        if rtype == "metadata":
            rec["base_path"] = "Processed\\fleet\\"
            outfile.write(json.dumps(rec) + "\n")

        elif rtype == "run_summary":
            out = {
                "type": "run",
                "model": clean_path(rec["run_group"]),
                "seeds": rec["seeds"],
                "test_ids": rec["test_set_ids"],
                "mape": rec["mean_mape_pct"],
                "mae": rec["mean_mae"],
                "rmse": rec["mean_rmse"]
            }
            if rec["num_seeds"] > 1:
                out["mape_std"] = rec["std_mape_pct"]
                out["mape_range"] = [rec["min_mape_pct"], rec["max_mape_pct"]]
            outfile.write(json.dumps(out) + "\n")

        elif rtype == "pairwise_ensemble" and rec.get("improves_over_both"):
            out = {
                "type": "ens",
                "pair": [clean_path(rec["model_a"]), clean_path(rec["model_b"])],
                "n_seeds": rec["shared_seeds_count"],
                "mape": rec["mean_ensemble_mape_pct"],
                "gain": rec["mean_gain_vs_best_single_pct"],
                "seed_gains": {
                    str(s["seed"]): s["gain_vs_best_single_pct"] 
                    for s in rec.get("per_seed_breakdown", [])
                }
            }
            outfile.write(json.dumps(out) + "\n")

print("Done! Saved to:", output_file)