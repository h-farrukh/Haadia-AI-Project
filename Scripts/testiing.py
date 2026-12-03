import pandas as pd

d = pd.read_csv(r"..\Processed\all_results_union.csv")
for i, row in d[["File", "protocol", "lr", "cfg", "model"]].drop_duplicates(subset=["protocol", "lr", "cfg", "model"]).iterrows():
    print(row["protocol"], "|", row["lr"], "| cfg:", row["cfg"], "| model:", row["model"], "| File:", row["File"])

print("\nSample File names:")
print(d["File"].str.split("\\").str[-1].value_counts().head(25))