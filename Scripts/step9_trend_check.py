
from pathlib import Path
import numpy as np

FLEET = Path(r"C:\Haadia AI Project\Processed\fleet")

def corr(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]

print(f"{'VIN':<8}{'N':>5}{'SOH-km':>10}{'Qran-km':>10}"
      f"{'Ratio-km':>11}{'SOH change':>12}{'Qran change':>13}")

results = []

for f in sorted(FLEET.glob("vin*.npz")):
    d = np.load(f)
    vin = str(d["vin"])
    km = d["odo"].astype(float) / 1000
    soh = d["soh"].astype(float)
    q = d["pts"][:, 5].astype(float)
    ratio = q / soh

    valid = (np.isfinite(km) & np.isfinite(soh) &
             np.isfinite(q) & (soh > 0))
    km, soh, q, ratio = [x[valid] for x in (km, soh, q, ratio)]

    if len(km) < 10:
        continue

    order = np.argsort(km)
    km, soh, q, ratio = [x[order] for x in (km, soh, q, ratio)]

    # Compare first and last 20% of mileage samples
    n = max(1, len(km) // 5)

    soh_change = soh[-n:].mean() - soh[:n].mean()
    q_change = q[-n:].mean() - q[:n].mean()

    results.append([
        corr(km, soh), corr(km, q), corr(km, ratio),
        soh_change, q_change
    ])

    print(f"{vin:<8}{len(km):>5}{corr(km,soh):>10.2f}"
          f"{corr(km,q):>10.2f}{corr(km,ratio):>11.2f}"
          f"{soh_change:>12.3f}{q_change:>13.2f}")

r = np.array(results)

print("\nFLEET SUMMARY (mean across vehicles)")
print(f"SOH vs mileage:       {np.nanmean(r[:,0]):.3f}")
print(f"Qran vs mileage:      {np.nanmean(r[:,1]):.3f}")
print(f"Qran/SOH vs mileage:  {np.nanmean(r[:,2]):.3f}")
print(f"Mean SOH change:      {np.nanmean(r[:,3]):.3f}")
print(f"Mean Qran change:     {np.nanmean(r[:,4]):.2f} Ah")
