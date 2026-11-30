from pathlib import Path

import numpy as np

FLEET = Path(r"C:\Haadia AI Project\Processed\fleet")
rows = []
for f in sorted(FLEET.glob("vin*.npz")):
    d = np.load(f)
    p, soh = d["pts"].astype(float), d["soh"].astype(float)
    ok = np.isfinite(p).all(1)
    qran, cave = p[ok, 5], p[ok, 11]
    within = np.corrcoef(qran, soh[ok])[0, 1] if ok.sum() > 10 else np.nan
    rows.append((str(d["vin"]), int(ok.sum()), soh[ok].mean(), qran.mean(), qran.mean() / soh[ok].mean(),
                 np.median(cave), within))

print(f"{'vin':<8}{'n':>5}{'SOH':>8}{'window Ah':>11}{'Ah/SOH':>9}{'med I (A)':>11}{'corr within':>13}")
for r in rows:
    print(f"{r[0]:<8}{r[1]:>5}{r[2]:>8.3f}{r[3]:>11.2f}{r[4]:>9.1f}{r[5]:>11.1f}{r[6]:>13.2f}")

soh = np.array([r[2] for r in rows]); q = np.array([r[3] for r in rows]); ratio = np.array([r[4] for r in rows])
print(f"\nBETWEEN vehicles: corr(mean SOH, mean window Ah) = {np.corrcoef(soh, q)[0, 1]:.2f}")
print(f"Ah/SOH across vehicles: mean {ratio.mean():.1f}, coefficient of variation {100 * ratio.std() / ratio.mean():.1f}%")