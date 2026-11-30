import numpy as np, glob, os
r = []
for f in glob.glob(r"C:\Haadia AI Project\Processed\fig2_stats\vin*.npz"):
    z = np.load(f); m = (z["run_gain"] >= 5) & (z["run_s"] >= 300)
    if m.sum() > 200: r.append((float(np.median(z["run_s"][m])), os.path.basename(f)[:-4]))
print(sorted(r)[:10])