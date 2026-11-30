from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(r"C:\Haadia AI Project\Processed\vin1")
seg = pd.read_csv(OUT / "segments_D.csv").sort_values("day").reset_index(drop=True)

trend = seg["soh"].rolling(31, center=True, min_periods=10).median()
resid = seg["soh"] - trend
noise_mape = (resid.abs() / trend).mean() * 100
print(f"{len(seg)} labels | SOH mean {seg['soh'].mean():.3f}, range {seg['soh'].min():.3f}-{seg['soh'].max():.3f}")
print(f"label noise around trend: MAPE {noise_mape:.2f}% | std {resid.std():.4f} "
      f"| robust std {1.4826 * resid.abs().median():.4f}")
print(f"trend: first 10% of life {trend.iloc[:len(seg)//10].mean():.3f} -> last 10% {trend.iloc[-len(seg)//10:].mean():.3f}")
print(f"start SOC: median {seg['soc_start'].median():.0f}, range {seg['soc_start'].min():.0f}-{seg['soc_start'].max():.0f}")
print(f"corr(residual, start SOC) = {resid.corr(seg['soc_start']):.2f} | corr(residual, vmax_end) = {resid.corr(seg['vmax_end']):.2f}")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
ax[0].scatter(seg["odo_km"], seg["soh"], s=10, c=seg["soc_start"], cmap="viridis")
ax[0].plot(seg["odo_km"], trend, "r-", lw=2)
ax[0].set(xlabel="odometer (km)", ylabel="SOH label", title="SOH vs mileage (color = start SOC)")
ax[1].scatter(seg["day"], seg["soh"], s=10)
ax[1].plot(seg["day"], trend, "r-", lw=2)
ax[1].set(xlabel="day", ylabel="SOH label", title="SOH vs time")
ax[2].scatter(seg["soc_start"], resid, s=10)
ax[2].axhline(0, color="k", lw=0.8)
ax[2].set(xlabel="start SOC (%)", ylabel="residual from trend", title="Is the noise driven by start SOC?")
plt.tight_layout()
fig.savefig(OUT / "step3b_noise.png", dpi=130)
plt.show()