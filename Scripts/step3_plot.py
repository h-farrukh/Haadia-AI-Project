from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(r"C:\Haadia AI Project\Processed\vin1")
seg = pd.read_csv(OUT / "segments.csv")

print(f"{len(seg)} segments")
print(f"corr(capacity, vmax_end) = {seg['capacity'].corr(seg['vmax_end']):.2f}")
print(f"corr(capacity, odo_km)   = {seg['capacity'].corr(seg['odo_km']):.2f}")
print(f"corr(capacity, soc_start)= {seg['capacity'].corr(seg['soc_start']):.2f}")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

sc = ax[0].scatter(seg["odo_km"], seg["soh"], c=seg["vmax_end"], cmap="viridis", s=70)
ax[0].plot(seg["odo_km"], seg["soh"], color="gray", lw=0.6, zorder=0)
ax[0].set(xlabel="odometer (km)", ylabel="SOH label", title="SOH vs mileage (color = max cell V at end)")
fig.colorbar(sc, ax=ax[0], label="vmax_end (V)")

ax[1].scatter(seg["vmax_end"], seg["capacity"], s=70, c="tab:red")
ax[1].set(xlabel="max cell voltage at end of segment (V)", ylabel="capacity (Ah)",
          title="Does an early-ended charge give low capacity?")

sc2 = ax[2].scatter(seg["soc_start"], seg["capacity"], c=seg["day"], cmap="plasma", s=70)
ax[2].set(xlabel="start SOC (%)", ylabel="capacity (Ah)", title="Capacity vs start SOC (color = day)")
fig.colorbar(sc2, ax=ax[2], label="day")

plt.tight_layout()
fig.savefig(OUT / "step3_labels.png", dpi=130)
print(f"saved {OUT / 'step3_labels.png'}")
plt.show()