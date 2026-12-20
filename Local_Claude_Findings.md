# Findings for Local_Claude_Tasks.md (Tasks 1 to 7; Task 8 not started)

Nothing existing was changed or overwritten. `train4.py`, `model2.py`, `novelty2.py` and all result files are untouched.

## Files created

| File | Task |
|---|---|
| `Scripts\tail_vehicles_v2.py` | 3 (copy of `tail_vehicles.py` with the fixes) |
| `Scripts\cost_profile.py` | 6 |
| `Scripts\make_backbone_table.py` | 7 |
| `Graphs\loss_ratios.csv` | 1 |
| `Graphs\loss_ratios_summary.txt` | 1 |
| `Graphs\fig_loss_curves_s2.png` | 1 (not viewed by me) |
| `Graphs\fig_tail_vehicles_v2.png` | 3 (not viewed by me) |
| `Graphs\fig_tail_vehicles_info.txt` | 3 |
| `Processed\cost_table.csv` | 6 |
| `Processed\tables_new\tab_backbone.tex` | 7 |
| `Processed\tables_new\backbone_table.csv` | 7 |
| `Local_Claude_Findings.md` | this file |

`loss_ratio_and_fig.py` and `make_d3_tables.py` were already in `Scripts\`. I did not edit them.

---

## Task 1. Loss ratios

Command:
```
python Scripts\loss_ratio_and_fig.py --dir "C:\Haadia AI Project\Processed\fleet" --out "C:\Haadia AI Project\Graphs" --seeds 0 1 2 --fig_seed 2
```
All 9 `cap_amp_gval_*hist_B_warmup_s{0,1,2}.npz` files were found. Contents of `loss_ratios_summary.txt`:
```
prefix=cap_amp_gval_ proto=B mode=warmup seeds=[0, 1, 2]

M0: n=3 seeds [0, 1, 2]
  final-epoch test/train: 25.6 to 31.3  (mean 27.7)
  best-val-checkpoint test / final train: 21.4 to 31.3
  best-val epoch: [15, 15, 15]
M0 + sorted 2D map: n=3 seeds [0, 1, 2]
  final-epoch test/train: 6.6 to 12.7  (mean 9.4)
  best-val-checkpoint test / final train: 6.3 to 10.9
  best-val epoch: [40, 55, 25]
2-modal: n=3 seeds [0, 1, 2]
  final-epoch test/train: 1.9 to 2.4  (mean 2.2)
  best-val-checkpoint test / final train: 1.9 to 2.2
  best-val epoch: [55, 35, 35]
```
Per-seed table (printed by the script, also in `loss_ratios.csv`):
```
           variant  seed  last_epoch  train_mse  val_mse  test_mse_last  test_mse_ckpt  final_ratio  ckpt_ratio  best_val_epoch
                M0     0         100    0.00005  0.00091        0.00153        0.00153     31.29827    31.34336              15
                M0     1         100    0.00005  0.00136        0.00126        0.00107     25.64214    21.79107              15
                M0     2         100    0.00004  0.00116        0.00101        0.00083     26.25109    21.42915              15
M0 + sorted 2D map     0         100    0.00008  0.00069        0.00070        0.00070      8.72290     8.65483              40
M0 + sorted 2D map     1         100    0.00009  0.00072        0.00062        0.00059      6.62321     6.33019              55
M0 + sorted 2D map     2         100    0.00005  0.00064        0.00068        0.00058     12.73766    10.93836              25
           2-modal     0         100    0.00025  0.00057        0.00059        0.00056      2.32348     2.20612              55
           2-modal     1         100    0.00028  0.00056        0.00051        0.00051      1.86252     1.86146              35
           2-modal     2         100    0.00023  0.00047        0.00054        0.00048      2.35861     2.09348              35
```
Note: the "ckpt ratio" in the script is test MSE at the best-validation checkpoint divided by the train MSE at the last epoch, as the script docstring says.

---

## Task 2. Noise ceiling (read only, nothing re-run)

Command that produced the existing outputs: `python Scripts\noise_ceiling.py` (not re-run).

1. **Model:** `RandomForestRegressor`, `n_estimators=100`, `min_samples_leaf=3`, `max_features=0.5`, `max_samples=0.5`, no depth limit, `n_jobs=1`, `random_state=seed` (lines 52-55). The script tags these `[UNSTATED IN PAPER - DEFAULT CHOICE]`.
2. **Features:** the 15-value `pts` array, built in `extract.py` lines 249-251, in this order: odometer at segment start, mean temperature, mean/median/SD/range of `q_hi`, mean/median/SD/range of `dv`, max charge current, mean charge current, `vmax_end`, min of tmin, mean of tmin. I cannot confirm from the code that this is exactly the paper's Table 1; the array has no column names and I did not have the paper text.
3. **Dataset:** `Processed\fleet`, 48,235 samples, 296 vehicles. Filters: 0.5 < SOH < 1.1, finite features, 0 < start SOC < 1, flagged outliers dropped. Start-SOC bins: edges 0.2, 0.3, 0.4 (4 bins, labelled 10-20, 20-30, 30-40, 40-50). The code only splits at those edges, so the labels assume start SOC runs from 10 to 50 %; I did not check that.
4. **Folds:** vehicle-level 5-fold. For each seed, vehicle IDs are shuffled with `RandomState(seed)` and vehicle `i` gets fold `i mod 5`. Seeds 0, 1, 2 (also the forest's `random_state`). Every sample gets one out-of-fold prediction per seed.
5. **Noise share f = 0.21.** Regression of the seed-averaged squared relative error of the unweighted model on `a^2 = 1/(1-s)^2`, ordinary least squares over all samples. `f = beta * mean(a^2) / mean(r^2)`.

   Lines 123-125:
   ```python
   ape0, ape1 = np.mean(np.abs(P0 - y) / y, 0), np.mean(np.abs(P1 - y) / y, 0)
   r2 = np.mean(((P0 - y) / y) ** 2, 0)
   a2 = 1.0 / (1.0 - s) ** 2
   ```
   Lines 80-85:
   ```python
   n, Sa, Sr, Saa, Sar = S
   ma, mr = Sa / n, Sr / n
   beta = (Sar / n - ma * mr) / (Saa / n - ma * ma)
   alpha = mr - beta * ma
   return alpha, beta, beta * ma / mr
   ```
   Lines 130-131:
   ```python
   S3 = vsum(v, nv, np.ones_like(y), a2, r2, a2 * a2, a2 * r2)
   alpha, beta, f_share = t3_from_totals(S3.sum(0))
   ```
   Printed: alpha = 6.29e-04, beta = 7.31e-05, f = 0.213, **95% CI (vehicle bootstrap) [0.006, 0.426]**. The interval is wide: f = 0.21 is not clearly different from 0. T1-implied beta is 1.21e-04.
6. **T4 "weighted":** training-time sample weights `(1 - s)^2` (`W_POW = 2`, lines 26, 65, 71). Evaluation is an unweighted mean. Plotted in the T4 panel: MAPE by start-SOC bin.

   | Bin | Unweighted | Weighted |
   |---|---|---|
   | 10-20 | 1.87 | 1.85 |
   | 20-30 | 1.95 | 1.98 |
   | 30-40 | 2.12 | 2.18 |
   | 40-50 | 2.16 | 2.27 |

   Overall MAPE 2.048 (unweighted) vs 2.101 (weighted), delta +0.053 pp, CI [0.034, 0.080]. Weighting does not help.

---

## Task 3. Tail vehicles

Command:
```
python Scripts\tail_vehicles_v2.py --pred "preds_B_warmup_s*.npz"
```
I made a copy (`tail_vehicles_v2.py`) instead of editing `tail_vehicles.py`, so the old figure `fig_tail_vehicles.png` is unchanged. The copy prints seeds-in-test per vehicle, puts `n seeds in test = k` in each title (two short lines, fontsize 8, constrained layout) and writes the info file. Contents of `Graphs\fig_tail_vehicles_info.txt`:
```
glob: C:\Haadia AI Project\Processed\fleet\preds_B_warmup_s*.npz
files: ['preds_B_warmup_s0.npz', 'preds_B_warmup_s1.npz', 'preds_B_warmup_s2.npz', 'preds_B_warmup_s3.npz', 'preds_B_warmup_s4.npz']
seeds used: [0, 1, 2, 3, 4]
tail threshold: soh<0.7, k=8, vehicles with n>=20 ranked by share below threshold
vehicles plotted: ['vin272', 'vin120', 'vin139', 'vin269', 'vin65', 'vin52', 'vin10', 'vin100', 'vin74', 'vin143']

vehicle  n_labels  seeds_in_test  has_pred  share<thr
vin272        207          2 True      0.618
vin120        243          1 True      0.029
vin139        311          1 True      0.006
vin269        230          2 True      0.004
vin65         724          0 False     0.003
vin52         687          2 True      0.001
vin10         140          1 True      0.000
vin100         65          0 False     0.000
vin74          61          2 True      0.000
vin143        527          0 False     0.000

fleet: 296 vehicles; seeds-in-test distribution: {0: 99, 1: 114, 2: 63, 3: 20}
```
Findings:
- The glob matches **5 seeds (0-4)**, not 3 as the task text assumes.
- vin65, vin100 and vin143 were never in a test set, so they have no prediction. The guess in the task is confirmed.
- 99 of 296 vehicles (33 %) were never tested across the 5 seeds.
- Only **vin272** is a real tail vehicle (62 % of its labels are below 0.70). The other "tail" vehicles have 0 to 3 % below 0.70, so the caption should not call them low-SOH vehicles. The last two (vin74, vin143) are in the list because the script adds the two vehicles closest to the fleet median ("typical").

---

## Task 4. Extreme-cell numbers on Protocol A

Rows of `Processed\fleet\novelty2\results_quant_*.jsonl` (the `amp` flag is not stored in any row; the rows have no `amp` key):

| File | Protocol | Seed | MAPE | Max err | Low-SOH MAPE | Seconds | Epochs |
|---|---|---|---|---|---|---|---|
| results_quant_A.jsonl | A | 0 | 1.9434 | 15.1683 | 2.6883 | 633 | 30 |
| results_quant_A_v2.jsonl | A | 0 | 1.7394 | 13.9087 | 2.3257 | 2142 | 100 |
| results_quant_A_v2.jsonl | A | 1 | 1.7416 | 14.6964 | 2.3683 | 2115 | 100 |
| results_quant_A_v2.jsonl | A | 2 | 1.7797 | 14.4092 | 2.3341 | 2111 | 100 |
| results_quant_B.jsonl | B | 0 | 2.1439 | 27.9965 | 3.3892 | 2141 | 100 |
| results_quant_B.jsonl | B | 1 | 2.0816 | 14.9387 | 3.1526 | 2168 | 100 |
| results_quant_B.jsonl | B | 2 | 2.1035 | 17.6618 | 2.6975 | 2204 | 100 |

**Answer:** `results_quant_A_v2.jsonl`, seeds 0, 1, 2, gives **1.7536 ± 0.0227** (sample SD; population SD 0.0185). That matches the tex's 1.75 ± 0.02.

**Why the compact report disagrees.** In `runs_report_compact.jsonl`:
- `preds_quant_A_v2` lists only seed 0 (1.7394).
- `preds_quant_A` lists seeds 0, 1, 2 with mean 1.8216, population SD 0.0875, range [1.7416, 1.9434].

The range shows that this "3 seeds" entry mixes the 30-epoch seed-0 run (1.9434, from `results_quant_A.jsonl`) with the 100-epoch seeds 1 and 2 (1.7416 and 1.7797, from the v2 file). Check: (1.9434 + 1.7416 + 1.7797) / 3 = 1.8216. I infer that the v2 runs for seeds 1 and 2 saved predictions under the old `preds_quant_A` name, but I did not verify that in the code. So the 1.8216 figure is a mixture and should not be used. The 1.75 ± 0.02 figure comes from three seeds that all ran 100 epochs.

`make_d3_tables.py` reads `results_quant_A_v2.jsonl` for Protocol A (see its usage line), so the tables use the right file.

---

## Task 5. Segment counts

| Dataset | Folder | Rows of `pooled_clean.csv` | Vehicles |
|---|---|---|---|
| fleet | `C:\Haadia AI Project\Processed\fleet` | 48,235 | 296 |
| fleet_paper | `C:\Haadia AI Project\Processed\fleet_paper` | 9,080 | 293 |

---

## Task 6. Cost table

Command:
```
python Scripts\cost_profile.py
```
Output: `Processed\cost_table.csv` (the script refuses to overwrite it if it exists).

Constructors used (read from the code first): `MultiModalSOH(variant=...)` from `model2.py` with `"m0"`, `"2mod"`, `"1mod"`, `"2dsort"` and default `cfg="m0"`, `n_points=15`; and `Net(5)` from `novelty2.py` for the extreme-cell channels (the "quant" variant, 5 channels: min, p10, median, p90, max). Inputs: map `(N,1,96,96)`, sequence `(N,2,151)`, points `(N,15)`; for `Net`, extreme-cell `(N,5,96)`.

```
GPU NVIDIA GeForce RTX 4060 | torch 2.14.1+cu126 | fp32, eval, no_grad | warm 50, runs 200
                             model  params_M  GFLOPs  lat_bs1_med_ms  lat_bs1_p5_ms  lat_bs1_p95_ms  lat_bs64_med_ms  lat_bs64_p5_ms  lat_bs64_p95_ms  peak_mem_bs64_MB
                                M0     2.953   0.349           9.581          9.452          12.545            9.629           9.357           10.925            93.817
               2-modal (no 2D map)     2.346   0.064           4.903          4.859           5.067            4.937           4.865            5.249            24.994
               1-modal (15 points)     0.009   0.000           0.452          0.442           0.477            0.483           0.471            0.495            10.553
                M0 + sorted 2D map     2.953   0.349           9.547          9.386          13.864            9.600           9.348            9.970            96.067
Extreme-cell channels (quant, C=5)     2.776   0.071           9.383          9.236           9.886            9.370           9.295            9.633            24.560
```
Notes:
- fp32 only. I did not try AMP.
- **Latency at batch size 1 and 64 is the same (about 9.6 ms for M0).** That means the timing is dominated by per-call GPU launch overhead, not compute, so it says little about FLOPs. Do not read the latency differences as compute cost. Do not read the 2-modal vs M0 ratio (4.9 vs 9.6 ms) as a pure FLOP effect either.
- GFLOPs are as reported by `FlopCounterMode` at batch size 1 (it counts a multiply-add as 2 FLOPs). The counter printed a warning that triton kernels are not counted; none are used here.
- Peak memory is `max_memory_allocated()` after one forward pass at batch size 64, so it includes the model weights, the inputs and the activations.
- Parameter count for 1-modal prints as 0.009 M (about 9,000).
- The sorted 2D map has the same parameters and FLOPs as M0. The sort itself shows up only as a small memory increase (96.1 vs 93.8 MB) and no clear latency change.

---

## Task 7. Backbone table with the new RNN seeds

**`make_d3_tables.py` does not produce `tab_backbone.tex`.** Its outputs are `tab_main_B.tex`, `tab_AB.tex`, `tab_sens.tex` and `tab_repro_A.tex`. It also reads no backbone or RNN result. It needs `--union --baselines --quant-b --quant-a --report` and a `params.json`, and I found no `params.json` in the project. I therefore did not run it.

I wrote `Scripts\make_backbone_table.py` instead. It reads `Processed\fleet_paper\paper_amp_*results_{A,B}_warmup*.jsonl` including the `_v2` files, and uses the sample SD (ddof=1). The RNN seeds 1 and 2 are present now (`paper_amp_rnn_results_{A,B}_warmup_v2.jsonl`).

Command:
```
python Scripts\make_backbone_table.py
```
Output files: `Processed\tables_new\tab_backbone.tex` and `Processed\tables_new\backbone_table.csv`.

```
variant  A_n   A_seeds  A_mape  A_mape_sd  B_n   B_seeds  B_mape  B_mape_sd  B_mape_low  B_maxerr
     m0    3 [0, 1, 2]   2.839      0.085    3 [0, 1, 2]   3.974      0.201       7.981    39.397
    cnn    3 [0, 1, 2]   2.892      0.076    3 [0, 1, 2]   4.168      0.209       8.416    40.643
    rnn    3 [0, 1, 2]   2.896      0.088    3 [0, 1, 2]   4.480      0.021       9.094    42.927
   lstm    3 [0, 1, 2]   2.825      0.092    3 [0, 1, 2]   4.344      0.102       8.833    42.228
    fnn    3 [0, 1, 2]   3.088      0.210    3 [0, 1, 2]   4.746      0.408       9.195    43.485
```
**RNN row:** Protocol A **2.90 ± 0.09 %**, Protocol B **4.48 ± 0.02 %**, 3 seeds each. This matches the expected values in the task.

LaTeX body (from `tab_backbone.tex`):
```
M0 (ResNet 1D + 2D) & 2.84 $\pm$ 0.08 & 3.97 $\pm$ 0.20 & 7.98 $\pm$ 0.83 & 39.40 $\pm$ 3.79 \\
CNN (no shortcuts) & 2.89 $\pm$ 0.08 & 4.17 $\pm$ 0.21 & 8.42 $\pm$ 0.58 & 40.64 $\pm$ 3.39 \\
RNN & 2.90 $\pm$ 0.09 & 4.48 $\pm$ 0.02 & 9.09 $\pm$ 0.30 & 42.93 $\pm$ 3.09 \\
LSTM & 2.83 $\pm$ 0.09 & 4.34 $\pm$ 0.10 & 8.83 $\pm$ 0.88 & 42.23 $\pm$ 6.07 \\
FNN & 3.09 $\pm$ 0.21 & 4.75 $\pm$ 0.41 & 9.19 $\pm$ 0.31 & 43.49 $\pm$ 6.25 \\
```
The M0 Protocol A SD (0.085) prints as 0.08 because of floating-point rounding; it would be 0.09 if rounded half up.

I did not overwrite `Processed\compiled_results.jsonl`; the table was built from the result files directly, so it does not depend on that file's current state.

---

## Task 8

Not started, as agreed. `tabpfn` is not installed.

---

## README lines (one command per output)

| Output | Command |
|---|---|
| `fig_loss_curves_s2.png`, `loss_ratios_summary.txt`, `loss_ratios.csv` | `python Scripts\loss_ratio_and_fig.py --dir "C:\Haadia AI Project\Processed\fleet" --out "C:\Haadia AI Project\Graphs" --seeds 0 1 2 --fig_seed 2` |
| `fig_tail_vehicles_v2.png`, `fig_tail_vehicles_info.txt` | `python Scripts\tail_vehicles_v2.py --pred "preds_B_warmup_s*.npz"` |
| `noise_ceiling_T3T4.png` (and `Processed\noise_ceiling\`) | `python Scripts\noise_ceiling.py` (existing output; not re-run here) |
| `cost_table.csv` | `python Scripts\cost_profile.py` |
| `tab_backbone.tex` | `python Scripts\make_backbone_table.py` |
| `tab_main_B.tex`, `tab_AB.tex`, `tab_sens.tex`, `tab_repro_A.tex` | `python Scripts\make_d3_tables.py --union ... --baselines ... --quant-b ... --quant-a ... --report ... --params ... --out ...` (arguments listed in its docstring; `params.json` not found, so not run) |
| `fig_novelty_vehicle_bias.png`, `fig_pred_by_sohbin_A_vs_B.png` | I did not find or verify the commands for these. |

`novelty.py` imports `palette.py`; `palette.py` is present in `Scripts\`, so it just needs to be committed with it.

## Open issues

1. The 1.8216 figure in `runs_report_compact.jsonl` for `preds_quant_A` mixes a 30-epoch run with two 100-epoch runs. The tex's 1.75 ± 0.02 is correct and comes from `results_quant_A_v2.jsonl`. The report should be regenerated or that row ignored.
2. The tail-vehicle figure covers 5 seeds, not 3, and 99 of 296 vehicles were never tested. Only vin272 is a real low-SOH vehicle.
3. `tab_backbone.tex` is not made by `make_d3_tables.py`; my separate script makes it. `params.json` is missing for the main script.
4. Cost-table latencies are launch-overhead bound (batch 1 equals batch 64). Quote parameters, FLOPs and memory, and say that latency is not a compute measure.
5. The noise share f = 0.21 has a 95% CI of [0.006, 0.426].
6. I have not looked at the PNGs I generated, so the layout and title fixes in `fig_tail_vehicles_v2.png` are unchecked.
