"""cost_profile.py - params, FLOPs (bs=1), latency (bs=1,64), peak memory (bs=64) for the D3 models.
Imports MultiModalSOH (model2.py) and Net (novelty2.py, extreme-cell 'quant' model, C=5). Writes Processed/cost_table.csv (new file).
  python Scripts\\cost_profile.py [--out Processed\\cost_table.csv]"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.flop_counter import FlopCounterMode
sys.path.insert(0, str(Path(__file__).parent))
from model2 import MultiModalSOH
from novelty2 import Net

ap = argparse.ArgumentParser(); ap.add_argument("--out", default=r"C:\Haadia AI Project\Processed\cost_table.csv")
ap.add_argument("--warm", type=int, default=50); ap.add_argument("--runs", type=int, default=200)
a = ap.parse_args()
assert not Path(a.out).exists(), f"{a.out} exists; refusing to overwrite"
dev = "cuda"
MODELS = {"M0": lambda: MultiModalSOH(variant="m0"), "2-modal (no 2D map)": lambda: MultiModalSOH(variant="2mod"),
          "1-modal (15 points)": lambda: MultiModalSOH(variant="1mod"), "M0 + sorted 2D map": lambda: MultiModalSOH(variant="2dsort"),
          "Extreme-cell channels (quant, C=5)": lambda: Net(5)}

def inputs(name, b):
    s, p = torch.randn(b, 2, 151, device=dev), torch.randn(b, 15, device=dev)
    if name.startswith("Extreme"): return (torch.randn(b, 5, 96, device=dev), s, p)
    return (torch.randn(b, 1, 96, 96, device=dev), s, p)

def lat(m, name, b):
    x = inputs(name, b)
    with torch.no_grad():
        for _ in range(a.warm): m(*x)
        torch.cuda.synchronize(); t = []
        for _ in range(a.runs):
            torch.cuda.synchronize(); t0 = time.perf_counter(); m(*x); torch.cuda.synchronize(); t.append((time.perf_counter() - t0) * 1e3)
    return np.median(t), np.percentile(t, 5), np.percentile(t, 95)

rows = []
for name, mk in MODELS.items():
    m = mk().to(dev).eval()
    par = sum(p.numel() for p in m.parameters() if p.requires_grad)
    with torch.no_grad(), FlopCounterMode(display=False) as fc: m(*inputs(name, 1))
    l1, l64 = lat(m, name, 1), lat(m, name, 64)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(): m(*inputs(name, 64))
    torch.cuda.synchronize(); mem = torch.cuda.max_memory_allocated() / 2**20
    rows.append(dict(model=name, params=par, flops_bs1=fc.get_total_flops(), lat_bs1_med_ms=l1[0], lat_bs1_p5_ms=l1[1], lat_bs1_p95_ms=l1[2],
                     lat_bs64_med_ms=l64[0], lat_bs64_p5_ms=l64[1], lat_bs64_p95_ms=l64[2], peak_mem_bs64_MB=mem))
    print(f"{name}: done", flush=True); del m
df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
print(f"GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__} | fp32, eval, no_grad | warm {a.warm}, runs {a.runs}")
df2 = df.copy(); df2["params_M"] = df2.params / 1e6; df2["GFLOPs"] = df2.flops_bs1 / 1e9
print(df2[["model", "params_M", "GFLOPs", "lat_bs1_med_ms", "lat_bs1_p5_ms", "lat_bs1_p95_ms", "lat_bs64_med_ms", "lat_bs64_p5_ms", "lat_bs64_p95_ms", "peak_mem_bs64_MB"]].round(3).to_string(index=False))
