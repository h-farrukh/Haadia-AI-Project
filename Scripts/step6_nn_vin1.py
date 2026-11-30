import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model import MultiModalSOH

OUT = Path(r"C:\Haadia AI Project\Processed\vin1")
EPOCHS, BATCH, LR, SEED = 120, 16, 1e-3, 0
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
torch.manual_seed(SEED); np.random.seed(SEED)

d = np.load(OUT / "hi_vin1.npz")
o = np.argsort(d["day"])
maps, seqs, pts = d["maps"][o], d["seqs"][o], d["pts"][o]
y, outl = d["soh"][o], d["outlier"][o].astype(bool)
n = len(y); cut = int(0.8 * n)
te = np.arange(cut, n)                                   # last 20% of life = test
pool = np.arange(cut)[~outl[:cut]]                       # train on clean labels only
perm = np.random.RandomState(SEED).permutation(pool)
nv = int(0.2 * len(perm)); va, tr = perm[:nv], perm[nv:]
print(f"train {len(tr)} | val {len(va)} | test {len(te)} ({int(outl[te].sum())} outliers)")

# normalisation fitted on TRAIN only
m_mu, m_sd = maps[tr].mean(), maps[tr].std()
s_mu, s_sd = seqs[tr].mean((0, 2), keepdims=True), seqs[tr].std((0, 2), keepdims=True) + 1e-6
p_mu, p_sd = pts[tr].mean(0), pts[tr].std(0) + 1e-6
y_mu, y_sd = y[tr].mean(), y[tr].std()

T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
VM = T(((maps - m_mu) / m_sd)[:, None]); SQ = T((seqs - s_mu) / s_sd); PT = T((pts - p_mu) / p_sd)
Y = T((y - y_mu) / y_sd)

model = MultiModalSOH(pts.shape[1]).to(dev)
print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
opt = torch.optim.Adam(model.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / 10 if e < 10 else 0.95 ** (e - 10))
lossf = nn.MSELoss()


def predict(idx):
    model.eval()
    with torch.no_grad():
        return model(VM[idx], SQ[idx], PT[idx]).cpu().numpy() * y_sd + y_mu


mape = lambda a, p: np.mean(np.abs(a - p) / a) * 100
best, best_state, t0 = 1e9, None, time.time()
for ep in range(EPOCHS):
    model.train()
    for b in np.array_split(np.random.permutation(tr), max(1, len(tr) // BATCH)):
        if len(b) < 2:
            continue                                     # BatchNorm needs > 1 sample
        opt.zero_grad()
        loss = lossf(model(VM[b], SQ[b], PT[b]), Y[b])
        loss.backward(); opt.step()
    sched.step()
    v = mape(y[va], predict(va))
    if v < best:
        best, best_state = v, {k: x.clone() for k, x in model.state_dict().items()}
    if ep % 10 == 0 or ep == EPOCHS - 1:
        print(f"epoch {ep:3d} | train loss {loss.item():.4f} | val MAPE {v:.2f}% | lr {sched.get_last_lr()[0]:.5f}")

model.load_state_dict(best_state)
p = predict(te)
clean = ~outl[te]
print(f"\ntraining time {time.time() - t0:.0f}s | best val MAPE {best:.2f}%")
print(f"TEST MAPE (time split): {mape(y[te], p):.2f}% | without outliers: {mape(y[te][clean], p[clean]):.2f}%")
print("for reference from step 5:  naive 3.84/2.96 | mileage-only 2.79/1.93 | RFR 2.25/1.42 | SVR 2.52/1.68")