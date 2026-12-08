"""novelty2.py - replace 96x96 map branch with extreme-cell channels (C,96) -> 1D ResBranch. Imports train4/model2 untouched.
Variants (cells sorted by voltage per time-row; high V = leading/'weakest' proxy):
  min    : [min]                      minmax : [min, max]
  quant  : [min, p10, median, p90, max]   (adds spread info)
  top3   : 3 highest-V cells at end of window, fixed identity, ranked
"""
import argparse, copy, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from model2 import ResBranch, F1D
from train4 import load, lr_at, split, metrics, safe_path

dev = "cuda" if torch.cuda.is_available() else "cpu"
QI = {"min": [0], "minmax": [0, 95], "quant": [0, 9, 48, 86, 95]}
ts = lambda: time.strftime("%H:%M:%S")

def build(m, kind, transpose, chunk=4096):
    out = []
    for b in range(0, len(m), chunk):
        x = torch.from_numpy(m[b:b + chunk]).to(dev).float()          # (n, rows, cells)
        if transpose: x = x.transpose(1, 2)
        if kind == "top3":
            idx = x[:, -1, :].topk(3, dim=1).indices
            g = torch.gather(x, 2, idx[:, None, :].expand(-1, x.shape[1], -1))
        else:
            g = x.sort(dim=2).values[:, :, QI[kind]]
        out.append(g.permute(0, 2, 1).half().cpu())
    return torch.cat(out)                                              # (N, C, 96)

class Net(nn.Module):
    def __init__(self, C, k=5):                                        # [ASSUMPTION] k=5 for length-96 input
        super().__init__()
        self.be = ResBranch(1, C, F1D, k=k)
        self.bs = ResBranch(1, 2, F1D, k=30)
        self.bp = nn.Sequential(nn.Linear(15, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, e, s, p): return self.head(torch.cat([self.be(e), self.bs(s), self.bp(p)], 1)).squeeze(1)

def mm(x, tr, dims):  # train-only min-max
    t = x[tr]; lo = t.amin(dims, keepdim=True); return lo, (t.amax(dims, keepdim=True) - lo).clamp_min(1e-4)

def run(proto, seed, a, E, S, P, Y, v, thr, out):
    torch.manual_seed(seed); np.random.seed(seed); gen = torch.Generator(device=dev); gen.manual_seed(seed)
    tr, te = split(proto, seed, v)
    tr_t, te_t = (torch.as_tensor(i, device=dev, dtype=torch.long) for i in (tr, te))
    perm0 = tr_t[torch.randperm(len(tr_t), generator=gen, device=dev)]; nv = int(0.2 * len(tr_t))
    va, fi = perm0[:nv], perm0[nv:]
    N = dict(e=mm(E, fi, (0, 2)), s=mm(S, fi, (0, 2)), p=mm(P, fi, 0))
    nrm = lambda i: ((E[i].float() - N["e"][0]) / N["e"][1], (S[i] - N["s"][0]) / N["s"][1], (P[i] - N["p"][0]) / N["p"][1])
    model = Net(E.shape[1]).to(dev); opt = torch.optim.Adam(model.parameters(), lr=lr_at(1, "warmup"))
    lossf = nn.MSELoss(); best, bsd, t0 = np.inf, None, time.time()
    use_amp = a.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=use_amp)
    @torch.no_grad()
    def pred(ids):
        model.eval()
        with ac(): return torch.cat([model(*nrm(ids[b:b + 2048])) for b in range(0, len(ids), 2048)]).float()
    for ep in range(1, a.epochs + 1):
        for g in opt.param_groups: g["lr"] = lr_at(ep, "warmup")
        model.train(); f = fi[torch.randperm(len(fi), generator=gen, device=dev)]; tl = torch.zeros((), device=dev); nb = 0
        for b in range(0, len(f), a.bs):
            ib = f[b:b + a.bs]
            if len(ib) < 2: continue
            opt.zero_grad(set_to_none=True)
            with ac(): l = lossf(model(*nrm(ib)), Y[ib])
            scaler.scale(l).backward(); scaler.step(opt); scaler.update(); tl = tl + l.detach(); nb += 1
        vl = lossf(pred(va), Y[va]).item()
        if vl < best: best, bsd = vl, copy.deepcopy(model.state_dict())
        if ep % 10 == 0 or ep == 1: print(f"  [{ts()}] {a.variant}/{proto}/s{seed} ep {ep:3d} train {(tl/nb).item():.2e} val {vl:.2e} best {best:.2e} | {time.time()-t0:.0f}s", flush=True)
    model.load_state_dict(bsd); pr = pred(te_t).cpu().numpy(); y = Y[te_t].cpu().numpy()
    np.savez(safe_path(out / f"preds_{a.variant}_{proto}_s{seed}.npz"), y=y, p=pr, te=te)
    return dict(cfg="m0", protocol=proto, lr="warmup", seed=seed, bs=a.bs, epochs=a.epochs, seconds=round(time.time() - t0),
                test_mse=float(np.mean((y - pr) ** 2)), model="nov_" + a.variant, **{k: float(x) for k, x in metrics(y, pr, thr).items()})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet")
    ap.add_argument("--variant", default="minmax", choices=["min", "minmax", "quant", "top3"])
    ap.add_argument("--protocol", nargs="+", default=["A"], choices=["A", "B"])
    ap.add_argument("--seeds", default="0-9"); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--limit", type=int)
    ap.add_argument("--transpose", action="store_true", help="use if cells are rows in the map")
    ap.add_argument("--amp", action="store_true")
    a = ap.parse_args(); fleet = Path(a.fleet); out = fleet / "novelty2"; out.mkdir(exist_ok=True)
    lo, _, hi = a.seeds.partition("-"); seeds = range(int(lo), int(hi or lo) + 1)
    m, s, p, y, v = load(fleet); thr = float(np.quantile(y, 0.10))
    if a.limit: sel = np.random.RandomState(0).permutation(len(y))[:a.limit]; m, s, p, y, v = m[sel], s[sel], p[sel], y[sel], v[sel]
    t0 = time.time(); E = build(m, a.variant, a.transpose).to(dev); del m
    S, P, Y = (torch.from_numpy(q).to(dev) for q in (s, p, y))
    print(f"[{ts()}] variant={a.variant} E={tuple(E.shape)} N={len(y)} extract {time.time()-t0:.0f}s", flush=True)
    for proto in a.protocol:
        f = safe_path(out / f"results_{a.variant}_{proto}.jsonl")
        for sd in seeds:
            r = run(proto, sd, a, E, S, P, Y, v, thr, out)
            open(f, "a").write(json.dumps(r) + "\n"); print(f"[{ts()}] ==> {r}", flush=True)

if __name__ == "__main__": main()