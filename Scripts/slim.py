"""
slim.py - capacity / regularization sweep on the M0 architecture. Timestamped log, loss curves, saved weights.

  python slim.py --count                                       # parameter counts only (instant)
  python slim.py --cfg full f1d_half k1_7 small --epochs 30 --seeds 0 --protocol B --gval
  python slim.py --cfg full --wd 1e-4 --drop 0.2 --tag reg     # regularized M0
Outputs (in --fleet): slim_{tag}{cfg}_{proto}_s{seed}.npz (y,p,te,hist) + .pt (best weights), slim_results.jsonl
Graphs: --graphs/slim_curves.png (train/val loss per cfg, LR on 2nd axis)
"""
import argparse, copy, json, time
from datetime import datetime
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from model import ResBranch, F2D, F1D
import train as T

CFG = {  # name: (F2D, k2, F1D, k1)   [ASSUMPTION] reduced configs are my own choices, not from the paper
    "full":     (F2D, 5, F1D, 30),
    "f1d_half": (F2D, 5, (8, 8, 16, 16, 32, 32, 64, 64), 30),
    "k1_7":     (F2D, 5, F1D, 7),
    "small":    ((8, 8, 16, 16, 16, 16, 32, 32), 5, (8, 8, 16, 16, 32, 32, 64, 64), 7),
}


class Slim(nn.Module):
    """Same as MultiModalSOH 'm0' (drop=0 reproduces it) with configurable filters/kernels + optional head dropout."""
    def __init__(self, f2, k2, f1, k1, drop=0.0):
        super().__init__()
        self.b2d, self.b1d = ResBranch(2, 1, f2, k2), ResBranch(1, 2, f1, k1)
        self.bpt = nn.Sequential(nn.Linear(15, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(192, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def forward(self, m, q, p):
        return self.head(torch.cat([self.b2d(m), self.b1d(q), self.bpt(p)], 1)).squeeze(1)


def nparams(mod):
    return sum(p.numel() for p in mod.parameters())


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def run(name, a, D, v, thr, out):
    f2, k2, f1, k1 = CFG[name]
    seed = a.cur_seed
    torch.manual_seed(seed); np.random.seed(seed)
    tr, te = T.split(a.protocol, seed, v)
    N = T.norm_stats(D, tr)
    rng = np.random.RandomState(seed)
    if a.gval:
        assert a.protocol == "B", "--gval is for protocol B only"
        g_fit, g_val = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed + 1000).split(tr, groups=v[tr]))
        va, fit = tr[g_val], tr[g_fit]
    model = Slim(f2, k2, f1, k1, a.drop).to(T.dev)
    opt = torch.optim.Adam(model.parameters(), lr=T.lr_at(1, "warmup"), weight_decay=a.wd)
    lossf = nn.MSELoss()
    best, best_sd, hist, t0 = np.inf, None, [], time.time()
    for ep in range(1, a.epochs + 1):
        lr = T.lr_at(ep, "warmup")
        for g in opt.param_groups:
            g["lr"] = lr
        if not a.gval:
            p = rng.permutation(tr); nv = int(0.2 * len(p)); va, fit = p[:nv], p[nv:]
        fi = rng.permutation(fit)
        model.train(); tl, nb = 0.0, 0
        for b in range(0, len(fi), a.bs):
            ib = fi[b:b + a.bs]
            if len(ib) < 2:
                continue
            x, y = T.batch(D, N, ib)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(*x), y); loss.backward(); opt.step()
            tl += loss.item(); nb += 1
        vl = lossf(T.predict(model, D, N, va), D["y"][torch.as_tensor(va, device=T.dev)]).item()
        hist.append((ep, lr, tl / max(nb, 1), vl))
        if vl < best:
            best, best_sd = vl, copy.deepcopy(model.state_dict())
        log(f"{name}/{a.protocol}/s{seed} ep {ep}/{a.epochs} lr {lr:.1e} train {tl / max(nb, 1):.2e} val {vl:.2e} | {time.time() - t0:.0f}s")
    model.load_state_dict(best_sd)
    pr = T.predict(model, D, N, te).cpu().numpy()
    y = D["y"][torch.as_tensor(te, device=T.dev)].cpu().numpy()
    stem = f"slim_{a.tag}{name}_{a.protocol}_s{seed}"
    np.savez(out / f"{stem}.npz", y=y, p=pr, te=te, hist=np.array(hist))
    torch.save(best_sd, out / f"{stem}.pt")
    return dict(cfg=name, params=nparams(model), protocol=a.protocol, seed=seed, epochs=a.epochs, wd=a.wd, drop=a.drop,
                gval=a.gval, seconds=round(time.time() - t0), time=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                **{k: float(x) for k, x in T.metrics(y, pr, thr).items()})


def plot(a, fleet):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5)); ax2 = ax.twinx()
    for i, name in enumerate(a.cfg):
        f = fleet / f"slim_{a.tag}{name}_{a.protocol}_s{a.seeds_list[0]}.npz"
        if not f.exists():
            continue
        h = np.load(f)["hist"]
        ax.plot(h[:, 0], h[:, 2], "-", color=f"C{i}", label=f"{name} train")
        ax.plot(h[:, 0], h[:, 3], "--", color=f"C{i}", label=f"{name} val")
    ax2.plot(h[:, 0], h[:, 1], ":", color="grey", label="LR")
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE loss"); ax2.set_ylabel("learning rate")
    ax.legend(fontsize=7, ncol=2); ax.set_title(f"protocol {a.protocol}, seed {a.seeds_list[0]}")
    Path(a.graphs).mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(Path(a.graphs) / "slim_curves.png", dpi=150)
    log(f"saved {Path(a.graphs) / 'slim_curves.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet")
    ap.add_argument("--graphs", default=r"C:\Haadia AI Project\Graphs")
    ap.add_argument("--cfg", nargs="+", default=["full"], choices=list(CFG))
    ap.add_argument("--protocol", default="B", choices=["A", "B"])
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)                    # [ASSUMPTION] same as train.py
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--gval", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    if a.count:
        for n in CFG:
            m = Slim(*CFG[n])
            print(f"{n:9s} total {nparams(m) / 1e6:.2f}M | 2D {nparams(m.b2d) / 1e6:.2f}M | 1D {nparams(m.b1d) / 1e6:.2f}M | pts+head {(nparams(m.bpt) + nparams(m.head)) / 1e6:.3f}M")
        return
    lo, _, hi = a.seeds.partition("-")
    a.seeds_list = list(range(int(lo), int(hi or lo) + 1))
    fleet = Path(a.fleet)
    m, s, p, y, v = T.load(fleet)
    thr = float(np.quantile(y, 0.10))
    if a.limit:
        sel = np.random.RandomState(0).permutation(len(y))[:a.limit]
        m, s, p, y, v = m[sel], s[sel], p[sel], y[sel], v[sel]
    D = dict(m=torch.from_numpy(m).to(T.dev), s=torch.from_numpy(s).to(T.dev),
             p=torch.from_numpy(p).to(T.dev), y=torch.from_numpy(y).to(T.dev))
    log(f"device {T.dev} | N={len(y)} | cfgs {a.cfg} | proto {a.protocol} | epochs {a.epochs} | wd {a.wd} drop {a.drop} gval {a.gval}")
    for name in a.cfg:
        for sd in a.seeds_list:
            a.cur_seed = sd
            r = run(name, a, D, v, thr, fleet)
            with open(fleet / "slim_results.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            log(f"==> {r}")
    plot(a, fleet)


if __name__ == "__main__":
    main()
