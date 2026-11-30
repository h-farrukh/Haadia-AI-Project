"""
train.py - train MultiModalSOH (config M0), protocols A/B, LR schedules from Supp. Eq. S3 / Table 8.

  python train.py --limit 3000 --epochs 3 --seeds 0      # smoke test (writes smoke_* files)
  python train.py --protocol A --lr warmup --seeds 0     # 1 full run -> check time per epoch
  python train.py --protocol A B --lr warmup --seeds 0-9 # full; resumable (done seeds skipped)
"""
import os
import argparse, copy, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from model2 import MultiModalSOH

dev = "cuda" if torch.cuda.is_available() else "cpu"
M_OFF, M_SCL = 3.8, 0.3      # fixed unit change so fp16 keeps ~0.15 mV resolution (not data-fitted)


def load(fleet):
    c = fleet / "train_cache.npz"
    if not c.exists():
        df = pd.read_csv(fleet / "pooled_clean.csv")
        M, S, P, Y, V = [], [], [], [], []
        for vin, g in df.groupby("vin", sort=False):
            z = np.load(fleet / f"{vin}.npz"); i = g["idx"].to_numpy()
            M.append(((z["maps"][i] - M_OFF) / M_SCL).astype(np.float16))
            S.append(z["seqs"][i]); P.append(z["pts"][i])
            Y.append(g["soh"].to_numpy(np.float32)); V += [str(vin)] * len(i)
        np.savez(c, m=np.concatenate(M), s=np.concatenate(S), p=np.concatenate(P),
                 y=np.concatenate(Y), v=np.array(V))
    z = np.load(c)
    return z["m"], z["s"], z["p"], z["y"], z["v"]


def lr_at(i, mode):             # i = epoch, 1-based
    if mode == "warmup":        # Eq. S3
        return i * 1e-5 + 1e-5 if i <= 10 else 1.1e-4 * np.exp(-0.05 * (i - 10))
    if mode == "exp":           # [ASSUMPTION] 1e-4 * e^-0.05 per epoch from epoch 1
        return 1e-4 * np.exp(-0.05 * (i - 1))
    return 2e-5                 # fixed


def split(proto, seed, vins):   # [ASSUMPTION] same params as baselines.py (test 0.2, random_state=seed)
    idx = np.arange(len(vins))
    if proto == "A":
        return train_test_split(idx, test_size=0.2, random_state=seed)
    return next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(idx, groups=vins))


def norm_stats(D, tr):          # min-max, fitted on train only [ASSUMPTION]
    t = torch.as_tensor(tr, device=dev)
    m = D["m"][t]; m0 = m.amin().float(); mr = (m.amax().float() - m0).clamp_min(1e-6)
    s = D["s"][t]; s0 = s.amin((0, 2), keepdim=True); sr = (s.amax((0, 2), keepdim=True) - s0).clamp_min(1e-6)
    p = D["p"][t]; p0 = p.amin(0, keepdim=True); pr = (p.amax(0, keepdim=True) - p0).clamp_min(1e-6)
    return dict(m0=m0, mr=mr, s0=s0, sr=sr, p0=p0, pr=pr)


def batch(D, N, ib):
    ib = torch.as_tensor(ib, device=dev)
    return ((D["m"][ib].float().unsqueeze(1) - N["m0"]) / N["mr"],
            (D["s"][ib] - N["s0"]) / N["sr"],
            (D["p"][ib] - N["p0"]) / N["pr"]), D["y"][ib]


@torch.no_grad()
def predict(model, D, N, ids, bs=512):
    model.eval()
    return torch.cat([model(*batch(D, N, ids[b:b + bs])[0]) for b in range(0, len(ids), bs)])


def metrics(y, p, thr):
    e = np.abs(y - p) / y * 100
    lo = y <= thr
    return dict(mape=e.mean(), rmse=np.sqrt(np.mean((y - p) ** 2)) * 100, maxerr=e.max(),
                mape_low=e[lo].mean() if lo.any() else np.nan, n_test=len(y))


def run(proto, mode, seed, a, D, vins, thr, out):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, te = split(proto, seed, vins)
    N = norm_stats(D, tr)
    gv = None
    if a.gval:
        assert proto == "B", "--gval is for protocol B only"
        g_fit, g_val = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed + 1000).split(tr, groups=vins[tr]))
        gv = (tr[g_val], tr[g_fit])                      # fixed held-out vehicles inside the training set
    model = MultiModalSOH(variant=a.variant, cfg=a.cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr_at(1, mode))
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp)
    lossf = nn.MSELoss()
    rng = np.random.RandomState(seed)
    best, best_sd, start = np.inf, None, 1
    ck = out / f"{a.tag}ckpt_{proto}_{mode}_s{seed}.pt"
    if ck.exists():                                   # resume after Ctrl+C / crash
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); scaler.load_state_dict(c["sc"])
        best, best_sd, start = c["b"], c["bsd"], c["ep"] + 1
        rng.set_state(c["rng"]); print(f"  resumed after epoch {c['ep']}")
    t0 = time.time()
    for ep in range(start, a.epochs + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(ep, mode)
        if gv:
            va, fi = gv[0], rng.permutation(gv[1])
        else:
            p = rng.permutation(tr); nv = int(0.2 * len(p))
            va, fi = p[:nv], p[nv:]
        model.train(); tl = torch.zeros((), device=dev); nb = 0
        for b in range(0, len(fi), a.bs):
            ib = fi[b:b + a.bs]
            if len(ib) < 2:
                continue
            x, y = batch(D, N, ib)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp):
                loss = lossf(model(*x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.detach(); nb += 1
        vl = lossf(predict(model, D, N, va), D["y"][torch.as_tensor(va, device=dev)]).item()
        if vl < best:
            best, best_sd = vl, copy.deepcopy(model.state_dict())
        torch.save(dict(m=model.state_dict(), o=opt.state_dict(), sc=scaler.state_dict(), b=best,
                        bsd=best_sd, rng=rng.get_state(), ep=ep), ck.with_suffix(".tmp"))
        os.replace(ck.with_suffix(".tmp"), ck)
        if ep % 5 == 0 or ep == start:
            el = time.time() - t0; eta = el / (ep - start + 1) * (a.epochs - ep) / 60
            print(f"  [{proto}/{mode}/s{seed}] ep {ep} lr {lr_at(ep, mode):.1e} train {tl.item() / nb:.2e} "
               f"val {vl:.2e} best {best:.2e} | {el:.0f}s ETA {eta:.0f}m", flush=True)
    model.load_state_dict(best_sd)                                  # [ASSUMPTION] best-val checkpoint
    pr = predict(model, D, N, te).cpu().numpy()
    y = D["y"][torch.as_tensor(te, device=dev)].cpu().numpy()
    np.savez(out / f"{a.tag}preds_{proto}_{mode}_s{seed}.npz", y=y, p=pr, te=te)
    ck.unlink(missing_ok=True)
    return dict(protocol=proto, lr=mode, seed=seed, epochs=a.epochs, seconds=round(time.time() - t0),
                **{k: float(v) for k, v in metrics(y, pr, thr).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet")
    ap.add_argument("--protocol", nargs="+", default=["A"], choices=["A", "B"])
    ap.add_argument("--lr", nargs="+", default=["warmup"], choices=["warmup", "exp", "fixed"])
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=64)                   # [ASSUMPTION] unstated in paper
    ap.add_argument("--limit", type=int, help="smoke test: random subset of N samples")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--gval", action="store_true")       # [ASSUMPTION] vehicle-grouped val split, protocol B only
    ap.add_argument("--variant", default="m0", choices=["m0", "2mod", "1mod", "cnn", "rnn", "lstm", "fnn", "2dsort"])
    ap.add_argument("--cfg", default="m0", choices=["m0", "m1", "m2", "m3"])   # Supp. Table 4 size configs
    a = ap.parse_args()
    a.tag = ("smoke_" if a.limit else "") + ("amp_" if a.amp else "") + ("gval_" if a.gval else "") \
            + ("" if a.variant == "m0" else a.variant + "_")
    torch.backends.cudnn.benchmark = True
    fleet = Path(a.fleet)
    out = fleet if a.cfg == "m0" else fleet / a.cfg
    out.mkdir(exist_ok=True)
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)

    m, s, p, y, v = load(fleet)
    thr = float(np.quantile(y, 0.10))                               # bottom-10% SOH cutoff (global)
    if a.limit:
        sel = np.random.RandomState(0).permutation(len(y))[:a.limit]
        m, s, p, y, v = m[sel], s[sel], p[sel], y[sel], v[sel]
    D = dict(m=torch.from_numpy(m).to(dev), s=torch.from_numpy(s).to(dev),
             p=torch.from_numpy(p).to(dev), y=torch.from_numpy(y).to(dev))
    print(f"device {dev} | N={len(y)} | low-SOH thr={thr:.3f}")

    for proto in a.protocol:
        for mode in a.lr:
            f = out / f"{a.tag}results_{proto}_{mode}.jsonl"
            done = {json.loads(l)["seed"] for l in open(f)} if f.exists() else set()
            for sd in seeds:
                if sd in done:
                    print(f"{proto}/{mode}/s{sd} done, skip"); continue
                r = run(proto, mode, sd, a, D, v, thr, out)
                with open(f, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                print(f"==> {r}", flush=True)


if __name__ == "__main__":
    main()