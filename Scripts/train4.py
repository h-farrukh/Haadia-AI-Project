"""
train4.py - MultiModalSOH trainer with Train / Validation / Test MSE logging & curve plotting.
Zero-overwrite safe: uses a separate prefix and auto-increments filenames if a file already exists.
"""
import os
import argparse, copy, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from model2 import MultiModalSOH

dev = "cuda" if torch.cuda.is_available() else "cpu"
M_OFF, M_SCL = 3.8, 0.3


def safe_path(path: Path) -> Path:
    """Never overwrite an existing file; append _v2, _v3, ... if path exists."""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    k = 2
    while True:
        cand = path.with_name(f"{stem}_v{k}{suffix}")
        if not cand.exists():
            return cand
        k += 1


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


def lr_at(i, mode, scale=1.0):
    if mode == "warmup":
        base = i * 1e-5 + 1e-5 if i <= 10 else 1.1e-4 * np.exp(-0.05 * (i - 10))
    elif mode == "exp":
        base = 1e-4 * np.exp(-0.05 * (i - 1))
    else:
        base = 2e-5
    return base * scale


def split(proto, seed, vins):
    idx = np.arange(len(vins))
    if proto == "A":
        return train_test_split(idx, test_size=0.2, random_state=seed)
    return next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(idx, groups=vins))


def norm_stats(D, tr_t):
    m = D["m"][tr_t]; m0 = m.amin().float(); mr = (m.amax().float() - m0).clamp_min(1e-6)
    s = D["s"][tr_t]; s0 = s.amin((0, 2), keepdim=True); sr = (s.amax((0, 2), keepdim=True) - s0).clamp_min(1e-6)
    p = D["p"][tr_t]; p0 = p.amin(0, keepdim=True); pr = (p.amax(0, keepdim=True) - p0).clamp_min(1e-6)
    return dict(m0=m0, mr=mr, s0=s0, sr=sr, p0=p0, pr=pr)


def batch_gpu(D, N, ib_t):
    return ((D["m"][ib_t].float().unsqueeze(1) - N["m0"]) / N["mr"],
            (D["s"][ib_t] - N["s0"]) / N["sr"],
            (D["p"][ib_t] - N["p0"]) / N["pr"]), D["y"][ib_t]


@torch.no_grad()
def predict(model, D, N, ids_t, bs=1024):
    model.eval()
    return torch.cat([model(*batch_gpu(D, N, ids_t[b:b + bs])[0]) for b in range(0, len(ids_t), bs)])


def metrics(y, p, thr):
    e = np.abs(y - p) / y * 100
    lo = y <= thr
    return dict(mape=e.mean(), rmse=np.sqrt(np.mean((y - p) ** 2)) * 100, maxerr=e.max(),
                mape_low=e[lo].mean() if lo.any() else np.nan, n_test=len(y))


def save_loss_plot(hist, final_test_mse, out, a, proto, mode, seed):
    hist_arr = np.array(hist, dtype=np.float64)
    hist_path = safe_path(out / f"{a.tag}hist_{proto}_{mode}_s{seed}.npz")
    np.savez(hist_path, hist=hist_arr, final_test_mse=final_test_mse)

    epochs = hist_arr[:, 0]
    train_curve = hist_arr[:, 1]
    val_curve = hist_arr[:, 2]

    plt.figure(figsize=(8.0, 5.0))
    plt.plot(epochs, train_curve, label="Train MSE", linewidth=2, color="#1f77b4")
    plt.plot(epochs, val_curve, label="Validation MSE", marker="o", markersize=3.5, linewidth=1.6, color="#ff7f0e")

    if hist_arr.shape[1] >= 4:
        test_curve = hist_arr[:, 3]
        plt.plot(epochs, test_curve, label="Test MSE (per epoch, passive)",
                 marker="s", markersize=3.5, linewidth=1.6, color="#2ca02c")

    plt.axhline(final_test_mse, color="#d62728", linestyle="--", linewidth=1.5,
                label=f"Best-Val Checkpoint Test MSE ({final_test_mse:.2e})")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (log scale)")
    plt.title(f"Train vs. Validation vs. Test Cost ({a.cfg.upper()}, Protocol {proto}, {mode}, Seed {seed})")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plot_path = safe_path(out / f"{a.tag}loss_curve_{proto}_{mode}_s{seed}.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"  saved loss plot -> {plot_path}", flush=True)


def run(proto, mode, seed, a, D, vins, thr, out):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tr, te = split(proto, seed, vins)
    tr_t = torch.as_tensor(tr, device=dev, dtype=torch.long)
    te_t = torch.as_tensor(te, device=dev, dtype=torch.long)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    if a.gval:
        assert proto == "B", "--gval is for protocol B only"
        g_fit, g_val = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed + 1000).split(tr, groups=vins[tr]))
        va_fixed = torch.as_tensor(tr[g_val], device=dev, dtype=torch.long)
        fi_fixed = torch.as_tensor(tr[g_fit], device=dev, dtype=torch.long)
    elif not a.resample_val:
        nv = int(0.2 * len(tr_t))
        perm0 = tr_t[torch.randperm(len(tr_t), generator=gen, device=dev)]
        va_fixed, fi_fixed = perm0[:nv], perm0[nv:]
    else:
        va_fixed, fi_fixed = None, None

    norm_idx = fi_fixed if fi_fixed is not None else tr_t
    N = norm_stats(D, norm_idx)

    raw_model = MultiModalSOH(variant=a.variant, cfg=a.cfg).to(dev)
    model = torch.compile(raw_model) if (a.compile and hasattr(torch, "compile")) else raw_model

    opt = torch.optim.Adam(raw_model.parameters(), lr=lr_at(1, mode, a.lr_scale))
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and dev == "cuda")
    lossf = nn.MSELoss()

    best, best_sd, start, hist = np.inf, None, 1, []
    ck = safe_path(out / f"{a.tag}ckpt_{proto}_{mode}_s{seed}.pt")

    t0 = time.time()
    nv = int(0.2 * len(tr_t))
    eval_bs = max(1024, a.bs * 4)

    for ep in range(start, a.epochs + 1):
        cur_lr = lr_at(ep, mode, a.lr_scale)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        if fi_fixed is not None:
            va_t = va_fixed
            fi_t = fi_fixed[torch.randperm(len(fi_fixed), generator=gen, device=dev)]
        else:
            perm = tr_t[torch.randperm(len(tr_t), generator=gen, device=dev)]
            va_t, fi_t = perm[:nv], perm[nv:]

        model.train()
        tl = torch.zeros((), device=dev)
        nb = 0
        for b in range(0, len(fi_t), a.bs):
            ib_t = fi_t[b:b + a.bs]
            if len(ib_t) < 2:
                continue
            x, y = batch_gpu(D, N, ib_t)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp and dev == "cuda"):
                loss = lossf(model(*x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.detach()
            nb += 1

        do_val = (ep == 1) or (ep % a.val_every == 0) or (ep > a.epochs - 15)
        if do_val:
            train_mse = float(tl.item() / nb)
            with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp and dev == "cuda"):
                vl = lossf(predict(model, D, N, va_t, bs=eval_bs), D["y"][va_t]).item()
                te_l = lossf(predict(model, D, N, te_t, bs=eval_bs), D["y"][te_t]).item()

            hist.append((ep, train_mse, float(vl), float(te_l)))

            if vl < best:
                best, best_sd = vl, copy.deepcopy(raw_model.state_dict())
                torch.save(dict(m=raw_model.state_dict(), o=opt.state_dict(), sc=scaler.state_dict(),
                                b=best, bsd=best_sd, hist=hist, gen=gen.get_state(), ep=ep), ck.with_suffix(".tmp"))
                os.replace(ck.with_suffix(".tmp"), ck)

            if ep % 10 == 0 or ep == start or ep == a.epochs:
                el = time.time() - t0
                eta = el / (ep - start + 1) * (a.epochs - ep) / 60
                print(f"  [{a.cfg}/{proto}/{mode}/s{seed}] ep {ep:3d} lr {cur_lr:.1e} "
                      f"train {train_mse:.2e} val {vl:.2e} test {te_l:.2e} best_val {best:.2e} | {el:.0f}s ETA {eta:.1f}m",
                      flush=True)

    raw_model.load_state_dict(best_sd)
    with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp and dev == "cuda"):
        pr = predict(raw_model, D, N, te_t, bs=eval_bs).cpu().numpy()
    y = D["y"][te_t].cpu().numpy()
    final_test_mse = float(np.mean((y - pr) ** 2))

    preds_path = safe_path(out / f"{a.tag}preds_{proto}_{mode}_s{seed}.npz")
    np.savez(preds_path, y=y, p=pr, te=te)
    save_loss_plot(hist, final_test_mse, out, a, proto, mode, seed)
    ck.unlink(missing_ok=True)

    return dict(cfg=a.cfg, protocol=proto, lr=mode, seed=seed, bs=a.bs, epochs=a.epochs,
                seconds=round(time.time() - t0), test_mse=final_test_mse,
                **{k: float(v) for k, v in metrics(y, pr, thr).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default=r"C:\Haadia AI Project\Processed\fleet")
    ap.add_argument("--protocol", nargs="+", default=["A"], choices=["A", "B"])
    ap.add_argument("--lr", nargs="+", default=["warmup"], choices=["warmup", "exp", "fixed"])
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--val-every", type=int, default=1, help="evaluate val & test every N epochs")
    ap.add_argument("--resample-val", action="store_true",
                    help="re-sample validation split each epoch (legacy behavior; default keeps val fixed)")
    ap.add_argument("--tag-prefix", default="testcurve_",
                    help="prefix added to all output files so previous runs are never overwritten")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--gval", action="store_true")
    ap.add_argument("--variant", default="m0", choices=["m0", "2mod", "1mod", "cnn", "rnn", "lstm", "fnn", "2dsort"])
    ap.add_argument("--cfg", default="m0", choices=["m0", "m1", "m2", "m3", "1dlite", "1dk5"])
    a = ap.parse_args()

    a.tag = a.tag_prefix + ("smoke_" if a.limit else "") + ("amp_" if a.amp else "") + ("gval_" if a.gval else "") \
        + ("" if a.variant == "m0" else a.variant + "_")
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    fleet = Path(a.fleet)
    out = fleet if a.cfg == "m0" else fleet / a.cfg
    out.mkdir(exist_ok=True)
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)

    m, s, p, y, v = load(fleet)
    thr = float(np.quantile(y, 0.10))
    if a.limit:
        sel = np.random.RandomState(0).permutation(len(y))[:a.limit]
        m, s, p, y, v = m[sel], s[sel], p[sel], y[sel], v[sel]
    D = dict(m=torch.from_numpy(m).to(dev), s=torch.from_numpy(s).to(dev),
             p=torch.from_numpy(p).to(dev), y=torch.from_numpy(y).to(dev))
    print(f"device {dev} | tag={a.tag} | cfg={a.cfg} | bs={a.bs} | amp={a.amp} | N={len(y)} | low-SOH thr={thr:.3f}", flush=True)

    for proto in a.protocol:
        for mode in a.lr:
            f = safe_path(out / f"{a.tag}results_{proto}_{mode}.jsonl")
            for sd in seeds:
                r = run(proto, mode, sd, a, D, v, thr, out)
                with open(f, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                print(f"==> {r}", flush=True)


if __name__ == "__main__":
    main()