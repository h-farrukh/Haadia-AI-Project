import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import rarfile

rarfile.UNRAR_TOOL = r"C:\Program Files\WinRAR\UnRAR.exe"
RAW_DIR = Path(r"C:\Haadia AI Project\Raw Data")
RAR = RAW_DIR / "vin1.rar"
REST_GAP_S = 3600
CHUNK = 100_000
N_CELLS, N_PROBES = 96, 32

T0 = time.time()
TIMINGS = {}
BAD_EXAMPLES = []          # a few non-numeric tokens, for inspection


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


@contextmanager
def stage(name):
    t = time.time()
    log(f"START {name}")
    yield
    TIMINGS[name] = time.time() - t
    log(f"END   {name}: {TIMINGS[name]:.1f}s")


def split_arr(s, n):
    """Series of 'a~b~c...' -> (rows, n) float32 array.
    Wrong count, empty values, or non-numeric tokens -> NaN row. Returns (array, n_bad_rows)."""
    s = s.fillna("").astype(str)
    out = np.full((len(s), n), np.nan, dtype=np.float32)
    ok = (s.str.count("~") == n - 1) & ~s.str.contains("~~", regex=False) \
         & ~s.str.startswith("~") & ~s.str.endswith("~")
    n_bad = int((~ok).sum())
    good = s[ok]
    if len(good) == 0:
        return out, n_bad
    try:                                    # fast path: whole chunk at once
        flat = np.fromstring("~".join(good.tolist()), sep="~", dtype=np.float32)
        if flat.size != len(good) * n:
            raise ValueError("size mismatch")
        out[ok.values] = flat.reshape(-1, n)
    except ValueError:                      # slow path: only for chunks with a bad token
        idx = np.flatnonzero(ok.values)
        for i, row in zip(idx, good.tolist()):
            try:
                out[i] = np.array(row.split("~"), dtype=np.float32)
            except ValueError:
                n_bad += 1                  # row stays NaN
                if len(BAD_EXAMPLES) < 10:
                    for tok in row.split("~"):
                        try:
                            float(tok)
                        except ValueError:
                            BAD_EXAMPLES.append(tok)
                            break
    return out, n_bad


def read_vehicle(rar_path):
    """Read in chunks and parse each chunk immediately, so only numeric arrays stay in RAM."""
    nums, cells, temps = [], [], []
    bad_c = bad_t = n = 0
    est_total = t_first = None
    with rarfile.RarFile(rar_path) as a:
        name = [f for f in a.namelist() if f.lower().endswith(".csv")][0]
        size_mb = a.getinfo(name).file_size / 1e6
        log(f"found {name} ({size_mb:.1f} MB uncompressed)")
        with a.open(name) as f:
            for ch in pd.read_csv(f, encoding="utf-8-sig", chunksize=CHUNK,
                                  dtype={"batteryvoltage": str, "probetemperatures": str}):
                if est_total is None:       # estimate total rows from the first chunk
                    bytes_per_row = (ch["batteryvoltage"].astype(str).str.len().mean()
                                     + ch["probetemperatures"].astype(str).str.len().mean() + 60)
                    est_total = size_mb * 1e6 / bytes_per_row
                    t_first = time.time()
                c, bc = split_arr(ch["batteryvoltage"], N_CELLS)
                t, bt = split_arr(ch["probetemperatures"], N_PROBES)
                cells.append(c); temps.append(t); bad_c += bc; bad_t += bt
                nums.append(ch.drop(columns=["batteryvoltage", "probetemperatures"]))
                n += len(ch)
                done = min(n / est_total, 0.999)
                elapsed = time.time() - t_first
                eta = elapsed / max(done, 1e-9) * (1 - done) / 60
                log(f"  read+parsed {n:,} rows | ~{100 * done:.0f}% | ETA ~{eta:.1f} min")
    df = pd.concat(nums, ignore_index=True)
    return df, np.vstack(cells), np.vstack(temps), bad_c, bad_t, size_mb


# ------------------------------------------------------------------ load (cached)
OUT = Path(r"C:\Haadia AI Project\Processed\vin1")
OUT.mkdir(parents=True, exist_ok=True)

if (OUT / "df.pkl").exists():
    with stage("load from cache"):
        df = pd.read_pickle(OUT / "df.pkl")
        cells = np.load(OUT / "cells.npy")
        temps = np.load(OUT / "temps.npy")
        size_mb, bad_c, bad_t = 2820.1, 0, 0     # only used in the printout
else:
    with stage("read + parse"):
        df, cells, temps, bad_c, bad_t, size_mb = read_vehicle(RAR)
        print(f"   malformed/empty rows -> NaN: cells {bad_c:,} | temps {bad_t:,}")
        if BAD_EXAMPLES:
            print("   examples of non-numeric tokens:", BAD_EXAMPLES)

    with stage("sort by terminaltime"):
        if not df["terminaltime"].is_monotonic_increasing:
            order = np.argsort(df["terminaltime"].values, kind="stable")
            df = df.iloc[order].reset_index(drop=True)
            cells, temps = cells[order], temps[order]
        else:
            print("   already sorted")

    with stage("save cache"):
        np.save(OUT / "cells.npy", cells)
        np.save(OUT / "temps.npy", temps)
        df.to_pickle(OUT / "df.pkl")
        print(f"   cached to {OUT}")

# ------------------------------------------------------------------ diagnostics
with stage("diagnostics"):
    print("\nrows:", f"{len(df):,}", "| cell cols:", cells.shape[1], "| temp cols:", temps.shape[1])
    print("rows with any NaN cell:", int(np.isnan(cells).any(1).sum()),
          "| any NaN temp:", int(np.isnan(temps).any(1).sum()))

    t = df["terminaltime"]
    dt = t.diff().dropna()
    print("\ntime range (s):", t.min(), "->", t.max(), "| monotonic:", t.is_monotonic_increasing,
          "| duplicate timestamps:", int(t.duplicated().sum()))
    print("most common time steps (s):", dt.value_counts().head(5).to_dict())
    print("rest gaps > 1 h:", int((dt > REST_GAP_S).sum()))

    print("\nchargestatus counts:", df["chargestatus"].value_counts().to_dict())
    print("SOC range:", df["soc"].min(), "-", df["soc"].max())
    print("max cell V:", df["maxvoltagebattery"].max(), "| min cell V:", df["minvoltagebattery"].min())
    print("current range (A):", df["totalcurrent"].min(), "to", df["totalcurrent"].max())
    print("odometer (km):", df["totalodometer"].min(), "->", df["totalodometer"].max())

    chg = (df["chargestatus"] == 1).astype(int)
    runs = (chg.diff().fillna(0) == 1).sum() + int(chg.iloc[0] == 1)
    print("\ncharging runs:", int(runs))
    reach100 = ((df["soc"] >= 100) & (df["chargestatus"] == 1)).astype(int).diff().fillna(0).eq(1).sum()
    print("runs that reach SOC 100:", int(reach100))

# ------------------------------------------------------------------ timing summary
total = time.time() - T0
mem_mb = (df.memory_usage(deep=True).sum() + cells.nbytes + temps.nbytes) / 1e6
print("\n" + "=" * 50)
print("TIMING SUMMARY")
for k, v in TIMINGS.items():
    print(f"  {k:<24}{v:8.1f}s  ({100 * v / total:4.1f}%)")
print(f"  {'TOTAL':<24}{total:8.1f}s")
print(f"\nfile size: {size_mb:.1f} MB | rows: {len(df):,} | memory in RAM: {mem_mb:.0f} MB")
print(f"speed: {size_mb / total:.2f} MB/s | {len(df) / total:,.0f} rows/s")
print(f"per GB of CSV: ~{1000 / (size_mb / total) / 60:.1f} min, ~{mem_mb / size_mb:.2f} GB RAM")
print("=" * 50)

