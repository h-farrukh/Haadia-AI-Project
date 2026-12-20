r"""Compile all *results_*.jsonl under a root into one jsonl (+ compact summary). Skips backup folders and smoke runs.

Usage: python Scripts\compile_results.py [--root Processed] [--out Processed\compiled_results.jsonl] [--include-smoke]
Each output row = original record + file, run_tag, prefix, variant, amp, gval, smoke, version, description.
"""
import argparse, json, re
from pathlib import Path
import pandas as pd

VARIANTS = {"m0", "2mod", "1mod", "cnn", "rnn", "lstm", "fnn", "2dsort"}
PAT = re.compile(r"^(?P<tag>.*?)results_(?P<proto>[AB])_(?P<mode>warmup|exp|fixed)(?:_v(?P<ver>\d+))?$")


def parse(path):
    m = PAT.match(path.stem)
    if not m:
        return None
    toks = [t for t in m["tag"].split("_") if t]
    flags = {"smoke": "smoke" in toks, "amp": "amp" in toks, "gval": "gval" in toks}
    variant = next((t for t in toks if t in VARIANTS), "m0")
    prefix = "_".join(t for t in toks if t not in VARIANTS | {"smoke", "amp", "gval"})
    ver = int(m["ver"] or 1)
    desc = (f"{'SMOKE ' if flags['smoke'] else ''}variant={variant}, protocol={m['proto']}, lr={m['mode']}, "
            f"amp={flags['amp']}, gval={flags['gval']}, prefix='{prefix}', file version v{ver}")
    return dict(run_tag=m["tag"], prefix=prefix, variant=variant, **flags, version=ver, description=desc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\Haadia AI Project\Processed")
    ap.add_argument("--out", default=r"C:\Haadia AI Project\Processed\compiled_results.jsonl")
    ap.add_argument("--include-smoke", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    rows, skipped = [], 0
    for f in sorted(Path(a.root).rglob("*results_*.jsonl")):
        if f.resolve() == out.resolve() or any("backup" in x.lower() or "baxkup" in x.lower() for x in f.parts):
            continue
        meta = parse(f)
        if meta is None or (meta["smoke"] and not a.include_smoke):
            skipped += 1
            continue
        for i, line in enumerate(f.read_text().splitlines()):
            if line.strip():
                r = json.loads(line)
                rows.append({**r, "file": f.name, "folder": f.parent.name, "line": i, **meta})

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(rows)} rows from {len({r['file'] for r in rows})} files -> {out} (skipped {skipped} files)")
    if not rows:
        return

    df = pd.DataFrame(rows)
    key = ["folder", "prefix", "variant", "protocol", "lr", "seed", "amp", "gval", "cfg"]
    dup = df.duplicated(key, keep=False).sum()
    if dup:
        print(f"WARNING: {dup} rows share the same (prefix,variant,protocol,lr,seed,amp,gval,cfg) key")
    skip = {"seed", "bs", "epochs", "line", "version"}
    mets = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])
            and re.search(r"mape|rmse|max", c, re.I)]
    g = df.groupby(["folder", "prefix", "variant", "protocol", "lr"])
    s = g[mets].mean().round(3)
    s.insert(0, "seeds", g["seed"].apply(lambda x: ",".join(map(str, sorted(set(x))))))
    s.insert(0, "n", g.size())
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(s.to_string())


if __name__ == "__main__":
    main()
