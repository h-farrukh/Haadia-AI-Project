import rarfile
from pathlib import Path

rarfile.UNRAR_TOOL = r"C:\Program Files\WinRAR\UnRAR.exe"
RAW_DIR = Path(r"C:\Haadia AI Project\Raw Data")

rows = []
for p in sorted(RAW_DIR.glob("*.rar")):
    with rarfile.RarFile(p) as a:
        csvs = [i for i in a.infolist() if i.filename.lower().endswith(".csv")]
        rows.append((p.name, p.stat().st_size / 1e9, sum(i.file_size for i in csvs) / 1e9, len(csvs)))

tot_rar = sum(r[1] for r in rows)
tot_csv = sum(r[2] for r in rows)
print(f"{len(rows)} rars | compressed {tot_rar:.1f} GB | uncompressed CSV {tot_csv:.1f} GB "
      f"| ratio {tot_csv / tot_rar:.1f}x")
print("largest 5 (uncompressed GB):", [(r[0], round(r[2], 2)) for r in sorted(rows, key=lambda r: -r[2])[:5]])
print("rars without exactly 1 CSV:", [r[0] for r in rows if r[3] != 1])
print(f"estimated sequential extraction time at 2.3 min/GB: {tot_csv * 2.3 / 60:.1f} h")