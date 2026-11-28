"""Pack the files that go to the public GitHub repo into one zip (code + small per-classifier results).

Run from the repo root:  python scripts/dong_goi_github.py
Output: _github_export.zip in the repo root (a few MB). Data, model weights (.pt), saved examples (.npz),
figures of single audits (.png), local notes and backups are left out.
"""
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_github_export.zip"

CODE_FILES = ["run.py", "README.md", "requirements.txt", "pyproject.toml", ".gitignore",
              "0_CAI_DAT.bat", "1_CHUAN_BI_DU_LIEU.bat", "2_CHAY_E1_PTBXL.bat", "3_CHAY_E2_SWEEP.bat",
              "4_CHAY_E3_LSO.bat", "5_KIEM_TOAN_LAI.bat", "HUONG_DAN_KIEM_TOAN_LAI.md",
              "docs/METHOD.md", "docs/EXPERIMENTS.md"]
CODE_DIRS = ["src/ecgcf", "scripts", "configs", "tests", "windows"]
CODE_EXT = {".py", ".sh", ".yaml", ".yml", ".bat", ".md", ".txt", ".toml", ".cfg", ".json"}
RESULT_EXT = {".json", ".csv", ".md", ".txt", ".jsonl"}
SKIP_RUNS = {"_truoc_sua_parseval", "quick", "smoke"}
SKIP_PARTS = {"__pycache__", ".pytest_cache", "ecgcf.egg-info"}

n, size = 0, 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    def add(p: Path):
        global n, size
        z.write(p, p.relative_to(ROOT).as_posix())
        n += 1
        size += p.stat().st_size

    for f in CODE_FILES:
        p = ROOT / f
        if p.is_file():
            add(p)
        else:
            print("missing (skipped):", f)
    for d in CODE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and p.suffix in CODE_EXT and not SKIP_PARTS & set(p.parts):
                add(p)
    for p in sorted((ROOT / "runs").rglob("*")):
        rel = p.relative_to(ROOT / "runs").parts
        if not p.is_file() or rel[0] in SKIP_RUNS or p.name == "crash_log.txt":
            continue
        if p.suffix in RESULT_EXT and p.stat().st_size < 20_000_000:
            add(p)
print(f"[OK] {OUT}  ({n} files, {size / 1e6:.1f} MB before compression, zip {OUT.stat().st_size / 1e6:.1f} MB)")
