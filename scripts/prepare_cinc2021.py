"""Second dataset: PhysioNet/CinC Challenge 2021 (Georgia + Chapman-Shaoxing) -> the project's npz format.

Two sites on two continents (Emory/Georgia, USA; Shaoxing People's Hospital, China), both 12-lead,
500 Hz, 10 s, WFDB (.hea + .mat). The site is the acquisition source (like the recorder family in PTB-XL).

    # 1) download (resumable, parallel; or use wget, see --help)
    python scripts/prepare_cinc2021.py download --out "D:/cinc2021"
    # 2) convert
    python scripts/prepare_cinc2021.py build --root "D:/cinc2021" --out data/processed/cinc_100.npz

Labels (SNOMED-CT, '#Dx:' line of the header), 5 classes, multi-hot:
  AF   atrial fibrillation 164889003                     (audit target, index 0)
  IAVB 1st degree AV block 270492004
  RBBB right bundle branch block 59118001 + complete 713427006
  LBBB left bundle branch block 164909002 + complete 733534002
  TAb  T-wave abnormal 164934002 + T-wave inversion 59931005
Records shorter than 10 s or not at 500 Hz are dropped (padding would itself be a site fingerprint).
Signals: physical units (mV), resampled 500 -> 100 Hz with a polyphase anti-aliasing filter, standard
lead order I, II, III, aVR, aVL, aVF, V1-V6. Folds 1-10: deterministic hash of the record name (one
record per patient in Chapman-Shaoxing; Georgia gives no patient id).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

SOURCES = {"georgia": "Georgia", "chapman_shaoxing": "Chapman-Shaoxing"}
BASE = "https://physionet.org/files/challenge-2021/1.0.3/training"
CLASSES = {"AF": {"164889003"}, "IAVB": {"270492004"}, "RBBB": {"59118001", "713427006"},
           "LBBB": {"164909002", "733534002"}, "TAb": {"164934002", "59931005"}}
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


# ------------------------------------------------------------------------------------- download
def _get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "ecgcf-downloader"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _fetch(url, dest: Path, tries=5):
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    for k in range(tries):
        try:
            data = _get(url)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "ok"
        except Exception as e:  # network hiccup: back off and retry
            if k == tries - 1:
                return f"fail {e}"
            time.sleep(2 * (k + 1))


def download(out: Path, sources, threads: int):
    for src in sources:
        listing = _get(f"{BASE}/{src}/").decode("utf-8", "replace")
        groups = sorted(set(re.findall(r'href="(g\d+)/"', listing)), key=lambda g: int(g[1:]))
        print(f"[download] {src}: {len(groups)} folders", flush=True)
        for g in groups:
            d = out / src / g
            d.mkdir(parents=True, exist_ok=True)
            files = sorted(set(re.findall(r'href="([A-Za-z0-9_]+\.(?:hea|mat))"', _get(f"{BASE}/{src}/{g}/").decode("utf-8", "replace"))))
            with cf.ThreadPoolExecutor(threads) as ex:
                res = list(ex.map(lambda f: _fetch(f"{BASE}/{src}/{g}/{f}", d / f), files))
            fails = [f for f, r in zip(files, res) if r.startswith("fail")]
            print(f"   {src}/{g}: {len(files)} files, {sum(r == 'ok' for r in res)} new, {len(fails)} failed", flush=True)
            if fails:
                print("   -> chạy lại lệnh để tải nốt các file lỗi (file đã có sẽ được bỏ qua)", flush=True)


# ---------------------------------------------------------------------------------------- build
def read_header(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    first = lines[0].split()
    n_sig, fs, n = int(first[1]), float(first[2]), int(first[3])
    gains, base, leads = [], [], []
    for ln in lines[1:1 + n_sig]:
        p = ln.split()
        m = re.match(r"([-\d.eE+]+)(?:\(([-\d]+)\))?", p[2])
        gains.append(float(m.group(1)) or 1000.0)
        base.append(float(m.group(2)) if m.group(2) is not None else float(p[4]))
        leads.append(p[-1].upper())
    meta = {"fs": fs, "n": n, "gain": np.array(gains), "baseline": np.array(base), "leads": leads, "dx": set(), "age": -1, "sex": -1}
    for ln in lines:
        if not ln.startswith("#") or ":" not in ln:
            continue
        key, val = ln.lstrip("#").split(":", 1)   # real files write '# Dx: ...' (space after '#')
        key, val = key.strip().lower(), val.strip()
        if key == "dx":
            meta["dx"] = {c.strip() for c in val.split(",") if c.strip()}
        elif key == "age":
            try:
                meta["age"] = int(float(val))
            except ValueError:  # 'NaN' or empty
                pass
        elif key == "sex":
            v = val.lower()
            meta["sex"] = 0 if v.startswith("m") else (1 if v.startswith("f") else -1)
    return meta


def load_record(hea: Path):
    from scipy.io import loadmat
    from scipy.signal import resample_poly
    h = read_header(hea)
    if h["fs"] != 500 or h["n"] < 5000 or len(h["leads"]) != 12:
        return None, h
    order = [h["leads"].index(l) for l in LEADS]
    raw = loadmat(hea.with_suffix(".mat"))["val"].astype(np.float32)
    mv = (raw - h["baseline"][:, None]) / h["gain"][:, None]
    x = resample_poly(mv[order, :5000], 1, 5, axis=-1)[:, :1000]
    return x.astype(np.float32), h


def fold_of(name: str) -> int:
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 10 + 1


def build(root: Path, out: Path, limit: int | None = None):
    X, Y, F, S, A, SX, names = [], [], [], [], [], [], []
    dropped = {}
    for k, src in enumerate(SOURCES):
        heas = sorted((root / src).rglob("*.hea"))[:limit]
        print(f"[build] {src}: {len(heas)} headers", flush=True)
        for i, hea in enumerate(heas):
            if not hea.with_suffix(".mat").exists():
                dropped["missing .mat"] = dropped.get("missing .mat", 0) + 1
                continue
            x, h = load_record(hea)
            if x is None:
                why = "not 500 Hz" if h["fs"] != 500 else ("shorter than 10 s" if h["n"] < 5000 else "not 12 leads")
                dropped[why] = dropped.get(why, 0) + 1
                continue
            X.append(x.astype(np.float16)); names.append(hea.stem)
            Y.append([int(bool(h["dx"] & codes)) for codes in CLASSES.values()])
            F.append(fold_of(hea.stem)); S.append(k); A.append(h["age"]); SX.append(h["sex"])
            if (i + 1) % 2000 == 0:
                print(f"   {i + 1}/{len(heas)}", flush=True)
    X = np.stack(X); Y = np.array(Y, np.uint8)
    prev = Y.mean(0)
    if (prev == 0).any() or Y.sum() == 0:
        raise SystemExit(f"[build] STOP: label prevalence {dict(zip(CLASSES, prev.round(4)))} - some class has no positive "
                         "record, the '#Dx' lines were probably not parsed. Nothing was saved.")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=Y, fold=np.array(F, np.int16), source=np.array(S, np.int16),
                        age=np.array(A, np.int16), sex=np.array(SX, np.int8), patient_id=np.arange(len(X)),
                        record=np.array(names), class_names=np.array(list(CLASSES)),
                        source_names=np.array(list(SOURCES.values())), fs=np.int64(100))
    print(f"[build] saved {out}: {X.shape}, dropped {dropped}")
    for k, name in enumerate(SOURCES.values()):
        m = np.array(S) == k
        print(f"   {name:18s} n={m.sum():6d}  " + "  ".join(f"{c} {Y[m, j].mean():.3f}" for j, c in enumerate(CLASSES)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="parallel, resumable download from PhysioNet (~2.5 GB)")
    d.add_argument("--out", required=True)
    d.add_argument("--threads", type=int, default=16)
    d.add_argument("--sources", nargs="+", default=list(SOURCES))
    b = sub.add_parser("build", help="convert the WFDB files to data/processed/cinc_100.npz")
    b.add_argument("--root", required=True)
    b.add_argument("--out", default="data/processed/cinc_100.npz")
    b.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "download":
        download(Path(a.out), a.sources, a.threads)
    else:
        build(Path(a.root), Path(a.out), a.limit)


if __name__ == "__main__":
    sys.exit(main())
