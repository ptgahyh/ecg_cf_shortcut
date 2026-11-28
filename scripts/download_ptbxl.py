"""Download PTB-XL 1.0.3 (~1.8 GB) from PhysioNet. Run this ON YOUR OWN MACHINE / LAB SERVER.

    python scripts/download_ptbxl.py --out data/raw

Needs internet access to physionet.org (the dataset is open access, CC BY 4.0).
Option A (default): download the official zip (resumable) and extract.
Option B (--wfdb): use wfdb.dl_database, which fetches file by file.
"""
import argparse
import os
import sys
import urllib.request
import zipfile

ZIP_URL = ("https://physionet.org/static/published-projects/ptb-xl/"
           "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip")


def download_zip(out):
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "ptb-xl.zip")
    done = os.path.getsize(dst) if os.path.exists(dst) else 0
    req = urllib.request.Request(ZIP_URL, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req) as r, open(dst, "ab" if done else "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) + done
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            print(f"\r{done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print("\nextracting ...")
    with zipfile.ZipFile(dst) as z:
        z.extractall(out)
    print("done. Folder with ptbxl_database.csv:")
    for root, _, files in os.walk(out):
        if "ptbxl_database.csv" in files:
            print("  ", root)


def download_wfdb(out):
    import wfdb
    wfdb.dl_database("ptb-xl/1.0.3", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--wfdb", action="store_true")
    a = ap.parse_args()
    (download_wfdb if a.wfdb else download_zip)(a.out)
