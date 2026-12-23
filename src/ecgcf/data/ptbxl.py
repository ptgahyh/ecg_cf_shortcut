"""Build the cached PTB-XL dataset (https://physionet.org/content/ptb-xl/1.0.3/).

Labels = the 5 diagnostic superclasses (NORM, MI, STTC, CD, HYP) following the
official benchmark. Records without any diagnostic superclass are dropped.
Official split: strat_fold 1-8 train, 9 val, 10 test.

Real confounders recorded by PTB-XL itself (device, site, ...) are stored in
`source` so they can be probed / audited.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from .io import save_dataset

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def device_family(device):
    """'CS-12   E' -> 'CS-12', 'AT-6 C 5.5' -> 'AT-6', 'CS100    3' -> 'CS100'.

    The raw `device` column mixes firmware/version suffixes of the same recorder
    (11 raw values, some with < 100 records); LSO needs the 4 recorder families.
    """
    return device.fillna("unknown").astype(str).str.split().str[0].fillna("unknown")


def build_ptbxl(root, out, fs: int = 100, limit: int | None = None, source_col: str = "device_family"):
    import pandas as pd
    import wfdb

    root = Path(root)
    df = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    df["device_family"] = device_family(df["device"])
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    agg = pd.read_csv(root / "scp_statements.csv", index_col=0)
    agg = agg[agg["diagnostic"] == 1]

    def to_super(codes: dict):
        return sorted({agg.loc[k, "diagnostic_class"] for k in codes if k in agg.index})

    df["supers"] = df["scp_codes"].apply(to_super)
    df = df[df["supers"].apply(len) > 0]
    if limit:
        df = df.iloc[:limit]

    fname_col = "filename_lr" if fs == 100 else "filename_hr"
    n = len(df)
    sample = wfdb.rdsamp(str(root / df.iloc[0][fname_col]))[0]
    L, C = sample.shape
    X = np.zeros((n, C, L), dtype=np.float16)
    y = np.zeros((n, len(SUPERCLASSES)), dtype=np.uint8)
    for i, (_, row) in enumerate(df.iterrows()):
        sig, _ = wfdb.rdsamp(str(root / row[fname_col]))
        X[i] = np.nan_to_num(sig.T.astype(np.float32))
        for s in row["supers"]:
            y[i, SUPERCLASSES.index(s)] = 1
        if i % 2000 == 0:
            print(f"[ptbxl] {i}/{n}")

    codes, names = pd.factorize(df[source_col].fillna("unknown").astype(str))
    save_dataset(
        out,
        X=X,
        y=y,
        fold=df["strat_fold"].to_numpy().astype(np.int16),
        source=codes.astype(np.int16),
        # PTB-XL codes ages > 89 as 300 (anonymisation) -> cap at 90 so probes/regressions are not distorted
        age=df["age"].where(df["age"] < 300, 90).fillna(-1).to_numpy().astype(np.int16),
        sex=df["sex"].fillna(-1).to_numpy().astype(np.int8),
        patient_id=df["patient_id"].to_numpy().astype(np.int64),
        class_names=np.array(SUPERCLASSES),
        source_names=np.array(list(names)),
        fs=np.array(fs),
    )
    print(f"[ptbxl] saved {n} records -> {out}")
    return out
