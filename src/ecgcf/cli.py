from __future__ import annotations

import argparse

from . import pipeline
from .data.ptbxl import build_ptbxl
from .data.synthetic import make_synthetic_dataset
from .utils import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ecgcf")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("synth", help="make a tiny synthetic dataset (dry run)")
    p.add_argument("--out", default="data/processed/synthetic.npz")
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--leads", type=int, default=2)
    p.add_argument("--length", type=int, default=500)
    p.add_argument("--effect", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=0.02)

    p = sub.add_parser("prepare-ptbxl", help="build cached PTB-XL npz")
    p.add_argument("--root", required=True, help="folder containing ptbxl_database.csv")
    p.add_argument("--out", default="data/processed/ptbxl_100.npz")
    p.add_argument("--fs", type=int, default=100)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--source-col", default="device_family", help="device_family (4 recorder families, default) | device | site")

    for name in ("train-clf", "train-diff", "audit", "all", "sweep", "confound"):
        q = sub.add_parser(name)
        q.add_argument("--config", required=True)
        q.add_argument("--set", nargs="*", default=[], help="overrides, e.g. classifier.epochs=3")

    a = ap.parse_args(argv)
    if a.cmd == "synth":
        make_synthetic_dataset(a.out, a.n, a.leads, a.length, effect=a.effect, noise=a.noise)
    elif a.cmd == "prepare-ptbxl":
        build_ptbxl(a.root, a.out, a.fs, a.limit, a.source_col)
    else:
        cfg = load_config(a.config, a.set)
        if a.cmd == "sweep":
            pipeline.run_sweep(cfg)
        if a.cmd == "confound":
            pipeline.run_confound_sweep(cfg)
        if a.cmd in ("train-clf", "all"):
            pipeline.train_classifier(cfg)
        if a.cmd in ("train-diff", "all"):
            pipeline.train_diffusion(cfg)
        if a.cmd in ("audit", "all"):
            pipeline.run_audit(cfg)


if __name__ == "__main__":
    main()
