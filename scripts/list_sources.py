"""List acquisition sources in a cached dataset: size and label prevalence per source.

Large differences in prevalence between sources = label<->source confounding, i.e. an
opportunity for shortcut learning. Use it to choose `data.holdout_source` for leave-source-out runs.

    python scripts/list_sources.py data/processed/ptbxl_100.npz
"""
import sys

import numpy as np

D = np.load(sys.argv[1], allow_pickle=False)
y, src, names, cls = D["y"], D["source"], D["source_names"], D["class_names"]
print(f"{'id':>3} {'n':>6}  {'source':<24}" + "".join(f"{str(c):>7}" for c in cls))
for k in np.unique(src):
    m = src == k
    print(f"{k:>3} {m.sum():>6}  {str(names[k])[:24]:<24}" + "".join(f"{y[m][:, j].mean():7.2f}" for j in range(y.shape[1])))
