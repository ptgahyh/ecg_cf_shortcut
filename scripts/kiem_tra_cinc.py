"""Kiem tra nhanh CinC 2021 (chi CPU, vai phut). Chay tu thu muc ecg_cf_shortcut:

    python scripts/kiem_tra_cinc.py

In ra: so ban ghi va ti le AF theo benh vien; chenh RMS va cong suat 15-40 Hz giua hai benh vien;
so cap ban ghi co dang song giong het nhau (khac ten) va bao nhieu cap nam o hai fold khac nhau.
Ket qua cung duoc ghi vao runs/kiem_tra_cinc.txt de gui lai cho Claude.
"""
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgcf.data.io import load_dataset  # noqa: E402

d = load_dataset("data/processed/cinc_100.npz", mmap=True)
X, y, fold, src = d["X"], d["y"], d["fold"], d["source"]
names = d["record"] if "record" in d else np.array([str(i) for i in range(len(y))])
cn, sn = [str(c) for c in d["class_names"]], [str(s) for s in d["source_names"]]
fs = int(d["fs"])
af = cn.index("AF") if "AF" in cn else 0
out = []
p = lambda *a: (print(*a), out.append(" ".join(str(v) for v in a)))

p(f"Tong so ban ghi: {len(y)}; lop: {cn}; nguon: {sn}")
for k, s in enumerate(sn):
    m = src == k
    p(f"  {s}: {m.sum()} ban ghi, AF {100 * y[m, af].mean():.2f}%")

# RMS va cong suat 15-40 Hz, tinh theo khoi de khong ton RAM
rms, p1540 = np.zeros(len(y)), np.zeros(len(y))
f = np.fft.rfftfreq(X.shape[-1], 1.0 / fs)
w = np.full(len(f), 2.0); w[0] = 1.0
if X.shape[-1] % 2 == 0:
    w[-1] = 1.0
band = (f >= 15) & (f <= 40)
for i in range(0, len(y), 2000):
    x = np.asarray(X[i:i + 2000], dtype=np.float32)
    rms[i:i + 2000] = np.sqrt((x ** 2).mean(axis=(1, 2)))
    P = (np.abs(np.fft.rfft(x, axis=-1)) ** 2) * w
    p1540[i:i + 2000] = P[..., band].sum(-1).mean(-1) / x.shape[-1] ** 2
a, b = src == 0, src == 1
p(f"RMS trung binh (mV): {sn[0]} {rms[a].mean():.4f}, {sn[1]} {rms[b].mean():.4f}, "
  f"{sn[1]}/{sn[0]} = {rms[b].mean() / rms[a].mean():.3f}")
p(f"Cong suat 15-40 Hz trung binh: ti so {sn[1]}/{sn[0]} = {p1540[b].mean() / p1540[a].mean():.3f}; "
  f"ti so trung vi = {np.median(p1540[b]) / np.median(p1540[a]):.3f}")

# Cap dang song giong het (so sanh tung byte cua tin hieu float16)
groups = defaultdict(list)
for i in range(len(y)):
    groups[hashlib.md5(np.ascontiguousarray(X[i]).tobytes()).hexdigest()].append(i)
pairs = [(g[j], g[k]) for g in groups.values() if len(g) > 1 for j in range(len(g)) for k in range(j + 1, len(g))]
pairs = [(i, j) for i, j in pairs if np.array_equal(X[i], X[j])]
cross = [(i, j) for i, j in pairs if fold[i] != fold[j]]
same_lab = sum(np.array_equal(y[i], y[j]) for i, j in pairs)
tr_e2, te_e2 = set(range(1, 9)), {10}
tr_e3, te_e3 = set(range(1, 7)), {8, 9, 10}
leak = lambda tr, te: sum((fold[i] in tr and fold[j] in te) or (fold[j] in tr and fold[i] in te) for i, j in pairs)
p(f"Cap dang song giong het: {len(pairs)} (cung nhan: {same_lab}); khac fold: {len(cross)}")
for k, s in enumerate(sn):
    p(f"  trong {s}: {sum(src[i] == k and src[j] == k for i, j in pairs)}")
p(f"  train(1-8)/test(10) cua E2: {leak(tr_e2, te_e2)} cap; train(1-6)/test(8-10) cua E3b: {leak(tr_e3, te_e3)} cap")
p("  vi du: " + ", ".join(f"{names[i]}-{names[j]}" for i, j in pairs[:5]))

Path("runs").mkdir(exist_ok=True)
Path("runs/kiem_tra_cinc.txt").write_text("\n".join(out), encoding="utf-8")
print("\nDa ghi runs/kiem_tra_cinc.txt")
