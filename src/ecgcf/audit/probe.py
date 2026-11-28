from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


@torch.no_grad()
def embeddings(clf, X: np.ndarray, norm, device, batch=256) -> np.ndarray:
    clf.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch].astype(np.float32)).to(device) / norm.scale
        out.append(clf.embed(xb).cpu().numpy())
    return np.concatenate(out)


def linear_probe(Z_tr, t_tr, Z_te, t_te, max_iter=200) -> float:
    """Balanced accuracy of a linear probe decoding a nuisance variable (source / sex / age bin)."""
    if len(np.unique(t_tr)) < 2:
        return float("nan")
    mu, sd = Z_tr.mean(0), Z_tr.std(0) + 1e-6
    clf = LogisticRegression(max_iter=max_iter)
    clf.fit((Z_tr - mu) / sd, t_tr)
    return float(balanced_accuracy_score(t_te, clf.predict((Z_te - mu) / sd)))
