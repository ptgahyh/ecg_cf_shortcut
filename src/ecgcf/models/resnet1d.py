from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, k=7):
        super().__init__()
        p = k // 2
        self.c1 = nn.Conv1d(cin, cout, k, stride, p, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, p, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + (x if self.skip is None else self.skip(x)))


class ResNet1D(nn.Module):
    """Small multi-label ECG classifier. `embed()` returns the pooled feature for linear probes."""

    def __init__(self, in_ch=12, n_classes=5, base=32, blocks=(2, 2, 2, 2), dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, base, 15, 2, 7, bias=False), nn.BatchNorm1d(base), nn.ReLU()
        )
        layers, ch = [], base
        for i, n in enumerate(blocks):
            out = base * 2 ** i
            for j in range(n):
                layers.append(BasicBlock(ch, out, stride=2 if (j == 0 and i > 0) else 1))
                ch = out
        self.layers = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(ch, n_classes)
        self.feat_dim = ch

    def embed(self, x):
        h = self.layers(self.stem(x))
        return h.mean(-1)

    def forward(self, x):
        return self.fc(self.drop(self.embed(x)))
