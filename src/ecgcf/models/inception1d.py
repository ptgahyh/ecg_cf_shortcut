"""Inception1D (InceptionTime-style), the second classifier architecture.

Follows the inception1d model of the PTB-XL benchmark (Strodthoff et al., IEEE JBHI 2021): bottleneck
1x1 convolution, parallel convolutions with long kernels (39, 19, 9) plus a max-pool branch, residual
shortcut every 3 modules, concat (average + max) pooling head. Chosen because its receptive field and
inductive bias differ from the small ResNet (long kernels, no striding), so a shortcut audit that
works for both is less likely to be an artefact of one architecture.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionModule(nn.Module):
    def __init__(self, cin, nf=32, kernels=(39, 19, 9), bottleneck=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin, bottleneck, 1, bias=False) if cin > 1 else nn.Identity()
        b = bottleneck if cin > 1 else cin
        self.convs = nn.ModuleList([nn.Conv1d(b, nf, k, padding=k // 2, bias=False) for k in kernels])
        self.pool_conv = nn.Conv1d(cin, nf, 1, bias=False)
        self.bn = nn.BatchNorm1d(nf * (len(kernels) + 1))

    def forward(self, x):
        h = self.bottleneck(x)
        out = [c(h) for c in self.convs] + [self.pool_conv(F.max_pool1d(x, 3, 1, 1))]
        return F.relu(self.bn(torch.cat(out, 1)))


class Inception1D(nn.Module):
    def __init__(self, in_ch=12, n_classes=5, nf=32, depth=6, dropout=0.2):
        super().__init__()
        width = nf * 4
        self.mods = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        ch, res_ch = in_ch, in_ch
        for d in range(depth):
            self.mods.append(InceptionModule(ch, nf))
            ch = width
            if d % 3 == 2:
                self.shortcuts.append(nn.Sequential(nn.Conv1d(res_ch, width, 1, bias=False), nn.BatchNorm1d(width)))
                res_ch = width
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * width, n_classes)
        self.feat_dim = 2 * width

    def embed(self, x):
        res = x
        for d, m in enumerate(self.mods):
            x = m(x)
            if d % 3 == 2:
                x = F.relu(x + self.shortcuts[d // 3](res))
                res = x
        return torch.cat([x.mean(-1), x.amax(-1)], 1)

    def forward(self, x):
        return self.fc(self.drop(self.embed(x)))
