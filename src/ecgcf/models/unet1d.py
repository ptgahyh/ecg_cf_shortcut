from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(c: int) -> int:
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return g
    return 1


class SinusoidalEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)


class ResBlock1D(nn.Module):
    def __init__(self, cin, cout, tdim, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(_groups(cin), cin)
        self.c1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(_groups(cout), cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attn1D(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads if ch % heads == 0 else 1
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.qkv = nn.Conv1d(ch, 3 * ch, 1)
        self.proj = nn.Conv1d(ch, ch, 1)

    def forward(self, x):
        B, C, L = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        sh = lambda z: z.reshape(B, self.heads, C // self.heads, L).transpose(2, 3)
        o = F.scaled_dot_product_attention(sh(q), sh(k), sh(v))
        o = o.transpose(2, 3).reshape(B, C, L)
        return x + self.proj(o)


class Block(nn.Module):
    def __init__(self, cin, cout, tdim, attn=False, dropout=0.0):
        super().__init__()
        self.res = ResBlock1D(cin, cout, tdim, dropout)
        self.attn = Attn1D(cout) if attn else None

    def forward(self, x, temb):
        x = self.res(x, temb)
        return x if self.attn is None else self.attn(x)


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet1D(nn.Module):
    """Epsilon-prediction 1D U-Net for ECG (B, C, L)."""

    def __init__(self, in_ch=12, base=64, mults=(1, 2, 4), n_res=2, attn_levels=(2,), dropout=0.0):
        super().__init__()
        tdim = base * 4
        self.in_ch = in_ch
        self.factor = 2 ** (len(mults) - 1)
        self.temb = nn.Sequential(SinusoidalEmb(base), nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv1d(in_ch, base, 3, padding=1)

        self.down = nn.ModuleList()
        skip_ch, ch = [base], base
        for lvl, m in enumerate(mults):
            out = base * m
            for _ in range(n_res):
                self.down.append(Block(ch, out, tdim, lvl in attn_levels, dropout))
                ch = out
                skip_ch.append(ch)
            if lvl < len(mults) - 1:
                self.down.append(Down(ch))
                skip_ch.append(ch)
        self.mid1 = Block(ch, ch, tdim, True, dropout)
        self.mid2 = Block(ch, ch, tdim, False, dropout)
        self.up = nn.ModuleList()
        for lvl in reversed(range(len(mults))):
            out = base * mults[lvl]
            for _ in range(n_res + 1):
                self.up.append(Block(ch + skip_ch.pop(), out, tdim, lvl in attn_levels, dropout))
                ch = out
            if lvl > 0:
                self.up.append(Up(ch))
        self.out = nn.Sequential(nn.GroupNorm(_groups(ch), ch), nn.SiLU(), nn.Conv1d(ch, in_ch, 3, padding=1))

    def forward(self, x, t):
        L = x.shape[-1]
        pad = (-L) % self.factor
        if pad:
            x = F.pad(x, (0, pad), mode="replicate")
        temb = self.temb(t)
        h = self.inp(x)
        hs = [h]
        for layer in self.down:
            h = layer(h, temb) if isinstance(layer, Block) else layer(h)
            hs.append(h)
        h = self.mid2(self.mid1(h, temb), temb)
        for layer in self.up:
            if isinstance(layer, Block):
                h = layer(torch.cat([h, hs.pop()], 1), temb)
            else:
                h = layer(h)
        h = self.out(h)
        return h[..., :L]
