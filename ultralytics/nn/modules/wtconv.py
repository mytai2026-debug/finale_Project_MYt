# Ultralytics YOLO — WTConv / C3k2_WT (2D Haar wavelet + depthwise conv + learnable scaling)
"""Haar DWT/IWT via tensor ops; depthwise conv per subband; channel-wise scaling; inverse reconstruction."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv, autopad


def haar_dwt_2d(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    One-level 2D Haar decomposition.
    x: [B, C, H, W], H,W even after optional padding.
    Returns LL, LH, HL, HH each [B, C, H/2, W/2].
    """
    a = x[:, :, 0::2, 0::2]
    b_ = x[:, :, 0::2, 1::2]
    c_ = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]
    ll = (a + b_ + c_ + d) * 0.5
    lh = (a + b_ - c_ - d) * 0.5
    hl = (a - b_ + c_ - d) * 0.5
    hh = (a - b_ - c_ + d) * 0.5
    return ll, lh, hl, hh


def haar_iwt_2d(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """
    Inverse of haar_dwt_2d. Reconstructs [B, C, H, W] from four [B, C, H/2, W/2] bands.
    """
    a = (ll + lh + hl + hh) * 0.5
    b_ = (ll + lh - hl - hh) * 0.5
    c_ = (ll - lh + hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5
    b, c, h2, w2 = a.shape
    out = a.new_zeros(b, c, h2 * 2, w2 * 2)
    out[:, :, 0::2, 0::2] = a
    out[:, :, 0::2, 1::2] = b_
    out[:, :, 1::2, 0::2] = c_
    out[:, :, 1::2, 1::2] = d
    return out


class WTConv(nn.Module):
    """
    Wavelet-domain depthwise conv: Haar DWT -> per-band depthwise kxk -> learnable channel scaling -> IWT.

    Expands effective receptive field in the wavelet domain without large parameter growth.
    """

    def __init__(self, c1: int, c2: int, k: int = 3, act: bool = True):
        super().__init__()
        self.c2 = c2
        self.k = k
        p = autopad(k)
        self.proj_in = Conv(c1, c2, 1, 1) if c1 != c2 else nn.Identity()

        self.dw_ll = nn.Conv2d(c2, c2, k, 1, p, groups=c2, bias=False)
        self.dw_lh = nn.Conv2d(c2, c2, k, 1, p, groups=c2, bias=False)
        self.dw_hl = nn.Conv2d(c2, c2, k, 1, p, groups=c2, bias=False)
        self.dw_hh = nn.Conv2d(c2, c2, k, 1, p, groups=c2, bias=False)

        # Learnable channel-wise scaling per frequency band (after DW conv)
        self.scale_ll = nn.Parameter(torch.ones(1, c2, 1, 1))
        self.scale_lh = nn.Parameter(torch.ones(1, c2, 1, 1))
        self.scale_hl = nn.Parameter(torch.ones(1, c2, 1, 1))
        self.scale_hh = nn.Parameter(torch.ones(1, c2, 1, 1))

        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        h2, w2 = x.shape[2], x.shape[3]

        ll, lh, hl, hh = haar_dwt_2d(x)
        ll = self.dw_ll(ll) * self.scale_ll
        lh = self.dw_lh(lh) * self.scale_lh
        hl = self.dw_hl(hl) * self.scale_hl
        hh = self.dw_hh(hh) * self.scale_hh

        y = haar_iwt_2d(ll, lh, hl, hh)
        # crop if we padded for odd sizes
        if pad_h or pad_w:
            y = y[:, :, :h, :w]
        return self.act(self.bn(y))


class WTConvBottleneck(nn.Module):
    """Same layout as Bottleneck but replaces the second Conv with WTConv."""

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.wt = WTConv(c_, c2, k=k[1], act=True)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.wt(self.cv1(x))
        return x + y if self.add else y


class C3k2_WT(nn.Module):
    """
    CSP bottleneck (C2f-style) with WTConvBottleneck instead of standard Bottleneck.
    Drop-in replacement for C3k2 in YAML: same args [c2, n, c3k, e] — c3k is ignored.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5, g: int = 1, shortcut: bool = True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            WTConvBottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=0.5) for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
