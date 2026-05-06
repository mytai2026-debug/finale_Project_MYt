# Ultralytics YOLO — 二阶级联小波卷积（独立于 wtconv.py，不改动一阶 WTConv / C3k2_WT）
"""Level-2 Haar: DWT on X, then DWT on LL; per-band depthwise conv + scaling; recursive IWT merge."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv, autopad
from .wtconv import haar_dwt_2d, haar_iwt_2d


class WTConvL2(nn.Module):
    """
    二阶（两级）级联 Haar 小波 + 各子带深度卷积 + 可学习通道缩放 + 递归 IWT。

    与 ``WTConv``（一阶）分离，避免影响既有配置与行为。
    重构：Z1 = IWT(Y_LL1 + Z2, Y_LH1, Y_HL1, Y_HH1)，其中 Z2 = IWT(Y_LL2, Y_LH2, Y_HL2, Y_HH2)。
    """

    def __init__(self, c1: int, c2: int, k: int = 3, act: bool = True):
        super().__init__()
        self.c2 = c2
        self.k = k
        p = autopad(k)
        self.proj_in = Conv(c1, c2, 1, 1) if c1 != c2 else nn.Identity()

        # Level 1 & Level 2: 各 4 个子带，深度卷积 groups=c2
        self.band_dw = nn.ModuleList()
        self.band_scale = nn.ParameterList()
        for _ in range(2):
            dws = nn.ModuleList(
                nn.Conv2d(c2, c2, k, 1, p, groups=c2, bias=False) for _ in range(4)
            )
            scales = nn.ParameterList(nn.Parameter(torch.ones(1, c2, 1, 1)) for _ in range(4))
            self.band_dw.append(dws)
            self.band_scale.append(scales)

        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act else nn.Identity()

    def _proc_band(self, lv: int, band_idx: int, t: torch.Tensor) -> torch.Tensor:
        return self.band_dw[lv][band_idx](t) * self.band_scale[lv][band_idx]

    def _decompose_two_level(self, x: torch.Tensor) -> Tuple[List[Tuple[torch.Tensor, ...]], List[Tuple[int, int]]]:
        bands: List[Tuple[torch.Tensor, ...]] = []
        ll_shapes: List[Tuple[int, int]] = []

        curr = x
        for _ in range(2):
            h_, w_ = curr.shape[2], curr.shape[3]
            ll_shapes.append((h_, w_))
            pad_h = h_ % 2
            pad_w = w_ % 2
            if pad_h or pad_w:
                curr = F.pad(curr, (0, pad_w, 0, pad_h), mode="reflect")
            ll, lh, hl, hh = haar_dwt_2d(curr)
            bands.append((ll, lh, hl, hh))
            curr = ll

        return bands, ll_shapes

    def _reconstruct_two_level(
        self,
        bands: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ll_shapes: List[Tuple[int, int]],
    ) -> torch.Tensor:
        z_up: torch.Tensor | None = None
        for lv in (1, 0):
            ll, lh, hl, hh = bands[lv]
            y_ll = self._proc_band(lv, 0, ll)
            y_lh = self._proc_band(lv, 1, lh)
            y_hl = self._proc_band(lv, 2, hl)
            y_hh = self._proc_band(lv, 3, hh)

            if z_up is None:
                z = haar_iwt_2d(y_ll, y_lh, y_hl, y_hh)
            else:
                h_need, w_need = y_ll.shape[2], y_ll.shape[3]
                if z_up.shape[2] != h_need or z_up.shape[3] != w_need:
                    z_up = z_up[:, :, :h_need, :w_need]
                z = haar_iwt_2d(y_ll + z_up, y_lh, y_hl, y_hh)

            h_in, w_in = ll_shapes[lv]
            if z.shape[2] > h_in or z.shape[3] > w_in:
                z = z[:, :, :h_in, :w_in]

            z_up = z

        return z_up  # type: ignore[return-value]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        bands, ll_shapes = self._decompose_two_level(x)
        y = self._reconstruct_two_level(bands, ll_shapes)

        if pad_h or pad_w:
            y = y[:, :, :h, :w]
        return self.act(self.bn(y))


class WTConvL2Bottleneck(nn.Module):
    """与 WTConvBottleneck 相同布局，第二段卷积换为 ``WTConvL2``。"""

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.wt = WTConvL2(c_, c2, k=k[1], act=True)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.wt(self.cv1(x))
        return x + y if self.add else y


class C3k2_WT_L2(nn.Module):
    """
    与 ``C3k2_WT`` 相同，仅将瓶颈内小波块换为二阶 ``WTConvL2``。
    YAML 用法与 ``C3k2_WT`` 一致，例如 ``[-1, 2, C3k2_WT_L2, [512, True]]``。
    """

    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5, g: int = 1, shortcut: bool = True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            WTConvL2Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=0.5) for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
