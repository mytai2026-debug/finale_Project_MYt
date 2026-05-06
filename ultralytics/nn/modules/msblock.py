# Ultralytics YOLO — MS-YOLOv11 Mix Structure Block (MSB): MSPLCK + EPA
# 设计依据见项目说明：MSPLCK 方案 A（三路全 C Depthwise 后 Concat 为 3C，MLP 压回 C）；
# EPA(MSPLCK(x)) 串联，MSPLCK 与 EPA 各自带残差。

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import autopad


class MSPLCK(nn.Module):
    """多尺度平行大卷积核模块（论文 MSPLCK）。

    y = x + PWConv_2(GELU(PWConv_1(Concat(DW_dil_k3, DW_dil_k5, DW_dil_k7(BN→1×1→5×5(x))))))
    其中三路为 dilation=3 的深度可分离空洞卷积中的 **Depthwise** 部分（Pointwise 由后续 MLP 承担）。
    """

    def __init__(self, c: int, dilation: int = 3) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(c)
        self.pw_in = nn.Conv2d(c, c, 1, bias=False)
        self.conv5 = nn.Conv2d(c, c, 5, padding=2, bias=False)
        p3 = autopad(3, None, dilation)
        p5 = autopad(5, None, dilation)
        p7 = autopad(7, None, dilation)
        self.dw3 = nn.Conv2d(c, c, 3, padding=p3, groups=c, dilation=dilation, bias=False)
        self.dw5 = nn.Conv2d(c, c, 5, padding=p5, groups=c, dilation=dilation, bias=False)
        self.dw7 = nn.Conv2d(c, c, 7, padding=p7, groups=c, dilation=dilation, bias=False)
        hidden = max(c, (3 * c) // 2)
        self.mlp_pw1 = nn.Conv2d(3 * c, hidden, 1, bias=False)
        self.act = nn.GELU()
        self.mlp_pw2 = nn.Conv2d(hidden, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.bn(x)
        x = self.pw_in(x)
        x = self.conv5(x)
        b1 = self.dw3(x)
        b2 = self.dw5(x)
        b3 = self.dw7(x)
        x3 = torch.cat((b1, b2, b3), dim=1)
        out = self.mlp_pw1(x3)
        out = self.act(out)
        out = self.mlp_pw2(out)
        return identity + out


class EPA(nn.Module):
    """增强型平行注意力模块（论文 EPA）。

    三路：像素注意力 Fs（PFs 3×3 + PAs Sigmoid）、通道 Fc（GAP+MLP+Sigmoid）、简单像素 Fp（1×1+GELU）。
    y = x + PWConv_2(GELU(PWConv_1(Concat(Fs, Fc, Fp))))
    """

    def __init__(self, c: int, reduction: int = 16) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(c)
        self.branch_s_pf = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.branch_s_pa = nn.Conv2d(c, c, 3, padding=1, bias=False)
        rd = max(1, c // reduction)
        self.fc_c1 = nn.Conv2d(c, rd, 1, bias=False)
        self.fc_c2 = nn.Conv2d(rd, c, 1, bias=False)
        self.branch_p = nn.Conv2d(c, c, 1, bias=False)
        self.act_p = nn.GELU()
        hidden = max(c, (3 * c) // 2)
        self.out_pw1 = nn.Conv2d(3 * c, hidden, 1, bias=False)
        self.act_out = nn.GELU()
        self.out_pw2 = nn.Conv2d(hidden, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.bn(x)
        fs = self.branch_s_pf(x)
        pa = torch.sigmoid(self.branch_s_pa(x))
        Fs = fs * pa
        gap = F.adaptive_avg_pool2d(x, 1)
        wc = torch.sigmoid(self.fc_c2(F.relu(self.fc_c1(gap))))
        Fc = x * wc
        Fp = self.act_p(self.branch_p(x))
        feat = torch.cat((Fs, Fc, Fp), dim=1)
        out = self.out_pw1(feat)
        out = self.act_out(out)
        out = self.out_pw2(out)
        return identity + out


class MixStructureBlockUnit(nn.Module):
    """单个 MSB 单元：EPA(MSPLCK(x))，各自子模块内已含残差。"""

    def __init__(self, c: int, dilation: int = 3) -> None:
        super().__init__()
        self.msplck = MSPLCK(c, dilation=dilation)
        self.epa = EPA(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.epa(self.msplck(x))


class MixStructureBlock(nn.Module):
    """Neck 用 Mix Structure Block：可选 c1!=c2 时 1×1 对齐；n 为串联单元数（与 YAML 中 repeats 一致）。"""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, dilation: int = 3) -> None:
        super().__init__()
        self.proj = nn.Conv2d(c1, c2, 1, bias=False) if c1 != c2 else nn.Identity()
        self.bn_proj = nn.BatchNorm2d(c2) if c1 != c2 else None
        self.blocks = nn.Sequential(*(MixStructureBlockUnit(c2, dilation=dilation) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        if self.bn_proj is not None:
            x = self.bn_proj(x)
        return self.blocks(x)
