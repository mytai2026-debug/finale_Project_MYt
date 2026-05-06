import torch
import torch.nn as nn

import torch.nn as nn

class FEM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(FEM, self).__init__()

        # 第一层：保持原来的 3x3 full conv（in -> out）
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.SiLU()

        # 第二层：改成 depthwise 3x3（out -> out，groups = out_channels）
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, groups=out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.SiLU()

        # 第三层：改成 1x1 pointwise conv（out -> out），只做通道混合
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=1,
                               stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.act3 = nn.SiLU()

    def forward(self, x):
        x1 = self.act1(self.bn1(self.conv1(x)))
        x2 = self.act2(self.bn2(self.conv2(x1)))
        x3 = self.act3(self.bn3(self.conv3(x2)))
        out = x1 + x2 + x3
        return out
