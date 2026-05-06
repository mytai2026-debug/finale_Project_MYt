import torch
import torch.nn as nn
import torch.nn.functional as F


class IllumNet(nn.Module):
    """
    最小光照感知模块：
    输入：RGB 浅层特征 (N, C, H, W)
    输出：
      - W_rgb: (N,1,1,1) 广播用权重
      - W_ir : (N,1,1,1) 广播用权重
      - probs: (N,2) 日/夜 概率（以后想加监督可以用）
    """
    def __init__(self, in_channels: int, hidden_dim: int = 32):
        super().__init__()
        # 简单卷积 + 全局池化
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),   # -> (N, hidden_dim, 1, 1)
        )
        # 全连接层，输出 2 类（day/night）
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2)   # [s_day, s_night]
        )
        # 控制权重偏移的可学习参数 α
        self.alpha = nn.Parameter(torch.tensor(0.2))

    def forward(self, x):
        """
        x: RGB 浅层特征, shape (N, C, H, W)
        返回:
          W_rgb, W_ir: (N,1,1,1)
          probs: (N,2)
        """
        n = x.shape[0]
        feat = self.conv(x).view(n, -1)        # (N, hidden_dim)
        logits = self.fc(feat)                 # (N, 2)
        probs = F.softmax(logits, dim=1)       # (N, 2)

        p_day = probs[:, 0:1]   # (N,1)
        p_night = probs[:, 1:1+1]

        # 映射到 [0,1] 附近，0.5 为中线
        # W_rgb = 0.5 + α * (p_day - p_night)
        w_rgb_raw = 0.5 + self.alpha * (p_day - p_night)
        w_rgb = w_rgb_raw.clamp(0.0, 1.0)      # 保证在 [0,1]
        w_ir = 1.0 - w_rgb

        # 变成 (N,1,1,1) 便于广播乘特征
        w_rgb_b = w_rgb.view(-1, 1, 1, 1)
        w_ir_b = w_ir.view(-1, 1, 1, 1)

        return w_rgb_b, w_ir_b, probs