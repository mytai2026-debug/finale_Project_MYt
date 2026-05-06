import torch
import torch.nn as nn
import torch.nn.functional as F


class RadialBasisFilter(nn.Module):
    """
    保持原思路：在频域半谱网格上，用 K 个径向基 + 可学习门控，生成 (diff_mag, diff_phase)。
    来自你的 frbnet_utils.py 结构，只做极少量工程化清理。
    """
    def __init__(self, n_coeff: int, lamda: float = 0.1, n_ang_freq: int = 1):
        super().__init__()
        self.n_coeff = n_coeff
        self.n_ang_freq = n_ang_freq
        self.lamda = lamda

        self.coeff_mag = nn.Parameter(torch.zeros(n_coeff))
        self.coeff_phase = nn.Parameter(torch.zeros(n_coeff))
        self.raw_gate_mag = nn.Parameter(torch.ones(n_coeff))
        self.raw_gate_phase = nn.Parameter(torch.ones(n_coeff))

        mu = torch.linspace(0.0, 1.0, steps=n_coeff)
        self.register_buffer("mu", mu)
        self.log_bwh = nn.Parameter(torch.tensor(0.0))

    def forward(self, H: int, W: int, device, dtype):
        fy = torch.fft.fftfreq(H, dtype=dtype, device=device)[:, None]          # (H,1)
        fx = torch.fft.rfftfreq(W, dtype=dtype, device=device)[None, :]         # (1,W/2+1)
        r_hat = torch.sqrt(fx ** 2 + fy ** 2)
        r_hat = r_hat / (r_hat.max() + 1e-12)                                   # 0..1

        bwh = torch.exp(self.log_bwh) + 1e-6
        basis = torch.exp(-((r_hat.unsqueeze(0) - self.mu[:, None, None]) ** 2) / (2 * bwh ** 2))

        gate_mag = torch.sigmoid(self.raw_gate_mag)[:, None, None]
        gate_phase = torch.sigmoid(self.raw_gate_phase)[:, None, None]

        # 轻量角向调制（保留原思路）：
        theta = torch.atan2(fy, fx + 1e-8)
        angular_mod = 0.0
        for n in range(1, self.n_ang_freq + 1):
            angular_mod = angular_mod + torch.cos(n * theta) + torch.sin(n * theta)
        angular_mod = angular_mod / (2 * self.n_ang_freq)
        angular_mod = 1.0 + 0.1 * angular_mod

        basis = basis * angular_mod.unsqueeze(0)

        diff_mag = (gate_mag * self.coeff_mag[:, None, None] * basis).sum(0, keepdim=True)      # (1,H,W/2+1)
        diff_phase = (gate_phase * self.coeff_phase[:, None, None] * basis).sum(0, keepdim=True)
        return diff_mag, diff_phase


class LearnableFreFilter(nn.Module):
    """
    保持原思路：对 log(img) 的 RGB 通道做 rfft2 → 通道差分 → (D * Wg) 滤波 → irfft2 → 得到 3 通道频域增强特征。
    关键改动：
      - FFT 强制用 fp32（更稳）
      - sigma 初始化改成纯 torch（更干净）
    """
    def __init__(self, number_K: int = 10, lamda: float = 0.1, init_sigma_ratio: float = 0.2):
        super().__init__()
        self.init_sigma_ratio = init_sigma_ratio
        self.log_sigma = nn.Parameter(torch.tensor(0.0))
        self.rad_filter = RadialBasisFilter(number_K, lamda)

        self._sigma_init = False

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: (B,3,H,W)
        B, C, H, W = img.shape
        assert C == 3, "This enhancer expects 3-channel input (RGB or IR repeated to 3ch)."

        # ===== 关键：FFT 用 fp32，防 AMP 复数不稳 =====
        orig_dtype = img.dtype
        x = img.float()

        if (not self._sigma_init) or (not torch.isfinite(self.log_sigma).all()):
            sigma_px = self.init_sigma_ratio * float(min(H, W))
            with torch.no_grad():
                self.log_sigma.copy_(torch.log(torch.tensor(sigma_px, device=x.device, dtype=x.dtype)))
            self._sigma_init = True

        diff_mag, diff_phase = self.rad_filter(H, W, x.device, x.dtype)  # (1,H,W/2+1)
        D = diff_mag * torch.exp(1j * diff_phase)                         # complex

        # log(img)（保留原设计）
        xlog = torch.log(x.clamp(min=1e-6))
        r, g, b = xlog[:, 0:1], xlog[:, 1:2], xlog[:, 2:3]
        fft_r = torch.fft.rfft2(r, norm="ortho")
        fft_g = torch.fft.rfft2(g, norm="ortho")
        fft_b = torch.fft.rfft2(b, norm="ortho")

        diff_rg = fft_r - fft_g
        diff_gb = fft_g - fft_b
        diff_rb = fft_r - fft_b

        fy = torch.fft.fftfreq(H, dtype=x.dtype, device=x.device)[:, None]
        fx = torch.fft.rfftfreq(W, dtype=x.dtype, device=x.device)[None, :]
        r_grid = torch.sqrt(fx ** 2 + fy ** 2)

        sigma = torch.exp(self.log_sigma).clamp(min=1e-6)
        Wg = torch.exp(- (r_grid / sigma) ** 2)
        Wg = Wg.clone()
        Wg[0, 0] = 0.0  # 去 DC（保留原设计）

        def _filt(diff_fft: torch.Tensor) -> torch.Tensor:
            diff_fft = diff_fft.squeeze(1)  # (B,H,W/2+1)
            out = torch.fft.irfft2((D * Wg) * diff_fft, s=(H, W), norm="ortho")
            return out.unsqueeze(1)         # (B,1,H,W)

        fccr = torch.cat([_filt(diff_rg), _filt(diff_gb), _filt(diff_rb)], dim=1)  # (B,3,H,W)

        # cast 回原 dtype，保持与 YOLO 其余层一致
        return fccr.to(orig_dtype)


class YOLOFRBEnhancerv1(nn.Module):
    """
    YOLO 适配版 FRBNet（最小改动）：
      - 仍然是：fim(x)->feat_f; spatial(x); spectral(feat_f); concat; fuse
      - residual 输出： y = x + alpha(I) * tanh(delta)
      - alpha(I) 为“按光照自适应”的动态系数（每张图一个），并带 alpha_max 上限防止过增强
      - 最后一层 Conv 权重/偏置初始化为 0，让 delta 初始≈0（训练更稳）
    适合插在 backbone 之前（Multiin 后、第一层 Conv 前）。
    """
    def __init__(
        self,
        number_K: int = 10,
        lamda: float = 0.1,
        alpha_init: float = 0.0,
        clamp_delta: bool = True,
        # ===== 新增：动态 alpha 相关参数 =====
        alpha_max: float = 0.25,          # alpha 上限（建议 0.2~0.4）
        alpha_mlp_hidden: int = 16,       # 动态 alpha 的小 MLP 隐藏维度
        use_luma_bias: bool = True,       # 是否用亮度做“低光更强”的偏置
        luma_power: float = 1.0,          # 亮度偏置强度（>1 更偏向低光）
    ):
        super().__init__()
        self.fim = LearnableFreFilter(number_K=number_K, lamda=lamda)

        self.spatial_net = nn.Sequential(
            nn.Conv2d(3, 24, 3, 1, 1),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
        )
        self.spectral_net = nn.Sequential(
            nn.Conv2d(3, 24, 3, 1, 1),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
        )
        self.fuse_net = nn.Sequential(
            nn.Conv2d(48, 32, 3, 1, 1, groups=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(32, 3, 3, 1, 1),
        )

        self.clamp_delta = clamp_delta
        self.alpha_max = float(alpha_max)
        self.use_luma_bias = bool(use_luma_bias)
        self.luma_power = float(luma_power)

        # ===== 动态 alpha：全局偏置 + 每图像增量 =====
        # 用 logit 参数化，保证 alpha(I) ∈ (0, alpha_max)
        self.alpha = nn.Parameter(torch.tensor(self._inv_sigmoid(alpha_init / max(self.alpha_max, 1e-6))))

        self.alpha_mlp = nn.Sequential(
            nn.Linear(3, alpha_mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(alpha_mlp_hidden, 1),
        )
        # 让动态分支初始接近 0（更稳）
        nn.init.zeros_(self.alpha_mlp[-1].weight)
        nn.init.zeros_(self.alpha_mlp[-1].bias)

        # 让 delta 初始≈0（更像“先不动输入，后面再学增强”）
        nn.init.zeros_(self.fuse_net[-1].weight)
        if self.fuse_net[-1].bias is not None:
            nn.init.zeros_(self.fuse_net[-1].bias)

    @staticmethod
    def _inv_sigmoid(x: float) -> float:
        # 将 (0,1) 映射到 (-inf, +inf)
        # 兼容 alpha_init=0：给一个很小的值，避免 log(0)
        eps = 1e-6
        x = float(max(min(x, 1.0 - eps), eps))
        return float(torch.log(torch.tensor(x / (1.0 - x))).item())

    @staticmethod
    def _normalize_luma(x: torch.Tensor) -> torch.Tensor:
        """
        估计亮度并归一化到 [0,1]：
        - 若输入看起来像 0..255，则自动除以 255
        """
        # x: (B,3,H,W) float/half
        luma = x.mean(dim=(1, 2, 3), keepdim=True)  # (B,1,1,1)
        # 简单判断是否是 0..255 范围
        if torch.isfinite(luma).all() and (luma.detach().max() > 1.5):
            luma = luma / 255.0
        return luma.clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W)
        feat_f = self.fim(x)
        feat_spatial = self.spatial_net(x)
        feat_spectral = self.spectral_net(feat_f)
        feat_agg = torch.cat([feat_spatial, feat_spectral], dim=1)

        delta = self.fuse_net(feat_agg)
        if self.clamp_delta:
            delta = torch.tanh(delta)  # 防止“增强过猛”

        # ===== 关键：动态 alpha(I) =====
        # 1) 图像级全局统计 (GAP)
        gap = x.mean(dim=(2, 3))  # (B,3)

        # 2) 动态增量
        alpha_delta = self.alpha_mlp(gap)           # (B,1)
        alpha_logit = self.alpha + alpha_delta      # (B,1)  (self.alpha 广播)

        # 3) 压到 (0, alpha_max)
        alpha_img = self.alpha_max * torch.sigmoid(alpha_logit).view(-1, 1, 1, 1)

        # 4) 低光偏置：亮度越低，alpha 越大（可关掉）
        if self.use_luma_bias:
            luma = self._normalize_luma(x.float())
            low_light_factor = (1.0 - luma).clamp(0.0, 1.0)
            if self.luma_power != 1.0:
                low_light_factor = low_light_factor.pow(self.luma_power)
            alpha_img = alpha_img * low_light_factor

        # residual 输出：y = x + alpha(I) * delta
        return x + alpha_img.to(delta.dtype) * delta
