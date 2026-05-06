import torch
import torch.nn as nn


# -------------------------
# 1) Frequency radial basis filter
# -------------------------
class RadialBasisFilter(nn.Module):
    """
    在频域半谱网格上，用 K 个径向基 + 可学习门控，生成 (diff_mag, diff_phase)。
    输出用于构造复数滤波器 D = diff_mag * exp(j*diff_phase)
    """
    def __init__(self, n_coeff: int, lamda: float = 0.1, n_ang_freq: int = 1):
        super().__init__()
        self.n_coeff = int(n_coeff)
        self.n_ang_freq = int(n_ang_freq)
        self.lamda = float(lamda)

        self.coeff_mag = nn.Parameter(torch.zeros(self.n_coeff))
        self.coeff_phase = nn.Parameter(torch.zeros(self.n_coeff))

        self.raw_gate_mag = nn.Parameter(torch.ones(self.n_coeff))
        self.raw_gate_phase = nn.Parameter(torch.ones(self.n_coeff))

        mu = torch.linspace(0.0, 1.0, steps=self.n_coeff)
        self.register_buffer("mu", mu)

        # bandwidth (positive)
        self.log_bwh = nn.Parameter(torch.tensor(0.0))

    def forward(self, H: int, W: int, device, dtype):
        # half spectrum grid (H, W/2+1)
        fy = torch.fft.fftfreq(H, dtype=dtype, device=device)[:, None]      # (H,1)
        fx = torch.fft.rfftfreq(W, dtype=dtype, device=device)[None, :]     # (1,W/2+1)
        r_hat = torch.sqrt(fx ** 2 + fy ** 2)
        r_hat = r_hat / (r_hat.max() + 1e-12)  # normalize to [0,1]

        bwh = torch.exp(self.log_bwh) + 1e-6
        basis = torch.exp(-((r_hat.unsqueeze(0) - self.mu[:, None, None]) ** 2) / (2 * bwh ** 2))

        # very light angular modulation (kept)
        theta = torch.atan2(fy, fx + 1e-8)
        angular_mod = 0.0
        for n in range(1, self.n_ang_freq + 1):
            angular_mod = angular_mod + torch.cos(n * theta) + torch.sin(n * theta)
        angular_mod = angular_mod / max(1, (2 * self.n_ang_freq))
        angular_mod = 1.0 + 0.1 * angular_mod
        basis = basis * angular_mod.unsqueeze(0)

        gate_mag = torch.sigmoid(self.raw_gate_mag)[:, None, None]
        gate_phase = torch.sigmoid(self.raw_gate_phase)[:, None, None]

        diff_mag = (gate_mag * self.coeff_mag[:, None, None] * basis).sum(0, keepdim=True)
        diff_phase = (gate_phase * self.coeff_phase[:, None, None] * basis).sum(0, keepdim=True)
        return diff_mag, diff_phase


# -------------------------
# 2) Learnable frequency filter branch (expects 3-channel)
# -------------------------
class LearnableFreFilter(nn.Module):
    """
    对 log(img) 做 rfft2，构造 RGB 通道差分，再用径向基复数滤波器 D 与高斯窗 Wg 滤波，irfft2 回到空间域。
    输出 3 通道 fccr: [diff_rg, diff_gb, diff_rb] 的空间响应。
    """
    def __init__(self, number_K: int = 10, lamda: float = 0.1, init_sigma_ratio: float = 0.2):
        super().__init__()
        self.init_sigma_ratio = float(init_sigma_ratio)

        self.log_sigma = nn.Parameter(torch.tensor(0.0))
        self.rad_filter = RadialBasisFilter(number_K, lamda)

        self._sigma_init = False

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: (B,3,H,W)
        B, C, H, W = img.shape
        assert C == 3, "YOLOFRBEnhancer expects 3-channel input (RGB)."

        # FFT用fp32更稳（尤其AMP/复数运算）
        orig_dtype = img.dtype
        x = img.float()

        if (not self._sigma_init) or (not torch.isfinite(self.log_sigma).all()):
            sigma_px = self.init_sigma_ratio * float(min(H, W))
            with torch.no_grad():
                self.log_sigma.copy_(torch.log(torch.tensor(sigma_px, device=x.device, dtype=x.dtype)))
            self._sigma_init = True

        diff_mag, diff_phase = self.rad_filter(H, W, x.device, x.dtype)  # (1,H,W/2+1)
        D = diff_mag * torch.exp(1j * diff_phase)                        # complex

        # log(img)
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
        Wg[0, 0] = 0.0  # remove DC

        def _filt(diff_fft: torch.Tensor) -> torch.Tensor:
            # diff_fft: (B,1,H,W/2+1) complex
            d = diff_fft.squeeze(1)  # (B,H,W/2+1)
            out = torch.fft.irfft2((D * Wg) * d, s=(H, W), norm="ortho")
            return out.unsqueeze(1)  # (B,1,H,W)

        fccr = torch.cat([_filt(diff_rg), _filt(diff_gb), _filt(diff_rb)], dim=1)  # (B,3,H,W)
        return fccr.to(orig_dtype)


# -------------------------
# 3) YOLO FRB enhancer with dynamic alpha + attention gating w
# -------------------------
class YOLOFRBEnhancerv2(nn.Module):
    """
    你要的版本：动态光照 alpha(I) + 注意力权重 w（空间门控）
    输出： y = x + alpha(I) * ( w * tanh(delta) )

    兼容你原 yaml:
      YOLOFRBEnhancer, [number_K, lamda, alpha_init]  # clamp_delta 默认 True
    """
    def __init__(
        self,
        number_K: int = 10,
        lamda: float = 0.1,
        alpha_init: float = 0.0,
        clamp_delta: bool = True,
        # --- dynamic alpha ---
        alpha_max: float = 0.25,          # alpha 上限（建议 0.2~0.4）
        alpha_mlp_hidden: int = 16,
        use_luma_bias: bool = True,       # 低光才增强（默认开）
        luma_power: float = 1.0,          # >1 更偏向低光
        # --- attention w ---
        use_attn: bool = True,            # 注意力门控（默认开）
        attn_hidden: int = 16,            # 注意力分支通道
    ):
        super().__init__()

        self.fim = LearnableFreFilter(number_K=number_K, lamda=lamda)

        # spatial branch
        self.spatial_net = nn.Sequential(
            nn.Conv2d(3, 24, 3, 1, 1),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
        )
        # spectral branch (on fim output)
        self.spectral_net = nn.Sequential(
            nn.Conv2d(3, 24, 3, 1, 1),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
        )

        # fuse -> delta
        self.fuse_net = nn.Sequential(
            nn.Conv2d(48, 32, 3, 1, 1, groups=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(32, 3, 3, 1, 1),
        )

        # attention map w (spatial), very light
        self.use_attn = bool(use_attn)
        if self.use_attn:
            self.attn_net = nn.Sequential(
                nn.Conv2d(48, attn_hidden, 3, 1, 1),
                nn.BatchNorm2d(attn_hidden),
                nn.LeakyReLU(inplace=True),
                nn.Conv2d(attn_hidden, 1, 1, 1, 0),
                nn.Sigmoid(),
            )
            # 让注意力初始更“接近全通过”（不干扰初期训练）
            nn.init.zeros_(self.attn_net[-2].weight)
            if self.attn_net[-2].bias is not None:
                nn.init.zeros_(self.attn_net[-2].bias)

        self.clamp_delta = bool(clamp_delta)

        # dynamic alpha
        self.alpha_max = float(alpha_max)
        self.alpha_mlp = nn.Sequential(
            nn.Linear(3, alpha_mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(alpha_mlp_hidden, 1),
        )
        nn.init.zeros_(self.alpha_mlp[-1].weight)
        nn.init.zeros_(self.alpha_mlp[-1].bias)

        self.use_luma_bias = bool(use_luma_bias)
        self.luma_power = float(luma_power)

        # global base alpha (logit), mapped to (0, alpha_max)
        self.alpha = nn.Parameter(torch.tensor(self._inv_sigmoid(alpha_init / max(self.alpha_max, 1e-6))))

        # make delta initially ~ 0 (stable)
        nn.init.zeros_(self.fuse_net[-1].weight)
        if self.fuse_net[-1].bias is not None:
            nn.init.zeros_(self.fuse_net[-1].bias)

    @staticmethod
    def _inv_sigmoid(x: float) -> float:
        eps = 1e-6
        x = float(max(min(x, 1.0 - eps), eps))
        return float(torch.log(torch.tensor(x / (1.0 - x))).item())

    @staticmethod
    def _normalize_luma(x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W)
        luma = x.mean(dim=(1, 2, 3), keepdim=True)  # (B,1,1,1)
        # heuristic: if looks like 0..255, normalize
        if torch.isfinite(luma).all() and (luma.detach().max() > 1.5):
            luma = luma / 255.0
        return luma.clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W)
        feat_f = self.fim(x)
        feat_spatial = self.spatial_net(x)
        feat_spectral = self.spectral_net(feat_f)
        feat_agg = torch.cat([feat_spatial, feat_spectral], dim=1)  # (B,48,H,W)

        delta = self.fuse_net(feat_agg)  # (B,3,H,W)
        if self.clamp_delta:
            delta = torch.tanh(delta)

        # attention mask w (B,1,H,W) -> broadcast to (B,3,H,W)
        if self.use_attn:
            w = self.attn_net(feat_agg)          # (B,1,H,W) in [0,1]
            delta = delta * w                    # broadcast multiply

        # dynamic alpha per-image
        gap = x.mean(dim=(2, 3))                # (B,3)
        alpha_delta = self.alpha_mlp(gap)       # (B,1)
        alpha_logit = self.alpha + alpha_delta  # broadcast (B,1)
        alpha_img = self.alpha_max * torch.sigmoid(alpha_logit).view(-1, 1, 1, 1)

        # low-light bias: only enhance when dark
        if self.use_luma_bias:
            luma = self._normalize_luma(x.float())
            low_light = (1.0 - luma).clamp(0.0, 1.0)
            if self.luma_power != 1.0:
                low_light = low_light.pow(self.luma_power)
            alpha_img = alpha_img * low_light

        return x + alpha_img.to(delta.dtype) * delta
