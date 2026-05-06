"""
FFTFusion: Frequency-domain fusion for RGB-IR multimodal features.

This implementation is a "stable" variant:
- uses normalize + sigmoid gating for adaptive fusion
- scales the residual from iFFT to reduce training instability
"""

import torch
from torch import nn
import torch.nn.functional as F


class FFTFusion(nn.Module):
    """Stable FFT fusion module for YOLO dual-modal feature fusion."""

    def __init__(self, channels, sigma=7, residual_scale=0.1):
        super().__init__()
        self.channels = channels
        self.sigma = sigma
        self.residual_scale = residual_scale

        # Frequency domain preprocessing (project to 1 channel for FFT)
        self.freq_preprocess = nn.Conv2d(channels, 1, 1)
        self.freq_preprocess_ir = nn.Conv2d(channels, 1, 1)

        # Amplitude/phase processing blocks
        self.amp_block = self._make_block(1)
        self.pha_block = self._make_block(1)
        self.amp_block_ir = self._make_block(1)
        self.pha_block_ir = self._make_block(1)

    def _make_block(self, ch=1):
        return nn.Sequential(
            nn.Conv2d(ch, ch, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch, 1),
        )

    def make_gaussian(self, H, W, device):
        y = torch.arange(H, dtype=torch.float32, device=device) - H // 2
        x = torch.arange(W // 2 + 1, dtype=torch.float32, device=device)
        dist_sq = y[:, None] ** 2 + x[None, :] ** 2
        g = torch.exp(-dist_sq / (2 * self.sigma**2))
        return g.unsqueeze(0).unsqueeze(0)

    def adaptive_fusion(self, feat1, feat2):
        feat1 = F.normalize(feat1, dim=1)
        feat2 = F.normalize(feat2, dim=1)
        return feat1 * torch.sigmoid(feat2)

    def forward(self, x, x_ir=None):
        # Keep compatibility with Ultralytics parse_model which may pass [x1, x2]
        if x_ir is None:
            if isinstance(x, (list, tuple)) and len(x) == 2:
                x, x_ir = x
            else:
                raise TypeError("FFTFusion expects (x_rgb, x_ir) or [x_rgb, x_ir]")

        B, C, H, W = x.shape
        if x.shape != x_ir.shape:
            x_ir = F.interpolate(x_ir, size=(H, W), mode="bilinear", align_corners=False)

        # FFT transform
        x_freq = torch.fft.rfft2(self.freq_preprocess(x), norm="backward")
        ir_freq = torch.fft.rfft2(self.freq_preprocess_ir(x_ir), norm="backward")

        # High-frequency filter on IR
        gaussian_filter = self.make_gaussian(H, W, x.device)
        ir_high = ir_freq * (1 - gaussian_filter)

        # Amplitude/phase
        x_amp, x_pha = torch.abs(x_freq), torch.angle(x_freq)
        ir_amp, ir_pha = torch.abs(ir_high), torch.angle(ir_high)

        # Process
        x_amp = self.amp_block(x_amp)
        x_pha = self.pha_block(x_pha)
        ir_amp = self.amp_block_ir(ir_amp)
        ir_pha = self.pha_block_ir(ir_pha)

        # Fuse
        fused_amp = self.adaptive_fusion(x_amp, ir_amp)
        fused_pha = self.adaptive_fusion(x_pha, ir_pha)

        # Reconstruct complex tensor
        real = fused_amp * torch.cos(fused_pha)
        imag = fused_amp * torch.sin(fused_pha)
        fused_freq = torch.complex(real, imag)

        # iFFT
        x_out = torch.fft.irfft2(fused_freq, s=(H, W), norm="backward")

        # Residual scaling
        return x + self.residual_scale * x_out
