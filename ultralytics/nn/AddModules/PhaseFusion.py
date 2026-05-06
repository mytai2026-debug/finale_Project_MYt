import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft

class PhaseFusion(nn.Module):
    """
    Phase-Consistent Fusion Module.
    Utilizes Phase Correlation in the frequency domain to assess alignment confidence
    and guide the fusion of multi-modal features (e.g., RGB and IR).
    """
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.channels = channels
        hidden = max(channels // reduction, 1)
        self.eps = 1e-8
        # Start conservatively: let the module learn how much fused signal to inject.
        self.out_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        
        # Spatial Mixing
        # Concatenate 2*C features -> Conv -> C features
        self.mix_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
        
        # Phase alignment confidence estimator
        # Takes the spatialized phase correlation map and predicts an attention mask
        # We process the complex output of phase correlation to generate a real-valued mask
        self.phase_att = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
            nn.Conv2d(hidden, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x_rgb, x_ir=None):
        if x_ir is None:
            if isinstance(x_rgb, (list, tuple)) and len(x_rgb) == 2:
                x_rgb, x_ir = x_rgb
            else:
                raise TypeError("PhaseFusion expects (x_rgb, x_ir) or ([x_rgb, x_ir])")

        # x_rgb, x_ir: [B, C, H, W]
        B, C, H, W = x_rgb.shape
        dtype = x_rgb.dtype
        
        # Ensure sizes match
        if x_rgb.shape != x_ir.shape:
             # Just in case, interpolate IR to match RGB
             x_ir = F.interpolate(x_ir, size=x_rgb.shape[2:], mode='bilinear', align_corners=False)

        B, C, H, W = x_rgb.shape
        
        # 1. Frequency Domain Analysis
        # FFT (Real -> Complex)
        fft_rgb = torch.fft.rfft2(x_rgb.float(), norm='ortho')
        fft_ir  = torch.fft.rfft2(x_ir.float(), norm='ortho')
        
        # 2. Phase Correlation (Cross-Power Spectrum)
        # R = (F_rgb * conj(F_ir)) / (|F_rgb * conj(F_ir)| + eps)
        # This extracts pure structural correlation.
        conj_ir = torch.conj(fft_ir)
        cross_power = fft_rgb * conj_ir
        
        # Avoid division by zero
        R = cross_power / (torch.abs(cross_power) + self.eps)
        
        # 3. Spatial Alignment Map via IFFT
        # This map highlights where phase structures align locally.
        # High value = strong correlation.
        spatial_corr = torch.fft.irfft2(R, s=(H, W), norm='ortho')
        spatial_corr = torch.nan_to_num(spatial_corr, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 4. Generate Alignment Confidence Mask
        # We treat the correlation map as a feature describing "local consensus".
        confidence = self.phase_att(spatial_corr) # [B, 1, H, W]
        confidence = torch.nan_to_num(confidence, nan=0.5, posinf=1.0, neginf=0.0)
        
        # 5. Weighted Fusion
        # Mix raw features first
        cat_feats = torch.cat([x_rgb, x_ir], dim=1)
        mixed = self.mix_conv(cat_feats)
        
        # Confidence-guided convex fusion keeps the output numerically stable.
        aligned = (1.0 - confidence) * x_rgb + confidence * x_ir
        fused = 0.5 * (aligned + mixed)
        scale = torch.sigmoid(self.out_scale)
        out = (1.0 - scale) * x_rgb + scale * fused
        return out.to(dtype)
