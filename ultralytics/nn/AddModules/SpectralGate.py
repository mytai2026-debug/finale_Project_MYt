import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft

class SpectralGate(nn.Module):
    """
    Spectral Gating Unit (SGU) for Frequency Domain Filtering.
    Learns a global complex filter to enhance target frequencies and suppress clutter.
    """
    def __init__(self, channels, reduction=16, resolution=16):
        super().__init__()
        # Learnable frequency mask resolution
        # We use a fixed resolution mask and interpolate it to input size
        # This allows handling variable input sizes (common in YOLO)
        self.resolution = resolution
        hidden = max(channels // reduction, 1)
        # Residual scaling improves early-stage stability for FFT-enhanced branch.
        self.res_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        
        # Complex weights: Real and Imaginary parts
        # Initialized to pass-through (Real=1, Imag=0) plus small noise
        self.scale_real = nn.Parameter(torch.ones(1, channels, self.resolution, self.resolution, dtype=torch.float32))
        self.scale_imag = nn.Parameter(torch.zeros(1, channels, self.resolution, self.resolution, dtype=torch.float32))
        
        # Optional: Channel-wise attention in frequency domain (Global Spectral Attention)
        # Adapts the filter strength per channel based on global spectral statistics
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        x: [B, C, H, W] (Spatial domain)
        """
        B, C, H, W = x.shape
        dtype = x.dtype
        
        # 1. FFT (Real to Complex)
        # Output shape: [B, C, H, W//2 + 1]
        fft_x = torch.fft.rfft2(x.float(), norm='ortho')
        
        # 2. Prepare Learnable Mask
        # The rfft has height H and width W//2 + 1
        H_freq = fft_x.shape[2]
        W_freq = fft_x.shape[3]
        
        # Interpolate learnable masks to current frequency domain size
        # We align corners=False to treating pixels as areas
        mask_real = F.interpolate(self.scale_real, size=(H_freq, W_freq), mode='bilinear', align_corners=False)
        mask_imag = F.interpolate(self.scale_imag, size=(H_freq, W_freq), mode='bilinear', align_corners=False)
        
        # Combine to complex tensor
        weight = torch.complex(mask_real, mask_imag)
        
        # 3. Apply Channel Attention (Optional enhancement)
        # Compute magnitude of spectrum for attention
        mag = torch.abs(fft_x)
        # Average magnitude per channel -> [B, C, 1, 1]
        # Note: Pooling in freq domain implies "Average Energy"
        scale = self.channel_att(mag)
        
        # 4. Spectral Gating
        # Y_freq = X_freq * Weight * Scale
        out_fft = fft_x * weight * scale
        
        # 5. IFFT (Complex to Real)
        # Output shape: [B, C, H, W]
        x_out = torch.fft.irfft2(out_fft, s=(H, W), norm='ortho')
        x_out = torch.nan_to_num(x_out, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Residual Connection
        scale = torch.sigmoid(self.res_scale)
        return x + scale * x_out.to(dtype)
