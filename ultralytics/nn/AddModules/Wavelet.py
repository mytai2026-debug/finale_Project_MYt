import torch
import torch.nn as nn
import torch.nn.functional as F

class LiftingScheme2D(nn.Module):
    """
    Learnable Lifting Scheme for 2D Discrete Wavelet Transform (DWT).
    Decomposes input into LL, LH, HL, HH subbands using learnable Predict and Update steps.
    
    Ref: "Lifting Scheme", Sweldens 1996.
    Structure:
    1. Split (Lazy Wavelet): Even/Odd
    2. Predict (Dual Lifting): D = Odd - P(Even)
    3. Update (Primal Lifting): S = Even + U(D)
    
    We apply this separably: first rows (Horizontal), then columns (Vertical).
    """
    def __init__(self, in_channels, init_haar=True):
        super().__init__()
        self.in_channels = in_channels
        
        # We use grouped convolutions for channel-wise independence
        # Kernel size 3 allows looking at neighbors (e.g. Even[i-1], Even[i], Even[i+1])
        
        # Horizontal Predict & Update (operate on W dimension)
        self.P_hor = nn.Conv2d(in_channels, in_channels, kernel_size=(1, 3), padding=(0, 1), groups=in_channels, bias=False)
        self.U_hor = nn.Conv2d(in_channels, in_channels, kernel_size=(1, 3), padding=(0, 1), groups=in_channels, bias=False)
        
        # Vertical Predict & Update (operate on H dimension)
        self.P_ver = nn.Conv2d(in_channels, in_channels, kernel_size=(3, 1), padding=(1, 0), groups=in_channels, bias=False)
        self.U_ver = nn.Conv2d(in_channels, in_channels, kernel_size=(3, 1), padding=(1, 0), groups=in_channels, bias=False)
        
        if init_haar:
            self._init_weights_haar()

    def _init_weights_haar(self):
        """
        Initialize weights to approximate Haar Wavelet.
        Haar Lifting:
        d = odd - even  => P(even) = even (Identity).
        s = even + d/2  => U(d) = 0.5 * d.
        """
        # Initialize Horizontal Predictor (Identity approximation)
        # Kernel shape: (C, 1, 1, 3). Center is at index 1.
        nn.init.constant_(self.P_hor.weight, 0)
        self.P_hor.weight.data[:, :, :, 1] = 1.0
        
        # Initialize Horizontal Updater (0.5 scaling)
        nn.init.constant_(self.U_hor.weight, 0)
        self.U_hor.weight.data[:, :, :, 1] = 0.5
        
        # Initialize Vertical Predictor
        # Kernel shape: (C, 1, 3, 1). Center is at index 1.
        nn.init.constant_(self.P_ver.weight, 0)
        self.P_ver.weight.data[:, :, 1, :] = 1.0
        
        # Initialize Vertical Updater
        nn.init.constant_(self.U_ver.weight, 0)
        self.U_ver.weight.data[:, :, 1, :] = 0.5

    def forward_1d_lift(self, x, P, U, dim):
        """
        Apply 1D lifting along specified dimension.
        dim=2 (H, Vertical), dim=3 (W, Horizontal)
        """
        # Split
        if dim == 3: # Horizontal (Split Columns)
            even = x[:, :, :, ::2]
            odd  = x[:, :, :, 1::2]
        else: # Vertical (Split Rows)
            even = x[:, :, ::2, :]
            odd  = x[:, :, 1::2, :]
            
        # Predict
        # D = Odd - P(Even)
        pred = P(even)
        detail = odd - pred
        
        # Update
        # S = Even + U(D)
        update = U(detail)
        smooth = even + update
        
        return smooth, detail

    def forward(self, x):
        # x: [B, C, H, W]
        
        # Ensure even dimensions for simplicity
        H, W = x.shape[2], x.shape[3]
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
            
        # 1. Horizontal Lifting (along W)
        # s_h: Low freq X
        # d_h: High freq X
        s_h, d_h = self.forward_1d_lift(x, self.P_hor, self.U_hor, dim=3)
        
        # 2. Vertical Lifting (along H) applied to BOTH s_h and d_h
        
        # On s_h (Low X) -> get LL, LH
        ll, lh = self.forward_1d_lift(s_h, self.P_ver, self.U_ver, dim=2)
        
        # On d_h (High X) -> get HL, HH
        hl, hh = self.forward_1d_lift(d_h, self.P_ver, self.U_ver, dim=2)
        
        # Output: LL, LH, HL, HH
        # LL is the approximation (standard downsampling equivalent)
        # Others are details
        return ll, lh, hl, hh

class WaveletDownsample(nn.Module):
    """
    Drop-in replacement for Conv(stride=2) or Focus layer.
    Uses Learnable Lifting Scheme to downsample.
    
    Returns:
        out: The LL subband (downsampled feature map) processed by 1x1 conv to match target channels.
        high_freq: Concatenated [LH, HL, HH] high-frequency details for skip connections.
    """
    def __init__(self, c1, c2):
        super().__init__()
        self.lift = LiftingScheme2D(c1)
        
        # After lifting, we have 4 subbands each with c1 channels.
        # LL goes to next layer (c2 channels)
        # We process LL with a 1x1 conv to map c1 -> c2
        self.cv_ll = nn.Conv2d(c1, c2, 1, 1, bias=False)
        self.bn_ll = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
        
        # High freq processing (optional, mainly for skip connection compression)
        # LH, HL, HH -> 3*c1 channels
        # We return them as is, or maybe compress them?
        # For now return as is, let the fusion module handle them.
        
    def forward(self, x):
        ll, lh, hl, hh = self.lift(x)
        
        # Main path (LL)
        out = self.act(self.bn_ll(self.cv_ll(ll)))
        
        # High freq path
        high_freq = torch.cat([lh, hl, hh], dim=1)
        
        return out, high_freq


class WaveletDownsampleLL(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.m = WaveletDownsample(c1, c2)

    def forward(self, x):
        y, _ = self.m(x)
        return y


class WaveletHighFreq(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.lift = LiftingScheme2D(c1)
        self.cv = nn.Conv2d(3 * c1, c2, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
        # Keep high-frequency skip conservative at initialization.
        self.hf_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, x):
        _, lh, hl, hh = self.lift(x)
        high_freq = torch.cat([lh, hl, hh], dim=1)
        out = self.act(self.bn(self.cv(high_freq)))
        scale = torch.sigmoid(self.hf_scale)
        out = scale * out
        return torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
