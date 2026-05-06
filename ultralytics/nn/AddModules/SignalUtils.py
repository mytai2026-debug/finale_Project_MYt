import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def get_haar_wavelet_filters():
    """
    Returns the Haar wavelet filters for DWT (LL, LH, HL, HH).
    Shape: (4, 1, 2, 2)
    """
    # Haar scaling function (low-pass)
    h0 = 1/math.sqrt(2)
    h1 = -1/math.sqrt(2)
    
    # LL: Low-Low (Averaging)
    ll = torch.tensor([[h0 * h0, h0 * h0],
                       [h0 * h0, h0 * h0]])
    
    # LH: Low-High (Vertical details)
    lh = torch.tensor([[h0 * h1, h0 * h1],
                       [h0 * -h1, h0 * -h1]]) # h0(y) * h1(x)? Wait.
                       # Usually:
                       # LL = phi(x)phi(y)
                       # LH = phi(x)psi(y)  -> Low freq in x, High freq in y (Vertical edges)
                       # HL = psi(x)phi(y)  -> High freq in x, Low freq in y (Horizontal edges)
                       # HH = psi(x)psi(y)  -> High freq in x, High freq in y (Diagonal)
    
    # Let's align with PyTorch Wavelets conventions (e.g. pytorch_wavelets)
    # LL: [[1, 1], [1, 1]] / 2
    # LH: [[-1, -1], [1, 1]] / 2  (Vertical gradient)
    # HL: [[-1, 1], [-1, 1]] / 2  (Horizontal gradient)
    # HH: [[1, -1], [-1, 1]] / 2  (Diagonal)
    
    # For Haar:
    # LL = [1 1; 1 1] / 2
    # LH = [-1 -1; 1 1] / 2  (Vertical) -> High pass on Y (rows), Low pass on X (cols)?
    # HL = [-1 1; -1 1] / 2  (Horizontal) -> High pass on X, Low pass on Y
    # HH = [1 -1; -1 1] / 2  (Diagonal)
    
    ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
    hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
    hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])

    filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
    return filters.float()

class DWT_2D(nn.Module):
    """
    Fixed 2D Discrete Wavelet Transform using Haar Wavelet via Conv2d.
    Efficient implementation for multi-channel input.
    """
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        
        # Get base filters (4, 1, 2, 2)
        base_filters = get_haar_wavelet_filters()
        
        # We need to apply these 4 filters to each input channel independently.
        # Conv2d weight shape: (out_channels, in_channels/groups, kH, kW)
        # We set groups = in_channels.
        # Output channels = 4 * in_channels.
        # So weights should be (4 * in_channels, 1, 2, 2).
        # To achieve the interleaving of LL, LH, HL, HH for each channel, we need to be careful with ordering
        # or just reshape afterwards.
        # Let's stack them such that for channel i, we have filters [LL, LH, HL, HH].
        
        self.register_buffer('filters', base_filters.repeat(in_channels, 1, 1, 1))
        
    def forward(self, x):
        # x: [B, C, H, W]
        # Pad if needed
        h, w = x.shape[2], x.shape[3]
        if h % 2 != 0 or w % 2 != 0:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode='reflect')
            
        # Conv2d with stride 2
        # out: [B, 4*C, H/2, W/2]
        out = F.conv2d(x, self.filters, stride=2, groups=self.in_channels)
        
        # Reshape to separate subbands
        # Current shape: [B, 4*C, H/2, W/2] where channels are [C0_LL, C0_LH, C0_HL, C0_HH, C1_LL, ...]
        # We might want to separate them for easier processing later, e.g., to [B, C, 4, H/2, W/2]
        # But keeping them flattened is fine for standard CNN layers.
        
        return out

class IDWT_2D(nn.Module):
    """
    Inverse 2D Discrete Wavelet Transform using Haar Wavelet.
    """
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        
        # Synthesis filters for Haar are Transpose of Analysis filters (orthogonal)
        # But we need to account for the factor of 4 in reconstruction if not normalized properly.
        # The filters defined above are normalized (sum of squares = 1 for LL? No, 0.5^2 * 4 = 1. Yes.)
        # So DWT is unitary. IDWT uses same filters transposed.
        
        base_filters = get_haar_wavelet_filters()
        
        # For ConvTranspose2d:
        # Weight shape: (in_channels, out_channels/groups, kH, kW)
        # Here input is 4*C (the subbands), output is C (the image).
        # Groups = C.
        # So weight: (4*C, 1, 2, 2)
        # This matches the DWT weight shape exactly.
        
        self.register_buffer('filters', base_filters.repeat(in_channels, 1, 1, 1))

    def forward(self, x):
        # x: [B, 4*C, H/2, W/2]
        # out: [B, C, H, W]
        return F.conv_transpose2d(x, self.filters, stride=2, groups=self.in_channels)
