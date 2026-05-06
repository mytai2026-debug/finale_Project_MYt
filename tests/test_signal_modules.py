
import torch
import torch.nn as nn
import sys
import os
import importlib.util


def _import_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ADD_MODULES_DIR = os.path.join(PROJECT_ROOT, 'ultralytics', 'nn', 'AddModules')

Wavelet_mod = _import_from_path('Wavelet_mod', os.path.join(ADD_MODULES_DIR, 'Wavelet.py'))
SpectralGate_mod = _import_from_path('SpectralGate_mod', os.path.join(ADD_MODULES_DIR, 'SpectralGate.py'))
PhaseFusion_mod = _import_from_path('PhaseFusion_mod', os.path.join(ADD_MODULES_DIR, 'PhaseFusion.py'))

WaveletDownsample = Wavelet_mod.WaveletDownsample
SpectralGate = SpectralGate_mod.SpectralGate
PhaseFusion = PhaseFusion_mod.PhaseFusion

def test_wavelet_downsample():
    print("Testing WaveletDownsample...")
    B, C, H, W = 2, 32, 64, 64
    x = torch.randn(B, C, H, W, requires_grad=True)
    
    # Target channels after downsample
    c2 = 64
    wd = WaveletDownsample(c1=C, c2=c2)
    
    out, high_freq = wd(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape (LL): {out.shape}")
    print(f"High Freq shape: {high_freq.shape}")
    
    # Check shapes
    assert out.shape == (B, c2, H//2, W//2), f"Expected {(B, c2, H//2, W//2)}, got {out.shape}"
    # High freq is concatenation of LH, HL, HH. Each has C channels. Total 3*C.
    assert high_freq.shape == (B, 3*C, H//2, W//2), f"Expected {(B, 3*C, H//2, W//2)}, got {high_freq.shape}"
    
    # Check gradients
    loss = out.sum() + high_freq.sum()
    loss.backward()
    assert x.grad is not None
    print("WaveletDownsample Test Passed!\n")

def test_spectral_gate():
    print("Testing SpectralGate...")
    B, C, H, W = 2, 32, 64, 64
    x = torch.randn(B, C, H, W, requires_grad=True)
    
    sg = SpectralGate(channels=C)
    out = sg(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    assert out.shape == x.shape
    
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    print("SpectralGate Test Passed!\n")

def test_phase_fusion():
    print("Testing PhaseFusion...")
    B, C, H, W = 2, 32, 64, 64
    rgb = torch.randn(B, C, H, W, requires_grad=True)
    ir = torch.randn(B, C, H, W, requires_grad=True)
    
    pf = PhaseFusion(channels=C)
    out = pf(rgb, ir)
    
    print(f"Input shape: {rgb.shape}")
    print(f"Output shape: {out.shape}")
    
    assert out.shape == rgb.shape
    
    loss = out.sum()
    loss.backward()
    assert rgb.grad is not None
    assert ir.grad is not None
    print("PhaseFusion Test Passed!\n")

if __name__ == "__main__":
    try:
        test_wavelet_downsample()
        test_spectral_gate()
        test_phase_fusion()
        print("ALL TESTS PASSED.")
    except Exception as e:
        print(f"TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
