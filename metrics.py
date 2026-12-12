"""PSNR and MATLAB-style SSIM (11x11 Gaussian, sigma 1.5, per channel, averaged).
These are the functions used to produce the numbers reported in the paper."""
import cv2
import numpy as np
import torch


def psnr(pred, target):
    """pred, target: tensors in [0, 1], shape (1, 3, H, W)."""
    mse = torch.mean((pred.clamp(0, 1) - target.clamp(0, 1)) ** 2)
    return (20 * torch.log10(1.0 / mse.sqrt())).item()


def _ssim_channel(a, b):
    c1, c2 = (0.01) ** 2, (0.03) ** 2
    k = cv2.getGaussianKernel(11, 1.5)
    w = np.outer(k, k.T)
    mu1 = cv2.filter2D(a, -1, w)[5:-5, 5:-5]
    mu2 = cv2.filter2D(b, -1, w)[5:-5, 5:-5]
    s1 = cv2.filter2D(a ** 2, -1, w)[5:-5, 5:-5] - mu1 ** 2
    s2 = cv2.filter2D(b ** 2, -1, w)[5:-5, 5:-5] - mu2 ** 2
    s12 = cv2.filter2D(a * b, -1, w)[5:-5, 5:-5] - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2))
    return m.mean()


def ssim_matlab(pred, target):
    a = target[0].detach().cpu().numpy().astype(np.float64).transpose(1, 2, 0)
    b = pred[0].detach().cpu().numpy().astype(np.float64).transpose(1, 2, 0)
    return float(np.mean([_ssim_channel(a[..., c], b[..., c]) for c in range(3)]))
