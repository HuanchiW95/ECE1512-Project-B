"""Image-quality metrics implemented from scratch (no skimage / torchmetrics / piq).

Single source of truth for both notebooks. Tensors are RGB, shape [B, 3, H, W],
values in [0, data_range]. Every function returns one value per image, shape [B].
tests/test_iqa.py checks these against torchmetrics (reference only, never imported here).
"""
import torch
import torch.nn.functional as F


def _check(pred, target):
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError(f"Expected matching [B,C,H,W] tensors, got {tuple(pred.shape)} and {tuple(target.shape)}")
    return pred.float(), target.float()


def psnr_per_image(pred, target, data_range=1.0, mse_floor=1e-10):
    """PSNR in dB, one value per image.

    PSNR = 10 * log10(data_range^2 / MSE), with MSE averaged over channels and pixels of
    each image independently (so the log is taken per image, then averaged by the caller).
    `mse_floor` caps identical images: 1e-10 -> 100 dB (restoration notebook check),
    1e-12 -> 120 dB (compression notebook check).
    """
    pred, target = _check(pred, target)
    mse = (pred - target).square().flatten(1).mean(1).clamp_min(mse_floor)
    return 10.0 * torch.log10(data_range ** 2 / mse)


def gaussian_window(size=11, sigma=1.5, device=None, dtype=torch.float32):
    """Normalised 2-D Gaussian window [1,1,size,size] (outer product of a 1-D Gaussian)."""
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-coords.square() / (2.0 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_per_image(pred, target, data_range=1.0, window_size=11, sigma=1.5, k1=0.01, k2=0.03):
    """Mean SSIM per image (RGB: channels share the window; the map is averaged over C, H, W).

    SSIM(x,y) = ((2 mu_x mu_y + C1)(2 s_xy + C2)) / ((mu_x^2 + mu_y^2 + C1)(s_x^2 + s_y^2 + C2)),
    C1=(k1*L)^2, C2=(k2*L)^2, with Gaussian-weighted local moments (population form,
    s_x^2 = E[x^2] - mu_x^2). Only 'valid' window positions are used, which equals the
    standard protocol of reflect-padding by 5 and then discarding the 5-pixel border.
    NOTE: torchmetrics 1.9.0 does NOT discard that border in its default per-image mean
    (it averages the reflect-padded map), so its default differs from this by ~1e-4..1e-3.
    tests/test_iqa.py references the cropped map (return_full_image=True), which is
    independent of the torchmetrics version.
    """
    pred, target = _check(pred, target)
    if min(pred.shape[-2:]) < window_size:
        raise ValueError(f"SSIM needs images of at least {window_size}x{window_size} pixels")
    c = pred.shape[1]
    win = gaussian_window(window_size, sigma, pred.device, pred.dtype).expand(c, 1, -1, -1)
    blur = lambda t: F.conv2d(t, win, groups=c)          # valid convolution, per channel
    mu_x, mu_y = blur(pred), blur(target)
    sxx = (blur(pred * pred) - mu_x * mu_x).clamp_min(0.0)   # tiny negatives from float error
    syy = (blur(target * target) - mu_y * mu_y).clamp_min(0.0)
    sxy = blur(pred * target) - mu_x * mu_y
    c1, c2 = (k1 * data_range) ** 2, (k2 * data_range) ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x.square() + mu_y.square() + c1) * (sxx + syy + c2))
    return ssim_map.flatten(1).mean(1)
