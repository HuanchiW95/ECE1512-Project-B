"""RGB SSIM reference, using the TorchMetrics Gaussian protocol (11x11, sigma 1.5, data_range=1).

Border handling is pinned explicitly: torchmetrics 1.9.0 averages the reflect-padded map in its default
per-image mean, whereas the documented protocol (and the standard definition) excludes the 5-pixel
border. We ask torchmetrics for the full map and crop it ourselves, so the reference does not depend
on the installed torchmetrics version.
"""
import numpy as np
import torch
from torchmetrics.functional.image import structural_similarity_index_measure


def ssim_per_image(pred, target):
    """Return [B] SSIM values on [0,1] RGB, Gaussian window 11, sigma 1.5, border excluded."""
    _, full_map = structural_similarity_index_measure(
        pred.float(), target.float(), data_range=1.0, gaussian_kernel=True, sigma=1.5, kernel_size=11,
        return_full_image=True)
    return full_map[..., 5:-5, 5:-5].flatten(1).mean(1)


def array_ssim(original, reconstruction):
    a=torch.from_numpy(np.array(original, dtype=np.float32, copy=True)).permute(2,0,1)[None]
    b=torch.from_numpy(np.array(reconstruction, dtype=np.float32, copy=True)).permute(2,0,1)[None]
    return float(ssim_per_image(b,a)[0])
