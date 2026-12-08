"""Check from-scratch PSNR/SSIM against torchmetrics (reference only). Run: python -I tests/test_iqa.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch
from torchmetrics.functional.image import structural_similarity_index_measure as tm_ssim, peak_signal_noise_ratio as tm_psnr
from iqa import psnr_per_image, ssim_per_image

g = torch.Generator().manual_seed(0)
devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
for dev in devices:
    for shape in [(2, 3, 24, 28), (3, 3, 64, 64), (2, 3, 256, 256), (1, 3, 272, 272), (2, 3, 11, 11)]:
        x = torch.rand(shape, generator=g).to(dev)
        for name, y in [("noise", (x + 0.05 * torch.randn(shape, generator=g).to(dev)).clamp(0, 1)),
                        ("affine", (0.8 * x + 0.1).clamp(0, 1)), ("random", torch.rand(shape, generator=g).to(dev))]:
            mine = ssim_per_image(y, x).cpu()
            # version-independent reference: torchmetrics' full SSIM map with the 5-px border cropped by us
            ref = torch.stack([tm_ssim(y[i:i+1].cpu(), x[i:i+1].cpu(), data_range=1.0, gaussian_kernel=True,
                                       sigma=1.5, kernel_size=11, return_full_image=True)[1][..., 5:-5, 5:-5].mean()
                               for i in range(len(x))])
            assert torch.allclose(mine, ref, atol=2e-5, rtol=1e-4), (dev, shape, name, mine, ref)
            p = psnr_per_image(y, x).cpu()
            pref = torch.stack([tm_psnr(y[i:i+1].cpu(), x[i:i+1].cpu(), data_range=1.0) for i in range(len(x))])
            assert torch.allclose(p, pref, atol=1e-3), (dev, shape, name, p, pref)
    z = torch.zeros(2, 3, 32, 32, device=dev)
    assert torch.allclose(psnr_per_image(z, torch.full_like(z, 0.1)).cpu(), torch.full((2,), 20.0), atol=1e-4)
    assert torch.allclose(psnr_per_image(z, z).cpu(), torch.full((2,), 100.0))                  # restoration convention
    assert torch.allclose(psnr_per_image(z, z, mse_floor=1e-12).cpu(), torch.full((2,), 120.0))  # compression convention
    assert torch.allclose(ssim_per_image(z, z).cpu(), torch.ones(2))
    # mixed batch must not average before the log
    mixed = torch.stack([z[0], torch.full_like(z[0], 0.1)])
    assert torch.allclose(psnr_per_image(mixed, z).cpu(), torch.tensor([100.0, 20.0]), atol=1e-4)
    print(f"[{dev}] PSNR and SSIM match torchmetrics on all shapes; floors, identity and mixed-batch checks pass")
