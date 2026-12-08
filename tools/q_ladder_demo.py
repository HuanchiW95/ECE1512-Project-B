"""Explainer figure: one test image, clean vs JPEG vs CNN at several Q, zoomed, with amplified error maps.
Usage: python -I tools/q_ladder_demo.py <test_index> <out.png>"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "jpeg_restoration_notebook"), str(ROOT)]
import torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataset import JPEGRestorationDataset
from evaluate import load_checkpoint
from iqa import psnr_per_image, ssim_per_image

idx, out = int(sys.argv[1]), sys.argv[2]
model, cfg = load_checkpoint(ROOT / "jpeg_restoration_notebook/runs/spatial_only/best.pt", torch.device("cpu"))
QS = [50, 30, 10, 3]                                   # Q=3 is outside the training range: JPEG only
Y0, X0, S = 96, 96, 64                                 # zoom window: centre 64x64 px of the 256x256 crop
fig, axes = plt.subplots(4, 1 + len(QS), figsize=(3.1 * (1 + len(QS)), 12.8))
def show(ax, t, title, zoom):
    a = t.permute(1, 2, 0).clamp(0, 1).numpy()
    ax.imshow(a[Y0:Y0+S, X0:X0+S] if zoom else a, interpolation="nearest"); ax.set_title(title, fontsize=9); ax.axis("off")
for c, q in enumerate([None] + QS):
    ds = JPEGRestorationDataset(ROOT / "data_1um_bicubic/test", 256, [q or 50], train=False, return_bpp=True)
    if q is None:
        _, clean, _, _ = ds[idx]
        show(axes[0, 0], clean, "CLEAN original\n(lossless PNG, 'ground truth')", False)
        show(axes[1, 0], clean, "CLEAN, zoom (64x64 px,\nenlarged 5x)", True)
        axes[2, 0].axis("off"); axes[3, 0].axis("off"); continue
    ds = JPEGRestorationDataset(ROOT / "data_1um_bicubic/test", 256, [q], train=False, return_bpp=True)
    jpeg, clean, _, bpp = ds[idx]
    p = psnr_per_image(jpeg[None], clean[None]).item(); s = ssim_per_image(jpeg[None], clean[None]).item()
    show(axes[0, c], jpeg, f"JPEG Q={q}  ({bpp:.2f} bpp)\nPSNR {p:.1f} dB | SSIM {s:.3f}", False)
    show(axes[1, c], jpeg, "JPEG, zoom", True)
    err = (jpeg - clean).abs().mean(0, keepdim=True).repeat(3, 1, 1) * 5          # error x5 so it is visible
    show(axes[3, c], 1 - err, "|JPEG - clean| x5 (dark = more error)", True)
    if q >= 10:
        with torch.no_grad(): rest = model(jpeg[None])[0]
        p2 = psnr_per_image(rest[None], clean[None]).item(); s2 = ssim_per_image(rest[None], clean[None]).item()
        show(axes[2, c], rest, f"CNN-restored from that JPEG, zoom\nPSNR {p2:.1f} dB | SSIM {s2:.3f}", True)
    else:
        axes[2, c].axis("off"); axes[2, c].text(0.5, 0.5, "CNN not trained\nbelow Q=10", ha="center", va="center")
fig.suptitle(f"Test image #{idx}: lower Q = smaller file, more damage.  The CNN only ever sees the JPEG column (never the clean image) at inference.", fontsize=11)
fig.tight_layout(); fig.savefig(out, dpi=130, bbox_inches="tight"); print("saved", out)
