"""Per-image CNN gain vs image content, over the whole test set.  Usage: python -I tools/gain_vs_content.py <out.csv>"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "jpeg_restoration_notebook"), str(ROOT)]
import torch, pandas as pd
from torch.utils.data import DataLoader
from dataset import JPEGRestorationDataset
from evaluate import load_checkpoint
from iqa import psnr_per_image, ssim_per_image

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model, _ = load_checkpoint(ROOT / "jpeg_restoration_notebook/runs/spatial_only/best.pt", dev)
rows = []
for q in (10, 30):
    ds = JPEGRestorationDataset(ROOT / "data_1um_bicubic/test", 256, [q], train=False, return_bpp=True)
    i = 0
    with torch.no_grad():
        for jpeg, clean, _, bpp in DataLoader(ds, batch_size=32, shuffle=False):
            jpeg, clean = jpeg.to(dev), clean.to(dev); rest = model(jpeg)
            lum = (0.299 * clean[:, 0] + 0.587 * clean[:, 1] + 0.114 * clean[:, 2])
            grad = ((lum[:, :, 1:] - lum[:, :, :-1]).abs().mean((1, 2)) + (lum[:, 1:, :] - lum[:, :-1, :]).abs().mean((1, 2))) / 2
            white = (clean.min(1).values > 0.9).float().mean((1, 2))
            pj, pc = psnr_per_image(jpeg, clean), psnr_per_image(rest, clean)
            sj, sc = ssim_per_image(jpeg, clean), ssim_per_image(rest, clean)
            for k in range(len(clean)):
                rows.append(dict(index=i + k, Q=q, jpeg_psnr=pj[k].item(), cnn_psnr=pc[k].item(), psnr_gain=(pc - pj)[k].item(),
                                 ssim_gain=(sc - sj)[k].item(), jpeg_ssim=sj[k].item(), bpp=bpp[k].item(),
                                 white_frac=white[k].item(), texture=grad[k].item(), contrast=lum[k].std().item()))
            i += len(clean)
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 200)
for q in (10, 30):
    d = df[df.Q == q]
    print(f"\n=== Q={q}: PSNR gain distribution over {len(d)} images")
    print(d.psnr_gain.describe().round(2).to_string())
    print("Spearman correlation with PSNR gain:", d[["psnr_gain", "ssim_gain", "white_frac", "texture", "contrast", "bpp", "jpeg_psnr"]].corr(method="spearman")[["psnr_gain", "ssim_gain"]].round(2).drop(["psnr_gain", "ssim_gain"]).to_dict("index"))
sel = df[df["index"].isin([0, 200, 400, 600, 800, 1000])].sort_values(["index", "Q"])
print("\n=== the six displayed images"); print(sel[["index", "Q", "jpeg_psnr", "psnr_gain", "ssim_gain", "white_frac", "texture", "bpp"]].round(3).to_string(index=False))
