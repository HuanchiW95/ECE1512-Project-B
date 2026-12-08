"""Per-image matched-rate qualitative comparison (whole 272x272 test images).

For each chosen sorted-test index the learned codec's measured payload (best-of-3 entropy coder) is the byte budget; JPEG
(4:4:4, optimized Huffman = strongest variant on PSNR, within 2% of the best on SSIM) is re-encoded with the integer quality whose entropy-coded scan bytes are closest
to that budget.  Crop location is FIXED (image centre), not chosen to flatter either codec.  Error maps are |x - x_hat| x5 (white = zero error, darker = larger).
Usage: python -I tools/fair_qualitative.py [idx ...]      -> results/fair/qual_idx<k>.png, qual_matched.json
"""
import csv, io, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "dnn_compression_notebook", ROOT / "tools"):
    sys.path.insert(0, str(p))
import numpy as np, torch
from PIL import Image
import iqa
from jpeg_variants import scan_bytes
from ablate import soft_quantize                       # same relaxation as the notebook / all ablation arms
from engine import load_checkpoint
from data import ImageDataset

CKPT = ROOT / "dnn_compression_notebook/runs/solution_baseline_full_20261202_162359_306972/best_arithmetic.pt"
ARM = "baseline_s1512"
CROP = (104, 168)                                      # 64x64 centre window (rows/cols)


def jpeg_at(arr, q):
    b = io.BytesIO(); Image.fromarray(arr).save(b, "JPEG", quality=q, subsampling=0, optimize=True); d = b.getvalue()
    return d, np.asarray(Image.open(io.BytesIO(d)).convert("RGB"))


def metrics(rec, ref):
    t = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(2, 0, 1)[None]
    return iqa.psnr_per_image(t(rec), t(ref), 1.0, 1e-12).item(), iqa.ssim_per_image(t(rec), t(ref), 1.0).item()


def main(indices):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, _ = load_checkpoint(CKPT, soft_quantize, dev); model.eval()
    rows = list(csv.DictReader(open(ROOT / f"results/ablation_runs/{ARM}/per_image.csv")))
    names = sorted(r["image"] for r in rows); byname = {r["image"]: r for r in rows}
    (ROOT / "results/fair").mkdir(exist_ok=True); report = []
    for idx in indices:
        name = names[idx]; r = byname[name]; budget = int(r["bytes_best"])
        path = ROOT / "data_1um_bicubic/test" / name; arr = np.asarray(Image.open(path).convert("RGB"))
        with torch.no_grad():
            x = ImageDataset([path], 272, train=False)[0][None].to(dev)
            rec = (model(x)["reconstruction"].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        best = min(range(1, 96), key=lambda q: abs(scan_bytes(jpeg_at(arr, q)[0]) - budget))
        data, jrec = jpeg_at(arr, best)
        pj, sj = metrics(jrec, arr); pd_, sd = metrics(rec, arr)
        info = dict(index=idx, image=name, dnn_payload_bytes=budget, dnn_header_bytes_mean=163.7, jpeg_quality=best, jpeg_scan_bytes=scan_bytes(data),
                    jpeg_file_bytes=len(data), dnn_psnr=pd_, dnn_ssim=sd, jpeg_psnr=pj, jpeg_ssim=sj)
        report.append(info)
        fig, axs = plt.subplots(3, 3, figsize=(9, 9.6)); (r0, r1), c = CROP, None
        cols = [("Original", arr), (f"JPEG 4:4:4-opt Q={best}\n{info['jpeg_scan_bytes']} B scan / {len(data)} B file\n{pj:.2f} dB, SSIM {sj:.4f}", jrec),
                (f"Learned VQ codec\n{budget} B payload (+~164 B header)\n{pd_:.2f} dB, SSIM {sd:.4f}", rec)]
        for j, (title, im) in enumerate(cols):
            axs[0, j].imshow(im); axs[0, j].set_title(title, fontsize=8.5); axs[0, j].add_patch(plt.Rectangle((r0, r0), 64, 64, fill=False, ec="#ffd400", lw=1.4))
            axs[1, j].imshow(im[r0:r1, r0:r1], interpolation="nearest")
            if j == 0: axs[2, j].axis("off"); axs[2, j].text(.5, .5, "error maps ×5\n(white = no error,\ndarker = larger error)", ha="center", va="center", fontsize=9, transform=axs[2, j].transAxes)
            else:
                err = np.clip(np.abs(im.astype(float) - arr.astype(float)).mean(2) * 5, 0, 255)[r0:r1, r0:r1]
                axs[2, j].imshow(255 - err, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"test #{idx} ({name}) — equal entropy-coded bytes, fixed centre crop", fontsize=10)
        fig.tight_layout(); fig.savefig(ROOT / f"results/fair/qual_idx{idx}.png", dpi=160); plt.close(fig)
        print(info)
    (ROOT / "results/fair/qual_matched.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [200, 600])
