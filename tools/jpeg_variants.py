"""Fair-baseline measurement: several JPEG configurations (+ WebP as a stricter reference) on ALL 1,576 whole test images.

For every (variant, quality, image) we store: total file bytes, entropy-coded scan bytes (headers excluded, the analogue of the DNN
'payload'), PSNR and SSIM computed with the same from-scratch iqa.py as the DNN.  Output: results/fair/jpeg_variants.npz + curves json.
Usage: python -I tools/jpeg_variants.py            (batched SSIM on MPS if available)"""
import io, json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image

PX = 272 * 272
JPEG_Q = [2, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90]
WEBP_Q = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
VARIANTS = {                                  # name -> (format, save kwargs, qualities)
    "jpeg_444 (starter)": ("JPEG", dict(subsampling=0, optimize=False), JPEG_Q),
    "jpeg_444_opt":       ("JPEG", dict(subsampling=0, optimize=True), JPEG_Q),
    "jpeg_420":           ("JPEG", dict(subsampling=2, optimize=False), JPEG_Q),
    "jpeg_420_opt":       ("JPEG", dict(subsampling=2, optimize=True), JPEG_Q),
    "jpeg_420_opt_prog":  ("JPEG", dict(subsampling=2, optimize=True, progressive=True), JPEG_Q),
    "webp (reference)":   ("WEBP", dict(method=4), WEBP_Q),
}


def scan_bytes(data):
    """Bytes of entropy-coded scan data in a JPEG stream (everything except marker segments)."""
    i, n, total = 2, len(data), 0                # skip SOI
    while i < n - 1:
        if data[i] != 0xFF:                      # not at a marker: should not happen outside scans
            i += 1; continue
        m = data[i + 1]
        if m == 0xD9: break                      # EOI
        if m in (0x01,) or 0xD0 <= m <= 0xD7 or m == 0xFF:
            i += 2 if m != 0xFF else 1; continue
        seg = int.from_bytes(data[i + 2:i + 4], "big"); i += 2 + seg
        if m == 0xDA:                            # SOS: entropy data follows until the next real marker
            j = i
            while j < n - 1 and not (data[j] == 0xFF and data[j + 1] not in (0x00,) and not (0xD0 <= data[j + 1] <= 0xD7)):
                j += 1
            total += j - i; i = j
    return total


def encode_one(args):
    """Encode+decode one image under one setting -> (file bytes, scan bytes, decoded uint8 HxWx3)."""
    path, fmt, kw, q = args
    arr = Image.open(path).convert("RGB")
    buf = io.BytesIO(); arr.save(buf, format=fmt, quality=q, **kw); data = buf.getvalue()
    return len(data), (scan_bytes(data) if fmt == "JPEG" else len(data)), np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def main():
    import torch, iqa
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    paths = sorted((ROOT / "data_1um_bicubic/test").iterdir())
    names = [p.name for p in paths]
    orig = torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])).permute(0, 3, 1, 2).contiguous()   # uint8 [N,3,H,W]
    t0 = time.perf_counter(); arrays = {}
    for v, (fmt, kw, qs) in VARIANTS.items():
        a = np.zeros((len(paths), len(qs), 4))
        for k, q in enumerate(qs):
            res = [encode_one((p, fmt, kw, q)) for p in paths]
            dec = torch.from_numpy(np.stack([r[2] for r in res])).permute(0, 3, 1, 2).contiguous()
            ps, ss = [], []
            for i in range(0, len(paths), 128):
                x = orig[i:i + 128].to(dev).float() / 255; y = dec[i:i + 128].to(dev).float() / 255
                ps.append(iqa.psnr_per_image(y, x, 1.0, 1e-12).cpu()); ss.append(iqa.ssim_per_image(y, x, 1.0).cpu())
            a[:, k, 0] = [r[0] for r in res]; a[:, k, 1] = [r[1] for r in res]; a[:, k, 2] = torch.cat(ps).numpy(); a[:, k, 3] = torch.cat(ss).numpy()
            print(f"{v} q={q}: {a[:, k, 2].mean():.2f} dB  {a[:, k, 3].mean():.4f}  {8 * a[:, k, 0].sum() / (PX * len(paths)):.3f} bpp(file)  [{time.perf_counter() - t0:.0f}s]", flush=True)
        arrays[v] = a
    # cross-check: GPU/batched SSIM vs single-image CPU SSIM on a few images of the last setting
    xs = orig[:6].float() / 255; ys = dec[:6].float() / 255
    cpu = iqa.ssim_per_image(ys, xs, 1.0).numpy(); gpu = a[:6, -1, 3]
    print("max |SSIM(cpu) - SSIM(mps batched)| on 6 images:", float(np.abs(cpu - gpu).max()))
    pathlib.Path(ROOT / "results/fair").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "results/fair/jpeg_variants.npz", names=np.array(names),
                        **{f"{v}|q": np.array(qs) for v, (_, _, qs) in VARIANTS.items()}, **{f"{v}|data": a for v, a in arrays.items()})
    curves = {}
    for v, (_, _, qs) in VARIANTS.items():
        a = arrays[v]
        curves[v] = [dict(q=q, bpp_file=8 * a[:, k, 0].sum() / (PX * len(names)), bpp_scan=8 * a[:, k, 1].sum() / (PX * len(names)),
                          psnr=float(a[:, k, 2].mean()), ssim=float(a[:, k, 3].mean())) for k, q in enumerate(qs)]
    pathlib.Path(ROOT / "results/fair/jpeg_curves.json").write_text(json.dumps(dict(images=len(names), curves=curves, seconds=time.perf_counter() - t0), indent=1))
    print(f"done: {len(names)} images, {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
