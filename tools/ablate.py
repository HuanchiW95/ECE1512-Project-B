"""Train one compression configuration, fit entropy tables on TRAIN images only, and measure real file sizes on the
whole test set. One call = one ablation arm.  Also computes the entropy-coder comparison (fixed / zlib / left / up / best).

Examples:
  python -I tools/ablate.py --name lam1e-3 --lam 1e-3
  python -I tools/ablate.py --name baseline_s1512 --eval-ckpt <run>/best_arithmetic.pt        # evaluate an existing checkpoint
"""
import argparse, csv, json, math, pathlib, sys, time, zlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dnn_compression_notebook"), str(ROOT)]
import numpy as np
import torch
from torch.utils.data import DataLoader
import iqa
from data import seed_everything, split_images, make_loaders, ImageDataset
from model import CompressionModel
from engine import fit, load_checkpoint
from warm_start import warm_start
from entropy_context import fit_context_checkpoint
from codec import compress, decompress, payload_size, _packed_indices, _prior
from arithmetic import encode as arith_encode
from checks import check_soft_quantize

DATA_SEED, FULL, N_VAL = 1512, 272, 400


def soft_quantize(flat, codebook, temperature):
    """Identical to the notebook's soft_quantize (verified by check_soft_quantize below)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    d = flat.square().sum(-1, keepdim=True) + codebook.square().sum(-1) - 2.0 * flat @ codebook.T
    p = torch.softmax(-d / temperature, dim=-1)
    return p @ codebook, p


def soft_quantize_norelax(flat, codebook, temperature):
    """Ablation 'no relaxation': reconstruction still uses the soft vectors, but the rate term sees the HARD one-hot
    assignment (no gradient), so the encoder receives no rate gradient (only the prior is trained by the rate)."""
    soft, p = soft_quantize(flat, codebook, temperature)
    return soft, torch.nn.functional.one_hot(p.argmax(-1), p.shape[-1]).to(p.dtype).detach()


psnr_fn = lambda p, t: iqa.psnr_per_image(p, t, 1.0, mse_floor=1e-12)
ssim_fn = lambda p, t: iqa.ssim_per_image(p, t, 1.0)


@torch.no_grad()
def evaluate_codec(model, paths, dev, verify_every=16):
    """Real bytes on every image; arithmetic decode verified on every `verify_every`-th image."""
    k = model.config["codebook_size"]; width = math.ceil(math.log2(k)); prior = _prior(model)
    left_t, up_t = model.coder_left.detach().cpu().numpy(), model.coder_up.detach().cpu().numpy()
    rows, hist, header_bytes, verified = [], np.zeros(k), [], 0
    model.eval()
    for i, path in enumerate(paths):
        x = ImageDataset([path], FULL, train=False)[0][None].to(dev)
        h, w = x.shape[-2:]
        out = model(x); recon = out["reconstruction"]
        z = model.encode(x); flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        ids = model.hard_indices(flat).cpu().numpy().astype(np.uint64).reshape(z.shape[-2], z.shape[-1])
        packed = _packed_indices(ids, width)
        sizes = dict(fixed=len(packed), zlib=len(zlib.compress(packed)),
                     left=len(arith_encode(ids, k, prior, "left", left_t)), up=len(arith_encode(ids, k, prior, "up", up_t)))
        best = min(sizes["zlib"], sizes["left"], sizes["up"])
        hist += np.bincount(ids.reshape(-1).astype(np.int64), minlength=k)
        if i % verify_every == 0:                              # index-decoding check on the real bitstream
            stream = compress(model, x)
            assert payload_size(stream) == best, "payload size differs from codec.compress"
            torch.testing.assert_close(decompress(model, stream), recon)
            header_bytes.append(len(stream) - best); verified += 1
        pj = psnr_fn(recon, x).item(); sj = ssim_fn(recon, x).item()
        rows.append(dict(image=path.name, pixels=h * w, tokens=ids.size, psnr=pj, ssim=sj, est_bpp=float(out["estimated_bpp"]),
                         **{f"bytes_{n}": v for n, v in sizes.items()}, bytes_best=best))
    px = sum(r["pixels"] for r in rows); tok = sum(r["tokens"] for r in rows)
    bpp = lambda key: 8 * sum(r[key] for r in rows) / px
    p = hist / hist.sum(); h0 = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    hdr = float(np.mean(header_bytes))
    summary = dict(images=len(rows), psnr=float(np.mean([r["psnr"] for r in rows])), ssim=float(np.mean([r["ssim"] for r in rows])),
                   bpp_payload=bpp("bytes_best"), bpp_with_header=bpp("bytes_best") + 8 * hdr / (px / len(rows)), header_bytes_mean=hdr,
                   est_bpp=float(np.mean([r["est_bpp"] for r in rows])), used_codewords=int((hist > 0).sum()), codebook_size=k,
                   coder_bpp=dict(fixed_length=bpp("bytes_fixed"), zlib=bpp("bytes_zlib"), arith_left=bpp("bytes_left"),
                                  arith_up=bpp("bytes_up"), best_of_3=bpp("bytes_best"), iid_entropy_bound=h0 * tok / px),
                   coder_wins={n: int(sum(r["bytes_best"] == r[f"bytes_{n}"] for r in rows)) for n in ("zlib", "left", "up")},
                   decode_verified_images=verified)
    return summary, rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True); a.add_argument("--K", type=int, default=256); a.add_argument("--lam", type=float, default=1e-4)
    a.add_argument("--no-st", action="store_true", help="soft-only forward (straight_through=False)")
    a.add_argument("--fixed-tau", action="store_true"); a.add_argument("--norelax", action="store_true")
    a.add_argument("--seed", type=int, default=1512); a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--eval-ckpt", help="skip training; evaluate this arithmetic checkpoint"); a.add_argument("--smoke", action="store_true")
    args = a.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = ROOT / "runs_ablation" / args.name
    out.mkdir(parents=True, exist_ok=False if not args.eval_ckpt else True)
    sq = soft_quantize_norelax if args.norelax else soft_quantize
    check_soft_quantize(soft_quantize)                         # same check the notebook runs
    seed_everything(args.seed)
    splits = split_images(ROOT / "data_1um_bicubic", out / "split_manifest.json", seed=DATA_SEED)
    t_start = time.perf_counter(); train_info = {}
    if args.eval_ckpt:
        ckpt = pathlib.Path(args.eval_ckpt)
    else:
        lim = dict(train=256, val=None, test=None) if args.smoke else dict(train=None, val=None, test=None)
        loaders = make_loaders(splits, seed=DATA_SEED, limits=lim, crop_size=64, batch_size=32)
        full = make_loaders(splits, seed=DATA_SEED, limits=None, crop_size=64, batch_size=32)
        n_val = 16 if args.smoke else N_VAL
        loaders["val"] = DataLoader(ImageDataset(full["val"].dataset.paths[:n_val], FULL, train=False), batch_size=8, shuffle=False)
        cfg_model = dict(width=64, latent_dim=16, levels=1, codebook_size=args.K, straight_through=not args.no_st)
        model = CompressionModel(sq, **cfg_model).to(dev)
        init = warm_start(model, loaders["train"], dev, epochs=1 if args.smoke else 8, max_vectors=32768)
        t0 = init["temperature_start"]
        cfg = dict(epochs=1 if args.smoke else args.epochs, lr=2e-4, rate_weight=args.lam, temperature_start=t0,
                   temperature_end=t0 if args.fixed_tau else t0 * 0.2)
        model, hist = fit(model, loaders, cfg, out / "train", dev, psnr_fn=psnr_fn, ssim_fn=ssim_fn)
        best = min(hist, key=lambda r: r["val_loss"])
        train_info = dict(best_epoch=int(best["epoch"]), val_psnr=best["val_psnr"], val_ssim=best["val_ssim"], val_est_bpp=best["val_estimated_bpp"],
                          train_seconds=time.perf_counter() - t_start, warmup=init, train_config=cfg, model_config=cfg_model)
        ctx_paths = splits["train"][:64] if args.smoke else splits["train"]
        ctx = DataLoader(ImageDataset(ctx_paths, FULL, train=False), batch_size=8, shuffle=False)
        ckpt = fit_context_checkpoint(out / "train" / "best.pt", ctx, sq, dev, output=out / "best_arithmetic.pt")
    model, state = load_checkpoint(ckpt, sq, dev)
    test_paths = sorted(splits["test"])[: (16 if args.smoke else None)]
    t1 = time.perf_counter()
    summary, rows = evaluate_codec(model, test_paths, dev, verify_every=4 if args.smoke else 16)
    with (out / "per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    result = dict(name=args.name, args={k: v for k, v in vars(args).items()}, train=train_info, test=summary, eval_seconds=time.perf_counter() - t1,
                  checkpoint_epoch=state.get("epoch"), rate_definition="payload bytes only (header and shared model excluded), arithmetic/zlib best-of-3 per image")
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(name=args.name, psnr=round(summary["psnr"], 3), ssim=round(summary["ssim"], 4), bpp=round(summary["bpp_payload"], 4),
                          est_bpp=round(summary["est_bpp"], 3), used=summary["used_codewords"], verified=summary["decode_verified_images"]), indent=None))


if __name__ == "__main__":
    main()
