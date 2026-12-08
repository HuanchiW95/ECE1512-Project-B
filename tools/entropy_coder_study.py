"""Entropy-coder ablation on a FIXED trained model (no retraining): same indices, different lossless coders.
Every arithmetic variant is round-trip decoded to prove the index grid is recovered exactly.
Usage: python -I tools/entropy_coder_study.py <best_arithmetic.pt> <out.json> [stride]"""
import json, math, pathlib, sys, time, zlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dnn_compression_notebook"), str(ROOT)]
import numpy as np, torch
from data import split_images, ImageDataset
from engine import load_checkpoint
from codec import _packed_indices, _prior
from arithmetic import encode as enc, decode as dec
sys.path.insert(0, str(ROOT / "tools")); from ablate import soft_quantize

ckpt, out, stride = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model, _ = load_checkpoint(ckpt, soft_quantize, dev)
k = model.config["codebook_size"]; width = math.ceil(math.log2(k)); prior = _prior(model)
L, U = model.coder_left.cpu().numpy(), model.coder_up.cpu().numpy()
splits = split_images(ROOT / "data_1um_bicubic", ROOT / "runs_ablation" / "_entropy_manifest.json", seed=1512)
paths = sorted(splits["test"])[::stride]
tot, px, wins, t0 = {}, 0, {}, time.perf_counter()
with torch.no_grad():
    for p in paths:
        x = ImageDataset([p], 272, train=False)[0][None].to(dev)
        z = model.encode(x); flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        ids = model.hard_indices(flat).cpu().numpy().astype(np.uint64).reshape(z.shape[-2], z.shape[-1]); h, w = ids.shape
        packed = _packed_indices(ids, width)
        pay = {"zlib": zlib.compress(packed),
               "adaptive_no_tables": enc(ids, k, prior, "left", None),      # starts from the global prior only
               "trained_left": enc(ids, k, prior, "left", L), "trained_up": enc(ids, k, prior, "up", U),
               "trained_both": enc(ids, k, prior, "both", (L, U))}
        for name, ax, cnt in (("adaptive_no_tables", "left", None), ("trained_left", "left", L), ("trained_up", "up", U), ("trained_both", "both", (L, U))):
            assert np.array_equal(dec(pay[name], h, w, k, prior, ax, cnt), ids.astype(np.int64)), f"{name} failed round trip"
        sizes = {"fixed_length": len(packed), **{n: len(b) for n, b in pay.items()}}
        sizes["best_of_3 (codec)"] = min(sizes["zlib"], sizes["trained_left"], sizes["trained_up"])
        sizes["best_of_4 (+both)"] = min(sizes["best_of_3 (codec)"], sizes["trained_both"])
        px += 272 * 272
        for n, v in sizes.items(): tot[n] = tot.get(n, 0) + v
res = dict(images=len(paths), stride=stride, bpp={n: 8 * v / px for n, v in tot.items()}, all_arithmetic_roundtrips_verified=True,
           seconds=time.perf_counter() - t0, checkpoint=str(ckpt))
pathlib.Path(out).write_text(json.dumps(res, indent=2))
print(json.dumps({n: round(v, 4) for n, v in res["bpp"].items()}, indent=1), "\nimages:", len(paths), "| all arithmetic variants decoded back to the exact index grid")
