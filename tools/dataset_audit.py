"""Audit the prepared split folders: counts, image sizes, source-image leakage across splits.

Usage: python -I tools/dataset_audit.py <data_root> [out.json]
"""
import sys, json, collections, re
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
out = {}
groups = {}
for split in ("train", "val", "test"):
    files = sorted(p for p in (root / split).iterdir() if p.suffix.lower() == ".png")
    sizes = collections.Counter()
    modes = collections.Counter()
    for p in files:
        with Image.open(p) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
    # filename: <counter>_<slide>.png_crop_<n>.png; strip the split-prep counter to get the source slide
    groups[split] = {re.sub(r"^\d+_", "", p.name.split("_crop_")[0]) for p in files}
    out[split] = dict(count=len(files), sizes={f"{w}x{h}": n for (w, h), n in sizes.most_common()},
                      modes=dict(modes), source_groups=len(groups[split]))
out["group_overlap"] = {
    "train&val": len(groups["train"] & groups["val"]),
    "train&test": len(groups["train"] & groups["test"]),
    "val&test": len(groups["val"] & groups["test"]),
}
print(json.dumps(out, indent=2))
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(out, indent=2))
