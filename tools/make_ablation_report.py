"""Build ablation tables and figures from results/ablation_runs/*/summary.json (+ JPEG curve from the notebook run).
Usage: python -I tools/make_ablation_report.py        -> results/ablation/*"""
import csv, glob, json, pathlib, statistics as st, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dnn_compression_notebook"), str(ROOT), str(ROOT / "tools")]
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = ROOT / "results" / "ablation"; OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"      # slots 1-3 (validated all-pairs) + context gray
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})

# ---------------------------------------------------------------- data
S = {p.split("/")[-2]: json.load(open(p)) for p in glob.glob(str(ROOT / "results/ablation_runs/*/summary.json"))}
T = {n: s["test"] for n, s in S.items()}
# starter 4:4:4 JPEG on the same 1,576 test images; rate = entropy-coded scan bytes, matching the DNN payload accounting (results/fair/, tools/jpeg_variants.py)
JPEG = [dict(method=f"JPEG Q{c['q']}", actual_bpp=c["bpp_scan"], mean_psnr=c["psnr"], mean_ssim=c["ssim"])
        for c in json.load(open(ROOT / "results/fair/jpeg_curves.json"))["curves"]["jpeg_444 (starter)"]]
base = "baseline_s1512"
seeds = ["baseline_s1512", "baseline_s1513", "baseline_s1514"]
mean = lambda key: st.mean(T[n][key] for n in seeds)
sd = lambda key: st.stdev(T[n][key] for n in seeds)

GROUPS = [("A. rate weight lambda", [("lam0", "λ=0"), ("baseline_s1512", "λ=1e-4"), ("lam1e-3", "λ=1e-3"), ("lam1e-2", "λ=1e-2")]),
          ("B. codebook size K", [("K64", "K=64"), ("K128", "K=128"), ("baseline_s1512", "K=256"), ("K512", "K=512")]),
          ("C. quantization strategy", [("baseline_s1512", "straight-through, τ annealed (baseline)"), ("soft_only", "soft-only forward"),
                                         ("fixed_tau", "fixed τ (no annealing)"), ("norelax", "no relaxation (hard one-hot rate)")])]

# ---------------------------------------------------------------- tables
rows = []
for gname, arms in GROUPS:
    for key, label in arms:
        t, a = T[key], S[key]["args"]
        rows.append(dict(group=gname, arm=label, run=key, K=t["codebook_size"], lam=(a.get("lam", 1e-4) if not a.get("eval_ckpt") else 1e-4),
                         psnr=round(t["psnr"], 3), ssim=round(t["ssim"], 4), bpp_payload=round(t["bpp_payload"], 4),
                         bpp_with_header=round(t["bpp_with_header"], 4), est_bpp=round(t["est_bpp"], 3), used_codewords=t["used_codewords"],
                         best_epoch=S[key]["train"].get("best_epoch", "notebook run (ep 33)")))
with (OUT / "ablation_table.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
md = ["| group | arm | K | λ | PSNR (dB) | SSIM | bpp (payload) | bpp (+header) | est. bpp | codewords used |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['group']} | {r['arm']} | {r['K']} | {r['lam']:g} | {r['psnr']:.2f} | {r['ssim']:.4f} | {r['bpp_payload']:.3f} | {r['bpp_with_header']:.3f} | {r['est_bpp']:.2f} | {r['used_codewords']} |")
md.append(f"\nBaseline over 3 training seeds (1512-1514): PSNR {mean('psnr'):.3f} ± {sd('psnr'):.3f} dB, SSIM {mean('ssim'):.4f} ± {sd('ssim'):.4f}, "
          f"payload {mean('bpp_payload'):.4f} ± {sd('bpp_payload'):.4f} bpp (mean ± sample sd, n=3).")
(OUT / "ablation_table.md").write_text("\n".join(md) + "\n")

# ---------------------------------------------------------------- R-D plots
def jpeg_line(ax, metric, label=True):
    xs = [m["actual_bpp"] for m in JPEG if m["actual_bpp"] <= 1.65]; ys = [m[metric] for m in JPEG if m["actual_bpp"] <= 1.65]
    ax.plot(xs, ys, "-o", color=GRAY, lw=1.6, ms=6, mec=SURFACE, mew=1.2, label="JPEG 4:4:4 (starter, scan bytes), Q annotated" if label else None, zorder=2)
    for m in JPEG:
        if m["actual_bpp"] <= 1.65 and not (metric == "mean_ssim" and m["method"] == "JPEG Q25"):   # Q25 label would sit under the soft-only marker
            ax.annotate(m["method"].replace("JPEG ", ""), (m["actual_bpp"], m[metric]), xytext=(4, -11), textcoords="offset points", fontsize=8, color=MUTED)

def series(ax, keys, labels, metric, color, marker, name, offsets=None, line=True):
    xs = [T[k]["bpp_payload"] for k in keys]; ys = [T[k][metric] for k in keys]
    ax.plot(xs, ys, linestyle="-" if line else "none", marker=marker, color=color, lw=1.6, ms=8, mec=SURFACE, mew=1.5, label=name, zorder=3)
    for i, (x, y, lab) in enumerate(zip(xs, ys, labels)):
        dx, dy = (offsets or {}).get(i, (6, 5))
        ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK)

def star(ax, metric, label=True):
    ax.errorbar(mean("bpp_payload"), mean(metric), xerr=sd("bpp_payload"), yerr=sd(metric), fmt="*", color=INK, ms=14, mec=SURFACE, mew=1, ecolor=INK, elinewidth=1,
                label="baseline (mean of 3 seeds)" if label else None, zorder=5)

METRICS = [("psnr", "Mean PSNR (dB)"), ("ssim", "Mean SSIM")]
fig, axes = plt.subplots(2, 3, figsize=(17, 9.2))
for row, (metric, ylab) in enumerate(METRICS):
    for col, (gname, arms) in enumerate(GROUPS):
        ax = axes[row, col]; jpeg_line(ax, "mean_" + metric, label=True); star(ax, metric, label=True)
        keys = [k for k, _ in arms]; labels = [l for _, l in arms]
        if col == 0:
            series(ax, keys, labels, metric, BLUE, "o", "DNN, λ sweep (K=256)", {0: (8, -15), 1: (-46, 9), 2: (7, 4), 3: (7, 4)})
        elif col == 1:
            series(ax, keys, labels, metric, ORANGE, "s", "DNN, K sweep (λ=1e-4)", {0: (-8, -15), 1: (-14, -15), 2: (-34, 8), 3: (7, 2)})
        else:
            series(ax, keys[1:], ["soft-only forward", "fixed τ", "no relaxation\n(≡ λ=0)"], metric, AQUA, "^", "DNN, training variants (λ=1e-4, K=256)",
                   {0: (10, -22), 1: (-44, -3), 2: (7, 4)}, line=False)
        ax.set_title(gname, fontsize=11, loc="left", color=INK); ax.set_xlabel("Bits per pixel (DNN: payload; JPEG: scan bytes)"); ax.set_ylabel(ylab)
        ax.set_xlim(0.25, 1.65)
        ax.set_ylim((19.5, 36.5) if metric == "psnr" else (0.5, 0.98))
        ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.suptitle("Rate–distortion on 1,576 test images: JPEG (gray) vs DNN ablations. Up-and-left is better. JPEG Q≥70 (≥1.9 bpp) is off-axis.", fontsize=11.5, y=0.995)
fig.tight_layout(); fig.savefig(OUT / "rd_ablation_panels.png", dpi=170); plt.close(fig)

# single headline R-D (PSNR) with every arm
fig, ax = plt.subplots(figsize=(8.2, 5.6)); jpeg_line(ax, "mean_psnr"); star(ax, "psnr")
series(ax, [k for k, _ in GROUPS[0][1]], ["λ=0", "", "λ=1e-3", "λ=1e-2"], "psnr", BLUE, "o", "DNN, λ sweep", {0: (8, -15), 2: (-14, 10), 3: (7, 4), 1: (0, 0)})
series(ax, [k for k, _ in GROUPS[1][1]], ["K=64", "K=128", "", "K=512"], "psnr", ORANGE, "s", "DNN, K sweep", {0: (-8, -15), 1: (-14, -15), 3: (7, 2), 2: (0, 0)})
ax.set_xlabel("Bits per pixel (measured payload)"); ax.set_ylabel("Mean PSNR (dB)"); ax.set_xlim(0.25, 1.65); ax.set_ylim(19.5, 36.5)
ax.legend(loc="lower right", frameon=False, fontsize=9); ax.set_title("DNN rate–distortion curves vs JPEG (1,576 test images)", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "rd_headline_psnr.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- entropy coder chart
E = json.load(open(OUT / "entropy_coder_study.json"))["bpp"]
order = ["fixed_length", "adaptive_no_tables", "zlib", "trained_left", "trained_up", "best_of_3 (codec)", "trained_both", "best_of_4 (+both)"]
names = {"fixed_length": "fixed-length (8 bits / index)", "adaptive_no_tables": "arithmetic, adaptive, no trained tables", "zlib": "zlib",
         "trained_left": "arithmetic, trained left context", "trained_up": "arithmetic, trained up context", "best_of_3 (codec)": "best of 3 per image (shipped codec)",
         "trained_both": "arithmetic, trained left+up context", "best_of_4 (+both)": "best of 4 per image (+ both)"}
fig, ax = plt.subplots(figsize=(8.4, 4.0)); ys = np.arange(len(order))[::-1]
ax.barh(ys, [E[k] for k in order], color=BLUE, height=0.62)
for y, k in zip(ys, order): ax.text(E[k] + 0.012, y, f"{E[k]:.3f}", va="center", fontsize=9, color=INK)
ax.set_yticks(ys); ax.set_yticklabels([names[k] for k in order]); ax.set_xlim(0, 2.25); ax.set_xlabel("Bits per pixel for the same index grid (lower is better)")
ax.grid(axis="y", visible=False); ax.set_title(f"Entropy-coder ablation on the baseline (no retraining; {json.load(open(OUT/'entropy_coder_study.json'))['images']} test images)", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(OUT / "entropy_coder.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- reconstruction examples (fixed in advance: sorted test indices 200 and 600)
from engine import load_checkpoint
from ablate import soft_quantize
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
test_paths = sorted((ROOT / "data_1um_bicubic/test").iterdir())
EX = [200, 600]
ARMS = [("lam1e-2", "λ=1e-2"), ("lam1e-3", "λ=1e-3"), ("baseline_s1512", "baseline"), ("K64", "K=64"), ("K512", "K=512"), ("soft_only", "soft-only")]
ckpt = lambda k: (ROOT / "dnn_compression_notebook/runs").glob("solution_baseline_full_*/best_arithmetic.pt") if k == "baseline_s1512" else [ROOT / f"runs_ablation/{k}/best_arithmetic.pt"]
missing = [k for k, _ in ARMS if not [q for q in ckpt(k) if "partial" not in str(q) and pathlib.Path(q).exists()]]
if missing:   # raw checkpoints live in runs_ablation/ (git-ignored); the committed recon_examples.png is kept
    print("SKIPPED recon_examples.png: missing checkpoints for", missing, "(run tools/run_ablations.sh first)")
    print("wrote:", *sorted(p.name for p in OUT.iterdir()), sep="\n  "); sys.exit(0)
per_image = {}
for k, _ in ARMS: per_image[k] = {r["image"]: r for r in csv.DictReader(open(ROOT / f"results/ablation_runs/{k}/per_image.csv"))}
fig, axes = plt.subplots(2 * len(EX), 1 + len(ARMS), figsize=(2.9 * (1 + len(ARMS)), 2.95 * 2 * len(EX)))
models = {}
for k, _ in ARMS:
    path = [p for p in ckpt(k) if "partial" not in str(p)][0]; models[k], _ = load_checkpoint(path, soft_quantize, dev)
for e, idx in enumerate(EX):
    p = test_paths[idx]; x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)[None].to(dev)
    zoom = (slice(96, 160), slice(96, 160))
    show = lambda ax, t, title: (ax.imshow(t.permute(1, 2, 0).clamp(0, 1).cpu().numpy()[zoom] if "zoom" in title else t.permute(1, 2, 0).clamp(0, 1).cpu().numpy(), interpolation="nearest"), ax.axis("off"))
    axes[2 * e, 0].imshow(x[0].permute(1, 2, 0).cpu().numpy()); axes[2 * e, 0].set_title(f"Original (test #{idx})", fontsize=9); axes[2 * e, 0].axis("off")
    axes[2 * e + 1, 0].imshow(x[0].permute(1, 2, 0).cpu().numpy()[zoom], interpolation="nearest"); axes[2 * e + 1, 0].set_title("zoom 64×64 px", fontsize=9); axes[2 * e + 1, 0].axis("off")
    for c, (k, lab) in enumerate(ARMS, start=1):
        with torch.no_grad(): rec = models[k](x)["reconstruction"][0]
        r = per_image[k][p.name]; bpp = 8 * int(r["bytes_best"]) / int(r["pixels"])
        axes[2 * e, c].imshow(rec.permute(1, 2, 0).clamp(0, 1).cpu().numpy()); axes[2 * e, c].set_title(f"{lab}\n{bpp:.2f} bpp | {float(r['psnr']):.1f} dB", fontsize=9); axes[2 * e, c].axis("off")
        axes[2 * e + 1, c].imshow(rec.permute(1, 2, 0).clamp(0, 1).cpu().numpy()[zoom], interpolation="nearest"); axes[2 * e + 1, c].axis("off")
fig.suptitle("Decoded reconstructions from each ablation arm (same two test images; bpp and PSNR are for that image)", fontsize=11.5)
fig.tight_layout(); fig.savefig(OUT / "recon_examples.png", dpi=130); plt.close(fig)
print("wrote:", *sorted(p.name for p in OUT.iterdir()), sep="\n  ")
