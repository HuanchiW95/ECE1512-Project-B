"""Fair DNN-vs-JPEG comparison on the whole 272x272 test images (1,576), using measured bytes for both codecs.

Reads results/fair/jpeg_variants.npz (tools/jpeg_variants.py) and results/ablation_runs/*/per_image.csv (tools/ablate.py).
Two rate accountings (both reported, never mixed):
  payload : DNN entropy-coded payload bytes   vs  JPEG entropy-coded scan bytes        (headers / tables on neither side)
  file    : DNN payload + mean 163.7 B header vs  JPEG complete file bytes             (everything a decoder is handed, except the
            shared DNN decoder weights, which a JPEG decoder has built in)
Outputs (results/fair/): matched_bpp_gain.csv, bd_rate.csv, rd_fair_{psnr,ssim}.png, summary.json
"""
import csv, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
import numpy as np

OUT = ROOT / "results/fair"
PX = 272 * 272
HEADER = 163.72727272727272                     # mean ECV header bytes (summary.json of every arm; model_id hash included)
ARMS = ["lam1e-2", "lam1e-3", "lam0", "baseline_s1512", "K64", "K128", "K512"]
RATE_GRID = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
NB = 500
rng = np.random.default_rng(1512)


def load():
    z = np.load(OUT / "jpeg_variants.npz")
    names = [str(n) for n in z["names"]]
    jpeg = {k.split("|")[0]: (z[k.split("|")[0] + "|q"], z[k]) for k in z.files if k.endswith("|data")}
    dnn = {}
    for arm in ARMS:
        rows = {r["image"]: r for r in csv.DictReader(open(ROOT / f"results/ablation_runs/{arm}/per_image.csv"))}
        assert set(rows) == set(names), arm
        dnn[arm] = np.array([[float(rows[n]["bytes_best"]), float(rows[n]["psnr"]), float(rows[n]["ssim"])] for n in names])
    return names, jpeg, dnn


def jpeg_curve(data, idx, acct):
    a = data[idx]                                              # [n, Q, 4]
    col = 1 if acct == "payload" else 0
    return np.stack([8 * a[:, :, col].sum(0) / (PX * len(idx)), a[:, :, 2].mean(0), a[:, :, 3].mean(0)], 1)   # [Q, (bpp, psnr, ssim)]


def dnn_point(d, idx, acct):
    extra = 0.0 if acct == "payload" else HEADER
    return np.array([8 * (d[idx, 0].sum() + extra * len(idx)) / (PX * len(idx)), d[idx, 1].mean(), d[idx, 2].mean()])


def pareto(pts, m):                                         # pts: dict arm -> (bpp, psnr, ssim); keep arms not dominated on (bpp, metric m)
    keep = []
    for a, p in pts.items():
        if not any(q[0] <= p[0] and q[m] >= p[m] and (q[0] < p[0] or q[m] > p[m]) for b, q in pts.items() if b != a):
            keep.append(a)
    return sorted(keep, key=lambda a: pts[a][0])


def interp_metric_at_rate(curve, m, bpp):                    # JPEG metric at a given bpp (piecewise linear in log-rate)
    o = np.argsort(curve[:, 0]); x = np.log(curve[o, 0]); y = curve[o, m]
    return np.interp(np.log(bpp), x, y, left=np.nan, right=np.nan)


def bd_rate(dnn_pts, jcurve, m):
    """Bjontegaard-style delta-rate (%): mean over the overlapping quality range of log(rate_DNN / rate_JPEG).  Negative = DNN needs fewer bits.
    Piecewise-linear log-rate vs quality (no scipy; the curves are dense enough); only the overlap is used, never extrapolated."""
    d = dnn_pts[np.argsort(dnn_pts[:, m])]; j = jcurve[np.argsort(jcurve[:, m])]
    lo, hi = max(d[0, m], j[0, m]), min(d[-1, m], j[-1, m])
    if hi <= lo or len(d) < 2: return np.nan
    g = np.linspace(lo, hi, 400)
    ld = np.interp(g, d[:, m], np.log(d[:, 0])); lj = np.interp(g, j[:, m], np.log(j[:, 0]))
    return 100 * (np.exp((ld - lj).mean()) - 1)


def main():
    names, jpeg, dnn = load()
    n = len(names); allidx = np.arange(n)
    res = dict(images=n, header_bytes=HEADER)
    mrows, brows = [], []
    summary = {}
    for acct in ("payload", "file"):
        pts = {a: dnn_point(dnn[a], allidx, acct) for a in ARMS}
        front = {m: pareto(pts, m) for m in (1, 2)}
        summary[acct] = dict(dnn_points={a: pts[a].tolist() for a in ARMS}, frontier_psnr=front[1], frontier_ssim=front[2])
        # --- matched-bpp gain at the DNN operating points (+ bootstrap)
        boots = rng.integers(0, n, (NB, n))
        for v, (qs, data) in jpeg.items():
            for a in ARMS:
                for m, mn in ((1, "psnr"), (2, "ssim")):
                    p = pts[a]; jm = interp_metric_at_rate(jpeg_curve(data, allidx, acct), m, p[0])
                    bs = []
                    for b in boots[:200]:
                        pb = dnn_point(dnn[a], b, acct); jb = interp_metric_at_rate(jpeg_curve(data, b, acct), m, pb[0])
                        bs.append(pb[m] - jb)
                    bs = np.array(bs)
                    mrows.append(dict(accounting=acct, jpeg_variant=v, dnn_arm=a, metric=mn, dnn_bpp=round(p[0], 4), dnn_value=round(p[m], 4),
                                      jpeg_at_same_bpp=None if np.isnan(jm) else round(float(jm), 4),
                                      delta=None if np.isnan(jm) else round(float(p[m] - jm), 4),
                                      ci_lo=None if np.isnan(jm) else round(float(np.nanpercentile(bs, 2.5)), 4),
                                      ci_hi=None if np.isnan(jm) else round(float(np.nanpercentile(bs, 97.5)), 4)))
        # --- BD-rate with bootstrap CIs over images
        for v, (qs, data) in jpeg.items():
            for m, mn in ((1, "psnr"), (2, "ssim")):
                fr = front[m]
                point = bd_rate(np.array([pts[a] for a in fr]), jpeg_curve(data, allidx, acct), m)
                bs = []
                for b in boots:
                    pb = np.array([dnn_point(dnn[a], b, acct) for a in fr])
                    bs.append(bd_rate(pb, jpeg_curve(data, b, acct), m))
                bs = np.array(bs)
                brows.append(dict(accounting=acct, jpeg_variant=v, metric=mn, frontier="+".join(fr), bd_rate_pct=round(float(point), 2),
                                  ci_lo=round(float(np.nanpercentile(bs, 2.5)), 2), ci_hi=round(float(np.nanpercentile(bs, 97.5)), 2),
                                  n_boot_valid=int(np.isfinite(bs).sum())))
    for name, rows in (("matched_bpp_gain.csv", mrows), ("bd_rate.csv", brows)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    plot(names, jpeg, dnn, summary)
    for r in brows:
        print(r["accounting"], r["jpeg_variant"], r["metric"], r["bd_rate_pct"], (r["ci_lo"], r["ci_hi"]))


def plot(names, jpeg, dnn, summary):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    allidx = np.arange(len(names))
    INK, MUTE, GRID = "#1f2328", "#8a919a", "#e3e6ea"
    BLUE, ORANGE = "#2a6fbb", "#d9622b"
    style = {"jpeg_444 (starter)": (MUTE, "--", "JPEG 4:4:4 (starter default)"), "jpeg_444_opt": ("#b5bbc3", "-", None),
             "jpeg_420": ("#b5bbc3", "-", None), "jpeg_420_opt": (BLUE, "-", "JPEG 4:2:0 + optimized Huffman"),
             "jpeg_420_opt_prog": ("#7fa6d3", "-", "JPEG 4:2:0 optimized, progressive"), "webp (reference)": ("#b5bbc3", ":", "WebP (reference)")}
    LABEL = {"jpeg_444 (starter)": ("JPEG 4:4:4 (starter)", -1.5), "jpeg_420_opt": ("JPEG 4:2:0 opt.", -1), "webp (reference)": ("WebP", 0), "jpeg_444_opt": ("JPEG 4:4:4 opt.", 1.5)}
    for m, mn, lab in ((1, "psnr", "PSNR (dB)"), (2, "ssim", "SSIM")):
        fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
        for ax, acct, ttl in zip(axs, ("payload", "file"), ("Payload vs scan bytes (headers on neither side)", "DNN payload + header vs complete JPEG file")):
            for v, (qs, data) in jpeg.items():
                c = jpeg_curve(data, allidx, acct); col, ls, tag = style[v]
                ax.plot(c[:, 0], c[:, m], ls, color=col, lw=1.6 if tag else 1.0, zorder=2)
                if v in LABEL:                                   # direct label at the curve end
                    o = np.argsort(c[:, 0]); ax.text(c[o[-1], 0] + 0.05, c[o[-1], m] + LABEL[v][1] * (0.01 if m == 2 else 0.25), LABEL[v][0],
                                                     color=INK, fontsize=8, va="center")
            fr = summary[acct]["frontier_" + mn]; pts = summary[acct]["dnn_points"]
            xs = [pts[a][0] for a in fr]; ys = [pts[a][m] for a in fr]
            ax.plot(xs, ys, "-o", color=ORANGE, lw=2, ms=6, zorder=4, mfc=ORANGE, mec="white")
            for a in pts:
                if a not in fr: ax.plot(pts[a][0], pts[a][m], "o", color=ORANGE, alpha=.35, ms=5, zorder=3)
            x0, y0, ha, va = (0.03, 0.97, "left", "top") if m == 1 else (0.97, 0.06, "right", "bottom")
            ax.text(x0, y0, f"learned VQ codec\n({len(fr)} trained arms, measured bytes)", transform=ax.transAxes, ha=ha, va=va,
                    color=ORANGE, fontsize=8.5, fontweight="bold")           # SSIM panels: bottom right, the arms sit top left
            ax.set_title(ttl, fontsize=9.5, color=INK, loc="left"); ax.set_xlabel("bits per pixel (measured bytes)")
            ax.grid(color=GRID, lw=.7); ax.set_xlim(0, 3.7)
            for s in ("top", "right"): ax.spines[s].set_visible(False)
        axs[0].set_ylabel(lab)
        lo = 22 if m == 1 else 0.70
        axs[0].set_ylim(lo, None)
        fig.text(0.01, 0.005, "Orange: every trained arm that is not dominated in (bpp, quality). Gray/blue: JPEG variants (unlabeled light curves: 4:2:0 plain, 4:2:0 optimized progressive).", fontsize=7.5, color=MUTE)
        fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(OUT / f"rd_fair_{mn}.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
