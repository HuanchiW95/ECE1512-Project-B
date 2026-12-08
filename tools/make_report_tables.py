"""Generate the LaTeX tables of the report from the saved result files (no numbers are typed by hand).
Usage: python -I tools/make_report_tables.py   -> report/tables/{restoration,ablation,bd_rate,matched}.tex"""
import csv, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "report/tables"; OUT.mkdir(parents=True, exist_ok=True)
VNAME = {"jpeg_444 (starter)": "4:4:4, std. Huffman (starter)", "jpeg_444_opt": "4:4:4, optimized Huffman", "jpeg_420": "4:2:0, std. Huffman",
         "jpeg_420_opt": "4:2:0, optimized Huffman", "jpeg_420_opt_prog": "4:2:0, optimized, progressive", "webp (reference)": "WebP (reference codec)"}


SHORT = {"jpeg_444 (starter)": "4:4:4 (starter)", "jpeg_444_opt": "4:4:4 opt.", "jpeg_420_opt": "4:2:0 opt.", "webp (reference)": "WebP"}


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


# ---- restoration (rows Q=10,15,20,25,30,40,50)
rows = list(csv.reader(open(ROOT / "jpeg_restoration_notebook/runs/results/metrics_table.csv")))[3:]
seen = {10: "\\checkmark", 20: "\\checkmark", 30: "\\checkmark", 40: "\\checkmark", 50: "\\checkmark"}
L = [r"\begin{tabular}{@{}rcccccccc@{}}", r"\toprule", r"$Q$ & seen & bpp & \multicolumn{2}{c}{JPEG} & \multicolumn{2}{c}{CNN+L1} & \multicolumn{2}{c}{gain}\\",
     r"& & (file) & PSNR & SSIM & PSNR & SSIM & dB & SSIM\\", r"\midrule"]
for r in rows:
    q = int(r[0]); b, pj, sj, pc, sc = map(float, r[1:6])
    L.append(f"{q} & {seen.get(q, '--')} & {b:.3f} & {pj:.2f} & {sj:.4f} & {pc:.2f} & {sc:.4f} & {pc - pj:+.2f} & {sc - sj:+.4f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]; write("restoration.tex", L)

# ---- ablations
rows = list(csv.DictReader(open(ROOT / "results/ablation/ablation_table.csv")))
L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r"group & arm & PSNR & SSIM & bpp & bpp & used\\", r"& & (dB) & & payload & +hdr & codewords\\", r"\midrule"]
last = None
for r in rows:
    g = r["group"].split(". ")[0]
    if last and g != last: L.append(r"\midrule")
    last = g
    arm = r["arm"].replace("λ", r"$\lambda$").replace("τ", r"$\tau$").replace("=1e-4", "=$10^{-4}$").replace("=1e-3", "=$10^{-3}$").replace("=1e-2", "=$10^{-2}$")
    L.append(f"{g} & {arm} & {float(r['psnr']):.2f} & {float(r['ssim']):.4f} & {float(r['bpp_payload']):.3f} & {float(r['bpp_with_header']):.3f} & {r['used_codewords']}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]; write("ablation.tex", L)

# ---- BD-rate
bd = list(csv.DictReader(open(ROOT / "results/fair/bd_rate.csv")))
get = lambda acct, v, m: next(x for x in bd if x["accounting"] == acct and x["jpeg_variant"] == v and x["metric"] == m)
L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"JPEG variant & \multicolumn{2}{c}{payload vs.\ scan} & \multicolumn{2}{c}{payload+hdr vs.\ file}\\",
     r"& PSNR & SSIM & PSNR & SSIM\\", r"\midrule"]
for v in VNAME:
    cells = []
    for acct in ("payload", "file"):
        for m in ("psnr", "ssim"):
            x = get(acct, v, m); cells.append(f"${float(x['bd_rate_pct']):.1f}$ \\scriptsize[{float(x['ci_lo']):.1f}, {float(x['ci_hi']):.1f}]")
    L.append(f"{VNAME[v]} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]; write("bd_rate.tex", L)

# ---- matched-bpp gains (file accounting) at three DNN operating points
mg = list(csv.DictReader(open(ROOT / "results/fair/matched_bpp_gain.csv")))
L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule", r"DNN arm & JPEG variant & bpp & DNN & JPEG & $\Delta$ & 95\% CI\\", r"\midrule"]
for arm, lab in (("lam1e-3", r"$\lambda{=}10^{-3}$"), ("baseline_s1512", r"baseline"), ("K512", r"$K{=}512$")):
    for v in ("jpeg_444 (starter)", "jpeg_444_opt", "jpeg_420_opt", "webp (reference)"):
        for m, fmt, un in (("psnr", "{:.2f}", " dB"), ("ssim", "{:.4f}", "")):
            x = next(y for y in mg if y["accounting"] == "file" and y["jpeg_variant"] == v and y["dnn_arm"] == arm and y["metric"] == m)
            if m == "psnr":
                first = f"{lab} & {SHORT[v]}"
            L.append(f"{first if m=='psnr' else ' & '} {'' if m=='psnr' else '(SSIM)'} & {float(x['dnn_bpp']):.3f} & {fmt.format(float(x['dnn_value']))} & {fmt.format(float(x['jpeg_at_same_bpp']))} & "
                     f"{float(x['delta']):+.{2 if m=='psnr' else 4}f}{un} & [{float(x['ci_lo']):+.{2 if m=='psnr' else 4}f}, {float(x['ci_hi']):+.{2 if m=='psnr' else 4}f}]\\\\")
    L.append(r"\midrule")
L[-1] = r"\bottomrule"; L.append(r"\end{tabular}"); write("matched.tex", L)
print("wrote", sorted(p.name for p in OUT.iterdir()))
