# ECE1512 Project B: from JPEG restoration to DNN-based image compression

Huanchi Wang and Zihang Huang. Report: submitted separately as a PDF (not part of this repository). Code checklist: [`CODE_CHECKLIST.md`](CODE_CHECKLIST.md).

Two parts, one dataset (ADP histopathology patches, 272x272 RGB, 12,616 / 1,576 / 1,576 train / val / test):

1. **Restoration.** A 29.5k-parameter residual CNN (L1 loss) repairs JPEG-decoded images. The bitrate does not change (same JPEG bytes).
2. **Compression.** A small RDVQ-style codec (codebook of K vectors, hard indices for coding, softmax relaxation for the rate term). Rates are *measured bytes* of a real bitstream, decoded and checked. Compared fairly against JPEG variants and WebP.

## Results (all on the 1,576 test images)

Restoration (centre 256x256 crops, 4:4:4 JPEG; Q = 15, 25 were not seen in training):

| Q | file bpp | JPEG PSNR / SSIM | CNN+L1 PSNR / SSIM |
|---|---|---|---|
| 10 | 0.600 | 26.37 / 0.7708 | 28.61 / 0.8406 |
| 15 | 0.747 | 27.85 / 0.8121 | 30.25 / 0.8764 |
| 20 | 0.879 | 28.87 / 0.8378 | 31.29 / 0.8956 |
| 25 | 1.004 | 29.64 / 0.8553 | 32.02 / 0.9075 |
| 30 | 1.119 | 30.24 / 0.8681 | 32.56 / 0.9154 |
| 40 | 1.319 | 31.13 / 0.8857 | 33.29 / 0.9252 |
| 50 | 1.507 | 31.84 / 0.8985 | 33.80 / 0.9313 |

Compression ablations (whole 272x272 images, payload bpp = measured entropy-coded bytes; header 163.7 B mean is excluded, "+hdr" adds it):

| arm | PSNR (dB) | SSIM | bpp | +hdr |
|---|---|---|---|---|
| baseline (K=256, lambda=1e-4, straight-through, annealed tau; seed 1512) | 34.54 | 0.9523 | 1.260 | 1.277 |
| baseline, 3 seeds (1512-1514) | 34.49 +/- 0.05 | 0.9524 +/- 0.0003 | 1.248 +/- 0.010 | |
| lambda = 0 | 34.55 | 0.9534 | 1.325 | 1.343 |
| lambda = 1e-3 | 32.49 | 0.9329 | 0.840 | 0.857 |
| lambda = 1e-2 | 27.24 | 0.8607 | 0.376 | 0.394 |
| K = 64 / 128 / 512 | 32.66 / 33.72 / 35.01 | 0.936 / 0.947 / 0.957 | 0.946 / 1.152 / 1.402 | |
| soft-only forward | 27.67 | 0.8450 | 0.962 | 0.980 |
| fixed tau | 34.13 | 0.9503 | 1.201 | 1.218 |
| no relaxation (= lambda 0) | 34.55 | 0.9534 | 1.325 | 1.343 |

Fair comparison with JPEG/WebP (`results/fair/`): Bjontegaard-style delta rate of the learned codec, negative = fewer bits at equal quality, 95 % bootstrap intervals over images in `results/fair/bd_rate.csv` and the submitted PDF report (Table V): roughly -40 to -48 % (PSNR) and -56 to -61 % (SSIM) against JPEG variants, -27 to -29 % / -41 to -43 % against WebP. **Read the limitations in the submitted PDF report first** (crop-level splits share source slides, in-domain data, single seed for most arms, small single-scale model).

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt          # pinned versions; torch 2.15, Pillow 13.0.0
```

Apple GPU (MPS), CUDA or CPU are auto-detected. The runs here used an Apple M-series GPU.

## Data

Dataset: <https://huggingface.co/datasets/LeonYe/ADPPatches> (the `data_1um_bicubic` archive of the course handout, 2,124,647,176 bytes). SHA-256 of the archive we used:
`219249b42106a7566711e8b4401018d0db61ca27743924093115382e44a670cd`.
Unzip so that `data_1um_bicubic/{train,val,test}/*.png` sits at the repository root (it is git-ignored and not redistributed). Check it with

```bash
python -I tools/dataset_audit.py data_1um_bicubic results/dataset_audit.json   # 12,616/1,576/1,576, all 272x272 RGB; source-image overlap
```

## Reproduce

All commands run from the repository root.

```bash
# 0. metric unit tests (from-scratch PSNR/SSIM vs torchmetrics, CPU and MPS)
python -I tests/test_iqa.py             # prints one PASS line per device (cpu, mps)

# 1. Restoration: open jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb from its own folder and Run All
#    (MODE="full", seed 42; ~1 min/epoch, 40 epochs).  TRAIN_MODELS=0 re-evaluates the saved best.pt only.
#    Outputs: jpeg_restoration_notebook/runs/results/{metrics_table.csv, gains_over_jpeg.csv, *.png}

#    Report extras: Fig. 1 and the per-image-gain claim
python -I tools/q_ladder_demo.py 200 jpeg_restoration_notebook/runs/results/explainer_q_ladder.png
python -I tools/gain_vs_content.py jpeg_restoration_notebook/runs/results/per_image_gain.csv

# 2. Compression baseline: open dnn_compression_notebook/DNN_Compression_Student.ipynb from its folder and Run All
#    (MODE="baseline_full", SEED=1512; ~23 min on the Apple GPU).  Writes runs/solution_baseline_full_*/ incl.
#    best_arithmetic.pt (context tables fitted on training images only), test_metrics.json, jpeg_comparison/

# 3. Ablation arms (12 trainings/evaluations, 3 in parallel, ~30-37 min each; baseline_s1512 re-evaluates the notebook checkpoint)
bash tools/run_ablations.sh 3           # raw outputs in runs_ablation/ (git-ignored); per-arm summaries copied to results/ablation_runs/
python -I tools/make_ablation_report.py                      # -> results/ablation/{ablation_table.csv, *.png}
#   (recon_examples.png needs the raw arm checkpoints from step 3; without them it is skipped and the committed figure is kept)
python -I tools/entropy_coder_study.py dnn_compression_notebook/runs/solution_baseline_full_*/best_arithmetic.pt results/ablation/entropy_coder_study.json 4

# 4. Fair comparison with JPEG variants and WebP (all 1,576 images, ~7 min on an Apple GPU)
python -I tools/jpeg_variants.py                             # -> results/fair/jpeg_variants.npz, jpeg_curves.json
python -I tools/fair_comparison.py                           # -> matched_bpp_gain.csv, bd_rate.csv, rd_fair_{psnr,ssim}.png
python -I tools/fair_qualitative.py 200 600                  # -> qual_idx200.png, qual_idx600.png (matched entropy-coded bytes)

# 5. LaTeX tables used in the report (written to report/tables/, which is git-ignored; the report itself is not in this repository)
python -I tools/make_report_tables.py
```

## Layout

| Path | Content |
|---|---|
| `iqa.py`, `tests/` | from-scratch per-image PSNR and SSIM (valid-window Gaussian SSIM) and their tests |
| `jpeg_restoration_notebook/` | restoration notebook and helpers (`model.py`, `train.py`, `evaluate.py`, ...), `runs/results/` figures and tables |
| `dnn_compression_notebook/` | compression notebook and helpers (`model.py`, `engine.py`, `codec.py`, `arithmetic.py`, `entropy_context.py`, ...). `soft_quantize` (TODO 2A-2C) is implemented in the notebook |
| `tools/` | ablation runner, JPEG-variant sweep, fair comparison, entropy-coder study, figure/table generators |
| `results/` | `ablation/`, `ablation_runs/` (per-arm summaries and per-image CSVs), `fair/`, `dataset_audit.json` |

## Rate accounting (short version; details in the submitted PDF report)

* DNN **payload** = measured bytes of the entropy-coded index stream (best of fixed / zlib / left-context / up-context arithmetic coding, per image). The container header (163.7 B mean, contains a model fingerprint) is reported separately. The shared decoder and codebook (195,987 parameters) are in neither number.
* JPEG **scan bytes** = entropy-coded data only; **file bytes** = everything. The report compares *payload vs scan* and *payload+header vs file*, never mixed.
* bpp = 8 x bytes / (272 x 272 x images), summed over the test set.

## Additional reproducibility-checklist details (not in the PDF report)

Answers to items of the ML Reproducibility Checklist (v2.0) that the report does not spell out.

* **Assumptions.** Test images are assumed to come from the same distribution as the training images (slide leakage makes this easier than a held-out-slide test). The decoder, codebook and entropy-coder tables are assumed shared by sender and receiver. bpp is computed over the 272x272 pixels of each image.
* **Complexity.** Both transforms are convolutional, so cost grows linearly with the number of pixels; the nearest-codeword search needs K*d = 256*16 = 4,096 multiply-adds per cell. Parameters: 29,507 (restoration), 195,987 (compression). Training time: about 1 min/epoch (restoration); 1,397 s (compression baseline), 1,817-2,212 s (other arms). Encode/decode latency was not measured.
* **Theoretical claims.** None are made. The limit tau -> 0 and the equivalence of the "no relaxation" arm with lambda = 0 are informal or hold by construction.
* **Excluded data and preprocessing.** No image was excluded: all 12,616 / 1,576 / 1,576 images are used (`tools/dataset_audit.py`). Pixels are scaled to [0, 1]. The first 400 validation images select the compression checkpoint.
* **Pre-trained models.** `jpeg_restoration_notebook/runs/spatial_only/best.pt` (0.12 MB) and the compression baseline `best_arithmetic.pt` (1.3 MB) are committed. The other ablation arms' checkpoints are not; `tools/run_ablations.sh` regenerates them (about 30-37 min each on an Apple GPU).
* **Number of runs.** One restoration training run (single seed 42, so only the per-image spread is reported for it). 12 compression arms: 11 trained with `tools/ablate.py` plus the notebook-trained baseline (seed 1512; `baseline_s1512` re-evaluates that checkpoint). The test set is evaluated once per arm.
* **Hyper-parameter ranges.** lambda in {0, 1e-4, 1e-3, 1e-2} and K in {64, 128, 256, 512}; the checkpoint with the lowest validation loss is kept.

## Who did what

Huanchi Wang: RDVQ section, learned-compression literature (learned compression, ELIC, RDVQ), ablation A (rate weight), LaTeX report and reproducibility appendix. Zihang Huang: restoration section, JPEG / Ballé / Minnen literature, fair JPEG comparison, ablations B and C (codebook size, quantization strategy), README and code checklist. Each author reviewed the other's sections.

Use of AI assistance (Claude, Anthropic): see the Contributions appendix of the submitted PDF report.

## Clean-checkout verification (fresh clone, fresh virtualenv, 2026-12-03)

Re-run and compared with the committed files: `tests/test_iqa.py` (passes on CPU and MPS); the restoration notebook with `TRAIN_MODELS=0` (no error cells; tables identical); `tools/ablate.py --eval-ckpt` on the baseline checkpoint (34.543 dB, 0.9523, 1.2596 bpp, 212 codewords, 99 real-bitstream decodes verified; identical); `tools/jpeg_variants.py` (all 12 result arrays bit-identical); `tools/fair_comparison.py`, `tools/fair_qualitative.py`, `tools/make_report_tables.py`, `tools/gain_vs_content.py` (outputs identical); the report compiled. **Not re-run from scratch:** training of the restoration model, the compression baseline and the ablation arms (they take 0.5-1 hour each; training is not bit-reproducible, so a re-run gives slightly different numbers).

## Known issues

* The restoration notebook output was produced with `TRAIN_MODELS=0` (re-evaluation of the saved checkpoint); the per-epoch training output of the original run is therefore not shown in the notebook, but `runs/spatial_only/history.json` has the curves.
* Splits are by crop and share source slides across train/val/test; no held-out-slide experiment was run.
* MPS and CPU SSIM agree to about 2e-5 on the JPEG sweep (batched on MPS); training is not bit-reproducible across machines.
