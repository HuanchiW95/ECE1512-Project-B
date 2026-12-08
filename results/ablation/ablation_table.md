| group | arm | K | λ | PSNR (dB) | SSIM | bpp (payload) | bpp (+header) | est. bpp | codewords used |
|---|---|---|---|---|---|---|---|---|---|
| A. rate weight lambda | λ=0 | 256 | 0 | 34.55 | 0.9534 | 1.325 | 1.343 | 2.00 | 223 |
| A. rate weight lambda | λ=1e-4 | 256 | 0.0001 | 34.54 | 0.9523 | 1.260 | 1.277 | 1.71 | 212 |
| A. rate weight lambda | λ=1e-3 | 256 | 0.001 | 32.49 | 0.9329 | 0.840 | 0.857 | 1.20 | 177 |
| A. rate weight lambda | λ=1e-2 | 256 | 0.01 | 27.24 | 0.8607 | 0.376 | 0.394 | 0.65 | 64 |
| B. codebook size K | K=64 | 64 | 0.0001 | 32.66 | 0.9361 | 0.946 | 0.964 | 1.28 | 56 |
| B. codebook size K | K=128 | 128 | 0.0001 | 33.72 | 0.9465 | 1.152 | 1.170 | 1.53 | 119 |
| B. codebook size K | K=256 | 256 | 0.0001 | 34.54 | 0.9523 | 1.260 | 1.277 | 1.71 | 212 |
| B. codebook size K | K=512 | 512 | 0.0001 | 35.01 | 0.9570 | 1.402 | 1.420 | 1.86 | 368 |
| C. quantization strategy | straight-through, τ annealed (baseline) | 256 | 0.0001 | 34.54 | 0.9523 | 1.260 | 1.277 | 1.71 | 212 |
| C. quantization strategy | soft-only forward | 256 | 0.0001 | 27.67 | 0.8450 | 0.962 | 0.980 | 1.97 | 217 |
| C. quantization strategy | fixed τ (no annealing) | 256 | 0.0001 | 34.13 | 0.9503 | 1.201 | 1.218 | 1.64 | 199 |
| C. quantization strategy | no relaxation (hard one-hot rate) | 256 | 0.0001 | 34.55 | 0.9534 | 1.325 | 1.343 | 1.78 | 223 |

Baseline over 3 training seeds (1512-1514): PSNR 34.491 ± 0.053 dB, SSIM 0.9524 ± 0.0003, payload 1.2480 ± 0.0101 bpp (mean ± sample sd, n=3).
