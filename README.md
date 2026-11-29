# ConvRML-Uncertainty

Uncertainty quantification for lensless imaging reconstruction. Four methods built on a shared ConvNeXt-Tiny backbone.

| Path | What it does |
| --- | --- |
| `ConvNeXt/backbone.py` | Shared encoder + decoder; ConvNeXt-Tiny with optional FiLM conditioning |
| `models/` | One file per method: `qutcc.py`, `im2im.py`, `ensemble.py`, `mcdropout.py`, `common.py` |
| `dataloader.py` | Manifest-driven dataset loader; supports PNG/TIFF/JPEG and MIRFLICKR `.npy` |
| `train.py` | Training entry point for all four models; also handles ensemble member jobs |
| `calibration/calibration_run.py` | Fits and evaluates calibration for a given checkpoint |
| `calibration/global_grid.py` | Empirical grid search calibrator (ensemble, MC dropout) |
| `calibration/calibration.py` | QUTCC quantile search and Im2im calibration |
| `calibration/krcps_optimization.py` | Spatial offset optimization for Im2im K-RCPS |
| `weights/` | Pretrained checkpoints, calibration parameters, and test results |
| `archive/` | Previous implementations (private mirror) |

## Models

| Model | Output | Training loss |
| --- | --- | --- |
| QUTCC | One RGB quantile image for the supplied `q` | Pinball loss at a randomly sampled `q` per image |
| Im2im | Lower, center, and upper RGB images | Center MSE plus lower/upper pinball losses |
| Deep ensemble | Ten independent RGB mean/variance predictors | Mean Gaussian NLL across the ten members |
| MC dropout | Mean and variance from 50 stochastic passes | MSE |

**QUTCC:** `q` is embedded and injected via FiLM after encoder block normalizations and decoder batch normalizations.

**Deep ensemble:** 10 members, each trained independently on the same shuffled batch order per epoch (seed 777 + member index). Loss is mean NLL averaged across members and images.

**MC dropout:** dropout probability 0.1. The native interval variance includes an observation-noise term `2 * dataset_size * weight_decay / (1 − dropout_p)` (length scale 1, weight decay 1e-4). Training uses one stochastic pass per batch; inference and calibration use the mean of 50 passes. BatchNorm stays in eval mode during MC sampling.

**Training (all models):** 50 epochs, AdamW, physical batch size 10, 9-epoch linear warmup 1e-5 → 1e-4, cosine decay to 1e-9. Weight decay cosine-annealed 1e-4 → 0. Checkpoint selection: cumulative best validation SSIM, saved every 5 epochs.

## Calibration

All methods target 90% coverage (α=0.1). Calibration and test splits are independent.

| Model | Method | Fitted parameter |
| --- | --- | --- |
| QUTCC | Separate binary searches for the lower and upper tails | One pair of quantile inputs shared across test images |
| Im2im | K-RCPS + HB (δ=0.1) | Spatial additive offset map (per pixel, shared across RGB) |
| Deep ensemble | Empirical grid search (2,000 steps, multiplier ∈ [0, 50]) | One Gaussian interval multiplier |
| MC dropout | Empirical grid search (2,000 steps, multiplier ∈ [0, 50]) | One Gaussian interval multiplier |

QUTCC fits each endpoint on the held-out calibration split using 12 bisection steps. With `n` calibration images, each tail targets a miss fraction at most `(0.1 − 0.9/n)/2` across RGB pixel values. It then measures joint coverage using the fitted pair.

Im2im K-RCPS settings: 2 groups, 10 optimization images, 500 sampled spatial coordinates, initial expansion 0.5, step 0.002, 30-value gamma sweep [0.25, 0.75], 40 HB iterations.

<!-- calibration-results-20261118:start -->
### Results (MIRFLICKR, 3,000 calibration / 2,000 test images)

| Model | Selected epoch | Test SSIM | Calibration coverage | Test coverage | Mean width in [0,1] |
| --- | ---: | ---: | ---: | ---: | ---: |
| QUTCC | 49 | 0.8211 | 90.062% | 89.973% | 0.13013 |
| Im2im | 50 | 0.8215 | 91.070% | 90.895% | 0.11386 |
| Deep ensemble | 49 | 0.78541 | 90.519% | 90.309% | 0.13179 |
| MC dropout | 44 | 0.81662 | 90.056% | 90.076% | 0.10080 |

<!-- calibration-results-20261118:end -->

## Weights

Checkpoints are hosted in GitHub Releases; each model folder in [`weights/`](weights/) contains pointers and metadata only.

| File | Contents |
| --- | --- |
| `README.md` | Download link, selected epoch, fitted calibration value, usage code snippet |
| `calibration.pt` | Fitted calibration parameters (`torch.load`) |
| `calibration/parameters.pt` | Same, with full provenance (checkpoint + manifest SHA-256, run metadata) |
| `calibration/summary.json` | Calibration procedure, method-specific parameters, and measured coverage |
| `results.json` | Test-set metrics (PSNR, SSIM, LPIPS, coverage, mean width) and checkpoint SHA-256 |
| `files/NN.json` | Ordered tar download manifest with per-file SHA-256 and byte count |
| `training-archive.md` | Training run notes and checkpoint history |

[`weights/README.md`](weights/README.md) has the full table of fitted parameters and coverage across all models and datasets.

## Attribution

Backbone adapts [Meta's ConvNeXt](https://github.com/facebookresearch/ConvNeXt); decoder adapts [Lensless Imaging Transformer](https://github.com/BobPXX/Lensless_Imaging_Transformer).
