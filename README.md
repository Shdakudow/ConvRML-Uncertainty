# ConvRML-Uncertainty

Four methods for uncertainty quantification in lensless image reconstruction. Choose the ConvNeXt encoder with `--model-size`.

| Encoder | Blocks per stage | Channels per stage | Training option | Source |
| --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 3, 3, 9, 3 | 96, 192, 384, 768 | `--model-size tiny` (default) | [convnext-tiny](https://github.com/Shdakudow/ConvRML-Uncertainty/tree/convnext-tiny) |
| ConvNeXt-Small | 3, 3, 27, 3 | 96, 192, 384, 768 | `--model-size small` | [Small run](experiments/mirflickr_small/) |
| ConvNeXt-Base | 3, 3, 27, 3 | 128, 256, 512, 1024 | `--model-size base` | [Base run](experiments/mirflickr_base/) |
| ConvNeXt-XLarge | 3, 3, 27, 3 | 256, 512, 1024, 2048 | `--model-size xlarge` | [XLarge run](experiments/mirflickr_xlarge/) |

Small adds 18 blocks to Tiny’s third stage. Base keeps Small’s depth and widens all four stages. The decoder concatenates the stage outputs, so its first convolution receives 1,440 channels for Tiny and Small, 1,920 for Base and 3,840 for XLarge. QUTCC sizes each FiLM projection to the corresponding block.

| Path | What it does |
| --- | --- |
| `ConvNeXt/backbone.py` | Tiny, Small, Base and XLarge encoders with a shared decoder design |
| `models/` | Model definitions, training losses and checkpoint loading |
| `dataloader.py` | Manifest-driven dataset loader; supports PNG/TIFF/JPEG and MIRFLICKR `.npy` |
| `train.py` | Training entry point for all four models |
| `select_ensemble.py` | Selects the best joint epoch after training ten MSE members separately |
| `calibration/` | Fits and evaluates calibration for a given checkpoint |
| `evaluation/` | Per-image AUSE, Spearman/Pearson, Gaussian smoothing, coverage and raw interval width. [Usage](evaluation/README.md) |
| `weights/` | Pretrained checkpoints, calibration parameters, and test results |

## Models

| Model | Output | Training loss |
| --- | --- | --- |
| QUTCC | One RGB quantile image for the supplied `q` | Pinball loss at a randomly sampled `q` per image |
| Im2im | Lower, center, and upper RGB images | Center MSE plus lower/upper pinball losses |
| Deep ensemble | Mean and population variance across ten RGB reconstructions | MSE per member |
| MC dropout | Mean and variance from 50 stochastic passes | MSE |

**QUTCC** embeds the scalar quantile `q` and applies FiLM after encoder block normalizations and decoder batch normalizations.

**Deep ensemble** members see batches in independent orders. Use `ensemble_mse` for the backbone comparison. The Gaussian negative log-likelihood variant remains available as `ensemble_nll` or its original identifier `ensemble`.

**MC dropout** uses one stochastic training pass per batch with dropout probability 0.1. At inference, 50 passes with dropout active and BatchNorm frozen give the mean and population variance. Standalone `bounds()` now uses the same variance as grid calibration. The previous standalone implementation added an observation-noise term.

**DPS-LM** is a standalone reconstruction sampler. Run one posterior draw using a measurement, the measured PSF, and the unconditional 256×256 ImageNet ADM checkpoint:

```sh
python models/dps_lm.py --model 256x256_diffusion_uncond.pt --measurement capture.tiff --psf psf.tiff --output recon.png
```

For repeated draws, import `load_prior`, `prepare`, and `draw` from `models.dps_lm` to reuse the prior and optical operator.

## Training and checkpoint selection

Use Python 3.11 and install the dependencies with `pip install -r requirements.txt`. Use the same split manifest for all four supported sizes and separate output folders for each run.

```sh
python train.py --model qutcc --model-size tiny --manifest mirflickr_split.json --output runs/tiny/qutcc
python train.py --model qutcc --model-size small --manifest mirflickr_split.json --output runs/small/qutcc
```

Replace `qutcc` in the model name and output path with `im2im`, `mcdropout` or `ensemble_mse` to train another method. The standard run uses 50 epochs, seed 777, batches of 10 and AdamW. The learning rate rises from 1e-5 to 1e-4 over nine epochs, then follows a cosine decay to 1e-9. Weight decay decreases from 1e-4 to zero.

Every five epochs, training saves the checkpoint with the highest validation SSIM so far. Use `--resume <run>/latest.pt` to continue. Training reads the encoder size from the checkpoint and rejects a conflicting option. Checkpoints without `model_size` use Tiny.

### Five-stage MIRFLICKR experiment

See the [five-stage Im2im and QUTCC scripts](experiments/mirflickr_five_stage/) for the custom encoder and wider decoder that superseded the XLarge training jobs.

### MIRFLICKR XLarge comparison

Train Im2im (367,401,664 parameters) or QUTCC (405,746,368 parameters) from scratch with the original MIRFLICKR split. Both use 50 epochs, batch size 10 and validation SSIM for checkpoint selection.

```sh
python train.py --model im2im --model-size xlarge --manifest mirflickr_split.json --output runs/xlarge/im2im
python train.py --model qutcc --model-size xlarge --manifest mirflickr_split.json --output runs/xlarge/qutcc
```

The [Unicorn run files](experiments/mirflickr_xlarge/) reproduce the submitted training loop, five-minute recovery checkpoints and calibration. The evaluator compares each method with its Tiny, Small and Base results on the same 2,000 test images.

### MIRFLICKR Base comparison

See the [submitted Base scripts](experiments/mirflickr_base/) for checkpoint recovery, calibration and per-image evaluation.

Train QUTCC (117,798,464 parameters) and Im2im (97,971,008 parameters) from scratch on the same 17,999 training pairs as Tiny and Small. Use 2,000 images for checkpoint selection, 3,000 for calibration and 2,000 for held-out testing. Keep the original 270 × 480 resolution and the training schedule above.

```sh
python train.py --model qutcc --model-size base --manifest mirflickr_split.json --output runs/base/qutcc
python train.py --model im2im --model-size base --manifest mirflickr_split.json --output runs/base/im2im
```

After training, fit each selected checkpoint on the calibration split. Use the five-group empirical Im2im fit for the size comparison.

```sh
python -m calibration.calibration_run --manifest mirflickr_split.json \
  --checkpoint runs/base/qutcc/best_through_epoch_050.pt --output runs/base/qutcc/calibration
python -m calibration.calibration_run --manifest mirflickr_split.json --mirflickr-k5 \
  --checkpoint runs/base/im2im/best_through_epoch_050.pt --output runs/base/im2im/calibration
```

See [MIRFLICKR diagnostics](evaluation/README.md#mirflickr-uncertainty-failures) to compute patch correlations and width-stratified miss rates using these fitted parameters.

### Parallel MSE ensemble

For the Small comparison, run the first command once per member in a SLURM array with indices 0–9. Run the second command once after all ten members finish. Each worker saves a snapshot every epoch. Allow about 115 GB for the 500 Small snapshots alone.

```sh
python train.py --model ensemble_mse --model-size small --ensemble-member "$SLURM_ARRAY_TASK_ID" \
  --manifest mirflickr_split.json --output runs/small/ensemble_mse
python select_ensemble.py --manifest mirflickr_split.json --output runs/small/ensemble_mse
```

The selector compares the ten-member mean at every epoch by validation SSIM. All ten members in `best_through_epoch_050.pt` come from the same winning epoch.

## Calibration

All methods target 90% coverage (α=0.1). Calibration and test splits are independent.

| Model | Method | Fitted parameter |
| --- | --- | --- |
| QUTCC | Separate binary searches for the lower and upper tails | One pair of quantile inputs shared across test images |
| Im2im | K-RCPS + HB (δ=0.1) | Spatial additive offset map (per pixel, shared across RGB) |
| Deep ensemble | Empirical grid search (2,000 points, multiplier ∈ [0, 50]) | One Gaussian interval multiplier |
| MC dropout | Empirical grid search (2,000 points, multiplier ∈ [0, 50]) | One Gaussian interval multiplier |

QUTCC fits each endpoint on the held-out calibration split using 12 bisection steps. With `n` calibration images, each tail targets a miss fraction at most `(0.1 − 0.9/n)/2` across RGB pixel values. It then measures joint coverage using the fitted pair.

Default Im2im K-RCPS settings include 2 groups, 10 optimization images, 500 sampled spatial coordinates, initial expansion 0.5, step 0.002, 30-value gamma sweep [0.25, 0.75], 40 HB iterations.

Calibrate each selected checkpoint separately. The runner reads the encoder size automatically and writes `parameters.pt` and `summary.json`.

```sh
python -m calibration.calibration_run --manifest mirflickr_split.json \
  --checkpoint runs/small/qutcc/best_through_epoch_050.pt --output runs/small/qutcc/calibration
```

For the **MIRFLICKR Im2im backbone comparison**, add `--mirflickr-k5` for all four supported sizes. Keep the original calibration image order. The fit reuses only the indices from the released Im2im split. Ten images determine five spatial groups and relative interval scales. The remaining 2,990 images set a common multiplier targeting 90% empirical coverage. This comparison has no Hoeffding–Bentkus guarantee. The table below uses the original two-group Im2im calibration.

<!-- calibration-results-20261118:start -->
### ConvNeXt-Tiny results (MIRFLICKR, 3,000 calibration / 2,000 test images)

| Model | Selected epoch | Test SSIM | Calibration coverage | Test coverage | Mean width in [0,1] |
| --- | ---: | ---: | ---: | ---: | ---: |
| QUTCC | 49 | 0.8211 | 90.062% | 89.973% | 0.13013 |
| Im2im | 50 | 0.8215 | 91.070% | 90.895% | 0.11386 |
| [MSE ensemble (demo)](weights/mirflickr/ensemble_mse/) | 47 | 0.83161 | 90.033% | 90.088% | 0.08985 |
| Gaussian NLL ensemble | 49 | 0.78541 | 90.519% | 90.309% | 0.13179 |
| MC dropout | 44 | 0.81662 | 90.056% | 90.076% | 0.10080 |

<!-- calibration-results-20261118:end -->

## Weights

The published checkpoints use ConvNeXt-Tiny. Each model folder in [`weights/`](weights/) contains the download link, fitted calibration parameters, and results for that checkpoint.

| File | Contents |
| --- | --- |
| `README.md` | Download link, selected epoch, fitted calibration value, usage code snippet |
| `calibration.pt` | Fitted calibration parameters (`torch.load`) |
| `calibration/parameters.pt` | Ensemble and MC dropout fit with full provenance (checkpoint + manifest SHA-256, run metadata) |
| `calibration/summary.json` | Ensemble and MC dropout calibration procedure, parameters, and measured coverage |
| `results.json` | Test-set metrics (PSNR, SSIM, LPIPS, coverage, mean width) and checkpoint SHA-256 |
| `files/NN.json` | Ordered tar download manifest with per-file SHA-256 and byte count |
| `training-archive.md` | Training run notes and checkpoint history |

[`weights/README.md`](weights/README.md) has the full table of fitted parameters and coverage across all models and datasets.

## Attribution

Backbone adapts [Meta's ConvNeXt](https://github.com/facebookresearch/ConvNeXt); decoder adapts [Lensless Imaging Transformer](https://github.com/BobPXX/Lensless_Imaging_Transformer).
