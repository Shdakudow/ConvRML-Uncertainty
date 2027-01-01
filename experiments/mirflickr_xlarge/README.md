# MIRFLICKR ConvNeXt-XLarge

The encoder has 3, 3, 27 and 3 blocks with stage widths of 256, 512, 1,024 and 2,048. The reconstruction decoder takes their 3,840 concatenated channels. Im2im has 367,401,664 trainable parameters and QUTCC has 405,746,368. QUTCC applies FiLM in all 36 encoder blocks and after all four decoder batch normalizations.

Both models start from scratch with seed 777 and train for 50 epochs on 17,999 paired images at 270 × 480. The run uses a physical batch of 10 and 1,800 optimizer updates per epoch. AdamW follows the Base learning-rate and weight-decay schedules. The best validation SSIM on 2,000 images selects the checkpoint. Calibration uses 3,000 separate images and the held-out test contains 2,000 images.

| Method | Training job | Calibration and test job |
| --- | ---: | ---: |
| Im2im | 697993 | 697994 |
| QUTCC | 697996 | 697998 |

Each training job requests one H200. Slurm starts each evaluation when its training job succeeds. Im2im uses the original five-group empirical calibration and QUTCC uses the original two-tail quantile search, both targeting 90% coverage.

On Unicorn the run directory is `~/ConvRML/experiments/mirflickr_xlarge_20270101` and outputs go to `/share/monakhova/shamus_data/uncertainty/mirflickr_xlarge_20270101/{im2im,qutcc}`. Each method writes its validation history, recovery checkpoint and best weights through each five-epoch milestone. Evaluation writes `parameters.pt`, `comparison.json` and `per_image.json`. The Slurm scripts contain the cluster paths to the Python environment, data and reference results. From this folder, use `sha256sum -c run.sha256` to verify the submitted sources.
