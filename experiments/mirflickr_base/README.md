# MIRFLICKR ConvNeXt-Base

These are the Im2im and QUTCC scripts used for the 50-epoch Base runs. The shared encoder has stage depths of 3, 3, 27 and 3 and widths of 128, 256, 512 and 1,024. Its decoder takes 1,920 channels. See the submitted [backbone](ConvNeXt/backbone.py), [Im2im head](models/im2im.py) and [QUTCC FiLM layers](models/qutcc.py).

| Method | Training job | Evaluation job | Selected epoch |
| --- | ---: | ---: | ---: |
| Im2im | 556045 | 556046 | 47 |
| QUTCC | 556033 | 556043 | 48 |

Both models trained from scratch with seed 777, batch size 10 and AdamW. Each epoch used 17,999 training pairs and 2,000 validation pairs at 270 × 480. Validation SSIM selected the checkpoint. Im2im used 10 images for group optimization and 2,990 for calibration. QUTCC used 3,000 images to search both quantiles. Each method was evaluated on 2,000 held-out images.

## Reproduce the run

Clone the repository with symbolic links enabled. From this directory, verify the sources and run the CPU scoring check with the repository dependencies installed.

```sh
sha256sum -c run.sha256
python check_scoring.py
```

The Slurm scripts use Unicorn paths. Set the Python interpreter, manifest and a fresh output root in both scripts before submitting. Keep the original manifest order for the supplied calibration indices. The evaluation script reads the Small reference from `mirflickr_small_20261224/<method>/comparison.json` beside the Base experiment directory. Tiny reference scores are included in `tiny.json`.

```sh
mkdir -p logs
for method in im2im qutcc; do
    job=$(sbatch --parsable --job-name="base-$method" train.sbatch "$method") || exit 1
    sbatch --dependency="afterok:$job" --job-name="eval-base-$method" evaluate.sbatch "$method"
done
```

Training resumes from `latest.pt` when present. It saves recovery state about every five minutes and the best validation checkpoint every five epochs. Evaluation writes `parameters.pt`, `per_image.json` and `comparison.json`.
