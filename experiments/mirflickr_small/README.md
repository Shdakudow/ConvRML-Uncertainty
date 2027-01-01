# MIRFLICKR ConvNeXt-Small

This folder contains the submitted [Im2im](models/im2im.py) and [QUTCC](models/qutcc.py) runs. The [model factory](models/__init__.py) selects Small with 3, 3, 27 and 3 encoder blocks and 96, 192, 384 and 768 channels. The decoder receives 1,440 channels.

Both methods trained for 50 epochs from scratch with seed 777, batch size 10 and AdamW. The split contains 17,999 training, 2,000 validation, 3,000 calibration and 2,000 test pairs at 270 × 480. Validation SSIM selects the checkpoint. The evaluator fits five empirical groups for Im2im and searches both quantile tails for QUTCC.

Clone with symbolic links enabled. From this folder, verify the submitted files and run the scoring check with the repository dependencies installed.

```sh
sha256sum -c train.sha256 evaluate.sha256
python check_scoring.py
```

For a Slurm run, set the interpreter, manifest and fresh output paths in both scripts. Preserve the split order for the supplied calibration indices. Each evaluation starts after its training job succeeds.

```sh
mkdir -p logs
for method in im2im qutcc; do
    job=$(sbatch --parsable --job-name="sm-$method" train.sbatch "$method") || exit 1
    sbatch --dependency="afterok:$job" --job-name="eval-sm-$method" evaluate.sbatch "$method"
done
```
