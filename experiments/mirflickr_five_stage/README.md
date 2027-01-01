# Five-stage MIRFLICKR experiment

The [custom encoder and decoder](ConvNeXt/backbone.py) use 128, 256, 512, 1024 and 2048 channels with 3, 3, 27, 3 and 3 blocks. The decoder concatenates five maps at 270 × 480 and applies 3×3 convolutions from 3968 through 2048, 1024, 256, 128 and 64 channels. Im2im predicts nine channels. QUTCC predicts three channels per quantile with FiLM in 39 encoder blocks and five decoder stages.

| Model | Trainable parameters | Training | Calibration and test |
| --- | ---: | ---: | ---: |
| Im2im | 291,737,408 | 698251 | 698254 |
| QUTCC | 320,495,168 | 698256 | 698257 |

Both runs start from scratch on the original MIRFLICKR split with seed 777, 50 epochs and AdamW. The optimizer updates once per ten images with sample-weighted gradient accumulation over microbatches of two. BatchNorm uses microbatch statistics. The final batch has nine images. These differences and the wider decoder affect comparisons with the four-stage runs.

Use this directory as the working directory for the five-stage scripts. Clone with symlinks enabled and check the code with `sha256sum -c run.sha256`. Set the Python, manifest and output paths in the Slurm scripts for your cluster. Create the logs directory and run `sbatch train.sbatch im2im` or `sbatch train.sbatch qutcc`. Run `sbatch evaluate.sbatch` with the same method after training. Evaluation uses the validation-selected checkpoint, the original calibration order and the Small and Base comparison files alongside the experiment output directory.
