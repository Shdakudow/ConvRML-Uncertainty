#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100|h200
#SBATCH --prefer=h100|h200
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.log
#SBATCH --open-mode=append
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=/usr/local/slurm/current/bin:$PATH
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
py="$HOME/uq_convnext_checks_20261111/check-env/bin/python"
manifest="$HOME/ConvRML/experiments/uq_convnext_retrain_20261115/data/mirflickr_split.json"
echo "92b12e510b1e81f78ad7103b28d8f7899763549224b88ce25454df398f5d2a9c  $manifest" | sha256sum -c -
method=$1
out="/share/monakhova/shamus_data/uncertainty/mirflickr_base_20261228/$method"
mkdir -p "$out"
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
work=$(mktemp -d /dev/shm/uq.XXXXXXXX)
export TMPDIR="$work"
trap 'rmdir "$work" 2>/dev/null || true' EXIT
"$py" -u - "$method" "$manifest" "$out" <<'SCORE'
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import evaluate, evaluation.diagnostics
method,manifest,out=sys.argv[1:]
evaluation.diagnostics.TemporaryDirectory=partial(TemporaryDirectory,dir=out)
evaluate.run(method,Path(manifest),Path(out))
SCORE
