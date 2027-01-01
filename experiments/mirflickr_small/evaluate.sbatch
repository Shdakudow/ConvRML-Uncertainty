#!/bin/bash
#SBATCH --partition=monakhova,gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100|h200|6000ada|a6000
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
out="/share/monakhova/shamus_data/uncertainty/mirflickr_small_20261224/$method"
mkdir -p "$out"
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
export TMPDIR="${SLURM_TMPDIR:-/tmp}/mir-small-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
"$py" -u evaluate.py "$method" "$manifest" "$out"

