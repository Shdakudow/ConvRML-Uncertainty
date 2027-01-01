#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --time=2-00:00:00
#SBATCH --time-min=04:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --signal=B:USR1@240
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
out="/share/monakhova/shamus_data/uncertainty/mirflickr_five_stage_20270101/$method"
mkdir -p "$out"
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
args=(train.py --model-size five_stage --manifest "$manifest" --model "$method" --output "$out")
if [[ -s "$out/latest.pt" ]]; then
    args+=(--resume "$out/latest.pt")
    echo "Resume $out/latest.pt"
else
    echo "Fresh Five-stage run, seed 777"
fi
"$py" -u "${args[@]}" &
child=$!
trap 'kill "$child" 2>/dev/null || true; wait "$child" || true; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
wait "$child"
test -s "$out/best_through_epoch_050.pt"

