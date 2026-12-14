#!/usr/bin/env bash
# Four GPUs and 28 CPUs; Slurm owns CUDA_VISIBLE_DEVICES.
set -euo pipefail
source '<cluster path>'
conda activate lipdiff
project_root='<cluster path>'
cd "$project_root"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/conditioning-pixel-path-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
script=${1:?Pass the frozen measurement script}
out=${2:?Pass the scratch output directory}
export PYTHONPATH="$(dirname "$script")/runtime${PYTHONPATH:+:$PYTHONPATH}"
arguments=(--out "$out" --inception-source "$(dirname "$script")/runtime/lipschitz_diffusion/evaluation/inception.py")
if [[ -n ${3:-} ]]; then
    arguments+=(--reuse-pixel-cache-from "$3")
fi
exec python -u "$script" "${arguments[@]}"
