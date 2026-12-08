#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 TAG CBF_WEIGHT GPU_UUID" >&2
  exit 2
fi

tag=$1
cbf_weight=$2
gpu_uuid=$3
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate dgppo
python_path=$(command -v python)
if [[ $python_path != "$CONDA_PREFIX/bin/python" ]]; then
  echo "Unexpected Python: $python_path" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=$gpu_uuid
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=$PWD
echo "START tag=$tag weight=$cbf_weight gpu=$gpu_uuid python=$python_path"

source_run=logs/n3/MPESpread/compositional_local_dgppo/seed0_1201013322_XJMO
log_root=logs/continuations/n3
shopt -s nullglob
prior_runs=("$log_root"/MPESpread/compositional_local_dgppo/seed0_*)
python train.py \
  --env MPESpread -n 3 --obs 3 --algo compositional_local_dgppo \
  --seed 0 --steps 103000 --cbf-schedule-steps 100000 \
  --cbf-weight "$cbf_weight" --resume-dir "$source_run/models/100001" \
  --eval-interval 1000 --save-interval 1000 \
  --wandb-mode disabled --no-video --log-dir "$log_root"

runs=("$log_root"/MPESpread/compositional_local_dgppo/seed0_*)
new_runs=()
for run in "${runs[@]}"; do
  found=0
  for prior in "${prior_runs[@]}"; do
    if [[ $run == "$prior" ]]; then found=1; break; fi
  done
  if (( found == 0 )); then new_runs+=("$run"); fi
done
if [[ ${#new_runs[@]} -ne 1 ]]; then
  echo "Expected one new output run for $tag, found ${#new_runs[@]}" >&2
  exit 1
fi
run_dir=${new_runs[0]}
for agents in 3 5; do
  python scripts/eval_mpespread_transfer.py \
    --run "$run_dir" --checkpoint 103001 --num-agents "$agents" \
    --episodes 64 --seed 1234 --match-test-scenes \
    --out "runs/MPESpread/eval-n${agents}-comp-local-${tag}-103k.json"
done
echo "EXPERIMENT_OK tag=$tag run=$run_dir"
