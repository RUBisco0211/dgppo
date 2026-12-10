#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo 'Usage: run_missing_transfer_evals.sh {group0|group1} GPU_UUID' >&2
  exit 2
fi

group=$1
gpu_uuid=$2

cd "$(dirname "${BASH_SOURCE[0]}")/.."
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

run_one() {
  local env=$1
  local algo=$2
  local seed=$3
  local eval_agents=$4

  shopt -s nullglob
  local dirs=(logs/n3/"$env"/"$algo"/seed"${seed}"_*)
  if [[ ${#dirs[@]} -ne 1 ]]; then
    echo "Expected one run dir for $env $algo seed$seed, found ${#dirs[@]}" >&2
    exit 1
  fi
  local run_dir=${dirs[0]}
  local out="runs/${env}/eval-n${eval_agents}-${algo}-train3-seed${seed}-100k-64.json"
  if [[ -s $out ]]; then
    echo "SKIP existing: $out"
    return 0
  fi

  echo "=== EVAL env=$env algo=$algo seed=$seed 3->${eval_agents} run=$run_dir ==="
  if [[ $env == MPESpread ]]; then
    python scripts/eval_mpespread_transfer.py \
      --run "$run_dir" --checkpoint 100001 --num-agents "$eval_agents" \
      --episodes 64 --seed 1234 --match-test-scenes --out "$out"
  elif [[ $env == MPETarget ]]; then
    python scripts/eval_mpe_target.py \
      --run "$run_dir" --checkpoint 100001 --num-agents "$eval_agents" \
      --episodes 64 --seed 1234 --out "$out"
  else
    python scripts/eval_mpe_line.py \
      --env "$env" --run "$run_dir" --checkpoint 100001 --num-agents "$eval_agents" \
      --episodes 64 --seed 1234 --out "$out"
  fi
  test -s "$out"
  echo "DONE: $out"
}

echo "START group=$group gpu=$gpu_uuid python=$python_path"

if [[ $group == group0 ]]; then
  for seed in 1 2; do
    for eval_agents in 5 7; do
      for algo in dgppo compositional_local_dgppo; do
        run_one MPESpread "$algo" "$seed" "$eval_agents"
      done
    done
  done
  for seed in 0 1 2; do
    for eval_agents in 5 7; do
      for algo in dgppo compositional_local_dgppo; do
        run_one MPETarget "$algo" "$seed" "$eval_agents"
      done
    done
  done
elif [[ $group == group1 ]]; then
  for env in MPELine MPEFormation; do
    for seed in 0 1 2; do
      for eval_agents in 5 7; do
        for algo in dgppo compositional_local_dgppo; do
          run_one "$env" "$algo" "$seed" "$eval_agents"
        done
      done
    done
  done
else
  echo "Unknown group: $group" >&2
  exit 2
fi

echo "ALL_EVALS_DONE group=$group"
