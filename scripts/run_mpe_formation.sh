#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo 'Usage: run_mpe_formation.sh {f3d|f3c|f3d1|f3c1|f3d2|f3c2} GPU_UUID' >&2
  exit 2
fi

case "$1" in
  f3d|f3d[12]) algo=dgppo ;;
  f3c|f3c[12]) algo=compositional_local_dgppo ;;
  *) echo "Unknown experiment: $1" >&2; exit 2 ;;
esac
seed=${1:3:1}
[[ -n $seed ]] || seed=0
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

log_root=logs/formation3
shopt -s nullglob
existing=("$log_root"/MPEFormation/"$algo"/seed"$seed"_*)
if [[ ${#existing[@]} -ne 0 ]]; then
  echo "Refusing ambiguous output path: found ${#existing[@]} existing runs" >&2
  exit 1
fi

echo "START experiment=$1 env=MPEFormation algo=$algo agents=3 seed=$seed gpu=$gpu_uuid python=$python_path"
python train.py \
  --env MPEFormation -n 3 --obs 3 --algo "$algo" \
  --seed "$seed" --steps 100000 --eval-interval 1000 --save-interval 1000 \
  --wandb-mode disabled --no-video --log-dir "$log_root"

runs=("$log_root"/MPEFormation/"$algo"/seed"$seed"_*)
if [[ ${#runs[@]} -ne 1 ]]; then
  echo "Expected one output run, found ${#runs[@]}" >&2
  exit 1
fi
run_dir=${runs[0]}
for name in actor.pkl Vh.pkl Vl.pkl trainer_state.pkl; do
  test -s "$run_dir/models/100001/$name"
done

python scripts/eval_mpe_line.py \
  --env MPEFormation --run "$run_dir" --checkpoint 100001 \
  --episodes 64 --seed 1234 \
  --out "runs/MPEFormation/eval-n3-${algo}-seed${seed}-100k-64.json"
echo "EXPERIMENT_OK experiment=$1 env=MPEFormation algo=$algo agents=3 seed=$seed run=$run_dir"
