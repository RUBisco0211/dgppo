#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo 'Usage: eval_m7_checkpoint.sh {m7d|m7c}' >&2
  exit 2
fi

case "$1" in
  m7d)
    algo=dgppo
    gpu=GPU-b4b71730-7bbd-907f-1b11-ecb856062f15
    run=logs/train7_resume/MPESpread/dgppo/seed0_1203214523_YOWA
    ;;
  m7c)
    algo=compositional_local_dgppo
    gpu=GPU-13b6c3e3-9c03-9972-f65c-0211ca7952cc
    run=logs/train7_resume/MPESpread/compositional_local_dgppo/seed0_1203214524_PWUR
    ;;
  *)
    echo "Unknown experiment: $1" >&2
    exit 2
    ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate dgppo
[[ $(command -v python) == "$CONDA_PREFIX/bin/python" ]]
export CUDA_VISIBLE_DEVICES=$gpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=$PWD

for name in actor.pkl Vh.pkl Vl.pkl trainer_state.pkl; do
  test -s "$run/models/100001/$name"
done
out="runs/MPESpread/eval-n7-${algo}-train7-seed0-100k-64.json"
if [[ -e $out ]]; then
  echo "Refusing to overwrite existing evaluation: $out" >&2
  exit 1
fi

python scripts/eval_mpespread_transfer.py \
  --run "$run" --checkpoint 100001 --num-agents 7 \
  --episodes 64 --seed 1234 --match-test-scenes --out "$out"
test -s "$out"
echo "EVAL_OK experiment=$1 run=$run out=$out"
