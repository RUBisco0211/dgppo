#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo 'Usage: run_mpe_followup.sh {m7d|m7c|t3d[0-2]|t3c[0-2]|l3d[0-2]|l3c[0-2]} GPU_UUID' >&2
  exit 2
fi

case "$1" in
  m7d)
    env=MPESpread; agents=7; algo=dgppo; seed=0
    source_run=logs/train7/MPESpread/dgppo/seed0_1202005435_CKOI
    checkpoint=69000; log_root=logs/train7_resume; steps=100000
    ;;
  m7c)
    env=MPESpread; agents=7; algo=compositional_local_dgppo; seed=0
    source_run=logs/train7/MPESpread/compositional_local_dgppo/seed0_1202005433_WRUT
    checkpoint=71000; log_root=logs/train7_resume; steps=100000
    ;;
  t3d|t3d[12])
    env=MPETarget; agents=3; algo=dgppo; seed=${1:3:1}
    [[ -n "$seed" ]] || seed=0
    source_run=; checkpoint=; log_root=logs/target3; steps=100000
    ;;
  t3c|t3c[12])
    env=MPETarget; agents=3; algo=compositional_local_dgppo; seed=${1:3:1}
    [[ -n "$seed" ]] || seed=0
    source_run=; checkpoint=; log_root=logs/target3; steps=100000
    ;;
  l3d|l3d[12])
    env=MPELine; agents=3; algo=dgppo; seed=${1:3:1}
    [[ -n "$seed" ]] || seed=0
    source_run=; checkpoint=; log_root=logs/line3; steps=100000
    ;;
  l3c|l3c[12])
    env=MPELine; agents=3; algo=compositional_local_dgppo; seed=${1:3:1}
    [[ -n "$seed" ]] || seed=0
    source_run=; checkpoint=; log_root=logs/line3; steps=100000
    ;;
  *)
    echo "Unknown experiment: $1" >&2
    exit 2
    ;;
esac

gpu_uuid=$2
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate dgppo
python_path=$(command -v python)
if [[ "$python_path" != "$CONDA_PREFIX/bin/python" ]]; then
  echo "Unexpected Python: $python_path" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES=$gpu_uuid
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=$PWD

shopt -s nullglob
existing=("$log_root"/"$env"/"$algo"/seed"$seed"_*)
if [[ ${#existing[@]} -ne 0 ]]; then
  echo "Refusing ambiguous output path: found ${#existing[@]} existing runs" >&2
  exit 1
fi

resume_args=()
if [[ -n "$source_run" ]]; then
  for name in actor.pkl Vh.pkl Vl.pkl trainer_state.pkl; do
    test -s "$source_run/models/$checkpoint/$name"
  done
  resume_args=(--resume-dir "$source_run" --resume-step "$checkpoint")
fi

echo "START experiment=$1 env=$env algo=$algo agents=$agents seed=$seed gpu=$gpu_uuid python=$python_path source=${source_run:-none} checkpoint=${checkpoint:-none}"
python train.py \
  --env "$env" -n "$agents" --obs 3 --algo "$algo" \
  --seed "$seed" --steps "$steps" --eval-interval 1000 --save-interval 1000 \
  --wandb-mode disabled --no-video --log-dir "$log_root" \
  "${resume_args[@]}"

runs=("$log_root"/"$env"/"$algo"/seed"$seed"_*)
if [[ ${#runs[@]} -ne 1 ]]; then
  echo "Expected one output run, found ${#runs[@]}" >&2
  exit 1
fi
run_dir=${runs[0]}
final_checkpoint=$((steps + 1))
for name in actor.pkl Vh.pkl Vl.pkl trainer_state.pkl; do
  test -s "$run_dir/models/$final_checkpoint/$name"
done

if [[ "$env" == MPESpread ]]; then
  python scripts/eval_mpespread_transfer.py \
    --run "$run_dir" --checkpoint "$final_checkpoint" --num-agents "$agents" \
    --episodes 64 --seed 1234 --match-test-scenes \
    --out "runs/MPESpread/eval-n7-${algo}-train7-seed0-100k-64.json"
elif [[ "$env" == MPETarget ]]; then
  python scripts/eval_mpe_target.py \
    --run "$run_dir" --checkpoint "$final_checkpoint" --episodes 64 --seed 1234 \
    --out "runs/MPETarget/eval-n3-${algo}-seed${seed}-100k-64.json"
else
  python scripts/eval_mpe_line.py \
    --run "$run_dir" --checkpoint "$final_checkpoint" --episodes 64 --seed 1234 \
    --out "runs/MPELine/eval-n3-${algo}-seed${seed}-100k-64.json"
fi
echo "EXPERIMENT_OK experiment=$1 env=$env algo=$algo agents=$agents seed=$seed run=$run_dir"
