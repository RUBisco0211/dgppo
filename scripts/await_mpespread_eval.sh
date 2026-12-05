#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
  echo 'usage: await_mpespread_eval.sh TRAIN_TMUX RUN_DIR OUTPUT_JSON GPU_UUID' >&2
  exit 2
fi

train_session=$1
run_dir=$2
output_json=$3
gpu_uuid=$4
marker="$run_dir/models/100001/latest_iter_000100001.txt"

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate dgppo
command -v python

echo "Waiting for $marker"
while [[ ! -f "$marker" ]]; do
  pane_dead=$(tmux display-message -p -t "$train_session" '#{pane_dead}')
  if [[ "$pane_dead" == 1 ]]; then
    echo "Training session $train_session ended without the final checkpoint" >&2
    exit 1
  fi
  sleep 30
done

echo "Evaluating $run_dir with five agents"
CUDA_VISIBLE_DEVICES="$gpu_uuid" XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. \
  python scripts/eval_mpespread_transfer.py \
    --run "$run_dir" --out "$output_json" \
    --num-agents 5 --episodes 32 --seed 1234

python scripts/report_mpespread_transfer.py \
  --baseline runs/MPESpread/eval-n5-dgppo.json \
  --old-compose runs/MPESpread/eval-n5-compose.json \
  --new "$output_json" \
  --out docs/compose-dgcbf/mpespread-train3-eval5.md
