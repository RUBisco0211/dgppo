#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
thread=${CODEX_THREAD_ID:?Set CODEX_THREAD_ID for completion notifications}

run_dir() {
  case "$1" in
    m7d) echo logs/train7_resume/MPESpread/dgppo/seed0_1203214523_YOWA ;;
    m7c) echo logs/train7_resume/MPESpread/compositional_local_dgppo/seed0_1203214524_PWUR ;;
  esac
}

eval_file() {
  case "$1" in
    m7d) echo runs/MPESpread/eval-n7-dgppo-train7-seed0-100k-64.json ;;
    m7c) echo runs/MPESpread/eval-n7-compositional_local_dgppo-train7-seed0-100k-64.json ;;
  esac
}

full_checkpoint() {
  local run name
  run=$(run_dir "$1")
  for name in actor.pkl Vh.pkl Vl.pkl trainer_state.pkl; do
    test -s "$run/models/100001/$name" || return 1
  done
}

completed() {
  full_checkpoint "$1" && test -s "$(eval_file "$1")"
}

echo 'Watching 7-agent checkpoints and paired evaluations.'
while true; do
  for job in m7d m7c; do
    if completed "$job"; then continue; fi
    if [[ "$(tmux list-panes -t "$job" -F '#{pane_dead}' 2>/dev/null || true)" != 1 ]]; then
      continue
    fi
    if ! full_checkpoint "$job"; then
      codex queue --thread "$thread" --message "自动异常通知：$job 已退出，且缺少完整的 100001 checkpoint，请检查 tmux 输出。"
      exit 1
    fi
    eval_job="${job}e"
    if ! tmux has-session -t "$eval_job" 2>/dev/null; then
      echo "Starting paired evaluation $eval_job from complete checkpoint."
      tmux new-session -d -s "$eval_job" -c "$PWD" \
        "bash scripts/eval_m7_checkpoint.sh $job"
      tmux set-option -t "$eval_job" remain-on-exit on
    elif [[ "$(tmux list-panes -t "$eval_job" -F '#{pane_dead}')" == 1 ]]; then
      codex queue --thread "$thread" --message "自动异常通知：$eval_job 已退出但 64 条评估 JSON 未生成，请检查 tmux 输出。"
      exit 1
    fi
  done

  if completed m7d && completed m7c; then
    for job in m7d m7c m7de m7ce; do
      if tmux has-session -t "$job" 2>/dev/null; then
        tmux kill-session -t "$job"
        echo "Cleaned $job"
      fi
    done
    codex queue --thread "$thread" --message '自动完成通知：MPESpread 7→7 seed 0 的两种方法已完成 100k 训练，并从完整 100001 checkpoint 得到各 64 条配对评估。请核对结果、更新 docs/compose-dgcbf/experiments.md；MPELine seed 0 随后自动排队启动。'
    echo '7-agent completion notification queued.'
    exit 0
  fi
  sleep 60
done
