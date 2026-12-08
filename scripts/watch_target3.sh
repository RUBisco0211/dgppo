#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
thread=${CODEX_THREAD_ID:?Set CODEX_THREAD_ID for completion notifications}
notify_dir=logs/mpe_followup_notifications
mkdir -p "$notify_dir"
jobs=(t3d t3c t3d1 t3c1 t3d2 t3c2
      l3d l3c l3d1 l3c1 l3d2 l3c2
      f3d f3c f3d1 f3c1 f3d2 f3c2)
notified=(0 0 0)
line_notified=(0 0 0)
formation_notified=(0 0 0)
for seed in 0 1 2; do
  if test -e "$notify_dir/target-$seed.sent"; then notified[seed]=1; fi
  if test -e "$notify_dir/line-$seed.sent"; then line_notified[seed]=1; fi
  if test -e "$notify_dir/formation-$seed.sent"; then formation_notified[seed]=1; fi
done

job_name() {
  local kind=$1 seed=$2
  if (( seed == 0 )); then echo "t3$kind"; else echo "t3$kind$seed"; fi
}

algorithm() {
  if [[ $1 == d ]]; then echo dgppo; else echo compositional_local_dgppo; fi
}

completed() {
  local kind=$1 seed=$2 algo run_dir name
  local -a runs
  algo=$(algorithm "$kind")
  test -s "runs/MPETarget/eval-n3-${algo}-seed${seed}-100k-64.json" || return 1
  shopt -s nullglob
  runs=("logs/target3/MPETarget/$algo"/seed"$seed"_*)
  (( ${#runs[@]} == 1 )) || return 1
  run_dir=${runs[0]}
  for name in actor.pkl Vh.pkl Vl.pkl trainer_state.pkl; do
    test -s "$run_dir/models/100001/$name" || return 1
  done
}

line_completed() {
  local kind=$1 seed=$2 algo run_dir name
  local -a runs
  algo=$(algorithm "$kind")
  test -s "runs/MPELine/eval-n3-${algo}-seed${seed}-100k-64.json" || return 1
  shopt -s nullglob
  runs=("logs/line3/MPELine/$algo"/seed"$seed"_*)
  (( ${#runs[@]} == 1 )) || return 1
  run_dir=${runs[0]}
  for name in actor.pkl Vh.pkl Vl.pkl trainer_state.pkl; do
    test -s "$run_dir/models/100001/$name" || return 1
  done
}

formation_completed() {
  local kind=$1 seed=$2 algo run_dir name
  local -a runs
  algo=$(algorithm "$kind")
  test -s "runs/MPEFormation/eval-n3-${algo}-seed${seed}-100k-64.json" || return 1
  shopt -s nullglob
  runs=("logs/formation3/MPEFormation/$algo"/seed"$seed"_*)
  (( ${#runs[@]} == 1 )) || return 1
  run_dir=${runs[0]}
  for name in actor.pkl Vh.pkl Vl.pkl trainer_state.pkl; do
    test -s "$run_dir/models/100001/$name" || return 1
  done
}

session_exists() {
  local name
  while IFS= read -r name; do
    if [[ "$name" == "$1" ]]; then return 0; fi
  done < <(tmux list-sessions -F '#{session_name}' 2>/dev/null)
  return 1
}

finished() {
  local pane
  session_exists "$1" || return 1
  [[ "$(tmux list-panes -t "$1" -F '#{pane_dead}' 2>/dev/null || true)" == 1 ]] || return 1
  pane=$(tmux capture-pane -pt "$1" -S -15 2>/dev/null) || return 1
  [[ "$pane" == *"EXPERIMENT_OK experiment=$1 "* ]]
}

gpu_busy_with_target() {
  local uuid=$1 job cmd
  for job in "${jobs[@]}"; do
    session_exists "$job" || continue
    [[ "$(tmux list-panes -t "$job" -F '#{pane_dead}' 2>/dev/null || true)" == 0 ]] || continue
    cmd=$(tmux display-message -pt "$job" '#{pane_start_command}')
    [[ "$cmd" != *"$uuid"* ]] || return 0
  done
  return 1
}

available() {
  local idx=$1 uuid=$2 free
  if [[ $idx == 0 ]] && ! finished m7d &&
    ! test -s runs/MPESpread/eval-n7-dgppo-train7-seed0-100k-64.json; then return 1; fi
  if [[ $idx == 3 ]] && ! finished m7c &&
    ! test -s runs/MPESpread/eval-n7-compositional_local_dgppo-train7-seed0-100k-64.json; then return 1; fi
  gpu_busy_with_target "$uuid" && return 1
  free=$(nvidia-smi --id="$idx" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) || return 1
  free=${free//[[:space:]]/}
  (( free >= 30000 ))
}

start_job() {
  local job=$1 idx uuid cores runner
  if [[ $job == f3* ]]; then
    runner=scripts/run_mpe_formation.sh
  else
    runner=scripts/run_mpe_followup.sh
  fi
  for idx in 1 2 0 3; do
    case "$idx" in
      0) uuid=GPU-b4b71730-7bbd-907f-1b11-ecb856062f15; cores=0-13 ;;
      1) uuid=GPU-91572e24-73df-3b3d-fed6-b13c2d75884f; cores=28-41 ;;
      2) uuid=GPU-ca6afa80-800b-6723-8e81-f2d327576f90; cores=42-55 ;;
      3) uuid=GPU-13b6c3e3-9c03-9972-f65c-0211ca7952cc; cores=14-27 ;;
    esac
    if available "$idx" "$uuid"; then
      echo "Starting $job on physical GPU $idx ($uuid)"
      tmux new-session -d -s "$job" -c "$PWD" \
        "taskset -c $cores bash $runner $job $uuid"
      tmux set-option -t "$job" remain-on-exit on
      return 0
    fi
  done
  return 1
}

echo 'Scheduling MPETarget, MPELine, and MPEFormation seeds 0-2 for both methods.'
while true; do
  for job in "${jobs[@]}"; do
    if session_exists "$job" && [[ "$(tmux list-panes -t "$job" -F '#{pane_dead}' 2>/dev/null || true)" == 1 ]]; then
      if finished "$job"; then
        tmux kill-session -t "$job"
        echo "Completed and cleaned $job"
      else
        codex queue --thread "$thread" --message "自动异常通知：MPE 训练 $job 已退出但未完成，请检查 tmux 输出与 checkpoint。"
        exit 1
      fi
    fi
  done

  # Finish the MPETarget seed series before assigning newly freed GPUs to other scenes.
  for kind in d c; do
    for seed in 0 1 2; do
      if completed "$kind" "$seed"; then continue; fi
      job=$(job_name "$kind" "$seed")
      if session_exists "$job"; then break; fi
      if (( seed == 0 )) && [[ $kind == d ]]; then
        echo 'Missing active seed 0 DGPPO training before completion.'
        exit 1
      fi
      if (( seed > 0 )) && ! completed "$kind" "$((seed - 1))"; then break; fi
      start_job "$job" || true
      break
    done
  done

  # MPELine seeds are sequential; the two methods within a seed use separate GPUs.
  if test -s runs/MPESpread/eval-n7-dgppo-train7-seed0-100k-64.json &&
     test -s runs/MPESpread/eval-n7-compositional_local_dgppo-train7-seed0-100k-64.json; then
    for seed in 0 1 2; do
      if (( seed > 0 )) &&
        { ! line_completed d "$((seed - 1))" || ! line_completed c "$((seed - 1))"; }; then
        break
      fi
      if line_completed d "$seed" && line_completed c "$seed"; then continue; fi
      for kind in d c; do
        if (( seed == 0 )); then job="l3$kind"; else job="l3$kind$seed"; fi
        if ! line_completed "$kind" "$seed" && ! session_exists "$job"; then
          start_job "$job" || true
        fi
      done
      break
    done
  fi

  # Formation follows the three paired MPELine seeds and uses the same 100k budget.
  if line_completed d 2 && line_completed c 2; then
    for seed in 0 1 2; do
      if (( seed > 0 )) &&
        { ! formation_completed d "$((seed - 1))" ||
          ! formation_completed c "$((seed - 1))"; }; then
        break
      fi
      if formation_completed d "$seed" && formation_completed c "$seed"; then continue; fi
      for kind in d c; do
        if (( seed == 0 )); then job="f3$kind"; else job="f3$kind$seed"; fi
        if ! formation_completed "$kind" "$seed" && ! session_exists "$job"; then
          start_job "$job" || true
        fi
      done
      break
    done
  fi

  for seed in 0 1 2; do
    if (( notified[seed] == 0 )) && completed d "$seed" && completed c "$seed"; then
      if (( seed < 2 )); then
        message="自动完成通知：MPETarget 3-agent seed $seed 的两种方法均完成 100k 训练及配对评估；后续 seed 正由 m3w 自动接续。请核对这组结果。"
      else
        message='自动完成通知：MPETarget 3-agent 的 DGPPO 与局部补偿版，seed 0、1、2 均完成 100k 训练及各 64 条配对评估。请核对六份 checkpoint 与评估 JSON，更新实验结论；所有训练会话已清理。'
      fi
      if codex queue --thread "$thread" --message "$message"; then
        touch "$notify_dir/target-$seed.sent"
        notified[seed]=1
        echo "Queued completion notification for seed $seed"
      fi
    fi
  done

  for seed in 0 1 2; do
    if (( line_notified[seed] == 0 )) && line_completed d "$seed" && line_completed c "$seed"; then
      if (( seed < 2 )); then
        message="自动完成通知：MPELine 3-agent seed $seed 的两种方法已完成 100k 训练及 64 条配对评估；下个 seed 由 m3w 自动接续。请核对这组结果。"
      else
        message='自动完成通知：MPELine 3-agent 的 DGPPO 与局部补偿版，seed 0、1、2 均完成 100k 训练和各 64 条配对评估。请核对六份 checkpoint、最终目标覆盖与安全指标，并更新实验结论。'
      fi
      if codex queue --thread "$thread" --message "$message"; then
        touch "$notify_dir/line-$seed.sent"
        line_notified[seed]=1
        echo "Queued MPELine completion notification for seed $seed"
      fi
    fi
  done

  for seed in 0 1 2; do
    if (( formation_notified[seed] == 0 )) &&
      formation_completed d "$seed" && formation_completed c "$seed"; then
      if (( seed < 2 )); then
        message="自动完成通知：MPEFormation 3-agent seed $seed 的两种方法已完成 100k 训练及各 64 条配对评估；下个 seed 由 m3w 自动接续。请核对这组结果。"
      else
        message='自动完成通知：MPEFormation 3-agent 的 DGPPO 与局部补偿版，seed 0、1、2 均完成 100k 训练及各 64 条配对评估。请核对六份 checkpoint、最终目标覆盖和安全指标，并更新实验结论。'
      fi
      if codex queue --thread "$thread" --message "$message"; then
        touch "$notify_dir/formation-$seed.sent"
        formation_notified[seed]=1
        echo "Queued MPEFormation completion notification for seed $seed"
      fi
    fi
  done

  if (( notified[2] == 1 && line_notified[2] == 1 && formation_notified[2] == 1 )); then
    echo 'All MPETarget, MPELine, and MPEFormation runs completed.'
    exit 0
  fi
  sleep 60
done
