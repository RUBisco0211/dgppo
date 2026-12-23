#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
script="$PWD/scripts/st_camar/launch.sh"
runner=scripts/st_camar/run_st_camar.py

if [[ $1 == _worker || $1 == _watch ]]; then
    trap 'echo "Worker failed. Inspect this pane and the run status."; sleep 600' ERR
    role=$1 mode=$2 root=$3 base=$4 device=$5
    shift 5
    source "$base/etc/profile.d/conda.sh"
    conda activate dgppo
    export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
    export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
    unset PYTHONOPTIMIZE JAX_PLATFORM_NAME
    which python
    if [[ $role == _watch ]]; then
        exec python -u "$runner" "$root" --mode "$mode" --watch "$@"
    fi
    export CUDA_VISIBLE_DEVICES="$device" ST_REQUIRE_GPU=1
    JAX_PLATFORMS=cuda,cpu python -c 'import jax, camar, dgppo
print(jax.devices())
assert jax.default_backend() == "gpu"
print(jax.numpy.ones(1).block_until_ready())'
    for seed in "$@"; do
        python -u "$runner" "$root" --mode "$mode" --seed "$seed"
    done
    exit 0
fi

scenario=CamarRandomGrid
main_only=0
while [[ ${1:-} == --* ]]; do
    case $1 in
        --env) scenario=${2:?Missing environment}; shift 2 ;;
        --main-only) main_only=1; shift ;;
        *) echo "Unknown option: $1"; exit 2 ;;
    esac
done
if [[ $# -lt 3 || $# -gt 5 || ! $1 =~ ^(smoke|scratch|continue)$ || ! $2 =~ ^runs/st/[A-Za-z0-9_-]+$ ]]; then
    echo 'Usage: bash scripts/st_camar/launch.sh [--env NAME] [--main-only] smoke|scratch|continue runs/st/NAME GPU [GPU GPU]'
    exit 2
fi
mode=$1 root=$2
shift 2
case $scenario in
    CamarRandomGrid|CamarCorridor|CamarCrossroads) ;;
    *) echo "Unsupported CAMAR environment: $scenario"; exit 2 ;;
esac
if [[ $mode == continue && ($scenario != CamarRandomGrid || $main_only == 1) ]]; then
    echo 'continue requires the historical RandomGrid setup'
    exit 2
fi
session="st-${root##*/}"
base=$(conda info --base)
[[ $CONDA_DEFAULT_ENV == dgppo && $(command -v python) == "$CONDA_PREFIX/bin/python" ]] || { echo 'Activate dgppo first'; exit 1; }
[[ ! -e $root ]] || { echo "Existing run: $root"; exit 1; }
if tmux has-session -t "=$session" 2>/dev/null; then echo "Existing session: $session"; exit 1; fi
gpus=("$@")
count=3
if [[ $mode == smoke ]]; then count=1; [[ $# == 1 ]] || { echo 'Smoke takes one GPU'; exit 2; }; fi
declare -A seen
for gpu in "$@"; do
    [[ $gpu =~ ^(0|[1-9][0-9]*)$ && -z ${seen[$gpu]} ]] || { echo "Invalid or duplicate GPU: $gpu"; exit 2; }
    seen[$gpu]=1
    nvidia-smi -i "$gpu" --query-gpu=index,name,driver_version,memory.free --format=csv
done
python - "$root" "$mode" "$scenario" "$main_only" "$@" <<'PY'
import json, pathlib, subprocess, sys
def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()
root = pathlib.Path(sys.argv[1])
data = dict(mode=sys.argv[2], environment=sys.argv[3], main_only=bool(int(sys.argv[4])),
            devices=sys.argv[5:], python=sys.version,
            actor_source=output('git','hash-object','dgppo/algo/informarl.py'),
            commit=output('git','rev-parse','HEAD'), changes=output('git','status','--porcelain'),
            packages=output(sys.executable,'-m','pip','list','--format=freeze').splitlines(),
            gpu=output('nvidia-smi','--query-gpu=index,name,driver_version','--format=csv'))
root.mkdir(parents=True)
(root/'manifest.json').write_text(json.dumps(data, indent=2))
PY
# Pass the verified destination explicitly, never reuse the tmux server's thread.
tmux new-session -d -s "$session" -n watch -c "$PWD" bash "$script" _watch "$mode" "$root" "$base" cpu "${ST_NOTIFY_THREAD:-}"
for i in "${!gpus[@]}"; do
    seeds=()
    for ((s=i; s<count; s+=$#)); do seeds+=("$s"); done
    tmux new-window -d -t "$session:" -n "gpu${gpus[i]}" -c "$PWD" bash "$script" _worker "$mode" "$root" "$base" "${gpus[i]}" "${seeds[@]}"
done
echo "tmux attach -t $session"
echo "cat $root/status.json"
