"""Preview or explicitly launch local MPE Recovery runs. No GPU polling."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

if __package__:
    from .st_camar.run_st_camar import COMPOSE, checkpoint, notify, read, save
else:
    from st_camar.run_st_camar import COMPOSE, checkpoint, notify, read, save

BASE = Path('runs/mpe-recovery')
ENVS = ('MPESpread', 'MPETarget')
SIZES = (3, 5, 7)
HORIZON = 8
STEPS = 100000
FINAL = STEPS + 1  # train.py includes iteration 100000
SESSION = 'dgppo-rec'


def train_command(root, env, seed):
    return [sys.executable, '-u', 'train.py', '--env', env, '-n', '3', '--obs', '3',
            '--algo', COMPOSE, '--seed', str(seed), '--steps', str(STEPS),
            '--eval-interval', '1000', '--save-interval', '1000', '--wandb-mode', 'disabled',
            '--no-video', '--log-dir', str(root), '--recovery-horizon', str(HORIZON)]


def result_path(root, env, seed, agents):
    return root / f'{env}-s{seed}-n{agents}.json'


def eval_command(root, run, env, seed, agents):
    task = (['scripts/eval_mpespread_transfer.py', '--match-test-scenes']
            if env == 'MPESpread' else ['scripts/eval_mpe_target.py'])
    return [sys.executable, *task, '--run', str(run), '--checkpoint', str(FINAL),
            '--episodes', '64', '--seed', '1234', '--num-agents', str(agents),
            '--out', str(result_path(root, env, seed, agents))]


def run_dir(root, env, seed):
    run, = (root/env/COMPOSE).glob(f'seed{seed}_*')
    return run


def evaluation(root, env, seed, agents):
    path = result_path(root, env, seed, agents)
    data = read(path)
    expected = dict(environment=env, algorithm=COMPOSE, training_seed=seed, training_agents=3,
                    recovery_horizon=HORIZON, comp_margin_frac=1.0, evaluation_agents=agents,
                    checkpoint=str(FINAL), seed=1234, episode_count=64, episode_steps=128)
    if env == 'MPESpread':
        expected['match_test_scenes'] = True
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f'{path}: expected {key}={value}, got {data.get(key)}')
    field = 'min_goal_distances' if env == 'MPESpread' else 'min_assigned_goal_distances'
    episodes = data['episodes']
    if len(episodes) != 64:
        raise ValueError(f'{path}: incomplete episodes')
    for i, ep in enumerate(episodes):
        if (ep['index'] != i or len(ep[field]) != agents or not 0 <= ep['unsafe_agents'] <= agents
                or not all(map(math.isfinite, [ep['reward'], ep['cost'], *ep[field]]))):
            raise ValueError(f'{path}: invalid episode {i}')
    reached = [max(ep[field]) <= .05 for ep in episodes]
    unsafe = [ep['unsafe_agents'] > 0 for ep in episodes]
    if (sum(reached) != data['full_reach_count_at_0.05']
            or sum(unsafe) != data['unsafe_episode_count']):
        raise ValueError(f'{path}: inconsistent summary')
    return dict(episodes=len(episodes), completed=sum(reached), unsafe=sum(unsafe),
                safe_completed=sum(r and not u for r, u in zip(reached, unsafe)))


def worker(root, jobs, gpu):
    path = root/'worker.json'
    state = dict(status='starting', pid=os.getpid(), gpu=gpu, finished=[])
    try:
        save(path, state)
        child = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, XLA_PYTHON_CLIENT_PREALLOCATE='false',
                     JAX_PLATFORMS='cuda,cpu')
        subprocess.run([sys.executable, '-c', 'import jax; print(jax.devices()); '
                        'assert jax.default_backend()=="gpu"; print(jax.numpy.ones(1).block_until_ready())'],
                       env=child, check=True, timeout=180)
        for env, seed in jobs:
            if shutil.disk_usage(root).free < 8 * 1024**3:
                raise OSError('Less than 8 GiB free')
            state.update(status='training', env=env, seed=seed, since=time.time())
            save(path, state)
            cmd = train_command(root, env, seed)
            print(cmd)
            subprocess.run(cmd, check=True, env=child, timeout=48*3600)
            run = run_dir(root, env, seed)
            checkpoint(run/'models'/str(FINAL))
            state.update(status='evaluating', since=time.time())
            save(path, state)
            for n in SIZES:
                subprocess.run(eval_command(root, run, env, seed, n), check=True, env=child, timeout=1800)
                print(env, seed, n, evaluation(root, env, seed, n))
            state['finished'].append([env, seed])
            save(path, state)
        state.update(status='completed')
        save(path, state)
    except BaseException as exc:
        state.update(status='failed', error=repr(exc))
        save(path, state)
        raise


def check_run(root, env, seed, final):
    run = run_dir(root, env, seed)
    log = run/'training_metrics.jsonl'
    latest = None
    metrics = {}
    if log.exists():
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 32768))
            lines = stream.read().split(b'\n')
            if len(lines) >= 2:
                metrics = json.loads(lines[-2])
                latest = metrics['counters/iter']
    marks = [int(p.parent.name) for p in (run/'models').glob('*/latest_iter_*.txt')
             if p.parent.name.isdigit()]
    if final:
        if (latest != STEPS or FINAL not in marks or 'recovery/closed' not in metrics
                or metrics['counters/total_frames'] != FINAL * 128 * 128):
            raise ValueError(f'{run}: incomplete Recovery training')
        checkpoint(run/'models'/str(FINAL))
    return dict(iteration=latest, checkpoint=max(marks, default=None),
                evaluations={str(n): evaluation(root, env, seed, n) for n in SIZES
                             if final or result_path(root, env, seed, n).exists()})


def watch(root, jobs, thread):
    began = time.time()
    status = root/'status.json'
    path = root/'worker.json'
    report = {}
    try:
        while True:
            if not path.exists():
                if time.time() - began > 120:
                    raise TimeoutError('worker did not start')
                time.sleep(5)
                continue
            state = read(path)
            phase = state['status']
            report = dict(worker=state, checked=time.time())
            if phase == 'failed':
                raise RuntimeError(state['error'])
            if phase == 'completed':
                if state['finished'] != jobs:
                    raise ValueError('Incomplete job list')
                report['verified'] = {f'{e}-{s}': check_run(root, e, s, True) for e, s in jobs}
                report['status'] = 'completed'
                break
            try:
                os.kill(state['pid'], 0)
            except ProcessLookupError:
                if read(path) != state:  # Worker exited after publishing its final status.
                    continue
                raise
            if phase in ('training', 'evaluating'):
                env, seed = state['env'], state['seed']
                if list((root/env/COMPOSE).glob(f'seed{seed}_*')):
                    report['progress'] = check_run(root, env, seed, False)
            if time.time() - state.get('since', began) > (49*3600 if phase != 'starting' else 300):
                raise TimeoutError(phase)
            report['status'] = phase
            save(status, report)
            print(report)
            time.sleep(45)
    except Exception as exc:
        report.update(status='failed', error=repr(exc))
    save(status, report)
    print(report)
    notify(root/'notified', thread, f"MPE Recovery 本机实验 {report['status']} {report.get('error','')}，请核查 {status.resolve()} 并向用户汇报。")


def output(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=30).strip()


def launch(root, jobs, gpu_index):
    thread = os.environ.get('CODEX_THREAD_ID')
    if not thread or socket.gethostname() != 'WT3410G25':
        raise RuntimeError('Launch requires the current Codex thread on WT3410G25')
    if os.environ.get('CONDA_DEFAULT_ENV') != 'dgppo' or not __debug__:
        raise RuntimeError('Activate dgppo and use Python without -O')
    if root.exists():
        raise FileExistsError(root)
    gpu = output('nvidia-smi', '-i', str(gpu_index), '--query-gpu=uuid', '--format=csv,noheader')
    if not gpu.startswith('GPU-') or len(gpu.splitlines()) != 1:
        raise ValueError('Select one local GPU')
    manifest = dict(jobs=jobs, gpu=gpu, host=socket.gethostname(), python=sys.executable,
                    git=output('git', 'rev-parse', 'HEAD'), changes=output('git', 'status', '--porcelain'),
                    packages=sorted(f"{p.name}=={p.version}" for p in importlib.metadata.distributions()),
                    devices=output('nvidia-smi', '--query-gpu=index,uuid,name,driver_version', '--format=csv'))
    subprocess.run(['codex', 'queue', '--thread', thread, '--message',
                    f'MPE Recovery 通知通路核验 {root}，仅测试回执。'], check=True, timeout=60)
    root.mkdir(parents=True, exist_ok=False)
    save(root/'manifest.json', manifest)
    # Pass the actual thread explicitly. A pre-existing tmux server may have stale env vars.
    shell = ('source "$1/etc/profile.d/conda.sh"; conda activate dgppo; '
             'test "$(command -v python)" = "$CONDA_PREFIX/bin/python"; which python; '
             'export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""; shift; '
             'exec python -u scripts/run_mpe_recovery.py "$@"')
    pane = ['-c', os.getcwd(), 'bash', '-ec', shell, 'runner', output('conda', 'info', '--base')]
    subprocess.run(['tmux', 'new-session', '-d', '-s', SESSION, '-n', 'watch',
                    *pane, '_watch', '--batch', root.name, '--thread', thread], check=True)
    subprocess.run(['tmux', 'new-window', '-d', '-t', SESSION + ':', '-n', 'train',
                    *pane, '_worker', '--batch', root.name], check=True)
    print(f'tmux attach -t {SESSION}   {root}/status.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=['plan', 'launch', '_worker', '_watch'], default='plan')
    parser.add_argument('--batch', help='New output directory name under runs/mpe-recovery')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--env', choices=ENVS)
    parser.add_argument('--seed', type=int, choices=range(3))
    parser.add_argument('--thread', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.batch and (not args.batch.replace('-', '').replace('_', '').isalnum()):
        parser.error('Use letters, digits, dash or underscore in batch names')
    root = BASE/(args.batch or 'preview')
    jobs = [[env, seed] for seed in range(3) for env in ENVS
            if args.seed in (None, seed) and args.env in (None, env)]
    if args.mode == 'plan':
        for env, seed in jobs:
            print(*train_command(root, env, seed))
            for n in SIZES:
                print(*eval_command(root, root/env/COMPOSE/f'seed{seed}_*', env, seed, n))
        return
    if not args.batch:
        parser.error('Specify --batch')
    if args.mode == 'launch':
        if args.gpu is None or args.gpu < 0:
            parser.error('Specify --gpu INDEX')
        launch(root, jobs, args.gpu)
        return
    if not os.environ.get('TMUX'):
        parser.error('Internal mode requires tmux')
    manifest = read(root/'manifest.json')
    if args.mode == '_watch' and args.thread:
        watch(root, manifest['jobs'], args.thread)
    elif args.mode == '_worker' and not (root/'worker.json').exists():
        worker(root, manifest['jobs'], manifest['gpu'])
    else:
        parser.error('Missing thread or existing worker')


if __name__ == '__main__':
    main()
