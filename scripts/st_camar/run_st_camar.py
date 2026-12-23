"""CAMAR V4 joint constraint comparison, one serial queue per seed plus one watcher."""
import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def checkpoint(path):
    for file in ('actor.pkl', 'Vl.pkl', 'Vh.pkl', 'trainer_state.pkl'):
        assert (path/file).stat().st_size > 0
    with (path/'trainer_state.pkl').open('rb') as f:
        state = pickle.load(f)
    assert state['next_step'] == state['update_steps'] == int(path.name)
    assert (path/f'latest_iter_{int(path.name):09d}.txt').exists()


START = 100000
EVAL_SEED = 15261
COMPOSE = 'compositional_local_dgppo'
ARMS = {'compose': (1., 0), 'recovery': (1., 8), 'joint': (.7, 8),
        'theta': (.7, 0), 'dgppo': (1., 0)}
SEEDS = (0, 1, 2)
DEFAULT_ENV = 'CamarRandomGrid'
SCENARIOS = (DEFAULT_ENV, 'CamarCorridor', 'CamarCrossroads')


def settings(root, mode):
    # Both tmux workers and the watcher read the same immutable launch settings.
    path = root/'manifest.json'
    manifest = read(path) if path.exists() else {}
    scenario = manifest.get('environment', DEFAULT_ENV)
    main_only = manifest.get('main_only', False)
    if scenario not in SCENARIOS or manifest.get('mode', mode) != mode:
        raise ValueError(f'Invalid CAMAR launch settings for {root}')
    if mode == 'continue' and (scenario != DEFAULT_ENV or main_only):
        raise ValueError('continue requires the historical RandomGrid setup')
    return scenario, main_only


def sources(base, seed):
    import yaml
    result = {}
    for algo in [COMPOSE, 'dgppo']:
        model, = (base/algo).glob(f'seed{seed}_*/models/{START}')
        checkpoint(model)
        source = model.parent.parent.resolve()
        # Read only the scalar config mapping from the local Namespace dump.
        cfg = yaml.safe_load('\n'.join((source/'config.yaml').read_text().splitlines()[1:]))
        expected = dict(algo=algo, seed=seed, env='CamarRandomGrid', num_agents=4,
                        obs=8, n_env_train=128, batch_size=16384, Vh_gnn_layers=2,
                        actor_gnn_layers=2, Vl_gnn_layers=2, lr_actor=.0003, lr_Vh=.001,
                        lr_Vl=.001, alpha=10., cbf_weight=1.2, no_cbf_schedule=True)
        for k,v in expected.items():
            assert cfg[k] == v, (source, k, cfg[k], v)
        result[algo] = str(source)
    return result


def plan(mode):
    # Half-open update ranges. The previous V4 run saved the first phase at 50001.
    if mode == 'scratch':
        return [(0, 50001, .6), (50001, 100000, 1.2)]
    if mode == 'smoke':
        return [(0, 2, .6), (2, 3, 1.2)]
    return [(START, 101000, 1.2)]


def arms(mode, main_only=False):
    if main_only:
        return ('recovery',) if mode == 'smoke' else ('compose', 'recovery', 'dgppo')
    return ('joint',) if mode == 'smoke' else tuple(ARMS)


def evaluation(path, model, algo, count, scenario=DEFAULT_ENV):
    result = read(path)
    assert Path(result['checkpoint']).resolve() == model.resolve()
    summary = result['summary']
    # Older RandomGrid evaluations do not include environment or n_agents.
    assert summary.get('environment', DEFAULT_ENV) == scenario
    assert summary.get('n_agents', 4) == 4
    assert result['algorithm'] == algo and summary['seed'] == EVAL_SEED and summary['episodes'] == count
    for key, name in [('completed','completion'), ('collided','collision')]:
        assert len(result[key]) == count and sum(result[key]) == summary[name]
    assert sum(a and not b for a,b in zip(result['completed'], result['collided'])) == summary['safe_completion']
    assert len(result['travel']) == len(result['returns']) == len(result['costs']) == count
    return summary


def train_command(seed, arm, source, log, phase, mode, scenario=DEFAULT_ENV):
    theta, horizon = ARMS[arm]
    start, end, weight = phase
    algo = 'dgppo' if arm == 'dgppo' else COMPOSE
    smoke = mode == 'smoke'
    interval = 1 if smoke else (250 if mode == 'continue' else 2500)
    cmd = [sys.executable, 'train.py', '--env', scenario, '-n', '4', '--obs', '8',
           '--algo', algo, '--seed', str(seed), '--Vh-gnn-layers', '2', '--cbf-weight', str(weight),
           '--no-cbf-schedule', '--no-video', '--comp-margin-frac', str(theta),
           '--recovery-horizon', str(horizon), '--steps', str(end-1),
           '--log-dir', str(log), '--wandb-mode', 'offline',
           '--eval-interval', str(interval), '--save-interval', str(interval if smoke else 2*interval),
           '--n-env-train', '2' if smoke else '128', '--batch-size', '256' if smoke else '16384',
           '--n-env-test', '2' if smoke else '32']
    if start:
        checkpoint(Path(source)/'models'/str(start))
        cmd.extend(['--resume-dir', str(source), '--resume-step', str(start)])
    return cmd


def audit_metrics(log, arm, start, end):
    import math
    metrics, = log.glob('*/*/seed*/training_metrics.jsonl')
    initial, signals = {}, {}
    step = start
    with metrics.open() as stream:
        for line in stream:
            r = json.loads(line)
            assert r['counters/iter'] == r['counters/update'] == step
            assert all(math.isfinite(v) for v in r.values())
            assert all(not val for k,val in r.items() if k.endswith('has_nan'))
            if step == start:
                initial = {k:v for k,v in r.items() if k.startswith('collection/') or k in
                           ('eval/reward','eval/cost','Vh/loss_Vh','Vl/loss','policy/entropy')}
            for k, v in r.items():
                if k.startswith(('joint/', 'recovery/')):
                    signals[k] = signals.get(k, 0) + v
            step += 1
    assert step == end
    if ARMS[arm][1]:
        assert signals['joint/eligible'] == sum(signals['joint/'+k] for k in
                    ['closed_theta_only','closed_recovery_only','closed_both','kept'])
    model = metrics.parent/'models'/str(end)
    checkpoint(model)
    return model, initial, signals


def run(job, base, seed, mode):
    scenario, main_only = settings(job.parent, mode)
    job.mkdir(parents=True, exist_ok=False)
    status = job/'status.json'
    state = dict(status='running', pid=os.getpid(), seed=seed, mode=mode, stage='preflight',
                 environment=scenario, main_only=main_only,
                 results={}, paths={}, initial_differences={}, signals={}, commands={})
    save(status, state)
    try:
        state['sources'] = sources(base, seed) if mode == 'continue' else {}
        count = 8 if mode == 'smoke' else 256
        first = None
        # Keep checkpoint checks on CPU in the controller. Only children use CUDA.
        env = os.environ.copy()
        if env.get('ST_REQUIRE_GPU') == '1':
            env['JAX_PLATFORMS'] = 'cuda,cpu'
        for arm in arms(mode, main_only):
            algo = 'dgppo' if arm == 'dgppo' else COMPOSE
            source = state['sources'].get(algo)
            state['signals'][arm] = {}
            for phase in plan(mode):
                start, end, _ = phase
                label = f'{arm}_{start}'
                log = job/label
                cmd = train_command(seed, arm, source, log, phase, mode, scenario)
                state['commands'][label] = cmd
                state['stage'] = 'train_' + label
                save(status, state)
                print(cmd, flush=True)
                subprocess.run(cmd, check=True, env=env, timeout=72*3600)
                final, metrics, signals = audit_metrics(log, arm, start, end)
                if start == plan(mode)[0][0]:
                    initial = metrics
                state['signals'][arm][str(start)] = signals
                source = final.parent.parent
            if first is None:
                first = initial
                state['first_metrics'] = first
            elif arm != 'dgppo' and first != initial:
                state['initial_differences'][arm] = initial
            state['paths'][arm] = str(final)
            state['stage'] = 'eval_' + arm
            save(status, state)
            out = job/(arm+'.json')
            subprocess.run([sys.executable, str(Path(__file__).with_name('eval_recovery.py')), str(final), str(out),
                            '--env', scenario, '--algo', algo, '--seed', str(EVAL_SEED), '--count', str(count)],
                           check=True, env=env, timeout=1800)
            state['results'][arm] = evaluation(out, final, algo, count, scenario)
            save(status, state)
        state.update(stage='finished', status='completed')
        save(status, state)
    except BaseException as exc:
        state.update(status='failed', error=repr(exc))
        save(status, state)
        raise


def notify(marker, thread, message):
    if not thread or marker.exists():
        return
    for delay in (0, 15, 45):
        time.sleep(delay)
        try:
            subprocess.run(['codex', 'queue', '--thread', thread, '--message', message],
                           check=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            print(exc, flush=True)
            continue
        marker.write_text(thread)
        return
    print('Notification failed after three attempts:', marker, flush=True)


def progress(job, state):
    stage = state['stage']
    arm = stage.partition('_')[2]
    info = dict(stage=stage, evaluated=len(state['results']))
    if stage.startswith('train_'):
        for metrics in (job/arm).glob('*/*/seed*/training_metrics.jsonl'):
            with metrics.open('rb') as stream:
                updates = sum(chunk.count(b'\n') for chunk in iter(lambda: stream.read(1024*1024), b''))
            info.update(updates=updates,
                        checkpoints=sorted(p.parent.name for p in
                                           (metrics.parent/'models').glob('*/latest_iter_*.txt')),
                        eval_file=(job/(arm.split('_')[0]+'.json')).is_file())
    return info


def verify(job, state):
    results = {}
    mode = state['mode']
    scenario, main_only = settings(job.parent, mode)
    assert state.get('environment', DEFAULT_ENV) == scenario
    assert state.get('main_only', False) == main_only
    for arm in arms(mode, main_only):
        model = Path(state['paths'][arm])
        assert int(model.name) == plan(mode)[-1][1]
        checkpoint(model)
        algo = 'dgppo' if arm == 'dgppo' else COMPOSE
        result = evaluation(job/(arm+'.json'), model, algo, 8 if mode == 'smoke' else 256, scenario)
        assert state['results'][arm] == result
        results[arm] = result
    return results


def watch(root, thread, mode):
    scenario, main_only = settings(root, mode)
    seeds = (0,) if mode == "smoke" else SEEDS
    waiting = {seed: time.monotonic() for seed in seeds}
    results, errors, diffs = {}, {}, {}
    status = root/'status.json'
    if (root/'notified').exists():
        return
    while len(results) + len(errors) < len(seeds):
        current = {}
        for seed in seeds:
            if seed in results or seed in errors:
                continue
            job = root/f'seed{seed}'
            try:
                path = job/'status.json'
                if not path.exists():
                    if any((root/f'seed{i}'/'status.json').exists() and
                                        read(root/f'seed{i}'/'status.json')['status'] == 'running'
                                        for i in seeds if i not in errors):
                        waiting[seed] = time.monotonic()
                    if time.monotonic() - waiting[seed] < 180:
                        continue
                    raise TimeoutError('worker missing')
                state = read(path)
                assert state['seed'] == seed and state['mode'] == mode
                current[seed] = progress(job, state)
                if state['status'] == 'completed':
                    results[seed] = verify(job, state)
                    if state['initial_differences']:
                        diffs[seed] = list(state['initial_differences'])
                elif state['status'] == 'failed':
                    raise RuntimeError(state['stage'] + ': ' + state['error'])
                else:
                    os.kill(state['pid'], 0)
                    if time.time() - path.stat().st_mtime > 73*3600:
                        raise TimeoutError('worker stage exceeded 73 hours')
            except Exception as e:
                errors[seed] = repr(e)
                notify(root/f'failure-{seed}.sent', thread,
                       f'CAMAR ST-DGCBF seed {seed} 异常，其他队列独立继续。{job.resolve()} {e!r}')
        save(status, dict(status='running', environment=scenario, main_only=main_only,
                          progress=current, results=results, errors=errors))
        print(current, 'verified', list(results), 'errors', errors, flush=True)
        if len(results) + len(errors) < len(seeds):
            time.sleep(40)
    hashes = {r['scene_hash'] for arms in results.values() for r in arms.values()}
    if len(hashes) > 1:
        errors['scenes'] = 'Initial observations differ; do not assume paired episodes'
    summary = {arm: {k:sum(s[arm][k] for s in results.values())
                     for k in ('episodes', 'completion', 'collision', 'safe_completion')}
               for arm in arms(mode, main_only)}
    outcome = dict(mode=mode, environment=scenario, main_only=main_only,
                   status='failed' if errors else 'completed', results=results,
                   errors=errors, first_metric_differences=diffs, totals=summary)
    save(status, outcome)
    print(outcome, flush=True)
    notify(root/'notified', thread, f'{scenario} ST-DGCBF {mode} 结束，请核对配对结果、任务完成率、'
           '碰撞率和无碰撞完成率，注明局限。' + str(status.resolve()) + ' ' +
           json.dumps({k:v for k,v in outcome.items() if k!='results'}, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--mode', choices=['smoke','scratch','continue'], required=True)
    ap.add_argument('--base', type=Path, default=Path('logs/camar_v4_vh2/CamarRandomGrid'))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seed', type=int, choices=SEEDS)
    mode.add_argument('--watch', nargs='?', const='')
    args = ap.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    if args.watch is not None:
        watch(args.root, args.watch, args.mode)
    else:
        run(args.root/f'seed{args.seed}', args.base, args.seed, args.mode)
