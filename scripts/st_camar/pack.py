"""Archive the paired evaluations, optionally including training logs and snapshots."""
import argparse
import hashlib
import os
from pathlib import Path
import tarfile

if __package__:
    from . import run_st_camar as runner
else:
    import run_st_camar as runner


def collect(root, full):
    status = runner.read(root/'status.json')
    if status['status'] != 'completed' or status['errors']:
        raise ValueError('Run incomplete. Preserve the original run directory.')
    mode = status['mode']
    scenario, main_only = runner.settings(root, mode)
    assert status.get('environment', runner.DEFAULT_ENV) == scenario
    assert status.get('main_only', False) == main_only
    files = [root/'status.json']
    if (root/'manifest.json').exists():
        files.append(root/'manifest.json')
    for seed in ((0,) if mode == 'smoke' else runner.SEEDS):
        job = root/f'seed{seed}'
        state = runner.read(job/'status.json')
        assert state['status'] == 'completed' and state['mode'] == mode
        assert runner.verify(job, state) == status['results'][str(seed)]
        files.append(job/'status.json')
        for arm in runner.arms(mode, main_only):
            files.append(job/f'{arm}.json')
            for start, end, _ in runner.plan(mode):
                config, = (job/f'{arm}_{start}').glob(f'{scenario}/*/seed{seed}_*/config.yaml')
                files.append(config)
                if full:
                    files.append(config.parent/'training_metrics.jsonl')
                    model = config.parent/'models'/str(end)
                    runner.checkpoint(model)
                    files.extend(model/p for p in ['actor.pkl', 'Vl.pkl', 'Vh.pkl', 'trainer_state.pkl',
                                                   f'latest_iter_{end:09d}.txt'])
    return files


if __name__ == '__main__':
    os.environ['JAX_PLATFORMS'] = 'cpu'
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    files = collect(args.root, args.full)
    suffix = '-full.tar.gz' if args.full else '-report.tar.gz'
    out = args.root.with_name(args.root.name + suffix)
    with tarfile.open(out, 'x:gz') as archive:
        for file in files:
            archive.add(file, arcname=file.relative_to(args.root.parent), recursive=False)
    digest = hashlib.sha256()
    with out.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    out.with_name(out.name + '.sha256').write_text(f'{digest.hexdigest()}  {out.name}\n')
    print(out, len(files), 'files', out.stat().st_size, 'bytes')
