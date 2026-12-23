"""Offline CAMAR handoff checks. No GPU, training or notifications."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.st_camar import pack, run_st_camar as runner


class CamarRunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_historical_defaults_and_continue_guard(self):
        manifest = self.root/'manifest.json'
        runner.save(manifest, dict(mode='scratch'))
        self.assertEqual(runner.settings(self.root, 'scratch'), ('CamarRandomGrid', False))
        self.assertEqual(runner.arms('scratch'), ('compose', 'recovery', 'joint', 'theta', 'dgppo'))
        self.assertEqual(runner.arms('scratch', True), ('compose', 'recovery', 'dgppo'))
        runner.save(manifest, dict(mode='continue', environment='CamarCorridor'))
        with self.assertRaises(ValueError):
            runner.settings(self.root, 'continue')

    @patch.object(runner, 'checkpoint')
    def test_only_training_environment_changes(self, checkpoint):
        phases = runner.plan('scratch')
        self.assertEqual(phases, [(0, 50001, .6), (50001, 100000, 1.2)])
        for phase in phases:
            for arm in runner.arms('scratch'):
                args = (2, arm, self.root, self.root/'log', phase, 'scratch')
                original = runner.train_command(*args)
                self.assertEqual(original[original.index('--steps') + 1], str(phase[1] - 1))
                for env in ('CamarCorridor', 'CamarCrossroads'):
                    expected = [env if arg == 'CamarRandomGrid' else arg for arg in original]
                    self.assertEqual(runner.train_command(*args, env), expected)
        checkpoint.assert_called_with(self.root/'models/50001')

    def test_smoke_from_manifest_to_report(self):
        for env, main_only, arm in [('CamarCorridor', False, 'joint'),
                                    ('CamarCrossroads', True, 'recovery')]:
            root = self.root/env
            root.mkdir()
            runner.save(root/'manifest.json', dict(mode='smoke', environment=env, main_only=main_only))
            job = root/'seed0'

            def simulate(cmd, **kwargs):
                self.assertEqual(cmd[cmd.index('--env') + 1], env)
                if cmd[1] == 'train.py':
                    log = Path(cmd[cmd.index('--log-dir') + 1])
                    run = log/env/runner.COMPOSE/'seed0_test'
                    run.mkdir(parents=True)
                    (run/'config.yaml').touch()
                    return
                summary = dict(environment=env, episodes=8, seed=15261, scene_hash='test',
                               completion=0, collision=0, safe_completion=0)
                runner.save(Path(cmd[3]), dict(summary=summary, checkpoint=cmd[2], algorithm=runner.COMPOSE,
                                              completed=[False]*8, collided=[False]*8, travel=[0]*8,
                                              costs=[0]*8, returns=[0]*8))

            def audit(log, name, start, end):
                return log/env/runner.COMPOSE/'seed0_test/models'/str(end), {}, {}

            with patch.object(runner.subprocess, 'run', side_effect=simulate), \
                    patch.object(runner, 'audit_metrics', side_effect=audit), \
                    patch.object(runner, 'checkpoint'), redirect_stdout(StringIO()):
                runner.run(job, None, 0, 'smoke')
                runner.watch(root, '', 'smoke')
                files = pack.collect(root, full=False)
                self.assertIn(job/f'{arm}.json', files)
                self.assertEqual(sum(p.name == 'config.yaml' for p in files), 2)
                result = runner.read(job/f'{arm}.json')
                result['summary']['environment'] = 'CamarRandomGrid'
                runner.save(job/f'{arm}.json', result)
                with self.assertRaises(AssertionError):
                    pack.collect(root, full=False)
