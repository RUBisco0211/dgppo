"""Offline checks only. Never run train.py, a rollout, tmux or notifications."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_mpe_recovery as runner


class RecoveryRunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_default_preview_and_filters(self):
        with patch.object(runner, 'BASE', self.root), patch.object(runner, 'launch') as start:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                runner.main([])
            lines = output.getvalue().splitlines()
            self.assertEqual(len(lines), 24)
            self.assertEqual(sum('--match-test-scenes' in s for s in lines), 9)
            self.assertEqual(sum('--recovery-horizon 8' in s for s in lines), 6)
            self.assertFalse(list(self.root.iterdir()))
            start.assert_not_called()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main(['launch', '--batch', 'x'])
            start.assert_not_called()
            runner.main(['launch', '--gpu', '0', '--batch', 'x', '--env', 'MPETarget', '--seed', '0'])
            start.assert_called_once_with(self.root/'x', [['MPETarget', 0]], 0)

    def test_manual_launch_is_bound_to_thread_and_gpu(self):
        root = self.root/'one'
        with patch.dict(runner.os.environ, CODEX_THREAD_ID='test-thread', CONDA_DEFAULT_ENV='dgppo'), \
                patch.object(runner.socket, 'gethostname', return_value='WT3410G25'), \
                patch.object(runner, 'output', return_value='GPU-test'), \
                patch.object(runner.subprocess, 'run') as run:
            with contextlib.redirect_stdout(io.StringIO()):
                runner.launch(root, [['MPESpread', 1]], 2)
            calls = [call.args[0] for call in run.call_args_list]
            self.assertEqual([c[0] for c in calls], ['codex', 'tmux', 'tmux'])
            self.assertIn('test-thread', calls[1])
            self.assertIn('_worker', calls[2])
            self.assertEqual(runner.read(root/'manifest.json')['gpu'], 'GPU-test')
            with self.assertRaises(FileExistsError):
                runner.launch(root, [['MPESpread', 1]], 2)
            self.assertEqual(run.call_count, 3)

    def test_evaluation_protocol(self):
        for env in runner.ENVS:
            for agents in runner.SIZES:
                args = runner.eval_command(self.root, 'fake', env, 2, agents)
                self.assertEqual('--match-test-scenes' in args, env == 'MPESpread')
                self.assertEqual(args[args.index('--checkpoint')+1], '100001')
                self.assertEqual(args[args.index('--num-agents')+1], str(agents))
                path = Path(args[args.index('--out')+1])
                field = 'min_goal_distances' if env == 'MPESpread' else 'min_assigned_goal_distances'
                data = dict(environment=env, algorithm=runner.COMPOSE, training_seed=2,
                            training_agents=3, evaluation_agents=agents, episode_count=64, seed=1234,
                            episode_steps=128, checkpoint='100001', recovery_horizon=8,
                            comp_margin_frac=1.0, match_test_scenes=True, unsafe_episode_count=1)
                data['episodes'] = [dict(index=i, reward=0, cost=int(i == 0), unsafe_agents=int(i == 0),
                                         **{field: [.05 if i < 63 else .2] * agents}) for i in range(64)]
                data['full_reach_count_at_0.05'] = 63
                path.write_text(json.dumps(data))
                result = runner.evaluation(self.root, env, 2, agents)
                self.assertEqual(result, dict(episodes=64, completed=63, unsafe=1, safe_completed=62))
                for key, invalid in [('training_seed', 1), ('recovery_horizon', 0),
                                     ('episodes', data['episodes'][:-1]), ('checkpoint', '100000')]:
                    path.write_text(json.dumps({**data, key: invalid}))
                    with self.assertRaises(ValueError):
                        runner.evaluation(self.root, env, 2, agents)

    def test_monitor_verifies_checkpoint_and_all_sizes(self):
        jobs = [['MPESpread', 0]]
        runner.save(self.root/'worker.json', dict(status='completed', finished=jobs))
        run = self.root/'MPESpread'/runner.COMPOSE/'seed0_fake'
        model = run/'models'/'100001'
        model.mkdir(parents=True)
        (model/'latest_iter_000100001.txt').touch()
        row = {'counters/iter': 100000, 'counters/total_frames': 100001*128*128, 'recovery/closed': 0}
        (run/'training_metrics.jsonl').write_text(json.dumps(row) + '\n')
        with patch.object(runner, 'notify') as notify, patch.object(runner, 'checkpoint') as ckpt, \
                patch.object(runner, 'evaluation', return_value={}) as evaluate, \
                contextlib.redirect_stdout(io.StringIO()):
            runner.watch(self.root, jobs, 'test-thread')
        self.assertEqual(runner.read(self.root/'status.json')['status'], 'completed')
        ckpt.assert_called_once_with(model)
        self.assertEqual([c.args[-1] for c in evaluate.call_args_list], [3, 5, 7])
        notify.assert_called_once()

    def test_monitor_rejects_incomplete_run(self):
        jobs = [['MPETarget', 1]]
        runner.save(self.root/'worker.json', dict(status='completed', finished=jobs))
        with patch.object(runner, 'notify') as notify, contextlib.redirect_stdout(io.StringIO()):
            runner.watch(self.root, jobs, 'test-thread')
        self.assertEqual(runner.read(self.root/'status.json')['status'], 'failed')
        notify.assert_called_once()
