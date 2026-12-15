import wandb
import os
import json
import pickle
from pathlib import Path
import numpy as np
import jax
import jax.random as jr
import functools as ft
import jax.numpy as jnp

from time import time
from tqdm import tqdm
from matplotlib.animation import writers

from .data import Rollout
from .utils import test_rollout
from ..env import MultiAgentEnv
from ..algo.base import Algorithm
from ..utils.utils import tree_index


def _restore_opt_state(current_opt_state, saved_opt_state, step):
    """Restore saved opt_state, adapting Adam's schedule leaf on constant<->scheduled resume."""
    if jax.tree_util.tree_structure(current_opt_state) == jax.tree_util.tree_structure(saved_opt_state):
        return saved_opt_state
    if (
        hasattr(current_opt_state, 'inner_state')
        and hasattr(saved_opt_state, 'inner_state')
        and isinstance(current_opt_state.inner_state, tuple)
        and isinstance(saved_opt_state.inner_state, tuple)
        and len(current_opt_state.inner_state) == 2
        and len(saved_opt_state.inner_state) == 2
        and jax.tree_util.tree_structure(current_opt_state.inner_state[0])
        == jax.tree_util.tree_structure(saved_opt_state.inner_state[0])
    ):
        cur_sched = current_opt_state.inner_state[1]
        saved_sched = saved_opt_state.inner_state[1]
        cur_has_count = 'count' in getattr(cur_sched, '_fields', ())
        saved_has_count = 'count' in getattr(saved_sched, '_fields', ())
        if cur_has_count and not saved_has_count:
            new_sched = cur_sched._replace(count=jnp.asarray(step, dtype=cur_sched.count.dtype))
            return saved_opt_state._replace(inner_state=(saved_opt_state.inner_state[0], new_sched))
        if not cur_has_count and saved_has_count:
            return saved_opt_state._replace(inner_state=(saved_opt_state.inner_state[0], cur_sched))
    raise ValueError('Incompatible optimizer state structure when resuming checkpoint')


def _scalar_metrics(values):
    result = {}
    for name, value in values.items():
        array = np.asarray(value)
        if array.size != 1:
            raise ValueError(f'Metric {name} must be scalar, got shape {array.shape}')
        result[name] = array.item()
    return result


def _rollout_metrics(rollout: Rollout, prefix: str):
    rewards = np.asarray(rollout.rewards)
    returns = rewards.sum(axis=1)
    costs = np.asarray(rollout.costs)
    positive = np.maximum(costs, 0.0)
    return {
        f'{prefix}/reward/episode_reward_min': float(returns.min()),
        f'{prefix}/reward/episode_reward_mean': float(returns.mean()),
        f'{prefix}/reward/episode_reward_max': float(returns.max()),
        f'{prefix}/reward/reward_mean': float(rewards.mean()),
        f'{prefix}/cost/cost_mean': float(positive.mean()),
        f'{prefix}/cost/cost_max': float(positive.max()),
        f'{prefix}/safety/unsafe_rate': float((costs.max(axis=tuple(range(1, costs.ndim))) >= 1e-6).mean()),
    }


class Trainer:

    def __init__(
            self,
            env: MultiAgentEnv,
            env_test: MultiAgentEnv,
            algo: Algorithm,
            gamma: float,
            n_env_train: int,
            n_env_test: int,
            log_dir: str,
            seed: int,
            params: dict,
            save_log: bool = True
    ):
        self.env = env
        self.env_test = env_test
        self.algo = algo
        self.gamma = gamma
        self.n_env_train = n_env_train
        self.n_env_test = n_env_test
        self.log_dir = log_dir
        self.seed = seed

        if Trainer._check_params(params):
            self.params = params

        self.save_log = save_log
        self.steps = params['training_steps']
        self.eval_interval = params['eval_interval']
        self.eval_epi = params['eval_epi']
        self.save_interval = params['save_interval']
        self.start_step = params.get('start_step', 0)
        self.log_video = params.get('log_video', True)
        self.video_dpi = params.get('video_dpi', 100)
        self.update_steps = self.start_step
        self.key = jax.random.PRNGKey(seed)
        self.best_eval_reward = -np.inf
        resume_state = params.get('resume_state')
        if resume_state is not None:
            self.key = jnp.asarray(resume_state['trainer_key'])
            self.update_steps = int(resume_state['update_steps'])
            self.best_eval_reward = float(resume_state['best_eval_reward'])
            np.random.set_state(resume_state['numpy_random_state'])
            self.algo.key = jnp.asarray(resume_state['algo_key'])
            for name, state in resume_state['algo_train_states'].items():
                current = getattr(self.algo, name)
                opt_state = _restore_opt_state(current.opt_state, state['opt_state'], state['step'])
                setattr(self.algo, name, current.replace(step=state['step'], opt_state=opt_state))
            if 'ah_lagr' in resume_state:
                self.algo.ah_lagr = resume_state['ah_lagr']

        # make dir for the models
        if save_log:
            os.makedirs(log_dir, exist_ok=True)
            self.model_dir = os.path.join(log_dir, 'models')
            os.makedirs(self.model_dir, exist_ok=True)
            self.local_log = open(os.path.join(log_dir, 'training_metrics.jsonl'), 'a', encoding='utf-8')
        else:
            self.local_log = None

        mode = params.get('wandb_mode', 'online')
        if mode == 'online':
            wandb.login()
        self.wandb_run = wandb.init(name=params['run_name'], project='dgppo',
                                    group=env.__class__.__name__,
                                    dir=self.log_dir if save_log else None, mode=mode)

    @staticmethod
    def _check_params(params: dict) -> bool:
        assert 'run_name' in params, 'run_name not found in params'
        assert 'training_steps' in params, 'training_steps not found in params'
        assert 'eval_interval' in params, 'eval_interval not found in params'
        assert params['eval_interval'] > 0, 'eval_interval must be positive'
        assert 'eval_epi' in params, 'eval_epi not found in params'
        assert params['eval_epi'] >= 1, 'eval_epi must be greater than or equal to 1'
        assert 'save_interval' in params, 'save_interval not found in params'
        assert params['save_interval'] > 0, 'save_interval must be positive'
        return True

    def _save(self, name: int, next_step: int):
        self.algo.save(self.model_dir, name)
        checkpoint_dir = Path(self.model_dir) / str(name)
        states = {}
        for attr in ('policy_train_state', 'Vl_train_state', 'Vh_train_state'):
            if hasattr(self.algo, attr):
                state = getattr(self.algo, attr)
                states[attr] = {'step': state.step, 'opt_state': state.opt_state}
        training_state = {
            'format_version': 1, 'next_step': next_step,
            'update_steps': self.update_steps,
            'trainer_key': np.asarray(self.key),
            'algo_key': np.asarray(self.algo.key),
            'algo_train_states': states,
            'numpy_random_state': np.random.get_state(),
            'best_eval_reward': self.best_eval_reward,
        }
        if hasattr(self.algo, 'ah_lagr'):
            training_state['ah_lagr'] = self.algo.ah_lagr
        state_path = checkpoint_dir / 'trainer_state.pkl'
        temporary_path = checkpoint_dir / 'trainer_state.pkl.tmp'
        with temporary_path.open('wb') as file:
            pickle.dump(training_state, file)
        os.replace(temporary_path, state_path)
        required = ['actor.pkl', 'Vl.pkl', 'trainer_state.pkl']
        if hasattr(self.algo, 'Vh_train_state'):
            required.append('Vh.pkl')
        for filename in required:
            if not (checkpoint_dir / filename).is_file():
                raise OSError(f'Incomplete checkpoint: {checkpoint_dir / filename}')
        (checkpoint_dir / f'latest_iter_{next_step:09d}.txt').touch()

    def _eval_video(self, rollouts, step):
        if not self.save_log or not self.log_video:
            return {}
        extension = 'mp4' if writers.is_available('ffmpeg') else 'gif'
        path = Path(self.log_dir) / 'videos' / f'eval_{step:09d}.{extension}'
        path.parent.mkdir(exist_ok=True)
        single = tree_index(rollouts, 0)
        unsafe = np.asarray(single.costs).max(axis=-1) >= 1e-6
        try:
            self.env_test.render_video(single, path, unsafe, {}, dpi=self.video_dpi)
            if not path.is_file() or path.stat().st_size == 0:
                raise OSError(f'No video produced at {path}')
            return {'eval/video': wandb.Video(str(path), format=extension)}
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            tqdm.write(f'> Evaluation video unavailable: {error}')
            return {}

    def train(self):
        start_time = time()
        init_rnn_state = self.algo.init_rnn_state

        def test_fn_single(params, key):
            act_fn = ft.partial(self.algo.act, params=params)
            return test_rollout(self.env_test, act_fn, init_rnn_state, key)

        test_fn = jax.jit(lambda params, keys: jax.vmap(ft.partial(test_fn_single, params))(keys))
        test_key = jr.PRNGKey(self.seed)
        assert self.n_env_test <= 1_000, 'n_env_test must be less than or equal to 1_000'
        test_keys = jr.split(test_key, 1_000)[:self.n_env_test]

        pbar = tqdm(total=self.steps + 1, initial=self.start_step, ncols=80)
        try:
            for step in range(self.start_step, self.steps + 1):
                iteration_start = time()
                metrics = {'counters/iter': step, 'counters/update': self.update_steps}
                media = {}

                if step % self.eval_interval == 0:
                    eval_start = time()
                    test_rollouts: Rollout = test_fn(self.algo.params, test_keys)
                    total_reward = test_rollouts.rewards.sum(axis=-1)
                    reward_min, reward_max = total_reward.min(), total_reward.max()
                    reward_mean = np.mean(total_reward)
                    reward_final = np.mean(test_rollouts.rewards[:, -1])
                    cost = jnp.maximum(test_rollouts.costs, 0.0).max(axis=-1).max(axis=-1).sum(axis=-1).mean()
                    unsafe_frac = np.mean(test_rollouts.costs.max(axis=-1).max(axis=-2) >= 1e-6)
                    metrics.update({
                        'eval/reward': reward_mean, 'eval/reward_final': reward_final,
                        'eval/cost': cost, 'eval/unsafe_frac': unsafe_frac,
                    })
                    metrics.update(_rollout_metrics(test_rollouts, 'eval'))
                    self.best_eval_reward = max(self.best_eval_reward, float(reward_mean))
                    metrics['eval/reward/best_episode_reward_mean'] = self.best_eval_reward
                    elapsed = time() - start_time
                    tqdm.write(f'step: {step:3}, time: {elapsed:5.0f}s, reward: {reward_mean:9.4f}, '
                               f'min/max reward: {reward_min:7.2f}/{reward_max:7.2f}, '
                               f'cost: {cost:8.4f}, unsafe_frac: {unsafe_frac:6.2f}')
                    media = self._eval_video(test_rollouts, step)
                    metrics['time/evaluation_sec'] = time() - eval_start

                if self.save_log and step % self.save_interval == 0:
                    save_start = time()
                    self._save(step, step)
                    metrics['time/checkpoint_sec'] = time() - save_start

                collect_start = time()
                key_x0, self.key = jax.random.split(self.key)
                key_x0 = jax.random.split(key_x0, self.n_env_train)
                rollouts = self.algo.collect(self.algo.params, key_x0)
                metrics.update(_rollout_metrics(rollouts, 'collection'))
                metrics['time/collection_sec'] = time() - collect_start

                train_start = time()
                for lr_name, sched_attr, state_attr in (
                    ('lr/actor', 'policy_lr_schedule', 'policy_train_state'),
                    ('lr/Vl', 'Vl_lr_schedule', 'Vl_train_state'),
                    ('lr/Vh', 'Vh_lr_schedule', 'Vh_train_state'),
                ):
                    sched = getattr(self.algo, sched_attr, None)
                    if callable(sched) and hasattr(self.algo, state_attr):
                        metrics[lr_name] = float(sched(getattr(self.algo, state_attr).step))
                update_info = self.algo.update(rollouts, step)
                metrics.update(update_info)
                metrics['time/training_sec'] = time() - train_start
                metrics['time/iteration_sec'] = time() - iteration_start
                current_frames = self.n_env_train * self.env.max_episode_steps
                metrics['counters/current_frames'] = current_frames
                metrics['counters/total_frames'] = (step + 1) * current_frames
                scalar_metrics = _scalar_metrics(metrics)
                if self.local_log is not None:
                    self.local_log.write(json.dumps(scalar_metrics, sort_keys=True) + '\n')
                    self.local_log.flush()
                wandb.log(scalar_metrics | media, step=self.update_steps)
                self.update_steps += 1
                pbar.set_postfix(reward=f'{metrics["collection/reward/episode_reward_mean"]:.3f}',
                                 loss=f'{float(np.asarray(update_info.get("policy/loss", np.nan))):.3f}')
                pbar.update(1)

            if self.save_log:
                self._save(self.steps + 1, self.steps + 1)
        finally:
            pbar.close()
            if self.local_log is not None:
                self.local_log.close()
            wandb.finish()
