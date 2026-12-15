import argparse
import datetime
import os
import pickle
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import wandb
import yaml

from dgppo.algo import make_algo
from dgppo.env import make_env
from dgppo.trainer.trainer import Trainer
from dgppo.trainer.utils import is_connected


def _resume_checkpoint(resume_dir, resume_step):
    path = Path(resume_dir).expanduser()
    if (path / 'actor.pkl').is_file():
        return path.parent, path.name
    model_dir = path / 'models' if (path / 'models').is_dir() else path
    if resume_step == 'latest':
        checkpoints = [p for p in model_dir.iterdir() if p.is_dir() and p.name.isdigit()]
        if not checkpoints:
            raise ValueError(f'No numbered checkpoint in {model_dir}')
        resume_step = max(checkpoints, key=lambda p: int(p.name)).name
    return model_dir, str(resume_step)


def train(args):
    print(f"> Running train.py {args}")
    if args.cbf_schedule_steps is not None and args.cbf_schedule_steps <= 0:
        raise ValueError('--cbf-schedule-steps must be positive')

    # set up environment variables and seed
    wandb_mode = args.wandb_mode
    if wandb_mode == 'auto':
        wandb_mode = 'online' if is_connected() else 'offline'
    np.random.seed(args.seed)
    if args.debug:
        wandb_mode = 'disabled'
        os.environ["JAX_DISABLE_JIT"] = "True"
        import jax
        jax.config.update("jax_disable_jit", True)
    os.environ["WANDB_MODE"] = wandb_mode

    # create environments
    env = make_env(
        env_id=args.env,
        num_agents=args.num_agents,
        num_obs=args.obs,
        n_rays=args.n_rays,
        full_observation=args.full_observation,
    )
    env_test = make_env(
        env_id=args.env,
        num_agents=args.num_agents,
        num_obs=args.obs,
        n_rays=args.n_rays,
        full_observation=args.full_observation,
    )

    # create algorithm
    updates_per_iter = max(1, (args.n_env_train * env.max_episode_steps) // args.batch_size)
    lr_decay_end = args.lr_decay_end if args.lr_decay_end is not None else args.steps
    algo = make_algo(
        algo=args.algo,
        env=env,
        node_dim=env.node_dim,
        edge_dim=env.edge_dim,
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        n_agents=env.num_agents,
        cost_weight=args.cost_weight,
        cbf_weight=args.cbf_weight,
        actor_gnn_layers=args.actor_gnn_layers,
        Vl_gnn_layers=args.Vl_gnn_layers,
        Vh_gnn_layers=args.Vh_gnn_layers,
        rnn_layers=args.rnn_layers,
        lr_actor=args.lr_actor,
        lr_Vl=args.lr_Vl,
        lr_Vh=args.lr_Vh,
        lr_decay=args.lr_decay,
        lr_decay_start=args.lr_decay_start * updates_per_iter,
        lr_decay_end=lr_decay_end * updates_per_iter,
        lr_min_ratio=args.lr_min_ratio,
        max_grad_norm=2.0,
        alpha=args.alpha,
        cbf_eps=args.cbf_eps,
        seed=args.seed,
        batch_size=args.batch_size,
        use_rnn=not args.no_rnn,
        use_lstm=args.use_lstm,
        coef_ent=args.coef_ent,
        rnn_step=args.rnn_step,
        gamma=0.99,
        clip_eps=args.clip_eps,
        lagr_init=args.lagr_init,
        lr_lagr=args.lr_lagr,
        train_steps=(args.cbf_schedule_steps if args.cbf_schedule_steps is not None
                     else args.steps),
        cbf_schedule=not args.no_cbf_schedule,
        cost_schedule=args.cost_schedule,
        gate_warmup_steps=args.gate_warmup_steps,
        comp_margin_frac=args.comp_margin_frac,
        **({'recovery_horizon': args.recovery_horizon} if args.recovery_horizon else {}),
    )

    start_step = 0
    resume_state = None
    if args.resume_dir is not None:
        model_dir, checkpoint_name = _resume_checkpoint(args.resume_dir, args.resume_step)
        checkpoint_dir = model_dir / checkpoint_name
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(checkpoint_dir)
        algo.load(str(model_dir), checkpoint_name)
        state_path = checkpoint_dir / 'trainer_state.pkl'
        if state_path.is_file():
            with state_path.open('rb') as file:
                resume_state = pickle.load(file)
            if resume_state.get('format_version') != 1:
                raise ValueError('Unsupported trainer checkpoint format')
            start_step = int(resume_state['next_step'])
        elif checkpoint_name.isdigit():
            start_step = int(checkpoint_name)
            print('> Legacy checkpoint: weights restored; optimizer and RNG state unavailable.')
        else:
            raise ValueError('Checkpoint has no iteration counter')
        if start_step > args.steps + 1:
            raise ValueError('Checkpoint is beyond requested --steps')

    # Generate a 4 letter random identifier for the run.
    rng_ = np.random.default_rng()
    rand_id = "".join([chr(rng_.integers(65, 91)) for _ in range(4)])

    # set up logger
    start_time = datetime.datetime.now()
    start_time = start_time.strftime("%m%d%H%M%S")
    if not args.debug:
        if not os.path.exists(f"{args.log_dir}/{args.env}/{args.algo}"):
            os.makedirs(f"{args.log_dir}/{args.env}/{args.algo}", exist_ok=True)
    start_time = int(start_time)
    while os.path.exists(f"{args.log_dir}/{args.env}/{args.algo}/seed{args.seed}_{start_time}_{rand_id}"):
        start_time += 1

    log_dir = f"{args.log_dir}/{args.env}/{args.algo}/seed{args.seed}_{start_time}_{rand_id}"
    run_name = "{}_seed{:03}_{}_{}".format(args.algo, args.seed, start_time, rand_id)
    if args.name is not None:
        run_name = "{}_{}_seed{:03}_{}_{}".format(run_name, args.name, args.seed, start_time, rand_id)

    # get training parameters
    train_params = {
        "run_name": run_name,
        "training_steps": args.steps,
        "eval_interval": args.eval_interval,
        "eval_epi": args.eval_epi,
        "save_interval": args.save_interval,
        "wandb_mode": wandb_mode,
        "log_video": not args.no_video and not args.debug,
        "video_dpi": args.video_dpi,
        "start_step": start_step,
        "resume_state": resume_state,
    }

    # create trainer
    trainer = Trainer(
        env=env,
        env_test=env_test,
        algo=algo,
        gamma=0.99,
        log_dir=log_dir,
        n_env_train=args.n_env_train,
        n_env_test=args.n_env_test,
        seed=args.seed,
        params=train_params,
        save_log=not args.debug,
    )

    # save config
    if trainer.wandb_run is not None:
        trainer.wandb_run.config.update(vars(args), allow_val_change=True)
        trainer.wandb_run.config.update(algo.config, allow_val_change=True)
    if not args.debug:
        with open(f"{log_dir}/config.yaml", "w") as f:
            yaml.dump(args, f)
            yaml.dump(algo.config, f)

    # start training
    trainer.train()


def main():
    parser = argparse.ArgumentParser()

    # required arguments
    parser.add_argument("--env", type=str, required=True)
    parser.add_argument("-n", "--num-agents", type=int, required=True)
    parser.add_argument("--algo", type=str, required=True,
                        help="Algorithm name, including dgppo, compose_dgppo, "
                             "compositional_dgppo, compositional_warmup_dgppo, "
                             "compositional_local_dgppo, and "
                             "compositional_penalty_dgppo")
    parser.add_argument("--obs", type=int, required=True)

    # custom arguments
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument('--wandb-mode', choices=['auto', 'online', 'offline', 'disabled'], default='auto')
    parser.add_argument('--no-video', action='store_true', default=False)
    parser.add_argument('--video-dpi', type=int, default=100)
    parser.add_argument('--resume-dir', type=str, default=None)
    parser.add_argument('--resume-step', type=str, default='latest')
    parser.add_argument("--cost-weight", type=float, default=0.)
    parser.add_argument("--n-rays", type=int, default=32)
    parser.add_argument('--full-observation', action='store_true', default=False)
    parser.add_argument('--clip-eps', type=float, default=0.25)
    parser.add_argument('--lagr-init', type=float, default=0.5)
    parser.add_argument('--lr-lagr', type=float, default=1e-7)
    parser.add_argument("--cbf-weight", type=float, default=1.0)
    parser.add_argument("--cbf-schedule-steps", type=int, default=None,
                        help="CBF weight schedule horizon; defaults to --steps")
    parser.add_argument("--gate-warmup-steps", type=int, default=20000,
                        help="Task gate warmup for compositional_warmup_dgppo")
    parser.add_argument("--comp-margin-frac", type=float, default=1.0,
                        help="Fractional safety margin budget theta in [0, 1] for compositional_local_dgppo")
    parser.add_argument("--cbf-eps", type=float, default=1e-2)
    parser.add_argument("--recovery-horizon", type=int, default=0,
                        help="Future certificate steps for retrospective local compensation (0 disables)")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--no-cbf-schedule", action="store_true", default=False)
    parser.add_argument("--cost-schedule", action="store_true", default=False)
    parser.add_argument("--no-rnn", action="store_true", default=False)

    # NN arguments
    parser.add_argument("--actor-gnn-layers", type=int, default=2)
    parser.add_argument("--Vl-gnn-layers", type=int, default=2)
    parser.add_argument("--Vh-gnn-layers", type=int, default=1)
    parser.add_argument("--lr-actor", type=float, default=3e-4)
    parser.add_argument("--lr-Vl", type=float, default=1e-3)
    parser.add_argument("--lr-Vh", type=float, default=1e-3)
    parser.add_argument("--lr-decay", choices=["none", "cosine", "linear"], default="none")
    parser.add_argument("--lr-decay-start", type=int, default=0)
    parser.add_argument("--lr-decay-end", type=int, default=None)
    parser.add_argument("--lr-min-ratio", type=float, default=0.1)
    parser.add_argument("--rnn-layers", type=int, default=1)
    parser.add_argument("--use-lstm", action="store_true", default=False)
    parser.add_argument("--coef-ent", type=float, default=1e-2)
    parser.add_argument("--rnn-step", type=int, default=16)

    # default arguments
    parser.add_argument("--n-env-train", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--n-env-test", type=int, default=32)
    parser.add_argument("--log-dir", type=str, default="./logs")
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-epi", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=50)

    args = parser.parse_args()
    if args.recovery_horizon and args.algo != 'compositional_local_dgppo':
        parser.error('--recovery-horizon requires compositional_local_dgppo')
    train(args)


if __name__ == "__main__":
    main()
