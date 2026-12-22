"""Frozen CAMAR diagnosis. Deterministic replay, no policy or critic updates."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
from run_st_camar import read, save, notify, EVAL_SEED, SEEDS, COMPOSE

BASE = Path('runs/st/by-seed')
ARMS = ('joint', 'dgppo')


def load_eval(seed, arm):
    return read(BASE / f'seed{seed}' / arm / 'eval.json')


def replay(root, arm):
    import jax
    from dgppo.algo import make_algo
    from dgppo.env import make_env
    from dgppo.algo.compositional_local_dgppo import local_compensation_terms

    assert jax.default_backend() == 'gpu'
    env = make_env('CamarRandomGrid', num_agents=4, num_obs=8, n_rays=32)
    algo = make_algo(COMPOSE if arm == 'joint' else 'dgppo', env=env, node_dim=env.node_dim,
                     edge_dim=env.edge_dim, state_dim=env.state_dim, action_dim=env.action_dim,
                     n_agents=4, Vh_gnn_layers=2, actor_gnn_layers=2, Vl_gnn_layers=2,
                     use_rnn=True, rnn_layers=1, seed=1, cbf_schedule=False, cbf_weight=1.2)
    keys = jax.random.split(jax.random.PRNGKey(EVAL_SEED), 256)

    @jax.jit
    def query(params, graph, states):
        return jax.vmap(jax.vmap(lambda x, s: algo.get_Vh(x, s, {'Vh': params})))(graph, states)

    for seed in SEEDS:
        src = BASE / f'seed{seed}' / arm
        print(arm, seed, flush=True)
        ref = load_eval(seed, arm)
        algo.load(str(src / 'models'), 100000)
        q = algo.det_rollout_fn(algo.params, keys)
        scene = hashlib.sha256(np.asarray(q.graph.states[:, 0]).tobytes()).hexdigest()
        assert scene == ref['summary']['scene_hash']
        h = np.asarray(q.costs)
        goals = np.asarray(q.next_graph.env_states.camar_state.on_goal)
        totals = np.maximum(h, 0).sum((1, 2, 3))
        assert np.isfinite(h).all()
        flag_diff = ((goals[:, -1].all(-1) != ref['completed']) |
                     ((h > 0).any((1, 2, 3)) != ref['collided']))
        cost_diff = ~np.isclose(totals, ref['costs'], atol=1e-4, rtol=1e-4)
        if (flag_diff | cost_diff).sum() > 25:
            raise ValueError('Replay diverged on more than 25 scenes')
        # test_rollout records post-action carry. Rebuild pre-action carry on
        # these same trajectories to isolate query timing from policy noise.
        post = q.rnn_states
        pre = np.concatenate([np.broadcast_to(np.asarray(algo.init_rnn_state),
                                              post[:, :1].shape), np.asarray(post[:, :-1])], axis=1)
        arrays = dict(h=h, goals=goals, scene=scene, actions=np.asarray(q.actions),
                      flag_diff=flag_diff, cost_diff=cost_diff, delta=totals-ref['costs'])
        for timing, carry in [('post', post), ('pre', pre)]:
            v = np.asarray(query(algo.Vh_train_state.params, q.graph, carry))
            assert v.shape == h.shape and np.isfinite(v).all()
            # Pad for the API, never score the fabricated final transition.
            nxt = np.concatenate([v[:, 1:], v[:, -1:]], axis=1)
            gate, penalty, _, residual = map(np.asarray, local_compensation_terms(
                v, nxt, env.dt, algo.alpha, algo.cbf_eps, .7, 8))
            local = (residual <= 0).all(-1)
            orig = np.maximum(residual + algo.cbf_eps, 0).max(-1)
            arrays[timing+'_v'] = v
            arrays[timing+'_local'] = local[:, :-1]
            arrays[timing+'_gate'] = (gate if arm == 'joint' else local)[:, :-1]
            arrays[timing+'_reduced'] = ((orig - penalty.max(-1) > 1e-5) &
                                          (arm == 'joint'))[:, :-1]
            arrays[timing+'_residual'] = residual[:, :-1]
        np.savez(root/f'{arm}-{seed}.npz', **arrays)
        save(root/f'{arm}-{seed}.json', summarize(arrays))
        del q


def summarize(data):
    h = data['h']
    bad = h > 0
    hit = bad.any((1, 2, 3))
    first = bad.any((2, 3)).argmax(1)
    out = dict(flag_diff=np.flatnonzero(data['flag_diff']).tolist(),
               cost_diff=np.flatnonzero(data['cost_diff']).tolist(),
               max_delta=float(np.abs(data['delta']).max()), collisions=int(hit.sum()), episodes=len(hit),
               agent=int(bad[..., 0].any((1, 2)).sum()), obstacle=int(bad[..., 1].any((1, 2)).sum()),
               positive_steps=int(bad.any((2, 3)).sum()), scene=str(data['scene']))
    for timing in ['post', 'pre']:
        v, gate, local, reduced, residual = [data[timing+'_'+k] for k in
                                             ('v', 'gate', 'local', 'reduced', 'residual')]
        stats = {}
        for i in np.flatnonzero(hit):
            t = int(first[i])
            who = bad[i, t]
            agents = who.any(-1)
            window = slice(max(0, t-8), t)
            event = dict(step=t, channels=np.flatnonzero(who.any(0)).tolist(),
                         cost=float(np.maximum(h[i], 0).sum()),
                         positive_steps=int(bad[i].any((1, 2)).sum()),
                         warning_before=bool((v[i, window][:, who] > 0).any()),
                         warning_at=bool((v[i, t][who] > 0).any()),
                         local_violation=bool((residual[i, window][:, who] > 0).any()),
                         gate_closed=bool((~gate[i, window][:, agents]).any()),
                         extra=bool((gate[i, window] & ~local[i, window])[:, agents].any()),
                         reduced=bool(reduced[i, window][:, agents].any()),
                         truncated=t>119)
            if t:
                event['last_all_allowed'] = bool(gate[i, t-1, agents].all())
                event['last_extra'] = bool((gate[i, t-1] & ~local[i, t-1])[agents].any())
            stats[str(i)] = event
        out[timing] = stats
    return out


def watch(root, thread):
    start = time.monotonic()
    status = dict(status='running', checked={})
    while True:
        try:
            for arm in ARMS:
                for seed in SEEDS:
                    key = f'{arm}-{seed}'
                    if key in status['checked']:
                        continue
                    src = BASE/f'seed{seed}'/arm/'models/100000'
                    assert all((src/f).stat().st_size for f in ['actor.pkl','Vh.pkl','Vl.pkl','trainer_state.pkl'])
                    if not (root/(key+'.json')).exists():
                        continue
                    with np.load(root/(key+'.npz')) as data:
                        r = summarize(data)
                    assert r == read(root/(key+'.json'))
                    ref = load_eval(seed, arm)['summary']
                    assert r['scene'] == ref['scene_hash']
                    with np.load(root/(key+'.npz')) as data:
                        ev = load_eval(seed, arm)
                        changed = ((data['goals'][:, -1].all(-1) != ev['completed']) |
                                   ((data['h'] > 0).any((1, 2, 3)) != ev['collided']))
                        assert r['flag_diff'] == np.flatnonzero(changed).tolist()
                        assert len(set(r['flag_diff']+r['cost_diff'])) <= 25
                    status['checked'][key] = {k:v for k,v in r.items() if k not in ('pre','post')}
                state = root/(arm+'.json')
                if state.exists():
                    obj = read(state)
                    if obj['status']=='failed':
                        raise RuntimeError(obj)
                    if obj['status']=='running':
                        os.kill(obj['pid'], 0)
                elif time.monotonic()-start>120:
                    raise TimeoutError(arm)
            if len(status['checked'])==6:
                assert len({r['scene'] for r in status['checked'].values()})==1
                status['status']='completed'
            elif time.monotonic()-start>1800:
                raise TimeoutError('30 minutes')
        except Exception as e:
            status.update(status='failed',error=repr(e))
        save(root/'status.json',status)
        print(status,flush=True)
        if status['status']!='running':
            break
        time.sleep(30)
    notify(root/'notified',thread,'CAMAR 三 seed 碰撞前证书诊断 v2 结束，状态 '+status['status']+
           '。请核对 '+str(root.resolve())+'，比较双方都未完成的场景、碰撞类型、预警与补偿放行，给出下一步安全优化建议。')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--arm',choices=ARMS)
    group.add_argument('--watch')
    args=parser.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    if args.watch:
        watch(args.root,args.watch)
    else:
        state=args.root/(args.arm+'.json')
        save(state,dict(status='running',pid=os.getpid()))
        try:
            replay(args.root,args.arm)
        except BaseException as e:
            save(state,dict(status='failed',error=repr(e)))
            raise
        save(state,dict(status='completed'))
