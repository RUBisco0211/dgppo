"""Frozen-policy diagnosis only: no training or parameter updates."""
import argparse
import functools
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml

from dgppo.algo import make_algo


def allocation(d, adj):
    p, s = np.maximum(d, 0), np.maximum(-d, 0)
    demand = np.einsum('...jk,...km->...jm', adj, p)
    rate = np.divide(s, demand, out=np.zeros_like(s), where=demand > 0)
    inflow = p * np.einsum('...ij,...jm->...im', adj, rate)
    return np.maximum(p - inflow, 0), inflow


def terms(v, nv, adj, dt, alpha, eps):
    d = (nv - v) / dt + alpha * v
    p, s = np.maximum(d, 0), np.maximum(-d, 0)
    n = v.shape[-2]
    reach = adj.copy() | np.eye(n, dtype=bool)
    for k in range(n):
        reach |= reach[..., :, k, None] & reach[..., None, k, :]
    P, Q = p.sum(-2, keepdims=True), s.sum(-2, keepdims=True)
    ratio = np.minimum(np.divide(Q, P, out=np.zeros_like(Q), where=P > 0), 1)
    cp = np.einsum('...ij,...jm->...im', reach, p)
    cq = np.einsum('...ij,...jm->...im', reach, s)
    cr = np.minimum(np.divide(cq, cp, out=np.zeros_like(cq), where=cp > 0), 1)
    b1, inflow = allocation(d, adj)
    safe = (v <= 0).all(axis=(-2, -1), keepdims=True)
    original_penalty = np.maximum(d + eps, 0)
    out = {}
    for name, residual in [('dgppo', p), ('global', (1-ratio)*p), ('b1', b1), ('b2', (1-cr)*p)]:
        raw = np.where(safe, np.maximum(residual, np.maximum(nv/dt, 0)), p)
        penalty = np.where(safe, np.minimum(np.maximum(raw+eps, 0), original_penalty), original_penalty)
        out[name] = {'allowed': (raw <= 0).all(-1), 'penalty': penalty.max(-1)}
    return out, d, safe.squeeze((-2, -1)), reach, inflow


def selftest():
    from dgppo.algo.compositional_local_dgppo import local_compensation_terms
    rng = np.random.default_rng(20261208)
    cases = 0
    for n in (1, 3, 7):
        v = -rng.uniform(.01, 2, (500, n, 2))
        nv = v + rng.normal(0, .5, v.shape)
        a = rng.random((500, n, n)) < .4
        a = (a | a.swapaxes(-1,-2)) & ~np.eye(n, dtype=bool)
        out,d,_,reach,inflow = terms(v,nv,a,.03,10,.01)
        p,s = np.maximum(d,0),np.maximum(-d,0)
        assert np.all(np.minimum(p,inflow).sum(-2) <= s.sum(-2)+1e-9)
        for name in out:
            assert np.all(out[name]['penalty'] <= out['dgppo']['penalty']+1e-9)
        for left,right in [('dgppo','b1'),('b1','b2'),('b2','global')]:
            assert np.all(~out[left]['allowed'].all(-1) | out[right]['allowed'].all(-1))
        empty,*_ = terms(v,nv,np.zeros_like(a),.03,10,.01)
        full,*_ = terms(v,nv,np.broadcast_to(~np.eye(n,dtype=bool),a.shape),.03,10,.01)
        np.testing.assert_array_equal(empty['b1']['allowed'],empty['dgppo']['allowed'])
        np.testing.assert_allclose(empty['b1']['penalty'],empty['dgppo']['penalty'])
        np.testing.assert_array_equal(full['b1']['allowed'],full['global']['allowed'])
        np.testing.assert_allclose(full['b1']['penalty'],full['global']['penalty'],atol=1e-9)
        D=np.einsum('tjk,tkm->tjm',a,p)
        rate=np.divide(s,D,out=np.zeros_like(s),where=D>0)
        offers=a[...,None]*p[:,:,None,:]*rate[:,None,:,:] # [time, receiver, supplier, channel]
        acceptance=np.minimum(np.divide(p,inflow,out=np.zeros_like(p),where=inflow>0),1)
        accepted=offers*acceptance[:,:,None,:]
        beta=.03*(accepted.sum(2)-accepted.sum(1))
        np.testing.assert_allclose(beta.sum(1),0,atol=1e-9)
        assert np.all(accepted.sum(1)<=s+1e-9)
        passed=out['b1']['allowed'].all(-1)
        assert np.all(beta[passed]>=.03*d[passed]-1e-9)
        assert np.all(beta[passed]<=-.7*v[passed]+1e-9)
        # Match existing JAX global implementation on its float32 inputs.
        vf,nvf=v.astype('float32'),nv.astype('float32')
        actual=local_compensation_terms(jnp.asarray(vf[None]),jnp.asarray(nvf[None]),.03,10,.01)
        reference,*_=terms(vf,nvf,a,.03,10,.01)
        np.testing.assert_array_equal(np.asarray(actual[0])[0],reference['global']['allowed'])
        np.testing.assert_allclose(np.asarray(actual[1])[0].max(-1),reference['global']['penalty'],atol=1e-5)
        cases+=len(v)
    print(f'SELFTEST_OK {cases} random graph/transitions, two channels; endpoints, budget, witness, inclusion, baseline agreement',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--agents',type=int,default=3)
    ap.add_argument('--episodes',type=int,default=64)
    ap.add_argument('--checkpoint',default='100001')
    ap.add_argument('--reference',type=Path)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--stochastic',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        selftest(); return
    from dgppo.env import make_env
    with (args.run/'config.yaml').open() as f:
        c=yaml.load(f,Loader=yaml.UnsafeLoader)
    env=make_env(c.env,num_agents=args.agents,num_obs=c.obs)
    algo=make_algo(algo=c.algo,env=env,node_dim=env.node_dim,edge_dim=env.edge_dim,state_dim=env.state_dim,
        action_dim=env.action_dim,n_agents=args.agents,actor_gnn_layers=c.actor_gnn_layers,
        Vl_gnn_layers=c.Vl_gnn_layers,Vh_gnn_layers=c.Vh_gnn_layers,seed=c.seed,use_rnn=c.use_rnn,
        rnn_layers=c.rnn_layers,use_lstm=c.use_lstm,alpha=c.alpha,cbf_eps=c.cbf_eps,cbf_weight=c.cbf_weight)
    model=args.run/'models'/args.checkpoint
    fingerprints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model.glob('*.pkl')}
    algo.load(str(args.run/'models'),args.checkpoint)
    from dgppo.trainer.utils import test_rollout
    from dgppo.utils.utils import jax_jit_np
    if args.stochastic:
        def sampled_actor(g, rnn, key):
            action, _, nrnn = algo.step(g, rnn, key)
            return action, nrnn
        actor = jax.jit(sampled_actor)
    else:
        actor = jax.jit(algo.act)
    rollout_fn = jax_jit_np(functools.partial(test_rollout, env, actor,
        algo.init_rnn_state, stochastic=args.stochastic))
    value_fn = jax_jit_np(jax.vmap(algo.get_Vh))
    position_fn = jax_jit_np(jax.vmap(lambda g: g.type_states(0,args.agents)[:,:2]))
    def rollout(key):
        # Keep the original evaluator's compiled actor and rollout unchanged.
        data = rollout_fn(key)
        # test_rollout stores post-action RNN state; training rollout stores pre-action state.
        pre = np.concatenate([np.asarray(algo.init_rnn_state)[None],data.rnn_states[:-1]],axis=0)
        return (value_fn(data.graph,pre),value_fn(data.next_graph,data.rnn_states),
                position_fn(data.graph),data.costs,data.rewards)
    keys=jr.split(jr.PRNGKey(1234),1000)[:args.episodes]
    records=[]; totals={}; counts={}; samples=[]
    reference=json.loads(args.reference.read_text()) if args.reference else None
    for index,key in enumerate(keys):
        v,nv,pos,cost,reward=map(np.asarray,rollout(key))
        samples.append((v,nv,pos,cost,reward))
        assert all(np.isfinite(x).all() for x in (v,nv,pos,cost,reward))
        adj=(np.linalg.norm(pos[:,:,None,:]-pos[:,None,:,:],axis=-1)<env.params['comm_radius']) & ~np.eye(args.agents,dtype=bool)
        out,d,safe,reach,inflow=terms(v,nv,adj,env.dt,c.alpha,c.cbf_eps)
        episode={'index':index,'reward':float(reward.sum()),'cost':float(np.maximum(cost,0).max(axis=(-2,-1)).sum()),
                 'unsafe_agents':int((cost>1e-6).any(axis=(0,-1)).sum())}
        if reference:
            ref=reference['episodes'][index]
            episode['reference_delta'] = {'reward':episode['reward']-ref['reward'],
                'cost':episode['cost']-ref['cost'], 'unsafe_agents':episode['unsafe_agents']-ref['unsafe_agents']}
            episode['reference_within_tolerance'] = (abs(episode['reference_delta']['reward'])<2e-4
                and abs(episode['reference_delta']['cost'])<2e-3 and episode['reference_delta']['unsafe_agents']==0)
        unsafe=(cost>1e-6).any(-1)
        masks={'all':np.ones_like(unsafe),'safe_episodes':np.full_like(unsafe,not unsafe.any())}
        for window in (5,10):
            mask=np.zeros_like(unsafe)
            for agent in range(args.agents):
                times=np.flatnonzero(unsafe[:,agent])
                if len(times):
                    first=int(times[0]); mask[max(0,first-window):first,agent]=True
            masks[f'pre_collision_{window}']=mask
        local=out['dgppo']['allowed']; glob=out['global']['allowed']
        episode['groups']={}
        for name,mask in masks.items():
            metrics={'samples':int(mask.sum()),'current_safe':int((mask & safe[:,None]).sum()),
                'global_allowed':int((mask & glob).sum()),'dgppo_allowed':int((mask & local).sum()),
                'global_compensation_enabled':int((mask & glob & ~local).sum())}
            for method in ('b1','b2'):
                allowed=out[method]['allowed']
                metrics[method+'_blocks_global']=int((mask & glob & ~allowed).sum())
                metrics[method+'_opens_global']=int((mask & ~glob & allowed).sum())
                metrics[method+'_allowed']=int((mask & allowed).sum())
                metrics[method+'_penalty_sum']=float(out[method]['penalty'][mask].sum())
            metrics['global_penalty_sum']=float(out['global']['penalty'][mask].sum())
            episode['groups'][name]=metrics
            for k,x in metrics.items(): totals.setdefault(name,{}); totals[name][k]=totals[name].get(k,0)+x
        episode['pre_collision_b1_changed']=bool(episode['groups']['pre_collision_10']['b1_blocks_global'])
        for k,x in {'steps':len(v),'complete_graph_steps':int(adj.sum((-2,-1)).__eq__(args.agents*(args.agents-1)).sum()),
                    'connected_steps':int(reach.all(axis=(-2,-1)).sum()),'degree_sum':int(adj.sum()),
                    'isolated_node_steps':int((adj.sum(-1)==0).sum())}.items(): counts[k]=counts.get(k,0)+x
        records.append(episode)
        if (index+1)%8==0:
            print(f'agents={args.agents} episodes={index+1}/{args.episodes} collisions={sum(e["unsafe_agents"]>0 for e in records)}',flush=True)
    assert fingerprints=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model.glob('*.pkl')}
    result={'run':str(args.run),'checkpoint':args.checkpoint,'seed':1234,'agents':args.agents,'stochastic':args.stochastic,
        'model_sha256':fingerprints,'reference_reproduced':(all(e['reference_within_tolerance'] for e in records) if reference else None),'rnn_alignment':'pre-action state, next value uses post-action state',
        'groups':totals,'graph_counts':counts,'collision_episodes':sum(e['unsafe_agents']>0 for e in records),
        'collision_episodes_with_b1_pre10_change':sum(e['pre_collision_b1_changed'] for e in records),'episodes':records}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    sample_path = args.out.with_suffix('.npz')
    np.savez_compressed(sample_path, **{name:np.stack([sample[i] for sample in samples])
        for i,name in enumerate(('values','next_values','positions','costs','rewards'))})
    result['samples_file']=str(sample_path)
    result['implementation']='NumPy reference allocation on frozen JAX critic outputs'
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print('DIAGNOSTIC_OK',args.out,flush=True)

if __name__=='__main__': main()
