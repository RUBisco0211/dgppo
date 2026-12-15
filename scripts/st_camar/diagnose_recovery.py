"""Compare retrospective eligibility on frozen, contiguous post-carry certificates."""
import argparse
import json
from pathlib import Path

import numpy as np
from dgppo.algo.compositional_local_dgppo import local_compensation_terms


def diagnose(v, h, dt, alpha, eps, horizon=8):
    args = (v[:, :-1], v[:, 1:], float(dt), float(alpha), float(eps))
    g, _, _, r = map(np.asarray, local_compensation_terms(*args))
    extra = g & (r > 0).any(-1)
    b, t = v.shape[:2]
    bad = (h > 0).any((2, 3))
    first = np.where(bad.any(1), bad.argmax(1), t)
    who = (h[np.arange(b), np.minimum(first, t-1)] > 0).any(-1)
    gap = first[:, None] - np.arange(t-1)[None, :]
    full = (np.arange(t-1) + horizon + 1 < t)[None, :, None]
    pre = ((gap > 0) & (gap <= 10))[:, :, None] & who[:, None, :]
    masks = {'clean': (first == t)[:, None, None],
             'pre10': pre & (first < t)[:, None, None],
             'all': True}
    comparisons = {'recovery': dict(recovery_horizon=horizon),
                   'theta07': dict(comp_margin_frac=.7),
                   'joint': dict(comp_margin_frac=.7, recovery_horizon=horizon)}
    # Training excludes a final bootstrap. Add one unused slot to match that layout.
    padded = (v, np.concatenate((v[:, 1:], v[:, -1:]), axis=1), *args[2:])
    gates = {k: np.asarray(local_compensation_terms(*padded, **kw)[0])[:, :-1]
             for k, kw in comparisons.items()}
    np.testing.assert_array_equal(gates['joint'], gates['theta07'] & gates['recovery'])
    out = dict(episodes=b, collisions=int((first<t).sum()), horizon=horizon)
    for name, mask in masks.items():
        selected = mask & extra & full
        incremental = selected & gates['recovery'] & ~gates['joint']
        row = dict(eligible=int(selected.sum()), censored=int((mask & extra & ~full).sum()),
                   added_by_theta=int(incremental.sum()),
                   added_episodes=int(incremental.any((1, 2)).sum()),
                   episodes=int(selected.any((1, 2)).sum()))
        for k, candidate in gates.items():
            closed = selected & ~candidate
            row[k] = dict(closed=int(closed.sum()), episodes=int(closed.any((1, 2)).sum()))
        out[name] = row
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    z = np.load(args.archive)
    result = diagnose(*(z[k] for k in ('v', 'h', 'dt', 'alpha', 'eps')))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    print(result)
