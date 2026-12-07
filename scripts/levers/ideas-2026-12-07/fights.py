"""The first push and the first fight of head-to-head games, from the traces and the orders' places.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/fights.py

Per game and side:
  push      the first step at which 4+ of the side's units (not buildings) had, within the last 10 s, an attack-move
            aimed within NEAR of the enemy's base (the base: the median of the side's first building orders)
  material  the trace's material (the shaping's: units and buildings at cost x hit points)
The first fight: the first 10 s window in which either side's material falls by 150+ after minute 2.
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *

NEAR = 2200.0
WIN = 20  # steps (10 s)


def pushes(g, p, q, near=NEAR, k=4):
    """Steps at which side p has k+ units with a fresh attack-move near q's base."""
    bq = g['base'].get(q)
    if bq is None:
        return []
    ev = sorted((t, u) for t, u, x, y, kd in g['atk'].get(p, []) if kd != 'building'
                and (x - bq[0]) ** 2 + (y - bq[1]) ** 2 < near ** 2)
    out, win = [], collections.deque()
    for t, u in ev:
        win.append((t, u))
        while win and win[0][0] < t - WIN:
            win.popleft()
        if len({u for _, u in win}) >= k:
            out.append(t)
    return out


def game(g):
    ps = g['players']
    if len(g['base']) < 2 or any(g['sides'][p]['kind'] != 'agent' for p in ps):
        return None
    T = len(g['gt'])
    mat = g['mat']
    d = {'g': g, 'T': T, 'end': float(g['gt'][-1])}
    for j, p in enumerate(ps):
        q = ps[1 - j]
        pu = pushes(g, p, q)
        d[f'push{j}'] = pu[0] if pu else None
        d[f'npush{j}'] = len(pu)
    # first fight: a 10 s fall of 150+ in either side's material after minute 2
    ff = None
    for t in range(240, T):
        for j in (0, 1):
            if mat[max(0, t - WIN):t, j].max() - mat[t, j] >= 150:
                ff = t
                break
        if ff is not None:
            break
    d['ff'] = ff
    return d


def main():
    G = [d for d in (game(g) for g in traces()) if d is not None]
    print(len(G), 'head-to-head traces with both bases')
    first = []
    for d in G:
        g = d['g']
        ps = g['players']
        a, b = d['push0'], d['push1']
        d['won0'] = sc(g['outcome'][ps[0]])
        if a is None and b is None:
            first.append(None)
            continue
        j = 0 if (b is None or (a is not None and a <= b)) else 1
        first.append(j)
        d['first'] = j
    n_none = sum(1 for f in first if f is None)
    print('no push by either side:', n_none)
    # the first pusher's score, by matchup kind and by the push's minute
    def score(ds):
        s = [d['won0'] if d['first'] == 0 else 1 - d['won0'] for d in ds]
        return mean_se(s)
    P = [d for d in G if d.get('first') is not None]
    m, se, n = score(P)
    print(f'first pusher wins: {m:.3f} +-{se:.3f} (n={n})')
    mir = [d for d in P if d['g']['sides'][d['g']['players'][0]]['race'] == d['g']['sides'][d['g']['players'][1]]['race']]
    m, se, n = score(mir)
    print(f'  mirrors: {m:.3f} +-{se:.3f} (n={n})')
    for race in RACES:
        ds = [d for d in mir if d['g']['sides'][d['g']['players'][0]]['race'] == race]
        m, se, n = score(ds)
        print(f'    {race}: {m:.3f} +-{se:.3f} (n={n})')
    print('  by the first push\'s minute (all cells / mirrors):')
    for lo, hi in ((0, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 12), (12, 99)):
        def sel(ds):
            return [d for d in ds if lo * 120 <= d[f"push{d['first']}"] < hi * 120]
        m, se, n = score(sel(P))
        m2, se2, n2 = score(sel(mir))
        print(f'    minute {lo}-{hi}: {m:.3f} +-{se:.3f} (n={n}) / {m2:.3f} +-{se2:.3f} (n={n2})')
    # the pusher's material share at the push, and the result
    print('  mirrors, by the first pusher\'s share of both sides\' material at the push:')
    rows_ = []
    for d in mir:
        j = d['first']
        t = min(d[f'push{j}'], d['T'] - 1)
        m_ = d['g']['mat'][t]
        share = m_[j] / max(1.0, m_[0] + m_[1])
        rows_.append((share, d['won0'] if j == 0 else 1 - d['won0'], d))
    for lo, hi in ((0, 0.47), (0.47, 0.5), (0.5, 0.53), (0.53, 1.0)):
        s = [w for sh, w, _ in rows_ if lo <= sh < hi]
        m, se, n = mean_se(s)
        print(f'    share {lo:.2f}-{hi:.2f}: {m:.3f} +-{se:.3f} (n={n})')
    # time of the pushes
    t0 = [d[f"push{d['first']}"] / 120 for d in P]
    print('first push minute: quartiles', np.round(np.percentile(t0, [10, 25, 50, 75, 90]), 1))
    both = [abs(d['push0'] - d['push1']) / 120 for d in G if d['push0'] is not None and d['push1'] is not None]
    print('both sides push in', len(both), 'games; gap between the two first pushes, minutes: quartiles',
          np.round(np.percentile(both, [25, 50, 75]), 1))
    import pickle
    pickle.dump([{k: v for k, v in d.items() if k != 'g'} | {'stem': d['g']['stem']} for d in G], open(CACHE + '/fights.pkl', 'wb'))


if __name__ == '__main__':
    main()
