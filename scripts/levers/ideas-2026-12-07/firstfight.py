"""The first big fight of each head-to-head game: where it is, who was the attacker, who came out ahead, who won.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/firstfight.py

The first big fight: the first step after minute 2.5 at which both sides together lost 300+ material within 20 s
(each side's fall from its running maximum of the window). Its place: the median aim of both sides' attack-moves from
30 s before to 20 s after, classed by the distance to the bases (within HOME of one: that side defends).
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *
from decisive import place, HOME

W = 40  # steps (20 s)


def fight(g):
    mat = g['mat']
    T = len(mat)
    for t in range(300 + W, T):
        seg = mat[t - W:t + 1]
        loss = (seg.max(0) - seg[-1]).clip(min=0)
        if loss.sum() >= 300 and loss.min() >= 60:
            return t - W
    return None


def main():
    G = [g for g in traces() if all(g['sides'][p]['kind'] == 'agent' for p in g['players']) and len(g['base']) == 2]
    rec = []
    for g in G:
        ps = g['players']
        t = fight(g)
        if t is None:
            continue
        pt = place(g, t - 60, t + 40)
        if pt is None:
            continue
        d = [np.hypot(pt[0] - g['base'][p][0], pt[1] - g['base'][p][1]) for p in ps]
        defender = 0 if d[0] < HOME else 1 if d[1] < HOME else None
        mat = g['mat']
        t1 = min(len(mat) - 1, t + 180)
        swing = (mat[t1, 0] - mat[t, 0]) - (mat[t1, 1] - mat[t, 1])  # side 0's gain over side 1, 90 s
        rec.append(dict(t=t, minute=t / 120, defender=defender, races=[g['sides'][p]['race'] for p in ps],
                        won0=sc(g['outcome'][ps[0]]), swing0=float(swing), share0=float(mat[t, 0] / mat[t].sum()),
                        lvl=g['hero'][t, :, 2].copy(), val=g['val'][t].copy()))
    print(len(rec), 'games with a first big fight; minute quartiles',
          np.round(np.percentile([r['minute'] for r in rec], [10, 25, 50, 75, 90]), 1))
    c = collections.Counter('a base' if r['defender'] is not None else 'between' for r in rec)
    print('place:', dict(c))
    print('\nthe DEFENDER (the side at whose base the first big fight is): race vs the attacker\'s race')
    print('cell (defender vs attacker) | n | defender wins the fight (swing > 0) | defender wins the game | the cell\'s game score overall (rows)')
    cell = collections.defaultdict(list)
    for r in rec:
        if r['defender'] is None:
            continue
        j = r['defender']
        cell[(r['races'][j], r['races'][1 - j])].append((1.0 if (r['swing0'] > 0) == (j == 0) else 0.0,
                                                           r['won0'] if j == 0 else 1 - r['won0']))
    tot = []
    for a in RACES:
        for b in RACES:
            v = cell.get((a, b), [])
            if not v:
                continue
            f, w = np.mean([x[0] for x in v]), np.mean([x[1] for x in v])
            tot += v
            print(f'  {a:8s} vs {b:8s} | {len(v):3d} | {f:.2f} | {w:.3f} +-{mean_se([x[1] for x in v])[1]:.3f}')
    print(f'  all | {len(tot)} | {np.mean([x[0] for x in tot]):.2f} | {np.mean([x[1] for x in tot]):.3f}')
    mir = [x for (a, b), v in cell.items() if a == b for x in v]
    print(f'  mirrors | {len(mir)} | fight {np.mean([x[0] for x in mir]):.3f} +-{mean_se([x[0] for x in mir])[1]:.3f} | game {np.mean([x[1] for x in mir]):.3f} +-{mean_se([x[1] for x in mir])[1]:.3f}')
    # who attacks whom by cell: share of first fights at each side's base
    print('\nwhere the first big fight is, by cell (row race vs column race): at the row\'s base / between / at the column\'s base')
    loc = collections.defaultdict(lambda: [0, 0, 0])
    for r in rec:
        a, b = r['races']
        k = 1 if r['defender'] is None else (0 if r['defender'] == 0 else 2)
        loc[(a, b)][k] += 1
        loc[(b, a)][2 - k] += 1
    for a in RACES:
        print(f'  {a:8s}', ' | '.join(f"{b[:2]} {loc[(a, b)][0] / max(1, sum(loc[(a, b)])):.2f}/{loc[(a, b)][1] / max(1, sum(loc[(a, b)])):.2f}/{loc[(a, b)][2] / max(1, sum(loc[(a, b)])):.2f} (n={sum(loc[(a, b)]) // (2 if a == b else 1)})" for b in RACES))
    # the fight's winner wins the game?
    w = [(r['won0'] if r['swing0'] > 0 else 1 - r['won0']) for r in rec if r['swing0'] != 0]
    print(f'\nthe side that comes out of the first big fight ahead (90 s swing) wins the game: {np.mean(w):.3f} +-{mean_se(w)[1]:.3f} (n={len(w)})')
    m = [(r['won0'] if r['swing0'] > 0 else 1 - r['won0']) for r in rec if r['swing0'] != 0 and r['races'][0] == r['races'][1]]
    print(f'  mirrors: {np.mean(m):.3f} +-{mean_se(m)[1]:.3f} (n={len(m)})')
    # mirrors: logistic of the fight's swing sign on [defender, material share lead, hero level lead, value lead]
    X, y = [], []
    for r in rec:
        if r['races'][0] != r['races'][1]:
            continue
        dfd = 0 if r['defender'] is None else (1 if r['defender'] == 0 else -1)
        X.append([dfd, (r['share0'] - 0.5) * 20, r['lvl'][0] - r['lvl'][1], (r['val'][0] - r['val'][1])])
        y.append(r['won0'])
    b, se = logit(np.array(X), np.array(y))
    print('\nmirrors, logit P(side 0 wins the game) at the first big fight, no intercept (Elo +-SE):')
    for name, bb, ss in zip(('defends (fight at own base)', 'material lead, per 10% of the total', 'hero level lead, per level', 'value lead, per 1.0'), b, se):
        print(f'  {name}: {ELO * bb:+.0f} +-{ELO * ss:.0f}')
    import pickle
    pickle.dump(rec, open(CACHE + '/firstfight.pkl', 'wb'))


if __name__ == '__main__':
    main()
