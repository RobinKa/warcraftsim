"""The first hero death as the pivot of head-to-head games (traces: each side's heroes alive, each step).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/herofirst.py

For each head-to-head trace: the first step at which a side's hero count alive falls (a death), which side, the
minute, both sides' material just before (20 s earlier), and who won.
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *


def first_death(g, j):
    alive = g['hero'][:, j, 1]
    d = np.flatnonzero(np.diff(alive) < 0)
    return int(d[0]) + 1 if len(d) else None


def main():
    G = [g for g in traces() if all(g['sides'][p]['kind'] == 'agent' for p in g['players'])]
    print(len(G), 'head-to-head traces')
    rec = []
    for g in G:
        ps = g['players']
        races = [g['sides'][p]['race'] for p in ps]
        t = [first_death(g, 0), first_death(g, 1)]
        won0 = sc(g['outcome'][ps[0]])
        end = len(g['gt'])
        if t[0] is None and t[1] is None:
            rec.append(dict(first=None, races=races, won0=won0, end=end))
            continue
        j = 0 if (t[1] is None or (t[0] is not None and t[0] <= t[1])) else 1
        tt = t[j]
        pre = max(0, tt - 40)
        m = g['mat'][pre]
        v = g['val'][pre]
        lvl = g['hero'][pre, :, 2]
        rec.append(dict(first=j, t=tt, races=races, won0=won0, end=end, share=m[j] / max(1.0, m.sum()),
                        vdiff=float(v[j] - v[1 - j]), lvl=lvl.copy(), other=t[1 - j],
                        won=won0 if j == 0 else 1 - won0))
    D = [r for r in rec if r['first'] is not None]
    print(f'a hero died in {len(D)} of {len(rec)} games; games without: {len(rec) - len(D)}')
    m, se, n = mean_se([r['won'] for r in D])
    print(f'the side whose hero dies first scores {m:.3f} +-{se:.3f} (n={n})')
    mir = [r for r in D if r['races'][0] == r['races'][1]]
    m, se, n = mean_se([r['won'] for r in mir])
    print(f'  mirrors: {m:.3f} +-{se:.3f} (n={n})')
    for race in RACES:
        m, se, n = mean_se([r['won'] for r in mir if r['races'][0] == race])
        print(f'    {race}: {m:.3f} +-{se:.3f} (n={n})')
    print('first death minute: quartiles', np.round(np.percentile([r['t'] / 120 for r in D], [10, 25, 50, 75, 90]), 1),
          '; game end minute: median', np.round(np.median([r['end'] / 120 for r in D]), 1))
    print('by the minute of the first death (all cells | mirrors):')
    for lo, hi in ((0, 4), (4, 5), (5, 6), (6, 8), (8, 12), (12, 99)):
        a = [r['won'] for r in D if lo <= r['t'] / 120 < hi]
        b = [r['won'] for r in mir if lo <= r['t'] / 120 < hi]
        print(f'  minute {lo}-{hi}: {np.mean(a) if a else float("nan"):.3f} +-{mean_se(a)[1]:.3f} (n={len(a)}) | '
              f'{np.mean(b) if b else float("nan"):.3f} +-{mean_se(b)[1]:.3f} (n={len(b)})')
    print('mirrors, by the dying side\'s share of material 20 s before its hero died:')
    for lo, hi in ((0, 0.45), (0.45, 0.48), (0.48, 0.52), (0.52, 0.55), (0.55, 1)):
        a = [r['won'] for r in mir if lo <= r['share'] < hi]
        print(f'  share {lo:.2f}-{hi:.2f}: {np.mean(a) if a else float("nan"):.3f} +-{mean_se(a)[1]:.3f} (n={len(a)})')
    print('all cells, the dying side\'s value minus the other\'s, 20 s before (was it expected?):')
    for lo, hi in ((-9, -0.3), (-0.3, -0.1), (-0.1, 0.1), (0.1, 0.3), (0.3, 9)):
        a = [r['won'] for r in D if lo <= r['vdiff'] < hi]
        print(f'  value diff {lo:+.1f}..{hi:+.1f}: {np.mean(a) if a else float("nan"):.3f} +-{mean_se(a)[1]:.3f} (n={len(a)})')
    # logistic: mirrors, win of side 0 on (material share diff, first death side) at the first death
    X, y = [], []
    for r in mir:
        s = 1 if r['first'] == 0 else -1
        X.append([s, (r['share'] - 0.5) * 2 * s * 10])  # side 0's material lead in tenths of the total
        y.append(r['won0'])
    b, se = logit(np.array(X), np.array(y))
    print(f'mirrors, logit P(side 0 wins) on [its hero died first, its material lead per 10% of the total] (no intercept):')
    print(f'  hero died first: {ELO * b[0]:+.0f} +-{ELO * se[0]:.0f} Elo; material lead per 10%: {ELO * b[1]:+.0f} +-{ELO * se[1]:.0f} Elo')
    # how long after the first death does the other side's hero die, if ever
    oth = [r for r in D if r['other'] is not None]
    print(f'the other side\'s hero also dies later in {len(oth)} of {len(D)} games')


if __name__ == '__main__':
    main()
