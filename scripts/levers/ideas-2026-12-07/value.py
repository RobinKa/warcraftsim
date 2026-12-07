"""The critic against the material count: how well each tells the winner of a head-to-head game at fixed minutes
(AUC over decided games still running), and the critic's bias by cell (its value at minute 3 against the cell's result).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/value.py

Value: the trace's "value" of each side (its own critic's, the shaped return's scale: about +1 a sure win, -1 a sure
loss, less the shaping's potential). A critic that tells the winner long before the material does means the network
SEES who is winning: the loss is then in what the policy does with it, not in what it perceives.
"""
import sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *


def main():
    G = [g for g in traces() if all(g['sides'][p]['kind'] == 'agent' for p in g['players'])]
    print(len(G), 'head-to-head traces')
    print('\nminute | decided games still running | AUC value lead | AUC material share | AUC both (logit) || mirrors: n | value | material')
    for minute in (1, 2, 3, 4, 6, 8, 10, 15, 20):
        t = minute * 120
        v, m, y, mir = [], [], [], []
        for g in G:
            o = g['outcome'][g['players'][0]]
            if len(g['gt']) <= t + 120 or o == 0:
                continue
            v.append(g['val'][t, 0] - g['val'][t, 1])
            m.append(g['mat'][t, 0] / max(1.0, g['mat'][t].sum()) - 0.5)
            y.append(1.0 if o > 0 else 0.0)
            a, b = (g['sides'][p]['race'] for p in g['players'])
            mir.append(a == b)
        v, m, y, mir = map(np.array, (v, m, y, mir))
        X = np.c_[np.ones(len(y)), v / (v.std() + 1e-9), m / (m.std() + 1e-9)]
        bb, se = logit(X, y, l2=1e-2)
        print(f'  {minute:3d} | {len(y):4d} | {auc(v, y):.3f} | {auc(m, y):.3f} | {auc(X @ bb, y):.3f} || {int(mir.sum()):3d} | '
              f'{auc(v[mir], y[mir]):.3f} | {auc(m[mir], y[mir]):.3f}')
    print('\nthe critic by cell at minute 3: row race vs column race | games | mean value of the row side | its mean result (+1 win, 0 tie, -1 loss)')
    for a in RACES:
        for b in RACES:
            vs, os_ = [], []
            for g in G:
                if len(g['gt']) <= 360:
                    continue
                for j, p in enumerate(g['players']):
                    q = g['players'][1 - j]
                    if g['sides'][p]['race'] == a and g['sides'][q]['race'] == b:
                        vs.append(g['val'][360, j]); os_.append(np.sign(g['outcome'][p]))
            if len(vs) >= 20:
                print(f'  {a:8s} vs {b:8s} | {len(vs):3d} | {np.mean(vs):+.2f} | {np.mean(os_):+.2f}')


if __name__ == '__main__':
    main()
