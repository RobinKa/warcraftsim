"""What material in hand before any contact is worth: head-to-head traces, each side's material (units and buildings
at cost x hit points) at fixed early times, within cell (own race x opponent race), per race.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/early_material.py

Before minute ~3.5 no army has met (firstfight.py: the first big fight at a median of minute 4.3, 10th pct 3.0), so
a side's material then is its opening's efficiency, a draw of the policy's sampling: its effect is close to causal.
"""
import sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *


def main():
    G = [g for g in traces() if all(g['sides'][p]['kind'] == 'agent' for p in g['players']) and len(g['gt']) > 600]
    print(len(G), 'head-to-head traces of 5+ minutes')
    cells = [(a, b) for a in RACES for b in RACES]
    for minute in (1.0, 2.0, 2.5, 3.0):
        t = int(minute * 120)
        stats = {}
        for race in RACES:
            v = np.array([g['mat'][t, j] for g in G for j, p in enumerate(g['players']) if g['sides'][p]['race'] == race])
            stats[race] = (v.mean(), v.std())
        X = np.zeros((len(G), len(cells) + 4))
        y = np.zeros(len(G))
        for i, g in enumerate(G):
            a, b = (g['sides'][p]['race'] for p in g['players'])
            X[i, cells.index((a, b))] = 1
            X[i, len(cells) + RACES.index(a)] += (g['mat'][t, 0] - stats[a][0]) / stats[a][1]
            X[i, len(cells) + RACES.index(b)] -= (g['mat'][t, 1] - stats[b][0]) / stats[b][1]
            y[i] = sc(g['outcome'][g['players'][0]])
        bb, se = logit(X, y, l2=1e-2)
        print(f'\nminute {minute}: material mean / SD by race, and Elo per +1 SD (+-SE); per +100 material')
        for k, race in enumerate(RACES):
            e = ELO * bb[len(cells) + k]
            print(f'  {race:8s} | {stats[race][0]:5.0f} / {stats[race][1]:4.0f} | {e:+5.0f} +-{ELO * se[len(cells) + k]:3.0f} | {e / stats[race][1] * 100:+5.1f}')
        # pooled: one coefficient per 100 material
        Xp = np.zeros((len(G), len(cells) + 1))
        Xp[:, :len(cells)] = X[:, :len(cells)]
        for i, g in enumerate(G):
            Xp[i, -1] = (g['mat'][t, 0] - g['mat'][t, 1]) / 100.0
            a, b = (g['sides'][p]['race'] for p in g['players'])
            Xp[i, -1] -= (stats[a][0] - stats[b][0]) / 100.0
        bb, se = logit(Xp, y, l2=1e-2)
        print(f'  pooled: {ELO * bb[-1]:+.1f} +-{ELO * se[-1]:.1f} Elo per +100 material over the race\'s mean')


if __name__ == '__main__':
    main()
