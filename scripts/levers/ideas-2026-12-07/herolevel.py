"""The hero's level at the first big fight (traces): how often a side arrives at level 2+, and what it is worth,
within cell (own race x opponent race), both sides used.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/herolevel.py
"""
import collections, pickle, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *
from firstfight import fight


def main():
    S = []
    for g in traces():
        ps = g['players']
        if not all(g['sides'][p]['kind'] == 'agent' for p in ps):
            continue
        t = fight(g)
        if t is None:
            continue
        lv = g['hero'][t, :, 2]
        alive = g['hero'][t, :, 1]
        # when each side's hero first reached level 2
        l2 = [next((i for i in range(len(g['gt'])) if g['hero'][i, j, 2] >= 2), None) for j in (0, 1)]
        S.append((g['sides'][ps[0]]['race'], g['sides'][ps[1]]['race'], sc(g['outcome'][ps[0]]), lv.copy(), alive.copy(), t, l2,
                  g['mat'][t].copy()))
    print(len(S), 'head-to-head traces with a first big fight')
    print('\nrace | sides | at level 2+ when the first big fight starts | no hero yet | first level 2 minute (median)')
    for race in RACES:
        v = [(lv[j], al[j], l2[j]) for a, b, s, lv, al, t, l2, m in S for j, r in ((0, a), (1, b)) if r == race]
        l2s = [x[2] / 120 for x in v if x[2] is not None]
        print(f'  {race:8s} | {len(v)} | {np.mean([x[0] >= 2 for x in v]):.3f} | {np.mean([x[0] == 0 for x in v]):.3f} | {np.median(l2s):.1f}')
    cells = [(a, b) for a in RACES for b in RACES]
    X = np.zeros((len(S), len(cells) + 2))
    y = np.array([s[2] for s in S])
    for i, (a, b, s, lv, al, t, l2, m) in enumerate(S):
        X[i, cells.index((a, b))] = 1
        X[i, -2] = float(lv[0] >= 2) - float(lv[1] >= 2)
        X[i, -1] = (m[0] - m[1]) / 1000.0
    bb, se = logit(X[:, :-1], y, l2=1e-2)
    print(f'\nwithin cell: at level 2+ at the first big fight (own minus the opponent\'s): {ELO * bb[-1]:+.0f} +-{ELO * se[-1]:.0f} Elo')
    bb, se = logit(X, y, l2=1e-2)
    print(f'  with the material lead at that step in the model: level 2+ {ELO * bb[-2]:+.0f} +-{ELO * se[-2]:.0f}; material lead per 1,000 {ELO * bb[-1]:+.0f} +-{ELO * se[-1]:.0f}')
    # by race
    for race in RACES:
        Xr = np.zeros((len(S), len(cells) + 1))
        Xr[:, :len(cells)] = X[:, :len(cells)]
        for i, (a, b, s, lv, al, t, l2, m) in enumerate(S):
            Xr[i, -1] = (float(lv[0] >= 2) if a == race else 0.0) - (float(lv[1] >= 2) if b == race else 0.0)
        bb, se = logit(Xr, y, l2=1e-2)
        print(f'    {race}: {ELO * bb[-1]:+.0f} +-{ELO * se[-1]:.0f}')
    # time to level 2, in general: the earlier the better? score by the minute a side's hero reached level 2 (within cell residual)
    pm = collections.defaultdict(list)
    for a, b, s, *_ in S:
        pm[(a, b)].append(s)
        pm[(b, a)].append(1 - s)
    pm = {k: np.mean(v) for k, v in pm.items()}
    grp = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for a, b, s, lv, al, t, l2, m in S:
        for j, (r, o, sj) in enumerate(((a, b, s), (b, a, 1 - s))):
            k = 'never' if l2[j] is None else '<4' if l2[j] < 480 else '4-6' if l2[j] < 720 else '6-8' if l2[j] < 960 else '8-12' if l2[j] < 1440 else '12+'
            p = pm[(r, o)] if r != o else 0.5
            grp[k][0] += sj - p
            grp[k][1] += p * (1 - p)
            grp[k][2] += 1
    print('\nminute the side\'s first hero reached level 2 | sides | Elo-equivalent residual within cell')
    for k in ('<4', '4-6', '6-8', '8-12', '12+', 'never'):
        r, v, n = grp[k]
        print(f'  {k:6s} | {n} | {ELO * r / max(v, 1e-9):+.0f} +-{ELO / np.sqrt(max(v, 1e-9)):.0f}')


if __name__ == '__main__':
    main()
