"""Dose-response of the opening draws in head-to-head games: the score of a side by its food at minute 1 and by its
timings' bins, as a residual against its cell's mean (own race x opponent race), both seats of each game used.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/opening_dose.py

The Elo-equivalent of a group: 173.7 * sum(residual) / sum(p(1-p)) with p the cell's mean (one Newton step).
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *
from opening import feats, FEATS


def sides(H):
    """Both seats of each game as (race, opp race, score, feats, opp feats, game)."""
    out = []
    for r in H:
        f, g = feats(r['race'], r['prod']), feats(r['opponent_race'], r['opp_prod'])
        s = sc(r['outcome'])
        out.append((r['race'], r['opponent_race'], s, f, g, r))
        out.append((r['opponent_race'], r['race'], 1 - s, g, f, r))
    return out


def table(S, race, key, bins, mirror=None, label=None):
    cell = collections.defaultdict(list)
    for a, b, s, f, g, r in S:
        cell[(a, b)].append(s)
    pm = {k: np.mean(v) for k, v in cell.items()}
    grp = collections.defaultdict(lambda: [0.0, 0.0, 0, 0.0])
    for a, b, s, f, g, r in S:
        if a != race or (mirror is True and b != race) or (mirror is False and b == race):
            continue
        v = f[key]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        k = next((i for i, hi in enumerate(bins) if v < hi), len(bins))
        p = pm[(a, b)] if a != b else 0.5
        grp[k][0] += s - p
        grp[k][1] += p * (1 - p)
        grp[k][2] += 1
        grp[k][3] += s
    lo = [-np.inf] + list(bins)
    print(f'  {race} {label or key}' + ('' if mirror is None else ' (mirror)' if mirror else ' (non-mirror)'))
    for k in sorted(grp):
        res, v, n, tot = grp[k]
        hi = bins[k] if k < len(bins) else np.inf
        print(f'    [{lo[k]:g}, {hi:g}) n={n:5d} share={n / sum(g[2] for g in grp.values()):.2f} score={tot / n:.3f} '
              f'Elo {ELO * res / max(v, 1e-9):+6.0f} +-{ELO / np.sqrt(max(v, 1e-9)):3.0f}')


def main():
    H = [r for r in h2h(rows()) if r['game_time'] >= 240]
    S = sides(H)
    print(len(S), 'sides')
    for race in RACES:
        table(S, race, 'food_1min', [6, 7, 8, 9])
        table(S, race, 'food_1min', [6, 7, 8, 9], mirror=True)
    table(S, 'orc', 'unit', [130, 150, 170, 190, 220], label='first grunt done (s)')
    table(S, 'orc', 'barracks', [90, 105, 120, 135], label='barracks done (s)')
    table(S, 'human', 'altar', [80, 90, 100, 110], label='altar done (s)')
    table(S, 'human', 'hero', [135, 145, 155, 165], label='hero done (s)')
    table(S, 'human', 'unit', [95, 110, 125, 140], label='first footman done (s)')
    table(S, 'undead', 'hero', [150, 160, 170, 180], label='hero done (s)')
    table(S, 'undead', 'unit', [110, 125, 140, 155], label='first ghoul done (s)')
    table(S, 'undead', 'barracks', [95, 110, 125, 140], label='crypt done (s)')
    table(S, 'nightelf', 'supply', [92, 96, 100], label='moon well done (s)')
    table(S, 'nightelf', 'hero', [147, 152, 157], label='hero done (s)')


if __name__ == '__main__':
    main()
