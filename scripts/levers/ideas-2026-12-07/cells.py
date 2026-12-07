"""The 16 cells of the head-to-head games (peer pool): the row side's score, ties, length; and the ceiling arithmetic.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/cells.py
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *


def main():
    R = [r for r in rows() if r['burst'] in PEER and str(r.get('eval_key', '')).startswith('vs ')]
    c = collections.defaultdict(list)
    for r in R:
        c[(r['race'], r['opponent_race'])].append(r)
    print(len(R), 'head-to-head games; ties', round(float(np.mean([r['outcome'] == 0 for r in R])), 3))
    print('row race vs column race | games | score +-SE | ties | median minutes | games of 30+ min')
    S = {}
    for a in RACES:
        for b in RACES:
            v = c[(a, b)]
            y = np.array([sc(r['outcome']) for r in v])
            gt = np.array([r['game_time'] for r in v]) / 60
            S[(a, b)] = y.mean()
            print(f'  {a:8s} vs {b:8s} | {len(v):5d} | {y.mean():.3f} +-{y.std() / np.sqrt(len(v)):.3f} | {np.mean(y == 0.5):.3f} | {np.median(gt):5.1f} | {np.mean(gt >= 30):.2f}')
    # the two sides are near-equal policies: fold the cell with its mirror image for a cleaner matchup table
    print('\nmatchup (folded with its mirror image) | score of the first race')
    for i, a in enumerate(RACES):
        for b in RACES[i + 1:]:
            print(f'  {a:8s} vs {b:8s} | {(S[(a, b)] + 1 - S[(b, a)]) / 2:.3f}')
    print('\nrow means (a race\'s score over the four opponents):', {a: round(float(np.mean([S[(a, b)] for b in RACES])), 3) for a in RACES})
    weak = [k for k, v in S.items() if v < 0.4]
    gain = sum(0.5 - S[k] for k in weak) / 16
    print(f'cells under 0.4: {weak}; all brought to 0.5: +{gain:.3f} pooled score (~{695 * gain:+.0f} Elo)')
    ties = np.mean([np.mean([r['outcome'] == 0 for r in c[k]]) for k in S])
    print(f'every tie turned into a win of one policy: +{ties / 2:.3f} pooled (~{695 * ties / 2:+.0f} Elo), the ceiling of a "finisher"')


if __name__ == '__main__':
    main()
