"""Score by game length: head to head (peer pool) and against the insane AI (untaxed and at -25% income).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/length.py
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *

BANDS = ((0, 8), (8, 12), (12, 18), (18, 25), (25, 41))


def main():
    R = rows()
    H = h2h(R)
    print(len(H), 'head-to-head games (peer pool): length band (min) | share of games | ties | share of the games with undead on a side')
    gt = np.array([r['game_time'] / 60 for r in H])
    tie = np.array([r['outcome'] == 0 for r in H])
    ud = np.array([r['race'] == 'undead' or r['opponent_race'] == 'undead' for r in H])
    for lo, hi in BANDS:
        m = (gt >= lo) & (gt < hi)
        print(f'  {lo:2d}-{hi:2d} | {m.mean():.3f} | {tie[m].mean():.3f} | {ud[m].mean():.2f}')
    for hc, name in ((None, 'untaxed insane AI'), (25, 'insane AI, the agent at -25% income'), (50, 'insane AI, the agent at -50% income')):
        A = [r for r in R if str(r.get('opponent', '')).startswith('script:ai-insane') and r.get('handicap') == hc and r['burst'] in PEER]
        if not A:
            continue
        print(f'\n{name or hc}: {len(A)} games (peer pool\'s bursts): band | share | score +-SE | by race of the agent: human, orc, undead, night elf')
        gt = np.array([r['game_time'] / 60 for r in A])
        y = np.array([sc(r['outcome']) for r in A])
        race = np.array([r['race'] for r in A])
        for lo, hi in BANDS:
            m = (gt >= lo) & (gt < hi)
            if m.sum() < 10:
                continue
            per = ' '.join(f"{y[m & (race == x)].mean():.2f}({int((m & (race == x)).sum())})" if (m & (race == x)).sum() >= 5 else '  -  ' for x in RACES)
            print(f'  {lo:2d}-{hi:2d} | {m.mean():.3f} | {y[m].mean():.3f} +-{y[m].std() / np.sqrt(m.sum()):.3f} | {per}')
        print('  all   | 1.000 | %.3f +-%.3f | ' % (y.mean(), y.std() / np.sqrt(len(y))) + ' '.join(f"{y[race == x].mean():.3f}({int((race == x).sum())})" for x in RACES))
    hs = collections.Counter(repr(r.get('handicap')) for r in R if str(r.get('opponent', '')).startswith('script:ai-insane') and r['burst'] in PEER)
    print('\nhandicap values among the AI rows:', dict(hs))


if __name__ == '__main__':
    main()
