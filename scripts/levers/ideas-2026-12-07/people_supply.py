"""People's supply and bank in minutes 1.5 to 4.5 on Echo Isles (to set beside idle.py's table for the policy).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/people_supply.py
"""
import collections, glob, json
import numpy as np


def main():
    out = collections.defaultdict(list)
    for f in sorted(glob.glob('runs/fullgame/demos-human-129/game*.npz')):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d['meta']))
        if 'Echo' not in meta.get('map', ''):
            continue
        pl = d['players']  # step, player, gold, lumber, food used, food cap, ...
        for side in (0, 1):
            m = pl[(pl[:, 1] == side) & (pl[:, 0] >= 180) & (pl[:, 0] < 540)]
            if len(m) < 300:
                continue
            out[meta['races'][side]].append(((m[:, 5] - m[:, 4] <= 0).mean(), m[:, 2].mean(), m[-1, 4]))
    print('race | sides | share of the time with food used = cap | mean gold banked | food used at minute 4.5')
    for r, v in out.items():
        v = np.array(v)
        print(f'  {r:8s} | {len(v)} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.0f} | {v[:, 2].mean():.1f}')


if __name__ == '__main__':
    main()
