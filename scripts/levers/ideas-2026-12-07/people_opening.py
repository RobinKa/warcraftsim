"""The first two minutes, order by order: when people on Echo Isles place their first buildings and get their first
hero, against the policy (the build orders the agents sent, from the replays' .commands.json; the hero from the trace).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/people_opening.py

People: runs/fullgame/demos-human-129 (1.29 replays played back; a building's frame is its unit row's first step).
"""
import collections, glob, json, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *

KEYS = {'human': ('halt', 'hbar', 'hhou'), 'orc': ('oalt', 'obar', 'otrb'), 'undead': ('uaod', 'usep', 'uzig'),
        'nightelf': ('eate', 'eaom', 'emow')}
NAMES = ('altar', 'barracks', 'supply')
WORKER = {'human': 'hpea', 'orc': 'opeo', 'undead': 'uaco', 'nightelf': 'ewsp'}


def code(c):
    return int.from_bytes(c.encode(), 'big')


def people():
    out = collections.defaultdict(list)
    for f in sorted(glob.glob('runs/fullgame/demos-human-129/game*.npz')):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d['meta']))
        if 'Echo' not in meta.get('map', ''):
            continue
        u = d['units']
        for side in (0, 1):
            race = meta['races'][side]
            mine = u[u[:, 3] == side]
            rec = {}
            for nm, c in zip(NAMES, KEYS[race]):
                rows_ = mine[mine[:, 2] == code(c)]
                rec[nm] = float(rows_[:, 0].min()) / 2 if len(rows_) else np.nan
            h = mine[mine[:, 15] > 0]
            rec['hero'] = float(h[:, 0].min()) / 2 if len(h) else np.nan
            w = mine[mine[:, 2] == code(WORKER[race])]
            for s in (60, 90, 120):
                at = w[w[:, 0] == s * 2]
                rec[f'workers{s}'] = float(len(at))
            out[race].append(rec)
    return out


def policy():
    out = collections.defaultdict(list)
    for g in traces():
        if g['burst'].replace('burst-', '') not in PEER:
            continue
        for j, p in enumerate(g['players']):
            if g['sides'][p]['kind'] != 'agent':
                continue
            race = g['sides'][p]['race']
            b = g['builds'].get(p, [])
            rec = {}
            for nm, c in zip(NAMES, KEYS[race]):
                ts = [t for t, cc, x, y in b if cc == c]
                rec[nm] = min(ts) / 2 if ts else np.nan
            hv = np.flatnonzero(g['hero'][:, j, 0] > 0)
            rec['hero'] = float(hv[0]) / 2 if len(hv) else np.nan
            out[race].append(rec)
    return out


def main():
    P, A = people(), policy()
    print('seconds, median (10th-90th pct): people | the policy.  People: the frame placed; the policy: its first build order SENT')
    print('(a frame follows the order by the worker\'s walk, a few seconds); hero: its first step alive')
    for race in RACES:
        print(f'  {race} (n={len(P[race])} / {len(A[race])})')
        for k in NAMES + ('hero',):
            a = np.array([r[k] for r in P[race]], float)
            b = np.array([r[k] for r in A[race]], float)
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            print(f'    {k:9s}: {np.median(a):5.0f} ({np.percentile(a, 10):.0f}-{np.percentile(a, 90):.0f}) | '
                  f'{np.median(b):5.0f} ({np.percentile(b, 10):.0f}-{np.percentile(b, 90):.0f})   SD {a.std():.0f} | {b.std():.0f}')
        print('    workers alive at 60 / 90 / 120 s, people: ' + ' / '.join(f"{np.mean([r[f'workers{s}'] for r in P[race]]):.1f}" for s in (60, 90, 120)))


if __name__ == '__main__':
    main()
