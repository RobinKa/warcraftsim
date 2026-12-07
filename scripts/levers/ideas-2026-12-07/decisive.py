"""Where and how the decisive fight of a head-to-head game happens (traces + the orders' places).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/decisive.py

t* = the last step at which the eventual loser had at least the winner's material ("the lead is taken for good").
The fight after t*: both sides' material change over the next 90 s; its place = the median aim of both sides'
attack-moves in [t* - 20 s, t* + 60 s], classed by its distance to the two bases (HOME: within 2,500 of a base).
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *

HOME = 2500.0


def place(g, t0, t1, who=None):
    pts = [(x, y) for p in g['players'] if who is None or p == who
           for t, u, x, y, kd in g['atk'].get(p, []) if t0 <= t <= t1 and kd != 'building']
    if len(pts) < 3:
        return None
    return float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts]))


def where(g, pt, w, l):
    if pt is None:
        return 'unknown'
    dw = np.hypot(pt[0] - g['base'][w][0], pt[1] - g['base'][w][1])
    dl = np.hypot(pt[0] - g['base'][l][0], pt[1] - g['base'][l][1])
    return "winner's base" if dw < HOME else "loser's base" if dl < HOME else 'between'


def main():
    G = [g for g in traces() if all(g['sides'][p]['kind'] == 'agent' for p in g['players']) and len(g['base']) == 2
         and 0 not in set(g['outcome'].values())]
    print(len(G), 'decided head-to-head traces with both bases')
    rec = []
    for g in G:
        ps = g['players']
        jw = 0 if g['outcome'][ps[0]] > 0 else 1
        jl = 1 - jw
        mat = g['mat']
        T = len(mat)
        ahead = np.flatnonzero(mat[:, jl] >= mat[:, jw])
        ts = int(ahead[-1]) if len(ahead) else 0
        t1 = min(T - 1, ts + 180)
        pt = place(g, ts - 40, ts + 120)
        w = where(g, pt, ps[jw], ps[jl])
        # each side's own aims in the window: who is at whose base
        aw = where(g, place(g, ts - 40, ts + 120, ps[jw]), ps[jw], ps[jl])
        al = where(g, place(g, ts - 40, ts + 120, ps[jl]), ps[jw], ps[jl])
        rec.append(dict(ts=ts, minute=ts / 120, where=w, aw=aw, al=al, dw=float(mat[t1, jw] - mat[ts, jw]),
                        dl=float(mat[t1, jl] - mat[ts, jl]), races=(g['sides'][ps[jw]]['race'], g['sides'][ps[jl]]['race']),
                        end=T / 120, hero_w=g['hero'][ts, jw], hero_l=g['hero'][ts, jl],
                        bank_w=float(g['res'][ts, jw, 0]), bank_l=float(g['res'][ts, jl, 0]),
                        food_w=g['res'][ts, jw, 2:4].copy(), food_l=g['res'][ts, jl, 2:4].copy(),
                        val_w=float(g['val'][ts, jw]), val_l=float(g['val'][ts, jl])))
    print('minute of t*: quartiles', np.round(np.percentile([r['minute'] for r in rec], [25, 50, 75]), 1))
    c = collections.Counter(r['where'] for r in rec)
    n = len(rec)
    print('place of the fight after t* (both sides\' attack-moves):', {k: f'{v} ({v / n:.2f})' for k, v in c.most_common()})
    early = [r for r in rec if 3 <= r['minute'] < 10]
    c = collections.Counter(r['where'] for r in early)
    print(f'  t* in minutes 3-10 (n={len(early)}):', {k: f'{v} ({v / len(early):.2f})' for k, v in c.most_common()})
    c = collections.Counter((r['aw'], r['al']) for r in early)
    print('  (winner aims at, loser aims at):')
    for k, v in c.most_common(9):
        print(f'    {k}: {v} ({v / len(early):.2f})')
    mir = [r for r in early if r['races'][0] == r['races'][1]]
    c = collections.Counter(r['where'] for r in mir)
    print(f'  mirrors, t* in minutes 3-10 (n={len(mir)}):', {k: f'{v} ({v / len(mir):.2f})' for k, v in c.most_common()})
    for race in RACES:
        m = [r for r in mir if r['races'][0] == race]
        c = collections.Counter(r['where'] for r in m)
        print(f'    {race} (n={len(m)}):', {k: f'{v / max(1, len(m)):.2f}' for k, v in c.most_common()})
    print('material change over the 90 s after t* (median): winner', np.median([r['dw'] for r in early]),
          'loser', np.median([r['dl'] for r in early]))
    print('at t* (minutes 3-10), winner | loser: bank gold median', np.median([r['bank_w'] for r in early]), '|',
          np.median([r['bank_l'] for r in early]), '; hero levels', np.mean([r['hero_w'][2] for r in early]).round(2), '|',
          np.mean([r['hero_l'][2] for r in early]).round(2), '; supply-blocked (food used >= cap)',
          np.mean([r['food_w'][0] >= r['food_w'][1] for r in early]).round(3), '|',
          np.mean([r['food_l'][0] >= r['food_l'][1] for r in early]).round(3),
          '; value', np.mean([r['val_w'] for r in early]).round(3), '|', np.mean([r['val_l'] for r in early]).round(3))
    import pickle
    pickle.dump(rec, open(CACHE + '/decisive.pkl', 'wb'))


if __name__ == '__main__':
    main()
