"""People's curves on Echo Isles against the policy's, minute by minute, on the same measures:
material (the shaping's: units and buildings at cost x hit points), food used, hero levels, gold gathered.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/people.py

People: the 1.29 replays played back in the real game (runs/fullgame/demos-human-129/*.npz: every unit each step).
The policy: the agent sides of the bursts' traces under the current recipe (common.PEER).
"""
import collections, glob, json, pickle, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *

MIN = (1, 2, 3, 4, 5, 6, 8, 10, 12)
WORKERS = {int.from_bytes(c.encode(), 'big') for c in ('hpea', 'opeo', 'uaco', 'ewsp')}
HALLS = {int.from_bytes(c.encode(), 'big') for c in ('htow', 'hkee', 'hcas', 'ogre', 'ostr', 'ofrt', 'unpl', 'unp1', 'unp2', 'etol', 'etoa', 'etoe')}
DEAD = 1  # (UnitFlags.DEAD; checked against trace.DEAD_FLAG below)


def people():
    from warcraftsim.fullgame.trace import material_steps, unit_values, DEAD_FLAG
    values = unit_values()
    out = []
    for f in sorted(glob.glob('runs/fullgame/demos-human-129/game*.npz')):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d['meta']))
        if 'Echo' not in meta.get('map', ''):
            continue
        u, p = d['units'], d['players']
        steps = int(meta['steps']) + 1
        mat = material_steps(u, steps, values)
        live = (u[:, 12] & DEAD_FLAG) == 0
        for side in (0, 1):
            pl = p[p[:, 1] == side]
            rec = {'race': meta['races'][side], 'opp': meta['races'][1 - side], 'steps': steps,
                   'won': 1.0 if meta.get('result', {}).get(str(side)) == 'VICTORY' else 0.0}
            mine = u[live & (u[:, 3] == side)]
            for m in MIN:
                t = m * 120
                if t >= steps - 1:
                    continue
                row = pl[pl[:, 0] == t]
                at = mine[mine[:, 0] == t]
                heroes = at[at[:, 15] > 0]
                rec[m] = dict(mat=float(mat[t, side]), food=float(row[0, 4]) if len(row) else np.nan,
                              gold=float(row[0, 7]) if len(row) else np.nan, lumber=float(row[0, 8]) if len(row) else np.nan,
                              bank=float(row[0, 2]) if len(row) else np.nan,
                              lvl=float(heroes[:, 15].sum()), heroes=float(len(heroes)),
                              workers=float(np.isin(at[:, 2], list(WORKERS)).sum()),
                              halls=float(np.isin(at[:, 2], list(HALLS)).sum()))
            out.append(rec)
    return out


def policy():
    out = []
    for g in traces():
        if g['burst'].replace('burst-', '') not in PEER:
            continue
        ps = g['players']
        for j, p in enumerate(ps):
            if g['sides'][p]['kind'] != 'agent':
                continue
            opp = g['sides'][ps[1 - j]]
            rec = {'race': g['sides'][p]['race'], 'opp': opp['race'], 'steps': len(g['gt']), 'vs': opp['kind'],
                   'won': sc(g['outcome'][p])}
            for m in MIN:
                t = m * 120
                if t >= len(g['gt']) - 1:
                    continue
                rec[m] = dict(mat=float(g['mat'][t, j]), food=float(g['res'][t, j, 2]), bank=float(g['res'][t, j, 0]),
                              lvl=float(g['hero'][t, j, 2]), heroes=float(g['hero'][t, j, 0]))
            out.append(rec)
    return out


def main():
    P, A = people(), policy()
    pickle.dump((P, A), open(CACHE + '/people.pkl', 'wb'))
    print(len(P), "people's sides on Echo Isles;", len(A), "policy sides (agent sides of the peer bursts' traces)")
    for key, label in (('mat', 'material'), ('food', 'food used'), ('lvl', 'hero levels (sum)'), ('heroes', 'heroes'), ('bank', 'gold banked')):
        print(f'\n{label}: people | the policy (mean; n at minute 4)')
        for race in RACES:
            line = f'  {race:8s}'
            for m in MIN:
                a = [r[m][key] for r in P if r['race'] == race and m in r and not np.isnan(r[m][key])]
                b = [r[m][key] for r in A if r['race'] == race and m in r]
                line += f' | m{m}: {np.mean(a) if a else float("nan"):.0f}/{np.mean(b) if b else float("nan"):.0f}' if key in ('mat', 'bank') else \
                    f' | m{m}: {np.mean(a) if a else float("nan"):.1f}/{np.mean(b) if b else float("nan"):.1f}'
            n = (sum(1 for r in P if r['race'] == race and 4 in r), sum(1 for r in A if r['race'] == race and 4 in r))
            print(line, f' (n={n[0]}/{n[1]})')
    for key, label in (('workers', 'workers alive'), ('halls', 'halls'), ('gold', 'gold gathered'), ('lumber', 'lumber gathered')):
        print(f'\n{label}, people only (mean)')
        for race in RACES:
            line = f'  {race:8s}'
            for m in MIN:
                a = [r[m][key] for r in P if r['race'] == race and m in r and not np.isnan(r[m][key])]
                line += f' | m{m}: {np.mean(a) if a else float("nan"):.1f}'
            print(line)
    print('\ngame length, minutes (median): people', np.median([r['steps'] / 120 for r in P]).round(1),
          '| the policy head to head', np.median([r['steps'] / 120 for r in A if r['vs'] == 'agent']).round(1))


if __name__ == '__main__':
    main()
