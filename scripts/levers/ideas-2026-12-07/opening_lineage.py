"""Has training moved the opening? The opening's timings by policy across the lineage (every burst's head-to-head
rows: the row side is the burst's current, the other side the eval named in eval_key).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/opening_lineage.py
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *
from opening import feats


def short(s):
    return str(s).replace('/home/tora/warcraftsim/', '').replace('runs/', '').replace('fullgame/', '').replace('averaged/', '').replace('specs/', '').replace('soups/', '')


def main():
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows():
        k = r.get('eval_key', '')
        if not k.startswith('vs ') or not r.get('prod') or not r.get('opp_prod'):
            continue
        by[short(r['current'])][r['race']].append(feats(r['race'], r['prod']))
        by[short(k[3:])][r['opponent_race']].append(feats(r['opponent_race'], r['opp_prod']))
    print('policy | sides | human: food at min 1, hero s | orc: first grunt s, hero s | undead: first ghoul s, hero s | night elf: hero s, food at min 1')
    for name, d in sorted(by.items(), key=lambda kv: -sum(len(v) for v in kv[1].values())):
        n = sum(len(v) for v in d.values())
        if n < 1500:
            continue
        def m(race, f):
            x = np.array([e[f] for e in d.get(race, [])], float)
            x = x[~np.isnan(x)]
            return f'{x.mean():5.1f}' if len(x) else '  -  '
        print(f"  {name[:46]:46s} | {n:5d} | {m('human', 'food_1min')} {m('human', 'hero')} | {m('orc', 'unit')} {m('orc', 'hero')} | "
              f"{m('undead', 'unit')} {m('undead', 'hero')} | {m('nightelf', 'hero')} {m('nightelf', 'food_1min')}")


if __name__ == '__main__':
    main()
