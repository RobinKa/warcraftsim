"""What the heroes do with their mana in evaluation games (the orders sent, from the replays' .commands.json), and
how each side's production idles (the trace's "making").

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/spells.py
"""
import collections, pickle, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *

BASIC = {'attack (point)', 'attack (unit)', 'move (point)', 'move (unit)', 'smart (point)', 'smart (unit)', 'stop',
         'holdposition', 'patrol (point)', 'pick up', 'smart (tree)'}


def main():
    T2 = pickle.load(open(CACHE + '/traces2.pkl', 'rb'))
    G = {(g['burst'], g['stem']): g for g in traces()}
    per_hero = collections.defaultdict(lambda: collections.Counter())
    games = collections.Counter()
    minutes = collections.Counter()
    cast_by_side = []
    for key, o in T2.items():
        g = G.get(key)
        if g is None:
            continue
        ps = g['players']
        h2h = all(g['sides'][p]['kind'] == 'agent' for p in ps)
        for j, p in enumerate(ps):
            if g['sides'][p]['kind'] != 'agent':
                continue
            hs = o['heroes_end'].get(p) or []
            if not hs:
                continue
            first = hs[0][0]
            games[first] += 1
            mins = len(g['gt']) / 120
            minutes[first] += mins
            n = 0
            for t, label in o['hero_orders'][p]:
                if label in BASIC or label.startswith(('learn ', 'use item', 'buy ', 'drop item', 'build ', 'train ', 'research ')):
                    continue
                per_hero[first][label] += 1
                n += 1
            if h2h:
                cast_by_side.append((first, n, mins, sc(g['outcome'][p]), g['sides'][p]['race'], g['sides'][ps[1 - j]]['race'],
                                     sum(1 for t, l in o['hero_orders'][p] if t < 960 and l not in BASIC and not l.startswith(('learn ', 'use item', 'buy ', 'drop item', 'build ', 'train ', 'research ')))))
    print('first hero | sides | spell orders a game | per hero-minute | the orders (a game)')
    for h, n in games.most_common():
        tot = sum(per_hero[h].values())
        top = ', '.join(f'{l} {c / n:.2f}' for l, c in per_hero[h].most_common(6))
        print(f'  {h} | {n} | {tot / n:.2f} | {tot / max(1, minutes[h]):.3f} | {top}')
    allc = sum(sum(c.values()) for c in per_hero.values())
    print(f'all: {allc / sum(games.values()):.2f} spell orders a side-game; {allc / sum(minutes.values()):.3f} a hero-minute')
    # skills learned at the end (levels by slot)
    sk = collections.defaultdict(list)
    for key, o in T2.items():
        g = G.get(key)
        if g is None:
            continue
        for p in g['players']:
            if g['sides'][p]['kind'] != 'agent':
                continue
            for h in o['heroes_end'].get(p) or []:
                sk[h[0]].append(h[3])
    print('\nskill levels at the game\'s end by slot (mean), first heroes with 30+ sides:')
    for h, v in sorted(sk.items(), key=lambda kv: -len(kv[1])):
        if len(v) >= 30:
            a = np.array([x[:4] if len(x) >= 4 else list(x) + [0] * (4 - len(x)) for x in v], float)
            print(f'  {h} (n={len(v)}): {np.round(a.mean(0), 2)}')
    # casts before minute 8 and the result, head to head, within cell
    cell = collections.defaultdict(list)
    for h, n, mins, s, a, b, early in cast_by_side:
        cell[(a, b)].append((early > 0, s))
    num = den = 0.0
    k = 0
    for (a, b), v in cell.items():
        x = [s for e, s in v if e]
        y = [s for e, s in v if not e]
        if len(x) >= 5 and len(y) >= 5:
            w = 1 / (1 / len(x) + 1 / len(y))
            num += w * (np.mean(x) - np.mean(y))
            den += w
            k += len(x)
    print(f'\nhead-to-head sides with a spell order before minute 8 against those without, within cell: '
          f'{num / den:+.3f} in score ({k} sides with one of {len(cast_by_side)})')
    # idle production: steps with nothing in training while the bank holds 150+ gold and food is free, minutes 2-10
    idle = collections.defaultdict(list)
    for key, o in T2.items():
        g = G.get(key)
        if g is None:
            continue
        ps = g['players']
        if not all(g['sides'][p]['kind'] == 'agent' for p in ps):
            continue
        T = len(g['gt'])
        lo, hi = 240, min(T, 1200)
        if hi - lo < 240:
            continue
        for j, p in enumerate(ps):
            mk = o['making'][lo:hi, j]
            res = g['res'][lo:hi, j]
            nothing = (mk[:, 0] == 0)
            rich = res[:, 0] >= 200
            free = res[:, 2] < res[:, 3]
            blocked = (res[:, 2] >= res[:, 3]) & (res[:, 3] < 100)
            idle[g['sides'][p]['race']].append((float((nothing & rich & free).mean()), float(blocked.mean()),
                                                 float(res[:, 0].mean()), float(nothing.mean()), sc(g['outcome'][p]),
                                                 g['sides'][ps[1 - j]]['race']))
    print('\nminutes 2-10 of head-to-head games, per side: share of steps with no unit in training while 200+ gold is banked and food is free;')
    print('share supply-blocked; mean gold banked; share with no unit in training')
    for race in RACES:
        v = np.array([x[:4] for x in idle[race]])
        print(f'  {race} (n={len(v)}): idle-rich {v[:, 0].mean():.3f}, blocked {v[:, 1].mean():.3f}, bank {v[:, 2].mean():.0f}, nothing training {v[:, 3].mean():.3f}')
    # does idling predict the result within cell? (difference of sides in mirrors)
    pickle.dump(dict(idle), open(CACHE + '/idle.pkl', 'wb'))


if __name__ == '__main__':
    main()
