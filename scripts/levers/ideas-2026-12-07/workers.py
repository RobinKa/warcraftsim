"""The opening's idle time and the workers: when each agent side sends its first order that spends money, how many
workers it has ordered by minutes 1, 2, 3 and 4, and what a worker more is worth within the cell (head-to-head traces).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/workers.py

From the traces' chosen order labels ("train hpea", "build halt": what the side's policy chose each half second) and
`res` (gold, lumber, food used, food cap). A worker ordered before contact is a draw of the policy's sampling (no fight
before minute ~3), so the within-cell effect of the count is close to causal within the policy's own range.
"""
import glob, json, pickle, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *

WORKER = {'human': 'hpea', 'orc': 'opeo', 'undead': 'uaco', 'nightelf': 'ewsp'}
BURSTS = ['burst-' + b for b in PEER]


def load():
    out = []
    for b in BURSTS:
        for f in sorted(glob.glob(f'runs/{b}/replays/*.trace.json')):
            try:
                d = json.load(open(f))
            except (OSError, ValueError):
                continue
            sides = d['sides']
            if len(sides) != 2 or not all(s.get('kind') == 'agent' for s in sides):
                continue
            st = d['steps']
            if len(st) < 600:
                continue
            rec = {'burst': b, 'sides': []}
            for s in sides:
                p = str(s['player'])
                race = s['name'].split('(')[-1].rstrip(')')
                w = 'train ' + WORKER[race]
                cum, first_spend, first_worker = [], None, None
                n = 0
                bank = []
                for i, x in enumerate(st[:600]):
                    o = (x.get('orders') or {}).get(p) or {}
                    if first_spend is None and any(k.startswith(('train ', 'build ')) for k in o):
                        first_spend = i / 2
                    if w in o:
                        if first_worker is None:
                            first_worker = i / 2
                        n += o[w]
                    cum.append(n)
                    bank.append(x['res'][p][0])
                out_ = d['outcome'].get(p) if isinstance(d['outcome'], dict) else None
                rec['sides'].append(dict(race=race, cum=np.array(cum, np.int16), first_spend=first_spend,
                                         first_worker=first_worker, bank=np.array(bank, np.int32),
                                         food=[st[t]['res'][p][2] for t in (120, 240, 360)], outcome=out_, player=s['player']))
            rec['outcome'] = d['outcome']
            out.append(rec)
    return out


def main():
    path = CACHE + '/workers.pkl'
    try:
        G = pickle.load(open(path, 'rb'))
    except OSError:
        G = load()
        pickle.dump(G, open(path, 'wb'))
    print(len(G), 'head-to-head traces')
    S = [(s, g) for g in G for s in g['sides']]
    print('\nrace | sides | first spending order s: median (10-90 pct) | first worker order s | workers ordered by min 1 / 2 / 3 / 4 '
          '| gold banked at 30 s / 60 s | sides with no worker ordered in the first 60 s')
    for race in RACES:
        v = [s for s, g in S if s['race'] == race]
        fs = np.array([s['first_spend'] if s['first_spend'] is not None else 300 for s in v])
        fw = np.array([s['first_worker'] if s['first_worker'] is not None else 300 for s in v])
        c = np.array([[s['cum'][t] for t in (119, 239, 359, 479)] for s in v])
        b = np.array([[s['bank'][t] for t in (60, 120)] for s in v])
        print(f"  {race:8s} | {len(v)} | {np.median(fs):.0f} ({np.percentile(fs, 10):.0f}-{np.percentile(fs, 90):.0f}) | "
              f"{np.median(fw):.0f} ({np.percentile(fw, 10):.0f}-{np.percentile(fw, 90):.0f}) | "
              + ' / '.join(f'{x:.1f}' for x in c.mean(0)) + ' | ' + ' / '.join(f'{x:.0f}' for x in b.mean(0))
              + f" | {np.mean(c[:, 0] == 0):.2f}")
    cells = [(a, b) for a in RACES for b in RACES]
    for name, t in (('workers ordered by minute 2', 239), ('workers ordered by minute 3', 359)):
        stats = {r: (np.mean([s['cum'][t] for s, g in S if s['race'] == r]), np.std([s['cum'][t] for s, g in S if s['race'] == r])) for r in RACES}
        X = np.zeros((len(G), len(cells) + 4)); y = np.zeros(len(G))
        for i, g in enumerate(G):
            a, b = g['sides']
            X[i, cells.index((a['race'], b['race']))] = 1
            X[i, len(cells) + RACES.index(a['race'])] += a['cum'][t] - stats[a['race']][0]
            X[i, len(cells) + RACES.index(b['race'])] -= b['cum'][t] - stats[b['race']][0]
            o = g['outcome']
            y[i] = sc(o[str(a['player'])] if isinstance(o, dict) else o[a['player']])
        bb, se = logit(X, y, l2=1e-2)
        print(f'\n{name}: mean / SD by race, and Elo per worker more (+-SE), within cell')
        for k, r in enumerate(RACES):
            print(f'  {r:8s} | {stats[r][0]:.1f} / {stats[r][1]:.1f} | {ELO * bb[len(cells) + k]:+5.0f} +-{ELO * se[len(cells) + k]:3.0f}')
    # the first spending order's time
    stats = {r: np.mean([min(s['first_spend'] or 300, 120) for s, g in S if s['race'] == r]) for r in RACES}
    X = np.zeros((len(G), len(cells) + 4)); y = np.zeros(len(G))
    for i, g in enumerate(G):
        a, b = g['sides']
        X[i, cells.index((a['race'], b['race']))] = 1
        X[i, len(cells) + RACES.index(a['race'])] += (min(a['first_spend'] or 300, 120) - stats[a['race']]) / 10
        X[i, len(cells) + RACES.index(b['race'])] -= (min(b['first_spend'] or 300, 120) - stats[b['race']]) / 10
        o = g['outcome']
        y[i] = sc(o[str(a['player'])] if isinstance(o, dict) else o[a['player']])
    bb, se = logit(X, y, l2=1e-2)
    print('\nthe first spending order 10 s later: Elo (+-SE), within cell')
    for k, r in enumerate(RACES):
        print(f'  {r:8s} | {ELO * bb[len(cells) + k]:+5.0f} +-{ELO * se[len(cells) + k]:3.0f}')
    # dose: residual score by workers ordered by minute 2
    cm = {}
    for g in G:
        a, b = g['sides']
        o = g['outcome']
        ya = sc(o[str(a['player'])] if isinstance(o, dict) else o[a['player']])
        cm.setdefault((a['race'], b['race']), []).append(ya)
        cm.setdefault((b['race'], a['race']), []).append(1 - ya)
    cm = {k: np.mean(v) for k, v in cm.items()}
    print('\nwithin-cell residual score by workers ordered by minute 2 (Elo = 695 x residual near 0.5):')
    for r in RACES:
        rows_ = []
        for g in G:
            a, b = g['sides']
            o = g['outcome']
            ya = sc(o[str(a['player'])] if isinstance(o, dict) else o[a['player']])
            if a['race'] == r:
                rows_.append((int(a['cum'][239]), ya - cm[(a['race'], b['race'])]))
            if b['race'] == r:
                rows_.append((int(b['cum'][239]), (1 - ya) - cm[(b['race'], a['race'])]))
        ks = sorted(set(k for k, _ in rows_))
        parts = []
        for k in ks:
            v = [x for kk, x in rows_ if kk == k]
            if len(v) >= 15:
                parts.append(f'{k}: {np.mean(v):+.3f} +-{np.std(v) / np.sqrt(len(v)):.3f} (n={len(v)})')
        print(f'  {r:8s} | ' + ' | '.join(parts))


if __name__ == '__main__':
    main()
