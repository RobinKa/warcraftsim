"""Is the slow opening taught? The opening's times in the strategy targets (the pool the training games draw from),
and in a fork's own training games from a real start, with a target and without.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/targets_opening.py [RUN]

Targets: runs/fullgame/strategies-echo-real-narrow-tavern-bt.json ("t": each type's first completion, seconds; "src":
ai or human). Training games: RUN's episodes.jsonl (default fgself-302, the null fork), streamed.
"""
import collections, json, sys
import numpy as np

ALT = {'human': 'halt', 'orc': 'oalt', 'undead': 'uaod', 'nightelf': 'eate'}
H = {'human': 'H', 'orc': 'O', 'undead': 'U', 'nightelf': 'E'}


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else 'fgself-302'
    p = json.load(open('runs/fullgame/strategies-echo-real-narrow-tavern-bt.json'))
    d = collections.defaultdict(lambda: ([], []))
    for s in p['strategies']:
        t, r = s['t'], s['race']
        a = t.get(ALT[r])
        h = [v for k, v in t.items() if k[0] == H[r] and k[0].isupper()]
        if a is not None:
            d[(r, s.get('src'))][0].append(a)
        if h:
            d[(r, s.get('src'))][1].append(min(h))
    print('the targets: race, source | targets | altar done s: median (10-90 pct) | first hero s: median (10-90 pct)')
    for k, (a, h) in sorted(d.items(), key=lambda kv: str(kv[0])):
        if len(a) >= 10:
            print(f'  {k[0]:8s} {k[1]:5s} | {len(a):4d} | {np.median(a):.0f} ({np.percentile(a, 10):.0f}-{np.percentile(a, 90):.0f}) | '
                  f'{np.median(h):.0f} ({np.percentile(h, 10):.0f}-{np.percentile(h, 90):.0f})')
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(f'runs/{run}/episodes.jsonl') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('scenario') or r.get('eval') or not r.get('prod'):
                continue
            fi, race = (r['prod'].get('first') or {}), r.get('race')
            if race not in ALT or r.get('game_time', 0) < 240:
                continue
            k = (race, 'target' if r.get('z') else 'no target', 'AI' if str(r.get('opponent', '')).startswith('script') else 'agent')
            d[k]['altar'].append(min(300, fi.get(ALT[race], 300)))
            hs = [t for c, t in fi.items() if c[0] == H[race] and c[0].isupper() and len(c) == 4 and not c.startswith('R')]
            d[k]['hero'].append(min(300, min(hs) if hs else 300))
            d[k]['food'].append(r['prod'].get('food_1min', np.nan))
    print(f'\n{run}, training games from a real start: race, target, opponent | games | altar done s | first hero s | food at minute 1')
    for k, v in sorted(d.items()):
        print(f"  {k[0]:8s} {k[1]:9s} {k[2]:5s} | {len(v['altar']):4d} | {np.mean(v['altar']):.0f} | {np.mean(v['hero']):.0f} | {np.nanmean(v['food']):.1f}")


if __name__ == '__main__':
    main()
