"""Compact cache of the bursts' replay traces WITH their orders' places (.trace.json + .commands.json; read-only).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/traces_load.py

The review of 2026-12-05 used the traces alone ("no positions"). The .commands.json beside each trace holds every
order the agents sent, with its point: this adds, per side, where the army was sent and when, and each base's place
(the median of the side's first building orders). One game at a time (a trace is ~1-2 MB of JSON), ~1,500 games.
"""
import glob, json, os, pickle, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, 'scripts')
import order_scan as osc  # decode(), load_game(): the unit's side by the trace's chosen labels

CACHE = os.environ.get('IDEAS_CACHE', '/tmp/claude-1000/s/187541336891/scratchpad/ideas')
BURSTS = ['269', '271', '272', '273', '274', '276', '277', '281', '284', '285', '286', '287', '288', '290', 'levers',
          '291', '292', '293', '294', '295', '296', 'mined', '299', '296s', 'temp', '294s', '300', '301', '302', 'aa',
          'r1s', '299b', '303']


def one(tp: Path, names) -> dict | None:
    g = osc.load_game(tp, names)
    if g is None:
        return None
    trace = json.loads(tp.read_text())
    steps = trace['steps']
    T = len(steps)
    ps = sorted(g['sides'])
    if len(ps) != 2:
        return None
    gt = np.array([s['game_time'] for s in steps], np.float32)
    mat = np.array([[s['material'].get(str(p), 0) for p in ps] for s in steps], np.float32)
    res = np.array([[(s['res'].get(str(p)) or [0, 0, 0, 0])[:4] for p in ps] for s in steps], np.float32)
    val = np.array([[(s.get('value') or {}).get(str(p), np.nan) for p in ps] for s in steps], np.float32)
    ent = np.array([[(s.get('entropy') or {}).get(str(p), np.nan) for p in ps] for s in steps], np.float32)
    hero = np.zeros((T, 2, 3), np.float32)  # heroes listed, alive, levels (alive or dead)
    for i, s in enumerate(steps):
        for j, p in enumerate(ps):
            hs = (s.get('heroes') or {}).get(str(p)) or []
            hero[i, j] = (len(hs), sum(1 for h in hs if h[2]), sum(h[1] for h in hs))
    # each command's side, step by step: the side whose chosen labels of that step (the trace) hold the command's
    # label; when both or neither do, the unit's last known side (a unit id is reused after a death, so a vote over
    # the whole game, order_scan.load_game's, mixes sides: an undead worker's builds landed on the night elf's side)
    kind = {u: osc.unit_kind(Counter(l for _, l, _, _ in seq)) for u, seq in g['units'].items()}
    chosen = g['chosen']
    last: dict = {}
    builds = defaultdict(list)
    atk, atk_unit, mv, immediate = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    unsure = 0
    n_units = Counter()
    seen = set()
    for t in sorted(g['sent']):
        ch = chosen.get(t, {})
        for u, label, aim, op in g['sent'][t]:
            alt = label.replace('harvest (tree)', 'smart (tree)')
            hit = [p for p in ps if label in ch.get(p, {}) or alt in ch.get(p, {})]
            if len(hit) == 1:
                p = last[u] = hit[0]
            else:
                p = last.get(u)
                unsure += 1
            if p is None:
                continue
            if (u, p) not in seen:
                seen.add((u, p))
                n_units[(p, kind[u])] += 1
            if label.startswith('build ') and isinstance(aim, tuple):
                builds[p].append((t, label[6:], aim[0], aim[1]))
            elif label in ('attack (point)', 'patrol (point)') and isinstance(aim, tuple):
                atk[p].append((t, u, aim[0], aim[1], kind[u]))
            elif label == 'attack (unit)':
                atk_unit[p].append((t, u, kind[u]))
            elif label in ('move (point)', 'smart (point)') and isinstance(aim, tuple) and kind[u] in ('army', 'hero'):
                mv[p].append((t, u, aim[0], aim[1], kind[u]))
            elif label.startswith(('train ', 'research ')):
                immediate[p].append((t, label))
    base = {}
    for p in ps:
        b = sorted(builds[p])[:4]
        if b:
            base[p] = (float(np.median([x for _, _, x, _ in b])), float(np.median([y for _, _, _, y in b])))
    out = {'burst': tp.parent.parent.name, 'stem': g['stem'], 'title': g['title'], 'kind': g['kind'],
           'sides': g['sides'], 'learner': g['learner'], 'players': ps,
           'outcome': {int(k): v for k, v in trace['outcome'].items()},
           'gt': gt, 'mat': mat, 'res': res, 'val': val, 'ent': ent, 'hero': hero, 'base': base,
           'builds': dict(builds), 'atk': dict(atk), 'atk_unit': dict(atk_unit), 'mv': dict(mv),
           'immediate': dict(immediate), 'n_units': n_units, 'unsure': unsure,
           'target': bool(trace.get('target'))}
    return out


def main():
    games = []
    for b in BURSTS:
        run = Path(f'runs/burst-{b}')
        if not (run / 'replays').is_dir():
            continue
        try:
            names = {int(k): v for k, v in (json.loads((run / 'vocab.json').read_text()).get('order_names') or {}).items()}
        except (OSError, ValueError):
            names = {}
        n = 0
        for tp in sorted((run / 'replays').glob('*.trace.json')):
            try:
                g = one(tp, names)
            except Exception as e:  # noqa: BLE001
                print('skip', tp.name, repr(e)[:100], file=sys.stderr)
                continue
            if g is not None:
                games.append(g)
                n += 1
        print(b, n, len(games), file=sys.stderr, flush=True)
    pickle.dump(games, open(CACHE + '/traces.pkl', 'wb'))
    print(len(games), 'games', round(os.path.getsize(CACHE + '/traces.pkl') / 1e6), 'MB')


if __name__ == '__main__':
    main()
