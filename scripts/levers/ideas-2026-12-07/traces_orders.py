"""A second pass over the bursts' traces and orders: what each side ordered (every label's count, the heroes'
orders with their times), and what it was making each step (the trace's "making": idle production).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/traces_orders.py

Sides per command as in traces_load.py (the trace's chosen labels of the same step; else the unit's last side).
"""
import json, os, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, 'scripts')
import order_scan as osc
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from traces_load import BURSTS, CACHE


def one(tp: Path, names):
    g = osc.load_game(tp, names)
    if g is None:
        return None
    trace = json.loads(tp.read_text())
    steps = trace['steps']
    ps = sorted(g['sides'])
    if len(ps) != 2:
        return None
    kind = {u: osc.unit_kind(Counter(l for _, l, _, _ in seq)) for u, seq in g['units'].items()}
    labels = {p: Counter() for p in ps}
    hero_orders = {p: [] for p in ps}  # (t, label) of units that learn skills or use items
    unit_atk = {p: [] for p in ps}
    last = {}
    for t in sorted(g['sent']):
        ch = g['chosen'].get(t, {})
        for u, label, aim, op in g['sent'][t]:
            alt = label.replace('harvest (tree)', 'smart (tree)')
            hit = [p for p in ps if label in ch.get(p, {}) or alt in ch.get(p, {})]
            if len(hit) == 1:
                p = last[u] = hit[0]
            else:
                p = last.get(u)
            if p is None:
                continue
            labels[p][label] += 1
            if kind[u] == 'hero':
                hero_orders[p].append((t, label))
            if label == 'attack (unit)':
                unit_atk[p].append((t, kind[u]))
    T = len(steps)
    making = np.zeros((T, 2, 4), np.int16)  # units in training, research under way, buildings under way, tier upgrade
    ups = np.zeros((T, 2), np.int16)
    heroes = {p: [] for p in ps}
    for i, s in enumerate(steps):
        for j, p in enumerate(ps):
            m = (s.get('making') or {}).get(str(p)) or {}
            tr = m.get('train') or {}
            making[i, j] = (sum(tr.values()) if isinstance(tr, dict) else len(tr), len(m.get('research') or ()),
                            sum((m.get('build') or {}).values()) if isinstance(m.get('build'), dict) else len(m.get('build') or ()),
                            len(m.get('upgrade') or ()))
            ups[i, j] = sum(((s.get('upgrades') or {}).get(str(p)) or {}).values())
    for j, p in enumerate(ps):
        hs = (steps[-1].get('heroes') or {}).get(str(p)) or []
        heroes[p] = [(h[0], h[1], h[2], h[3], h[4]) for h in hs]
    return {'burst': tp.parent.parent.name, 'stem': g['stem'], 'labels': labels, 'hero_orders': hero_orders,
            'unit_atk': unit_atk, 'making': making, 'ups': ups, 'heroes_end': heroes, 'players': ps}


def main():
    out = {}
    for b in BURSTS:
        run = Path(f'runs/burst-{b}')
        if not (run / 'replays').is_dir():
            continue
        try:
            names = {int(k): v for k, v in (json.loads((run / 'vocab.json').read_text()).get('order_names') or {}).items()}
        except (OSError, ValueError):
            names = {}
        for tp in sorted((run / 'replays').glob('*.trace.json')):
            try:
                g = one(tp, names)
            except Exception as e:  # noqa: BLE001
                print('skip', tp.name, repr(e)[:100], file=sys.stderr)
                continue
            if g is not None:
                out[(g['burst'], g['stem'])] = g
        print(b, len(out), file=sys.stderr, flush=True)
    pickle.dump(out, open(CACHE + '/traces2.pkl', 'wb'))
    print(len(out), 'games', round(os.path.getsize(CACHE + '/traces2.pkl') / 1e6), 'MB')


if __name__ == '__main__':
    main()
