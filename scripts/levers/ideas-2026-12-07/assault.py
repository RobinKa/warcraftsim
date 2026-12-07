"""Assaults on the enemy's base and the assaulting side's own value when it starts them (traces + orders' places).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/assault.py

An assault: fights.pushes' event (4+ units with a fresh attack-move within 2,200 of the enemy's base inside 10 s).
A side's assaults are grouped into waves (a new wave after 60 s without one). For each wave: the side's own value
(the critic's, as the trace has it) just before, both sides' material, and whether the side went on to win the game.
"""
import collections, pickle, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *
from fights import pushes


def waves(ts, gap=120):
    out, last = [], None
    for t in ts:
        if last is None or t - last > gap:
            out.append(t)
        last = t
    return out


def main():
    G = [g for g in traces() if all(g['sides'][p]['kind'] == 'agent' for p in g['players']) and len(g['base']) == 2]
    W = []
    for g in G:
        ps = g['players']
        T = len(g['gt'])
        for j, p in enumerate(ps):
            q = ps[1 - j]
            for k, t in enumerate(waves(pushes(g, p, q))):
                t0 = max(0, min(T - 1, t) - 10)
                t1 = min(T - 1, t + 240)
                m = g['mat']
                W.append(dict(race=g['sides'][p]['race'], opp=g['sides'][q]['race'], t=t, k=k, val=float(g['val'][t0, j]),
                              oval=float(g['val'][t0, 1 - j]), share=float(m[t0, j] / max(1.0, m[t0].sum())),
                              won=sc(g['outcome'][p]), swing=float((m[t1, j] - m[t0, j]) - (m[t1, 1 - j] - m[t0, 1 - j])),
                              game=id(g)))
    print(len(W), 'assault waves in', len(G), 'head-to-head traces;', 'waves a side-game:', round(len(W) / len(G) / 2, 2))
    print('\nattacker vs defender | waves | waves a side-game | the wave\'s 2-minute material swing > 0 | attacker wins the game | attacker\'s value before (mean)')
    n_games = collections.Counter()
    for g in G:
        ps = g['players']
        a, b = g['sides'][ps[0]]['race'], g['sides'][ps[1]]['race']
        n_games[(a, b)] += 1
        n_games[(b, a)] += 1
    for a in RACES:
        for b in RACES:
            v = [w for w in W if w['race'] == a and w['opp'] == b]
            if len(v) < 10:
                continue
            print(f"  {a:8s} -> {b:8s} | {len(v):4d} | {len(v) / n_games[(a, b)]:.2f} | {np.mean([w['swing'] > 0 for w in v]):.2f} | "
                  f"{np.mean([w['won'] for w in v]):.3f} | {np.mean([w['val'] for w in v]):+.2f}")
    print('\nall first waves (k = 0): the attacker\'s own value just before | waves | swing > 0 | attacker wins the game')
    for lo, hi in ((-9, -0.6), (-0.6, -0.3), (-0.3, 0), (0, 0.3), (0.3, 0.6), (0.6, 9)):
        v = [w for w in W if lo <= w['val'] < hi and w['k'] == 0]
        if v:
            print(f"  {lo:+.1f}..{hi:+.1f} | {len(v):4d} | {np.mean([w['swing'] > 0 for w in v]):.2f} | {np.mean([w['won'] for w in v]):.3f} +-{mean_se([w['won'] for w in v])[1]:.3f}")
    print('\nlater waves (k >= 1): the attacker\'s own value just before | waves | swing > 0 | attacker wins the game')
    for lo, hi in ((-9, -0.6), (-0.6, -0.3), (-0.3, 0), (0, 0.3), (0.3, 0.6), (0.6, 9)):
        v = [w for w in W if lo <= w['val'] < hi and w['k'] >= 1]
        if v:
            print(f"  {lo:+.1f}..{hi:+.1f} | {len(v):4d} | {np.mean([w['swing'] > 0 for w in v]):.2f} | {np.mean([w['won'] for w in v]):.3f} +-{mean_se([w['won'] for w in v])[1]:.3f}")
    print('\nwaves against undead and orc\'s against night elf (the cells where the assaulting side loses), by the attacker\'s value:')
    sel = [w for w in W if w['opp'] == 'undead' or (w['race'] == 'orc' and w['opp'] == 'nightelf')]
    for lo, hi in ((-9, -0.6), (-0.6, -0.3), (-0.3, 0), (0, 0.3), (0.3, 9)):
        v = [w for w in sel if lo <= w['val'] < hi]
        if v:
            print(f"  {lo:+.1f}..{hi:+.1f} | {len(v):4d} ({len(v) / len(sel):.2f}) | swing > 0 {np.mean([w['swing'] > 0 for w in v]):.2f} | mean swing {np.mean([w['swing'] for w in v]):+.0f} | wins the game {np.mean([w['won'] for w in v]):.3f}")
    print(f"  all: {len(sel)} waves, mean 2-minute swing {np.mean([w['swing'] for w in sel]):+.0f} material, swing > 0 in {np.mean([w['swing'] > 0 for w in sel]):.2f}")
    oth = [w for w in W if w not in sel]
    print(f"  the other cells: {len(oth)} waves, mean swing {np.mean([w['swing'] for w in oth]):+.0f}, swing > 0 in {np.mean([w['swing'] > 0 for w in oth]):.2f}")
    pickle.dump(W, open(CACHE + '/assault.pkl', 'wb'))


if __name__ == '__main__':
    main()
