"""Before the first big fight: supply blocks, idle production with money banked, and the bank itself, per race, and
what each is worth in head-to-head games (within cell; both sides' draws of one policy family: close to randomized,
since nothing has been lost yet).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/idle.py

Window: minute 1.5 to the first big fight's start (firstfight.py's; at most minute 6).
"""
import collections, pickle, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *
from firstfight import fight


def main():
    T2 = pickle.load(open(CACHE + '/traces2.pkl', 'rb'))
    S = []
    for g in traces():
        ps = g['players']
        o = T2.get((g['burst'], g['stem']))
        if o is None or not all(g['sides'][p]['kind'] == 'agent' for p in ps):
            continue
        t = fight(g)
        hi = min(t if t is not None else 720, 720)
        lo = 180
        if hi - lo < 120:
            continue
        f = []
        for j, p in enumerate(ps):
            mk = o['making'][lo:hi, j]
            res = g['res'][lo:hi, j]
            blocked = ((res[:, 2] >= res[:, 3]) & (res[:, 3] < 100)).mean()
            idle = ((mk[:, 0] == 0) & (res[:, 0] >= 200) & (res[:, 2] < res[:, 3])).mean()
            f.append((float(blocked), float(idle), float(res[:, 0].mean()) / 100, float(g['mat'][hi - 1, j]) / 100,
                      float(res[-1, 2])))
        S.append((g['sides'][ps[0]]['race'], g['sides'][ps[1]]['race'], sc(g['outcome'][ps[0]]), f[0], f[1], (hi - lo) / 120))
    print(len(S), 'head-to-head traces; window length minutes: median', np.median([s[5] for s in S]).round(2))
    names = ('supply-blocked share', 'idle with 200+ gold share', 'mean bank (100 gold)', 'material at the window end (100)', 'food used at the end')
    print('\nrace | measure | mean | SD')
    stats = {}
    for race in RACES:
        v = np.array([f for a, b, s, f0, f1, _ in S for r, f in ((a, f0), (b, f1)) if r == race])
        for k, nm in enumerate(names):
            stats[(race, k)] = (v[:, k].mean(), v[:, k].std())
            print(f'  {race:8s} | {nm} | {v[:, k].mean():.3f} | {v[:, k].std():.3f}')
    cells = [(a, b) for a in RACES for b in RACES]
    for ks, label in (((0,), 'supply block alone'), ((1,), 'idle-rich alone'), ((2,), 'bank alone'), ((0, 1, 2), 'the three together'), ((3,), 'material alone'), ((4,), 'food alone')):
        cols = [(race, k) for race in RACES for k in ks]
        X = np.zeros((len(S), len(cells) + len(cols)))
        y = np.array([s[2] for s in S])
        for i, (a, b, s, f0, f1, _) in enumerate(S):
            X[i, cells.index((a, b))] = 1
            for k in ks:
                m, sd = stats[(a, k)]
                X[i, len(cells) + cols.index((a, k))] += (f0[k] - m) / sd
                m, sd = stats[(b, k)]
                X[i, len(cells) + cols.index((b, k))] -= (f1[k] - m) / sd
        bb, se = logit(X, y, l2=1e-2)
        print(f'\n{label}: Elo per +1 SD of the side\'s measure (+-SE)')
        for j, (race, k) in enumerate(cols):
            print(f'  {race:8s} | {names[k]} | {ELO * bb[len(cells) + j]:+6.0f} +-{ELO * se[len(cells) + j]:3.0f}')


if __name__ == '__main__':
    main()
