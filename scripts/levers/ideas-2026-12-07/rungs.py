"""Do the head-to-head gains show against the fixed outside opponent? Each policy's record against the insane AI,
untaxed and on the handicap rungs (the agent at -25% / -50% income), from the ratings cache's pair totals (read only),
next to its head-to-head-only rating (relative to the control).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/rungs.py
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from transit import load, fit
from common import ELO

RUNGS = ('insane AI', 'insane AI vs -25%', 'insane AI vs -50%')


def main():
    agg, c = load()
    names_ai = sorted({n for p in agg for n in p if 'insane' in n})
    print('AI players in the cache:', names_ai)
    rec = collections.defaultdict(dict)
    for (a, b), (wa, wb, t) in agg.items():
        for x, y, w in ((a, b, (wa, wb, t)), (b, a, (wb, wa, t))):
            if y in RUNGS and 'insane' not in x:
                rec[x][y] = w
    h2h = {k: v for k, v in agg.items() if 'insane' not in k[0] and 'insane' not in k[1] and 'heuristic' not in k[0] and 'heuristic' not in k[1]}
    nh, Rh, Sh, Nh, _, _ = fit(h2h, anchor='spec avg 291ema-heropick2')
    ih = {n: i for i, n in enumerate(nh)}
    rows = []
    for n, r in rec.items():
        if all(k in r and sum(r[k]) >= 100 for k in RUNGS[:2]) and n in ih:
            rows.append((Rh[ih[n]] - 1500, Sh[ih[n]], n, r))
    print(f'\n{len(rows)} policies with 100+ games against the untaxed AI and 100+ on the -25% rung')
    print('policy | h2h-only Elo vs the control | vs insane | at -25% | at -50%')
    X, Y25, Y0, W = [], [], [], []
    for d, se, n, r in sorted(rows, reverse=True):
        def s(k):
            w = r.get(k)
            if not w or sum(w) == 0:
                return '   -   '
            return f'{(w[0] + w[2] / 2) / sum(w):.3f} ({int(sum(w))})'
        print(f'  {n[:46]:46s} | {d:+5.0f} +-{se:3.0f} | {s(RUNGS[0])} | {s(RUNGS[1])} | {s(RUNGS[2])}')
        w = r[RUNGS[1]]
        X.append(d)
        Y25.append((w[0] + w[2] / 2) / sum(w))
        W.append(sum(w))
        w = r[RUNGS[0]]
        Y0.append((w[0] + w[2] / 2) / sum(w))
    X, Y25, Y0, W = map(np.array, (X, Y25, Y0, W))
    # weighted slope of the -25% score on the h2h rating: what 100 Elo of head-to-head rating buys against the AI
    def wls(x, y, w):
        xm, ym = np.average(x, weights=w), np.average(y, weights=w)
        b = (w * (x - xm) * (y - ym)).sum() / (w * (x - xm) ** 2).sum()
        res = y - ym - b * (x - xm)
        se = np.sqrt((w ** 2 * res ** 2 * (x - xm) ** 2).sum()) / (w * (x - xm) ** 2).sum()
        return b, se
    b, se = wls(X, Y25, W)
    print(f'\nscore at -25% per +100 head-to-head Elo: {100 * b:+.3f} +-{100 * se:.3f} (weighted by games; {len(X)} policies)')
    print(f'  if head-to-head Elo were general strength, +100 Elo near a 0.5 score would be +0.14')
    b, se = wls(X, Y0, W)
    print(f'score against the untaxed AI per +100 head-to-head Elo: {100 * b:+.3f} +-{100 * se:.3f} (near 0.92, +100 Elo would be +0.035)')


if __name__ == '__main__':
    main()
