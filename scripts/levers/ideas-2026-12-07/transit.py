"""Is the yardstick sound? Bradley-Terry fit of the ratings cache's pair totals (READ ONLY), then:
  1. goodness of fit by pair (observed score against the fit's): are there cycles the single rating hides?
  2. the same policies rated from their head-to-head games alone and from their AI games alone: do the two agree?
  3. the spread of ratings across the checkpoints / EMAs of one run.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/transit.py
"""
import collections, json, math, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import ELO

ANCHOR = 'insane AI'


def load(since_bucket=0):
    c = json.load(open('runs/.ratings-cache-v11.json'))
    agg = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for k, v in c['pairs'].items():
        a, b, bucket = k.split('\t')
        if int(bucket) < since_bucket:
            continue
        for i in range(3):
            agg[(a, b)][i] += v[i]
    return agg, c


def fit(pairs, iters=400, prior=1.0, anchor=ANCHOR):
    """pairs: {(a, b): [wins of a, wins of b, ties]} -> ratings (Elo, anchor 1500), SEs."""
    names = sorted({n for p in pairs for n in p})
    ix = {n: i for i, n in enumerate(names)}
    n = len(names)
    W = np.zeros((n, n))
    for (a, b), (wa, wb, t) in pairs.items():
        W[ix[a], ix[b]] += wa + t / 2
        W[ix[b], ix[a]] += wb + t / 2
    ANCHOR = anchor
    if ANCHOR in ix:
        for i in range(n):
            if i != ix[ANCHOR]:
                W[i, ix[ANCHOR]] += prior / 2
                W[ix[ANCHOR], i] += prior / 2
    N = W + W.T
    r = np.zeros(n)
    for _ in range(iters):
        P = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))
        g = (W - N * P).sum(1)
        h = (N * P * (1 - P)).sum(1) + 1e-9
        r = r + 0.7 * g / h
        if ANCHOR in ix:
            r -= r[ix[ANCHOR]]
    P = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))
    H = -(N * P * (1 - P))
    np.fill_diagonal(H, (N * P * (1 - P)).sum(1) + 1e-9)
    if ANCHOR in ix:
        keep = [i for i in range(n) if i != ix[ANCHOR]]
        cov = np.zeros((n, n))
        cov[np.ix_(keep, keep)] = np.linalg.inv(H[np.ix_(keep, keep)])
    else:
        cov = np.linalg.pinv(H)
    return names, 1500 + ELO * r, ELO * np.sqrt(np.clip(np.diag(cov), 0, None)), N, W, P


def main():
    # buckets are hours since the epoch (time // 3600): 2026-11-28 ~ 498830
    agg, c = load()
    recent, _ = load(since_bucket=498830)
    for label, pairs in (('all games', agg), ('since 2026-11-28 (269 EMA and later)', recent)):
        names, R, SE, N, W, P = fit(pairs)
        ix = {n: i for i, n in enumerate(names)}
        print(f'\n== {label}: {len(names)} players, {int(N.sum() / 2)} games')
        top = sorted(((R[i], SE[i], names[i], N[i].sum()) for i in range(len(names)) if N[i].sum() >= 300 and 'insane' not in names[i]),
                     reverse=True)[:22]
        for r, se, nm, g in top:
            print(f'  {r:6.0f} +-{se:4.0f}  {nm}  ({int(g)} games)')
        # 1. goodness of fit by pair
        chi, df, worst = 0.0, 0, []
        chi_ai, df_ai = 0.0, 0
        for (a, b), (wa, wb, t) in pairs.items():
            n = wa + wb + t
            if n < 60:
                continue
            i, j = ix[a], ix[b]
            p = P[i, j]
            obs = (wa + t / 2) / n
            # the fit's binomial variance, less for the ties (a tie is a half, not a draw of 0 or 1)
            var = max(p * (1 - p) - 0.25 * t / n, 0.02) / n
            z = (obs - p) / math.sqrt(var)
            if 'insane' in a or 'insane' in b:
                chi_ai += z * z
                df_ai += 1
            else:
                chi += z * z
                df += 1
                worst.append((abs(z), z, a, b, int(n), obs, p))
        print(f'  pairs of policies with 60+ games: {df}; chi2/pair {chi / max(1, df):.2f} (1.0 = the single rating explains the pair scores)')
        print(f'  policy-vs-AI pairs with 60+ games: {df_ai}; chi2/pair {chi_ai / max(1, df_ai):.2f}')
        for _, z, a, b, n, obs, p in sorted(worst, reverse=True)[:8]:
            print(f'    z {z:+.1f}  {a}  vs  {b}  n={n}  observed {obs:.3f}  fit {p:.3f}')
    # 2. h2h-only against AI-only ratings (recent)
    h2h = {k: v for k, v in recent.items() if 'insane' not in k[0] and 'insane' not in k[1]}
    ai = {k: v for k, v in recent.items() if (k[0] == ANCHOR or k[1] == ANCHOR)}
    nh, Rh, Sh, Nh, _, _ = fit(h2h, anchor='spec avg 291ema-heropick2')
    na, Ra, Sa, Na, _, _ = fit(ai)
    ih, ia = {n: i for i, n in enumerate(nh)}, {n: i for i, n in enumerate(na)}
    both = [n for n in nh if n in ia and Nh[ih[n]].sum() >= 250 and Na[ia[n]].sum() >= 80]
    x = np.array([Rh[ih[n]] for n in both])
    y = np.array([Ra[ia[n]] for n in both])
    print(f'\n== {len(both)} policies with 250+ head-to-head and 80+ untaxed AI games since 11-28:')
    print(f'  correlation of the head-to-head-only rating with the AI-only rating: {np.corrcoef(x, y)[0, 1]:+.2f}')
    print(f'  SD of the h2h-only ratings {x.std():.0f}, of the AI-only ratings {y.std():.0f} (their mean SE {np.mean([Sa[ia[n]] for n in both]):.0f})')
    for n in sorted(both, key=lambda n: -Rh[ih[n]])[:40]:
        w = ai.get((n, ANCHOR)) or [ai[(ANCHOR, n)][1], ai[(ANCHOR, n)][0], ai[(ANCHOR, n)][2]]
        print(f'    {n[:52]:52s} h2h-only {Rh[ih[n]] - x.mean():+5.0f} +-{Sh[ih[n]]:3.0f} | vs insane {(w[0] + w[2] / 2) / sum(w):.3f} (n={int(sum(w))})')
    # 3. spread across the checkpoints of one run (all games)
    names, R, SE, N, W, P = fit(agg)
    by = collections.defaultdict(list)
    for i, nm in enumerate(names):
        if N[i].sum() < 100 or 'insane' in nm:
            continue
        if '/' in nm and nm.split('/')[1].split(' ')[0].isdigit():
            by[(nm.split('/')[0], 'raw checkpoints')].append((R[i], SE[i], nm))
        elif ' avg ema-' in nm:
            by[(nm.split(' avg')[0], 'EMAs')].append((R[i], SE[i], nm))
        elif ' avg swa-' in nm:
            by[(nm.split(' avg')[0], 'window averages')].append((R[i], SE[i], nm))
    print('\n== spread across one run\'s checkpoints (100+ games each): SD of the ratings, the mean SE, the noise-free SD')
    for (run, kind), v in sorted(by.items()):
        if len(v) < 3:
            continue
        r = np.array([x[0] for x in v])
        se = np.array([x[1] for x in v])
        true = math.sqrt(max(0.0, r.var(ddof=1) - (se ** 2).mean()))
        print(f'  {run} {kind}: n={len(v)} mean {r.mean():.0f} SD {r.std(ddof=1):.0f} mean SE {se.mean():.0f} -> true SD {true:.0f}; range {r.min():.0f}..{r.max():.0f}')


if __name__ == '__main__':
    main()
