"""The opening as a near-randomized lever: how much the first 3 minutes' timings vary between games of the same
policy, and what a second of each is worth in head-to-head games (all cells; the row's side and the opponent are
near-equal policies, so a side's opening is a draw from one distribution: its effect on the result is close to causal).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/opening.py

Model: logit P(row's side wins) = cell(own race, opp race) + sum_f b[race, f] * (z_own[f] - z_opp[f]), z = the timing
standardised within its race. Elo per SD = 173.7 * b. Ties count 0.5.
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *

# per race: altar, first army building, first supply building, first army unit, worker
KEYS = {'human': {'altar': 'halt', 'barracks': 'hbar', 'supply': 'hhou', 'unit': 'hfoo'},
        'orc': {'altar': 'oalt', 'barracks': 'obar', 'supply': 'otrb', 'unit': 'ogru'},
        'undead': {'altar': 'uaod', 'barracks': 'usep', 'supply': 'uzig', 'unit': 'ugho'},
        'nightelf': {'altar': 'eate', 'barracks': 'eaom', 'supply': 'emow', 'unit': 'earc'}}
HERO = {'human': 'H', 'orc': 'O', 'undead': 'U', 'nightelf': 'E'}
CAP = 300.0
FEATS = ('altar', 'barracks', 'supply', 'unit', 'hero', 'food_1min')


def feats(race, prod):
    first = prod.get('first') or {}
    out = {}
    for f, code in KEYS[race].items():
        out[f] = min(CAP, first.get(code, CAP))
    hs = [t for c, t in first.items() if c[0] == HERO[race] and c[0].isupper() and len(c) == 4 and not c.startswith('R')]
    # (a tavern hero's code starts with N: not the first hero under the rule)
    out['hero'] = min(CAP, min(hs) if hs else CAP)
    out['food_1min'] = prod.get('food_1min', np.nan)
    return out


def main():
    H = [r for r in h2h(rows()) if r['game_time'] >= 240]
    print(len(H), 'head-to-head games of 4+ minutes (peer pool)')
    per = collections.defaultdict(list)
    for r in H:
        r['_f'] = feats(r['race'], r['prod'])
        r['_g'] = feats(r['opponent_race'], r['opp_prod'])
        per[r['race']].append(r['_f'])
        per[r['opponent_race']].append(r['_g'])
    stats = {}
    print('\nrace | timing | mean | SD | 10th | 90th pct  (seconds; food at minute 1)')
    for race in RACES:
        for f in FEATS:
            x = np.array([d[f] for d in per[race]], float)
            x = x[~np.isnan(x)]
            stats[(race, f)] = (x.mean(), x.std())
            print(f'{race:8s} | {f:9s} | {x.mean():6.1f} | {x.std():5.1f} | {np.percentile(x, 10):6.1f} | {np.percentile(x, 90):6.1f}')
    cells = [(a, b) for a in RACES for b in RACES]
    cols = [(race, f) for race in RACES for f in FEATS]
    X = np.zeros((len(H), len(cells) + len(cols)))
    y = np.array([sc(r['outcome']) for r in H])
    for i, r in enumerate(H):
        X[i, cells.index((r['race'], r['opponent_race']))] = 1
        for f in FEATS:
            m, s = stats[(r['race'], f)]
            v = r['_f'][f]
            X[i, len(cells) + cols.index((r['race'], f))] += 0 if np.isnan(v) else (v - m) / s
            m, s = stats[(r['opponent_race'], f)]
            v = r['_g'][f]
            X[i, len(cells) + cols.index((r['opponent_race'], f))] -= 0 if np.isnan(v) else (v - m) / s
    b, se = logit(X, y, l2=1e-3)
    print('\nmultivariate: Elo per +1 SD of the timing (later = +), +-1 SE; and per 10 s')
    tot = {}
    for j, (race, f) in enumerate(cols):
        k = len(cells) + j
        sd = stats[(race, f)][1]
        per10 = ELO * b[k] / sd * 10 if f != 'food_1min' else ELO * b[k] / sd
        print(f'{race:8s} | {f:9s} | {ELO * b[k]:+7.1f} +-{ELO * se[k]:5.1f} | per 10 s (food: per 1) {per10:+6.1f}')
        tot.setdefault(race, []).append((ELO * b[k]) ** 2)
    print('\nopening variance, Elo: SD of the summed opening effect of one side (root of the sum of squares, no covariances)')
    for race in RACES:
        print(f'  {race}: {np.sqrt(sum(tot[race])):.0f}')
    # univariate, one timing at a time (with the cells)
    print('\nunivariate (the cells + one timing): Elo per +1 SD')
    for j, (race, f) in enumerate(cols):
        k = len(cells) + j
        bb, ss = logit(X[:, list(range(len(cells))) + [k]], y, l2=1e-3)
        print(f'{race:8s} | {f:9s} | {ELO * bb[-1]:+7.1f} +-{ELO * ss[-1]:5.1f}')
    # the opening score: each side's fitted opening effect; what the best quartile would be worth
    eff = X[:, len(cells):] * b[len(cells):]
    print('\nthe fitted opening effect of the row side minus the opponent, Elo: SD', round(ELO * eff.sum(1).std(), 1))
    own = np.zeros(len(H))
    for i, r in enumerate(H):
        for f in FEATS:
            m, s = stats[(r['race'], f)]
            v = r['_f'][f]
            own[i] += 0 if np.isnan(v) else b[len(cells) + cols.index((r['race'], f))] * (v - m) / s
    for race in RACES:
        o = ELO * own[[i for i, r in enumerate(H) if r['race'] == race]]
        print(f'  {race}: one side SD {o.std():.0f} Elo; best quartile mean {np.sort(o)[-len(o) // 4:].mean():+.0f}, best decile {np.sort(o)[-len(o) // 10:].mean():+.0f}')


if __name__ == '__main__':
    main()
