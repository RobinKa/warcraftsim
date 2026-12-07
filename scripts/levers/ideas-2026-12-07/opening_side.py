"""Checks on the opening regression (opening.py): the start spot as a confounder, and an out-of-sample test.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/opening_side.py

1. The start spot (the row's "side": player slot 0 left, 1 right): the score by spot, the timings by spot, and the
   opening's coefficients with cell x spot fixed effects.
2. Split half: fit on the even rows, score the odd rows. The fitted opening difference's slope on the held-out rows
   (1.0: no overfit), and the held-out residual score of the sides whose fitted opening is in their race's best
   quartile and decile (the fit's promise against what the held-out games gave).
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *
from opening import feats, FEATS


def design(H, stats, spot):
    cells = [(a, b, s) for a in RACES for b in RACES for s in ((0, 1) if spot else (0,))]
    cols = [(race, f) for race in RACES for f in FEATS]
    X = np.zeros((len(H), len(cells) + len(cols)))
    own = np.zeros((len(H), len(cols)))
    for i, r in enumerate(H):
        X[i, cells.index((r['race'], r['opponent_race'], int(r.get('side') or 0) if spot else 0))] = 1
        for f in FEATS:
            m, s = stats[(r['race'], f)]
            v = r['_f'][f]
            z = 0 if np.isnan(v) else (v - m) / s
            X[i, len(cells) + cols.index((r['race'], f))] += z
            own[i, cols.index((r['race'], f))] = z
            m, s = stats[(r['opponent_race'], f)]
            v = r['_g'][f]
            X[i, len(cells) + cols.index((r['opponent_race'], f))] -= 0 if np.isnan(v) else (v - m) / s
    return X, own, len(cells), cols


def main():
    H = [r for r in h2h(rows()) if r['game_time'] >= 240]
    per = collections.defaultdict(list)
    for r in H:
        r['_f'] = feats(r['race'], r['prod'])
        r['_g'] = feats(r['opponent_race'], r['opp_prod'])
        per[r['race']].append(r['_f'])
        per[r['opponent_race']].append(r['_g'])
    stats = {}
    for race in RACES:
        for f in FEATS:
            x = np.array([d[f] for d in per[race]], float)
            x = x[~np.isnan(x)]
            stats[(race, f)] = (x.mean(), x.std())
    y = np.array([sc(r['outcome']) for r in H])
    side = np.array([int(r.get('side') or 0) for r in H])
    print(len(H), 'games; the row side in slot 0:', round(float((side == 0).mean()), 3))
    print('score of the row side by its slot: slot 0 %.3f (n=%d), slot 1 %.3f (n=%d)' % (y[side == 0].mean(), (side == 0).sum(), y[side == 1].mean(), (side == 1).sum()))
    mir = np.array([r['race'] == r['opponent_race'] for r in H])
    for race in RACES:
        m = np.array([r['race'] == race and r['opponent_race'] == race for r in H])
        a = y[m & (side == 0)]
        print(f'  {race} mirror: slot 0 scores {a.mean():.3f} +-{a.std() / np.sqrt(len(a)):.3f} (n={len(a)})')
    print('timings by slot (own side): race | timing | slot 0 | slot 1 | difference in SDs')
    for race in RACES:
        for f in ('altar', 'unit', 'hero', 'food_1min'):
            a = np.array([r['_f'][f] for r in H if r['race'] == race and int(r.get('side') or 0) == 0], float)
            b = np.array([r['_f'][f] for r in H if r['race'] == race and int(r.get('side') or 0) == 1], float)
            print(f'  {race:8s} | {f:9s} | {np.nanmean(a):6.1f} | {np.nanmean(b):6.1f} | {(np.nanmean(a) - np.nanmean(b)) / stats[(race, f)][1]:+.2f}')
    for spot in (False, True):
        X, own, nc, cols = design(H, stats, spot)
        b, se = logit(X, y, l2=1e-3)
        print('\ncoefficients, Elo per +1 SD (+-SE)' + (' WITH cell x slot fixed effects' if spot else ' (cells only, as opening.py)'))
        print('  ' + ' | '.join(f'{race[:2]} {f}: {ELO * b[nc + j]:+.0f} +-{ELO * se[nc + j]:.0f}' for j, (race, f) in enumerate(cols)
                               if abs(b[nc + j]) > 2 * se[nc + j]))
        o = ELO * (own @ b[nc:])
        print('  one side\'s fitted opening effect, SD by race: ' + ', '.join(
            f"{race} {o[[i for i, r in enumerate(H) if r['race'] == race]].std():.0f}" for race in RACES))
    # split half
    X, own, nc, cols = design(H, stats, True)
    idx = np.arange(len(H))
    for name, tr, te in (('fit even, test odd', idx % 2 == 0, idx % 2 == 1), ('fit odd, test even', idx % 2 == 1, idx % 2 == 0)):
        b, se = logit(X[tr], y[tr], l2=1e-3)
        d = X[te][:, nc:] @ b[nc:]
        Z = np.c_[X[te][:, :nc], d]
        bb, ss = logit(Z, y[te], l2=1e-3)
        print(f'\n{name}: slope of the fitted opening difference on the held-out games {bb[-1]:.2f} +-{ss[-1]:.2f} (1.0 = no overfit); '
              f'its SD {ELO * d.std():.0f} Elo')
        # held-out residuals by the own side's fitted opening quantile
        base = 1 / (1 + np.exp(-(X[te][:, :nc] @ bb[:nc])))  # the cell x slot mean on the held-out half
        o = own[te] @ b[nc:]
        res = y[te] - base
        Ht = [r for r, t in zip(H, te) if t]
        for race in RACES:
            m = np.array([r['race'] == race for r in Ht])
            q75, q90, q25 = np.percentile(o[m], 75), np.percentile(o[m], 90), np.percentile(o[m], 25)
            top, dec, low = m & (o >= q75), m & (o >= q90), m & (o <= q25)
            print(f'  {race:8s}: best quartile promised {ELO * o[top].mean():+.0f} Elo, held-out residual score {res[top].mean():+.3f} +-{res[top].std() / np.sqrt(top.sum()):.3f} '
                  f'(~{695 * res[top].mean():+.0f} Elo); best decile promised {ELO * o[dec].mean():+.0f}, got {res[dec].mean():+.3f} +-{res[dec].std() / np.sqrt(dec.sum()):.3f}; '
                  f'worst quartile promised {ELO * o[low].mean():+.0f}, got {res[low].mean():+.3f} +-{res[low].std() / np.sqrt(low.sum()):.3f}')


if __name__ == '__main__':
    main()
