"""Does starting an assault cost the side material, against not starting one in the same spot? A matched comparison.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/assault_match.py

Every head-to-head side, every 30 s from minute 3 to 14: its cell, minute band, own value band, material share band,
and whether it starts a new assault wave (fights.pushes; none in the 60 s before) in the next 30 s. Within each
stratum that has both: the 2-minute material swing (own change less the other side's) and the game's result, with a
wave less without, weighted by the smaller count. Observational: a side that walks in may differ from one that does
not in ways the strata miss (what it sees of the enemy); read it as a bound, not a causal estimate.
"""
import collections, sys
import numpy as np
sys.path.insert(0, 'scripts/levers/ideas-2026-12-07')
from common import *
from fights import pushes


def main():
    G = [g for g in traces() if all(g['sides'][p]['kind'] == 'agent' for p in g['players']) and len(g['base']) == 2]
    obs = []
    for gi, g in enumerate(G):
        ps = g['players']
        T = len(g['gt'])
        for j, p in enumerate(ps):
            q = ps[1 - j]
            pt = np.array(sorted(pushes(g, p, q)), int)
            for t in range(360, min(T - 250, 14 * 120), 60):
                if ((pt >= t - 120) & (pt < t)).any():
                    continue  # already assaulting
                treat = bool(((pt >= t) & (pt < t + 60)).any())
                m = g['mat']
                sw = float((m[t + 240, j] - m[t, j]) - (m[t + 240, 1 - j] - m[t, 1 - j]))
                val = float(g['val'][t, j])
                sh = float(m[t, j] / max(1.0, m[t].sum()))
                obs.append((g['sides'][p]['race'], g['sides'][q]['race'], t, val, sh, treat, sw, sc(g['outcome'][p]), gi))
    print(len(obs), 'side-moments;', sum(o[5] for o in obs), 'start a wave')

    def band(o):
        return (o[0], o[1], 0 if o[2] < 600 else 1 if o[2] < 960 else 2, int(np.digitize(o[3], (-0.3, -0.1, 0.1, 0.3))),
                int(np.digitize(o[4], (0.44, 0.48, 0.52, 0.56))))

    def effect(sel, name):
        st = collections.defaultdict(lambda: ([], []))
        for o in sel:
            st[band(o)][0 if o[5] else 1].append(o)
        num_s = num_w = den = 0.0
        var_s = var_w = 0.0
        n1 = n0 = 0
        for k, (a, b) in st.items():
            if len(a) < 2 or len(b) < 2:
                continue
            w = min(len(a), len(b))
            ds = np.mean([o[6] for o in a]) - np.mean([o[6] for o in b])
            dw = np.mean([o[7] for o in a]) - np.mean([o[7] for o in b])
            num_s += w * ds; num_w += w * dw; den += w
            var_s += w * w * (np.var([o[6] for o in a]) / len(a) + np.var([o[6] for o in b]) / len(b))
            var_w += w * w * (np.var([o[7] for o in a]) / len(a) + np.var([o[7] for o in b]) / len(b))
            n1 += len(a); n0 += len(b)
        if den:
            print(f'  {name:42s} | waves {n1:4d} | no wave {n0:5d} | swing {num_s / den:+5.0f} +-{np.sqrt(var_s) / den:3.0f} | '
                  f'game score {num_w / den:+.3f} +-{np.sqrt(var_w) / den:.3f}')

    print('\nstarting a wave less not starting one, same cell, minute band, own value band and material share band:')
    effect(obs, 'all cells')
    effect([o for o in obs if o[1] == 'undead' and o[0] != 'undead'], 'human, orc, night elf into undead')
    effect([o for o in obs if o[1] == 'undead' and o[0] == 'undead'], 'undead into undead')
    effect([o for o in obs if o[0] == 'orc' and o[1] == 'nightelf'], 'orc into night elf')
    effect([o for o in obs if o[0] == 'human' and o[1] == 'undead'], 'human into undead')
    effect([o for o in obs if o[0] == 'orc' and o[1] == 'undead'], 'orc into undead')
    effect([o for o in obs if o[0] == 'nightelf' and o[1] == 'undead'], 'night elf into undead')
    effect([o for o in obs if o[0] == 'undead' and o[1] != 'undead'], 'undead into the others')
    for b in ('human', 'orc', 'nightelf'):
        effect([o for o in obs if o[0] == 'undead' and o[1] == b], 'undead into ' + b)
    effect([o for o in obs if o[1] != 'undead' and o[0] != 'undead' and not (o[0] == 'orc' and o[1] == 'nightelf')], 'the rest (no undead, not orc into NE)')
    print('\nby the side\'s own value before (cells into undead and orc into night elf):')
    sel = [o for o in obs if (o[1] == 'undead') or (o[0] == 'orc' and o[1] == 'nightelf')]
    for lo, hi in ((-9, -0.1), (-0.1, 0.1), (0.1, 9)):
        effect([o for o in sel if lo <= o[3] < hi], f'value {lo:+.1f}..{hi:+.1f}')
    print('by material share before (same cells):')
    for lo, hi in ((0, 0.48), (0.48, 0.52), (0.52, 1)):
        effect([o for o in sel if lo <= o[4] < hi], f'share {lo:.2f}..{hi:.2f}')


if __name__ == '__main__':
    main()
