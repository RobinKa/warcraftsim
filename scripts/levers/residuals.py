"""Performance above expectation by any game attribute: each burst game's expected score from the race-split fit
(race_ratings.py's players policy|race against opponent|race or the AI rung), the residual (outcome - expected),
grouped; a group's Elo-equivalent = 173.7 * its residual sum / its sum of p(1-p) (the rating change that group's
games alone would ask for). Policies with >= 400 games."""
import math, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts/levers")
from warcraftsim.dashboard.ratings import Ratings, SCALE
from bygames import games, short
from warcraftsim.fullgame.features import is_hero_code
from warcraftsim.fullgame import techtree
G = games(); r = Ratings(Path("runs"), cache="/nonexistent")
pairs = defaultdict(lambda: [0, 0, 0])
for g in G:
    a = f"{g['pol']}|{g['race']}"; b = f"{g['opp']}|{g['orace']}" if g.get("h2h") else g["opp"]
    k, o = ((a, b), g["out"]) if a < b else ((b, a), -g["out"])
    pairs[k][0 if o > 0 else 1 if o < 0 else 2] += 1
fit = {p["name"]: p["rating"] for p in r._fit([(k, v) for k, v in pairs.items()])}
for g in G:
    a = fit[f"{g['pol']}|{g['race']}"]; b = fit[f"{g['opp']}|{g['orace']}" if g.get("h2h") else g["opp"]]
    g["p"] = 1 / (1 + math.exp(-(a - b) / SCALE)); g["s"] = 1.0 if g["out"] > 0 else 0.0 if g["out"] < 0 else 0.5

def table(title, key, min_n=40, sort_by_elo=True):
    by = defaultdict(list)
    for g in G:
        k = key(g)
        if k is not None: by[k].append(g)
    print(f"\n{title}:  n  score  expected  Elo-equivalent ±se")
    rows = []
    for k, gs in by.items():
        if len(gs) < min_n: continue
        res = sum(g["s"] - g["p"] for g in gs); info = sum(g["p"] * (1 - g["p"]) for g in gs)
        rows.append((k, len(gs), sum(g["s"] for g in gs) / len(gs), sum(g["p"] for g in gs) / len(gs), SCALE * res / info, SCALE / math.sqrt(info)))
    for k, n, s, e, elo, se in sorted(rows, key=lambda t: (str(t[0][0]) if isinstance(t[0], tuple) else "", -t[4])):
        print(f"  {str(k):44} {n:5} {s:.3f} {e:.3f} {elo:+7.1f} ±{se:4.1f}")

def heroes(g):
    hs = sorted(c for c in (g["prod"].get("trained") or {}) if is_hero_code(c))
    return hs
table("own race x heroes trained (single-hero games)", lambda g: (g["race"], heroes(g)[0]) if len(heroes(g)) == 1 else None)
table("own race x number of heroes", lambda g: (g["race"], len(heroes(g))))

def first_hero(g):
    hs = heroes(g)
    return hs[0] if len(hs) == 1 else None
table("own race x opponent race x the only hero", lambda g: (g["race"][:2] + "-" + g["orace"][:2], first_hero(g)) if first_hero(g) else None, min_n=60)
# robustness: the same in the 269 lineage (policies from 269 on) and in the earlier ones
late = lambda g: any(f"fgself-{n}/" in g["pol"] for n in range(269, 300))
for name, cond in (("269 and its forks", late), ("before 269", lambda g: not late(g))):
    table(f"[{name}] own race x the only hero", lambda g, c=cond: (g["race"], first_hero(g)) if first_hero(g) and c(g) else None, min_n=60)
# what a fixed best-hero rule would be worth per race (the residuals' gap to the race's current mix, games weighted)
print("\nif every single-hero game had its matchup's best hero (by residual; within-matchup, shrunk to 0 by n):")
cells = defaultdict(lambda: defaultdict(list))
for g in G:
    h = first_hero(g)
    if h: cells[(g["race"], g["orace"])][h].append(g)
tot_gain = defaultdict(float); tot_n = defaultdict(int)
for (ra, ro), hs in cells.items():
    est = {}
    for h, gs in hs.items():
        info = sum(g["p"] * (1 - g["p"]) for g in gs); res = sum(g["s"] - g["p"] for g in gs)
        est[h] = (SCALE * res / info) * (info / (info + 25.0))  # (shrunk: a prior of ~100 games' information at 0)
    n = sum(len(gs) for gs in hs.values()); mix = sum(est[h] * len(gs) for h, gs in hs.items()) / n
    best = max(est, key=est.get)
    tot_gain[ra] += (est[best] - mix) * n; tot_n[ra] += n
    print(f"  {ra[:2]}-{ro[:2]} best {best} {est[best]:+6.1f} vs mix {mix:+6.1f}: {est[best] - mix:+6.1f}  " + " ".join(f"{h}:{len(gs)}" for h, gs in sorted(hs.items())))
for ra in tot_gain:
    print(f"  {ra:9} {tot_gain[ra] / tot_n[ra]:+6.1f} Elo as {ra}")
print(f"  pooled (races alike) {sum(tot_gain[ra] / tot_n[ra] for ra in tot_gain) / 4:+.1f}")
