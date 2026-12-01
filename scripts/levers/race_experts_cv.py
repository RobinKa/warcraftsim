"""Out-of-sample check of the race-expert gain: split the burst games at random in halves (by game), choose each race's
best policy on one half (shrunk as race_ratings.py), score the choice on the other half against 269's EMA there."""
import math, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts/levers")
from warcraftsim.dashboard.ratings import Ratings
from bygames import games, short
G = games(); races = ["human", "orc", "undead", "nightelf"]
F = "runs/fgself-269/averaged/ema-0000000026967686.pt"
r = Ratings(Path("runs"), cache="/nonexistent")

def fit(gs):
    pairs = defaultdict(lambda: [0, 0, 0])
    for g in gs:
        a = f"{g['pol']}|{g['race']}"; b = f"{g['opp']}|{g['orace']}" if g.get("h2h") else g["opp"]
        k, o = ((a, b), g["out"]) if a < b else ((b, a), -g["out"])
        pairs[k][0 if o > 0 else 1 if o < 0 else 2] += 1
    return {p["name"]: p for p in r._fit([(k, v) for k, v in pairs.items()])}

n = defaultdict(int)
for g in G: n[g["pol"]] += 1
P = [p for p in n if n[p] >= 400]
gains = defaultdict(list); picks = defaultdict(lambda: defaultdict(int))
for seed in range(8):
    rnd = random.Random(seed); idx = [rnd.random() < 0.5 for _ in G]
    A = fit([g for g, s in zip(G, idx) if s]); B = fit([g for g, s in zip(G, idx) if not s])
    for x in races:
        vals = [(p, A[f"{p}|{x}"]["rating"], A[f"{p}|{x}"]["se"]) for p in P if f"{p}|{x}" in A and f"{p}|{x}" in B]
        m = sum(v for _, v, _ in vals) / len(vals); obs = sum((v - m) ** 2 for _, v, _ in vals) / (len(vals) - 1)
        tau2 = max(obs - sum(s * s for _, _, s in vals) / len(vals), 0)
        best = max(vals, key=lambda t: m + (t[1] - m) * tau2 / (tau2 + t[2] ** 2))[0]
        picks[x][short(best)] += 1
        gains[x].append(B[f"{best}|{x}"]["rating"] - B[f"{F}|{x}"]["rating"])
w = {x: sum(1 for g in G if g["pol"] == F and g["race"] == x) for x in races}; tot = sum(w.values())
total = [sum(w[x] / tot * gains[x][i] for x in races) for i in range(8)]
for x in races:
    print(f"  {x:9} held-out gain of the half's pick over 269 (same half): mean {np.mean(gains[x]):+6.1f} (splits {', '.join(f'{v:+.0f}' for v in gains[x])}); picks {dict(picks[x])}")
print(f"  mixture over 269's race shares: held-out mean {np.mean(total):+.1f} (sd over splits {np.std(total):.1f})")
