"""Bradley-Terry over every burst game from burst-260 on, each policy split by the race it played (policy|race; the
AI rungs as the pooled table has them): which policy is best as which race, and what picking the best per race would
be worth (empirical-Bayes shrinkage across the policies of a race)."""
import math, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts/levers")
from warcraftsim.dashboard.ratings import Ratings, SCALE
from bygames import games, short
G = games()
pairs = defaultdict(lambda: [0, 0, 0])
for g in G:
    a = f"{g['pol']}|{g['race']}"
    b = f"{g['opp']}|{g['orace']}" if g.get("h2h") else g["opp"]
    k = (a, b) if a < b else (b, a)
    o = g["out"] if a < b else -g["out"]
    pairs[k][0 if o > 0 else 1 if o < 0 else 2] += 1
r = Ratings(Path("runs"), cache="/nonexistent")  # (an empty state: the fit alone)
fit = {p["name"]: p for p in r._fit([(k, v) for k, v in pairs.items()])}
races = ["human", "orc", "undead", "nightelf"]
pols = sorted({g["pol"] for g in G}, key=lambda p: -sum(1 for g in G if g["pol"] == p))
games_n = defaultdict(int)
for g in G: games_n[(g["pol"], g["race"])] += 1
print("policy x own race ratings (BT over all burst games since 260; ± se; n games):")
print(f"  {'policy':26}" + "".join(f"{x:>20}" for x in races))
rows = {}
for p in pols:
    cells = [fit.get(f"{p}|{x}") for x in races]
    if sum(games_n[(p, x)] for x in races) < 300: continue
    rows[p] = cells
    print(f"  {short(p):26}" + "".join(f"{c['rating']:8.0f} ±{c['se']:3.0f} {games_n[(p, x)]:5}" if c else f"{'-':>20}" for c, x in zip(cells, races)))
print("\nper race: spread across policies (observed sd, mean se, implied true sd tau), the best shrunk vs 269's EMA:")
F = "runs/fgself-269/averaged/ema-0000000026967686.pt"
share = {x: sum(games_n[(F, x)] for _ in [0]) for x in races}; tot = sum(share.values())
gain = 0.0
for i, x in enumerate(races):
    vals = [(p, c[i]["rating"], c[i]["se"]) for p, c in rows.items() if c[i] and c[i]["se"]]
    m = sum(v for _, v, _ in vals) / len(vals)
    obs = sum((v - m) ** 2 for _, v, _ in vals) / (len(vals) - 1)
    se2 = sum(s * s for _, _, s in vals) / len(vals)
    tau2 = max(obs - se2, 0.0)
    shr = [(p, m + (v - m) * tau2 / (tau2 + s * s)) for p, v, s in vals]
    best = max(shr, key=lambda t: t[1]); base = next(v for p, v in shr if p == F)
    print(f"  {x:9} sd {math.sqrt(obs):5.1f} se {math.sqrt(se2):5.1f} tau {math.sqrt(tau2):5.1f} | best {short(best[0]):24} {best[1]:6.0f} vs 269 {base:6.0f}: {best[1] - base:+5.1f}  (269's games as {x}: {share[x] / tot:.0%})")
    gain += share[x] / tot * (best[1] - base)
print(f"  a race-expert mixture over 269's own race shares: {gain:+.1f} Elo (shrunk)")

# each policy's race-specific deviation from its own mean (the races weighed alike), and the noise-corrected spread
print("\nrace-specific deviations (rating as the race minus the policy's mean over its races), policies with >= 400 games:")
import numpy as np
P = [p for p, c in rows.items() if all(c)]
R = np.array([[c[i]["rating"] for i in range(4)] for c in (rows[p] for p in P)])
SE = np.array([[c[i]["se"] for i in range(4)] for c in (rows[p] for p in P)])
mu = R.mean(1, keepdims=True); D = R - mu
for i, x in enumerate(races):
    obs = D[:, i].var(ddof=1); se2 = (SE[:, i] ** 2).mean() * 0.75  # (a deviation's noise: ~3/4 of the cell's, its own share of the mean removed)
    tau2 = max(obs - se2, 0.0)
    print(f"  {x:9} deviation sd {math.sqrt(obs):5.1f}, noise {math.sqrt(se2):5.1f}, true {math.sqrt(tau2):5.1f}; mean deviation {D[:, i].mean():+6.1f}")
    D[:, i] = D[:, i].mean() + (D[:, i] - D[:, i].mean()) * tau2 / (tau2 + SE[:, i] ** 2 * 0.75)
mu_se = np.sqrt((SE ** 2).sum(1)) / 4
tau_mu2 = max(mu.var(ddof=1) - (mu_se ** 2).mean(), 0.0)
mu_s = mu.mean() + (mu - mu.mean()) * tau_mu2 / (tau_mu2 + mu_se[:, None] ** 2)
S = mu_s + D
f = P.index(F)
print(f"\n  {'policy':26} {'mean':>6}" + "".join(f"{x:>10}" for x in races) + "   (shrunk)")
for j in np.argsort(-mu_s[:, 0])[:10]:
    print(f"  {short(P[j]):26} {mu_s[j, 0]:6.0f}" + "".join(f"{S[j, i]:10.0f}" for i in range(4)))
best_single = mu_s.max(); best = S.max(0)
w = np.array([share[x] / tot for x in races])
print(f"\n  best single policy (shrunk mean) {best_single:.0f}; 269's EMA {mu_s[f, 0]:.0f}")
print("  best per race:", {x: short(P[int(S[:, i].argmax())]) for i, x in enumerate(races)})
print(f"  race-expert mixture {float((w * best).sum()):.0f}: {float((w * best).sum()) - best_single:+.1f} over the best single policy, "
      f"{float((w * best).sum()) - mu_s[f, 0]:+.1f} over 269's EMA")
