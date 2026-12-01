import json, sys, math
import numpy as np
sys.path.insert(0, "scripts/levers"); sys.path.insert(0, "scripts")
from states import logit_fit, SCALE
from ops import tier, score
G = ("tier", "research", "expand", "tech", "siege_air", "hero", "shop")
rows = []
for f in ("episodes.jsonl", "episodes-remote.jsonl"):
    for l in open(f"runs/fgself-288/{f}"):
        r = json.loads(l)
        if "explore_bias" in r and not r.get("drill_stage") and r["outcome"] is not None:
            rows.append(r)
D = np.array([[(r["explore_bias"] or {}).get(g, 0.0) for g in G] for r in rows])
y = np.array([1.0 if r["outcome"] > 0 else 0.0 if r["outcome"] < 0 else 0.5 for r in rows])
keep = y != 0.5; D, y, rows = D[keep], y[keep], [r for r, k in zip(rows, keep) if k]
p = [r.get("prod") or {} for r in rows]
beh = {"research": [sum((x.get("research") or {}).values()) for x in p],
       "heroes": [x.get("heroes", 0) for x in p], "tier": [tier(x, r["race"]) for x, r in zip(p, rows)],
       "creeps": [x.get("creeps", 0) for x in p], "shop": [sum((r.get("shop_bought") or {}).values()) if isinstance(r.get("shop_bought"), dict) else (r.get("shop_bought") or 0) for r in rows],
       "items_used": [sum((r.get("item_uses") or {}).values()) if isinstance(r.get("item_uses"), dict) else (r.get("item_uses") or 0) for r in rows], "minutes": [r.get("game_time", 0) / 60 for r in rows],
       "expansions": [x.get("expansions", 0) or 0 for x in p], "workers": [x.get("workers", 0) for x in p]}
w, se = logit_fit(D, y)
print(f"n {len(y)} decisive eligible games (half unbiased: draws 0); win ~ the 7 draws (logits per unit of draw):")
print("  group        Elo per +1 draw   ±se   | behaviour per +1 draw (OLS slope): research heroes tier creeps shop workers minutes")
B = {k: np.array(v, float) for k, v in beh.items()}
Dx = np.hstack([D, np.ones((len(D), 1))])
slopes = {k: np.linalg.lstsq(Dx, v, rcond=None)[0][:7] for k, v in B.items()}
for i, g in enumerate(G):
    print(f"  {g:10} {SCALE * w[i]:+8.1f} {SCALE * se[i]:6.1f}   |", " ".join(f"{slopes[k][i]:+6.2f}" for k in ("research", "heroes", "tier", "creeps", "shop", "workers", "minutes")))
print("  means:", {k: round(float(v.mean()), 2) for k, v in B.items()})
