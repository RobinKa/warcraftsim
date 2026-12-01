"""269's lineage (policies of fgself-269 and its forks) in the bursts: how its games end, by length. Out-mined (its
gold mined below the opponent's by 10%+) vs level vs ahead on gold; the end state of long wins and long losses against
the opponent's (medians), and the AI games by the AI's race."""
import sys
from collections import defaultdict
sys.path.insert(0, "."); sys.path.insert(0, "scripts/levers")
import numpy as np
from bygames import games
from warcraftsim.fullgame import techtree
from warcraftsim.fullgame.features import is_hero_code
G = [g for g in games() if any(f"fgself-{n}/" in g["pol"] for n in range(269, 300))]
def lb(m): return "<10" if m < 10 else "10-15" if m < 15 else "15-25" if m < 25 else "25+"
def res(g): return "win" if g["out"] > 0 else "loss" if g["out"] < 0 else "tie"
def econ(g):
    a, b = g.get("gold") or 0, g.get("ogold") or 0
    return "out-mined" if a < 0.9 * b else "ahead on gold" if a > 1.1 * b else "level gold"
print(f"{len(G)} games of 269's lineage")
for kind, cond in (("peers", lambda g: g.get("h2h")), ("insane (full)", lambda g: g["opp"] == "insane AI")):
    print(f"\n{kind}: share of losses by economy and length (score in brackets)")
    gs = [g for g in G if cond(g)]
    for L in ("<10", "10-15", "15-25", "25+"):
        sub = [g for g in gs if lb(g["min"]) == L]
        if not sub: continue
        lost = [g for g in sub if g["out"] < 0]; ties = sum(1 for g in sub if g["out"] == 0)
        c = defaultdict(int)
        for g in lost: c[econ(g)] += 1
        print(f"  {L:6} games {len(sub):4} lost {len(lost):4} ties {ties:3} | lost while " + ", ".join(f"{k} {v} ({v / max(1, len(lost)):.0%})" for k, v in sorted(c.items())))
def tier(prod, race):
    built = prod.get("built") or {}; t = techtree.TIERS.get(race, ())
    return 3 if len(t) > 2 and built.get(t[2]) else 2 if len(t) > 1 and built.get(t[1]) else 1
def stats(g, side):
    p = g["prod"] if side == 0 else g["oprod"]; race = g["race"] if side == 0 else g["orace"]
    tr = p.get("trained") or {}
    return {"gold mined k": (g.get("gold") if side == 0 else g.get("ogold") or 0) / 1000, "workers made": sum(v for k, v in tr.items() if k in ("hpea", "opeo", "uaco", "ewsp")),
            "tier": tier(p, race), "research": sum((p.get("research") or {}).values()), "heroes": sum(1 for k in tr if is_hero_code(k)),
            "unit kinds": sum(1 for k in tr if not is_hero_code(k) and k not in ("hpea", "opeo", "uaco", "ewsp")),
            "expansions": p.get("expansions") or 0, "creeps": p.get("creeps") or 0, "kills": p.get("kills") or 0, "lost": p.get("lost") or 0}
print("\nlong games (15+ min) against peers and insane: medians, ours | opponent's")
for kind, cond in (("peers", lambda g: g.get("h2h")), ("insane", lambda g: g["opp"] == "insane AI")):
    for outcome in ("win", "loss", "tie"):
        sub = [g for g in G if cond(g) and g["min"] >= 15 and res(g) == outcome]
        if len(sub) < 15: continue
        A = [stats(g, 0) for g in sub]; B = [stats(g, 1) for g in sub]
        print(f"  {kind:7} {outcome:4} n {len(sub):4}: " + "  ".join(f"{k} {np.median([a[k] for a in A]):g}|{np.median([b[k] for b in B]):g}" for k in A[0]))
print("\ninsane (full) by the AI's race and length: score (n)")
for ro in ("human", "orc", "undead", "nightelf"):
    sub = [g for g in G if g["opp"] == "insane AI" and g["orace"] == ro]
    print(f"  vs {ro:9}" + "  ".join(f"{L} {np.mean([g['out'] > 0 for g in sub if lb(g['min']) == L]):.2f}({sum(1 for g in sub if lb(g['min']) == L)})" for L in ("<10", "10-15", "15-25", "25+") if any(lb(g['min']) == L for g in sub)))
