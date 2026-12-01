import json, sys, glob
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, "scripts")
from ops import burst_policy, runs_rel
S = "runs/levers-"
FOCAL = sys.argv[1] if len(sys.argv) > 1 else "runs/fgself-269/averaged/ema-0000000026967686.pt"
games = []
for b in sorted(glob.glob("runs/burst-*/burst.json")):
    bj = json.load(open(b)); d = Path(b).parent
    if not bj.get("current"): continue
    cur, evals = runs_rel(bj["current"]), [runs_rel(e) for e in (bj.get("evals") or [])]
    if FOCAL not in [cur] + evals: continue
    for f in ("episodes-remote.jsonl", "episodes.jsonl"):
        if not (d / f).exists(): continue
        for l in open(d / f):
            try: r = json.loads(l)
            except ValueError: continue
            key = r.get("eval_key") or "current"
            got = burst_policy(key, cur, evals)
            if got is None: continue
            pol, kind = got
            hc = key.split(" @")[1] if " @" in key else ""
            if kind == "ai" and runs_rel(pol) == FOCAL:
                out, me, opp, oname = r["outcome"], r["race"], r["opponent_race"], "insane" + (" " + hc if hc else "")
            elif kind == "h2h" and runs_rel(pol) == FOCAL:  # (current vs the focal: the focal's view)
                out, me, opp, oname = -r["outcome"], r["opponent_race"], r["race"], "peer"
            elif kind == "h2h" and cur == FOCAL:
                out, me, opp, oname = r["outcome"], r["race"], r["opponent_race"], "peer"
            else: continue
            games.append({"burst": d.name, "opp": oname, "me": me, "them": opp, "out": out, "min": r.get("game_time", 0) / 60,
                          "row": r, "focal_side_is_row": not (kind == "h2h" and runs_rel(pol) == FOCAL)})
json.dump([{k: v for k, v in g.items() if k != "row"} for g in games], open(S + "games.json", "w"))
print("games", len(games), "bursts", len({g['burst'] for g in games}))
def lossmass(gs): return sum(1.0 if g["out"] < 0 else 0.5 if g["out"] == 0 else 0.0 for g in gs)
N = len(games); per = 0.125  # Elo per flipped game (table.py)
def show(title, keyf):
    print(f"\n{title}: cell  games  score  losses+ties/2  share-of-all-loss  Elo if all fixed")
    by = defaultdict(list)
    for g in games: by[keyf(g)].append(g)
    tot = lossmass(games)
    for k, gs in sorted(by.items(), key=lambda kv: -lossmass(kv[1])):
        lm = lossmass(gs)
        print(f"  {str(k):34} {len(gs):5} {1 - lm/len(gs):.3f} {lm:7.1f} {lm/tot:6.1%} {lm*per*N/ N:+6.1f}")
show("by opponent kind", lambda g: g["opp"])
show("by own race x opponent race (peers)", lambda g: (g["opp"] == "peer", g["me"][:2] + "-" + g["them"][:2]))
def lb(m): return "<10" if m < 10 else "10-15" if m < 15 else "15-25" if m < 25 else "25+"
show("by length (all)", lambda g: (g["opp"] if g["opp"] != "peer" else "peer", lb(g["min"])))
ties = [g for g in games if g["out"] == 0]
print("\nties", len(ties), "by length", {k: sum(1 for g in ties if lb(g['min']) == k) for k in ("<10","10-15","15-25","25+")})
