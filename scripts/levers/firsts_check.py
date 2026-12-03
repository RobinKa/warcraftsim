"""Length-controlled checks of firsts.py's early candidates: only games that lasted past the decision window (so an early
end cannot make the 'late' or 'never' bins), residuals within own race x opponent race x kind."""
import json, math, sys
from collections import defaultdict, Counter
sys.path.insert(0, "scripts/levers")
from firsts import is_building, is_hero, HALLS, FARMS, SCALE
run = sys.argv[1] if len(sys.argv) > 1 else "fgself-296"
rows = []
for f in ("episodes.jsonl", "episodes-remote.jsonl"):
    for l in open(f"runs/{run}/{f}"):
        r = json.loads(l)
        if r.get("eval") or r.get("scenario") not in (None, "natural") or r.get("outcome") is None or not (r.get("prod") or {}).get("first"):
            continue
        k = str(r.get("opponent")).split(":")[0].split(" ")[0]; k = "ai" if k == "script" else "self" if k == "self" else "agent"
        s = 1.0 if r["outcome"] > 0 else 0.0 if r["outcome"] < 0 else 0.5
        sides = [(r["race"], r["opponent_race"], s, r["prod"])]
        if k == "self" and (r.get("opp_prod") or {}).get("first"):
            sides.append((r["opponent_race"], r["race"], 1 - s, r["opp_prod"]))
        for race, orace, sc, p in sides:
            rows.append({"race": race, "orace": orace, "kind": k, "s": sc, "p": p, "min": r.get("game_time", 0) / 60})

def report(title, race, key, min_minutes, kinds=("ai", "self", "agent")):
    sub = [r for r in rows if r["race"] == race and r["min"] >= min_minutes]
    cell = defaultdict(list)
    for r in sub: cell[(r["orace"], r["kind"])].append(r)
    mean = {c: sum(r["s"] for r in v) / len(v) for c, v in cell.items()}
    print(f"\n{title} ({race}, games >= {min_minutes} min)")
    for kset in (("ai",), ("self", "agent")):
        by = defaultdict(list)
        for c, v in cell.items():
            if c[1] not in kset: continue
            for r in v: by[key(r["p"])].append((r["s"] - mean[c], mean[c]))
        for val, xs in sorted(by.items(), key=lambda kv: -len(kv[1])):
            if len(xs) < 30: continue
            n = len(xs); res = sum(x for x, _ in xs) / n; se = math.sqrt(sum((x - res) ** 2 for x, _ in xs) / max(n - 1, 1) / n)
            pq = max(sum(m * (1 - m) for _, m in xs) / n, 0.05)
            print(f"   {'/'.join(kset):10} {str(val):10} n {n:4}  {res:+.3f} ±{se:.3f}  Elo {SCALE * res / pq:+5.0f} ±{SCALE * se / pq:3.0f}")

def first_research_bin(p):
    t = [t for c, t in (p.get("first") or {}).items() if c[0] == "R"]
    return "never" if not t else "<6m" if min(t) < 360 else "6-10m" if min(t) < 600 else ">=10m"
def first_building(p):
    b = [c for c, _ in (p.get("order") or []) if is_building(c) and c not in HALLS and c not in FARMS]
    return b[0] if b else "none"
report("first research", "human", first_research_bin, 10)
report("first building after the hall (no farms)", "human", first_building, 3)
report("first building after the hall (no farms)", "orc", first_building, 3)
report("first building after the hall (no farms)", "nightelf", first_building, 3)
report("first building after the hall (no farms)", "undead", first_building, 3)
c = Counter()
for r in rows:
    if r["race"] == "human":
        t = sorted((t, k) for k, t in (r["p"].get("first") or {}).items() if k[0] == "R")
        if t and t[0][0] < 360: c[t[0][1]] += 1
print("\nhuman's first research when before 6 min:", c.most_common(6))
