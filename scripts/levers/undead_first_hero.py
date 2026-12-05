"""Undead's first hero (free under best-2026-12-02) in training rows of forks 291-300: residuals within own race x
opponent race x kind (ai / agent), by first hero. Usage: python undead_first_hero.py [runs...]"""
import json, math, sys
from collections import defaultdict, Counter
sys.path.insert(0, "scripts/levers")
from firsts import is_hero, SCALE
runs = sys.argv[1:] or [f"fgself-{i}" for i in range(291, 301)]
rows = []
for run in runs:
    for f in ("episodes.jsonl", "episodes-remote.jsonl"):
        try:
            fh = open(f"runs/{run}/{f}")
        except FileNotFoundError:
            continue
        for l in fh:
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r.get("eval") or r.get("outcome") is None or not (r.get("prod") or {}).get("order"):
                continue
            k = str(r.get("opponent")).split(":")[0].split(" ")[0]; k = "ai" if k == "script" else "agent"
            s = 1.0 if r["outcome"] > 0 else 0.0 if r["outcome"] < 0 else 0.5
            sides = [(r["race"], r["opponent_race"], s, r["prod"])]
            if str(r.get("opponent")).startswith("self") and (r.get("opp_prod") or {}).get("order"):
                sides.append((r["opponent_race"], r["race"], 1 - s, r["opp_prod"]))
            for race, orace, sc, p in sides:
                h = next((c for c, _ in p["order"] if is_hero(c)), None)
                rows.append((run, race, orace, k, r.get("scenario") or "natural", sc, h))
print(len(rows), "sides")
for race in ("undead", "human", "orc", "nightelf"):
    sub = [x for x in rows if x[1] == race]
    print(f"\n{race}: first heroes", Counter(x[6] for x in sub).most_common(6))
for scen in (("natural",), ("natural", "base2", "late")):
    sub = [x for x in rows if x[1] == "undead" and x[4] in scen and x[6]]
    cell = defaultdict(list)
    for x in sub: cell[(x[2], x[3])].append(x)
    mean = {c: sum(x[5] for x in v) / len(v) for c, v in cell.items()}
    print(f"\nundead first hero, scenarios {scen}, {len(sub)} sides")
    for opp in ("human", "orc", "undead", "nightelf", "all"):
        for kind in ("ai", "agent"):
            by = defaultdict(list)
            for c, v in cell.items():
                if c[1] != kind or (opp != "all" and c[0] != opp): continue
                for x in v: by[x[6]].append((x[5] - mean[c], mean[c]))
            out = []
            for h, xs in sorted(by.items(), key=lambda kv: -len(kv[1])):
                if len(xs) < 25: continue
                n = len(xs); res = sum(a for a, _ in xs) / n
                se = math.sqrt(sum((a - res) ** 2 for a, _ in xs) / max(n - 1, 1) / n)
                pq = max(sum(m * (1 - m) for _, m in xs) / n, 0.05)
                out.append(f"{h} n{n} {SCALE * res / pq:+.0f}±{SCALE * se / pq:.0f}")
            print(f"  vs {opp:8} {kind:5}  " + "  ".join(out))
