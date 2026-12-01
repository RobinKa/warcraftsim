import json, math, sys
from pathlib import Path
sys.path.insert(0, ".")
from warcraftsim.dashboard.ratings import Ratings, SCALE
S = "runs/levers-"
r = Ratings(Path("runs"), cache=sys.argv[1] if len(sys.argv) > 1 else S + "cache.json")
t = r.table()
rat = {p["name"]: p["rating"] for p in t["players"]}
json.dump(rat, open(S + "ratings.json", "w"))
for p in t["players"][:12]:
    print(p["name"], p["rating"], p["se"], p["games"])
focal = [n for n in rat if "fgself-269" in n and "26967686" in n]
print(focal)
for f in focal:
    played = r.state["played"].get(f, {})
    tot = {}
    for folder, recs in played.items():
        for o, rec in recs.items():
            t3 = tot.setdefault(o, [0, 0, 0])
            for i in range(3): t3[i] += rec[i]
    I = 0.0; n = 0
    for o, (w, d, l) in tot.items():
        g = w + d + l; n += g
        p = 1 / (1 + math.exp(-(rat[f] - rat.get(o, 1500)) / SCALE))
        I += g * p * (1 - p)
    print(f, "games", n, "I", round(I, 1), "Elo per flipped game", round(SCALE / I, 3))
    for o, rec in sorted(tot.items(), key=lambda kv: -sum(kv[1]))[:12]:
        print("   ", o, rec, rat.get(o))
