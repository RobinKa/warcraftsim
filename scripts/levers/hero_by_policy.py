"""Each policy's share of the race's best hero (orc Far Seer, human Archmage, night elf Priestess of the Moon) against its
rating as that race (race_ratings.py's fit): does the race-expert gain come from the hero pick?"""
import sys
from collections import defaultdict
sys.path.insert(0, "."); sys.path.insert(0, "scripts/levers")
import numpy as np
from bygames import games, short
from warcraftsim.fullgame.features import is_hero_code
import residuals as R  # (the fit and each game's expected score)
BEST = {"orc": "Ofar", "human": "Hamg", "nightelf": "Emoo", "undead": None}
for race, hero in BEST.items():
    if not hero: continue
    by = defaultdict(list)
    for g in R.G:
        if g["race"] != race: continue
        hs = sorted(c for c in (g["prod"].get("trained") or {}) if is_hero_code(c))
        if hs: by[g["pol"]].append((hs[0] == hero if len(hs) == 1 else hero in hs, g["s"] - g["p"], g))
    rows = []
    for p, v in by.items():
        if len(v) < 80: continue
        share = np.mean([x[0] for x in v])
        rating = R.fit[f"{p}|{race}"]
        rows.append((p, share, rating, len(v)))
    sh = np.array([r[1] for r in rows]); rt = np.array([r[2] for r in rows])
    print(f"{race}: {hero} share across {len(rows)} policies {sh.min():.2f}-{sh.max():.2f}; corr(share, rating as {race}) {np.corrcoef(sh, rt)[0, 1]:+.2f}; "
          f"slope {np.polyfit(sh, rt, 1)[0]:+.0f} Elo per 1.0 share")
    for p, s, rr, n in sorted(rows, key=lambda t: -t[2])[:4] + sorted(rows, key=lambda t: -t[2])[-2:]:
        print(f"   {short(p):24} share {s:.2f} rating {rr:.0f} (n {n})")
