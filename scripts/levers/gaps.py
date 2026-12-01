import json, glob, sys
import numpy as np
sys.path.insert(0, "scripts/levers")
from states import load, race_cols, logit_fit, auc, NAMES, SCALE, side_feats
paths = sorted(glob.glob("runs/fgself-2[6-9]*/late-states.jsonl"))
X, y, M, RC, meta = load(paths, {"self", "past", "exploiter", "fixed", "lexploiter"})
DEC = [n for n in NAMES if n not in ("army_value_k", "army_food", "army_forward_k")]
di = [NAMES.index(n) for n in DEC]
keep = (M >= 9) & (M < 15)
Z = np.hstack([X[keep][:, di], race_cols([RC[i] for i in np.where(keep)[0]])]); yy = y[keep]
sd = Z.std(0) + 1e-9
w, se = logit_fit(Z / sd, yy)
beta, bse = w[:len(DEC)] / sd[:len(DEC)], se[:len(DEC)] / sd[:len(DEC)]
sc = np.hstack([Z / sd, np.ones((len(yy), 1))]) @ w
print(f"decisions-only model, agent vs agent, n {len(yy)}, AUC (in sample) {auc(sc, yy):.3f}")
# our sides at minute 11-13 (both sides of agent games) vs people's at minute 12, by race
ours = {}; ppl = {}
for (a, b, learner, k), m, rc in zip(meta, M, RC):
    if 11 <= m < 13:
        ours.setdefault(rc[0], []).append(a); ours.setdefault(rc[1], []).append(b)
for l in open("runs/fullgame/late-states-human-129-z.jsonl"):
    r = json.loads(l)
    if round(r["minute"]) != 12: continue
    st = r["starts"]
    for i in (0, 1):
        ppl.setdefault(r["races"][i], []).append(side_feats(r["sides"][i], st[i], st[1 - i]))
allo = np.array([v for vs in ours.values() for v in vs]); allp = np.array([v for vs in ppl.values() for v in vs])
print(f"\nminute 12: ours n {len(allo)}, people n {len(allp)}")
print(f"  {'feature':14} {'ours':>7} {'people':>7} {'gap':>7} {'Elo/unit':>9} {'±se':>6} {'gap x Elo':>10}")
for j, n in enumerate(DEC):
    i = NAMES.index(n); o, p = allo[:, i].mean(), allp[:, i].mean()
    print(f"  {n:14} {o:7.2f} {p:7.2f} {p - o:7.2f} {SCALE * beta[j]:9.1f} {SCALE * bse[j]:6.1f} {SCALE * beta[j] * (p - o):10.1f}")
for n in ("army_value_k", "army_food"):
    i = NAMES.index(n); print(f"  {n:14} {allo[:, i].mean():7.2f} {allp[:, i].mean():7.2f}")
print("\nby race (ours / people): workers, hero_levels, tier, halls, research, heroes")
for rc in ("human", "orc", "undead", "nightelf"):
    o, p = np.array(ours.get(rc, [[0] * len(NAMES)])), np.array(ppl.get(rc, [[0] * len(NAMES)]))
    print(f"  {rc:9}", " ".join(f"{o[:, NAMES.index(n)].mean():5.1f}/{p[:, NAMES.index(n)].mean():5.1f}" for n in ("workers", "hero_levels", "tier", "halls", "research", "heroes")), f"(n {len(o)}/{len(p)})")
