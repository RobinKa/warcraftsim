import json, glob, math, sys
import numpy as np
sys.path.insert(0, ".")
from warcraftsim.data.objects import unit_table
from warcraftsim.fullgame import techtree
T = unit_table()
WORKERS = {"hpea", "opeo", "uaco", "ewsp"}
HALLS = {c: i + 1 for r in techtree.TIERS.values() for i, c in enumerate(r)}
TOWERS = {"hgtw", "hctw", "hatw", "owtw", "otrb", "uzg1", "uzg2", "etrp"}
SCALE = 400 / math.log(10)
NAMES = ["workers", "army_value_k", "army_food", "heroes", "hero_levels", "hero_items", "tier", "halls", "towers",
         "research", "bank_k", "army_forward_k"]

def side_feats(s, own_start, enemy_start):
    w = av = af = tw = fw = 0.0; tier = 1; halls = 0
    for u in s["units"]:
        code, x, y, hp = u[0], u[1], u[2], u[3]
        info = T.get(code)
        if code in WORKERS: w += 1; continue
        if code in HALLS: tier = max(tier, HALLS[code]); halls += 1; continue
        if code in TOWERS: tw += 1; continue
        if u[5] == "s" or (info and info.is_building): continue
        if info is None: continue
        v = (info.gold + info.lumber) * hp / 1000.0
        av += v; af += info.food
        if math.dist((x, y), enemy_start) < math.dist((x, y), own_start): fw += v
    hs = s.get("heroes") or []
    return [w, av / 1000, af, len(hs), sum(h[5] for h in hs), sum(len(h[8] or []) for h in hs), tier, halls, tw,
            sum((s.get("research") or {}).values()), (s.get("gold", 0) + s.get("lumber", 0)) / 1000, fw / 1000]

def load(paths, kinds):
    X, y, M, RC, meta = [], [], [], [], []
    for f in paths:
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("winner") not in (0, 1): continue
            k = str(r.get("opponent", "human")).split(":")[0].split(" ")[0]
            if kinds and k not in kinds: continue
            st = r["starts"]
            a = side_feats(r["sides"][0], st[0], st[1]); b = side_feats(r["sides"][1], st[1], st[0])
            X.append([p - q for p, q in zip(a, b)]); y.append(1 - r["winner"])  # (side 0 won)
            M.append(r["minute"]); RC.append(r["races"]); meta.append((a, b, r.get("learner", 0), k))
    return np.array(X), np.array(y), np.array(M), RC, meta

RACES = ["human", "orc", "undead", "nightelf"]
def race_cols(RC):
    out = np.zeros((len(RC), 3))
    for i, (a, b) in enumerate(RC):
        for j, rr in enumerate(RACES[:3]):
            out[i, j] = (a == rr) - (b == rr)
    return out

def logit_fit(X, y, l2=1e-3, iters=50):
    Xb = np.hstack([X, np.ones((len(X), 1))]); w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w)); g = Xb.T @ (y - p) - l2 * w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g); w += step
        if np.abs(step).max() < 1e-8: break
    cov = np.linalg.inv(H)
    return w, np.sqrt(np.diag(cov))

def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def report(title, X, y, M, RC, lo=9, hi=15):
    keep = (M >= lo) & (M < hi)
    X, y, R = X[keep], y[keep], race_cols([RC[i] for i in np.where(keep)[0]])
    Z = np.hstack([X, R]); sd = Z.std(0) + 1e-9
    rng = np.random.default_rng(0); idx = rng.permutation(len(y)); folds = np.array_split(idx, 5); sc = np.zeros(len(y))
    for f in folds:
        tr = np.setdiff1d(idx, f); w, _ = logit_fit(Z[tr] / sd, y[tr]); sc[f] = np.hstack([Z[f] / sd, np.ones((len(f), 1))]) @ w
    w, se = logit_fit(Z / sd, y)
    print(f"\n{title}: n {len(y)} (minute {lo}-{hi}), cross-validated AUC {auc(sc, y):.3f}")
    print(f"  {'feature':16} {'sd of diff':>10} {'logit/sd':>9} {'±se':>6} {'Elo per unit':>12}")
    for i, n in enumerate(NAMES + ["race hu", "race or", "race un"]):
        print(f"  {n:16} {sd[i]:10.2f} {w[i]:9.3f} {se[i]:6.3f} {SCALE * w[i] / sd[i]:12.1f}")
    return w / sd[: len(w) - 1].tolist() + [0] if False else (w[:-1] / sd, sd)

if __name__ == "__main__":
    paths = sorted(glob.glob("runs/fgself-2[6-9]*/late-states.jsonl"))
    X, y, M, RC, meta = load(paths, {"self", "past", "exploiter", "fixed", "lexploiter"})
    report("agent vs agent", X, y, M, RC)
    X2, y2, M2, RC2, meta2 = load(paths, {"script"})
    report("learner vs the AI (both sides)", X2, y2, M2, RC2)
    np.save("runs/levers-agent.npy", np.hstack([X, y[:, None], M[:, None]]))
