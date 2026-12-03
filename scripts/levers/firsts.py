"""Mining early decisions for rules (rating-levers 2026-12-01; plateau note 2026-12-03): from a run's episode rows
(`prod.first`: each type's first completion in game seconds; `prod.order`: the first 16 completions in order, both
sides via prod / opp_prod since 7a76f1f), each early decision's choice or timing against the outcome, as residuals from
the cell's mean (own race x opponent race x opponent kind), the way the first hero's residuals were read. Starts from
the game's beginning only (no late or two-base starts), no evaluation games. Mirror self-play games give both sides (the
same network: a choice that differs between them is close to randomized); other agent games and AI games the learner's.

    .venv/bin/python scripts/levers/firsts.py fgself-296 [fgself-297 ...]

Timings are endogenous (an early fight delays the tech): a strong residual is a candidate to probe as a rule, not a
verdict."""
import json
import math
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from warcraftsim.data.objects import unit_table  # noqa: E402

T = unit_table()
WORKERS = {"hpea", "opeo", "uaco", "ewsp"}
HALLS = {"htow", "hkee", "hcas", "ogre", "ostr", "ofrt", "unpl", "unp1", "unp2", "etol", "etoa", "etoe"}
TIER2 = {"hkee", "ostr", "unp1", "etoa"}
SHOPS = {"hvlt", "ovln", "utom", "eden"}
FARMS = {"hhou", "otrb", "uzig", "emow"}
SCALE = 400 / math.log(10)


def is_hero(c: str) -> bool:
    return len(c) == 4 and c[0].isupper() and c[0] != "R"


def is_building(c: str) -> bool:
    u = T.get(c)
    return bool(u and u.is_building)


def features(p: dict) -> dict:
    """One side's early decisions from its prod (first, order)."""
    first, order = p.get("first") or {}, p.get("order") or []
    heroes = sorted((t, c) for c, t in first.items() if is_hero(c))
    builds = [c for c, _ in order if is_building(c) and c not in HALLS and c not in FARMS]
    army = [(c, t) for c, t in order if not is_building(c) and not is_hero(c) and c not in WORKERS and c[0] != "R"]
    research = [t for c, t in first.items() if c[0] == "R"]
    t2 = [t for c, t in first.items() if c in TIER2]
    shop = [t for c, t in first.items() if c in SHOPS]

    def tbin(t, edges=(180, 300, 420, 600)):
        if t is None:
            return "never"
        for e in edges:
            if t < e:
                return f"<{e // 60}m"
        return f">={edges[-1] // 60}m"
    return {
        "first building": builds[0] if builds else "none",
        "second building": builds[1] if len(builds) > 1 else "none",
        "first army unit": army[0][0] if army else "none",
        "first army unit at": tbin(army[0][1] if army else None, (90, 150, 210, 300)),
        "first hero at": tbin(heroes[0][0] if heroes else None, (90, 120, 150, 210)),
        "second hero at": tbin(heroes[1][0] if len(heroes) > 1 else None, (300, 480, 720)),
        "tier 2 at": tbin(min(t2) if t2 else None, (300, 420, 600, 900)),
        "first research at": tbin(min(research) if research else None, (240, 360, 540, 900)),
        "shop at": tbin(min(shop) if shop else None, (180, 300, 480, 900)),
    }


def load(runs: list[str]) -> list[dict]:
    out = []
    for run in runs:
        for f in ("episodes.jsonl", "episodes-remote.jsonl"):
            try:
                fh = open(f"runs/{run}/{f}")
            except FileNotFoundError:
                continue
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("eval") or r.get("scenario") not in (None, "natural") or r.get("outcome") is None:
                    continue
                if not (r.get("prod") or {}).get("first"):
                    continue
                kind = str(r.get("opponent")).split(":")[0].split(" ")[0]
                kind = "ai" if kind == "script" else "self" if kind == "self" else "agent"
                s = 1.0 if r["outcome"] > 0 else 0.0 if r["outcome"] < 0 else 0.5
                out.append({"race": r["race"], "orace": r["opponent_race"], "kind": kind, "s": s,
                            "f": features(r["prod"])})
                if kind == "self" and (r.get("opp_prod") or {}).get("first"):  # (the mirror's other side: same network)
                    out.append({"race": r["opponent_race"], "orace": r["race"], "kind": kind, "s": 1.0 - s,
                                "f": features(r["opp_prod"])})
    return out


def table(rows: list[dict], name: str, kind_filter, min_n: int = 40) -> list[tuple]:
    cell = defaultdict(list)
    for r in rows:
        if kind_filter(r["kind"]):
            cell[(r["race"], r["orace"], r["kind"])].append(r)
    mean = {k: sum(r["s"] for r in v) / len(v) for k, v in cell.items()}
    by = defaultdict(list)
    for k, v in cell.items():
        for r in v:
            by[(r["race"], r["f"][name])].append((r["s"] - mean[k], mean[k]))
    out = []
    for (race, val), xs in by.items():
        if len(xs) < min_n:
            continue
        n = len(xs)
        res = sum(x for x, _ in xs) / n
        var = sum((x - res) ** 2 for x, _ in xs) / max(n - 1, 1)
        pq = sum(m * (1 - m) for _, m in xs) / n
        elo = SCALE * res / max(pq, 0.05)
        out.append((race, val, n, res, math.sqrt(var / n), elo, SCALE * math.sqrt(var / n) / max(pq, 0.05)))
    return out


if __name__ == "__main__":
    runs = sys.argv[1:] or ["fgself-296"]
    rows = load(runs)
    print(f"{len(rows)} sides from {runs} (game starts only, no evaluation games); "
          + ", ".join(f"{k} {sum(1 for r in rows if r['kind'] == k)}" for k in ("ai", "self", "agent")))
    names = list(rows[0]["f"]) if rows else []
    for label, flt in (("against agents (self-play both sides, past/exploiter/fixed the learner's)", lambda k: k != "ai"),
                       ("against the AI", lambda k: k == "ai")):
        print(f"\n=== {label}: residual win rate by choice, within own race x opponent race x kind; Elo-equivalent ±se")
        strong = []
        for name in names:
            for race, val, n, res, se, elo, ese in table(rows, name, flt):
                strong.append((abs(elo) / max(ese, 1e-9), name, race, val, n, res, se, elo, ese))
        for z, name, race, val, n, res, se, elo, ese in sorted(strong, reverse=True)[:25]:
            print(f"  {name:18} {race:9} {str(val):8} n {n:4}  {res:+.3f} ±{se:.3f}  Elo {elo:+6.0f} ±{ese:4.0f}  ({z:.1f} se)")
