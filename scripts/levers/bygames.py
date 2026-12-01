"""Every burst game from burst-260 on as one row per side the bursts rate: the policy (path), its race, the opponent
(a peer policy's path or the AI rung), its race, the outcome, the minutes, both sides' production. Shared by the
breakdowns (scripts/levers/race_ratings.py, ...)."""
import json, glob, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from ops import burst_policy, runs_rel

AI = {"": "insane AI", "-25%": "insane AI vs -25%", "-50%": "insane AI vs -50%"}


def games(first: int = 260) -> list[dict]:
    out = []
    for b in sorted(glob.glob("runs/burst-*/burst.json")):
        d = Path(b).parent
        try:
            if int(d.name.split("-")[1].rstrip("abc")) < first:
                continue
        except ValueError:
            continue
        bj = json.load(open(b))
        if not bj.get("current"):
            continue
        cur, evals = runs_rel(bj["current"]), [runs_rel(e) for e in (bj.get("evals") or [])]
        for f in ("episodes-remote.jsonl", "episodes.jsonl"):
            if not (d / f).exists():
                continue
            for l in open(d / f):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("outcome") is None:
                    continue
                key = r.get("eval_key") or "current"
                got = burst_policy(key, cur, evals)
                if got is None:
                    continue
                pol, kind = got
                hc = key.split(" @")[1] if " @" in key else ""
                base = {"burst": d.name, "min": r.get("game_time", 0) / 60, "row": r}
                if kind == "ai":
                    out.append({**base, "pol": runs_rel(pol), "race": r["race"], "opp": AI.get(hc, "insane AI " + hc),
                                "orace": r["opponent_race"], "out": r["outcome"], "prod": r.get("prod") or {},
                                "oprod": r.get("opp_prod") or {}, "gold": r.get("gold"), "ogold": r.get("opponent_gold")})
                else:  # (the current against an eval: the current's row)
                    out.append({**base, "pol": cur, "race": r["race"], "opp": runs_rel(pol), "orace": r["opponent_race"],
                                "out": r["outcome"], "prod": r.get("prod") or {}, "oprod": r.get("opp_prod") or {},
                                "gold": r.get("gold"), "ogold": r.get("opponent_gold"), "h2h": True})
    return out


def short(p: str) -> str:
    parts = p.split("/")
    if len(parts) > 2 and parts[0] == "runs":
        name = parts[-1].replace(".pt", "")
        if name.startswith("ema-"):
            name = "ema@" + f"{int(name[4:]) / 1e6:.0f}M"
        elif name.isdigit():
            name = f"@{int(name) / 1e6:.0f}M"
        return parts[1].replace("fgself-", "") + " " + name
    return p
