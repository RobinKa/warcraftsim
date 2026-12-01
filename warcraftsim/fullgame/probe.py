"""The fortress probe (docs/proposals/loss-analysis-2026-11-28.md, "Recommended order" 1): does a fixed plan (a target
strategy, the policy's z) make our policy beat its own undead fortress? Head to head our human, orc and night elf scored
0.057 / 0.249 / 0.279 against our undead in all 13 bursts of that note (0.05 / 0.30 / 0.26 again in burst-276): ghouls
behind 4-8 nerubian towers at tier 2-3, and no race ever built siege (human 0 of 2,981 games, orc 0.8%, night elf 0.2%).
No training: an evaluation burst whose every game is a cell's, the plan's race against undead, both sides the burst's
policy (or --probe-vs's), half of each cell's games with the plan as the plan side's target and half without (its
control: the same matchup, no target on either side).

    python scripts/burst_prep.py burst-probe fgself-276 runs/fgself-276/averaged/ema-0000000026968815.pt \\
        --probe-plans human:human-siege,orc:orc-siege,nightelf:nightelf-glaives,human:human-knights
    python scripts/ops.py probe burst-probe

Plans (PLANS, plan()): each a race's heroes, army (its counts: the target's "n", the army mix) and the build order's
pace (each item's earliest start); target() makes the strategy the policy reads, in the training pool's form (strategy.py:
narrow, its heroes, main army and what they need, techtree.closure, each at the time schedule() finds: no item before
what it needs, an item's build time after its start). The three siege plans are this module's; any name of the
hand-written player's family (heuristic.STRATEGIES: "human-knights", "orc-raiders", "nightelf-huntresses",
"undead-fiends", ...) is a plan too, its build order's due times as the pace (from_heuristic). Those reach the policy
only this way: --z-src heuristic draws the pool's strategies of recorded heuristic games, and no pool holds any.

A cell (parse_cells): "RACE:PLAN[:OPPONENT]", the opponent an agent race (default undead: the probe's opponent policy,
no target) or "ai-RACE" (the run's evaluation AI, untaxed, in the real game). Rows (selfplay.play_one): "probe_cell",
"probe_plan" ("" in a control game), "probe_vs"; eval_key "probe <cell>" (no rated game: dashboard.ratings.players_of
reads none of them). summary() and table() are the read-out (scripts/ops.py probe).

Drill cells (parse_drills, --probe-drills; fullgame/drills.py, docs/proposals/robotics-literature-2026-12-01.md idea 1):
"RACE:STAGE", the question a reverse curriculum asks first: with the siege already on the field, does the policy break
the fortress? Every game starts from a fortress state (runs/fullgame/fortress-states.jsonl) at that drill stage, the
current policy's side the attacker (no target, z = 0), the undead the same checkpoint (or --probe-vs's); of a launch's two
games one with the stage's siege units placed ("probe_siege" 1) and one without (0: its control, the stage's towers as
the stage says), from the same state where it fits both games' start locations. Rows: "probe_drill" (the stage),
"probe_siege", and the drill's counts (drills.Tally: "drill_stage", the siege units placed and alive at the end, the
towers at the start and killed); a game no state fitted (a game from minute 0) has no "drill_stage" and is left out.
The bar (bar()): S1 with the siege above its control by 2 SE in at least one race, else no training."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from . import strategy as strat
from . import techtree

RACES = ("human", "orc", "undead", "nightelf")
DEFAULT_VS = "undead"
# the units that break a tower base from out of its reach (mortar teams, steam tanks, demolishers, glaive throwers, meat
# wagons: 1150 range against a nerubian tower's 700; the read-out's "siege")
SIEGE = {"human": ("hmtm", "hmtt", "hrtt"), "orc": ("ocat",), "nightelf": ("ebal",), "undead": ("umtw",)}
TOWERS = ("hgtw", "hctw", "hatw", "owtw", "uzg1", "uzg2", "etrp")  # (features.SUM_TOWERS: the towers that shoot)
WORKERS = {"human": "hpea", "orc": "opeo", "undead": "uaco", "nightelf": "ewsp"}


@dataclass(frozen=True)
class Plan:
    name: str
    race: str
    heroes: tuple[str, ...]  # in the order trained (the second needs the tier-2 hall: techtree's per place)
    army: tuple[tuple[str, int], ...]  # unit, how many (the target's "n": its army mix; each one main army, narrow's
    # FOOD_SHARE of the army's food or more)
    starts: tuple[tuple[str, float], ...] = ()  # (item, not started before this game second): the build order's pace
    opp: str = DEFAULT_VS  # (the race it is meant against: the strategy's "opp")
    workers: int = 15  # (the target's trained workers, "n": --z-workers' goal)


# Siege plans (none of the 14 heuristic plans and none of our policies build siege). Their pace: the fortress stands by
# minute ~7 (the undead's hall upgrade ordered at a median 5.2-7.3 min, its fourth nerubian tower at 6.3-7.2), so the
# siege units come at ~7-8 minutes, a little ahead of people's (mortar teams at a median 650 s, demolishers 388, glaive
# throwers 441 in the pool's replays), from a tier-2 hall at ~6 minutes as the heuristic tier-2 plans have it (due 240 s).
# Each with a second hero at the tier-2 hall (2+ heroes in 1-3% of our human, orc and night elf games head to head, 38%
# of our undead's) and a tier-1 front of the race's own (footmen, grunts and headhunters, archers: what it plays now).
PLANS: dict[str, Plan] = {p.name: p for p in (
    # keep, blacksmith, workshop: mortar teams (range 1150) behind footmen, riflemen from the blacksmith
    Plan("human-siege", "human", heroes=("Hamg", "Hmkg"), army=(("hfoo", 8), ("hrif", 4), ("hmtm", 8)),
         starts=(("hbar", 20.0), ("hbla", 150.0), ("hkee", 210.0), ("harm", 380.0))),
    # stronghold, war mill: demolishers (from the barracks) behind grunts and headhunters
    Plan("orc-siege", "orc", heroes=("Ofar", "Otch"), army=(("ogru", 6), ("ohun", 6), ("ocat", 5)),
         starts=(("obar", 20.0), ("ofor", 150.0), ("ostr", 220.0), ("ocat", 380.0))),
    # hunter's hall: glaive throwers (tier 1, from the ancient of war) behind archers and huntresses; the tree of ages
    # for the second hero
    Plan("nightelf-glaives", "nightelf", heroes=("Edem", "Ekee"), army=(("earc", 6), ("esen", 4), ("ebal", 6)),
         starts=(("eaom", 20.0), ("edob", 120.0), ("ebal", 300.0), ("etoa", 250.0)), workers=16),
    # (optional cell: undead against the night elf AI's air, which our ghouls can not hit; 0.016 won of the long games
    # with 4+ AI air units) crypt fiends and gargoyles, both hit air, a Lich's frost nova
    Plan("undead-antiair", "undead", heroes=("Udea", "Ulic"), army=(("ugho", 6), ("ucry", 8), ("ugar", 5)),
         starts=(("usep", 20.0), ("ugrv", 120.0), ("unp1", 200.0)), opp="nightelf", workers=12),
)}


def from_heuristic(name: str) -> Plan:
    """The hand-written player's plan `name` (heuristic.STRATEGIES) as a probe plan: its heroes, its army mix's weights
    as counts (x4), and its build order's, tiers' and research's due times as the starts."""
    from .heuristic import STRATEGIES
    pl = STRATEGIES[name]
    starts: dict[str, float] = {}
    for due, _, code, _ in pl.builds:
        starts[code] = min(starts.get(code, math.inf), due)
    for due, _, code in pl.tiers:
        starts[code] = min(starts.get(code, math.inf), due)
    return Plan(name, pl.race, heroes=tuple(pl.heroes), army=tuple((u, max(1, round(4 * w))) for u, w in pl.army),
                starts=tuple(sorted(starts.items())), opp=DEFAULT_VS)


def plan(name: str) -> Plan:
    """A probe plan by name: this module's (PLANS), else the hand-written player's (from_heuristic)."""
    if name in PLANS:
        return PLANS[name]
    from .heuristic import STRATEGIES
    if name in STRATEGIES:
        return from_heuristic(name)
    raise KeyError(f"no probe plan {name!r} (probe.PLANS: {', '.join(PLANS)}; or heuristic.STRATEGIES' names)")


def core(p: Plan) -> list[str]:
    """The plan's main army: strategy.narrow's rule (the unit types with FOOD_SHARE of its army's food, at most 3)."""
    from ..data.objects import unit_table
    units = unit_table()
    food = {c: k * max(units[c].food, 1) for c, k in p.army if c in units}
    total = sum(food.values())
    return [c for c, f in sorted(food.items(), key=lambda kv: (-kv[1], kv[0])) if f >= strat.FOOD_SHARE * total][:3]


def schedule(race: str, heroes: tuple[str, ...], units: list[str], starts: dict[str, float]) -> dict[str, float]:
    """Each item a player making `heroes` and `units` makes on the way (techtree.closure, the race's first hall left out:
    it has it) -> the game second it is done: its start (`starts`, else 0) or, later, when what it needs and a building
    that makes it are done (a hero after the hero before it too), plus its build time (strategy.build_seconds; a
    building also its worker's walk, strategy.BUILD_WALK; a hall's next tier none)."""
    tree = techtree.tree()
    build = strat.build_seconds()
    home = techtree.TIERS[race][0]
    items = techtree.closure(set(units) | set(heroes), race, tree) - {home}
    done: dict[str, float] = {home: 0.0}

    def when(c: str) -> float:
        if c in done:
            return done[c]
        place = heroes.index(c) if c in heroes else 0
        per = tree.needs.get(c, ())
        needs = [techtree.resolve(n, race) for n in (per[min(place, len(per) - 1)] if per else ())]
        makers = [m for m in tree.makers.get(c, ()) if m in items or m == home]
        ready = max([when(n) for n in needs] + ([min(when(m) for m in makers)] if makers else [])
                    + ([when(heroes[place - 1])] if place > 0 else []) + [starts.get(c, 0.0)])
        walk = not tree.makers.get(c)  # (a building a worker walks to; a unit, hero, research or tier has a maker)
        done[c] = round(ready + build.get(c, 0.0) + (strat.BUILD_WALK if walk else 0.0), 1)
        return done[c]
    for c in sorted(items):
        when(c)
    return {c: done[c] for c in items}


@lru_cache(None)
def _target(name: str) -> dict:
    p = plan(name)
    main = core(p)
    t = schedule(p.race, p.heroes, main, dict(p.starts))
    heroes = sorted((c for c in t if techtree.is_hero(c)), key=t.get)
    return {"race": p.race, "opp": p.opp, "src": "probe", "won": True, "t": t,
            "n": {WORKERS[p.race]: p.workers, **dict(p.army), **{h: 1 for h in p.heroes}}, "end": strat.HORIZON,
            "narrow": True, "sig": f"{'+'.join(heroes)}|{'+'.join(sorted(main))}", "probe": name}


def target(name: str) -> dict:
    """Plan `name`'s target strategy (the pool's form: race, opp, src "probe", t, n, end, narrow, sig; "probe" its
    name). A copy: play_one's target() keeps what it is given."""
    st = _target(name)
    return {**st, "t": dict(st["t"]), "n": dict(st["n"])}


def problems(st: dict, items: list[str] | None = None) -> list[str]:
    """What is wrong with target `st` (none: []): an item not its race's, past the horizon, before what it needs
    (techtree.missing, a hero by its place among the target's) or before a building that makes it; with `items` (the
    pool's item slots for its race, the policy's inputs) an item outside them, which the policy would never see."""
    race, t = st["race"], st["t"]
    tree = techtree.tree()
    home = techtree.TIERS[race][0]
    heroes = sorted((c for c in t if techtree.is_hero(c)), key=t.get)
    out = []
    for c, at in sorted(t.items(), key=lambda kv: kv[1]):
        if not strat.of_race(c, race):
            out.append(f"{c} is not {race}'s")
        if at > strat.HORIZON:
            out.append(f"{c} at {at:.0f} s past the horizon")
        before = techtree.counts_as({x for x, v in t.items() if v < at} | {home}, race)
        need = techtree.missing(c, race, before, heroes.index(c) if c in heroes else 0, tree)
        if need:
            out.append(f"{c} at {at:.0f} s before {', '.join(need)}")
        makers = tree.makers.get(c, ())
        if makers and not set(makers) & before:
            out.append(f"{c} at {at:.0f} s before a building that makes it ({', '.join(makers)})")
        if items is not None and c not in items:
            out.append(f"{c} not among the pool's {race} item slots: the policy would not see it")
    return out


# ------------------------------------------------------------------------------------------------- the burst's games

def parse_cells(spec: str) -> list[dict]:
    """--probe-plans "human:human-siege,orc:orc-siege,undead:undead-antiair:ai-nightelf" -> the cells: {"cell": its
    name as given, "race", "plan", "vs": the opponent's race, "ai": True when the opponent is the evaluation AI}."""
    out = []
    for part in (x.strip() for x in str(spec or "").split(",")):
        if not part:
            continue
        bits = part.split(":")
        if len(bits) not in (2, 3):
            raise ValueError(f"probe cell {part!r}: RACE:PLAN[:OPPONENT]")
        race, name = bits[0], bits[1]
        vs = bits[2] if len(bits) == 3 else DEFAULT_VS
        ai = vs.startswith("ai-")
        vs = vs[3:] if ai else vs
        if race not in RACES or vs not in RACES:
            raise ValueError(f"probe cell {part!r}: races are {', '.join(RACES)} (an AI opponent ai-RACE)")
        if plan(name).race != race:
            raise ValueError(f"probe cell {part!r}: {name} is {plan(name).race}'s plan")
        out.append({"cell": part, "race": race, "plan": name, "vs": vs, "ai": ai})
    return out


def parse_drills(spec: str) -> list[dict]:
    """--probe-drills "human:S0,orc:S1" -> the drill cells: {"cell", "race" (the attacker: drills.ATTACKERS), "stage"
    (drills.STAGES), "vs": undead, "ai": False, "drill": True}. The undead is always an agent (the built-in AI's script
    starts anew at minute 0: no late start against it)."""
    from . import drills
    out = []
    for part in (x.strip() for x in str(spec or "").split(",")):
        if not part:
            continue
        bits = part.split(":")
        if len(bits) != 2 or bits[0] not in drills.ATTACKERS or bits[1] not in drills.STAGES:
            raise ValueError(f"drill cell {part!r}: RACE:STAGE, RACE one of {', '.join(drills.ATTACKERS)}, STAGE one of "
                             f"{', '.join(drills.STAGES)}")
        out.append({"cell": part, "race": bits[0], "stage": bits[1], "vs": drills.DEFENDER, "ai": False, "drill": True})
    return out


def launch(cells: list[dict], rng, side: int, difficulty: str = "insane") -> dict:
    """A probe burst's launch (selfplay.game_loop): a cell drawn evenly, the races by the plan side `side` (the current
    policy's), the opponent an agent or the AI (`difficulty`, the run's evaluation AI, untaxed in the real game), and which
    of the launch's games has the plan (`flip`: game n has it when n + flip is even, so a launch's two games are one plan
    game and its control, in either order: evaluation launches play two, selfplay.EVAL_PER_LAUNCH)."""
    cell = rng.choice(cells)
    races = [cell["race"], cell["vs"]] if side == 0 else [cell["vs"], cell["race"]]
    return {"cell": cell, "races": races, "flip": int(rng.random() < 0.5),
            "ai": {"kind": "ai", "difficulty": difficulty, "real": True} if cell["ai"] else {"kind": "agents"}}


def opponent(cfg: dict) -> dict:
    """The probe's opponent policy in a game between agents: the burst's own (current, "self") or --probe-vs's."""
    path = cfg.get("probe_vs") or ""
    return {"name": f"probe-vs:{cfg.get('probe_vs_name') or path}", "kind": "past", "path": path} if path else \
        {"name": "probe-vs:self", "kind": "self"}


def game(launch_: dict, n: int, cfg: dict) -> dict:
    """The launch's game n: the probe's fields of play_one's `opp` (its row's eval_key "probe <cell>", "probe_cell",
    "probe_plan", "probe_vs"; the plan game's "probe_target", the plan side's target; a control game none)."""
    cell = launch_["cell"]
    with_plan = (n + launch_["flip"]) % 2 == 0
    vs = "ai" if cell["ai"] else (cfg.get("probe_vs_name") or cfg.get("probe_vs") or "self")
    if cell.get("drill"):  # (a drill cell: the game with the siege, or its control; "drill" is play_one's start, the
        # launch holds the state its two games share)
        return {"eval_tag": f"probe {cell['cell']}", "probe_cell": cell["cell"], "probe_plan": "",
                "probe_drill": cell["stage"], "probe_siege": int(with_plan), "probe_vs": vs,
                "drill": {"race": cell["race"], "stage": cell["stage"], "siege": with_plan, "launch": launch_}}
    return {"eval_tag": f"probe {cell['cell']}", "probe_cell": cell["cell"], "probe_plan": cell["plan"] if with_plan else "",
            "probe_vs": vs, **({"probe_target": target(cell["plan"])} if with_plan else {})}


# ---------------------------------------------------------------------------------------------------- the read-out

def _score(outcome: float) -> float:
    return 1.0 if outcome > 0 else 0.5 if outcome == 0 else 0.0


def tier(prod: dict, race: str) -> int:
    """The highest hall tier a side finished (its row's "prod"/"opp_prod" "built")."""
    built = (prod or {}).get("built") or {}
    tiers = techtree.TIERS.get(race, ())
    return max([i + 1 for i, h in enumerate(tiers) if built.get(h, 0) > 0] or [1])


def _mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if not n:
        return math.nan, math.nan
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / n / n)


def _block(rs: list[dict]) -> dict:
    """The games' numbers: n, score (ties half) and its SE, ties, minutes, the plan side's siege units, tier, heroes,
    the other side's towers, tier; the plan games' target items missed at the end (z_missed) and made of it."""
    sc = [_score(r.get("outcome", 0.0)) for r in rs]
    m, se = _mean_se(sc)

    def mean(f) -> float:
        return sum(f(r) for r in rs) / len(rs) if rs else math.nan
    siege = lambda r: sum(((r.get("prod") or {}).get("trained") or {}).get(c, 0) for c in SIEGE.get(r.get("race"), ()))
    towers = lambda r: sum(((r.get("opp_prod") or {}).get("built") or {}).get(c, 0) for c in TOWERS)
    made = [len(r["z_made"].keys() & r["z_t"].keys()) / max(len(r["z_t"]), 1) for r in rs if r.get("z_t")]
    return {"n": len(rs), "score": m, "se": se, "ties": sum(r.get("outcome", 0.0) == 0 for r in rs),
            "minutes": mean(lambda r: r.get("game_time", 0.0) / 60.0),
            "siege": mean(siege), "siege_games": mean(lambda r: siege(r) > 0),
            "tier": mean(lambda r: tier(r.get("prod"), r.get("race", ""))),
            "heroes": mean(lambda r: (r.get("prod") or {}).get("heroes", 0)),
            "towers": mean(towers), "opp_tier": mean(lambda r: tier(r.get("opp_prod"), r.get("opponent_race", ""))),
            "z_made": sum(made) / len(made) if made else math.nan,
            # (a drill's: the siege units placed, the attacker's at the start (the placed ones and the state's own; rows
            # before drill_siege_start: the placed) and of those alive at the end, the undead's towers at the start and
            # of them killed; drills.Tally)
            **({"siege_placed": mean(lambda r: r.get("drill_siege", 0)),
                "siege_start": mean(lambda r: r.get("drill_siege_start", r.get("drill_siege", 0))),
                "siege_alive": mean(lambda r: r.get("drill_siege_alive", 0)),
                "towers_start": mean(lambda r: r.get("drill_towers", 0)),
                "towers_killed": mean(lambda r: r.get("drill_towers_killed", 0))}
               if rs and any("drill_stage" in r for r in rs) else {})}


def summary(rows) -> list[dict]:
    """The probe's rows (those with "probe_cell") -> per cell, in order of first appearance: {"cell", "plan": its plan
    games' _block (a drill cell's: its games with the siege), "control": its control games', "diff" plan - control and
    "diff_se", "pooled": the control games of every cell of the same matchup (race, opponent; a drill's: and its stage)
    pooled, "drill": a drill cell's stage, "unset": its games no state fitted (left out)}."""
    by: dict[str, dict[str, list]] = {}
    matchup: dict[tuple, list] = defaultdict(list)
    unset: dict[str, int] = defaultdict(int)
    for r in rows:
        cell = r.get("probe_cell")
        if not cell:
            continue
        got = by.setdefault(cell, {"plan": [], "control": []})
        if r.get("probe_drill") and not r.get("drill_stage"):  # (no state fitted: a game from minute 0, not the drill's)
            unset[cell] += 1
            continue
        with_ = bool(r.get("probe_plan") or r.get("probe_siege"))
        got["plan" if with_ else "control"].append(r)
        if not with_:
            matchup[(r.get("race"), r.get("opponent_race"), r.get("probe_vs") == "ai", r.get("probe_drill") or "")].append(r)
    out = []
    for cell, got in by.items():
        p, c = _block(got["plan"]), _block(got["control"])
        some = (got["plan"] or got["control"] or [{}])[0]
        pooled = _block(matchup[(some.get("race"), some.get("opponent_race"), some.get("probe_vs") == "ai",
                                 some.get("probe_drill") or "")])
        out.append({"cell": cell, "plan": p, "control": c, "diff": p["score"] - c["score"],
                    "diff_se": math.sqrt(p["se"] ** 2 + c["se"] ** 2), "pooled": pooled,
                    "drill": some.get("probe_drill") or "", "unset": unset[cell]})
    return out


def bar(cells: list[dict], stage: str = "S1", sigmas: float = 2.0) -> list[str]:
    """The drill probe's verdict: the drill cells at `stage` whose score with the siege is above their control's by
    `sigmas` SE or more (none: siege does not break the fortress with this policy's control; no training)."""
    return [c["cell"] for c in cells if c.get("drill") == stage and c["diff_se"] > 0
            and not math.isnan(c["diff"]) and c["diff"] / c["diff_se"] >= sigmas]


def table(cells: list[dict]) -> str:
    """summary()'s cells as text: each cell's plan and control score +- 1.96 SE (n), the difference in SEs, and the
    sides' development (siege units and the share of games with any, tier, the opponent's towers, minutes)."""
    def sc(b: dict) -> str:
        return f"{b['score']:.3f}±{1.96 * b['se']:.3f}({b['n']})" if b["n"] else "-"

    def dev(b: dict) -> str:
        if not b["n"]:
            return ""
        return (f"siege {b['siege']:.1f} ({b['siege_games']:.0%}) tier {b['tier']:.2f} heroes {b['heroes']:.1f} | "
                f"opp towers {b['towers']:.1f} tier {b['opp_tier']:.2f} | {b['minutes']:.1f} min, ties {b['ties']}")
    def drill(b: dict) -> str:  # (a drill's: what was placed and what it did)
        if not (b["n"] and "siege_placed" in b):
            return ""
        return (f" | siege placed {b['siege_placed']:.1f} at start {b['siege_start']:.1f} alive {b['siege_alive']:.1f}"
                f" | towers {b['towers_start']:.1f} killed {b['towers_killed']:.1f}")
    lines = [f"{'cell':34} {'plan / siege':19} {'control':19} {'diff':>13}  {'pooled control':19}"]
    for c in cells:
        d, se = c["diff"], c["diff_se"]
        diff = "-" if math.isnan(d) else f"{d:+.3f} ({d / se:+.1f} SE)" if se > 0 else f"{d:+.3f}"
        lines.append(f"{c['cell']:34} {sc(c['plan']):19} {sc(c['control']):19} {diff:>13}  {sc(c['pooled']):19}"
                     + (f"  ({c['unset']} without a state, left out)" if c.get("unset") else ""))
        p = c["plan"]
        if p["n"]:
            lines.append(f"  {'siege:  ' if c.get('drill') else 'plan:   '} {dev(p)}"
                         + (drill(p) if c.get("drill") else f" | target made {p['z_made']:.0%}"))
        if c["control"]["n"]:
            lines.append(f"  control: {dev(c['control'])}{drill(c['control'])}")
    if any(c.get("drill") == "S1" for c in cells):
        got = bar(cells)
        lines.append("bar (S1 with the siege above its control by 2 SE in a race): "
                     + (f"PASSED by {', '.join(got)}" if got else "not passed (no training)"))
    return "\n".join(lines)
