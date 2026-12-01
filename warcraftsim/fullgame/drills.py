"""Fortress drills with a reverse curriculum (docs/proposals/robotics-literature-2026-12-01.md, idea 1; Florensa et al.'s
reverse curriculum, legged_gym's terrain levels, parkour's soft obstacles). Head to head our human, orc and night elf
scored 0.057 / 0.249 / 0.279 against our undead (loss analysis 2026-11-28): ghouls behind 4-8 nerubian towers, and no
race ever builds siege (human 0 of 2,981 games, orc 0.8%, night elf 0.2%), so every attack on the fortress collides
with its towers and the gradient says "don't attack", never "attack with siege". A drill starts at the fortress with the
means already there and moves the start back along the tech chain as the attacker wins.

Source states (scripts/fortress_states.py -> runs/fullgame/fortress-states.jsonl): captured late states (late.py,
--late-capture) of minutes 10-16 where one side is undead with FORTRESS_TOWERS+ nerubian towers within FORTRESS_REACH of
its main hall and the other side human, orc or night elf; each line the captured state with "fortress" (the undead's
side, its towers, the source file).

Stages (stage_state: edits of the state in late.py's form, set up by late.commands as any late start):
    S0 (soft)  4-6 siege units (SIEGE_UNIT) beside the attacker's army; the undead's towers at SOFT_HP per mille
    S1         as S0, the towers as captured
    S2         the siege building and its tier done (techtree.closure of the siege unit: human a keep, a blacksmith and a
               workshop; orc a stronghold, a war mill and a barracks; night elf, tier 1, an ancient of war and a
               hunter's hall), each one the side lacks, +600 gold +300 lumber (the map's costs), no siege units
    S3         the tier-2 hall only, resources as captured (night elf's too, though its siege needs none)
    S4         the captured state unchanged (the loss analysis' item 4)

Promotion (Ladder, legged_gym's), per attacker race: over the last WINDOW drill games of its race at its current stage,
a score (ties half) above PROMOTE moves the race to the next, harder stage, below DEMOTE back to the easier one; the
window of the stage it moves to starts empty.

Training (selfplay --drills fortress --drill-share S, game_loop): that share of the training launches are drills: an
attacker race drawn evenly, the learner's side that race, the other undead, the opponent the league's draw over itself
and its past snapshots (the undead learns to hold against siege too), untaxed; no labels of their own, no reward
change, no target (z = 0): a late start's game (the run's shaping and lessons as in any late start). The stage is the
league spec's ("drills": {race: stage}, the learner's Ladder). Rows: "scenario" "drill", "drill_stage", Tally's counts.

The probe (probe.py's drill cells, scripts/burst_prep.py --probe-drills, scripts/ops.py probe): evaluation games from
the same states, a launch's two games one with the siege and one without (the control: the stage's towers, no siege
units), both sides the same checkpoint, never rated."""

from __future__ import annotations

import copy
import math
from collections import deque
from pathlib import Path

from . import late, techtree

STAGES = ("S0", "S1", "S2", "S3", "S4")
ATTACKERS = ("human", "orc", "nightelf")
DEFENDER = "undead"
# the units that break a tower base from out of its reach (1150 range against a nerubian tower's 700): the probe's plans'
SIEGE_UNIT = {"human": "hmtm", "orc": "ocat", "nightelf": "ebal"}
TOWERS = ("uzg1", "uzg2")  # (the undead's towers that shoot: spirit, nerubian; S0's soft ones)
NERUBIAN = "uzg2"
UNDEAD_HALLS = tuple(techtree.TIERS["undead"])
WORKERS = ("hpea", "opeo", "ewsp", "uaco", "hmil")
MINUTES = (10.0, 16.0)  # (the source states' game minutes: the fortress stands by minute ~7, its 4th tower at 6.3-7.2)
FORTRESS_TOWERS = 4  # (the attacker scores 0.02 / 0.21 / 0.27 against 4+, 0.64 / 0.89 / 0.49 against 3 or fewer)
FORTRESS_REACH = 1500.0  # (a tower this near the undead's main hall: its base's)
SIEGE_COUNT = (4, 6)  # (S0, S1: the siege units placed, drawn in this range)
SOFT_HP = 500  # (S0: the towers' hit points per mille at most, parkour's soft obstacles)
S2_GOLD, S2_LUMBER = 600, 300  # (S2: on top of the captured resources, the real game's costs; scaled to the map's)
ARMY_NEAR = 600.0  # (an army unit this near another: one group; the siege goes beside the largest)
FRONT = 400.0  # (no army: the siege this far from the main hall toward the enemy's start)
WINDOW, PROMOTE, DEMOTE = 30, 0.55, 0.2  # (Ladder: legged_gym's move up and down, per race and stage)
DEFAULT_STATES = "runs/fullgame/fortress-states.jsonl"


def _main_hall(state: dict, side: int, halls=None) -> list | None:
    """The side's main hall (the hall of its race's tiers, or any of late.HALLS, nearest its start), or None."""
    halls = halls or late.HALLS
    sx, sy = state["starts"][side]
    got = [u for u in state["sides"][side]["units"] if u[0] in halls]
    return min(got, key=lambda u: math.hypot(u[1] - sx, u[2] - sy)) if got else None


def fortress(state: dict, side: int, reach: float = FORTRESS_REACH) -> int | None:
    """The nerubian towers of an undead `side` within `reach` of its main hall (None: not undead, or no hall)."""
    if state["races"][side] != DEFENDER:
        return None
    hall = _main_hall(state, side, UNDEAD_HALLS)
    if hall is None:
        return None
    return sum(1 for u in state["sides"][side]["units"]
               if u[0] == NERUBIAN and math.hypot(u[1] - hall[1], u[2] - hall[2]) <= reach)


def select(state: dict, minutes=MINUTES, least: int = FORTRESS_TOWERS, reach: float = FORTRESS_REACH) -> dict | None:
    """A source state's fortress, or None: {"undead": its side, "attacker": the other side's race, "towers": its
    nerubian towers near its hall, "spirit": its spirit towers there, "siege": the attacker's own siege units (12-26%
    of the self-play states hold some, from target games: a probe's control is then not siege-free)} for a state of
    game minute `minutes` (inclusive) whose undead side has `least` or more and whose other side is an attacker race."""
    try:
        m = float(state.get("minute", 0.0))
        races = state["races"]
    except (TypeError, ValueError, KeyError):
        return None
    if not minutes[0] <= m <= minutes[1]:
        return None
    for u in (0, 1):
        if races[u] != DEFENDER or races[1 - u] not in ATTACKERS:
            continue
        n = fortress(state, u, reach)
        if n is not None and n >= least:
            hall = _main_hall(state, u, UNDEAD_HALLS)
            spirit = sum(1 for x in state["sides"][u]["units"]
                         if x[0] == "uzg1" and math.hypot(x[1] - hall[1], x[2] - hall[2]) <= reach)
            siege = sum(1 for x in state["sides"][1 - u]["units"] if x[0] == SIEGE_UNIT[races[1 - u]])
            return {"undead": u, "attacker": races[1 - u], "towers": n, "spirit": spirit, "siege": siege}
    return None


def army_spot(state: dict, side: int) -> tuple[float, float]:
    """Where the siege goes: the middle of the side's largest army group (units, not workers, buildings or heroes; one
    group: each within ARMY_NEAR of another's), else its first living hero, else FRONT from its main hall toward the
    enemy's start."""
    army = [u for u in state["sides"][side]["units"] if u[5] not in ("s", "g", "l") and u[0] not in WORKERS]
    if army:
        best = max(army, key=lambda u: sum(1 for v in army if math.hypot(u[1] - v[1], u[2] - v[2]) <= ARMY_NEAR))
        near = [v for v in army if math.hypot(best[1] - v[1], best[2] - v[2]) <= ARMY_NEAR]
        return sum(v[1] for v in near) / len(near), sum(v[2] for v in near) / len(near)
    alive = [h for h in state["sides"][side].get("heroes", ()) if not h[9]]
    if alive:
        return float(alive[0][1]), float(alive[0][2])
    hall = _main_hall(state, side)
    hx, hy = (hall[1], hall[2]) if hall else state["starts"][side]
    ex, ey = state["starts"][1 - side]
    d = math.hypot(ex - hx, ey - hy) or 1.0
    return hx + FRONT * (ex - hx) / d, hy + FRONT * (ey - hy) / d


def _ring(x: float, y: float, k: int) -> tuple[int, int]:
    """The k-th spot around (x, y) (scenarios._ring's spiral): units side by side, not on one another."""
    a, r = k * 2.39996, 60.0 * math.sqrt(k)
    return late._r(x + r * math.cos(a)), late._r(y + r * math.sin(a))


def siege_buildings(race: str, have: set[str]) -> list[str]:
    """The buildings (and the hall's tier) the race's siege unit needs that a side with `have` (its unit and building
    types) lacks, in the order they need each other (S2): techtree.closure of the unit, less its units, its first hall
    and what counts as held (a hall is each lower tier too)."""
    t = techtree.tree()
    unit = SIEGE_UNIT[race]
    held = techtree.counts_as(have, race)
    need = techtree.closure({unit}, race, t) - {unit, techtree.TIERS[race][0]} - held
    tiers = techtree.TIERS[race]
    return sorted(need, key=lambda c: (c not in tiers, len(techtree.closure({c}, race, t)), c))


def _hall_spot_default(state: dict, side: int, code: str, taken: list) -> tuple[int, int]:
    """A building's place without the map's terrain (stage_state's fallback): the first spot on rings around a point
    behind the main hall from its mine whose centre is 400+ from every building of either side, 550+ from a mine."""
    hall = _main_hall(state, side)
    hx, hy = (hall[1], hall[2]) if hall else state["starts"][side]
    mines = [m[1:3] for m in state.get("mines", ())]
    mx, my = min(mines, key=lambda m: math.hypot(m[0] - hx, m[1] - hy)) if mines else (hx, hy - 1.0)
    d = math.hypot(hx - mx, hy - my) or 1.0
    cx, cy = hx + 450.0 * (hx - mx) / d, hy + 450.0 * (hy - my) / d
    built = [u[1:3] for s in state["sides"] for u in s["units"] if u[5] == "s"] + taken
    for r in range(0, 1400, 64):
        for k in range(max(1, int(2 * math.pi * r / 128))):
            a = 2 * math.pi * k / max(1, int(2 * math.pi * r / 128))
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            if all(math.hypot(x - bx, y - by) >= 400 for bx, by in built) and \
                    all(math.hypot(x - px, y - py) >= 550 for px, py in mines):
                return late._r(x), late._r(y)
    return late._r(cx), late._r(cy)


def stage_state(state: dict, attacker: int, stage: str, rng, siege: bool = True, spot=None) -> dict:
    """`state` (late.fit's: its sides are the game's) as drill `stage` for the `attacker` side (the module's table): a
    copy, with "drill" = {"stage", "attacker", "siege": the siege units placed}. `siege` False: S0's and S1's control
    (the stage's towers, no siege units). `spot(code, state)` -> (x, y): a building's place (S2; play_one's from the
    map's buildable cells, drills.placer_spot), else a spot clear of the state's buildings."""
    if stage not in STAGES:
        raise ValueError(f"drill stage {stage!r}: one of {', '.join(STAGES)}")
    out = copy.deepcopy(state)
    a, d = attacker, 1 - attacker
    race = out["races"][a]
    if race not in ATTACKERS or out["races"][d] != DEFENDER:
        raise ValueError(f"a drill's attacker is one of {', '.join(ATTACKERS)} against {DEFENDER}: {out['races']}")
    k = STAGES.index(stage)
    side = out["sides"][a]
    placed = 0
    if k <= 1 and siege:  # (S0, S1: the siege beside its army)
        x, y = army_spot(out, a)
        placed = rng.randint(*SIEGE_COUNT)
        for i in range(placed):
            side["units"].append([SIEGE_UNIT[race], *_ring(x, y, i + 1), 1000, 1000, ""])
    if k == 0:  # (S0: the towers soft)
        for u in out["sides"][d]["units"]:
            if u[0] in TOWERS:
                u[3] = min(int(u[3]), SOFT_HP)
    tiers = techtree.TIERS[race]
    need = siege_buildings(race, {u[0] for u in side["units"]}) if k == 2 else []
    if k == 3 or any(c in tiers for c in need):  # (S3, and S2 where the siege needs it: human's keep, orc's stronghold;
        hall = _main_hall(out, a, tiers)          # night elf's glaive throwers are tier 1) the main hall at tier 2, as
        if hall is not None and tiers.index(hall[0]) < 1:  # its hit points were
            hall[0] = tiers[1]
    if k == 2:  # (S2: the rest of the siege unit's chain, and money for the units)
        from ..data.duelmap import map_rules
        taken: list = []
        for code in need:
            if code in tiers:
                continue  # (its tier: the hall above)
            xy = spot(code, out) if spot is not None else None
            xy = xy or _hall_spot_default(out, a, code, taken)
            taken.append(xy)
            side["units"].append([code, late._r(xy[0]), late._r(xy[1]), 1000, 1000, "s"])
        cost = map_rules(out["map"]).cost
        side["gold"] = int(side["gold"]) + late._r(S2_GOLD * cost)
        side["lumber"] = int(side["lumber"]) + late._r(S2_LUMBER * cost)
    out["drill"] = {"stage": stage, "attacker": a, "siege": placed}
    return out


def placer_spot(map_name: str, trees: dict, state: dict, side: int):
    """S2's building places from the map's buildable cells less the trees, mines and buildings (heuristic.Placer, as the
    hand-written player builds), behind the side's main hall from its mine and outside the miners' lane; None where the
    map's terrain is not readable (stage_state's fallback then)."""
    try:
        from .heuristic import Placer
        mines = [tuple(m[1:3]) for m in state.get("mines", ())]
        placer = Placer(map_name, trees, mines)
    except Exception:  # noqa: BLE001 (no map file here: the fallback's spots)
        return None
    hall = _main_hall(state, side)
    hx, hy = (hall[1], hall[2]) if hall else state["starts"][side]
    mx, my = min(mines, key=lambda m: math.hypot(m[0] - hx, m[1] - hy)) if mines else (hx, hy - 1.0)
    d = math.hypot(hx - mx, hy - my) or 1.0
    near = (hx + 450.0 * (hx - mx) / d, hy + 450.0 * (hy - my) / d)
    lane = [(hx + f * (mx - hx), hy + f * (my - hy), 300.0) for f in (0.25, 0.5, 0.75)] + [(mx, my, 420.0)]

    def spot(code: str, st: dict):
        structs = [(u[1], u[2], u[0]) for s in st["sides"] for u in s["units"] if u[5] == "s"]
        return placer.find(code, near, structs, 0.0, lane)  # (marked taken: the next one goes elsewhere)
    return spot


def setup(cfg: dict, drill: dict, obs, rows, races: list[str], attacker: int, trees: dict, rng):
    """A drill game's start (play_one): (the staged state, its first step's commands) or None (no state fits the game's
    map, races and start locations, or its commands would not fit in a step). A probe launch's games share the state
    when it fits the second one's start locations too (drill["launch"]["state"]: the plan game and its control from one
    position)."""
    if races[attacker] not in ATTACKERS or races[1 - attacker] != DEFENDER:
        return None
    starts = [(obs.players[s].start_x, obs.players[s].start_y) for s in (0, 1)]
    holder = drill.get("launch")
    st = late.fit(holder["state"], cfg["map"], races, starts) if holder is not None and holder.get("state") else None
    if st is None:
        st = late.states([cfg.get("drill_states") or DEFAULT_STATES]).pick(cfg["map"], races, starts, rng)
    if st is None:
        return None
    if holder is not None:
        holder["state"] = st
    spot = placer_spot(cfg["map"], trees, st, attacker) if drill["stage"] == "S2" else None
    staged = stage_state(st, attacker, drill["stage"], rng, siege=drill.get("siege", True), spot=spot)
    cmds = late.commands(staged, rows)
    return (staged, cmds) if cmds is not None else None


def state_id(state: dict) -> str:
    """A source state's name in the rows (its run and capture time: the probe's pairs)."""
    return f"{state.get('run', '?')}/{state.get('time', '?')}@{state.get('minute', 0)}"


class Tally:
    """A drill game's counts for its row: the siege units placed (drill_siege), the attacker's siege units at the start
    (after the setup, step 2: the placed ones and the captured state's own, which 12-26% of the states hold;
    drill_siege_start) and of those alive at the end (drill_siege_alive), the attacker's siege units made in the game,
    the undead's towers at the start and of those killed by the end. (Bug finder 17: drill_siege_alive had read as the
    placed ones alive; it counts the state's own too: fgself-288's S2 and S4 drills, none placed, 0.10-0.24 a drill, and
    a probe's control games alike.)"""

    def __init__(self, staged: dict, races: list[str]):
        from ..protocol import fourcc
        info = staged["drill"]
        self.stage, self.attacker, self.placed = info["stage"], info["attacker"], info["siege"]
        self.siege = SIEGE_UNIT[races[self.attacker]]
        self.codes = {"siege": fourcc(self.siege), "towers": [fourcc(c) for c in TOWERS]}
        self.towers: set[int] = set()
        self.units: set[int] = set()
        self.state = state_id(staged)
        self.minute = staged.get("minute", 0.0)

    def _alive(self, rows, owner: int, codes) -> set[int]:
        import numpy as np

        from . import features as fx
        from ..protocol import UnitFlags
        if rows is None or not len(rows):
            return set()
        keep = ((rows[:, fx.C_OWNER] == owner) & ((rows[:, fx.C_FLAGS] & int(UnitFlags.DEAD)) == 0)
                & np.isin(rows[:, fx.C_TYPE], list(codes)))
        return {int(i) for i in rows[keep, fx.C_ID]}

    def begin(self, rows) -> None:
        """At step 2 (the setup done): the undead's towers and the attacker's siege units (placed, the state's own)."""
        self.towers = self._alive(rows, 1 - self.attacker, self.codes["towers"])
        self.units = self._alive(rows, self.attacker, [self.codes["siege"]])

    def row(self, rows, trained: dict | None) -> dict:
        """The row's fields at the game's end (rows: its last units; trained: the attacker's Production.trained)."""
        towers_left = self._alive(rows, 1 - self.attacker, self.codes["towers"])
        units_left = self._alive(rows, self.attacker, [self.codes["siege"]])
        return {"drill_stage": self.stage, "drill_siege": self.placed, "drill_siege_start": len(self.units),
                "drill_siege_alive": len(self.units & units_left),
                "drill_siege_made": int((trained or {}).get(self.siege, 0)), "drill_towers": len(self.towers),
                "drill_towers_killed": len(self.towers - towers_left), "drill_state": self.state,
                "late_minute": self.minute}


# ------------------------------------------------------------------------------------------------- training's draws

_SEEN: dict[str, bool] = {}


def available(path: str) -> bool:
    """Whether the drill states' file is here (once per process: a remote machine without it plays no drill, rather
    than games from minute 0 with the drill's races; scripts/box_games.sh copies it)."""
    if path not in _SEEN:
        _SEEN[path] = Path(path).exists()
        if not _SEEN[path]:
            print(f"drills: no {path} here: no drill launches", flush=True)
    return _SEEN[path]


def launch(cfg: dict, rng) -> str | None:
    """A training launch's drill (game_loop, --drills fortress --drill-share S): the attacker race (ATTACKERS, drawn
    evenly) for S of the launches, else None (no draw at a share of 0: the run's draws as before)."""
    share = float(cfg.get("drill_share", 0.0) or 0.0)
    if cfg.get("drills") != "fortress" or share <= 0:
        return None
    if rng.random() >= share or not available(cfg.get("drill_states") or DEFAULT_STATES):
        return None
    return rng.choice(ATTACKERS)


def stage_of(spec: dict, race: str) -> str:
    """The race's drill stage in the league's spec ("drills": the learner's Ladder), S0 before any."""
    got = (spec.get("drills") or {}).get(race)
    return got if got in STAGES else STAGES[0]


def score(outcome: float) -> float:
    return 1.0 if outcome > 0 else 0.5 if outcome == 0 else 0.0


class Ladder:
    """The learner's drill stages (legged_gym's terrain levels), one per attacker race: over the last `window` drill games
    of a race at its current stage, a score above `up` moves it to the next stage, below `down` back (a game begun at
    another stage counts for none: it was another start). The window of the stage moved to starts empty."""

    def __init__(self, races=ATTACKERS, window: int = WINDOW, up: float = PROMOTE, down: float = DEMOTE):
        self.window, self.up, self.down = window, up, down
        self.stage = {r: 0 for r in races}
        self.recent: dict[str, deque] = {r: deque(maxlen=window) for r in races}
        self.moves: list[dict] = []

    def record(self, race: str, stage: str, outcome: float, games: int = 0) -> str | None:
        """A drill game of `race` at `stage` ended (`outcome` for the attacker): "up" / "down" when the race moved."""
        if race not in self.stage or stage not in STAGES or STAGES.index(stage) != self.stage[race]:
            return None
        w = self.recent[race]
        w.append(score(outcome))
        if len(w) < self.window:
            return None
        mean = sum(w) / len(w)
        k = self.stage[race]
        move = "up" if mean > self.up and k < len(STAGES) - 1 else "down" if mean < self.down and k > 0 else None
        if move:
            self.stage[race] = k + (1 if move == "up" else -1)
            w.clear()
            self.moves.append({"race": race, "from": STAGES[k], "to": STAGES[self.stage[race]], "score": round(mean, 3),
                               "games": games})
        return move

    def spec(self) -> dict:
        return {r: STAGES[k] for r, k in self.stage.items()}

    def summary(self) -> dict:
        return {"stage": self.spec(), "recent": {r: list(w) for r, w in self.recent.items()}, "moves": self.moves[-50:]}

    def restore(self, summary: dict | None) -> None:
        """From a league.json's "drills" (a resumed run, a fork: its parent's stages)."""
        for r, s in ((summary or {}).get("stage") or {}).items():
            if r in self.stage and s in STAGES:
                self.stage[r] = STAGES.index(s)
        for r, w in ((summary or {}).get("recent") or {}).items():
            if r in self.recent:
                self.recent[r].clear()
                self.recent[r].extend(float(x) for x in w)
        self.moves = list((summary or {}).get("moves") or [])


def count(path: str | Path, map_name: str | None = None) -> dict[str, int]:
    """The states of a fortress file per attacker race (of `map_name` only, if given): burst_prep's and the run's check."""
    import json
    out = {r: 0 for r in ATTACKERS}
    try:
        fh = open(path, "rb")
    except OSError:
        return out
    with fh:
        for line in fh:
            try:
                st = json.loads(line)
                if map_name and st.get("map") != map_name:
                    continue
                race = (st.get("fortress") or {}).get("attacker") or next(r for r in st["races"] if r != DEFENDER)
            except (ValueError, KeyError, TypeError, StopIteration):
                continue
            if race in out:
                out[race] += 1
    return out
