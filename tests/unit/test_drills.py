"""Fortress drills (fullgame/drills.py; docs/proposals/robotics-literature-2026-12-01.md, idea 1): the source states'
selection and scripts/fortress_states.py, the stages' edits of a state and their first step's commands (the tech tree's
needs met), a drill game's setup and counts, the probe's drill cells (game_loop's launches, the worker's settings,
burst_prep, the read-out and its bar, ops.py probe), the training launches with the flag on and off, and the
promotion rule (drills.Ladder) in the league."""

import importlib.util
import json
import math
import os
import random
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from warcraftsim.fullgame import drills, evalworker, late, probe, selfplay, techtree
from warcraftsim.fullgame import features as fx
from warcraftsim.protocol import Place, SetResources, UnitFlags, fourcc

SCRIPTS = Path(__file__).parents[2] / "scripts"
L, R = (-5184, 2944), (4672, 2944)  # (Echo Isles' start locations)
STRUCT, DEAD = int(UnitFlags.STRUCTURE), int(UnitFlags.DEAD)
MAP = "(2)EchoIsles"


def _script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def game_data():
    try:
        techtree.tree()
    except Exception as e:  # noqa: BLE001 (the game's tables)
        pytest.skip(f"no game data: {e}")


def state(attacker="human", towers=4, far=1, minute=12.0, undead_side=1, buildings=("hbar", "halt"), hall="htow",
          army=True, run="fgself-286", t=1000):
    """A captured state (late.py's form): the attacker at L with its hall, `buildings`, workers and an army near the
    middle; the undead at R with its hall, `towers` nerubian towers near it and `far` one 2,000 away."""
    a = {"gold": 800, "lumber": 400, "research": {}, "heroes": [["Hamg", 0, 0, 1000, 1000, 3, 500, [], [], 0]],
         "units": [[hall, *L, 1000, 1000, "s"], ["hpea", -5500, 3400, 1000, 1000, "g"],
                   *[[b, L[0] + 500 + 300 * k, L[1] - 400, 1000, 1000, "s"] for k, b in enumerate(buildings)],
                   *([["hfoo", 1000 + 40 * k, 0, 1000, 1000, ""] for k in range(6)] + [["hfoo", -4000, -3000, 900, 1000, ""]]
                     if army else [])]}
    u = {"gold": 300, "lumber": 200, "research": {}, "heroes": [],
         "units": [["unp1", *R, 1000, 1000, "s"], ["uaco", 5000, 3300, 1000, 1000, "g"],
                   ["ugol", 5120, 3584, 1000, 1000, "s"],
                   *[["uzg2", R[0] - 600, R[1] - 300 + 150 * k, 800, 1000, "s"] for k in range(towers)],
                   *[["uzg2", R[0] - 2000, R[1], 1000, 1000, "s"] for _ in range(far)],
                   ["uzg1", R[0] - 500, R[1] + 600, 700, 1000, "s"], ["ugho", 3000, 0, 1000, 1000, ""]]}
    sides = [a, u] if undead_side == 1 else [u, a]
    races = [attacker, "undead"] if undead_side == 1 else ["undead", attacker]
    starts = [list(L), list(R)] if undead_side == 1 else [list(R), list(L)]
    return {"v": 1, "map": MAP, "races": races, "minute": minute, "starts": starts, "sides": sides,
            "mines": [["ngol", -5632, 3584, 9000], ["ugol", 5120, 3584, 8000]], "creeps": [], "run": run, "time": t,
            "winner": 1, "end_minute": 30.0}


# ------------------------------------------------------------------------------------------------ the source states

def test_select_finds_the_fortress():
    """4+ nerubian towers within 1,500 of the undead's main hall at minutes 10-16 against an attacker race: chosen, its
    undead side and towers said (the far one not counted; the spirit tower apart); otherwise none."""
    got = drills.select(state())
    assert got == {"undead": 1, "attacker": "human", "towers": 4, "spirit": 1, "siege": 0}
    assert drills.select(state(undead_side=0, attacker="orc")) == {"undead": 0, "attacker": "orc", "towers": 4, "spirit": 1,
                                                                   "siege": 0}
    held = state()
    held["sides"][0]["units"] += [["hmtm", 0, 0, 1000, 1000, ""]] * 2
    assert drills.select(held)["siege"] == 2  # (the attacker's own siege: a probe control's not siege-free)
    assert drills.select(state(towers=3, far=3)) is None  # (3 near the hall; the 3 far ones are no fortress's)
    assert drills.select(state(minute=9.5)) is None and drills.select(state(minute=16.5)) is None
    assert drills.select(state(minute=10.0)) is not None and drills.select(state(minute=16.0)) is not None
    mirror = state()
    mirror["races"] = ["undead", "undead"]
    assert drills.select(mirror) is None  # (no attacker race)
    nohall = state()
    nohall["sides"][1]["units"] = [x for x in nohall["sides"][1]["units"] if x[0] != "unp1"]
    assert drills.select(nohall) is None
    assert drills.select({"minute": "x"}) is None and drills.select({"minute": 12}) is None


def test_fortress_states_script(tmp_path, capsys):
    """scripts/fortress_states.py: the runs' captured files and people's, a line at a time; bad lines skipped, a state
    captured twice kept once, another map's left out; each kept line the state with "fortress" and "src"."""
    fs = _script("fortress_states")
    runs = tmp_path / "runs"
    for run in ("fgself-201", "fgself-286", "fgself-199"):
        (runs / run).mkdir(parents=True)
    (runs / "fullgame").mkdir()
    a = [state(t=1), state(towers=2, t=2), state(attacker="nightelf", undead_side=0, t=3)]
    other = dict(state(t=4), map="echofast2")
    (runs / "fgself-201" / "late-states.jsonl").write_bytes(
        b"".join(json.dumps(s).encode() + b"\n" for s in a) + b"\x00" * 50 + b"\n" + json.dumps(other).encode() + b"\n")
    (runs / "fgself-286" / "late-states.jsonl").write_text(json.dumps(state(t=1)) + "\n"  # (fgself-201's again)
                                                           + json.dumps(state(attacker="orc", t=5)) + "\n")
    (runs / "fgself-199" / "late-states.jsonl").write_text(json.dumps(state(t=9)) + "\n")  # (not a fgself-2* run)
    (runs / "fullgame" / "late-states-human-129-z.jsonl").write_text(json.dumps(dict(state(t=None), replay="x.w3g")) + "\n")
    assert [p.parent.name for p in fs.sources(runs)] == ["fgself-201", "fgself-286", "fullgame"]
    assert fs.main(["--runs", str(runs)]) == 0
    lines = [json.loads(x) for x in (runs / "fullgame" / "fortress-states.jsonl").read_text().splitlines()]
    assert [(s["fortress"]["attacker"], s["src"], s["time"]) for s in lines] == [
        ("human", "fgself-201", 1), ("nightelf", "fgself-201", 3), ("orc", "fgself-286", 5),
        ("human", "late-states-human-129-z", None)]
    assert lines[1]["fortress"]["undead"] == 0 and lines[0]["sides"] == state(t=1)["sides"]  # (as captured)
    out = capsys.readouterr().out
    assert "4 fortress states" in out and "human" in out
    assert drills.count(runs / "fullgame" / "fortress-states.jsonl", MAP) == {"human": 2, "orc": 1, "nightelf": 1}
    assert drills.count(runs / "fullgame" / "fortress-states.jsonl", "echofast2") == {"human": 0, "orc": 0, "nightelf": 0}
    assert drills.count(tmp_path / "none.jsonl") == {"human": 0, "orc": 0, "nightelf": 0}


# ------------------------------------------------------------------------------------------------------- the stages

def _added(before: dict, after: dict, side: int) -> list:
    return [u for u in after["sides"][side]["units"] if u not in before["sides"][side]["units"]]


def test_s0_and_s1_place_the_siege_beside_the_army(game_data):
    """S0: 4-6 of the race's siege unit at the army's largest group (not the straggler), the undead's towers at half hit
    points at most; S1 the same siege, the towers as captured; the control (siege off) no siege, the stage's towers."""
    for race, unit in (("human", "hmtm"), ("orc", "ocat"), ("nightelf", "ebal")):
        st = state(attacker=race)
        for seed in range(6):
            s0 = drills.stage_state(st, 0, "S0", random.Random(seed))
            got = _added(st, s0, 0)
            assert 4 <= len(got) <= 6 and all(u[0] == unit and u[3] == 1000 and u[5] == "" for u in got)
            assert s0["drill"] == {"stage": "S0", "attacker": 0, "siege": len(got)}
            cx, cy = 1100, 0  # (the six footmen at 1000-1200, 0)
            assert all(math.hypot(u[1] - cx, u[2] - cy) < 250 for u in got)
            assert len({(u[1], u[2]) for u in got}) == len(got)  # (side by side)
            assert all(u[3] == 500 for u in s0["sides"][1]["units"] if u[0] in ("uzg2", "uzg1"))
            assert all(u[3] == 1000 for u in s0["sides"][1]["units"] if u[0] in ("unp1", "ugho"))
        s1 = drills.stage_state(st, 0, "S1", random.Random(0))
        assert all(u[0] == unit for u in _added(st, s1, 0)) and _added(st, s1, 0)
        assert s1["sides"][1] == st["sides"][1]  # (full towers)
        ctl = drills.stage_state(st, 0, "S0", random.Random(0), siege=False)
        assert _added(st, ctl, 0) == [] and ctl["drill"]["siege"] == 0
        assert all(u[3] == 500 for u in ctl["sides"][1]["units"] if u[0] in ("uzg2", "uzg1"))
        assert drills.stage_state(st, 0, "S1", random.Random(0), siege=False)["sides"] == st["sides"]
        assert st == state(attacker=race)  # (the source never edited: a copy)


def test_the_siege_without_an_army():
    st = state(army=False)
    assert drills.army_spot(st, 0) == (0.0, 0.0)  # (its living hero)
    st["sides"][0]["heroes"][0][9] = 1
    x, y = drills.army_spot(st, 0)  # (FRONT from its hall toward the enemy's start)
    assert (x, y) == pytest.approx((L[0] + drills.FRONT, L[1]))


def test_s2_s3_s4(game_data):
    """S2: the siege unit's chain done (the main hall at tier 2 where it needs it, the buildings it lacks placed clear of
    the others), +600 gold +300 lumber on the real map's costs, no siege units; S3 the tier-2 hall only; S4 unchanged.
    Every building placed is one the side may have (techtree: what it needs held), and with S2 the siege unit may be
    trained (its needs and a building that makes it)."""
    for race, hall, buildings in (("human", "htow", ("hbar", "halt")), ("orc", "ogre", ("oalt",)),
                                  ("nightelf", "etol", ("eate",))):
        st = state(attacker=race, hall=hall, buildings=buildings)
        s2 = drills.stage_state(st, 0, "S2", random.Random(0))
        side = s2["sides"][0]
        have = techtree.counts_as({u[0] for u in side["units"]}, race)
        unit = drills.SIEGE_UNIT[race]
        assert techtree.missing(unit, race, have) == [] and set(techtree.tree().makers[unit]) & have
        assert not any(u[0] == unit for u in side["units"])
        assert (side["gold"], side["lumber"]) == (800 + 600, 400 + 300)
        added = [u for u in _added(st, s2, 0) if u[0] not in techtree.TIERS[race]]  # (the hall: its tier, in place)
        for u in added:
            assert u[5] == "s" and techtree.missing(u[0], race, have) == []
            others = [v for s in s2["sides"] for v in s["units"] if v[5] == "s" and v is not u and v not in added]
            assert all(math.hypot(u[1] - v[1], u[2] - v[2]) >= 400 for v in others)
        main = drills._main_hall(s2, 0)
        if race == "human":
            assert main[0] == "hkee" and sorted(u[0] for u in added) == ["harm", "hbla"]
        if race == "orc":
            assert main[0] == "ostr" and sorted(u[0] for u in added) == ["obar", "ofor"]
        if race == "nightelf":  # (glaive throwers are tier 1: no tree of ages)
            assert main[0] == "etol" and sorted(u[0] for u in added) == ["eaom", "edob"]
        s3 = drills.stage_state(st, 0, "S3", random.Random(0))
        assert drills._main_hall(s3, 0)[0] == techtree.TIERS[race][1] and _added(st, s3, 0) == [
            [techtree.TIERS[race][1], *L, 1000, 1000, "s"]]
        assert (s3["sides"][0]["gold"], s3["sides"][0]["lumber"]) == (800, 400)
        s4 = drills.stage_state(st, 0, "S4", random.Random(0))
        assert {k: v for k, v in s4.items() if k != "drill"} == st
    # a side that holds the chain already gets the money only; S2 on echofast2's costs: half
    st = state(hall="hkee", buildings=("hbar", "hbla", "harm"))
    s2 = drills.stage_state(dict(st, map="echofast2"), 0, "S2", random.Random(0))
    assert _added(st, s2, 0) == [] and (s2["sides"][0]["gold"], s2["sides"][0]["lumber"]) == (800 + 300, 400 + 150)
    spots = []
    s2 = drills.stage_state(state(), 0, "S2", random.Random(0), spot=lambda code, s: spots.append(code) or (-4000, 1000))
    assert sorted(spots) == ["harm", "hbla"] and all(u[1:3] == [-4000, 1000] for u in _added(state(), s2, 0)
                                                     if u[0] in ("harm", "hbla"))
    with pytest.raises(ValueError):
        drills.stage_state(state(), 0, "S9", random.Random(0))
    with pytest.raises(ValueError):
        drills.stage_state(state(), 1, "S0", random.Random(0))  # (the undead is never the attacker)


def _row(uid, t, owner, x, y, hp=100, flags=0, resource=0):
    r = np.zeros(fx.ROW_COLS, np.int64)
    r[[fx.C_ID, fx.C_TYPE, fx.C_OWNER, fx.C_X, fx.C_Y, fx.C_HP, fx.C_MAXHP, fx.C_FLAGS, fx.C_RESOURCE]] = (
        uid, fourcc(t), owner, x, y, hp, 100, flags, resource)
    return r


def fresh() -> np.ndarray:
    """A new game's first step: the halls at the starts, a worker each, the map's mines."""
    return np.stack([_row(101, "htow", 0, *L, flags=STRUCT), _row(102, "hpea", 0, -5400, 3300),
                     _row(120, "unpl", 1, *R, flags=STRUCT), _row(121, "ugol", 1, 5120, 3584, flags=STRUCT, resource=6250),
                     _row(122, "uaco", 1, 5000, 3300), _row(130, "ngol", 15, -5632, 3584, flags=STRUCT, resource=9000)])


def test_the_stages_commands(game_data):
    """late.commands of a staged state: the siege units placed for the attacker at full hit points, the towers at the
    stage's (S0: 500 per mille), S2's buildings and keep placed (the start's town hall out: a keep replaces it) and its
    resources; all within a step's commands."""
    st = state()
    cmds = late.commands(drills.stage_state(st, 0, "S0", random.Random(0)), fresh())
    siege = [c for c in cmds if isinstance(c, Place) and c.unit_type == "hmtm"]
    assert 4 <= len(siege) <= 6 and all(c.player == 0 and c.hp_permille == 1000 for c in siege)
    towers = [c for c in cmds if isinstance(c, Place) and c.unit_type == "uzg2"]
    assert len(towers) == 5 and all(c.player == 1 and c.hp_permille == 500 for c in towers)
    cmds = late.commands(drills.stage_state(st, 0, "S2", random.Random(0)), fresh())
    placed = {c.unit_type for c in cmds if isinstance(c, Place) and c.player == 0}
    assert {"hkee", "hbla", "harm"} <= placed and "hmtm" not in placed
    assert SetResources(0, 1400, 700) in cmds
    assert [c for c in cmds if isinstance(c, Place) and c.unit_type == "uzg2"][0].hp_permille == 800


# ------------------------------------------------------------------------------------------- a drill game's setup

def _states_file(tmp_path, *states) -> str:
    p = tmp_path / "fortress-states.jsonl"
    p.write_text("".join(json.dumps(dict(s, fortress=drills.select(s))) + "\n" for s in states))
    return str(p)


def _obs(starts=(L, R)):
    return SimpleNamespace(players={s: SimpleNamespace(start_x=starts[s][0], start_y=starts[s][1]) for s in (0, 1)})


def test_setup_picks_a_fitting_state_and_shares_it_in_a_launch(game_data, tmp_path):
    """drills.setup: a state of the game's map, races and start locations (as captured or with its sides swapped) at the
    drill's stage; the launch holds it, its second game reuses it where it fits; none fits: None (a game from minute
    0)."""
    cfg = {"map": MAP, "drill_states": _states_file(tmp_path, state(t=1), state(attacker="orc", t=2))}
    holder = {}
    drill = {"race": "human", "stage": "S1", "siege": True, "launch": holder}
    staged, cmds = drills.setup(cfg, drill, _obs(), fresh(), ["human", "undead"], 0, {}, random.Random(0))
    assert staged["drill"]["stage"] == "S1" and staged["drill"]["siege"] >= 4 and holder["state"]["time"] == 1
    assert sum(isinstance(c, Place) and c.unit_type == "hmtm" for c in cmds) == staged["drill"]["siege"]
    ctl = dict(drill, siege=False)
    staged2, cmds2 = drills.setup(cfg, ctl, _obs(), fresh(), ["human", "undead"], 0, {}, random.Random(5))
    assert staged2["drill"]["siege"] == 0 and staged2["time"] == 1  # (the launch's state again: the control)
    assert not any(isinstance(c, Place) and c.unit_type == "hmtm" for c in cmds2)
    # the races swapped (the human at the right start): the state fits with its sides swapped
    got = drills.setup(cfg, {"race": "orc", "stage": "S0", "launch": {}}, _obs((R, L)), fresh(),
                       ["undead", "orc"], 1, {}, random.Random(0))
    assert got[0]["races"] == ["undead", "orc"] and got[0]["starts"] == [list(R), list(L)] and got[0]["time"] == 2
    assert got[0]["drill"]["attacker"] == 1 and any(isinstance(c, Place) and c.unit_type == "ocat" and c.player == 1
                                                    for c in got[1])
    assert drills.setup(cfg, drill, _obs((R, L)), fresh(), ["human", "undead"], 0, {}, random.Random(0)) is None  # (the
    # human at the right start: no human state was captured there, and a state is never mirrored)
    got = drills.setup(cfg, {"race": "orc", "stage": "S0", "launch": {}}, _obs(), fresh(), ["orc", "undead"], 0, {},
                       random.Random(0))
    assert got is not None and got[0]["races"] == ["orc", "undead"] and got[0]["time"] == 2
    assert drills.setup(cfg, {"race": "nightelf", "stage": "S0"}, _obs(), fresh(), ["nightelf", "undead"], 0, {},
                        random.Random(0)) is None  # (no night elf state)
    assert drills.setup(cfg, drill, _obs(), fresh(), ["undead", "undead"], 0, {}, random.Random(0)) is None


def test_tally_counts_the_siege_and_the_towers():
    staged = drills.stage_state(state(), 0, "S1", random.Random(0))
    t = drills.Tally(staged, ["human", "undead"])
    rows = np.stack([_row(1, "hmtm", 0, 0, 0), _row(2, "hmtm", 0, 0, 0), _row(3, "hmtm", 0, 0, 0),
                     _row(10, "uzg2", 1, 0, 0, flags=STRUCT), _row(11, "uzg2", 1, 0, 0, flags=STRUCT),
                     _row(12, "uzg1", 1, 0, 0, flags=STRUCT), _row(13, "uzig", 1, 0, 0, flags=STRUCT)])
    t.begin(rows)
    end = np.stack([_row(1, "hmtm", 0, 0, 0), _row(2, "hmtm", 0, 0, 0, flags=DEAD), _row(4, "hmtm", 0, 0, 0),
                    _row(11, "uzg2", 1, 0, 0, flags=STRUCT), _row(14, "uzg2", 1, 0, 0, flags=STRUCT)])
    got = t.row(end, {"hmtm": 2, "hfoo": 5})
    assert got == {"drill_stage": "S1", "drill_siege": staged["drill"]["siege"], "drill_siege_start": 3,
                   "drill_siege_alive": 1, "drill_siege_made": 2, "drill_towers": 3, "drill_towers_killed": 2,
                   "drill_state": "fgself-286/1000@12.0", "late_minute": 12.0}


def test_tally_tells_the_states_own_siege_from_the_placed():
    """A stage that places none (S4) from a state whose attacker holds siege of its own: drill_siege 0, its own at the
    start in drill_siege_start, and those alive at the end in drill_siege_alive (bug finder 17: fgself-288's S2 and S4
    rows read 0.10-0.24 siege units "alive" a drill with none placed)."""
    staged = drills.stage_state(state(), 0, "S4", random.Random(0))
    assert staged["drill"]["siege"] == 0
    t = drills.Tally(staged, ["human", "undead"])
    t.begin(np.stack([_row(1, "hmtm", 0, 0, 0), _row(2, "hmtm", 0, 0, 0), _row(10, "uzg2", 1, 0, 0, flags=STRUCT)]))
    got = t.row(np.stack([_row(2, "hmtm", 0, 0, 0), _row(5, "hmtm", 0, 0, 0)]), {"hmtm": 1})
    keys = ("drill_siege", "drill_siege_start", "drill_siege_alive", "drill_siege_made")
    assert tuple(got[k] for k in keys) == (0, 2, 1, 1)
    cell = probe._block([{**got, "outcome": 1.0, "race": "human", "opponent_race": "undead", "game_time": 600.0,
                          "prod": {"trained": {"hmtm": 1}}, "opp_prod": {}}])
    assert (cell["siege_placed"], cell["siege_start"], cell["siege_alive"]) == (0, 2, 1)
    old = {k: v for k, v in {**got, "outcome": 0.0, "game_time": 60.0}.items() if k != "drill_siege_start"}
    assert probe._block([old])["siege_start"] == 0  # (a row from before the field: the placed ones)


# --------------------------------------------------------------------------------------------- the probe's cells

def test_parse_drills():
    cells = probe.parse_drills("human:S0, orc:S1,nightelf:S4,")
    assert [c["cell"] for c in cells] == ["human:S0", "orc:S1", "nightelf:S4"]
    assert cells[0] == {"cell": "human:S0", "race": "human", "stage": "S0", "vs": "undead", "ai": False, "drill": True}
    assert probe.parse_drills("") == [] and probe.parse_drills(None) == []
    for bad in ("undead:S0", "human:S5", "human", "human:S0:ai-undead", "elf:S1"):
        with pytest.raises(ValueError):
            probe.parse_drills(bad)


class _Game:
    _ended = False

    def __init__(self, setup, name="", timeout=0):
        self.setup = setup

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def start(self):
        return SimpleNamespace(unit_array=np.zeros((0, 32), np.int32), units=[], players={}, destructables=None,
                               ground=[], issued=[])

    def restart(self, relaunch=False):
        return self.start()


def _cfg(tmp_path, spec: dict, **extra) -> dict:
    (tmp_path / "vocab.json").write_text(json.dumps({"orders": []}))
    (tmp_path / "league_spec.json").write_text(json.dumps(spec))
    return {"seed": "0/test", "start_update": 0, "video_every": 0.0, "actors": 1, "vocab": str(tmp_path / "vocab.json"),
            "run_dir": str(tmp_path), "slot": 0, "games_per_actor": 0, "learner_pid": os.getppid(),
            "races": ["human", "orc", "undead", "nightelf"], "mirror": False, "map": MAP, "handicap": 100,
            "step_seconds": 0.5, "max_minutes": 1.0, "wait_floor_ms": 5, "scripted_reset": False, "native_obs": True,
            "games_per_process": 8, "agent_games_factor": 1, "avail_mask": False, "eval_ai": ["insane"],
            "eval_vs": 0.4, "eval_checkpoints": ["runs/x/checkpoints/0000000000000001.pt"], "eval_handicap": [0.25],
            "eval_handicap_share": 1.0, "eval_heuristic": 0.0, "probe_cells": [], "probe_vs": "", **extra}


def _games(monkeypatch, cfg: dict, n: int = 40, k: int = 0) -> list[dict]:
    from warcraftsim.runtime import instance
    seen, stop = [], threading.Event()

    def play_one(g, obs, cfg_, vocab, races, side, opp, infer, out_q, wid, record=False, train=True, grpo=None):
        seen.append({"races": list(races), "side": side, "opp": dict(opp), "train": train,
                     "slots": [s.kind for s in g.setup.slots]})
        if len(seen) >= n:
            stop.set()
        return {}

    monkeypatch.setattr(instance, "GameInstance", _Game)
    monkeypatch.setattr(selfplay, "play_one", play_one)
    selfplay.game_loop(0, k, cfg, None, None, stop, None)
    return seen


EVAL_SPEC = {"launch": [{"kind": "ai", "difficulty": "insane", "p": 1.0}], "agents": []}


def test_drill_probe_games(tmp_path, monkeypatch):
    """Every evaluation game a drill cell's: the current policy's side the attacker race, the other undead played by the
    same policy (untaxed); of a launch's two games one with the siege ("probe_siege" 1, the drill's siege on) and one
    without, the same stage and the same launch (its state shared through it)."""
    spec = "human:S0,human:S1,orc:S1,nightelf:S1"
    cells = {c["cell"]: c for c in probe.parse_drills(spec)}
    seen = _games(monkeypatch, _cfg(tmp_path, EVAL_SPEC, probe_cells=probe.parse_drills(spec)))
    assert {s["opp"]["probe_cell"] for s in seen} == set(cells)
    for s in seen:
        o, cell = s["opp"], cells[s["opp"]["probe_cell"]]
        assert not s["train"] and s["slots"] == ["agent", "agent"] and o["kind"] == "self" and "tax" not in o
        assert s["races"][s["side"]] == cell["race"] and s["races"][1 - s["side"]] == "undead"
        assert o["eval_tag"] == f"probe {cell['cell']}" and o["probe_plan"] == "" and o["probe_drill"] == cell["stage"]
        assert o["drill"]["race"] == cell["race"] and o["drill"]["stage"] == cell["stage"]
        assert o["drill"]["siege"] == bool(o["probe_siege"]) and "probe_target" not in o
    for a, b in zip(seen[::2], seen[1::2]):
        assert a["opp"]["probe_cell"] == b["opp"]["probe_cell"] and a["races"] == b["races"] and a["side"] == b["side"]
        assert {a["opp"]["probe_siege"], b["opp"]["probe_siege"]} == {0, 1}
        assert a["opp"]["drill"]["launch"] is b["opp"]["drill"]["launch"]  # (one launch: the state its games share)


def test_the_worker_reads_the_drill_probe(tmp_path):
    run = tmp_path / "burst-d"
    run.mkdir()
    config = {"runs": "/home/someone/warcraftsim/runs", "map": MAP, "eval_ai": "insane", "races": "all",
              "eval_checkpoints": "[]", "probe_drills": "human:S0,orc:S1",
              "drill_states": "/home/someone/warcraftsim/runs/fullgame/fortress-states.jsonl"}
    (run / "run.json").write_text(json.dumps({"config": config}))
    cfg, _ = evalworker.run_config(run, "tora-burst", 4, 0)
    assert [c["cell"] for c in cfg["probe_cells"]] == ["human:S0", "orc:S1"] and all(c["drill"] for c in cfg["probe_cells"])
    from warcraftsim import paths
    assert cfg["drill_states"] == str(paths.REPO_ROOT / "runs/fullgame/fortress-states.jsonl")
    assert cfg["drills"] == "" and cfg["drill_share"] == 0.0  # (no training drills in a worker's games)
    config.update(probe_plans="human:human-siege")
    (run / "run.json").write_text(json.dumps({"config": config}))
    cfg, _ = evalworker.run_config(run, "tora-burst", 4, 0)
    assert [c["cell"] for c in cfg["probe_cells"]] == ["human:human-siege", "human:S0", "orc:S1"]


def _drow(cell, siege, outcome, killed=0, placed=5, alive=2, stage=None, unset=False):
    stage = stage or cell.split(":")[1]
    return {"eval": True, "eval_key": f"probe {cell}", "probe_cell": cell, "probe_plan": "", "probe_vs": "self",
            "probe_drill": stage, "probe_siege": siege, "race": cell.split(":")[0], "opponent_race": "undead",
            "outcome": outcome, "game_time": 600.0,
            "prod": {"trained": {}, "built": {}, "heroes": 1}, "opp_prod": {"built": {"uzg2": 1}},
            **({} if unset else {"drill_stage": stage, "drill_siege": placed if siege else 0,
                                 "drill_siege_alive": alive if siege else 0, "drill_towers": 6,
                                 "drill_towers_killed": killed})}


def test_the_drill_read_out_and_its_bar():
    rows = ([_drow("human:S1", 1, 1.0, killed=5)] * 14 + [_drow("human:S1", 1, -1.0, killed=1)] * 6
            + [_drow("human:S1", 0, -1.0)] * 19 + [_drow("human:S1", 0, 1.0, killed=6)]
            + [_drow("human:S1", 1, 1.0, unset=True)] * 3  # (no state fitted: left out)
            + [_drow("orc:S1", 1, 1.0)] * 5 + [_drow("orc:S1", 1, -1.0)] * 5 + [_drow("orc:S1", 0, 1.0)] * 5
            + [_drow("orc:S1", 0, -1.0)] * 5 + [_drow("orc:S0", 1, 1.0)] * 2)
    got = {c["cell"]: c for c in probe.summary(rows)}
    h = got["human:S1"]
    assert h["drill"] == "S1" and h["unset"] == 3
    assert h["plan"]["n"] == 20 and h["plan"]["score"] == pytest.approx(0.7) and h["control"]["score"] == pytest.approx(0.05)
    assert h["plan"]["siege_placed"] == 5 and h["plan"]["siege_alive"] == 2 and h["control"]["siege_placed"] == 0
    assert h["plan"]["towers_killed"] == pytest.approx((14 * 5 + 6) / 20) and h["control"]["towers_killed"] == 0.3
    assert h["pooled"]["n"] == 20  # (its stage's controls: orc's and S0's apart)
    assert got["orc:S1"]["diff"] == pytest.approx(0.0) and got["orc:S0"]["control"]["n"] == 0
    assert probe.bar(list(got.values())) == ["human:S1"]
    text = probe.table(list(got.values()))
    assert "siege placed 5.0 at start 5.0 alive 2.0" in text and "killed" in text and "PASSED by human:S1" in text
    assert "3 without a state" in text
    rows = [r for r in rows if r["probe_cell"] != "human:S1"]
    assert probe.bar(probe.summary(rows)) == []
    assert "not passed" in probe.table(probe.summary(rows))
    # plan cells read as before beside the drill cells
    plan = {"eval": True, "probe_cell": "orc:orc-siege", "probe_plan": "orc-siege", "probe_vs": "self", "race": "orc",
            "opponent_race": "undead", "outcome": 1.0, "game_time": 900.0, "prod": {}, "opp_prod": {}}
    got = {c["cell"]: c for c in probe.summary(rows + [plan, dict(plan, probe_plan="", outcome=-1.0)])}
    assert got["orc:orc-siege"]["plan"]["score"] == 1.0 and got["orc:orc-siege"]["control"]["score"] == 0.0
    assert "siege_placed" not in got["orc:orc-siege"]["plan"] and got["orc:orc-siege"]["drill"] == ""


def test_ops_probe_reads_a_drill_burst(tmp_path, capsys):
    ops = _script("ops")
    bd = tmp_path / "runs" / "burst-d"
    bd.mkdir(parents=True)
    rows = [_drow("orc:S1", 1, 1.0), _drow("orc:S1", 0, -1.0)]
    (bd / "episodes-remote.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (bd / "burst.json").write_text(json.dumps({"current": "x.pt", "evals": [],
                                               "probe": {"plans": "", "drills": "orc:S1", "vs": "current"}}))
    assert ops.main(["--root", str(tmp_path), "probe", "burst-d"]) == 0
    out = capsys.readouterr().out
    assert "probe rows 2" in out and "drills orc:S1" in out and "orc:S1" in out and "bar (S1" in out


def test_burst_prep_makes_a_drill_probe(tmp_path, capsys):
    prep = _script("burst_prep")
    runs = tmp_path / "runs"
    src = runs / "fgself-9"
    (src / "checkpoints").mkdir(parents=True)
    (src / "vocab.json").write_text("{}")
    ck = src / "checkpoints" / "0000000054100000.pt"
    ck.write_bytes(b"x")
    (src / "run.json").write_text(json.dumps({"config": {"runs": str(runs), "map": MAP, "eval_map": MAP,
                                                         "eval_vs": "0.4", "eval_handicap": "0.25,0.5"}}))
    (runs / "fullgame").mkdir()
    states = runs / "fullgame" / "fortress-states.jsonl"
    # no states yet: refused, nothing made
    assert prep.main(["burst-d", "fgself-9", str(ck), "--probe-drills", "human:S0", "--runs", str(runs)]) == 1
    assert "no fortress states" in capsys.readouterr().out and not (runs / "burst-d").exists()
    states.write_text(json.dumps(dict(state(), fortress=drills.select(state()))) + "\n")
    # a race without a state of the map: refused
    assert prep.main(["burst-d", "fgself-9", str(ck), "--probe-drills", "human:S0,orc:S1", "--runs", str(runs)]) == 1
    assert "orc:S1: no orc state" in capsys.readouterr().out and not (runs / "burst-d").exists()
    spec = "human:S0,human:S1"
    assert prep.main(["burst-d", "fgself-9", str(ck), "--probe-drills", spec, "--runs", str(runs)]) == 0
    c = json.loads((runs / "burst-d" / "run.json").read_text())["config"]
    assert c["probe_drills"] == spec and c["drill_states"] == str(states) and "probe_plans" not in c
    assert c["eval_vs"] == "0" and c["eval_handicap"] == "" and c["eval_checkpoints"] == "[]"
    b = json.loads((runs / "burst-d" / "burst.json").read_text())
    assert b["probe"] == {"plans": "", "vs": "current", "drills": spec}
    cfg, _ = evalworker.run_config(runs / "burst-d", "tora-burst", 4, 0)
    assert [x["cell"] for x in cfg["probe_cells"]] == ["human:S0", "human:S1"]
    assert cfg["drill_states"].endswith("runs/fullgame/fortress-states.jsonl")  # (under the run machine's repository)
    with pytest.raises(ValueError):
        prep.main(["burst-e", "fgself-9", str(ck), "--probe-drills", "undead:S0", "--runs", str(runs)])


# ------------------------------------------------------------------------------------------------------ training

TRAIN_SPEC = {"launch": [{"kind": "agents", "p": 0.5}, {"kind": "ai", "difficulty": "insane", "p": 0.5}],
              "agents": [{"name": "self", "kind": "self", "p": 0.5},
                         {"name": "past:1", "kind": "past", "path": "/x/1.pt", "p": 0.5}],
              "balance": {"human/undead": -0.3, "orc/undead": -0.3, "nightelf/undead": -0.3},
              "drills": {"human": "S2", "orc": "S0"}}


def _train_cfg(tmp_path, **extra) -> dict:
    return _cfg(tmp_path, TRAIN_SPEC, games_per_actor=1, eval_checkpoints=[], **extra)


def test_drills_off_draw_as_before(tmp_path, monkeypatch):
    """--drills off (no keys, "" or a share of 0): the training launches' draws as before, no drill anywhere; and
    drills.launch draws nothing from the rng then."""
    base = _games(monkeypatch, _train_cfg(tmp_path))
    off = _games(monkeypatch, _train_cfg(tmp_path, drills="", drill_share=0.5, drill_states="x"))
    zero = _games(monkeypatch, _train_cfg(tmp_path, drills="fortress", drill_share=0.0, drill_states="x"))
    assert base == off == zero and all("drill" not in s["opp"] for s in base)
    assert any(s["slots"][1 - s["side"]] == "ai" for s in base) and any("tax" in s["opp"] for s in base)
    for cfg in ({}, {"drills": "", "drill_share": 1.0}, {"drills": "fortress", "drill_share": 0.0}):
        rng = random.Random(3)
        assert drills.launch(cfg, rng) is None and rng.random() == random.Random(3).random()


def test_training_drills(tmp_path, monkeypatch):
    """--drills fortress --drill-share 1: every training launch a drill between agents (the league's draw over itself and
    its past snapshots), the learner's side an attacker race, the other undead, untaxed, at the race's stage in the
    spec (S0 before any); without the states' file here, none."""
    states = _states_file(tmp_path, state())
    seen = _games(monkeypatch, _train_cfg(tmp_path, drills="fortress", drill_share=1.0, drill_states=states), n=48)
    assert all(s["train"] and s["slots"] == ["agent", "agent"] for s in seen)
    assert {s["opp"]["kind"] for s in seen} == {"self", "past"}
    for s in seen:
        o, race = s["opp"], s["races"][s["side"]]
        assert race in drills.ATTACKERS and s["races"][1 - s["side"]] == "undead" and "tax" not in o
        assert o["drill"] == {"race": race, "stage": TRAIN_SPEC["drills"].get(race, "S0"), "siege": True}
    assert {s["races"][s["side"]] for s in seen} == set(drills.ATTACKERS)
    drills._SEEN.clear()
    seen = _games(monkeypatch, _train_cfg(tmp_path, drills="fortress", drill_share=1.0,
                                          drill_states=str(tmp_path / "none.jsonl")), n=8)
    assert all("drill" not in s["opp"] for s in seen)
    drills._SEEN.clear()
    half = _games(monkeypatch, _train_cfg(tmp_path, drills="fortress", drill_share=0.5, drill_states=states), n=160)
    share = sum("drill" in s["opp"] for s in half) / len(half)
    assert 0.2 < share < 0.8 and any(s["slots"][1 - s["side"]] == "ai" for s in half)


def test_stage_of():
    assert drills.stage_of(TRAIN_SPEC, "human") == "S2" and drills.stage_of(TRAIN_SPEC, "nightelf") == "S0"
    assert drills.stage_of({}, "orc") == "S0" and drills.stage_of({"drills": {"orc": "S7"}}, "orc") == "S0"


def test_ladder_promotes_and_demotes():
    """legged_gym's rule per race: over its last 30 drills at its stage, above 0.55 up, below 0.2 down, else stay; a game
    of another stage counts for none; the new stage's window starts empty; S4 the top, S0 the bottom."""
    lad = drills.Ladder()
    for i in range(29):
        assert lad.record("human", "S0", 1.0 if i % 3 else -1.0) is None  # (29 games: not yet)
    assert lad.record("human", "S0", 1.0, games=100) == "up" and lad.spec()["human"] == "S1"  # (20 of 30: 0.67)
    assert not lad.recent["human"] and lad.moves[-1] == {"race": "human", "from": "S0", "to": "S1", "score": 0.667,
                                                          "games": 100}
    assert lad.record("human", "S0", 1.0) is None and not lad.recent["human"]  # (begun at S0: none)
    for _ in range(30):
        lad.record("human", "S1", 0.0)  # (ties: 0.5, stay)
    assert lad.spec()["human"] == "S1" and len(lad.recent["human"]) == 30
    moved = [lad.record("human", "S1", -1.0) for _ in range(30)]  # (losses push the ties out of the window)
    assert moved.index("down") == 18 and lad.spec()["human"] == "S0"  # (11 ties of 30 left: 0.18)
    assert moved[19:] == [None] * 11  # (begun at S1, now S0: none)
    for _ in range(30):
        lad.record("orc", "S0", -1.0)
    assert lad.spec()["orc"] == "S0"  # (the bottom)
    lad.stage["nightelf"] = 4
    for _ in range(30):
        lad.record("nightelf", "S4", 1.0)
    assert lad.spec()["nightelf"] == "S4"  # (the top)
    assert lad.record("undead", "S0", 1.0) is None and lad.record("human", "S9", 1.0) is None
    again = drills.Ladder()
    again.restore(json.loads(json.dumps(lad.summary())))
    assert again.spec() == lad.spec() and list(again.recent["human"]) == list(lad.recent["human"])
    again.restore(None)
    assert again.spec() == lad.spec()


def test_the_league_carries_the_stages(tmp_path):
    """The league's spec has each race's stage, league.json its ladder (a resume's and a fork's start), and a drill's row
    goes into no member's record (PFSP's, --pfsp-data's or not)."""
    lg = selfplay.League(tmp_path, ["insane"], {"ai": 0.5, "self": 0.5, "past": 0.5}, 4, "hard")
    assert "drills" not in lg.spec()
    lg.drills = drills.Ladder()
    lg.drills.stage["orc"] = 2
    assert lg.spec()["drills"] == {"human": "S0", "orc": "S2", "nightelf": "S0"}
    lg.write()
    summary = json.loads((tmp_path / "league.json").read_text())
    assert summary["drills"]["stage"]["orc"] == "S2"
    assert json.loads((tmp_path / "league_spec.json").read_text())["drills"]["orc"] == "S2"
    lg2 = selfplay.League(tmp_path, ["insane"], {"ai": 0.5, "self": 0.5, "past": 0.5}, 4, "hard")
    lg2.drills = drills.Ladder()
    lg2.restore(summary)
    assert lg2.drills.spec()["orc"] == "S2"
    keys = lg2.train_keys()
    assert keys["drills/orc stage"] == 2 and keys["drills/human stage"] == 0
    row = {"opponent": "self", "outcome": 1.0, "race": "orc", "opponent_race": "undead"}
    assert lg2.recorded(row) is lg2.self_member
    assert lg2.recorded(dict(row, scenario="drill", drill_stage="S2")) is None
    lg2.pfsp_data = 0.5
    assert lg2.recorded(dict(row, scenario="drill", drill_stage="S2")) is None


def test_the_flags_reach_the_games():
    src = (Path(selfplay.__file__)).read_text()
    assert '"drills": args.drills, "drill_share": args.drill_share, "drill_states": args.drill_states' in src
    body = src[src.index("def play_one("):src.index("def film_game(")]
    assert 'drill = opp.get("drill")' in body and "drills.setup(cfg, drill" in body and "drill_tally.begin(rows)" in body
    assert '"dry", "drill")' in body  # (no capture from a drill's edited state)
    assert selfplay.rules_line(MAP, "drill", {"minute": 12.4, "drill": {"stage": "S0", "siege": 5}}).endswith(
        "fortress drill S0 (minute 12, 5 siege units placed)")


# ---------------------------------------------------------------------------------------------- play_one's drills

class _Bot:
    made: list = []

    def __init__(self, *_a, **_k):
        self.view = SimpleNamespace(z=None, zmask=None, forbid=None, mix_target={}, levels={}, max_own=0, max_ent=0,
                                    assign={})
        self.view.place_levels = lambda own, enemy=None: self.view.levels.update(own)
        self.enc = SimpleNamespace()
        self.h, self.trees, self.issued = None, {}, 0
        _Bot.made.append(self)

    def begin(self, obs, races):
        pass

    def observe(self, obs, t, rows=None):  # (no side acts: the setup's steps, then the game ends)
        return None


def _player(xy) -> SimpleNamespace:
    return SimpleNamespace(start_x=xy[0], start_y=xy[1], gold=500, lumber=150, gold_gathered=0, lumber_gathered=0,
                           food_used=5, food_cap=10, upkeep=0, result=SimpleNamespace(name="TIE"))


class _PlayGame:
    """Ends at step 4 (past the setup's steps 0-2); keeps each step's commands."""

    def __init__(self):
        self.setup = SimpleNamespace(slots=[SimpleNamespace(kind="agent", difficulty="normal", handicap=100)
                                            for _ in range(2)])
        self.steps: list = []

    def obs(self, t):
        return SimpleNamespace(players={0: _player(L), 1: _player(R)}, units=[], unit_array=None, events=[], issued=[],
                               command_results=[], game_time=0.5 * t, game_over=t >= 4, destructables=None)

    def step(self, cmds):
        self.steps.append(list(cmds))
        return self.obs(len(self.steps))


def _play_cfg(tmp_path) -> dict:
    return {"map": MAP, "values": {}, "shaping_scale": 2000.0, "shaping": 0.5, "gamma": 0.99, "lam": 0.95, "chunk": 64,
            "max_steps": 10, "step_seconds": 0.5, "tie_break": 0.1, "tie_value": -0.5, "float_penalty": 0.5,
            "scenarios": ["late"], "scenario_share": 1.0, "late_states": [], "win_balance": 0.5, "pfsp_data": 1e-9,
            "late_capture": 1.0, "run_dir": str(tmp_path), "drill_states": str(tmp_path / "fortress-states.jsonl")}


def _play_drill(monkeypatch, tmp_path, opp: dict, train: bool, races=("human", "undead")):
    from warcraftsim.fullgame import play
    _Bot.made = []
    monkeypatch.setattr(play, "BCAgent", _Bot)
    if not (tmp_path / "fortress-states.jsonl").exists():
        _states_file(tmp_path, state())
    g = _PlayGame()
    ep = selfplay.play_one(g, g.obs(0), _play_cfg(tmp_path), {"orders": []}, list(races), 0, opp, None,
                           SimpleNamespace(put=lambda x: None), 0, train=train)
    return ep, g


def test_play_one_starts_a_training_drill(game_data, monkeypatch, tmp_path):
    """A training drill (opp["drill"]): the game starts from the fortress state at the race's stage (its siege placed at
    step 0, no side acting before step 2), untaxed though the run has a win balance, no target in the views, no
    capture of its state; the row says the drill and its counts."""
    opp = {"kind": "past", "name": "past:1", "path": "/x/1.pt", "drill": {"race": "human", "stage": "S0", "siege": True}}
    ep, g = _play_drill(monkeypatch, tmp_path, opp, True)
    assert ep["scenario"] == "drill" and ep["drill_stage"] == "S0" and 4 <= ep["drill_siege"] <= 6
    assert ep["drill_state"] == "fgself-286/1000@12.0" and ep["late_minute"] == 12.0 and "late_captured" not in ep
    assert "tb_x" not in ep and "balance_tax" not in ep and "z" not in ep
    first = g.steps[0]
    assert sum(isinstance(c, Place) and c.unit_type == "hmtm" and c.player == 0 for c in first) == ep["drill_siege"]
    assert all(c.hp_permille == 500 for c in first if isinstance(c, Place) and c.unit_type == "uzg2")
    assert all(b.view.z is None and b.view.mix_target == {} for b in _Bot.made)
    # no state fits the game (no orc state at all): a game from minute 0, no drill in its row
    opp = dict(opp, drill={"race": "orc", "stage": "S0", "siege": True})
    ep, g = _play_drill(monkeypatch, tmp_path, opp, True, races=("orc", "undead"))
    assert ep.get("scenario") != "drill" and "drill_stage" not in ep


def test_play_one_plays_a_drill_probe_game(game_data, monkeypatch, tmp_path):
    """A probe's drill game (evaluation): the cell's stage from the state, the siege in one game and none in its control,
    the rows' probe fields beside the drill's counts (probe.summary's halves)."""
    launch = {"cell": probe.parse_drills("human:S1")[0], "races": ["human", "undead"], "flip": 0, "ai": {"kind": "agents"}}
    rows = []
    for n in (0, 1):
        opp = {**probe.opponent({}), **probe.game(launch, n, {})}
        ep, g = _play_drill(monkeypatch, tmp_path, opp, False)
        rows.append(ep)
        assert ep["eval"] and ep["eval_key"] == "probe human:S1" and ep["probe_drill"] == "S1"
        assert ep["drill_stage"] == "S1" and ep["probe_siege"] == int(n == 0)
        assert (ep["drill_siege"] > 0) == (n == 0)
        assert sorted(c.hp_permille for c in g.steps[0] if isinstance(c, Place) and c.unit_type == "uzg2") == [
            800] * 4 + [1000]  # (S1: the towers as captured, in both games)
    assert launch["state"]["time"] == 1000  # (held by the launch: its control from the same state)
    got = probe.summary(rows)[0]
    assert got["plan"]["n"] == 1 and got["control"]["n"] == 1 and got["drill"] == "S1"
