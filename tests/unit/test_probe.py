"""The fortress probe (fullgame/probe.py; docs/proposals/loss-analysis-2026-11-28.md, "Recommended order" 1): its plans
buildable by the tech tree, the probe's cells in the evaluation worker's games (the plan side's race and target, the
undead without one, the control without either), its rows' read-out, and burst_prep's probe burst."""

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

from warcraftsim.fullgame import evalworker, probe, selfplay
from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame import modes as zmodes
from warcraftsim.fullgame import strategy as strat
from warcraftsim.fullgame import techtree

SCRIPTS = Path(__file__).parents[2] / "scripts"
SIEGE_PLANS = ("human-siege", "orc-siege", "nightelf-glaives")
HEURISTIC_TIER2 = ("human-knights", "orc-raiders", "nightelf-huntresses", "undead-fiends", "undead-gargoyles")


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
        strat.build_seconds()
    except Exception as e:  # noqa: BLE001 (the game's tables)
        pytest.skip(f"no game data: {e}")


def test_siege_plans_are_buildable_and_break_towers(game_data):
    """Each siege plan is its race's, makes its race's siege unit, every item after what it needs (techtree, a hero by its
    place) and a building that makes it, within the horizon, already consistent (strategy.consistent changes nothing),
    and in the training pool's form: narrow, its main army (narrow's food share rule) all its army units."""
    races = {"human-siege": "human", "orc-siege": "orc", "nightelf-glaives": "nightelf", "undead-antiair": "undead"}
    for name, race in races.items():
        st = probe.target(name)
        assert st["race"] == race and st["src"] == "probe" and st["narrow"] and st["probe"] == name
        assert probe.problems(st) == [], name
        assert strat.consistent(json.loads(json.dumps(st)))["t"] == st["t"], name
        p = probe.plan(name)
        assert sorted(probe.core(p)) == sorted(u for u, _ in p.army), name  # (every army unit a main one)
        assert all(u in st["t"] for u, _ in p.army) and all(h in st["t"] for h in p.heroes), name
        assert st["sig"] == f"{'+'.join(p.heroes)}|{'+'.join(sorted(u for u, _ in p.army))}"
        assert all(techtree.is_hero(c) or c[0] != "R" for c in st["t"]), name  # (narrow: no research it does not need)
        assert strat.horizon(st) == strat.HORIZON and max(st["t"].values()) < strat.HORIZON
    for name in SIEGE_PLANS:
        st = probe.target(name)
        assert any(c in st["t"] for c in probe.SIEGE[st["race"]]), name
        assert st["opp"] == "undead"
        siege = min(st["t"][c] for c in probe.SIEGE[st["race"]] if c in st["t"])
        assert 300 <= siege <= 540, (name, siege)  # (at ~5-9 minutes: the fortress stands by minute ~7)
    t = probe.target("human-siege")["t"]
    assert t["hkee"] < t["harm"] < t["hmtm"] and t["hbla"] < t["harm"]  # (keep and blacksmith, workshop, mortars)
    t = probe.target("orc-siege")["t"]
    assert t["ostr"] < t["ocat"] and t["ofor"] < t["ocat"] and t["obar"] < t["ocat"]  # (demolishers from the barracks)
    t = probe.target("nightelf-glaives")["t"]
    assert t["edob"] < t["ebal"] and t["eaom"] < t["ebal"]  # (tier 1: the hunter's hall and an ancient of war)
    assert t["etoa"] < t["Ekee"]  # (its second hero at the tree of ages)


def test_heuristic_plans_are_targets_too(game_data):
    """The hand-written player's tier-2 plans (heuristic.STRATEGIES) convert to targets: their heroes, their army's main
    units, buildable, the race's; an unknown name or another race's plan is refused by the cells."""
    from warcraftsim.fullgame.heuristic import STRATEGIES
    for name in HEURISTIC_TIER2:
        st = probe.target(name)
        pl = STRATEGIES[name]
        assert st["race"] == pl.race and probe.problems(st) == [], name
        assert all(h in st["t"] for h in pl.heroes), name
        assert set(probe.core(probe.plan(name))) <= set(st["t"]) and probe.core(probe.plan(name)), name
    assert probe.target("human-knights")["t"]["hcas"] < probe.target("human-knights")["t"]["hkni"]
    with pytest.raises(KeyError):
        probe.plan("human-nonsense")


def test_targets_are_copies(game_data):
    a = probe.target("human-siege")
    a["t"]["hmtm"] = 1.0
    assert probe.target("human-siege")["t"]["hmtm"] > 300  # (play_one's target() may change what it is given)


def test_a_slot_outside_the_pools_items_is_a_problem(game_data):
    st = probe.target("human-siege")
    items = [c for c in st["t"] if c != "hmtm"]
    assert probe.problems(st, items) == ["hmtm not among the pool's human item slots: the policy would not see it"]
    assert probe.problems(st, list(st["t"])) == []
    bad = {**st, "t": {**st["t"], "hmtm": st["t"]["harm"] - 10}}  # (a mortar team before its workshop)
    assert any("hmtm" in x and "harm" in x for x in probe.problems(bad))


def test_parse_cells():
    cells = probe.parse_cells("human:human-siege, orc:orc-siege:undead,undead:undead-antiair:ai-nightelf,")
    assert [c["cell"] for c in cells] == ["human:human-siege", "orc:orc-siege:undead", "undead:undead-antiair:ai-nightelf"]
    assert cells[0] == {"cell": "human:human-siege", "race": "human", "plan": "human-siege", "vs": "undead", "ai": False}
    assert cells[2]["vs"] == "nightelf" and cells[2]["ai"]
    assert probe.parse_cells("") == [] and probe.parse_cells(None) == []
    for bad in ("orc:human-siege", "human", "elf:human-siege", "human:human-siege:ai-elf", "human:nope"):
        with pytest.raises((ValueError, KeyError)):
            probe.parse_cells(bad)


# ---------------------------------------------------------------------------------------- the worker's games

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


def _cfg(tmp_path, spec: str, **extra) -> dict:
    (tmp_path / "vocab.json").write_text(json.dumps({"orders": []}))
    (tmp_path / "league_spec.json").write_text(json.dumps({"launch": [{"kind": "ai", "difficulty": "insane", "p": 1.0}],
                                                           "agents": []}))  # (the worker's: evalworker.main)
    return {"seed": "0/test", "start_update": 0, "video_every": 0.0, "actors": 1, "vocab": str(tmp_path / "vocab.json"),
            "run_dir": str(tmp_path), "slot": 0, "games_per_actor": 0, "learner_pid": os.getppid(),
            "races": ["human", "orc", "undead", "nightelf"], "mirror": False, "map": "(2)EchoIsles", "handicap": 100,
            "step_seconds": 0.5, "max_minutes": 1.0, "wait_floor_ms": 5, "scripted_reset": False, "native_obs": True,
            "games_per_process": 8, "agent_games_factor": 1, "avail_mask": False, "eval_ai": ["insane"],
            "eval_vs": 0.4, "eval_checkpoints": ["runs/x/checkpoints/0000000000000001.pt"], "eval_handicap": [0.25],
            "eval_handicap_share": 1.0, "eval_heuristic": 0.0, "probe_cells": probe.parse_cells(spec), "probe_vs": "",
            **extra}


def _games(tmp_path, monkeypatch, cfg: dict, n: int = 40) -> list[dict]:
    from warcraftsim.runtime import instance
    seen, stop = [], threading.Event()

    def play_one(g, obs, cfg_, vocab, races, side, opp, infer, out_q, wid, record=False, train=True, grpo=None):
        seen.append({"races": list(races), "side": side, "opp": dict(opp), "train": train,
                     "slots": [s.kind for s in g.setup.slots], "slot_races": [s.race for s in g.setup.slots],
                     "difficulty": g.setup.slots[1 - side].difficulty})
        if len(seen) >= n:
            stop.set()
        return {}

    monkeypatch.setattr(instance, "GameInstance", _Game)
    monkeypatch.setattr(selfplay, "play_one", play_one)
    monkeypatch.setattr(probe, "target", lambda name: {"race": probe.plan(name).race, "t": {}, "probe": name})
    selfplay.game_loop(0, 0, cfg, None, None, stop, None)
    return seen


def test_probe_games_give_the_plan_side_its_target_and_the_control_none(tmp_path, monkeypatch):
    """Every evaluation game is a cell's (no head to head, AI or handicap game though the run asks for them): the current
    policy's side the plan's race, the other undead played by the same policy (no tax, no target); of a launch's two
    games one has the plan as that side's target ("probe_target", the plan's), the other none (its control)."""
    spec = "human:human-siege,orc:orc-siege,nightelf:nightelf-glaives"
    seen = _games(tmp_path, monkeypatch, _cfg(tmp_path, spec))
    cells = {c["cell"]: c for c in probe.parse_cells(spec)}
    assert {s["opp"]["probe_cell"] for s in seen} == set(cells)  # (each cell drawn)
    for s in seen:
        o, cell = s["opp"], cells[s["opp"]["probe_cell"]]
        assert not s["train"] and s["slots"] == ["agent", "agent"]
        assert s["races"][s["side"]] == cell["race"] and s["races"][1 - s["side"]] == "undead" == s["slot_races"][1 - s["side"]]
        assert o["kind"] == "self" and o["name"] == "probe-vs:self" and "tax" not in o and "eval_handicap" not in o
        assert o["eval_tag"] == f"probe {cell['cell']}" and "eval_key" not in o and o["probe_vs"] == "self"
        if o["probe_plan"]:
            assert o["probe_plan"] == cell["plan"] and o["probe_target"]["probe"] == cell["plan"]
            assert o["probe_target"]["race"] == s["races"][s["side"]]
        else:
            assert "probe_target" not in o  # (the control: no target on either side)
    for a, b in zip(seen[::2], seen[1::2]):  # (a launch: the same cell and sides, the plan game and its control)
        assert a["opp"]["probe_cell"] == b["opp"]["probe_cell"] and a["races"] == b["races"] and a["side"] == b["side"]
        assert bool(a["opp"]["probe_plan"]) != bool(b["opp"]["probe_plan"])
    first = [bool(a["opp"]["probe_plan"]) for a in seen[::2]]
    assert any(first) and not all(first)  # (either first: the launch's draw)
    assert {s["side"] for s in seen} == {0, 1}


def test_probe_against_another_checkpoint_and_the_ai(tmp_path, monkeypatch):
    """--probe-vs: the undead is that checkpoint's (a past opponent by path); an ai-RACE cell plays the run's evaluation
    AI of that race (untaxed, the real game), its control too."""
    cfg = _cfg(tmp_path, "undead:undead-antiair:ai-nightelf", probe_vs="/x/runs/y/0000000000000002.pt",
               probe_vs_name="runs/y/0000000000000002.pt")
    seen = _games(tmp_path, monkeypatch, cfg, n=8)
    for s in seen:
        o = s["opp"]
        assert s["slots"][1 - s["side"]] == "ai" and s["difficulty"] == "insane"
        assert s["races"][s["side"]] == "undead" and s["races"][1 - s["side"]] == "nightelf"
        assert o["name"] == "script:ai-insane (real)" and o["probe_vs"] == "ai" and "tax" not in o
    cfg = _cfg(tmp_path, "human:human-siege", probe_vs="/x/runs/y/0000000000000002.pt",
               probe_vs_name="runs/y/0000000000000002.pt")
    for s in _games(tmp_path, monkeypatch, cfg, n=4):
        o = s["opp"]
        assert o["kind"] == "past" and o["path"] == "/x/runs/y/0000000000000002.pt"
        assert o["probe_vs"] == "runs/y/0000000000000002.pt"
        assert selfplay.policy_key({}, o, 1 - s["side"], s["side"]) == o["path"]
        assert selfplay.policy_key({}, o, s["side"], s["side"]) == "current"


def test_without_a_probe_the_evaluation_draws_as_before(tmp_path, monkeypatch):
    """No probe cells: the evaluation launches are the AI's and the head-to-head's as before (the same draws)."""
    seen = _games(tmp_path, monkeypatch, _cfg(tmp_path, "", eval_checkpoints=[]), n=6)
    assert all("probe_cell" not in s["opp"] and s["slots"][1 - s["side"]] == "ai" for s in seen)


def test_the_plan_sides_view_gets_the_target(game_data, tmp_path, monkeypatch):
    """play_one's probe_side_target: in a plan game the plan side's view reads the plan (the strategy block: its items made
    and when, no modes, the army mix) and the other side's nothing; a control game, none."""
    st = probe.target("orc-siege")
    items = sorted(st["t"]) + ["ogre", "otrb"]
    pool = {"slots": strat.SLOTS, "horizon": strat.HORIZON, "items": {"orc": items, "undead": ["usep"]}, "strategies": []}
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(pool))
    monkeypatch.setattr(fx, "ZDIM", strat.block_width(z_modes=0.15, z_mix=1))
    cfg = {"z_pool": str(path), "z_mix": 1, "step_seconds": 0.5}
    bots = {0: SimpleNamespace(view=SimpleNamespace(z=None)), 1: SimpleNamespace(view=SimpleNamespace(z=None))}
    opp = {"probe_cell": "orc:orc-siege", "probe_plan": "orc-siege", "probe_target": st}
    got = selfplay.probe_side_target(cfg, opp, bots, ["undead", "orc"], 1, {"orders": []})
    assert got is not None and got[1] == {} and got[2]["probe"] == "orc-siege" and got[0]["items"]["orc"] == items
    z = bots[1].view.z
    assert bots[0].view.z is None and len(z) == fx.ZDIM
    k = items.index("ocat")
    assert z[k] == 1.0 and z[strat.SLOTS + k] == pytest.approx(st["t"]["ocat"] / strat.HORIZON)
    assert z[items.index("ogre")] == 0.0 and z[strat.SLOTS + items.index("ogre")] == 1.0  # (not in the plan)
    assert not z[strat.ZDIM:strat.ZDIM + zmodes.MDIM].any()  # (no modes)
    mix = z[strat.ZDIM + zmodes.MDIM:]
    assert mix[k] == pytest.approx(5 / 17)  # (its army: 6 grunts, 6 headhunters, 5 demolishers)
    assert bots[1].view.mix_target["ocat"] == pytest.approx(5 / 17)
    control = {k_: v for k_, v in opp.items() if k_ != "probe_target"} | {"probe_plan": ""}
    assert selfplay.probe_side_target(cfg, control, bots, ["undead", "orc"], 1, {"orders": []}) is None
    with pytest.raises(ValueError):
        selfplay.probe_side_target({}, opp, bots, ["undead", "orc"], 1, {"orders": []})


def test_the_worker_reads_the_probe_from_run_json(tmp_path):
    run = tmp_path / "burst-p"
    run.mkdir()
    config = {"runs": "/home/someone/warcraftsim/runs", "map": "(2)EchoIsles", "eval_ai": "insane", "races": "all",
              "eval_checkpoints": "[]", "probe_plans": "human:human-siege,orc:orc-siege",
              "probe_vs": "/home/someone/warcraftsim/runs/fgself-1/checkpoints/0000000000000002.pt"}
    (run / "run.json").write_text(json.dumps({"config": config}))
    cfg, keys = evalworker.run_config(run, "tora-burst", 4, 0)
    assert [c["cell"] for c in cfg["probe_cells"]] == ["human:human-siege", "orc:orc-siege"] and keys == {}
    from warcraftsim import paths
    assert cfg["probe_vs"] == str(paths.REPO_ROOT / "runs/fgself-1/checkpoints/0000000000000002.pt")
    assert cfg["probe_vs_name"] == config["probe_vs"]
    config.pop("probe_plans")
    config.pop("probe_vs")
    (run / "run.json").write_text(json.dumps({"config": config}))
    cfg, _ = evalworker.run_config(run, "tora-burst", 4, 0)
    assert cfg["probe_cells"] == [] and cfg["probe_vs"] == ""
    rows = []
    infer = SimpleNamespace(nets=SimpleNamespace(version=7))
    evalworker.Rows(SimpleNamespace(put=rows.append), "h", {}, infer).put({"episode": {"eval_key": "probe human:human-siege"}})
    assert rows[0]["version"] == 7 and rows[0]["host"] == "h"


def test_probe_rows_are_never_rated():
    from warcraftsim.dashboard.ratings import players_of
    for row in ({"eval": True, "eval_key": "probe human:human-siege", "opponent": "probe-vs:self"},
                {"eval": True, "eval_key": "probe undead:undead-antiair:ai-nightelf", "opponent": "script:ai-insane (real)"},
                {"eval": True, "eval_key": "probe human:human-siege",
                 "opponent": "probe-vs:runs/fgself-269/averaged/ema-0000000026967686.pt"}):
        assert players_of(row, "burst-p", 0.0, current="fgself-276/26968815") is None


# -------------------------------------------------------------------------------------------------- the read-out

def _row(cell, plan, outcome, race="human", towers=6, siege=0, tier2=False, vs="self", minutes=20.0, z=None):
    built = {"hkee": 1} if tier2 else {}
    return {"eval": True, "eval_key": f"probe {cell}", "probe_cell": cell, "probe_plan": plan, "probe_vs": vs,
            "race": race, "opponent_race": "undead", "outcome": outcome, "game_time": 60.0 * minutes,
            "prod": {"trained": {"hfoo": 10, **({"hmtm": siege} if siege else {})}, "built": built, "heroes": 2},
            "opp_prod": {"built": {"uzg2": towers, "uzig": 8, "unp1": 1}, "trained": {"ugho": 20}},
            **({"z_t": z[0], "z_made": z[1]} if z else {})}


def test_summary_scores_each_cell_against_its_control():
    z = ({"hkee": 350, "harm": 445, "hmtm": 477, "Hamg": 120}, {"hkee": 360, "Hamg": 130, "hfoo": 100})
    rows = ([_row("human:human-siege", "human-siege", 1.0, siege=6, tier2=True, towers=4, z=z)] * 6
            + [_row("human:human-siege", "human-siege", -1.0, siege=2, z=z)] * 4
            + [_row("human:human-siege", "", -1.0, towers=8)] * 9 + [_row("human:human-siege", "", 0.0)]
            + [_row("human:human-knights", "", 1.0)] * 2 + [_row("human:human-knights", "human-knights", -1.0)] * 2
            + [{"eval": True, "eval_key": "current", "outcome": 1.0}])  # (no probe row: left out)
    got = {c["cell"]: c for c in probe.summary(rows)}
    assert list(got) == ["human:human-siege", "human:human-knights"]
    s = got["human:human-siege"]
    assert s["plan"]["n"] == 10 and s["plan"]["score"] == pytest.approx(0.6)
    assert s["plan"]["se"] == pytest.approx(math.sqrt(0.24 / 10))
    assert s["control"]["n"] == 10 and s["control"]["score"] == pytest.approx(0.05) and s["control"]["ties"] == 1
    assert s["diff"] == pytest.approx(0.55)
    assert s["diff_se"] == pytest.approx(math.sqrt(0.24 / 10 + s["control"]["se"] ** 2))
    assert s["plan"]["siege"] == pytest.approx(4.4) and s["plan"]["siege_games"] == pytest.approx(1.0)
    assert s["plan"]["tier"] == pytest.approx(1.6) and s["plan"]["towers"] == pytest.approx(0.6 * 4 + 0.4 * 6)
    assert s["control"]["siege"] == 0 and s["control"]["towers"] == pytest.approx(0.9 * 8 + 0.1 * 6)
    assert s["plan"]["opp_tier"] == pytest.approx(2.0) and s["plan"]["minutes"] == pytest.approx(20.0)
    assert s["plan"]["z_made"] == pytest.approx(0.5)  # (hkee and Hamg of 4)
    assert s["pooled"]["n"] == 12  # (both cells' controls: the same matchup, human against undead)
    text = probe.table(list(got.values()))
    assert "human:human-siege" in text and "+0.550" in text and "siege 4.4 (100%)" in text and "opp towers" in text


def test_ops_probe_reads_the_burst(tmp_path, capsys):
    ops = _script("ops")
    bd = tmp_path / "runs" / "burst-p"
    bd.mkdir(parents=True)
    rows = [_row("orc:orc-siege", "orc-siege", 1.0, race="orc"), _row("orc:orc-siege", "", -1.0, race="orc")]
    (bd / "episodes-remote.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (bd / "burst.json").write_text(json.dumps({"current": "x.pt", "evals": [], "probe": {"plans": "orc:orc-siege",
                                                                                          "vs": "current"}}))
    assert ops.main(["--root", str(tmp_path), "probe", "burst-p"]) == 0
    out = capsys.readouterr().out
    assert "probe rows 2" in out and "orc:orc-siege" in out and "1.000" in out and "0.000" in out


# ----------------------------------------------------------------------------------------------------- burst_prep

def _source(tmp_path: Path, pool_items: dict) -> Path:
    runs = tmp_path / "runs"
    src = runs / "fgself-9"
    (src / "checkpoints").mkdir(parents=True)
    (src / "vocab.json").write_text("{}")
    (src / "checkpoints" / "0000000054100000.pt").write_bytes(b"x")
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"items": pool_items, "strategies": []}))
    config = {"runs": str(runs), "map": "(2)EchoIsles", "eval_ai": "insane", "z_pool": str(pool), "eval_z_pool": str(pool),
              "eval_vs": "0.4", "eval_handicap": "0.25,0.5"}
    (src / "run.json").write_text(json.dumps({"config": config}))
    return runs


def test_burst_prep_makes_a_probe_burst(game_data, tmp_path, capsys):
    prep = _script("burst_prep")
    items = {r: [] for r in probe.RACES}
    for name in SIEGE_PLANS:
        st = probe.target(name)
        items[st["race"]] += list(st["t"])
    runs = _source(tmp_path, items)
    ck = str(runs / "fgself-9" / "checkpoints" / "0000000054100000.pt")
    spec = "human:human-siege,orc:orc-siege,nightelf:nightelf-glaives"
    assert prep.main(["burst-p", "fgself-9", ck, "--probe-plans", spec, "--runs", str(runs)]) == 0
    c = json.loads((runs / "burst-p" / "run.json").read_text())["config"]
    assert c["probe_plans"] == spec and "probe_vs" not in c and c["eval_vs"] == "0" and c["eval_handicap"] == ""
    assert c["eval_checkpoints"] == "[]" and c["eval_z"] == "0" and c["eval_heuristic"] == "0"
    b = json.loads((runs / "burst-p" / "burst.json").read_text())
    assert b["current"] == ck and b["probe"] == {"plans": spec, "vs": "current"}
    assert (runs / "burst-p" / "checkpoints" / "0000000054100000.pt").exists()
    cfg, _ = evalworker.run_config(runs / "burst-p", "tora-burst", 4, 0)  # (what the worker plays)
    assert [x["plan"] for x in cfg["probe_cells"]] == list(SIEGE_PLANS) and cfg["probe_vs"] == ""
    # a plan whose item the pool's slots lack (the policy would not see it): refused, nothing made
    runs2 = _source(tmp_path / "b", {**items, "human": [c for c in items["human"] if c != "hmtm"]})
    assert prep.main(["burst-q", "fgself-9", ck, "--probe-plans", "human:human-siege", "--runs", str(runs2)]) == 1
    assert "hmtm not among" in capsys.readouterr().out and not (runs2 / "burst-q").exists()
    # a plain burst as before: the evaluation checkpoints, no probe
    assert prep.main(["burst-r", "fgself-9", ck, ck, "--runs", str(runs)]) == 0
    c = json.loads((runs / "burst-r" / "run.json").read_text())["config"]
    assert "probe_plans" not in c and c["eval_vs"] == "0.4" and c["eval_handicap"] == "0.25"  # (the -25% rung alone)
    with pytest.raises(SystemExit):
        prep.main(["burst-s", "fgself-9", ck, "--runs", str(runs)])  # (no evaluation checkpoint, no probe)
