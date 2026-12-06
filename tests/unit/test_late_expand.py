"""The late second mine (fullgame/lateexpand.py; policy spec key "late_expand", selfplay --late-expand;
docs/proposals/fable-review-2026-12-05.md, R1), on the CPU: the spec's parsing and its problems, the side it is handed to,
the trigger on synthetic rows (the main under its share, the base safe, the bank, a worker, the natural free), the camp
first under the teacher's checks, the hall at people's spot (undead's haunt, night elf's tree), once a game, the dry main's
workers to the new mine and the harvest rewrite, the agent's hooks (the held units, the hall's cost from the step's budget,
the game's answers), each side alone, and nothing changed without the key or the flag."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("torch")

from warcraftsim import paths  # noqa: E402
from warcraftsim.fullgame import evalworker, featnative, macros, play, policyspec, selfplay  # noqa: E402
from warcraftsim.fullgame import features as fx  # noqa: E402
from warcraftsim.fullgame import lateexpand as le  # noqa: E402
from warcraftsim.fullgame.lateexpand import ATTACK, HARVEST, HAUNT, LateExpand  # noqa: E402
from warcraftsim.protocol import Build, ImmediateOrder, PointOrder, TargetOrder  # noqa: E402

ROOT = paths.REPO_ROOT
REAL = json.loads((ROOT / "tests" / "fixtures" / "vocab-fgself-296.json").read_text())
RACES = policyspec.RACES
ALL = {r: {"below": 0.3} for r in RACES}
S, W, H = fx.STRUCTURE, fx.WORKER, fx.HERO
START, MAIN, NAT = (-5184.0, 2944.0), (-5632, 3584), (-4864, -3200)  # (Echo Isles' left start, its main, its natural)
SPOT = (NAT[0] + 100, NAT[1] + 800)  # (macros.EXPAND_SPOTS: where people put the natural's hall)
ESTART, EMAIN, ENAT = (4800.0, 2944.0), (5248, 3584), (4352, -3200)
MAIN_ID, NAT_ID, EMAIN_ID, ENAT_ID = 50, 51, 150, 151
GOLD_WORKERS, IDLE, CHOPPER, HERO, ARMY = [10, 11, 12, 13, 14], 20, 21, 40, [30, 31, 32, 33, 34, 35]
KIT = {"human": ("htow", "hpea", "hfoo", "Hamg"), "orc": ("ogre", "opeo", "ogru", "Ofar"),
       "undead": ("unpl", "uaco", "ugho", "Udea"), "nightelf": ("etol", "ewsp", "earc", "Edem")}


def code(s: str) -> int:
    return int.from_bytes(s.encode(), "big")


def _script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unit(i: int, owner: int, x: float, y: float, typ: str, flags: int = 0, vis: int = 3, hp: int = 400,
          maxhp: int = 400, level: int = 0, order: int = 0, res: int = 0) -> np.ndarray:
    r = np.zeros(fx.ROW_COLS, np.int64)
    r[fx.C_ID], r[fx.C_TYPE], r[fx.C_OWNER], r[fx.C_X], r[fx.C_Y] = i, code(typ), owner, x, y
    r[fx.C_HP], r[fx.C_MAXHP], r[fx.C_FLAGS], r[fx.C_VIS], r[fx.C_HLEVEL] = hp, maxhp, flags, vis, level
    r[fx.C_ORDER], r[fx.C_RESOURCE] = order, res
    return r


def _rows(race="human", main=3000, camp=True, extra=(), drop=(), enemy_main=12500, nat=12500, nat_type="ngol",
          army_order=0, hero_hp=450):
    """Side 0 at Echo Isles' left start (its main holding `main` gold, its natural `nat`, the natural's camp), five gold
    workers at its main, an idle worker, a chopper, a hero and six army units at home; side 1 at the right start."""
    hall, worker, unit, hero = KIT[race]
    own_mine = {"undead": ("ugol", 0), "nightelf": ("egol", 0)}.get(race, ("ngol", 15))
    rows = [_unit(1, 0, *START, hall, S), _unit(MAIN_ID, own_mine[1], *MAIN, own_mine[0], S, res=main),
            _unit(NAT_ID, 15, *NAT, nat_type, S, res=nat)]
    rows += [_unit(u, 0, -5400, 3300 + 10 * k, worker, W, order=HARVEST) for k, u in enumerate(GOLD_WORKERS)]
    rows += [_unit(IDLE, 0, -5000, 2700, worker, W), _unit(CHOPPER, 0, -5800, 3000, worker, W, order=HARVEST)]
    rows += [_unit(u, 0, -4800, 2600 + 40 * k, unit, order=army_order) for k, u in enumerate(ARMY)]
    rows.append(_unit(HERO, 0, -4800, 2500, hero, H, hp=hero_hp, maxhp=450, level=1, order=army_order))
    if camp:
        rows += [_unit(60 + k, 12, NAT[0] + 100 + 100 * k, NAT[1] + 300, "nftt") for k in range(2)]
    rows += [_unit(101, 1, *ESTART, "ogre", S), _unit(EMAIN_ID, 15, *EMAIN, "ngol", S, res=enemy_main),
             _unit(ENAT_ID, 15, *ENAT, "ngol", S, res=12500)]
    rows += [_unit(110 + k, 1, 5000, 3300 + 10 * k, "opeo", W, order=HARVEST) for k in range(5)]
    rows += [_unit(130, 1, 4500, 2600, "ogru"), _unit(140, 1, 4500, 2500, "Obla", H, level=1)]
    rows = [r for r in rows if int(r[fx.C_ID]) not in drop]
    return np.stack(rows + list(extra))


class Bot:
    """What LateExpand reads of play.BCAgent: the step, the game second, the rows, the money, the view, the encoder."""

    def __init__(self, side=0, gold=1000, lumber=500, start=START):
        self.t, self.now, self.rows = 100, 1100.0, None
        self.side, self.gold, self.lumber = side, gold, lumber
        self.view = NS(start=start, step_seconds=0.5, lumber_now={CHOPPER} if side == 0 else set(), assign={},
                       mine_of={})
        self.enc = NS(costs=None, expand_via={})  # (no cost table: lateexpand.HALL_COST)
        self.trees, self.busy = {}, set()

    @property
    def me(self):
        return np.asarray([self.t, self.side, self.gold, self.lumber, 30, 60, 0])

    def committed(self, u):
        return u in self.busy


def _by_unit(cmds: list) -> list:
    return sorted(cmds, key=lambda c: c.unit)


def _look(rule, bot, rows, budget=None, dt=le.LOOK):
    """One look of the rule, `dt` steps (and half as many game seconds) after the last."""
    bot.t += dt
    bot.now += dt * 0.5
    bot.rows = rows
    return [c for c, _ in rule.step(bot, budget)]


@pytest.fixture(params=["native", "python"])
def natural_path(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(featnative, "lib", lambda: None)
    elif featnative.lib() is None:
        pytest.skip("no featnative library")
    return request.param


# ---- the spec's key -------------------------------------------------------------------------------------------------

def test_late_table_forms(tmp_path):
    assert policyspec.late_table({"below": 0.3}) == ALL
    assert policyspec.late_table(0.3) == ALL == policyspec.late_table("0.3") == policyspec.late_table(' {"below": 0.3}')
    per = {"undead": {"below": 0.25}, "orc": {"below": 0.2}}
    assert policyspec.late_table(per) == per  # (a race left out: no rule)
    f = tmp_path / "late.json"
    f.write_text(json.dumps({"undead": {"below": 0.25}}))
    assert policyspec.late_table(str(f)) == {"undead": {"below": 0.25}}
    for empty in (None, "", "0", "None", {}, 0, 0.0):
        assert policyspec.late_table(empty) is None, empty
    for bad, msg in (({"below": 0}, "strictly"), ({"below": 1.0}, "strictly"), ({"below": -0.2}, "strictly"),
                     ({"below": float("nan")}, "strictly"), ({"below": True}, "strictly"), ({"below": "x"}, "number"),
                     ({"above": 0.3}, "unknown keys"), ({"human": {"below": 0.3}, "below": 0.3}, "mixed"),
                     ({"human": 0.3}, "human"), ({"human": {}}, "needed"), ({"elf": {"below": 0.3}}, "unknown keys"),
                     ("lots", "a share"), ([0.3], "not list"), (1.5, "strictly")):
        with pytest.raises(ValueError, match=msg):
            policyspec.late_table(bad)


def test_load_a_spec_with_the_rule_and_its_problems(tmp_path):
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    p = tmp_path / "specs" / "late.json"
    p.parent.mkdir()
    p.write_text(json.dumps({"base": str(ck), "late_expand": {"below": 0.3}}))
    sp = policyspec.load(p)
    assert sp["late_expand"] == ALL and policyspec.problems(sp, REAL) == []  # (every race's hall in the real vocabulary)
    small = {"types": [], "current_orders": [], "upgrades": [], "orders": [[code("htow"), fx.POINT], [code("ugol"), fx.POINT]]}
    assert policyspec.problems(sp, small) == [  # (undead's haunt is a unit-target order, not a point's)
        "late: late_expand nightelf: no etol order class in the vocabulary (the hall's cost)",
        "late: late_expand orc: no ogre order class in the vocabulary (the hall's cost)",
        "late: late_expand undead: no ugol order class in the vocabulary (the hall's cost)"]
    p.write_text(json.dumps({"base": str(ck)}))
    assert policyspec.load(p)["late_expand"] is None
    p.write_text(json.dumps({"base": str(ck), "late_expand": {"below": 2}}))
    with pytest.raises(ValueError, match="late_expand"):
        policyspec.load(p)


def test_the_spec_file_is_the_control_with_the_rule(tmp_path):
    base = tmp_path / "runs" / "fgself-291" / "averaged" / "ema-0000000026968463.pt"
    base.parent.mkdir(parents=True)
    base.write_bytes(b"x")
    control = json.loads((ROOT / "docs" / "specs" / "291ema-heropick2.json").read_text())
    raw = json.loads((ROOT / "docs" / "specs" / "291ema-heropick2-lateexpand.json").read_text())
    assert {k: v for k, v in raw.items() if k not in ("late_expand", "note")} == \
        {k: v for k, v in control.items() if k != "note"}
    sp = policyspec.load(ROOT / "docs" / "specs" / "291ema-heropick2-lateexpand.json", root=tmp_path)
    assert sp["base"] == str(base) and sp["hero_picks"] == policyspec.hero_picks("best-2026-12-02")
    assert sp["late_expand"] == ALL and policyspec.problems(sp, REAL) == []


def test_side_late_follows_the_spec_and_the_run():
    keys = {0: "current", 1: "runs/fgself-291/averaged/ema-0000000026968463.pt"}
    cfg = {"late_expand": ALL}
    assert policyspec.side_late(cfg, {}, keys, 0, train=True) is ALL
    assert policyspec.side_late(cfg, {}, keys, 1, train=True) is ALL  # (every agent side of a training game)
    assert policyspec.side_late(cfg, {}, keys, 0, train=False) is ALL  # (the run's current policy in evaluation)
    assert policyspec.side_late(cfg, {}, keys, 1, train=False) is None  # (another policy in evaluation: none)
    assert policyspec.side_late({}, {}, keys, 0, train=True) is None  # (no flag: as before)
    spec = {"late_expand": {"orc": {"below": 0.2}}}
    assert policyspec.side_late(cfg, {1: spec}, keys, 1, train=False) is spec["late_expand"]
    assert policyspec.side_late(cfg, {1: {"late_expand": None}}, keys, 1, train=True) is None  # (a spec without: none)


# ---- the trigger ------------------------------------------------------------------------------------------------------

CX, CY = float(NAT[0] + 150), float(NAT[1] + 300)  # (the camp's middle: its two creeps')
GROUP = ARMY + [HERO]  # (the rows' order)
RAID = _unit(190, 1, -5000, 2700, "ogru", vis=1)  # (an enemy army unit side 0 sees, by its hall)


def _moved(rows: np.ndarray, ids, dx: float, dy: float) -> np.ndarray:
    rows = rows.copy()
    sel = np.isin(rows[:, fx.C_ID], list(ids))
    rows[sel, fx.C_X] += dx
    rows[sel, fx.C_Y] += dy
    return rows


def test_the_trigger_at_the_share_of_a_full_mine(natural_path):
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    assert _look(rule, bot, _rows(main=3800)) == [] and rule.asked is None and rule.low_at is None  # (3,800: above 30%)
    out = _look(rule, bot, _rows(main=3700))
    assert rule.asked == rule.low_at == bot.now and rule.main_left == 3700 and rule.camp is True
    assert rule.main == (MAIN_ID, float(MAIN[0]), float(MAIN[1])) and rule.nat == (NAT_ID, float(NAT[0]), float(NAT[1]))
    assert _by_unit(out) == [PointOrder(u, ATTACK, CX, CY) for u in GROUP]  # (the camp first)
    # on a map with half mines (echofast2's): its own full mine
    half, hb = LateExpand(0, "human", 0.3, mine_full=6250.0), Bot()
    assert _look(half, hb, _rows(main=1900)) == [] and half.asked is None
    assert _look(half, hb, _rows(main=1800)) and half.asked is not None
    # the main mined out (gone from the rows): empty
    gone = LateExpand(0, "human", 0.3)
    _look(gone, Bot(), _rows(drop=(MAIN_ID,)))
    assert gone.asked is not None and gone.main_left == 0.0 and gone.main == (None, START[0], START[1])


def test_a_haunted_or_entangled_mine_before_the_plain_one_under_it():
    """A haunting or an entangling leaves the plain mine hidden under it with its gold of then (engine-notes): the main's
    gold and id, and the natural's new mine, are the haunted or entangled one's (burst-aa took the plain one)."""
    stale = _unit(52, 15, *MAIN, "ngol", S, res=12500)
    for race in ("undead", "nightelf"):
        rows = _rows(race, extra=[stale])
        assert int(le.main_mine(rows, START)[fx.C_ID]) == MAIN_ID and le.mine_gold(rows, *MAIN) == 3000.0
        rows = _rows(race, extra=[stale])[::-1]  # (whatever the rows' order)
        assert int(le.main_mine(rows, START)[fx.C_ID]) == MAIN_ID
        rule = LateExpand(0, race, 0.3)
        _look(rule, Bot(), _rows(race, extra=[stale]))
        assert rule.asked is not None and rule.main_left == 3000 and rule.main[0] == MAIN_ID
    held = _rows("undead", extra=[stale])
    held[held[:, fx.C_ID] == MAIN_ID, fx.C_RESOURCE] = 0  # (a haunted mine that reads no gold: the plain one's)
    assert le.mine_gold(held, *MAIN) == 12500.0
    assert le.mine_gold(_rows(), *NAT) == 12500.0 and le.mine_gold(_rows(drop=(NAT_ID,)), *NAT) == 0.0


def test_the_trigger_waits_for_a_safe_base_the_bank_and_a_worker():
    def asked(rows, bot=None, race="human"):
        rule = LateExpand(0, race, 0.3)
        _look(rule, bot or Bot(), rows)
        return rule.asked is not None
    assert asked(_rows())
    assert not asked(_rows(extra=[RAID]))
    assert asked(_rows(extra=[_unit(190, 1, -5000, 2700, "ogru", vis=2)]))  # (one it does not see: safe)
    assert asked(_rows(extra=[_unit(190, 1, -5000, 2700, "opeo", W, vis=1)]))  # (a worker: no attack)
    assert not asked(_rows(), Bot(gold=380)) and not asked(_rows(), Bot(lumber=200))  # (the hall: 385 and 205)
    assert asked(_rows(race="undead"), Bot(gold=260, lumber=220), "undead")  # (the haunt: 255 and 220)
    no_workers = _rows(drop=(*GOLD_WORKERS, IDLE, CHOPPER))
    assert not asked(no_workers)
    hidden = _rows(drop=(IDLE, CHOPPER))  # (all five inside the mine: none to send)
    hidden[np.isin(hidden[:, fx.C_ID], GOLD_WORKERS), fx.C_FLAGS] |= le.HIDDEN
    assert not asked(hidden)
    walking = _rows()  # (a worker on its way to build a hall already)
    walking[walking[:, fx.C_ID] == IDLE, fx.C_ORDER] = code("htow")
    assert not asked(walking)
    assert not asked(_rows(race="undead", nat_type="ugol"), Bot(), "undead")  # (a haunted natural: none to haunt)


def test_with_the_camp_standing_only_a_group_clearly_stronger_and_out_of_a_fight():
    def asked(rows):
        rule = LateExpand(0, "human", 0.3)
        out = _look(rule, Bot(), rows)
        assert (rule.asked is not None) == bool(out) and (rule.low_at is not None)
        return rule.asked is not None
    assert asked(_rows())
    assert not asked(_rows(drop=ARMY))  # (a hero alone)
    assert not asked(_rows(drop=ARMY[2:]))  # (a hero and two: under CAMP_MARGIN times the camp)
    assert not asked(_rows(hero_hp=260))  # (a hero at 58%: under teacher.CREEP_HP)
    assert not asked(_rows(drop=(HERO,)))  # (no hero)
    assert asked(_rows(hero_hp=280))
    far = _moved(_rows(), GROUP, 3000, -300)  # (the group out in the field, the base far behind it)
    assert asked(far)
    assert not asked(np.concatenate([far, [_unit(191, 1, -1800, 1000, "ogru", vis=1)]]))  # (in a fight there)
    assert asked(_rows(camp=False, drop=(HERO, *ARMY)))  # (no camp: no army needed)


def test_a_natural_taken_by_the_side_itself_or_the_other():
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    mine = _rows(extra=[_unit(70, 0, *SPOT, "htow", S)])
    assert _look(rule, bot, mine) == [] and rule.asked is None and rule.had == bot.now  # (its own: never fires)
    assert _look(rule, bot, _rows()) == [] and rule.asked is None  # (not even once that hall is gone)
    assert rule.report()["had"] == rule.had and rule.report()["asked"] is None
    other = LateExpand(0, "human", 0.3)
    theirs = _rows(extra=[_unit(70, 1, *SPOT, "ogre", S)])
    assert _look(other, bot, theirs) == [] and other.asked is None and other.had is None  # (the other side's: waits)
    assert _look(other, bot, _rows()) and other.asked is not None
    # a frame of its own going up there (the policy's, which the camp kills 2 s later in burst-aa): it waits, no hall
    frame = LateExpand(0, "human", 0.3)
    assert _look(frame, bot, _rows(extra=[_unit(70, 0, *SPOT, "htow", S | fx.CONSTRUCTING)])) == []
    assert frame.asked is None and frame.had is None and frame.hall_started is None
    assert _look(frame, bot, _rows()) and frame.asked is not None and frame.hall is None


# ---- the camp ---------------------------------------------------------------------------------------------------------

def test_the_camp_the_group_held_and_the_money_kept(natural_path):
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    budget = [1000, 500]
    out = _look(rule, bot, _rows(), budget)
    assert _by_unit(out) == [PointOrder(u, ATTACK, CX, CY) for u in GROUP]  # (the hero and the army near it)
    assert rule.held == frozenset(GROUP) and rule.camp_orders == 7 and rule.camp_first == bot.now and rule.camp_tries == 1
    assert budget == [615, 295] and bot.view.late_kept == (0, 385, 205)  # (the hall's money kept from the policy)
    budget = [700, 400]  # (between looks: held, the money kept)
    assert _look(rule, bot, _rows(), budget, dt=1) == [] and rule.held == frozenset(GROUP) and budget == [315, 195]
    # attack-moving there: not again (a repeat restarts the swing); stopped: again only RESEND seconds after the last
    assert _look(rule, bot, _rows(army_order=ATTACK)) == [] and rule.held == frozenset(GROUP)
    stopped = _rows(army_order=ATTACK)
    stopped[stopped[:, fx.C_ID] == ARMY[0], fx.C_ORDER] = 0
    assert _look(rule, bot, stopped) == []
    assert _look(rule, bot, stopped, dt=2 * int(le.RESEND)) == [PointOrder(ARMY[0], ATTACK, CX, CY)]
    # the group fixed: a unit far behind it stays held; one that joins later is the policy's
    behind = np.concatenate([_moved(_rows(army_order=ATTACK), [ARMY[5]], -3000, 0),
                             [_unit(36, 0, -4800, 2600, "hfoo")]])
    assert _look(rule, bot, behind) == [] and rule.held == frozenset(GROUP)
    # the camp falls: cleared by the army, the hall's order at once from the kept money (taken once)
    budget = [1000, 500]
    out = _look(rule, bot, _rows(camp=False), budget)
    assert rule.camp_cleared and rule.camp_end == "cleared" and out == [Build(IDLE, code("htow"), *SPOT)]
    assert budget == [615, 295] and not rule.keeping and bot.view.late_kept is None and rule.held == frozenset({IDLE})
    r = rule.report()
    assert r["camp_tries"] == 1 and r["camp_orders"] == 8 and r["camp_end"] == "cleared" and r["hall_orders"] == 1
    assert r["held_s"] == r["kept_s"] == pytest.approx(rule._last_now - rule.camp_first)


@pytest.mark.parametrize("why", ["hero", "base", "weak", "time", "taken", "enemy"])
def test_a_try_given_up(why):
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    far = lambda rows: _moved(rows, GROUP, 3000, -300)  # noqa: E731  (the group in the field, the base far behind)
    start = far(_rows()) if why == "enemy" else _rows()
    assert len(_look(rule, bot, start, [1000, 500])) == 7 and rule.keeping
    rows, dt = {"hero": (_rows(hero_hp=120), le.LOOK), "base": (_rows(extra=[RAID]), le.LOOK),
                "weak": (_rows(drop=ARMY), le.LOOK), "time": (_rows(), 2 * int(le.CAMP_WINDOW) + 2),
                "taken": (_rows(extra=[_unit(70, 1, *SPOT, "ogre", S | fx.CONSTRUCTING)]), le.LOOK),
                "enemy": (np.concatenate([far(_rows()), [_unit(191, 1, -1800, 1000, "ogru", vis=1)]]), le.LOOK)}[why]
    budget = [1000, 500]
    assert _look(rule, bot, rows, budget, dt=dt) == [] and rule.camp_end == why
    assert rule.held == frozenset() and not rule.keeping and budget == [1000, 500] and bot.view.late_kept is None
    assert rule.retry_at == bot.now + le.RETRY_AFTER and rule.report()["camp_end"] == why


def test_two_tries_a_game_then_the_camp_must_fall_otherwise():
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    assert len(_look(rule, bot, _rows())) == 7
    assert _look(rule, bot, _rows(hero_hp=120)) == [] and rule.camp_end == "hero"
    assert _look(rule, bot, _rows(), dt=2 * int(le.RETRY_AFTER) - 8) == [] and rule.camp_tries == 1  # (not yet)
    assert len(_look(rule, bot, _rows(), dt=8)) == 7 and rule.camp_tries == 2 and rule.keeping
    asked = rule.asked
    assert _look(rule, bot, _rows(), dt=2 * int(le.CAMP_WINDOW) + 2) == [] and rule.camp_end == "time"
    assert _look(rule, bot, _rows(), dt=2 * int(le.RETRY_AFTER) + 2) == [] and rule.camp_tries == 2  # (no third)
    assert rule.held == frozenset() and not rule.keeping and rule.asked == asked
    out = _look(rule, bot, _rows(camp=False))  # (the camp falls otherwise: not the army's; the hall from the bank)
    assert out == [Build(IDLE, code("htow"), *SPOT)] and not rule.camp_cleared and rule.camp_orders == 14


# ---- the hall -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("race", ["human", "orc", "undead", "nightelf"])
def test_the_hall_by_race(race, natural_path):
    rule, bot = LateExpand(0, race, 0.3), Bot()
    budget = [1000, 500]
    out = _look(rule, bot, _rows(race, camp=False), budget)
    g, l = le.HALL_COST[race]
    assert budget == [1000 - g, 500 - l]  # (its cost from the step's money, before the policy's paid orders)
    if race == "undead":
        assert out == [TargetOrder(IDLE, HAUNT, NAT_ID)]  # (an acolyte haunts the mine)
    else:
        assert out == [Build(IDLE, code(KIT[race][0]), *SPOT)]
    assert rule.held == frozenset({IDLE}) and rule.hall_orders == 1 and rule.camp is False and not rule.keeping


def test_the_builder_and_the_steps_money():
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    bot.busy = {IDLE}  # (kept by the agent: on its way to buy, say)
    assert _look(rule, bot, _rows(camp=False)) == [Build(CHOPPER, code("htow"), *SPOT)]  # (then a chopper)
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    assert _look(rule, bot, _rows(camp=False, drop=(IDLE, CHOPPER))) == [Build(GOLD_WORKERS[0], code("htow"), *SPOT)]
    # no camp: nothing kept; the policy's orders of the step spent the money: the hall waits for a bank that covers it
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    budget = [300, 500]
    assert _look(rule, bot, _rows(camp=False), budget) == [] and rule.asked is not None and rule.hall_orders == 0
    assert budget == [300, 500] and not rule.keeping
    assert _look(rule, bot, _rows(camp=False), [400, 500]) == [Build(IDLE, code("htow"), *SPOT)]
    # the encoder's cost table (the map's): the order class's cost
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    bot.enc = NS(costs=np.asarray([[0, 0, 0], [190, 100, 0]]), expand_via={"human": 1})
    budget = [1000, 500]
    assert _look(rule, bot, _rows(camp=False), budget) and budget == [810, 400]


def test_the_money_after_the_camp_is_kept_a_short_while_at_most():
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    assert len(_look(rule, bot, _rows())) == 7
    nobody = dict(camp=False, drop=(*GOLD_WORKERS, IDLE, CHOPPER))  # (no worker to build it just then)
    assert _look(rule, bot, _rows(**nobody)) == [] and rule.camp_cleared and rule.keeping
    assert _look(rule, bot, _rows(**nobody), dt=2 * int(le.HALL_HOLD) - 2) == [] and rule.keeping
    assert _look(rule, bot, _rows(**nobody), dt=4) == [] and not rule.keeping  # (HALL_HOLD over: the money free)
    assert _look(rule, bot, _rows(camp=False)) == [Build(IDLE, code("htow"), *SPOT)]  # (the bank again)


def test_once_a_game_the_hall_then_the_workers(natural_path):
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    bot.view.mine_of.update({u: MAIN_ID for u in GOLD_WORKERS})
    bot.view.assign.update({u: "gold" for u in GOLD_WORKERS} | {CHOPPER: "lumber"})
    out = _look(rule, bot, _rows(camp=False))
    rule.results(out, [True])
    assert _look(rule, bot, _rows(camp=False)) == []  # (its builder on its way: no second order)
    frame = _unit(70, 0, *SPOT, "htow", S | fx.CONSTRUCTING)
    assert _look(rule, bot, _rows(camp=False, extra=[frame])) == [] and rule.hall == 70
    assert rule.hall_started == bot.now and rule.hall_done is None
    done = _unit(70, 0, *SPOT, "htow", S)
    out = _by_unit(_look(rule, bot, _rows(camp=False, extra=[done])))
    assert rule.hall_done == bot.now and rule.new_mine == NAT_ID and rule.moved_to == (MAIN_ID, NAT_ID)
    assert out == [TargetOrder(u, HARVEST, NAT_ID) for u in GOLD_WORKERS]  # (the main's five; not the chopper)
    assert rule.held == frozenset(GOLD_WORKERS)
    rule.results(out, [True, True, True, False, True])  # (one refused: inside the mine, say)
    assert rule.moved == {10, 11, 12, 14}
    out = _look(rule, bot, _rows(camp=False, extra=[done]))
    assert out == [TargetOrder(13, HARVEST, NAT_ID)]  # (the one left, again)
    rule.results(out, [True])
    assert _look(rule, bot, _rows(camp=False, extra=[done])) == []  # (five moved: no more)
    # the second mine's gold, at the looks
    _look(rule, bot, _rows(camp=False, extra=[done], nat=11000), dt=le.LATE_LOOK)
    r = rule.report()
    assert r["asked"] is not None and r["camp"] is False and r["hall_orders"] == 1 and r["workers_moved"] == 5
    assert r["hall_started"] is not None and r["hall_done"] is not None and r["gold_second"] == 1500
    assert r["camp_tries"] == 0 and r["held_s"] == 0 and r["kept_s"] == 0
    # never again: a second ask, a second hall
    assert rule.asked == r["asked"] and rule.hall_orders == 1
    # the hall falls: lost, no more rewrite, the rule done
    _look(rule, bot, _rows(camp=False, nat=10500), dt=le.LATE_LOOK)
    assert rule.hall_lost is not None and rule.moved_to is None and rule.done and rule.report()["gold_second"] == 2000
    assert _look(rule, bot, _rows(camp=False), dt=le.LATE_LOOK) == [] and rule.report()["hall_lost"] == rule.hall_lost


def test_only_the_rules_own_hall_counts():
    """burst-aa: hall_started with no hall order of the rule's, then lost 2 s later (a frame of the policy's at the
    natural, killed by the camp). The rule's hall is one of the race's type near the spot that was not there at its order."""
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    beside = _unit(75, 0, SPOT[0], SPOT[1] + 300, "htow", S | fx.CONSTRUCTING)  # (the policy's, 1,100 from the mine)
    out = _look(rule, bot, _rows(camp=False, extra=[beside]))
    assert out == [Build(IDLE, code("htow"), *SPOT)] and rule._pre == {75}
    rule.results(out, [True])
    assert _look(rule, bot, _rows(camp=False, extra=[beside])) == [] and rule.hall is None and rule.hall_started is None
    assert _look(rule, bot, _rows(camp=False)) == [] and rule.hall is None and rule.hall_lost is None  # (it fell)
    keep = _unit(76, 0, *SPOT, "hkee", S)  # (another type: not the rule's)
    assert _look(rule, bot, _rows(camp=False, extra=[keep])) == [] and rule.hall is None
    mine = _unit(77, 0, SPOT[0] + 200, SPOT[1], "htow", S | fx.CONSTRUCTING)  # (placed off the spot by the harness)
    assert _look(rule, bot, _rows(camp=False, extra=[mine])) == [] and rule.hall == 77 and rule.hall_started == bot.now


def test_a_hall_of_the_policys_own_after_the_ask_gets_the_workers():
    """burst-aa: undead sides haunted the natural themselves as the rule's army cleared its camp (no order of the
    rule's): the workers' step serves that mine, reported apart from the rule's own hall."""
    rule, bot = LateExpand(0, "undead", 0.3), Bot()
    assert len(_look(rule, bot, _rows("undead"))) == 7
    stale = _unit(NAT_ID, 15, *NAT, "ngol", S, res=12500)
    rows = lambda h: _rows("undead", camp=False, drop=(NAT_ID,), extra=[stale, h])  # noqa: E731
    frame = _unit(71, 0, *NAT, "ugol", S | fx.CONSTRUCTING, res=12500)
    assert _look(rule, bot, rows(frame)) == [] and rule.camp_cleared and rule.hall is None and rule.hall_orders == 0
    out = _look(rule, bot, rows(_unit(71, 0, *NAT, "ugol", S, res=12500)))
    assert rule.hall == 71 and rule.adopted and not rule.keeping and bot.view.late_kept is None
    assert _by_unit(out) == [TargetOrder(u, HARVEST, 71) for u in GOLD_WORKERS]
    r = rule.report()
    assert r["policy_hall"] == bot.now and r["hall_done"] is None and r["hall_started"] is None and r["hall_orders"] == 0


def test_a_refused_hall_is_tried_again_three_times_at_most():
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    for k in range(le.HALL_TRIES):
        out = _look(rule, bot, _rows(camp=False))
        assert out == [Build(IDLE, code("htow"), *SPOT)]
        rule.results(out, [False])
    assert _look(rule, bot, _rows(camp=False)) == [] and rule.hall_orders == 3 and rule.hall_refused == 3 and rule.done
    # one taken whose frame never came (the builder killed): again after HALL_WAIT
    rule, bot = LateExpand(0, "human", 0.3), Bot()
    rule.results(_look(rule, bot, _rows(camp=False)), [True])
    assert _look(rule, bot, _rows(camp=False), dt=int(2 * le.HALL_WAIT) - 8) == []
    assert _look(rule, bot, _rows(camp=False), dt=8) == [Build(IDLE, code("htow"), *SPOT)] and rule.hall_orders == 2


# ---- the new mine and its workers ----------------------------------------------------------------------------------

def test_undead_haunts_and_moves_its_acolytes():
    """burst-aa: three undead halls done, no worker moved and no gold: the plain mine hidden under the haunted one was
    taken for the new mine (no undead acolyte mines it), and under the main's too."""
    stale_main, stale_nat = _unit(52, 15, *MAIN, "ngol", S, res=12500), _unit(NAT_ID, 15, *NAT, "ngol", S, res=12500)
    rule, bot = LateExpand(0, "undead", 0.3), Bot()
    assert _look(rule, bot, _rows("undead", camp=False, extra=[stale_main])) == [TargetOrder(IDLE, HAUNT, NAT_ID)]
    assert rule.main[0] == MAIN_ID
    haunted = _unit(71, 0, *NAT, "ugol", S | fx.CONSTRUCTING, res=12500)
    rows = lambda h, nat=None: _rows("undead", camp=False, drop=(NAT_ID,), extra=[stale_main, stale_nat, h])  # noqa: E731
    assert _look(rule, bot, rows(haunted)) == [] and rule.hall == 71
    haunted = _unit(71, 0, *NAT, "ugol", S, res=12500)
    out = _look(rule, bot, rows(haunted))
    assert rule.new_mine == 71 and rule.moved_to == (MAIN_ID, 71) and rule.gold0 == 12500
    assert _by_unit(out) == [TargetOrder(u, HARVEST, 71) for u in GOLD_WORKERS]  # (its harvesting acolytes by the main)
    rule.results(out, [True] * 5)
    _look(rule, bot, rows(_unit(71, 0, *NAT, "ugol", S, res=11800)), dt=le.LATE_LOOK)
    assert rule.report()["workers_moved"] == 5 and rule.report()["gold_second"] == 700


def test_night_elf_waits_for_the_entangled_mine_and_takes_its_wisps_when_the_main_is_gone():
    rule, bot = LateExpand(0, "nightelf", 0.3), Bot()
    assert _look(rule, bot, _rows("nightelf", camp=False)) == [Build(IDLE, code("etol"), *SPOT)]
    tree = _unit(72, 0, *SPOT, "etol", S)
    assert _look(rule, bot, _rows("nightelf", camp=False, extra=[tree])) == []  # (done, the mine not yet entangled)
    assert rule.hall_done is not None and rule.new_mine is None and rule.moved_to is None
    tangled = _unit(73, 0, *NAT, "egol", S, res=12500)
    inside = dict(camp=False, extra=[tree, tangled, _unit(NAT_ID, 15, *NAT, "ngol", S, res=12500)])
    rows = _rows("nightelf", drop=(NAT_ID, IDLE), **inside)
    rows[np.isin(rows[:, fx.C_ID], GOLD_WORKERS), fx.C_FLAGS] |= le.HIDDEN | le.LOADED  # (the main's wisps inside it)
    assert _look(rule, bot, rows) == [] and rule.new_mine == 73 and rule.moved_to == (MAIN_ID, 73)
    assert _look(rule, bot, rows, dt=2 * int(le.MOVE_FOR) + 2) == [] and rule.main_gone is None
    # the main mined out: its wisps out, idle by it, sent to the new mine (MOVE_AFTER_DRY)
    out_now = _rows("nightelf", drop=(NAT_ID, IDLE, MAIN_ID), **inside)
    out_now[np.isin(out_now[:, fx.C_ID], GOLD_WORKERS), fx.C_ORDER] = 0
    out = _look(rule, bot, out_now, dt=le.LATE_LOOK)
    assert rule.main_gone is not None and _by_unit(out) == [TargetOrder(u, HARVEST, 73) for u in GOLD_WORKERS]
    rule.results(out, [True] * 5)
    assert _look(rule, bot, out_now, dt=le.LATE_LOOK) == [] and len(rule.moved) == 5


# ---- each side alone ----------------------------------------------------------------------------------------------

def test_each_side_alone():
    """Side 0's rule orders side 0's units and reads its own main; side 1's main is full, its rule does nothing."""
    rows = _rows(camp=False)
    a, b = LateExpand(0, "human", 0.3), LateExpand(1, "orc", 0.3)
    ba, bb = Bot(0), Bot(1, start=ESTART)
    out_a, out_b = _look(a, ba, rows), _look(b, bb, rows)
    assert out_a and out_b == [] and b.asked is None
    owner = dict(zip(rows[:, fx.C_ID].tolist(), rows[:, fx.C_OWNER].tolist()))
    assert all(owner[c.unit] == 0 for c in out_a)
    # side 1's main low too: its own natural, its own units; side 0's state untouched
    rows = _rows(camp=False, enemy_main=1000)
    out_b = _look(b, bb, rows)
    assert out_b == [Build(110, code("ogre"), ENAT[0] - 300, ENAT[1] + 700)]  # (macros.EXPAND_SPOTS' right side)
    assert b.nat == (ENAT_ID, float(ENAT[0]), float(ENAT[1])) and a.nat == (NAT_ID, float(NAT[0]), float(NAT[1]))
    assert a.hall_orders == 1 and b.hall_orders == 1
    # with the camps standing: side 0's group alone goes to side 0's camp
    c = LateExpand(0, "human", 0.3)
    assert {o.unit for o in _look(c, Bot(0), _rows(enemy_main=1000))} == set(GROUP)


# ---- the agent's hooks (play.BCAgent) ------------------------------------------------------------------------------

AVOCAB = {"types": [code(c) for c in ("htow", "hpea", "hbar", "hfoo", "Hamg", "ngol", "ogre", "opeo", "ogru", "Obla",
                                      "nftt")],
          "current_orders": [], "upgrades": [],
          "orders": [[fx.HARVEST, fx.UNIT], [code("hfoo"), fx.IMMEDIATE], [code("htow"), fx.POINT],
                     [code("ugol"), fx.UNIT], [fx.MOVE, fx.POINT], [ATTACK, fx.POINT]]}
A_HARV, A_HFOO, A_HTOW, A_UGOL, A_MOVE, A_ATTACK = range(1, 7)


def _agent(rows, rule=None, gold=500, lumber=300, t=100):
    bot = play.BCAgent(None, AVOCAB, 0, None)
    costs = np.zeros((len(AVOCAB["orders"]) + 1, 3), np.int64)
    costs[A_HFOO], costs[A_HTOW], costs[A_UGOL] = (135, 0, 2), (385, 205, 0), (255, 220, 0)
    bot.enc = fx.Encoder(AVOCAB, costs)
    bot.view = bot.enc.view(0, 1.0, [0, 1])
    bot.view.start = START
    bot.trees, bot.building_since = {}, {}
    if rule is not None:
        bot.view.late_expand = rule
    return _observe(bot, rows, gold, lumber, t)


def _observe(bot, rows, gold=500, lumber=300, t=100):
    bot.t, bot.now, bot.rows = t, 1000.0 + t * 0.5, rows
    bot.me = me = np.asarray([t, 0, gold, lumber, 30, 60, 0])
    st = bot.view.step(rows, me, np.zeros((0, 5), np.int64), t)
    return bot, st


def _send(bot, st, units: dict) -> list:
    """{unit: (order class, target unit id or None)} -> the step's commands."""
    n = st["n_own"]
    order, tgt = [0] * n, [0] * n
    for u, (cls, target) in units.items():
        order[st["index"][u]] = cls
        tgt[st["index"][u]] = st["index"][target] if target is not None else 0
    return bot.commands(st, order, tgt, [0] * n, [0] * n)


def _brows(extra=(), **kw):
    return _rows(extra=[_unit(5, 0, -4700, 3200, "hbar", S), *extra], **kw)


def test_the_agent_holds_its_units_and_pays_the_hall_first():
    asked = {5: (A_HFOO, None), IDLE: (A_MOVE, None), ARMY[0]: (A_ATTACK, None)}
    bot, st = _agent(_brows(camp=False))  # (no rule: the policy's orders as they are)
    plain = _send(bot, st, asked)
    assert ImmediateOrder(5, code("hfoo")) in plain and any(getattr(c, "unit", None) == IDLE for c in plain)
    rule = LateExpand(0, "human", 0.3)
    bot, st = _agent(_brows(camp=False), rule)
    out = _send(bot, st, asked)
    assert out[-1] == Build(IDLE, code("htow"), *SPOT)  # (the rule's order last: its builder taken)
    assert [c for c in out if getattr(c, "unit", None) == IDLE] == [out[-1]]  # (the policy's order to it: not sent)
    assert ImmediateOrder(5, code("hfoo")) not in out  # (500 - 385 = 115 gold left for a 135 footman)
    assert rule.held_orders == 1 and rule.hall_orders == 1
    assert [c for c in out if getattr(c, "unit", None) == ARMY[0]] == [c for c in plain if getattr(c, "unit", None) == ARMY[0]]
    bot.accepted(out, [True] * (len(out) - 1) + [False])  # (the game's answers reach the rule)
    assert rule.hall_refused == 1 and rule.hall_sent_at is None


def test_the_agent_keeps_the_halls_money_and_the_group_during_the_camp():
    asked = {5: (A_HFOO, None), ARMY[0]: (A_MOVE, None), IDLE: (A_MOVE, None)}
    bot, st = _agent(_brows())  # (no rule)
    assert st["avail"][A_HFOO] and ImmediateOrder(5, code("hfoo")) in _send(bot, st, asked)
    rule = LateExpand(0, "human", 0.3)
    bot, st = _agent(_brows(), rule)
    out = _send(bot, st, asked)
    assert _by_unit([c for c in out if isinstance(c, PointOrder) and c.order == ATTACK and c.x == CX]) == \
        [PointOrder(u, ATTACK, CX, CY) for u in GROUP]
    assert [c for c in out if getattr(c, "unit", None) == ARMY[0]] == [PointOrder(ARMY[0], ATTACK, CX, CY)]  # (held)
    assert ImmediateOrder(5, code("hfoo")) not in out and bot.over_budget == 1  # (500 - 385 kept: 115 for a 135 footman)
    assert any(getattr(c, "unit", None) == IDLE for c in out)  # (a worker: the policy's)
    assert bot.view.late_kept == (A_HTOW, 385, 205)
    bot, st = _observe(bot, _brows(army_order=ATTACK), t=101)  # (the view's mask keeps it too)
    assert not st["avail"][A_HFOO] and st["avail"][A_HTOW]
    bot, st = _observe(bot, _brows(army_order=ATTACK), gold=700, t=102)
    assert st["avail"][A_HFOO]  # (more than the hall in the bank: the rest the policy's)


def test_the_agent_moves_workers_and_rewrites_harvests_to_the_dry_main():
    rule = LateExpand(0, "human", 0.3)
    new = _unit(22, 0, -5300, 3300, "hpea", W)  # (a worker just trained, idle by the main)
    three = dict(camp=False, drop=GOLD_WORKERS[3:])  # (three gold workers at the main)
    bot, st = _agent(_brows(**three), rule)
    out = _send(bot, st, {})
    assert out == [Build(IDLE, code("htow"), *SPOT)]
    bot.accepted(out, [True])
    done = _unit(70, 0, *SPOT, "htow", S)
    bot, st = _observe(bot, _brows(extra=[done], **three), t=100 + le.LOOK)
    bot.view.mine_of.update({u: MAIN_ID for u in GOLD_WORKERS[:3]})  # (the policy's own gold workers at the main)
    bot.view.assign.update({u: "gold" for u in GOLD_WORKERS[:3]} | {CHOPPER: "lumber"})
    out = _send(bot, st, {})
    assert rule.hall == 70 and rule.hall_done is not None and rule.moved_to == (MAIN_ID, NAT_ID)
    # the main's own, nearest it first; then an idle one near it (the builder, back)
    assert out == [TargetOrder(u, HARVEST, NAT_ID) for u in (12, 11, 10, IDLE)]
    bot.accepted(out, [True] * len(out))
    assert rule.moved == {10, 11, 12, IDLE}
    assert all(bot.view.assign[u] == "gold" and bot.view.mine_of[u] == NAT_ID for u in rule.moved)  # (the view's jobs)
    # a harvest the policy points at the dry main: to the new mine while it has room (four there: room for one)
    bot, st = _observe(bot, _brows(extra=[done, new], **three), t=100 + le.LOOK + 1)
    assert _send(bot, st, {22: (A_HARV, MAIN_ID)}) == [TargetOrder(22, HARVEST, NAT_ID)] and rule.rewritten == 1
    assert _send(bot, st, {22: (A_HARV, ENAT_ID)}) == [TargetOrder(22, HARVEST, ENAT_ID)]  # (another mine: as asked)
    bot.view.mine_of[CHOPPER] = NAT_ID  # (five there now: the chopper sent there by the policy, say)
    bot, st = _observe(bot, _brows(extra=[done, new], **three), t=100 + le.LOOK + 2)
    assert _send(bot, st, {22: (A_HARV, MAIN_ID)}) == [TargetOrder(22, HARVEST, MAIN_ID)] and rule.rewritten == 1


def test_nothing_changes_without_the_rule_or_before_it_fires():
    asked = {5: (A_HFOO, None), IDLE: (A_MOVE, None), ARMY[0]: (A_ATTACK, None), GOLD_WORKERS[0]: (A_HARV, MAIN_ID)}
    bot, st = _agent(_brows(main=9000))
    plain = _send(bot, st, asked)
    rule = LateExpand(0, "human", 0.3)
    bot, st = _agent(_brows(main=9000), rule)
    assert _send(bot, st, asked) == plain and rule.asked is None and rule.held_orders == 0
    assert "late_expand" not in play.BCAgent(None, AVOCAB, 0, None).__dict__


# ---- play_one: the sides it is handed to, the episode row ----------------------------------------------------------

class _Bot:
    made: list = []

    def __init__(self, *_a, **_k):
        self.view = NS(z=None, zmask=None, forbid=None, mix_target={}, levels={}, max_own=0, max_ent=0, free_hero=True)
        self.enc, self.h, self.trees, self.issued = NS(), None, {}, 0
        _Bot.made.append(self)

    def begin(self, obs, races):
        pass

    def observe(self, obs, t, rows=None):
        return {"n": 1, "n_own": 1, "avail": None}


def _player(x: int) -> NS:
    return NS(start_x=x, start_y=0, gold=500, lumber=150, gold_gathered=0, lumber_gathered=0, food_used=5, food_cap=10,
              upkeep=0, result=NS(name="TIE"))


def _obs(over: bool) -> NS:
    return NS(players={0: _player(-3000), 1: _player(3000)}, units=[], unit_array=None, events=[], issued=[],
              command_results=[], game_time=0.5 if over else 0.0, game_over=over, destructables=None)


class _Game:
    def __init__(self, kinds=("agent", "agent")):
        self.setup = NS(slots=[NS(kind=k, difficulty="normal", handicap=100) for k in kinds])

    def step(self, cmds):
        return _obs(True)


def _play(monkeypatch, opp: dict, races=("human", "orc"), train: bool = False, extra: dict | None = None,
          kinds=("agent", "agent")):
    _Bot.made = []
    monkeypatch.setattr(play, "BCAgent", _Bot)
    infer = NS(request=lambda items: [None] * len(items))
    cfg = {"map": "echofast2", "values": {}, "shaping_scale": 2000.0, "shaping": 0.5, "gamma": 0.99, "lam": 0.95,
           "chunk": 64, "max_steps": 10, "step_seconds": 0.5, "tie_break": 0.1, "tie_value": -0.5, "float_penalty": 0.5,
           "run_dir": ".", **(extra or {})}
    vocab = {"types": [], "current_orders": [], "upgrades": [], "orders": [[fx.HARVEST, fx.UNIT]]}
    ep = selfplay.play_one(_Game(kinds), _obs(False), cfg, vocab, list(races), 0, opp, infer, NS(put=lambda x: None), 0,
                           train=train)
    return ep, _Bot.made


def _spec(tmp_path, late) -> str:
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    p = tmp_path / "specs" / "late.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps({"base": str(ck), **({"late_expand": late} if late is not None else {})}))
    policyspec._CACHE.clear()
    return str(p)


def test_play_one_hands_the_rule_to_the_specs_side_alone(monkeypatch, tmp_path):
    p = _spec(tmp_path, {"orc": {"below": 0.25}})
    vs = {"name": f"eval-vs:{p}", "kind": "past", "path": p, "eval_tag": "vs x"}
    ep, bots = _play(monkeypatch, vs, ("human", "orc"))  # (the current policy at 0, the spec at 1)
    assert getattr(bots[0].view, "late_expand", None) is None
    r = bots[1].view.late_expand
    full = 12500.0 * selfplay.mine_scale("echofast2")  # (the map's full mine: echofast2's are halved)
    assert isinstance(r, LateExpand) and (r.side, r.race, r.below, r.mine_full) == (1, "orc", 0.25, full)
    assert ep["late_expand"] == {"1": r.report()} and ep["late_expand"]["1"]["asked"] is None
    ep, bots = _play(monkeypatch, vs, ("human", "human"))  # (a race the table leaves out: none)
    assert all(getattr(b.view, "late_expand", None) is None for b in bots) and "late_expand" not in ep
    q = _spec(tmp_path, None)  # (a spec without the key: as before)
    ep, bots = _play(monkeypatch, {**vs, "path": q, "name": f"eval-vs:{q}"}, ("orc", "orc"))
    assert all(getattr(b.view, "late_expand", None) is None for b in bots) and "late_expand" not in ep


def test_play_one_with_the_training_flag(monkeypatch):
    past = {"name": "self", "kind": "past", "path": "/c/p.pt"}
    ep, bots = _play(monkeypatch, past, ("human", "undead"), train=True, extra={"late_expand": ALL})
    assert [b.view.late_expand.side for b in bots] == [0, 1] and set(ep["late_expand"]) == {"0", "1"}
    ep, bots = _play(monkeypatch, past, ("human", "undead"), train=False, extra={"late_expand": ALL})
    assert getattr(bots[1].view, "late_expand", None) is None and set(ep["late_expand"]) == {"0"}  # (the current's)
    ep, bots = _play(monkeypatch, {"name": "script:ai-insane", "kind": "ai"}, ("orc", "human"), train=True,
                     extra={"late_expand": ALL}, kinds=("agent", "ai"))
    assert len(bots) == 1 and set(ep["late_expand"]) == {"0"}  # (the built-in AI's side: no view, no rule)
    for train in (False, True):  # (no flag, no spec: nothing)
        ep, bots = _play(monkeypatch, past, train=train)
        assert all(getattr(b.view, "late_expand", None) is None for b in bots) and "late_expand" not in ep


# ---- the flag's plumbing, the worker, burst_prep, ops ---------------------------------------------------------------

def test_the_training_flag_is_carried(tmp_path):
    src = (ROOT / "warcraftsim" / "fullgame" / "selfplay.py").read_text()
    assert '"--late-expand"' in src and "policyspec.late_problems(policyspec.late_table(args.late_expand), vocab)" in src
    assert '**({"late_expand": policyspec.late_table(args.late_expand)} if policyspec.late_table(args.late_expand) else {})' in src
    from warcraftsim.fullgame import remoteactor
    hello = {"cfg": {"late_expand": ALL, "seed": 0}, "files": {}}
    got = remoteactor.actor_settings(hello, NS(games_per_actor=1, actors=1, name="box", host="h", port=1, wait=1.0),
                                     Path("/tmp/x"), b"k", 0)
    assert got["late_expand"] == ALL
    run = tmp_path / "fgself-x"
    run.mkdir()
    c = {"map": "echo100", "eval_ai": "insane", "races": "all", "eval_checkpoints": "[]", "late_expand": ""}
    (run / "run.json").write_text(json.dumps({"config": c}))
    cfg, _ = evalworker.run_config(run, "h", 4, "0+0")
    assert "late_expand" not in cfg  # (off: as before)
    (run / "run.json").write_text(json.dumps({"config": {**c, "late_expand": "0.3"}}))
    cfg, _ = evalworker.run_config(run, "h", 4, "0+0")
    assert cfg["late_expand"] == ALL and policyspec.side_late(cfg, {}, {0: "current"}, 0, train=False) == ALL


def test_burst_prep_gives_the_current_its_own_runs_late_rule(tmp_path, monkeypatch, capsys):
    bp = _script("burst_prep")
    runs = tmp_path / "runs"
    monkeypatch.chdir(tmp_path)
    vocab = {"types": [], "current_orders": [], "upgrades": [], "orders": [[code("htow"), fx.POINT]]}
    for name, rule in (("fgself-29", "0.3"), ("fgself-26", "")):
        d = runs / name
        (d / "averaged").mkdir(parents=True)
        (d / "vocab.json").write_text(json.dumps(vocab))
        (d / "run.json").write_text(json.dumps({"config": {"map": "echo100", "late_expand": rule}}))
        (d / "averaged" / "ema-0000000000000005.pt").write_bytes(b"x")
    other = tmp_path / "other.pt"
    other.write_bytes(b"x")
    made = lambda b: json.loads((runs / b / "run.json").read_text())["config"]  # noqa: E731
    ema = "runs/{}/averaged/ema-0000000000000005.pt".format
    assert bp.main(["burst-a", "fgself-29", ema("fgself-29"), str(other), "--runs", str(runs)]) == 0
    assert made("burst-a")["late_expand"] == "0.3" and "late expand" not in capsys.readouterr().out
    assert bp.main(["burst-b", "fgself-29", ema("fgself-26"), str(other), "--runs", str(runs)]) == 0
    assert "late_expand" not in made("burst-b") and "late expand: the current plays its own run's" in capsys.readouterr().out
    assert bp.main(["burst-c", "fgself-26", ema("fgself-29"), str(other), "--runs", str(runs)]) == 0
    assert made("burst-c")["late_expand"] == "0.3"


def test_ops_prints_one_line_for_the_rule():
    ops = _script("ops")
    v = lambda **k: {"asked": None, "camp_cleared": False, "hall_started": None, "hall_done": None,  # noqa: E731
                     "workers_moved": 0, "gold_second": 0, **k}
    rs = [{"late_expand": {"0": v(asked=1080.0, camp_cleared=True, hall_started=1150.0, hall_done=1290.0,
                                  workers_moved=5, gold_second=2400, camp_tries=1, held_s=64.0, camp_end="cleared"),
                           "1": v(asked=1200.0, hall_started=1230.0, hall_done=1350.0, workers_moved=4, gold_second=1000)}},
          {"late_expand": {"1": v(asked=1140.0, camp_tries=2, held_s=150.0, camp_end="hero")}}, {"late_expand": {"0": v()}},
          {"outcome": 1.0}]
    assert ops.late_expand_line(rs) == ("late expand: 4 sides, asked 3 (median minute 19.0); camp tries 3 (cleared 1, "
                                        "hero 1), army held 107 s a side (median), camp cleared by the army 1; hall "
                                        "started 2, done 2 (median minute 22.0); with the hall done: workers moved 4.5, "
                                        "gold from the second mine 1,700 (medians)")
    old = [{"late_expand": {"0": v(asked=1016.1, camp_orders=54, held_orders=112)}}]  # (burst-aa's rows: no tries)
    assert ops.late_expand_line(old).startswith("late expand: 1 sides, asked 1 (median minute 16.9); camp tries 0, army "
                                                "held - s a side")
    assert ops.late_expand_line([{"outcome": 1.0}]) is None
    assert "late_expand_line(rs)" in (ROOT / "scripts" / "ops.py").read_text()


def test_macros_site_is_where_the_rule_builds():
    """The rule's hall is the expand order's: macros.site's spot (people's, EXPAND_SPOTS), only with the camp gone."""
    assert macros.site(_rows(), START) is None
    assert macros.site(_rows(camp=False), START) == (NAT_ID, float(NAT[0]), float(NAT[1]), *map(float, SPOT))
