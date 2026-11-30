"""--econ-masks bits 1024 and 2048 (fullgame/herorules.py; docs/proposals/weakness-analysis-2026-11-28.md, section 2, "The
hero fixes, from the records"): a hurt hero in a lost fight away from home reads its town portal to its nearest hall, in
place of the policy's order to it; a hero's attack into a creep camp its group is not teacher.CREEP_MARGIN times stronger
than (or stronger than the hero alone) is not sent. Off: the commands as before."""

import numpy as np
import pytest

from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame import herorules as hr
from warcraftsim.fullgame import teacher as tc
from warcraftsim.protocol import PointOrder, TargetOrder, UseItem


def code(s: str) -> int:
    return int.from_bytes(s.encode(), "big")


ATTACK, MOVE_ID = 851983, 851986
TYPES = ("htow", "hpea", "Hpal", "hfoo", "nftb", "nkob", "ogru", "ngol")
VOCAB = {"types": [code(c) for c in TYPES], "current_orders": [], "upgrades": [],
         "orders": [[ATTACK, fx.POINT], [ATTACK, fx.UNIT], [fx.SMART, fx.UNIT], [MOVE_ID, fx.POINT], [fx.SMART, fx.POINT]]}
ATTACK_POINT, ATTACK_UNIT, SMART_UNIT, MOVE, SMART_POINT = 1, 2, 3, 4, 5
HALL, HERO, FOOT = 1, 5, 6
HALL_XY = (-2000.0, 0.0)
CAMP_XY = (1000.0, 2000.0)  # (three forest troll berserkers about it, ~3,600 from the hall)
WEAK_XY = (1000.0, -2000.0)  # (one kobold)


@pytest.fixture(autouse=True)
def masks_off_after():
    yield
    fx.set_econ_masks(0)


def _unit(i: int, typ: str, flags: int = 0, x: float = 0.0, y: float = 0.0, owner: int = 0, hp: int = 400,
          maxhp: int = 400, vis: int = 3, level: int = 0, items=(), t: int = 0) -> np.ndarray:
    r = np.zeros(fx.ROW_COLS, np.int64)
    r[fx.C_STEP], r[fx.C_ID], r[fx.C_TYPE], r[fx.C_OWNER], r[fx.C_X], r[fx.C_Y] = t, i, code(typ), owner, x, y
    r[fx.C_HP], r[fx.C_MAXHP], r[fx.C_FLAGS], r[fx.C_VIS], r[fx.C_HLEVEL] = hp, maxhp, flags, vis, level
    for k, it in enumerate(items):
        r[fx.C_ITEM0 + k] = code(it)
    return r


def _hero(hp: int, x: float, y: float, items=("stwp",), t: int = 0) -> np.ndarray:
    return _unit(HERO, "Hpal", fx.HERO, x=x, y=y, hp=hp, maxhp=650, level=1, items=items, t=t)


def _camp(vis: int = 3, t: int = 0) -> list:
    cx, cy = CAMP_XY
    return [_unit(100 + k, "nftb", x=cx + dx, y=cy + dy, owner=12, hp=450, maxhp=450, vis=vis, t=t)
            for k, (dx, dy) in enumerate(((0, 0), (150, 50), (-100, 120)))]


def _weak(t: int = 0) -> list:
    return [_unit(200, "nkob", x=WEAK_XY[0], y=WEAK_XY[1], owner=12, hp=240, maxhp=240, t=t)]


def _rows(*units, t: int = 0, hall: bool = True) -> np.ndarray:
    rows = [_unit(HALL, "htow", fx.STRUCTURE, x=HALL_XY[0], y=HALL_XY[1], hp=1500, maxhp=1500, t=t)] if hall else []
    rows += [_unit(2, "ngol", fx.STRUCTURE, x=-2000, y=780, owner=15, hp=12500, maxhp=12500, t=t)]
    out = np.stack(rows + [u for group in units for u in (group if isinstance(group, list) else [group])])
    out[:, fx.C_STEP] = t
    return out


def _bot(vocab=VOCAB):
    from warcraftsim.fullgame.play import BCAgent
    bot = BCAgent(None, vocab, 0, None)
    bot.enc = fx.Encoder(vocab, np.zeros((len(vocab["orders"]) + 1, 3), np.int64))
    bot.view = bot.enc.view(0, 1.0, [0, 1])
    bot.trees, bot.building_since = {}, {}
    return bot


def _step(bot, rows, t: int):
    """A step as BCAgent.observe makes it: the view's, then the heroes' rows of the last seconds (_watch_heroes)."""
    bot.t = t
    bot.me = me = np.asarray([t, 0, 500, 500, 5, 30, 0])
    bot.rows = rows
    st = bot.view.step(rows, me, np.zeros((0, 5), np.int64), t)
    bot._watch_heroes(rows, (), t * 0.5)
    return st


def _send(bot, st, units: dict) -> list:
    """{unit: (order class, target unit id or a point (x, y))} -> the step's commands."""
    n = st["n_own"]
    order, tgt, bx, by = [0] * n, [0] * n, [0] * n, [0] * n
    for u, (cls, target) in units.items():
        j = st["index"][u]
        order[j] = cls
        if isinstance(target, tuple):
            x, y = fx.world_bins(np.asarray([target[0]]), np.asarray([target[1]]), bot.view.sign)
            bx[j], by[j] = int(x[0]), int(y[0])
        else:
            tgt[j] = st["index"].get(target, 0)
    return bot.commands(st, order, tgt, bx, by)


def _footmen(owner: int, n: int, x: float, y: float, vis: int = 3, first: int = 50) -> list:
    return [_unit(first + k, "hfoo", x=x + 30 * k, y=y, owner=owner, hp=420, maxhp=420, vis=vis) for k in range(n)]


def test_the_flags_are_bits_1024_and_2048():
    for v in (0, 511, 1023):
        fx.set_econ_masks(v)
        assert not fx.HERO_ESCAPE and not fx.CAMP_MASK
    fx.set_econ_masks(1024)
    assert fx.HERO_ESCAPE and not fx.CAMP_MASK and not (fx.GOLD_CAP or fx.ECON_MASK or fx.FUTILE_MASK)
    fx.set_econ_masks(2048)
    assert fx.CAMP_MASK and not fx.HERO_ESCAPE and not fx.GOLD_CAP
    fx.set_econ_masks(4095)
    assert fx.HERO_ESCAPE and fx.CAMP_MASK and fx.GOLD_CAP and fx.TREE_HARVEST and fx.ECON_MASK and fx.FUTILE_MASK
    fx.set_econ_masks(3583)  # (511 + 3072: the recipe without the gold count)
    assert fx.HERO_ESCAPE and fx.CAMP_MASK and not fx.GOLD_CAP and fx.FUTILE_MASK
    assert not fx.ESCAPE_LATE
    fx.set_econ_masks(8191)
    assert fx.ESCAPE_LATE and fx.HERO_ESCAPE and fx.CAMP_MASK and fx.GOLD_CAP and not fx.BUY_MASK


# --- bit 1024: the town portal escape ---------------------------------------------------------------------------------

AWAY = (1500.0, 1500.0)  # (the hero's fight: ~3,800 from the hall)


def _hurt_game(bot, hp_then: int = 300, hp_now: int = 200, enemies: int = 3, own: int = 0, items=("stwp",),
               at=AWAY, hall: bool = True):
    """Two steps 2 s apart: the hero at hp_then, then hp_now (of 650), `enemies` enemy footmen it sees near it and `own`
    of its own. -> the second step's view."""
    foes = _footmen(1, enemies, at[0] + 200, at[1], first=60)
    mine = _footmen(0, own, at[0] - 200, at[1], first=40)
    _step(bot, _rows(_hero(hp_then, *at, items=items), foes, mine, t=0, hall=hall), 0)
    return _step(bot, _rows(_hero(hp_now, *at, items=items, t=4), foes, mine, t=4, hall=hall), 4)


@pytest.mark.parametrize("masks,hp_now,goes", [(1024, 200, True), (1024 | 4096, 200, False), (1024 | 4096, 90, True),
                                               (1024, 90, True), (4096, 90, False)])
def test_bit_4096_escapes_later(masks, hp_now, goes):
    """Bit 4096: below 15% of its hit points (90 of 650) instead of 35% (200 of 650: 31%); alone it does nothing."""
    fx.set_econ_masks(masks)
    bot = _bot()
    st = _hurt_game(bot, hp_then=300, hp_now=hp_now)
    cmds = _send(bot, st, {HERO: (ATTACK_POINT, AWAY)})
    assert (cmds == [UseItem(HERO, 0, x=HALL_XY[0], y=HALL_XY[1])]) is goes
    assert getattr(bot, "tp_escapes", 0) == int(goes)


@pytest.mark.parametrize("masks", [0, 511, 1023, 2048])
def test_off_no_escape(masks):
    fx.set_econ_masks(masks)
    bot = _bot()
    st = _hurt_game(bot)
    assert _send(bot, st, {HERO: (ATTACK_POINT, AWAY)})[0] == PointOrder(HERO, ATTACK, *_point(bot, AWAY))
    assert not any(isinstance(c, UseItem) for c in _send(bot, st, {}))
    assert bot.hero_rule_counts() == ({"hero_camp_masked": 0} if masks & 2048 else {})
    assert not getattr(bot, "tp_escapes", 0) and "escaped_at" not in bot.__dict__


def _point(bot, xy):
    bx, by = fx.world_bins(np.asarray([xy[0]]), np.asarray([xy[1]]), bot.view.sign)
    return fx.bins_world(int(bx[0]), int(by[0]), bot.view.sign)


@pytest.mark.parametrize("masks", [1024, 4095])
def test_a_hurt_falling_hero_losing_away_from_home_ports_to_its_hall(masks):
    fx.set_econ_masks(masks)
    bot = _bot()
    st = _hurt_game(bot, items=("phea", "stwp"))
    cmds = _send(bot, st, {HERO: (ATTACK_POINT, AWAY)})  # (the policy's attack-move: replaced)
    assert cmds == [UseItem(HERO, 1, x=HALL_XY[0], y=HALL_XY[1])]
    assert bot.tp_escapes == 1 and bot.hero_rule_counts()["tp_escapes"] == 1
    assert bot.committed(HERO)  # (the cast: the policy's next orders wait)
    bot.accepted(cmds, [False])  # (the game answers False for a point's use, and acts)
    # the next step: the policy's order to it not sent, no second escape
    st = _step(bot, _rows(_hero(180, *AWAY, items=("phea", "stwp"), t=5), _footmen(1, 3, AWAY[0] + 200, AWAY[1], first=60),
                          t=5), 5)
    assert _send(bot, st, {HERO: (ATTACK_POINT, AWAY)}) == []
    # landed by its hall: counted
    st = _step(bot, _rows(_hero(180, HALL_XY[0] + 300, HALL_XY[1], items=("phea",), t=14), t=14), 14)
    _send(bot, st, {})
    assert bot.tp_escapes_home == 1 and bot.hero_rule_counts() == {
        "tp_escapes": 1, "tp_escapes_home": 1, **({"hero_camp_masked": 0} if masks & 2048 else {})}


MERCHANT_XY = (-256.0, -3328.0)  # (the goblin merchant's place on Echo Isles)


@pytest.mark.parametrize("masks", [1024, 1024 | 4096 | 8192])
def test_an_escape_ends_a_buy_walk(masks):
    """An escape during a buy walk (the hero committed for BUY_COMMIT_STEPS, 60 s, after its buy order: play.BCAgent.
    committed) ends the walk: once the cast is over the policy's orders reach the hero again. They had waited at home until
    60 s after the buy order (23 of 209 point item uses in the traces within 60 s of the hero's buy order)."""
    from warcraftsim.fullgame.play import BUY_COMMIT_STEPS
    from warcraftsim.fullgame.shopitems import PORTAL_STEPS
    fx.set_econ_masks(masks)
    bot = _bot()
    bot.buying_since = {HERO: (-4, *MERCHANT_XY)}  # (sent to buy 2 s before: walking across the map)
    bot.buying_at = {HERO: (code("stwp"), "ngme")}
    hp = 90 if masks & 4096 else 200
    st = _hurt_game(bot, hp_now=hp)
    assert bot.committed(HERO)
    cmds = _send(bot, st, {HERO: (ATTACK_POINT, AWAY)})
    assert cmds == [UseItem(HERO, 0, x=HALL_XY[0], y=HALL_XY[1])]
    assert not bot.buying_since and not bot.buying_at  # (the walk over; the harness forgets it at the use, op 7)
    bot.accepted(cmds, [False])
    home = (HALL_XY[0] + 300, HALL_XY[1])
    for t in range(5, 4 + PORTAL_STEPS):  # (the cast: the policy's orders wait, then it stands by its hall)
        st = _step(bot, _rows(_hero(hp, *(AWAY if t < 14 else home), items=(), t=t), t=t), t)
        assert _send(bot, st, {HERO: (MOVE, (0.0, 0.0))}) == []
    t = 4 + PORTAL_STEPS
    assert t - (-4) < BUY_COMMIT_STEPS  # (before the fix: still committed here, and until step 116)
    st = _step(bot, _rows(_hero(hp, *home, items=(), t=t), t=t), t)
    assert _send(bot, st, {HERO: (MOVE, (0.0, 0.0))}) == [PointOrder(HERO, MOVE_ID, *_point(bot, (0.0, 0.0)))]


def test_a_buy_walk_holds_without_an_escape():
    """No escape (bit 1024 off): the walk holds as before, the policy's orders to the hero not sent."""
    fx.set_econ_masks(0)
    bot = _bot()
    bot.buying_since = {HERO: (-4, *MERCHANT_XY)}
    st = _hurt_game(bot)
    assert _send(bot, st, {HERO: (ATTACK_POINT, AWAY)}) == [] and bot.buying_since


def test_a_jump_or_a_death_ends_a_buy_walk():
    """A buyer moved farther than it can walk (a town portal or a staff the engine used, not the policy) or dead: its walk
    is over, the policy's orders reach it (dead: the commitment is gone for its revival)."""
    fx.set_econ_masks(0)
    bot = _bot()
    st = _step(bot, _rows(_hero(600, *AWAY), t=0), 0)
    bot.buying_since = {HERO: (0, *MERCHANT_XY)}
    assert _send(bot, st, {HERO: (MOVE, (0.0, 0.0))}) == []  # (committed: on its way)
    st = _step(bot, _rows(_hero(600, AWAY[0] - 150, AWAY[1] - 100, t=1), t=1), 1)  # (walked ~180 in a step)
    assert _send(bot, st, {HERO: (MOVE, (0.0, 0.0))}) == [] and bot.buying_since
    st = _step(bot, _rows(_hero(600, AWAY[0] - 400, AWAY[1] - 300, t=3), t=3), 3)  # (~500 in two steps: walking still)
    assert _send(bot, st, {HERO: (MOVE, (0.0, 0.0))}) == [] and bot.buying_since
    st = _step(bot, _rows(_hero(600, HALL_XY[0] + 300, HALL_XY[1], items=(), t=4), t=4), 4)  # (~3,300 in a step)
    assert _send(bot, st, {HERO: (MOVE, (0.0, 0.0))}) == [PointOrder(HERO, MOVE_ID, *_point(bot, (0.0, 0.0)))]
    assert not bot.buying_since and not bot.__dict__.get("buy_pos")
    bot.buying_since = {HERO: (4, *MERCHANT_XY)}
    st = _step(bot, _rows(_unit(HERO, "Hpal", fx.HERO | fx.DEAD, x=AWAY[0], y=AWAY[1], hp=0, maxhp=650, t=5), t=5), 5)
    _send(bot, st, {})
    assert not bot.buying_since


def test_the_escape_goes_out_without_a_policy_order_and_others_orders_stay():
    fx.set_econ_masks(1024)
    bot = _bot()
    foes = _footmen(1, 3, AWAY[0] + 200, AWAY[1], first=60)
    walker = _unit(7, "hfoo", x=HALL_XY[0] + 100, y=HALL_XY[1] + 400, hp=420, maxhp=420)
    _step(bot, _rows(_hero(300, *AWAY), foes, walker, t=0), 0)
    st = _step(bot, _rows(_hero(200, *AWAY, t=4), foes, walker, t=4), 4)
    cmds = _send(bot, st, {7: (MOVE, (0.0, 0.0))})
    assert cmds[0] == PointOrder(7, MOVE_ID, *_point(bot, (0.0, 0.0)))
    assert cmds[1:] == [UseItem(HERO, 0, x=HALL_XY[0], y=HALL_XY[1])]
    assert len(bot.sent_resources) == 2


@pytest.mark.parametrize("case", ["not hurt", "not falling", "winning", "no enemy", "at home", "no portal",
                                  "no finished hall", "no history"])
def test_no_escape_unless_all_hold(case):
    fx.set_econ_masks(1024)
    bot = _bot()
    if case == "not hurt":
        st = _hurt_game(bot, hp_then=400, hp_now=300)  # (300 of 650: above 35%)
    elif case == "not falling":
        st = _hurt_game(bot, hp_then=200, hp_now=200)
    elif case == "winning":
        st = _hurt_game(bot, own=10)  # (ten footmen of its own against three)
    elif case == "no enemy":
        st = _hurt_game(bot, enemies=0)
    elif case == "at home":
        st = _hurt_game(bot, at=(HALL_XY[0] + 900, HALL_XY[1] + 500))
    elif case == "no portal":
        st = _hurt_game(bot, items=("phea",))
    elif case == "no finished hall":
        st = _hurt_game(bot, hall=False)
    else:
        bot2 = _bot()  # (its first step: no hit points 2 s before)
        st = _step(bot2, _rows(_hero(200, *AWAY, t=4), _footmen(1, 3, AWAY[0] + 200, AWAY[1], first=60), t=4), 4)
        bot = bot2
    cmds = _send(bot, st, {HERO: (ATTACK_POINT, AWAY)})
    assert cmds == [PointOrder(HERO, ATTACK, *_point(bot, AWAY))]
    assert not getattr(bot, "tp_escapes", 0)


def test_unseen_enemies_do_not_count():
    fx.set_econ_masks(1024)
    bot = _bot()
    foes = _footmen(1, 3, AWAY[0] + 200, AWAY[1], vis=2, first=60)  # (seen by the other player only)
    _step(bot, _rows(_hero(300, *AWAY), foes, t=0), 0)
    st = _step(bot, _rows(_hero(200, *AWAY, t=4), foes, t=4), 4)
    assert not any(isinstance(c, UseItem) for c in _send(bot, st, {}))


def test_creeps_count_as_the_enemy():
    """A hero alone at a camp it is losing to (a quarter of the lone deaths were to creeps)."""
    fx.set_econ_masks(1024)
    bot = _bot()
    at = (CAMP_XY[0] - 200, CAMP_XY[1])
    _step(bot, _rows(_hero(300, *at), _camp(), t=0), 0)
    st = _step(bot, _rows(_hero(200, *at, t=4), _camp(t=4), t=4), 4)
    assert _send(bot, st, {}) == [UseItem(HERO, 0, x=HALL_XY[0], y=HALL_XY[1])]


def test_once_in_30_seconds():
    fx.set_econ_masks(1024)
    bot = _bot()
    st = _hurt_game(bot)
    assert len(_send(bot, st, {})) == 1
    foes = _footmen(1, 3, AWAY[0] + 200, AWAY[1], first=60)
    for t, hp in ((16, 180), (20, 150)):  # (the cast over, still hurt and falling where it was: not again within 30 s)
        st = _step(bot, _rows(_hero(hp, *AWAY, t=t), foes, t=t), t)
        assert _send(bot, st, {}) == []
    _step(bot, _rows(_hero(150, *AWAY, t=60), foes, t=60), 60)
    st = _step(bot, _rows(_hero(120, *AWAY, t=64), foes, t=64), 64)  # (31 s on: again)
    assert _send(bot, st, {}) == [UseItem(HERO, 0, x=HALL_XY[0], y=HALL_XY[1])]
    assert bot.tp_escapes == 2 and not getattr(bot, "tp_escapes_home", 0)


def test_the_nearest_finished_hall():
    fx.set_econ_masks(1024)
    bot = _bot()
    far_hall = _unit(3, "htow", fx.STRUCTURE, x=6000, y=6000, hp=1500, maxhp=1500)
    frame = _unit(4, "htow", fx.STRUCTURE | fx.CONSTRUCTING, x=2500, y=2500, hp=300, maxhp=1500)  # (nearest: a frame)
    keep = _unit(8, "hkee", fx.STRUCTURE, x=4000, y=1500, hp=1500, maxhp=1500)
    foes = _footmen(1, 3, AWAY[0] + 200, AWAY[1], first=60)
    _step(bot, _rows(_hero(300, *AWAY), foes, far_hall, frame, keep, t=0), 0)
    st = _step(bot, _rows(_hero(200, *AWAY, t=4), foes, far_hall, frame, keep, t=4), 4)
    assert _send(bot, st, {}) == [UseItem(HERO, 0, x=4000.0, y=1500.0)]


def test_a_death_after_an_escape_records_it():
    fx.set_econ_masks(1024)
    bot = _bot()
    st = _hurt_game(bot)
    _send(bot, st, {})
    dead = _hero(0, *AWAY, t=6)
    dead[fx.C_FLAGS] |= fx.DEAD
    _step(bot, _rows(dead, t=6), 6)
    assert bot.hero_deaths[0]["tp"] and bot.hero_deaths[0]["escape_s"] == 1.0  # (died in the cast, 1 s after)


def test_local_fight_strength():
    rows = _rows(_hero(650, 0, 0), _footmen(0, 2, -100, 0, first=40), _footmen(1, 3, 300, 0, first=60),
                 _footmen(1, 5, 2000, 0, first=70),  # (far)
                 _unit(90, "hpea", fx.WORKER, x=100, y=0, owner=1, hp=220, maxhp=220),  # (a worker: none)
                 _unit(91, "htow", fx.STRUCTURE, x=-300, y=0, owner=0, hp=1500, maxhp=1500))  # (no tower: none)
    mine, theirs = hr.local_fight(rows, 0, 0.0, 0.0)
    assert mine == pytest.approx(tc._power(np.stack([_hero(650, 0, 0), *_footmen(0, 2, -100, 0)])))
    assert theirs == pytest.approx(tc._power(np.stack(_footmen(1, 3, 300, 0))))


# --- bit 2048: no lone hero into a stronger camp ----------------------------------------------------------------------

def _camp_game(bot, *units, camp=True, weak=True, vis: int = 3, t: int = 0):
    return _step(bot, _rows(_hero(650, 0.0, 1500.0, items=(), t=t), *((_camp(vis, t),) if camp else ()),
                            *((_weak(t),) if weak else ()), *units, t=t), t)


@pytest.mark.parametrize("masks", [0, 1023, 1024])
def test_off_attacks_go_into_camps(masks):
    fx.set_econ_masks(masks)
    bot = _bot()
    st = _camp_game(bot)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == [PointOrder(HERO, ATTACK, *_point(bot, CAMP_XY))]
    assert _send(bot, st, {HERO: (ATTACK_UNIT, 100)}) == [TargetOrder(HERO, ATTACK, 100)]
    assert "creeps_known" not in bot.view.__dict__ and not getattr(bot, "hero_camp_masked", 0)


@pytest.mark.parametrize("masks", [2048, 4095])
def test_a_lone_hero_does_not_attack_into_a_strong_camp(masks):
    fx.set_econ_masks(masks)
    bot = _bot()
    st = _camp_game(bot)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == []
    assert _send(bot, st, {HERO: (ATTACK_POINT, (CAMP_XY[0] + 400, CAMP_XY[1] - 300))}) == []  # (500 from its centre)
    assert _send(bot, st, {HERO: (ATTACK_UNIT, 101)}) == []
    assert _send(bot, st, {HERO: (SMART_UNIT, 102)}) == []  # (a right-click on a creep: an attack)
    assert bot.hero_camp_masked == 4 and bot.hero_rule_counts()["hero_camp_masked"] == 4
    # a move or a right-click on the ground there is no attack; a point off the camp and the weak camp are no matter
    assert _send(bot, st, {HERO: (MOVE, CAMP_XY)}) == [PointOrder(HERO, MOVE_ID, *_point(bot, CAMP_XY))]
    # (a unit's right-click on a point: refused by the game, with bit 64 not sent, features.REFUSED_ALWAYS' note)
    sent = [] if fx.FUTILE_MASK else [PointOrder(HERO, fx.SMART, *_point(bot, CAMP_XY))]
    assert _send(bot, st, {HERO: (SMART_POINT, CAMP_XY)}) == sent and bot.hero_camp_masked == 4
    off = (CAMP_XY[0] - 1000, CAMP_XY[1] - 600)
    assert _send(bot, st, {HERO: (ATTACK_POINT, off)}) == [PointOrder(HERO, ATTACK, *_point(bot, off))]
    assert _send(bot, st, {HERO: (ATTACK_UNIT, 200)}) == [TargetOrder(HERO, ATTACK, 200)]  # (a kobold: the hero 5x it)
    assert bot.hero_camp_masked == 4


def test_a_strong_group_goes_in_and_a_footman_is_no_hero():
    fx.set_econ_masks(2048)
    bot = _bot()
    st = _camp_game(bot, _footmen(0, 12, 100.0, 1500.0, first=40))  # (twelve footmen by the hero)
    assert tc._power(np.stack([_hero(650, 0, 0), *_footmen(0, 12, 0, 0)])) >= tc.CREEP_MARGIN * hr.CreepMemory.camps(
        bot.view.creeps_known)[2].max()
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == [PointOrder(HERO, ATTACK, *_point(bot, CAMP_XY))]
    bot2 = _bot()
    st = _camp_game(bot2, _footmen(0, 1, 100.0, 1500.0, first=40))
    assert _send(bot2, st, {40: (ATTACK_POINT, CAMP_XY)}) == [PointOrder(40, ATTACK, *_point(bot2, CAMP_XY))]  # (a unit)
    assert _send(bot2, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == []  # (the hero and one footman: too weak)


def test_the_group_counts_only_units_near_the_hero():
    fx.set_econ_masks(2048)
    bot = _bot()
    st = _camp_game(bot, _footmen(0, 12, -1500.0, 0.0, first=40))  # (its army 2,100 away: the hero alone)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == []


@pytest.mark.parametrize("masks", [0, 2048, 32767])
def test_a_patrol_into_a_strong_camp_is_an_attack(masks):
    """A patrol on a point fights what it meets there and back, as an attack-move: bit 2048's test takes it (the test had
    let it through: 40 of the heroes' 1,746 patrols in 65 recorded games of fgself-276, burst-276 and burst-probe went
    to within 600 of a camp's centre). Off: sent as before; off the camp, and a footman's, sent."""
    patrol = [851990, fx.POINT]
    vocab = {**VOCAB, "orders": VOCAB["orders"] + [patrol]}
    cls = len(vocab["orders"])
    fx.set_econ_masks(masks)
    bot = _bot(vocab)
    st = _camp_game(bot, _footmen(0, 1, 100.0, 1500.0, first=40))
    sent = _send(bot, st, {HERO: (cls, CAMP_XY)})
    if masks & 2048:
        assert sent == [] and bot.hero_camp_masked == 1
        assert bot.hero_rule_counts()["hero_camp_masked"] == 1
    else:
        assert sent == [PointOrder(HERO, 851990, *_point(bot, CAMP_XY))]
    off = (CAMP_XY[0] - 1000, CAMP_XY[1] - 600)
    assert _send(bot, st, {HERO: (cls, off)}) == [PointOrder(HERO, 851990, *_point(bot, off))]
    assert _send(bot, st, {40: (cls, CAMP_XY)}) == [PointOrder(40, 851990, *_point(bot, CAMP_XY))]  # (no hero)
    assert getattr(bot, "hero_camp_masked", 0) == (1 if masks & 2048 else 0)


def test_a_lone_hero_against_a_camp_stronger_than_it():
    """Alone, the camp stronger than the hero: masked even where its group (the hero and a summon) has the margin."""
    hero = _hero(650, 0, 0)
    memory = hr.CreepMemory()
    memory.update(_rows(_weak()), 0, 0)
    camp = memory.camps()[2].max()
    assert tc._power(hero[None]) >= tc.CREEP_MARGIN * camp  # (a kobold: the hero alone goes)
    rows = _rows(hero, _weak())
    assert not hr.camp_blocked(memory, rows, 0, hero, *WEAK_XY)
    weak = _hero(100, 0, 0)  # (a hero at 100 hit points with two wolves: the group twice the kobold, the hero not)
    wolves = [_unit(70 + k, "ogru", fx.SUMMONED, x=50, y=50 * k, hp=700, maxhp=700) for k in range(2)]
    rows = _rows(weak, wolves, _weak())
    assert tc._power(np.stack([weak, *wolves])) >= tc.CREEP_MARGIN * camp > camp > tc._power(weak[None])
    assert hr.camp_blocked(memory, rows, 0, weak, *WEAK_XY)
    with_army = _rows(weak, wolves, _footmen(0, 1, 0, 100, first=40), _weak())  # (an army unit near: not alone)
    assert not hr.camp_blocked(memory, with_army, 0, weak, *WEAK_XY)


def test_the_camps_known_unseen_from_the_map_and_forgotten_when_seen_gone():
    fx.set_econ_masks(2048)
    bot = _bot()
    st = _camp_game(bot, vis=0)  # (the map's camps: known at the first look, seen or not)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == []
    _camp_game(bot, vis=0, t=4)  # (the first look after the setup: the camp's rows there, SETUP_STEPS)
    # later, the camp's creeps gone out of sight (the other player's creeping): still known
    st = _camp_game(bot, camp=False, t=8)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == []
    # a unit of the player's at the camp sees nothing there: gone
    st = _camp_game(bot, _footmen(0, 1, CAMP_XY[0] + 100, CAMP_XY[1], first=40), camp=False, t=16)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == [PointOrder(HERO, ATTACK, *_point(bot, CAMP_XY))]


def test_creeps_seen_dead_are_gone_and_seen_hit_points_count():
    memory = hr.CreepMemory()
    memory.update(_rows(_camp()), 0, 0)
    full = memory.camps()[2].max()
    hurt = _camp(t=4)
    for r in hurt[:2]:
        r[fx.C_HP] = 50
    hurt[2][fx.C_FLAGS] |= fx.DEAD
    memory.update(_rows(hurt, t=4), 0, 4)
    assert len(memory.known) == 2 and memory.camps()[2].max() < full / 10
    assert len(memory.camps()[0]) == 1


def test_the_memory_looks_every_few_steps_unless_forced():
    memory = hr.CreepMemory()
    memory.update(_rows(_camp()), 0, 0)
    dead = _camp(t=1)
    for r in dead:
        r[fx.C_FLAGS] |= fx.DEAD
    memory.update(_rows(dead, t=1), 0, 1)
    assert len(memory.known) == 3  # (not looked: 1 step on)
    memory.update(_rows(dead, t=1), 0, 1, force=True)
    assert not memory.known and not len(memory.camps()[0])


def test_creeps_the_setup_removed_are_gone():
    """Step 0's commands set a game up after the first look (--scenarios' ClearCreeps at the naturals, a late start's
    RemoveUnit of the camps its captured game had killed): a removed creep has no row, never seen dead. At the first
    look from step SETUP_STEPS on, a creep known with no row is gone; later, an unseen one with no row stays known."""
    fx.set_econ_masks(2048)
    bot = _bot()
    st = _camp_game(bot, vis=0)  # (step 0: the map's camps, the strong one too, out of sight: the natural's)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == []
    st = _camp_game(bot, camp=False, t=1)  # (removed: before SETUP_STEPS still known)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == []
    st = _camp_game(bot, camp=False, t=hr.SETUP_STEPS)
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == [PointOrder(HERO, ATTACK, *_point(bot, CAMP_XY))]
    assert set(bot.view.creeps_known.known) == {200}  # (the kobold's row stays: known)
    memory = hr.CreepMemory()  # (after the setup: a creep out of sight with no row is no news)
    memory.update(_rows(_camp(), _weak()), 0, 0)
    memory.update(_rows(_camp(vis=0, t=4), _weak(), t=4), 0, 4)
    memory.update(_rows(_weak(t=8), t=8), 0, 8, force=True)
    assert len(memory.known) == 4


def test_creeps_in_view_that_vanish_died():
    """The harness reports a dead creep in one observation only, then drops it: one in view at the look before with no
    row now has died since (DIED_UNSEEN), never seen dead; one out of sight at the look before stays known."""
    memory = hr.CreepMemory()
    memory.update(_rows(_camp(), _weak()), 0, 0)
    memory.update(_rows(_camp(t=4), _weak(t=4), t=4), 0, 4)  # (both in view)
    hurt = _camp(t=8)
    for r in hurt:
        r[fx.C_HP] = 60
    memory.update(_rows(hurt, _weak(t=8), t=8), 0, 8)
    memory.update(_rows(hurt[:1], _weak(t=12), t=12), 0, 12)  # (two of the camp killed between the looks, unseen dead)
    assert sorted(memory.known) == [100, 200]
    memory.update(_rows(_unit(100, "nftb", x=CAMP_XY[0], y=CAMP_XY[1], owner=12, hp=60, maxhp=450, vis=0, t=16),
                        _weak(t=16), t=16), 0, 16)  # (the last out of sight)
    memory.update(_rows(_weak(t=20), t=20), 0, 20)  # (then gone from the rows: as last seen, known)
    assert sorted(memory.known) == [100, 200]


def test_the_episode_row_takes_the_counts():
    from warcraftsim import paths
    src = (paths.REPO_ROOT / "warcraftsim" / "fullgame" / "selfplay.py").read_text()
    body = src[src.index("def play_one("):src.index("def film_game(")]
    assert "bots[side].hero_rule_counts()" in body


def test_the_harness_forgets_a_purchase_at_an_items_use():
    """w3sim.j op 7 (an item's use) forgets the unit's purchase under way, before the use and whatever its answer (a town
    portal's point use answers False and acts): an escape during a buy walk had left it pending at home."""
    from warcraftsim import paths
    src = (paths.REPO_ROOT / "warcraftsim" / "harness" / "w3sim.j").read_text()
    op7 = src[src.index("    elseif op == 7 then"):src.index("    elseif op == 8 then")]
    assert op7.index("call W3S_ForgetBuy(u)") < op7.index("UnitUseItemTarget")


# --- bit 16384 (with 2048): the camp test on a hero's moves and buys too -------------------------------------------------

# (the goblin merchant ~190 from its guard's centre, as on Echo Isles; a move on a unit and a buy of a town portal)
VOCAB_MOVES = {**VOCAB, "types": VOCAB["types"] + [code("ngme")],
               "orders": VOCAB["orders"] + [[MOVE_ID, fx.UNIT], [code("stwp"), fx.UNIT]]}
MOVE_UNIT, BUY = 6, 7
MERCHANT = 300
MERCHANT_XY = (CAMP_XY[0] + 190.0, CAMP_XY[1])


def _merchant(t: int = 0) -> np.ndarray:
    return _unit(MERCHANT, "ngme", fx.STRUCTURE, x=MERCHANT_XY[0], y=MERCHANT_XY[1], owner=15, hp=1000, maxhp=1000, t=t)


def test_bit_16384_needs_2048():
    import os
    for v in (16384, 16384 | 1024 | 4096 | 511):
        fx.set_econ_masks(v)
        assert not fx.CAMP_MOVES and not fx.CAMP_MASK
    fx.set_econ_masks(2048)
    assert fx.CAMP_MASK and not fx.CAMP_MOVES
    fx.set_econ_masks(2048 | 16384)
    assert fx.CAMP_MASK and fx.CAMP_MOVES and os.environ["WARCRAFTSIM_ECON_MASK"] == "18432"
    from warcraftsim import paths
    src = (paths.REPO_ROOT / "warcraftsim" / "fullgame" / "selfplay.py").read_text()
    assert "--econ-masks bit 16384 widens bit 2048's camp test: add 2048" in src


@pytest.mark.parametrize("masks", [2048 | 16384, 8191 | 16384])
def test_bit_16384_a_lone_hero_does_not_walk_or_shop_into_a_strong_camp(masks):
    fx.set_econ_masks(masks)
    bot = _bot(VOCAB_MOVES)
    foot = _footmen(0, 1, CAMP_XY[0] - 300, CAMP_XY[1] + 300, first=40)  # (a footman of its own by the camp)
    st = _camp_game(bot, _merchant(), foot)
    assert _send(bot, st, {HERO: (MOVE, CAMP_XY)}) == []
    assert _send(bot, st, {HERO: (SMART_POINT, (CAMP_XY[0] + 400, CAMP_XY[1] - 300))}) == []  # (500 from its centre)
    assert _send(bot, st, {HERO: (SMART_UNIT, MERCHANT)}) == []  # (a right-click on the merchant: a move to it)
    assert _send(bot, st, {HERO: (SMART_UNIT, 40)}) == []  # (on its own footman there)
    assert _send(bot, st, {HERO: (MOVE_UNIT, 40)}) == []
    assert _send(bot, st, {HERO: (BUY, MERCHANT)}) == []  # (its buy at the merchant the camp guards)
    assert _send(bot, st, {HERO: (BUY, 40)}) == []  # (pointed elsewhere: the nearest merchant, the same)
    counts = bot.hero_rule_counts()
    assert (counts["hero_camp_masked_moves"], counts["hero_camp_masked_buys"], counts["hero_camp_masked"]) == (5, 2, 0)
    # attacks counted as before; a move off the camp, to the weak camp, a footman's move: sent
    assert _send(bot, st, {HERO: (ATTACK_POINT, CAMP_XY)}) == [] and bot.hero_camp_masked == 1
    off = (CAMP_XY[0] - 1000, CAMP_XY[1] - 600)
    assert _send(bot, st, {HERO: (MOVE, off)}) == [PointOrder(HERO, MOVE_ID, *_point(bot, off))]
    sent = [] if fx.FUTILE_MASK else [PointOrder(HERO, fx.SMART, *_point(bot, WEAK_XY))]  # (bit 64: refused, not sent)
    assert _send(bot, st, {HERO: (SMART_POINT, WEAK_XY)}) == sent and bot.hero_camp_masked_moves == 5
    assert _send(bot, st, {40: (MOVE, CAMP_XY)}) == [PointOrder(40, MOVE_ID, *_point(bot, CAMP_XY))]
    assert bot.hero_camp_masked_moves == 5 and bot.hero_camp_masked_buys == 2


def test_bit_16384_a_strong_group_shops_and_walks_there():
    from warcraftsim.protocol import Buy
    fx.set_econ_masks(2048 | 16384)
    bot = _bot(VOCAB_MOVES)
    st = _camp_game(bot, _merchant(), _footmen(0, 12, 100.0, 1500.0, first=40))  # (twelve footmen by the hero)
    assert _send(bot, st, {HERO: (BUY, MERCHANT)}) == [Buy(HERO, MERCHANT, code("stwp"))]
    bot = _bot(VOCAB_MOVES)
    st = _camp_game(bot, _merchant(), _footmen(0, 12, 100.0, 1500.0, first=40))
    assert _send(bot, st, {HERO: (MOVE, CAMP_XY)}) == [PointOrder(HERO, MOVE_ID, *_point(bot, CAMP_XY))]
    assert _send(bot, st, {HERO: (SMART_UNIT, MERCHANT)}) == [TargetOrder(HERO, fx.SMART, MERCHANT)]
    assert bot.hero_rule_counts() == {"hero_camp_masked": 0, "hero_camp_masked_moves": 0, "hero_camp_masked_buys": 0}


def test_bit_16384_a_cleared_camp_lets_the_hero_shop():
    from warcraftsim.protocol import Buy
    fx.set_econ_masks(2048 | 16384)
    bot = _bot(VOCAB_MOVES)
    _camp_game(bot, _merchant())
    st = _camp_game(bot, _merchant(), camp=False, t=hr.SETUP_STEPS)  # (the camp removed by the setup: gone)
    assert _send(bot, st, {HERO: (BUY, MERCHANT)}) == [Buy(HERO, MERCHANT, code("stwp"))]


def test_without_bit_16384_moves_and_buys_go_as_before():
    from warcraftsim.protocol import Buy
    fx.set_econ_masks(2048)
    bot = _bot(VOCAB_MOVES)
    st = _camp_game(bot, _merchant())
    assert _send(bot, st, {HERO: (MOVE, CAMP_XY)}) == [PointOrder(HERO, MOVE_ID, *_point(bot, CAMP_XY))]
    assert _send(bot, st, {HERO: (SMART_UNIT, MERCHANT)}) == [TargetOrder(HERO, fx.SMART, MERCHANT)]
    assert _send(bot, st, {HERO: (BUY, MERCHANT)}) == [Buy(HERO, MERCHANT, code("stwp"))]
    assert bot.hero_rule_counts() == {"hero_camp_masked": 0}
