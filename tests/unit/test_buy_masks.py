"""--econ-masks bit 8192 (shopitems.buy_masked, View.buy_masks; docs/proposals/items-analysis-2026-11-29.md, proposal 1):
no detours, no futile buys. A hero's item only with a shop that sells it within shopitems.BUY_NEAR, no dust of appearance
before the player has seen an enemy that can turn invisible, never the tome of retraining, no second town portal or dust
held, and with bit 1024 no town portal sold: in the network's mask while no hero may buy it, and for the hero given the
order in the agent (not sent, buys_masked). The teacher's town portal lesson only within the mask's reach. Off: as before."""

import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from warcraftsim.fullgame import features as fx  # noqa: E402
from warcraftsim.protocol import Buy, DropItem  # noqa: E402


def code(s: str) -> int:
    return int.from_bytes(s.encode(), "big")


VOCAB = {"types": [code(c) for c in ("Hpal", "hbar", "halt", "htow", "hpea", "hvlt", "Hamg", "hkee", "Obla", "ushd")],
         "current_orders": [], "upgrades": [],
         "orders": [[852092, fx.UNIT], [code("AHhb"), fx.SKILL], [852008, fx.IMMEDIATE], [852008, fx.UNIT], [851983, fx.UNIT],
                    [code("hfoo"), fx.IMMEDIATE], [code("Hamg"), fx.IMMEDIATE]],
         "order_names": {"852092": "holybolt", "851983": "attack"}}
T = 2000  # (game second 1,000: every ware of the merchant's in stock)
HERO, MAGE, KEEP, VAULT, MERCHANT, BLADEMASTER = 1, 7, 2, 3, 6, 40
VAULT_XY, MERCHANT_XY = (900, 0), (4000, 0)


def _row(i: int, typ: str, flags: int = 0, owner: int = 0, x: float = 0, y: float = 0, items=(), vis: int = 3) -> np.ndarray:
    r = np.zeros(fx.ROW_COLS, np.int64)
    r[fx.C_ID], r[fx.C_TYPE], r[fx.C_OWNER], r[fx.C_X], r[fx.C_Y] = i, code(typ), owner, x, y
    r[fx.C_HP], r[fx.C_MAXHP], r[fx.C_FLAGS], r[fx.C_VIS] = 400, 400, flags, vis
    for k, it in enumerate(items):
        r[fx.C_ITEM0 + k] = code(it) if it else 0
    return r


@pytest.fixture()
def game_tables():
    try:
        from warcraftsim.fullgame.herodata import hero_table, item_table
        from warcraftsim.fullgame.neutral import stock_times
        from warcraftsim.fullgame.techtree import tree
        hero_table(), item_table(), tree(), stock_times()
    except Exception as e:  # noqa: BLE001 (the game's tables: not on every machine)
        pytest.skip(f"no game data: {e}")
    fx.set_inputs(2)
    fx.set_masks(True, True)
    fx.set_neutral(1)
    fx.set_shop_items(1)
    yield
    fx.set_inputs(1)
    fx.set_masks(False, False)
    fx.set_neutral(0)
    fx.set_shop_items(0)
    fx.set_econ_masks(0)


def _vocab():
    from warcraftsim.fullgame import neutral, shopitems
    return shopitems.extend(neutral.extend_vocab(VOCAB))


def _bot(v=None):
    from warcraftsim.fullgame.play import BCAgent
    v = v or _vocab()
    bot = BCAgent(None, v, 0, None)
    bot.enc = fx.Encoder(v, np.zeros((len(v["orders"]) + 1, 3), np.int64))  # (every order paid for: the masks alone)
    bot.view = bot.enc.view(0, 1.0, [0, 1])
    bot.trees, bot.building_since = {}, {}
    return bot


def _rows(hero_xy=(0, 0), items=(), others=()) -> np.ndarray:
    """The hero, a keep, a vault 900 from the hero's (0, 0), the goblin merchant 4,000 from it, and `others`."""
    return np.stack([_row(HERO, "Hpal", fx.HERO, x=hero_xy[0], y=hero_xy[1], items=items),
                     _row(KEEP, "hkee", fx.STRUCTURE, x=500), _row(VAULT, "hvlt", fx.STRUCTURE, x=VAULT_XY[0]),
                     _row(MERCHANT, "ngme", fx.STRUCTURE, owner=15, x=MERCHANT_XY[0]), *others])


def _step(bot, rows, t: int = T) -> dict:
    bot.t = t
    bot.me = me = np.asarray([t, 0, 5000, 5000, 5, 60, 0])
    bot.rows = rows
    return bot.view.step(rows, me, np.zeros((0, 5), np.int64), t)


def _oix(bot) -> dict:
    return {tuple(o): c for c, o in enumerate(bot.enc.vocab["orders"], start=1)}


def _cls(bot, item: str) -> int:
    return _oix(bot)[(code(item), fx.UNIT)]


def _buy(bot, st, item: str, unit: int = HERO, pointed: int | None = None) -> list:
    """`unit`'s buy order of `item` (pointing at unit `pointed`, else itself) -> the step's commands."""
    n = st["n_own"]
    order, tgt = [0] * n, [0] * n
    j = st["index"][unit]
    order[j] = _cls(bot, item)
    tgt[j] = st["index"][pointed if pointed is not None else unit]
    bot.buying_since = {}
    return bot.commands(st, order, tgt, [0] * n, [0] * n)


def test_the_flag_is_bit_8192():
    for v in (0, 4095, 8191):
        fx.set_econ_masks(v)
        assert not fx.BUY_MASK
    fx.set_econ_masks(8192)
    assert fx.BUY_MASK and not (fx.HERO_ESCAPE or fx.CAMP_MASK or fx.ECON_MASK or fx.GOLD_CAP)
    fx.set_econ_masks(8191 + 8192)
    assert fx.BUY_MASK and fx.HERO_ESCAPE and fx.ESCAPE_LATE and fx.GOLD_CAP
    fx.set_econ_masks(0)


def test_buy_masked_reasons():
    from warcraftsim.fullgame import shopitems as si
    hero = _row(HERO, "Hpal", fx.HERO, items=("stwp", "phea"))
    assert si.buy_masked(code("tret"), hero, True) == "tome"
    assert si.buy_masked(code("dust"), hero, False) == "dust" and si.buy_masked(code("dust"), hero, True) is None
    assert si.buy_masked(code("stwp"), hero, True) == "held"
    assert si.buy_masked(code("dust"), _row(HERO, "Hpal", fx.HERO, items=("dust",)), True) == "held"
    assert si.buy_masked(code("phea"), hero, False) is None  # (a second potion: not one of ONE_HELD)
    assert si.buy_masked(code("phea"), hero, False, in_reach=False) == "far"
    assert si.buy_masked(code("stwp"), hero[: fx.C_ITEM0], True) is None  # (no item columns: nothing held known)


@pytest.mark.parametrize("bit", [0, 8192])
def test_in_range_and_out_of_range(game_tables, bit):
    """A clarity potion at the vault 900 from the hero: in reach; the hero 500 farther: out of reach, masked (in the
    network's mask and for the hero given the order) with the bit, bought as before without it."""
    fx.set_econ_masks(bit)
    bot = _bot()
    st = _step(bot, _rows())
    assert st["avail"][_cls(bot, "plcl")]
    assert _buy(bot, st, "plcl") == [Buy(HERO, VAULT, code("plcl"))]
    st = _step(bot, _rows(hero_xy=(-500, 0)))
    assert bool(st["avail"][_cls(bot, "plcl")]) is (not bit)
    assert _buy(bot, st, "plcl") == ([] if bit else [Buy(HERO, VAULT, code("plcl"))])
    assert getattr(bot, "buys_masked", {}) == ({"far": 1} if bit else {})
    # a town portal pointed at the far merchant: the vault in reach with the bit (the pointed one as before without)
    st = _step(bot, _rows())
    assert _buy(bot, st, "stwp", pointed=MERCHANT) == [Buy(HERO, VAULT if bit else MERCHANT, code("stwp"))]
    # at the merchant: its wares in reach
    st = _step(bot, _rows(hero_xy=(MERCHANT_XY[0] - 600, 0)))
    assert st["avail"][_cls(bot, "cnob")] and st["avail"][_cls(bot, "stwp")]
    assert _buy(bot, st, "cnob") == [Buy(HERO, MERCHANT, code("cnob"))]


@pytest.mark.parametrize("bit", [0, 8192])
def test_dust_before_and_after_an_invisible_capable_enemy(game_tables, bit):
    """At the merchant: dust masked until the player has seen an enemy blademaster (one seen only by the other player
    does not count), then for the rest of the game; without the bit as before."""
    fx.set_econ_masks(bit)
    bot = _bot()
    at = (MERCHANT_XY[0] - 600, 0)
    st = _step(bot, _rows(hero_xy=at))
    assert bool(st["avail"][_cls(bot, "dust")]) is (not bit)
    assert _buy(bot, st, "dust") == ([] if bit else [Buy(HERO, MERCHANT, code("dust"))])
    unseen = _row(BLADEMASTER, "Obla", fx.HERO, owner=1, x=-3000, vis=2)  # (player 1's own sight only)
    st = _step(bot, _rows(hero_xy=at, others=[unseen]))
    assert bool(st["avail"][_cls(bot, "dust")]) is (not bit) and not bot.view.invis_seen
    seen = _row(BLADEMASTER, "Obla", fx.HERO, owner=1, x=-3000, vis=3)
    st = _step(bot, _rows(hero_xy=at, others=[seen]))
    assert st["avail"][_cls(bot, "dust")] and bot.view.invis_seen is bool(bit)
    st = _step(bot, _rows(hero_xy=at))  # (out of sight again: seen once is enough)
    assert st["avail"][_cls(bot, "dust")]
    assert _buy(bot, st, "dust") == [Buy(HERO, MERCHANT, code("dust"))]
    assert getattr(bot, "buys_masked", {}) == ({"dust": 1} if bit else {})


def test_shade_crypt_fiend_sorceress_count(game_tables):
    from warcraftsim.fullgame import shopitems as si
    fx.set_econ_masks(8192)
    assert {"Obla", "ushd", "hsor", "ucry", "earc", "esen", "Emoo"} == set(si.INVIS_TYPES)
    for typ in ("ushd", "ucry", "hsor", "earc"):
        bot = _bot()
        _step(bot, _rows(others=[_row(BLADEMASTER, typ, owner=1, x=-3000)]))
        assert bot.view.invis_seen
    bot = _bot()
    _step(bot, _rows(others=[_row(BLADEMASTER, "hfoo", owner=1, x=-3000)]))  # (a footman: nothing hidden)
    assert not bot.view.invis_seen


@pytest.mark.parametrize("bit", [0, 8192])
def test_tome_of_retraining(game_tables, bit):
    fx.set_econ_masks(bit)
    bot = _bot()
    st = _step(bot, _rows(hero_xy=(MERCHANT_XY[0] - 600, 0)))
    assert bool(st["avail"][_cls(bot, "tret")]) is (not bit)
    assert _buy(bot, st, "tret") == ([] if bit else [Buy(HERO, MERCHANT, code("tret"))])
    assert getattr(bot, "buys_masked", {}) == ({"tome": 1} if bit else {})


@pytest.mark.parametrize("bit", [0, 8192])
def test_a_second_portal_or_dust(game_tables, bit):
    """A hero holding a town portal buys no second; another hero without one may (the class stays open for it); dust
    alike once dust is open."""
    fx.set_econ_masks(bit)
    bot = _bot()
    at = (MERCHANT_XY[0] - 600, 0)
    seen = _row(BLADEMASTER, "Obla", fx.HERO, owner=1, x=-3000)
    st = _step(bot, _rows(hero_xy=at, items=("stwp", "dust"), others=[seen]))
    assert bool(st["avail"][_cls(bot, "stwp")]) is (not bit) and bool(st["avail"][_cls(bot, "dust")]) is (not bit)
    assert st["avail"][_cls(bot, "cnob")]  # (another item: open)
    assert _buy(bot, st, "stwp") == ([] if bit else [Buy(HERO, MERCHANT, code("stwp"))])
    assert _buy(bot, st, "dust") == ([] if bit else [Buy(HERO, MERCHANT, code("dust"))])
    assert getattr(bot, "buys_masked", {}) == ({"held": 2} if bit else {})
    mage = _row(MAGE, "Hamg", fx.HERO, x=at[0], y=200)
    st = _step(bot, _rows(hero_xy=at, items=("stwp", "dust"), others=[seen, mage]))
    assert st["avail"][_cls(bot, "stwp")] and st["avail"][_cls(bot, "dust")]
    assert _buy(bot, st, "stwp", unit=MAGE) == [Buy(MAGE, MERCHANT, code("stwp"))]


def test_off_the_mask_and_commands_are_as_before(game_tables):
    """Bit off: buy_masks never runs (no class taken out, no reason counted, no rows' fields) and every buy goes out as
    before, far, dust, tome and a second portal alike; with the bit in a state where nothing is masked, the same mask."""
    fx.set_econ_masks(0)
    off = _bot()
    far = _rows(hero_xy=(-3000, 0), items=("stwp",))
    st = _step(off, far)
    for item in ("plcl", "dust", "tret", "stwp", "cnob"):
        assert st["avail"][_cls(off, item)]
        assert len(_buy(off, st, item)) == 1
    assert off.view.buy_classes_masked == 0 and not off.view.invis_seen and "buys_masked" not in off.__dict__
    assert off.hero_rule_counts() == {}
    # the same open state with the bit and without: the same mask
    seen = _row(BLADEMASTER, "Obla", fx.HERO, owner=1, x=-3000)
    rows = _rows(hero_xy=(MERCHANT_XY[0] - 600, 0), others=[seen, _row(MAGE, "Hamg", fx.HERO, x=200)])
    a = _step(_bot(), rows)["avail"].copy()
    fx.set_econ_masks(8192)
    on = _bot()
    b = _step(on, rows)["avail"]
    tret = _cls(on, "tret")
    assert np.array_equal(np.delete(a, tret), np.delete(b, tret)) and a[tret] and not b[tret]


def test_rows_count_masked_buys(game_tables):
    """The episode row's fields (hero_rule_counts): the buy orders not sent by reason, the sales not sent, and the item
    classes the network's mask took out, summed over the steps (each step: those open without the bit and shut with it)."""
    fx.set_econ_masks(0)
    rows = [_rows(hero_xy=(-500, 0)), _rows(hero_xy=(MERCHANT_XY[0] - 600, 0), items=("stwp",))]
    shut = []
    for r in rows:
        a = _step(_bot(), r)["avail"].copy()
        fx.set_econ_masks(8192)
        b = _step(_bot(), r)["avail"]
        shut.append(int((a & ~b).sum()))
        fx.set_econ_masks(0)
    assert all(shut)
    fx.set_econ_masks(8192)
    bot = _bot()
    st = _step(bot, rows[0])
    _buy(bot, st, "plcl")
    st = _step(bot, rows[1])
    _buy(bot, st, "tret")
    _buy(bot, st, "stwp")
    _buy(bot, st, "dust")
    assert bot.hero_rule_counts() == {"buys_masked": {"far": 1, "tome": 1, "held": 1, "dust": 1}, "sells_masked": 0,
                                      "buy_classes_masked": sum(shut)}
    assert bot.futile_orders == 4


def test_the_portal_lesson_within_the_masks_reach(game_tables):
    """The teacher's town portal at the goblin merchant: from up to NEAR_MERCHANT (2,500) without the bit, within
    BUY_NEAR (1,000) with it, where the mask lets the policy buy it."""
    from warcraftsim.fullgame import shopitems as si
    from warcraftsim.fullgame import teacher as tc
    assert si.BUY_NEAR <= tc.NEAR_MERCHANT
    player = SimpleNamespace(gold=1000, lumber=500, food_used=30, food_cap=60, start_x=-2000.0, start_y=0.0)

    def lessons(dist: float) -> list:
        rows = np.stack([_row(HERO, "Hpal", fx.HERO, x=MERCHANT_XY[0] - dist), _row(KEEP, "hkee", fx.STRUCTURE, x=-3000),
                         _row(MERCHANT, "ngme", fx.STRUCTURE, owner=15, x=MERCHANT_XY[0])])
        out = tc.Teacher(0, "human", random.Random(0)).commands(rows, player, 500.0, 1000)
        return [c for c in out if isinstance(c, Buy) and c.item == tc.PORTAL]
    fx.set_econ_masks(0)
    assert lessons(1500.0) == [Buy(HERO, MERCHANT, tc.PORTAL)] and lessons(900.0)
    fx.set_econ_masks(8192)
    assert lessons(1500.0) == [] and lessons(900.0) == [Buy(HERO, MERCHANT, tc.PORTAL)]


def test_no_town_portal_sold_with_the_escape(game_tables):
    """--full-vocab's sale of a slot: with bits 8192 and 1024 not a town portal (the escape reads it): out of the
    player's mask while no hero holds another item there, and not sent for the hero given it; another item, or either
    bit alone, as before."""
    try:
        from warcraftsim.fullgame import fullvocab
        fullvocab.tables(), fullvocab.universe("human")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no game data: {e}")
    fx.set_spells(1)
    fx.set_full_vocab(1)
    try:
        v = fullvocab.extend(VOCAB)
        sell = {tuple(o): c for c, o in enumerate(v["orders"], start=1)}[(fullvocab.SELL0, fx.UNIT)]

        def run(masks: int, item: str):
            fx.set_econ_masks(masks)
            bot = _bot(v)
            st = _step(bot, np.stack([_row(HERO, "Hpal", fx.HERO, x=3600, items=(item,)),
                                      _row(MERCHANT, "ngme", fx.STRUCTURE, owner=15, x=MERCHANT_XY[0])]))
            n = st["n_own"]
            order, tgt = [0] * n, [0] * n
            order[st["index"][HERO]] = sell
            tgt[st["index"][HERO]] = st["index"][MERCHANT]
            return bool(st["avail"][sell]), bot.commands(st, order, tgt, [0] * n, [0] * n), bot
        ok, cmds, bot = run(8192 | 1024, "stwp")
        assert not ok and cmds == [] and bot.sells_masked == 1 and bot.hero_rule_counts()["sells_masked"] == 1
        for masks, item in ((8192 | 1024, "phea"), (8192, "stwp"), (1024, "stwp"), (0, "stwp")):
            ok, cmds, bot = run(masks, item)
            assert ok and cmds == [DropItem(HERO, 0, target=MERCHANT)] and not getattr(bot, "sells_masked", 0)
    finally:
        fx.set_spells(0)
        fx.set_full_vocab(0)
