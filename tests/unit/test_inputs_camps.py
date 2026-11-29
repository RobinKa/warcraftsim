"""--inputs-camps (features.CAMPS, herorules.CampSlots; docs/proposals/creeping-analysis-2026-11-29.md, proposal 1): the
map's creep camps as a player knows them (the map's at the first look, then as seen) in fixed slots of the global vector
after --inputs-summary's numbers: place, strength left, cleared, the nearest hero's group against it, since seen. The flag
off gives the global vector as before; a checkpoint without them loads with zero weights for them (the same outputs),
with or without the summary's; one with them in a process without drops them; Adam's state follows."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from warcraftsim.fullgame import features as fx  # noqa: E402
from warcraftsim.fullgame import herorules as hr  # noqa: E402
from warcraftsim.fullgame import teacher as tc  # noqa: E402


def code(s: str) -> int:
    return int.from_bytes(s.encode(), "big")


VOCAB = {"types": [code(c) for c in ("hpea", "htow", "ngol", "Hpal", "hfoo", "nftb", "nkob")],
         "current_orders": [], "upgrades": [], "orders": [[851983, fx.UNIT]], "order_names": {"851983": "attack"}}
EV = np.zeros((0, 5), np.int64)
SEE0, BOTH = 1, 3  # (C_VIS bits: player 0 sees it; both do)
S = fx.STRUCTURE
# (player 0 at the left base, (-2300, 0); three camps by their distance from it)
NEAR_XY, WEAK_XY, FAR_XY = (-1000.0, 1500.0), (1500.0, -1500.0), (2000.0, 2000.0)


@pytest.fixture()
def camps():
    fx.set_inputs(2)
    fx.set_inputs_camps(1)
    yield
    fx.set_inputs_camps(0)
    fx.set_inputs_summary(0)
    fx.set_inputs(1)
    fx.set_econ_masks(0)


def _u(i: int, owner: int, typ: str, x: float, y: float, vis: int = SEE0, flags: int = 0, hp: int = 400,
       maxhp: int | None = None, level: int = 0) -> np.ndarray:
    r = np.zeros(fx.ROW_COLS, np.int64)
    r[fx.C_ID], r[fx.C_TYPE], r[fx.C_OWNER], r[fx.C_X], r[fx.C_Y] = i, code(typ), owner, x, y
    r[fx.C_HP], r[fx.C_MAXHP], r[fx.C_FLAGS], r[fx.C_VIS], r[fx.C_HLEVEL] = hp, maxhp or max(hp, 1), flags, vis, level
    return r


def _strong(vis: int = 0, hp: int = 450, dead: bool = False) -> list:
    cx, cy = NEAR_XY  # (three forest troll berserkers)
    return [_u(100 + k, 12, "nftb", cx + dx, cy + dy, vis, fx.DEAD if dead else 0, hp, 450)
            for k, (dx, dy) in enumerate(((0, 0), (150, 50), (-100, 120)))]


def _weak(vis: int = 0) -> list:
    return [_u(200, 12, "nkob", *WEAK_XY, vis, hp=240)]


def _far(vis: int = 0) -> list:
    return [_u(300 + k, 12, "nkob", FAR_XY[0] + 100 * k, FAR_XY[1], vis, hp=240) for k in range(2)]


def _hero(x: float = -2000.0, y: float = 0.0) -> np.ndarray:
    return _u(5, 0, "Hpal", x, y, flags=fx.HERO, hp=650, level=1)


def _rows(*groups) -> np.ndarray:
    base = [_u(1, 0, "htow", -2300, 0, flags=S, hp=1500), _u(2, 15, "ngol", -2300, 800, BOTH, S, hp=12500)]
    return np.stack(base + [u for g in groups for u in (g if isinstance(g, list) else [g])])


def _view():
    return fx.Encoder(VOCAB).view(0, 1.0, [0, 2])


def _slot(out: np.ndarray, s: int) -> np.ndarray:
    return out.reshape(fx.CAMP_SLOTS, fx.CAMP_PER)[s]


def _power(units: list) -> float:
    return tc._power(np.stack(units))


def test_the_camps_from_the_first_look_in_slots_by_distance(camps):
    """At the first look the map's camps, unseen: by their distance from the player's start, the place in its frame,
    intact, not cleared, never seen; the slots past the map's camps zeros."""
    view = _view()
    out = view.camps(_rows(_hero(), _strong(), _weak(), _far()), EV, 0)
    assert out.shape == (fx.CAMP_F,) and out.dtype == np.float32
    strong = _power(_strong())
    for s, (xy, power) in enumerate(((NEAR_XY, strong), (WEAK_XY, _power(_weak())), (FAR_XY, _power(_far())))):
        row = _slot(out, s)
        cx = xy[0] + (50 / 3 if s == 0 else 50 if s == 2 else 0)  # (the camp's centre: its creeps' mean)
        cy = xy[1] + (170 / 3 if s == 0 else 0)
        assert row[0:2].tolist() == pytest.approx(list(fx._frame_xy1(cx, cy, view.sign)), abs=1e-6)
        assert row[2] == 1 and row[3] == pytest.approx(np.sqrt(power / fx.CAMP_POWER), rel=1e-5) and row[4] == 0
        assert row[8] == 1  # (never in view)
    assert not out[3 * fx.CAMP_PER:].any()  # (three camps: the other slots zeros)
    assert "creeps_known" in view.__dict__ and not fx.CAMP_MASK  # (the memory without bit 2048)


def test_the_camps_as_seen_damaged_and_cleared(camps):
    view = _view()
    view.camps(_rows(_hero(), _strong(), _weak()), EV, 0)
    # seen hurt at a look (every CREEP_LOOK steps): its strength left as seen, seen now
    t = hr.CREEP_LOOK
    out = view.camps(_rows(_hero(), _strong(SEE0, hp=225), _weak()), EV, t)
    row = _slot(out, 0)
    assert row[2] == pytest.approx(0.5) and row[3] == pytest.approx(np.sqrt(_power(_strong(hp=225)) / fx.CAMP_POWER), rel=1e-5)
    assert row[8] == 0 and row[4] == 0
    # out of sight later: as last seen, the seconds since it was seen
    out = view.camps(_rows(_hero(), _strong(0, hp=450), _weak()), EV, 2 * t)
    assert _slot(out, 0)[2] == pytest.approx(0.5) and _slot(out, 0)[8] == pytest.approx(t * view.step_seconds / fx.CAMP_SEEN_S)
    # seen dying: cleared, nothing left; the hero's numbers zeros there
    out = view.camps(_rows(_hero(), _strong(SEE0, hp=0, dead=True), _weak()), EV, 3 * t)
    row = _slot(out, 0)
    assert row[4] == 1 and row[2] == 0 and row[3] == 0 and row[5] == 0 and row[6] == 0
    assert _slot(out, 1)[4] == 0  # (the kobold's camp stands)


def test_the_nearest_heros_group_against_each_camp(camps):
    """The hero alone: the strong camp more than it (masked by bit 2048's test), the kobold less than half of it; with
    twelve footmen by it the group passes the strong camp's margin. No hero alive: -1, far."""
    view = _view()
    hero = _hero()
    out = view.camps(_rows(hero, _strong(), _weak()), EV, 0)
    group, camp, weak = _power([hero]), _power(_strong()), _power(_weak())
    near, kob = _slot(out, 0), _slot(out, 1)
    assert near[5] == pytest.approx(max(np.log2(group / (tc.CREEP_MARGIN * camp)) / 4, -1), rel=1e-5) and near[6] == 0
    assert kob[5] == pytest.approx(min(np.log2(group / (tc.CREEP_MARGIN * weak)) / 4, 1), rel=1e-5) and kob[6] == 1
    assert near[7] == pytest.approx(np.hypot(-2000 - (-1000 + 50 / 3), 0 - (1500 + 170 / 3)) / fx.CAMP_FAR, rel=1e-5)
    memory = view.creeps_known
    assert bool(near[6]) == (not hr.camp_blocked(memory, _rows(hero, _strong(), _weak()), 0, hero, *NEAR_XY))
    foot = [_u(40 + k, 0, "hfoo", -2000 + 30 * k, 100, hp=420) for k in range(12)]
    view = _view()
    out = view.camps(_rows(hero, foot, _strong(), _weak()), EV, 0)
    big = _power([hero] + foot)
    assert big >= tc.CREEP_MARGIN * camp and _slot(out, 0)[6] == 1
    assert _slot(out, 0)[5] == pytest.approx(np.log2(big / (tc.CREEP_MARGIN * camp)) / 4, rel=1e-5)
    # the hero nearest each camp counts: a second one by the kobold
    other = _u(6, 0, "Hpal", WEAK_XY[0] - 300, WEAK_XY[1], flags=fx.HERO, hp=650, level=1)
    out = view.camps(_rows(hero, other, foot, _strong(), _weak()), EV, 1)
    assert _slot(out, 1)[7] > 0.3  # (between the memory's looks: as at the last, every CREEP_LOOK steps)
    out = view.camps(_rows(hero, other, foot, _strong(), _weak()), EV, hr.CREEP_LOOK)
    assert _slot(out, 1)[7] == pytest.approx(300 / fx.CAMP_FAR, rel=1e-5) and _slot(out, 0)[6] == 1
    view = _view()
    out = view.camps(_rows(foot, _strong(), _weak()), EV, 0)  # (no hero alive)
    assert _slot(out, 0)[5] == -1 and _slot(out, 0)[6] == 0 and _slot(out, 0)[7] == 1


def test_camps_the_setup_removed_and_the_player_cleared(camps):
    """A camp the game's setup removed (a late start's) is cleared but no one's; one the player's hero killed is in the
    episode row's camps_cleared_at (the death events' killers), one another player's units killed is not."""
    view = _view()
    view.camps(_rows(_hero(), _strong(), _weak(), _far()), EV, 0)
    out = view.camps(_rows(_hero(), _strong(), _weak()), EV, hr.CREEP_LOOK)  # (the far camp removed by the setup)
    assert _slot(out, 2)[4] == 1 and view.camps_cleared() == []
    t = 2 * hr.CREEP_LOOK
    enemy = _u(60, 1, "hfoo", 0, 0, 0, hp=420)
    ev = np.array([[t, 1, 200, 5, code("nkob")]] + [[t, 1, 100 + k, 60 if k == 0 else 5, code("nftb")] for k in range(3)],
                  np.int64)
    dead = [_u(200, 12, "nkob", *WEAK_XY, SEE0, fx.DEAD, 0, 240)]
    view.camps(_rows(_hero(), enemy, _strong(SEE0, 0, dead=True), dead), ev, t)
    assert view.camps_cleared() == [t * view.step_seconds] * 2  # (the kobold's and the trolls': two of three by the hero)
    view = _view()
    view.camps(_rows(_hero(), _weak()), EV, 0)
    ev = np.array([[4, 1, 200, 60, code("nkob")]], np.int64)
    view.camps(_rows(_hero(), enemy, [_u(200, 12, "nkob", *WEAK_XY, SEE0, fx.DEAD, 0, 240)]), ev, 4)
    assert view.camps_cleared() == []  # (the other player's kill)


def test_death_events_as_lists(camps):
    """View.step hands its events on as lists of rows (fgself-275/276: every game's actor failed with "list indices
    must be integers or slices, not tuple"); an empty list too."""
    view = _view()
    view.camps(_rows(_hero(), _weak()), [], 0)
    t = hr.CREEP_LOOK
    dead = [_u(200, 12, "nkob", *WEAK_XY, SEE0, fx.DEAD, 0, 240)]
    view.camps(_rows(_hero(), dead), [[t, 1, 200, 5, code("nkob")]], t)
    assert view.camps_cleared() == [t * view.step_seconds]


def test_the_memory_runs_without_bit_2048(camps):
    fx.set_econ_masks(0)
    assert not fx.CAMP_MASK
    view = _view()
    view.camps(_rows(_hero(), _strong()), EV, 0)
    assert isinstance(view.__dict__.get("creeps_known"), hr.CreepMemory) and len(view.creeps_known.known) == 3


def test_gx_parts_tell_the_blocks_apart():
    for clock in (0, 3):
        for summ in (0, fx.SUM_F):
            for camps in (0, fx.CAMP_F):
                for flag in (0, 1):
                    if not clock and (summ or camps):
                        continue
                    gx = clock + summ + camps + flag
                    assert fx.gx_parts(gx, bool(flag)) == (clock, summ, camps, flag)
    with pytest.raises(ValueError):
        fx.gx_parts(3 + 7, False)


def _step_globs(rows, me):
    enc = fx.Encoder(VOCAB)
    return enc, enc.view(0, 1.0, [0, 2]).step(rows, me, EV, 7)["glob"]


@pytest.mark.parametrize("summary", [0, 1])
def test_off_the_global_vector_as_before(camps, summary, monkeypatch):
    """With the flag the camps sit after the clock and the summary's; without, the rest of the vector the same numbers,
    G as before."""
    monkeypatch.setattr(fx, "_SUM_TABLES", ({}, frozenset()))
    fx.set_inputs_summary(summary)
    fx.set_inputs_camps(0)
    rows = _rows(_hero(), _strong(), _weak())
    me = np.array([0, 0, 500, 150, 5, 10, 0, 40, 10, 1, 0])
    try:
        enc_off, g_off = _step_globs(rows, me)
    except Exception as e:  # noqa: BLE001 (inputs 2's hero tables: the game's data)
        pytest.skip(f"no game data: {e}")
    assert fx.GX == 3 + summary * fx.SUM_F and not enc_off.CAMPS
    fx.set_inputs_camps(1)
    enc_on, g_on = _step_globs(rows, me)
    assert fx.GX == 3 + summary * fx.SUM_F + fx.CAMP_F and enc_on.G == enc_off.G + fx.CAMP_F
    x = enc_on.G0 + enc_on.ZD + 3 + enc_on.SUM
    assert np.array_equal(np.concatenate([g_on[:x], g_on[x + fx.CAMP_F:]]), g_off)
    assert np.array_equal(g_on[x:x + fx.CAMP_F], _view().camps(rows, EV, 7))
    assert len(fx.describe_spaces(VOCAB)["observation"]["blocks"][0]["features"]) == enc_on.G  # (every number named)


@pytest.fixture()
def game_tables():
    try:  # (model.load prunes the orders by the game's tech tree: techtree.tree)
        from warcraftsim.fullgame.techtree import tree
        tree()
    except Exception as e:  # noqa: BLE001 (the game's tables: not on every machine)
        pytest.skip(f"no game data: {e}")


def _net(G: int, **kw):
    from warcraftsim.fullgame.model import FullGameNet
    torch.manual_seed(0)
    return FullGameNet(n_types=9, n_cur=2, n_orders=2, G=G, d=32, layers=1, priv=fx.PRIV, **kw).eval()


def _encode(net, glob):
    ent, typ = torch.randn(1, 3, fx.F, generator=torch.Generator().manual_seed(1)), torch.tensor([[1, 2, 3]])
    cur, mask = torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.bool)
    with torch.no_grad():
        g, _ = net.encode(ent, typ, cur, mask, glob)
        return g, net.value(g, glob)


@pytest.mark.parametrize("summary_before", [0, 1])
def test_a_checkpoint_without_them_loads_with_the_same_outputs(camps, game_tables, tmp_path, summary_before):
    """A network without the camps (with or without the summary's numbers) loads in a process with both: zero weights
    for what it lacked, its outputs as before; one trained with them in a process without: their columns cut."""
    from warcraftsim.fullgame.model import load
    fx.set_inputs_camps(0)
    fx.set_inputs_summary(summary_before)
    enc = fx.Encoder(VOCAB)
    old = _net(enc.G, gx=fx.GX)
    with torch.no_grad():
        old.glob[0].weight.normal_()  # (every column weighs something)
    torch.save({"config": old.config, "model": old.state_dict(), "vocab": VOCAB}, tmp_path / "old.pt")
    fx.set_inputs_summary(1)
    fx.set_inputs_camps(1)
    net, _ = load(tmp_path / "old.pt")
    x = enc.G0 + 3  # (the summary's start)
    assert net.config["G"] == enc.G + (1 - summary_before) * fx.SUM_F + fx.CAMP_F
    assert net.config["gx"] == 3 + fx.SUM_F + fx.CAMP_F
    w = net.glob[0].weight
    assert not w[:, x + fx.SUM_F:x + fx.SUM_F + fx.CAMP_F].any()
    assert summary_before or not w[:, x:x + fx.SUM_F].any()
    glob_old = torch.randn(1, enc.G)
    have = fx.SUM_F if summary_before else 0
    summ = glob_old[:, x:x + have] if summary_before else torch.rand(1, fx.SUM_F)
    glob = torch.cat([glob_old[:, :x], summ, torch.rand(1, fx.CAMP_F), glob_old[:, x + have:]], 1)
    for a, b in zip(_encode(net, glob), _encode(old, glob_old)):
        assert torch.allclose(a, b, atol=1e-5)
    # one trained with them, in a process with the summary alone: the camps' columns cut, the rest read as it did
    with torch.no_grad():
        net.glob[0].weight[:, x:x + fx.SUM_F + fx.CAMP_F].normal_()
    torch.save({"config": net.config, "model": net.state_dict(), "vocab": VOCAB}, tmp_path / "new.pt")
    fx.set_inputs_camps(0)
    cut, _ = load(tmp_path / "new.pt")
    assert cut.config["gx"] == 3 + fx.SUM_F
    g_cut = torch.cat([glob[:, :x + fx.SUM_F], glob[:, x + fx.SUM_F + fx.CAMP_F:]], 1)
    zero = torch.cat([glob[:, :x + fx.SUM_F], torch.zeros(1, fx.CAMP_F), glob[:, x + fx.SUM_F + fx.CAMP_F:]], 1)
    for a, b in zip(_encode(cut, g_cut), _encode(net, zero)):
        assert torch.allclose(a, b, atol=1e-5)


def test_grow_glob_keeps_the_privileged_flag_last(camps):
    from warcraftsim.fullgame.model import adapt_config, grow_glob
    known = 7
    w = torch.arange(known + 4 + fx.SUM_F, dtype=torch.float32)[None].repeat(2, 1)  # ([known | clock | summary | flag])
    gx = 4 + fx.SUM_F
    cfg = {"G": known + gx + fx.PRIV, "gx": gx, "privileged": True, "priv": fx.PRIV}
    try:
        fx.set_inputs_summary(1)
        fx.set_inputs(2, True)
        new = adapt_config(cfg)
        assert new["gx"] == gx + fx.CAMP_F and new["G"] == cfg["G"] + fx.CAMP_F
        g = grow_glob(w, new, gx, 0, cfg["G"], True)
        assert g.shape == (2, known + gx + fx.CAMP_F)
        k = known + 3 + fx.SUM_F
        assert g[0, :k].tolist() == list(range(k)) and not g[0, k:-1].any()
        assert g[0, -1] == k  # (the flag's weights where the flag is)
    finally:
        fx.set_inputs(2, False)


def test_adams_state_follows_the_camps(camps, game_tables, tmp_path):
    from warcraftsim.fullgame.model import load
    from warcraftsim.fullgame.selfplay import load_optimizer
    fx.set_inputs_camps(0)
    enc = fx.Encoder(VOCAB)
    old = _net(enc.G, gx=fx.GX)
    opt = torch.optim.Adam(old.parameters(), lr=1e-3)
    _ent = torch.randn(1, 2, fx.F)
    g, _ = old.encode(_ent, torch.tensor([[1, 2]]), torch.zeros(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool),
                      torch.randn(1, enc.G))
    old.value(g).sum().backward()
    opt.step()
    torch.save({"config": old.config, "model": old.state_dict(), "vocab": VOCAB}, tmp_path / "c.pt")
    torch.save(opt.state_dict(), tmp_path / "c.adam")
    fx.set_inputs_camps(1)
    net, _ = load(tmp_path / "c.pt")
    opt2 = torch.optim.Adam(net.parameters(), lr=1e-3)
    assert load_optimizer(opt2, tmp_path / "c.pt", torch.device("cpu"), 1e-3)
    st = opt2.state[net.glob[0].weight]["exp_avg"]
    x = enc.G0 + 3
    before = opt.state[old.glob[0].weight]["exp_avg"]
    assert st.shape == net.glob[0].weight.shape and not st[:, x:x + fx.CAMP_F].any()
    assert torch.equal(torch.cat([st[:, :x], st[:, x + fx.CAMP_F:]], 1), before)


# Echo Isles' camps' centres (fgself-276's late states, all 70 creeps): each side's own G, T, K, M7, the 71.5 camp, the far
# corner (~147) and the inner southern one (~53); the middle's north camp and the goblin merchant's guard
ECHO = ((-5184.0, 2944.0), (4672.0, 2944.0))
ECHO_CAMPS = {"left": [(-5620, 679), (-3333, 4453), (-6324, -769), (-3472, -847), (-4661, -2917), (-6454, -3565),
                       (-3130, -3666)],
              "right": [(5198, 813), (2878, 4444), (5832, -778), (2824, -725), (4139, -2977), (6013, -4621), (2820, -3792)],
              "middle": [(-251, 2977), (-240, -3144)]}


def test_a_slot_holds_the_same_camp_for_both_sides(camps):
    """Echo Isles' creeps are not placed mirrored: by distance from each side's own start its far-corner camp and its
    inner southern one came the other way round (left 6,632 / 6,922, right 7,683 / 6,985), so the left side's slot 6
    held its corner and the right side's its inner camp (one network plays both). Now each slot holds the same camp of
    each side's own (herorules.slot_order: the right side's the left side's mirror partners), the middle's their own."""
    old = fx.STARTS, fx.BIN_RANGE
    fx.set_geometry(ECHO, 2.75)
    try:
        units, i = [], 400
        for xs in ECHO_CAMPS.values():
            for x, y in xs:
                units.append(_u(i, 12, "nkob", x, y, 0, hp=240))
                i += 1
        rows = np.stack(units)
        out = {}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            mem = hr.CreepMemory()
            mem.update(rows, 0, 0)
            slots = hr.CampSlots(mem, sign)
            assert slots.n == 16
            out[side] = [(round(float(x)), round(float(y))) for x, y in zip(slots.cx, slots.cy)]
        left, right = out["left"], out["right"]
        lx, ly = fx.own_start(1.0)
        d = [np.hypot(x - lx, y - ly) for x, y in left]
        assert d == sorted(d)  # (the left side's order as before: by distance from its start)
        mirror = {tuple(a): tuple(b) for a, b in zip(ECHO_CAMPS["left"], ECHO_CAMPS["right"])}
        back = {b: a for a, b in mirror.items()}
        middle = set(map(tuple, ECHO_CAMPS["middle"]))
        for s in range(16):  # (slot s: the left side's camp and its mirror partner, the middle camps their own)
            a, b = left[s], right[s]
            assert (mirror.get(a) == b) or (back.get(a) == b) or (a in middle and a == b), (s, a, b)
            assert (a in mirror) == (b in back)  # (each side's own camps first: the left's own, the right's own)
        corner, inner = (-6454, -3565), (-3130, -3666)
        assert left.index(corner) == right.index((6013, -4621)) and left.index(inner) == right.index((2820, -3792))
        rx, ry = fx.own_start(-1.0)  # (by distance alone the right side had them the other way round)
        assert np.hypot(6013 - rx, -4621 - ry) > np.hypot(2820 - rx, -3792 - ry)
        assert np.hypot(corner[0] - lx, corner[1] - ly) < np.hypot(inner[0] - lx, inner[1] - ly)
    finally:
        fx.set_geometry(*old)
