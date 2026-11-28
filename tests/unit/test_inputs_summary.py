"""--inputs-summary (features.View.summary; docs/proposals/loss-analysis-2026-11-28.md, item 3): the fortress, the air
and the economy as global numbers after the clock, from what the player sees; the flag off gives the global vector as
before; a checkpoint without them loads with zero weights for them (the same outputs), one with them in a process
without drops them; Adam's state follows."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from warcraftsim.fullgame import features as fx  # noqa: E402


def code(s: str) -> int:
    return int.from_bytes(s.encode(), "big")


# (hand-made tables: the costs, and the types that hit air; the game's own are objects.unit_table and air_hitters)
COST = {code("ugar"): 215, code("hgry"): 350, code("hrif"): 235, code("uzg2"): 320, code("Hpal"): 525}
HITS_AIR = frozenset({code("hrif"), code("ugar")})
VOCAB = {"types": [code(c) for c in ("hpea", "htow", "ngol", "uzg2", "unpl", "ugar", "hrif", "hgtw")],
         "current_orders": [], "upgrades": [], "orders": [[851983, fx.UNIT]], "order_names": {"851983": "attack"}}
EV = np.zeros((0, 5), np.int64)
SEE0, SEE1, BOTH = 1, 2, 3  # (C_VIS bits: player 0 sees it, player 1 does, both)


@pytest.fixture()
def summary(monkeypatch):
    monkeypatch.setattr(fx, "_SUM_TABLES", (COST, HITS_AIR))
    fx.set_inputs(2)
    fx.set_inputs_summary(1)
    yield
    fx.set_inputs_summary(0)
    fx.set_inputs(1)


def _u(i: int, owner: int, typ: str, x: float, y: float, vis: int = SEE0, flags: int = 0, hp: int = 400,
       order: int = 0) -> np.ndarray:
    r = np.zeros(fx.ROW_COLS, np.int64)
    r[fx.C_ID], r[fx.C_TYPE], r[fx.C_OWNER], r[fx.C_X], r[fx.C_Y] = i, code(typ), owner, x, y
    r[fx.C_HP], r[fx.C_MAXHP], r[fx.C_FLAGS], r[fx.C_VIS], r[fx.C_ORDER] = hp, max(hp, 1), flags, vis, order
    return r


def _view():
    return fx.Encoder(VOCAB).view(0, 1.0, [0, 2])  # (player 0, the left base: the enemy's start is (2300, 0))


S = fx.STRUCTURE


def test_the_fortress_as_seen(summary):
    view = _view()
    me = _u(1, 0, "hpea", -2000, 0, flags=fx.WORKER)
    rows = [me,
            _u(10, 1, "uzg2", 2400, 100, BOTH, S, hp=550),  # (seen, near the enemy's hall)
            _u(11, 1, "uzg2", 2600, -200, SEE1, S, hp=550),  # (unseen: never counted)
            _u(12, 1, "uzig", 2200, 300, BOTH, S, hp=550),  # (a plain ziggurat: a farm, no tower)
            _u(13, 1, "hgtw", -400, 2500, BOTH, S, hp=500),  # (seen, far from the hall)
            _u(14, 1, "unpl", 2300, 0, BOTH, S, hp=2000)]
    out = view.summary(np.stack(rows), None, 0)
    assert out[0:3].tolist() == pytest.approx([2 / 10, 1050 / 5000, 1 / 10])
    # out of sight, hurt meanwhile: as last seen
    rows[1] = _u(10, 1, "uzg2", 2400, 100, SEE1, S, hp=100)
    rows[4] = _u(13, 1, "hgtw", -400, 2500, SEE1, S, hp=500)
    out = view.summary(np.stack(rows), None, 1)
    assert out[0:3].tolist() == pytest.approx([2 / 10, 1050 / 5000, 1 / 10])
    # its place in sight again (one of the player's units within SIGHT) and the tower not seen there: gone
    rows[0] = _u(1, 0, "hpea", -400, 1900, flags=fx.WORKER)
    out = view.summary(np.stack(rows), None, 2)
    assert out[0:3].tolist() == pytest.approx([1 / 10, 550 / 5000, 1 / 10]) and view.towers_seen() == 1
    rows[1] = _u(10, 1, "uzg2", 2400, 100, BOTH, S | fx.DEAD, hp=0)  # (seen dying: at once)
    assert view.summary(np.stack(rows), None, 3)[0:3].tolist() == [0, 0, 0] and view.towers_seen() == 0


def test_the_main_hall_is_the_one_known_nearest_the_enemys_start(summary):
    view = _view()
    me = _u(1, 0, "hpea", -2000, 0, flags=fx.WORKER)
    rows = [me, _u(10, 1, "uzg2", 600, 3000, BOTH, S, hp=550), _u(14, 1, "unpl", 1500, 3000, BOTH, S)]
    assert view.summary(np.stack(rows), None, 0)[2] == pytest.approx(1 / 10)  # (the hall it knows)
    view = _view()
    assert view.summary(np.stack(rows[:2]), None, 0)[2] == 0  # (none known: the enemy's start, ~3,450 away)


def test_the_air(summary):
    view = _view()
    own = [_u(1, 0, "hrif", -2000, 0), _u(2, 0, "hrif", -2000, 50), _u(3, 0, "Hpal", -2000, 90, flags=fx.HERO),
           _u(4, 0, "hgtw", -2100, 0, flags=S)]  # (a hero and a tower: no units that hit air)
    air = [_u(20, 1, "ugar", 0, 0, BOTH, fx.FLYING), _u(21, 1, "ugar", 100, 0, SEE1, fx.FLYING),  # (one unseen)
           _u(22, 1, "hgry", 200, 0, BOTH)]  # (no flying flag: ground)
    out = view.summary(np.stack(own + air), None, 0)
    assert out[3:7].tolist() == pytest.approx([1 / 10, 215 / 3000, 2 / 20, 470 / 3000])
    gone = [_u(20, 1, "ugar", 0, 0, SEE1, fx.FLYING)]
    assert view.summary(np.stack(own + gone), None, 100)[3] == pytest.approx(1 / 10)  # (50 s ago: remembered)
    assert view.summary(np.stack(own + gone), None, 121)[3:5].tolist() == [0, 0]  # (past 60 s: forgotten)
    view.summary(np.stack(own + air), None, 130)
    dead = [_u(20, 1, "ugar", 0, 0, BOTH, fx.FLYING | fx.DEAD)]
    assert view.summary(np.stack(own + dead), None, 131)[3] == 0  # (seen dying)


def test_gold_workers_per_mine_and_jobs(summary):
    view = _view()
    H = fx.HARVEST
    rows = [_u(1, 0, "htow", -2300, 0, flags=S), _u(2, 15, "ngol", -2300, 800, BOTH, S),
            _u(3, 0, "htow", -2300, -3000, flags=S | fx.CONSTRUCTING),  # (a hall's frame at a second mine: no workers)
            _u(4, 15, "ngol", -2300, -3700, BOTH, S),
            _u(5, 15, "ngol", 2300, 800, 0, S),  # (a mine it does not see)
            _u(6, 15, "ngol", 0, 3000, BOTH, S | fx.HIDDEN_FLAG)]  # (the plain mine under a haunted one: none)
    w = [_u(100 + k, 0, "hpea", -2300 + 40 * k, 500, flags=fx.WORKER, order=H) for k in range(5)]  # (the start's)
    w.append(_u(110, 0, "hpea", -2300, 800, flags=fx.WORKER | fx.HIDDEN_FLAG, order=H))  # (inside the mine)
    w += [_u(120, 0, "hpea", -2600, -300, flags=fx.WORKER, order=H), _u(121, 0, "hpea", -2600, 300, flags=fx.WORKER,
                                                                         order=fx.SMART)]
    view.assign.update({120: "lumber", 121: "lumber"})  # (the agent sent them to the trees)
    w += [_u(130, 0, "hpea", -2500, 0, flags=fx.WORKER),  # (idle)
          _u(131, 0, "hpea", -2000, 200, flags=fx.WORKER, order=code("hhou")),  # (on its way to build a farm)
          _u(132, 0, "ugho", -2700, 0, order=H)]  # (a ghoul harvesting: lumber, no worker flag)
    out = view.summary(np.stack(rows + w), None, 0)
    assert out[7:13].tolist() == pytest.approx([6 / 2 / 5, 6 / 5, 6 / 20, 3 / 20, 1 / 10, 1 / 10])
    view.mine_of[104], view.assign[104] = 4, "gold"  # (one the agent sent to the second mine: counted there)
    out = view.summary(np.stack(rows + w), None, 1)
    assert out[7:10].tolist() == pytest.approx([3 / 5, 5 / 5, 6 / 20])


def test_gold_gathered_in_the_last_minute(summary):
    view = _view()
    rows = np.stack([_u(1, 0, "hpea", -2000, 0, flags=fx.WORKER)])

    def me(g, lu):
        return np.array([0, 0, 500, 150, 5, 10, 0, g, lu, 1, 0])
    for t in range(200):  # (a step: 0.5 s; 10 gold and 4 lumber a step)
        out = view.summary(rows, me(10 * t, 4 * t), t)
    assert out[13:15].tolist() == pytest.approx([10 * 120 / 1000, 4 * 120 / 1000])  # (the last 60 s: 120 steps)
    view = _view()
    for t in range(20):
        out = view.summary(rows, me(10 * t, 0), t)
    assert out[13] == pytest.approx(10 * 19 / 1000)  # (a game younger than a minute: since its start)
    assert view.summary(rows, None, 21)[13] == 0  # (no player row)


def test_off_the_global_vector_as_before(summary):
    """With the flag the summary sits after the clock; without, the rest of the vector is the same numbers, G as before
    (the clock's 3, no more)."""
    fx.set_inputs_summary(0)
    e = fx.Encoder(VOCAB)
    assert fx.GX == 3 and e.G == e.G0 + e.ZD + 3 + fx.PRIV + e.VT
    rows = np.stack([_u(1, 0, "hpea", -2000, 0, flags=fx.WORKER, order=fx.HARVEST), _u(2, 15, "ngol", -2000, 700, BOTH, S),
                     _u(10, 1, "uzg2", 2400, 100, BOTH, S, hp=550)])
    me = np.array([0, 0, 500, 150, 5, 10, 0, 40, 10, 1, 0])
    enc_off = fx.Encoder(VOCAB)
    try:
        st_off = enc_off.view(0, 1.0, [0, 2]).step(rows, me, EV, 7)
    except Exception as e:  # noqa: BLE001 (inputs 2's hero tables: the game's data)
        pytest.skip(f"no game data: {e}")
    fx.set_inputs_summary(1)
    enc_on = fx.Encoder(VOCAB)
    assert fx.GX == 3 + fx.SUM_F and enc_on.G == enc_off.G + fx.SUM_F and enc_on.SUM == fx.SUM_F and not enc_off.SUM
    st_on = enc_on.view(0, 1.0, [0, 2]).step(rows, me, EV, 7)
    x = enc_on.G0 + enc_on.ZD + 3
    g_on, g_off = st_on["glob"], st_off["glob"]
    assert np.array_equal(np.concatenate([g_on[:x], g_on[x + fx.SUM_F:]]), g_off)
    assert g_on[x] == pytest.approx(0.1) and g_on[x + 9] == pytest.approx(1 / 20)  # (a tower seen; one gold worker)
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


def test_a_checkpoint_without_them_loads_with_the_same_outputs(summary, game_tables, tmp_path):
    from warcraftsim.fullgame.model import load
    fx.set_inputs_summary(0)
    enc = fx.Encoder(VOCAB)
    old = _net(enc.G, gx=fx.GX)
    with torch.no_grad():
        old.glob[0].weight.normal_()  # (every column weighs something)
    torch.save({"config": old.config, "model": old.state_dict(), "vocab": VOCAB}, tmp_path / "old.pt")
    fx.set_inputs_summary(1)
    net, _ = load(tmp_path / "old.pt")
    x = enc.G0 + 3
    assert net.config["G"] == enc.G + fx.SUM_F and net.config["gx"] == 3 + fx.SUM_F
    assert not net.glob[0].weight[:, x:x + fx.SUM_F].any()
    glob_old = torch.randn(1, enc.G)
    glob = torch.cat([glob_old[:, :x], torch.rand(1, fx.SUM_F), glob_old[:, x:]], 1)  # (any summary: weighs nothing)
    for a, b in zip(_encode(net, glob), _encode(old, glob_old)):
        assert torch.allclose(a, b, atol=1e-5)
    # and one trained with them, in a process without: their columns cut, it reads the rest as it did
    with torch.no_grad():
        net.glob[0].weight[:, x:x + fx.SUM_F].normal_()
    torch.save({"config": net.config, "model": net.state_dict(), "vocab": VOCAB}, tmp_path / "new.pt")
    fx.set_inputs_summary(0)
    cut, _ = load(tmp_path / "new.pt")
    assert cut.config["G"] == enc.G and cut.config["gx"] == 3
    zero = torch.cat([glob_old[:, :x], torch.zeros(1, fx.SUM_F), glob_old[:, x:]], 1)
    for a, b in zip(_encode(cut, glob_old), _encode(net, zero)):
        assert torch.allclose(a, b, atol=1e-5)


def test_grow_glob_keeps_the_privileged_flag_last(summary):
    """A privileged network (the flag the GX block's last number, model.FullGameNet.encode) grows the summary before
    the flag; and the adapted config counts it there."""
    from warcraftsim.fullgame.model import adapt_config, grow_glob
    known = 7
    w = torch.arange(known + 4, dtype=torch.float32)[None].repeat(2, 1)  # ([known | clock 3 | flag])
    cfg = {"G": known + 4 + fx.PRIV, "gx": 4, "privileged": True, "priv": fx.PRIV}
    try:
        fx.set_inputs(2, True)
        new = adapt_config(cfg)
        assert new["gx"] == 4 + fx.SUM_F and new["G"] == cfg["G"] + fx.SUM_F
        g = grow_glob(w, new, 4, 0, cfg["G"], True)
        assert g.shape == (2, known + 4 + fx.SUM_F)
        assert g[0, :known + 3].tolist() == list(range(known + 3)) and not g[0, known + 3:-1].any()
        assert g[0, -1] == known + 3  # (the flag's weights where the flag is)
    finally:
        fx.set_inputs(2, False)


def test_adams_state_follows_the_summary(summary, game_tables, tmp_path):
    from warcraftsim.fullgame.model import load
    from warcraftsim.fullgame.selfplay import load_optimizer
    fx.set_inputs_summary(0)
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
    fx.set_inputs_summary(1)
    net, _ = load(tmp_path / "c.pt")
    opt2 = torch.optim.Adam(net.parameters(), lr=1e-3)
    assert load_optimizer(opt2, tmp_path / "c.pt", torch.device("cpu"), 1e-3)
    st = opt2.state[net.glob[0].weight]["exp_avg"]
    x = enc.G0 + 3
    before = opt.state[old.glob[0].weight]["exp_avg"]
    assert st.shape == net.glob[0].weight.shape and not st[:, x:x + fx.SUM_F].any()
    assert torch.equal(torch.cat([st[:, :x], st[:, x + fx.SUM_F:]], 1), before)  # (the clock's state its own)
