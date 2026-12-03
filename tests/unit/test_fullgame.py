import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from warcraftsim.fullgame import features as fx  # noqa: E402
from warcraftsim.fullgame.selfplay import League, Trajectory  # noqa: E402
from warcraftsim.rl.league import Member  # noqa: E402


class _Q(list):
    def put(self, x):
        self.append(x)


def _step(value: float) -> tuple[dict, dict]:
    st = {"n": 2, "n_own": 1, "ent": np.zeros((2, fx.F), np.float32), "type": np.zeros(2, np.int64),
          "cur": np.zeros(2, np.int64), "glob": np.zeros(4, np.float32)}
    res = {"order": np.zeros(1, np.int64), "tgt": np.zeros(1, np.int64), "bx": np.zeros(1, np.int64),
           "by": np.zeros(1, np.int64), "logp": np.zeros(1, np.float32), "value": value, "version": 0}
    return st, res


def test_trajectory_gae_chunks_and_terminal_reward():
    q = _Q()
    tr = Trajectory({"chunk": 2, "gamma": 0.5, "lam": 1.0}, q, {})
    for v in (0.0, 0.0, 0.8, 0.0):
        tr.add(*_step(v))
    tr.end(1.0)
    steps = [s for msg in q for s in msg["steps"]]
    assert len(steps) == 4  # every step once, the chunk boundary's bootstrap step not twice
    # the first chunk bootstraps from the value at its end (0.8), the last one ends in the win
    assert [round(s["ret"], 4) for s in steps] == [0.2, 0.4, 0.5, 1.0]
    assert steps[-1]["done"] and not steps[0]["done"]


def test_trajectory_upgo():
    q = _Q()
    tr = Trajectory({"chunk": 2, "gamma": 0.5, "lam": 1.0, "upgo": 1.0}, q, {})
    for v in (0.0, 0.0, 0.8, 0.0):
        tr.add(*_step(v))
    tr.end(1.0)
    steps = [s for msg in q for s in msg["steps"]]
    # the first chunk bootstraps from 0.8 (0.4), then step 1's action did better than its value (Q 0.4 >= V 0):
    # step 0 follows it (0.2); the second chunk: step 3 wins (1.0) and step 2 follows it (0.5 - 0.8)
    assert [round(s["uadv"], 4) for s in steps] == [0.2, 0.4, -0.3, 1.0]
    q = _Q()
    tr = Trajectory({"chunk": 10, "gamma": 0.5, "lam": 1.0, "upgo": 1.0}, q, {})
    for v in (0.5, 0.0, 0.8, 0.0):
        tr.add(*_step(v))
    tr.end(1.0)
    steps = [s for msg in q for s in msg["steps"]]
    # step 2's action did worse than its value (Q 0 < V 0.8): step 1 bootstraps from V 0.8, not its return
    assert [round(s["uadv"], 4) for s in steps] == [-0.3, 0.4, -0.3, 1.0]


def test_packed_steps_round_trip():
    import pickle
    from multiprocessing.reduction import ForkingPickler

    from warcraftsim.fullgame.selfplay import PackedSteps
    rng = np.random.default_rng(0)
    steps = []
    for k in range(7):
        n = (0, 3, 5, 0, 2, 4, 1)[k]
        s = {"ent": rng.random((n, 6)).astype(np.float16), "type": np.arange(n, dtype=np.int16), "n": n,
             "value": float(rng.random()), "done": k == 6, "version": -1 if k == 2 else 4,
             "avail": None if k == 3 else rng.random(9) > 0.5,  # (a None among arrays: kept as a list)
             "h": np.zeros(4, np.float32 if k != 5 else np.float64),  # (another dtype: kept as a list)
             "z": np.float32(0.5), "zero": np.array(1.0)}
        if k % 3 == 1:  # (labels on some steps, in another key order)
            s = {"y_order": np.full(n, 7, np.int16), **s}
        steps.append(s)
    msg = pickle.loads(ForkingPickler.dumps({"steps": PackedSteps(steps), "info": {"worker": 1}}))
    assert type(msg["steps"]) is list and msg["info"] == {"worker": 1}
    assert len(msg["steps"]) == len(steps)
    for a, b in zip(steps, msg["steps"]):
        assert list(a) == list(b)  # the same keys, in the same order
        for k, v in a.items():
            if isinstance(v, np.ndarray):
                assert type(b[k]) is np.ndarray and b[k].dtype == v.dtype and b[k].shape == v.shape
                assert np.array_equal(b[k], v)
            else:
                assert type(b[k]) is type(v) and b[k] == v


def test_league_spec(tmp_path):
    lg = League(tmp_path, ["normal"], {"ai": 0.25, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard")
    spec = lg.spec()
    assert sum(o["p"] for o in spec["launch"]) == pytest.approx(1.0)
    assert spec["agents"] == [{"name": "self", "kind": "self", "p": 1.0}]  # no snapshots yet
    for steps in (0, 10, 20):
        lg.add_snapshot(tmp_path / f"{steps}.pt", steps)
    assert [m.name for m in lg.past] == ["past:0", "past:20"]  # the first and the newest
    lg.member("past:0").record(1.0)
    lg.member("script:ai-normal").record(-1.0)
    spec = lg.spec()
    assert sum(o["p"] for o in spec["agents"]) == pytest.approx(1.0)
    lg.write()
    summary = json.loads((tmp_path / "league.json").read_text())
    assert {m["name"] for m in summary["members"]} == {"script:ai-normal", "past:0", "past:20"}
    assert lg.train_keys()["league/script:ai-normal"] == 0.0


def test_dashboard_collection_and_plays(tmp_path):
    from warcraftsim.dashboard.server import Dashboard

    d = tmp_path / "fullgame" / "demos-x"
    d.mkdir(parents=True)
    (d / "collect.json").write_text(json.dumps({"games": 4, "map": "duelrush", "status": "finished", "time": 1.0}))
    rows = [{"time": 100.0 + i, "game": i, "races": ["human", "orc"], "winner": w, "minutes": 2.0, "orders": 10}
            for i, w in enumerate((0, 1, None))]
    (d / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    dash = Dashboard(tmp_path)
    (c,) = dash.collections()
    assert c["name"] == "fullgame/demos-x" and c["summary"]["games"] == 3
    detail = dash.run("fullgame/demos-x")
    assert detail["matrix"]["human"]["orc"] == [1, 1, 1] and detail["matrix"]["orc"]["human"] == [1, 1, 1]
    b = tmp_path / "bc" / "fit-x"
    b.mkdir(parents=True)
    (b / "bc.json").write_text(json.dumps({"task": "fullgame", "status": "fitted", "data": str(d), "games": {"train": 3},
                                               "created": 1.0}))
    plays = [{"eval": "e1", "outcome": o, "race": "human", "ai_race": "orc", "minutes": 2, "orders": 5, "failed": 1,
              "time": 5.0} for o in ("VICTORY", "DEFEAT")]
    (b / "play.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plays))
    fit = dash.run("bc/fit-x")
    assert fit["info"]["datasets"] == ["fullgame/demos-x"]
    (p,) = fit["plays"]
    assert (p["games"], p["wins"], p["losses"], p["win_rate"]) == (2, 1, 1, 0.5)
    assert p["matrix"]["human"]["orc"] == [1, 0, 1]


def test_describe_spaces_names_orders():
    code = lambda s: int.from_bytes(s.encode(), "big")  # noqa: E731
    vocab = {"types": [code("hpea")], "current_orders": [851986], "upgrades": [code("Rhma")],
             "orders": [[851983, fx.UNIT], [code("hpea"), fx.IMMEDIATE], [code("Rhma"), fx.IMMEDIATE],
                        [code("hbar"), fx.POINT]],
             "order_names": {"851983": "attack"}}
    sp = fx.describe_spaces(vocab)
    order = sp["actions"]["heads"][0]
    assert order["options"] == ["none", "attack (unit)", "train hpea", "research Rhma", "build hbar"]
    assert order["size"] == 5 and [h["name"] for h in sp["actions"]["heads"]][1:] == ["target unit (pointer)", "point x", "point y (given x)"]
    glob = sp["observation"]["blocks"][0]
    assert len(glob["features"]) == fx.Encoder(vocab).G  # every global feature named
    assert len(sp["observation"]["blocks"][1]["features"]) == fx.F


def test_material_potential():
    from types import SimpleNamespace as U

    from warcraftsim.fullgame.selfplay import potential
    foot, hall = int.from_bytes(b"hfoo", "big"), int.from_bytes(b"htow", "big")
    values = {str(foot): 135, str(hall): 590}
    obs = U(units=[U(flags=0, owner=0, type_id=foot, hp=210, max_hp=420),       # half a footman: 67.5
                   U(flags=2, owner=1, type_id=hall, hp=1500, max_hp=1500),     # a whole town hall: 590
                   U(flags=1024 | 2, owner=0, type_id=hall, hp=0, max_hp=1500),  # dead: nothing
                   U(flags=0, owner=12, type_id=foot, hp=420, max_hp=420)])     # neutral: nothing
    assert potential(obs, 0, values, 100.0) == pytest.approx((67.5 - 590) / 100)
    assert potential(obs, 1, values, 100.0) == pytest.approx(-(67.5 - 590) / 100)  # zero-sum


def test_avail_mask_in_act_and_evaluate():
    from warcraftsim.fullgame.model import FullGameNet, act, evaluate
    torch.manual_seed(0)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=64, layers=1).eval()
    net.allowed[:] = True
    net.order_kind.copy_(torch.randint(0, 5, (30,)))
    x = [torch.randn(3, 12, fx.F), torch.randint(0, 20, (3, 12)), torch.randint(0, 10, (3, 12)),
         torch.ones(3, 12, dtype=torch.bool), torch.randn(3, 30), torch.tensor([5, 3, 12])]
    avail = torch.rand(3, 30) < 0.3
    avail[:, 0] = True
    with torch.no_grad():
        for _ in range(20):
            a = act(net, *x, avail)
            own = torch.arange(a["order"].shape[1])[None] < x[5][:, None]
            chosen = avail.gather(1, a["order"])  # every sampled order is one the player can pay for
            assert bool((chosen | ~own).all())
        ev = evaluate(net, *x, a["order"], a["tgt"], a["bx"], a["by"], avail)
    assert float(((ev["logp"] - a["logp"]) * own).abs().max()) < 1e-5


def test_view_avail():
    code = lambda s: int.from_bytes(s.encode(), "big")  # noqa: E731
    vocab = {"types": [code("hpea")], "current_orders": [], "upgrades": [],
             "orders": [[851983, fx.UNIT], [code("hpea"), fx.IMMEDIATE], [code("hbar"), fx.POINT]]}
    costs = np.array([[0, 0, 0], [0, 0, 0], [38, 0, 1], [80, 30, 0]])
    enc = fx.Encoder(vocab, costs)
    view = enc.view(0, 1.0, [0, 1])
    rows = np.zeros((1, 18), np.int64)
    rows[0, fx.C_ID], rows[0, fx.C_TYPE], rows[0, fx.C_MAXHP], rows[0, fx.C_HP] = 1048576, code("hpea"), 220, 220
    me = np.array([0, 0, 50, 10, 10, 10, 0, 0, 0, 0, 0])  # 50 gold, 10 lumber, food 10/10
    st = view.step(rows, me, np.zeros((0, 5), np.int64), 0)
    assert st["avail"].tolist() == [True, True, False, False]  # supply-blocked worker; the barracks too dear
    me[5] = 12
    assert view.step(rows, me, np.zeros((0, 5), np.int64), 1)["avail"].tolist() == [True, True, True, False]


def _net(memory: bool, seed: int = 0):
    from warcraftsim.fullgame.model import FullGameNet
    torch.manual_seed(seed)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=64, layers=1, memory=memory).eval()
    net.allowed[:] = True
    net.order_kind.copy_(torch.randint(0, 5, (30,)))
    net.order_kind[0] = fx.IMMEDIATE  # (no order: no target)
    return net


def test_memory_scan_matches_steps():
    """The core stepped as the actors run it and scanned over a sequence (training) agree, with a
    carried state and an episode's start inside the sequence."""
    from warcraftsim.fullgame.model import act, evaluate
    net = _net(True)
    torch.nn.init.normal_(net.mem_out.weight, std=0.3)  # (zero at first: the memory would do nothing)
    B, T, E = 3, 11, 12
    x = [torch.randn(B * T, E, fx.F), torch.randint(0, 20, (B * T, E)), torch.randint(0, 10, (B * T, E)),
         torch.ones(B * T, E, dtype=torch.bool), torch.randn(B * T, 30), torch.full((B * T,), 5)]
    starts = torch.zeros(B, T, dtype=torch.bool)
    starts[1, 4] = starts[2, 0] = True
    h0 = torch.randn(B, 64)
    h, acts = h0, []
    with torch.no_grad():
        xs = [v.view(B, T, *v.shape[1:]) for v in x]
        for t in range(T):
            a = act(net, *[v[:, t] for v in xs], h=torch.where(starts[:, t, None], torch.zeros_like(h), h))
            h = a["h"]
            acts.append(a)
        cat = lambda k: torch.stack([a[k] for a in acts], 1).reshape(B * T, -1)  # noqa: E731
        ev = evaluate(net, *x, cat("order"), cat("tgt"), cat("bx"), cat("by"), seq=(B, T, h0, starts))
    own = torch.arange(E)[None] < 5
    assert float(((ev["logp"] - cat("logp")) * own).abs().max()) < 1e-4
    assert float((ev["value"] - cat("value")[:, 0]).abs().max()) < 1e-4


def test_fresh_memory_is_a_no_op():
    net, plain = _net(True, 1), _net(False, 1)
    plain.load_state_dict({k: v for k, v in net.state_dict().items() if not k.startswith("mem_")})
    g = torch.randn(4, 64)
    c, h = net.context(g, torch.randn(4, 64))
    assert torch.equal(c, plain.context(g)[0]) and h.shape == (4, 64)


def test_learner_sequences_from_stored_states():
    """collate_seq: chunks cut into sequences from the states the actors stored, padded; evaluated
    as one batch they give the actors' log-probabilities."""
    from warcraftsim.fullgame.model import act, evaluate
    from warcraftsim.fullgame.selfplay import collate_seq, pieces
    net = _net(True, 2)
    torch.nn.init.normal_(net.mem_out.weight, std=0.3)
    rng = np.random.default_rng(0)
    chunks = []
    for length in (13, 7):
        h, steps = None, []
        for _ in range(length):
            n = int(rng.integers(3, 9))
            st = {"ent": rng.standard_normal((n, fx.F)).astype(np.float16), "type": rng.integers(0, 20, n).astype(np.int16),
                  "cur": rng.integers(0, 10, n).astype(np.int16), "glob": rng.standard_normal(30).astype(np.float32),
                  "n": n, "n_own": 2, "avail": None}
            with torch.no_grad():
                out = act(net, torch.as_tensor(st["ent"]).float()[None], torch.as_tensor(st["type"]).long()[None],
                          torch.as_tensor(st["cur"]).long()[None], torch.ones(1, n, dtype=torch.bool),
                          torch.as_tensor(st["glob"])[None], torch.tensor([2]), h=None if h is None else torch.as_tensor(h)[None])
            steps.append({**st, **{k: out[k][0, :2].numpy().astype(np.int16) for k in ("order", "tgt", "bx", "by")},
                          "logp": out["logp"][0, :2].numpy(), "h": h, "adv": 0.0, "ret": 0.0})  # (own units: as the actors)
            h = out["h"][0].numpy()
        chunks.append(steps)
    seqs = pieces(chunks, 5)
    assert [len(q) for q in seqs] == [5, 5, 3, 5, 2]
    mb = collate_seq(seqs, "cpu")
    assert mb["seq"][:2] == (5, 5) and int(mb["valid"].sum()) == 20
    with torch.no_grad():
        ev = evaluate(net, mb["ent"], mb["type"], mb["cur"], mb["mask"], mb["glob"], mb["n_own"], mb["order"],
                      mb["tgt"], mb["bx"], mb["by"], mb["avail"], seq=mb["seq"])
    assert float(((ev["logp"] - mb["logp"]) * mb["own"]).abs().max()) < 1e-4


def test_demo_returns():
    """BC's value targets: self-play's rewards on a recorded game (zero-sum; the winner's return
    at the last step is its outcome minus its material lead)."""
    from warcraftsim.fullgame.bc import returns
    foot = int.from_bytes(b"hfoo", "big")
    values = {str(foot): 100}
    # step, id, type, owner, x, y, facing, hp, max hp, mana, max mana, order, flags, ...
    rows = []
    for t, (a, b) in enumerate([(2, 2), (2, 1), (2, 0)]):  # player 1's footmen die
        rows += [[t, 10 + k, foot, 0, 0, 0, 0, 420, 420, 0, 0, 0, 0] + [0] * 5 for k in range(a)]
        rows += [[t, 20 + k, foot, 1, 0, 0, 0, 420, 420, 0, 0, 0, 0] + [0] * 5 for k in range(b)]
    game = {"units": np.array(rows, np.int64), "meta": {"steps": 2, "result": {"0": "VICTORY", "1": "DEFEAT"}}}
    reward = {"gamma": 0.5, "shaping": 1.0, "shaping_scale": 100.0, "tie_break": 0.5}
    r0, r1 = returns(game, 0, values, reward), returns(game, 1, values, reward)
    assert np.allclose(r0, -r1)
    # phi = 0, 1, 2; rewards: 0.5*1 - 0 = 0.5, 0.5*2 - 1 = 0, then 1 - 2 = -1
    assert np.allclose(r0, [0.5 + 0.5 * 0 + 0.25 * -1, 0 + 0.5 * -1, -1])


def test_demo_orders_the_player_could_not_pay_for_are_dropped():
    """Encoder.encode with costs: the AI's train orders beyond what it could pay for at the step
    (costs deducted in order) and ones that started nothing are no labels and queue nothing."""
    code = lambda s: int.from_bytes(s.encode(), "big")  # noqa: E731
    hall, peon = code("ogre"), code("opeo")
    vocab = {"types": [hall, peon], "current_orders": [], "upgrades": [],
             "orders": [[peon, fx.IMMEDIATE]]}
    costs = np.array([[0, 0, 0], [75, 0, 1]])
    B = 1048576

    def unit(t, uid, typ, flags):  # step, id, type, owner, x, y, facing, hp, max hp, ..., order, flags, vis
        r = [t, uid, typ, 0, -1000, 0, 0, 100, 100, 0, 0, 0, flags, 3] + [0] * 4
        return r
    units = [r for t in range(3) for r in (unit(t, B, hall, fx.STRUCTURE), unit(t, B + 1, peon, 4))]  # (in step order)
    players = [r for t in range(3) for r in ([t, 0, 100, 0, 1, 10, 0, 0, 0, 1, 0], [t, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])]
    # step 0: two peons ordered with 100 gold (the second: refused); step 2: one ordered, nothing starts
    orders = [[0, B, peon, 0, 0, 0, 0], [0, B, peon, 0, 0, 0, 0], [2, B, peon, 0, 0, 0, 0]]
    events = [[0, 5, B, peon, 0], [1, 6, B, B + 2, peon]]  # a peon started at the hall in step 0, done in step 1
    game = {"units": np.array(units, np.int64), "players": np.array(players, np.int64),
            "events": np.array(events, np.int64).reshape(-1, 5), "orders": np.array(orders, np.int64),
            "trees": np.zeros((0, 5), np.int64), "heroes": np.zeros((0, 16), np.int64),
            "meta": {"steps": 2, "races": ["orc", "orc"], "result": {}}}
    plain = fx.Encoder(vocab).encode(game, 0)
    paid = fx.Encoder(vocab, costs).encode(game, 0)
    assert plain["y_order"][:, 0].tolist() == [1, 0, 1]  # (the hall is the first own entity)
    assert paid["y_order"][:, 0].tolist() == [1, 0, 0]  # step 2's order started nothing (the hall not busy)
    # the queue after the peon is done: without costs the refused order stays queued (stale)
    assert plain["ent"][1, 0, 26] == pytest.approx(1 / 5) and paid["ent"][1, 0, 26] == 0
    assert paid["avail"][0].tolist() == [True, True] and plain["avail"].all()


def test_takeover_side_starts_at_the_takeover():
    """bc.side_data: in a takeover game the side a policy played until the built-in AI took over
    starts at the takeover step (the steps before have the policy's orders, not the AI's)."""
    from warcraftsim.fullgame.bc import side_data
    code = lambda s: int.from_bytes(s.encode(), "big")  # noqa: E731
    hall = code("ogre")
    vocab = {"types": [hall], "current_orders": [], "upgrades": [], "orders": [[code("opeo"), fx.IMMEDIATE]]}
    units = [[t, 1048576 + p, hall, p, -1000 + 2000 * p, 0, 0, 100, 100, 0, 0, 0, fx.STRUCTURE, 3] + [0] * 4
             for t in range(4) for p in (0, 1)]
    players = [[t, p, 100, 0, 1, 10, 0, 0, 0, 1, 0] for t in range(4) for p in (0, 1)]
    game = {"units": np.array(units, np.int64), "players": np.array(players, np.int64),
            "events": np.zeros((0, 5), np.int64), "orders": np.zeros((0, 7), np.int64), "trees": np.zeros((0, 5), np.int64),
            "meta": {"steps": 3, "races": ["orc", "orc"], "result": {"0": "VICTORY", "1": "DEFEAT"},
                     "takeover": {"player": 0, "step": 2, "policy": "p.pt"}}}
    enc = fx.Encoder(vocab)
    a, b = side_data(enc, game, 0, {}), side_data(enc, game, 1, {})
    assert len(a["n_own"]) == len(a["ret"]) == 2 and len(b["n_own"]) == len(b["ret"]) == 4
    assert a["ret"][-1] == pytest.approx(1.0) and b["ret"][-1] == pytest.approx(-1.0)


def test_curriculum_against_the_builtin_ai(tmp_path):
    """The curriculum: a level per built-in AI that a loss raises and a win lowers (towards a 50%
    score); from 0 to 0.5 the learner's hit points rise to twice the AI's, then the AI starts late."""
    lg = League(tmp_path, ["easy"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                curriculum=(0.75, 0.25, 120.0, 50))
    n = "script:ai-easy"
    hd = lambda: tuple(lg.knobs(n, "")[k] for k in ("handicap", "delay"))  # noqa: E731
    assert hd() == (100, 60.0)
    launch = [x for x in lg.spec()["launch"] if x["kind"] == "ai"][0]["by_race"][""]
    assert (launch["handicap"], launch["delay"], launch["level"]) == (100, 60.0, 0.75)
    lg.curriculum(n, 1.0)  # a win: harder
    assert hd() == (100, 0.0)
    lg.curriculum(n, 0.0)  # a tie: unchanged
    lg.curriculum(n, 1.0)
    assert hd() == (80, 0.0)  # (handicaps in steps of 10)
    for _ in range(5):
        lg.curriculum(n, 1.0)
    assert lg.level[(n, "")] == 0.0 and hd() == (50, 0.0)  # the real game
    for _ in range(9):
        lg.curriculum(n, -1.0)
    assert lg.level[(n, "")] == 1.0 and hd() == (100, 120.0)
    lg.write()
    again = League(tmp_path, ["easy"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                   curriculum=(0.75, 0.25, 120.0, 50))
    again.restore(json.loads((tmp_path / "league.json").read_text()))
    assert again.level[(n, "")] == 1.0  # (resumed runs keep their levels)


def test_curriculum_tie_moves_the_level(tmp_path):
    lg = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                curriculum=(0.5, 0.1, 0.9, 50), mode="tax", tie=0.5)
    lg.curriculum("script:ai-normal", 0.0)
    assert abs(lg.level[("script:ai-normal", "")] - 0.55) < 1e-9  # (half a loss's step)
    still = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                   curriculum=(0.5, 0.1, 0.9, 50), mode="tax")
    still.curriculum("script:ai-normal", 0.0)
    assert still.level[("script:ai-normal", "")] == 0.5


def test_curriculum_late_start_only(tmp_path):
    lg = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                curriculum=(0.5, 0.1, 180.0, 50), mode="delay")
    assert lg.knobs("script:ai-normal") == {"handicap": 50, "delay": 90.0, "tax": 0.0}  # the AI 90 s late
    lg.curriculum("script:ai-normal", 1.0)
    assert lg.knobs("script:ai-normal")["delay"] == 72.0
    tax = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                 curriculum=(0.5, 0.1, 0.9, 50), mode="tax")
    assert tax.knobs("script:ai-normal") == {"handicap": 50, "delay": 0.0, "tax": 0.45}  # the AI keeps 55% of its income
    for _ in range(20):
        tax.curriculum("script:ai-normal", 1.0)
    assert tax.knobs("script:ai-normal")["tax"] == 0.0  # (no floor: the real game at most)
    bonus = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                   curriculum=(0.0, 0.1, 0.9, 50), mode="tax", floor=-0.5)
    for _ in range(3):
        bonus.curriculum("script:ai-normal", 1.0)
    assert bonus.knobs("script:ai-normal")["tax"] == -0.27  # the AI gets 27% more of what it gathers
    for _ in range(20):
        bonus.curriculum("script:ai-normal", 1.0)
    assert bonus.knobs("script:ai-normal")["tax"] == -0.45  # (at the floor)
    hp = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                curriculum=(0.0, 0.1, 180.0, 50), mode="delay", floor=-0.5)
    hp.curriculum("script:ai-normal", 1.0)
    assert hp.knobs("script:ai-normal")["delay"] == 0.0  # (only the tax goes below 0)
    bonus.write()
    fork = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                  curriculum=(0.0, 0.1, 0.9, 50), mode="tax")
    fork.restore(json.loads((tmp_path / "league.json").read_text()))
    assert fork.knobs("script:ai-normal")["tax"] == 0.0  # (a fork without a floor: no bonus from its parent)


def test_curriculum_real_game_yardstick(tmp_path):
    """With a curriculum some launches play the real game: their results go to "script:ai-X (real)"
    (charted with the others) and leave the curriculum alone."""
    lg = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                curriculum=(0.5, 0.1, 180.0, 50), mode="delay")
    m = lg.member("script:ai-normal (real)")
    m.record(1.0)
    assert lg.train_keys()["league/script:ai-normal (real)"] == 1.0
    assert all(x["kind"] != "ai" or "(real)" not in x["difficulty"] for x in lg.spec()["launch"])
    lg.write()
    again = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                   curriculum=(0.5, 0.1, 180.0, 50), mode="delay")
    again.restore(json.loads((tmp_path / "league.json").read_text()))
    assert again.member("script:ai-normal (real)").wins == 1


def test_curriculum_by_race(tmp_path):
    """A level per difficulty and learner's race; levels from before races go to every race."""
    lg = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                curriculum=(0.5, 0.1, 0.9, 50), mode="tax", races=("human", "nightelf"))
    lg.curriculum("script:ai-normal", -1.0, "human")
    lg.curriculum("script:ai-normal", 1.0, "nightelf")
    by = [x for x in lg.spec()["launch"] if x["kind"] == "ai"][0]["by_race"]
    assert by["human"]["tax"] == 0.54 and by["nightelf"]["tax"] == 0.36
    assert "curriculum/ai-normal human tax" in lg.train_keys()
    old = {"level": {"script:ai-normal": 0.7}}
    lg.restore(old)
    assert lg.level[("script:ai-normal", "human")] == lg.level[("script:ai-normal", "nightelf")] == 0.7


def test_mixed_matchups_curriculum_and_balance(tmp_path):
    """Without mirror matchups: a curriculum level per matchup, and between agents of two races a
    tax on the stronger one's income that the learner's games against itself move towards 50%."""
    from warcraftsim.fullgame.selfplay import balance_tax
    lg = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                curriculum=(0.5, 0.1, 0.9, 50), mode="tax", races=("human", "nightelf"), mirror=False,
                balance=(0.25, 0.8))
    n = "script:ai-normal"
    assert set(k for _, k in lg.level) == {"human/human", "human/nightelf", "nightelf/human", "nightelf/nightelf"}
    lg.curriculum(n, -1.0, lg.matchup("human", "nightelf"))  # the learner human, the AI night elf
    by = [x for x in lg.spec()["launch"] if x["kind"] == "ai"][0]["by_race"]
    assert by["human/nightelf"]["tax"] == 0.54 and by["nightelf/human"]["tax"] == 0.45
    assert lg.balance == {"human/nightelf": 0.0}
    assert balance_tax(lg.spec(), ["human", "nightelf"])[1] == 0.0  # (nothing taken yet)
    lg.balanced("nightelf", "human", 1.0)  # night elf won: its income taxed
    lg.balanced("human", "nightelf", -1.0)
    lg.balanced("human", "nightelf", 0.0)  # (a tie: unchanged)
    assert lg.balance["human/nightelf"] == -0.5 and lg.spec()["balance"] == {"human/nightelf": -0.4}
    assert balance_tax(lg.spec(), ["nightelf", "human"]) == (0, 0.4)  # player 0 is the night elf
    assert balance_tax(lg.spec(), ["human", "nightelf"]) == (1, 0.4)
    assert balance_tax(lg.spec(), ["human", "human"])[1] == 0.0
    for _ in range(9):
        lg.balanced("human", "nightelf", 1.0)
    assert lg.balance["human/nightelf"] == 1.0 and lg.train_keys()["balance/human/nightelf tax"] == 0.8
    lg.write()
    again = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                   curriculum=(0.5, 0.1, 0.9, 50), mode="tax", races=("human", "nightelf"), mirror=False,
                   balance=(0.25, 0.8))
    again.restore(json.loads((tmp_path / "league.json").read_text()))
    assert again.balance == lg.balance and again.level == lg.level
    again.restore({"level": {f"{n}|human": 0.3}})  # a run of mirror matchups goes on with mixed ones
    assert again.level[(n, "human/nightelf")] == again.level[(n, "human/human")] == 0.3
    mirror = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                    curriculum=(0.5, 0.1, 0.9, 50), mode="tax", races=("human", "nightelf"), balance=(0.25, 0.8))
    assert mirror.balance == {} and "balance" not in mirror.spec() and mirror.matchup("human", "human") == "human"


def test_harvest_switch_is_a_decision():
    """A harvest order is redundant only for a worker already harvesting that resource: a miner
    sent to the trees is a decision (the clone had learned that harvesting workers never switch)."""
    tree, mine = fx.harvest_resource(fx.SMART, fx.TREE, None), fx.harvest_resource(fx.HARVEST, fx.UNIT, None)
    assert (tree, mine) == ("lumber", "gold")
    assert fx.harvest_resource(fx.SMART, fx.UNIT, fx.GOLD_MINES[0]) == "gold"
    assert fx.harvest_resource(fx.SMART, fx.UNIT, 12345) is None  # smart on something else: no harvest
    h = fx.HARVEST
    assert fx.redundant(fx.SMART, fx.TREE, h, "lumber", "lumber")
    assert not fx.redundant(fx.SMART, fx.TREE, h, "lumber", "gold")  # the switch
    assert fx.redundant(fx.HARVEST, fx.UNIT, h, "gold", None)  # unknown: mining gold (melee start, rally point)
    assert not fx.redundant(fx.SMART, fx.TREE, h, "lumber", None)  # so to the trees: a switch
    assert not fx.redundant(fx.SMART, fx.TREE, 0, "lumber", "gold")  # not harvesting


def test_view_tracks_workers_on_lumber():
    code = lambda s: int.from_bytes(s.encode(), "big")  # noqa: E731
    peon, B = code("opeo"), 1048576
    vocab = {"types": [peon], "current_orders": [fx.HARVEST], "upgrades": [], "orders": [[fx.SMART, fx.TREE], [fx.HARVEST, fx.UNIT]]}
    enc = fx.Encoder(vocab)
    view = enc.view(0, 1.0, [1, 1])
    rows = np.zeros((1, 18), np.int64)
    rows[0, fx.C_ID], rows[0, fx.C_TYPE], rows[0, fx.C_MAXHP], rows[0, fx.C_HP] = B, peon, 220, 220
    rows[0, fx.C_ORDER], rows[0, fx.C_FLAGS], rows[0, fx.C_VIS] = fx.HARVEST, 4, 3
    me = np.array([0, 0, 50, 10, 1, 10, 0, 0, 0, 0, 0])
    st = view.step(rows, me, np.zeros((0, 5), np.int64), 0)
    assert st["ent"][0, fx.F0 - 1] == 0
    view.track_harvest(np.array([[0, B, fx.SMART, 2, 0, 0, 777]]), st, {777: (100, 100)})  # smart on tree 777
    assert view.assign[B] == "lumber"
    st = view.step(rows, me, np.zeros((0, 5), np.int64), 1)
    assert st["ent"][0, fx.F0 - 1] == 1  # the lumber feature
    view.track_harvest(np.array([[1, B, 851986, 1, 0, 0, 0]]), st, {777: (100, 100)})  # a move: no longer harvesting
    assert B not in view.assign


def test_real_game_launches_in_the_spec(tmp_path):
    """With a curriculum the real game is a launch kind of its own (an extra draw after the races'
    had made night elf rare among the real games)."""
    lg = League(tmp_path, ["easy", "normal"], {"ai": 0.8, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard",
                curriculum=(0.5, 0.1, 0.9, 50), mode="tax", races=("human", "nightelf"))
    launch = lg.spec(0.1)["launch"]
    real = [x for x in launch if x.get("real")]
    curr = [x for x in launch if x["kind"] == "ai" and not x.get("real")]
    assert len(real) == 2 and all("by_race" not in x for x in real)
    assert abs(sum(x["p"] for x in real) - 0.08) < 1e-9 and abs(sum(x["p"] for x in curr) - 0.72) < 1e-9


def test_steps_shuffle_buffer_pays_out_every_step_once(monkeypatch):
    """The cloning batches come from a buffer kept full (a side read pays out what it brings): every
    step of every side once, the last partial batch aside, and batches mix sides."""
    from warcraftsim.fullgame import bc
    sides = {}

    def side(enc, game, player, values, z=None):
        n = 30 + 7 * ((game + player) % 3)
        out = {k: np.zeros((n, 2), np.float32) for k in bc.KEYS}
        out["n_own"] = (1000 * (2 * game + player) + np.arange(n)).astype(np.int64)  # (which step of which side)
        sides[2 * game + player] = n
        return out

    monkeypatch.setattr(bc.fx, "load_game", lambda p: p)
    monkeypatch.setattr(bc.fx, "Encoder", lambda vocab, costs, research=None: None)
    monkeypatch.setattr(bc, "side_data", side)
    batches = list(bc.Steps(list(range(9)), {}, 8, {}, buffer_steps=64))
    seen = np.concatenate([b["n_own"].numpy() for b in batches])
    total = sum(sides.values())
    assert all(len(b["n_own"]) == 8 for b in batches) and len(seen) == total - total % 8
    assert len(set(seen.tolist())) == len(seen)  # no step twice
    assert np.mean([len(set((b["n_own"].numpy() // 1000).tolist())) for b in batches]) > 1.5


def test_past_snapshots_share_one_network_object():
    """The inference server's past snapshots: one network whose weights are swapped (no compiling
    per league member), giving each snapshot's own outputs."""
    from warcraftsim.fullgame.model import FullGameNet
    from warcraftsim.fullgame.selfplay import PastNet
    torch.manual_seed(0)
    a, b = (FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=64, layers=1).eval() for _ in range(2))
    b.order_kind.fill_(2)
    x = [torch.randn(3, 12, fx.F), torch.randint(0, 20, (3, 12)), torch.randint(0, 10, (3, 12)),
         torch.ones(3, 12, dtype=torch.bool), torch.randn(3, 30)]
    swap = PastNet(torch.device("cpu"))
    with torch.no_grad():
        want = {"a": a.encode(*x)[0], "b": b.encode(*x)[0]}
        assert float((want["a"] - want["b"]).abs().max()) > 1e-3
        hosts = []
        for key in ("a", "b", "b", "a"):
            host = swap.get(key, {"a": a, "b": b}[key])
            hosts.append(host)
            assert float((host.encode(*x)[0] - want[key]).abs().max()) < 1e-6
            assert int(host.order_kind[0]) == (2 if key == "b" else 0)
    assert all(h is hosts[0] for h in hosts) and hosts[0] is not a


def test_past_snapshot_slots_run_a_round_side_by_side():
    """A round's past snapshots each get a slot of their own (a network object each, a CUDA stream
    each): the slot that holds a snapshot, else an empty or free one; with more snapshots than slots
    they share."""
    from warcraftsim.fullgame.model import FullGameNet
    from warcraftsim.fullgame.selfplay import PastNet
    torch.manual_seed(0)
    nets = {k: FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=64, layers=1).eval() for k in "abcde"}
    swap = PastNet(torch.device("cpu"), slots=3)
    taken, got = set(), {}
    for k in "abc":
        got[k] = swap.slot(k, taken)
        taken.add(got[k])
        swap.get(k, nets[k], got[k])
    assert sorted(got.values()) == [0, 1, 2]
    assert len({id(swap.get(k, nets[k], got[k])) for k in "abc"}) == 3  # a network object per slot
    taken = set()
    assert swap.slot("c", taken) == got["c"]  # the slot that holds it: no copy
    taken = {got["c"]}
    assert swap.slot("d", taken) in {got["a"], got["b"]}
    assert swap.slot("e", {0, 1, 2}) in {0, 1, 2}  # more snapshots than slots: one is shared


def test_inference_server_answers_each_game_over_its_pipe(tmp_path):
    """The inference server (its own process) and an actor's side of it: a game's request for the
    current network and a past snapshot comes back on the game's own pipe, one answer per side."""
    import os
    import torch.multiprocessing as mp
    from warcraftsim.fullgame.model import FullGameNet
    from warcraftsim.fullgame.selfplay import RemoteInference, inference_main, publish
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=64, layers=1).eval()
    net.allowed[:] = True
    publish(net, 3, tmp_path)
    past = tmp_path / "past.pt"
    torch.save({"model": net.state_dict(), "config": net.config}, past)
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(2)]
    stop = ctx.Event()
    cfg = {"run_dir": str(tmp_path), "device": "cpu", "learner_pid": os.getpid(), "infer_batch": 8, "compile": False,
           "max_past": 2}
    server = ctx.Process(target=inference_main, args=(cfg, [b for _, b in pipes], stop), daemon=True)
    server.start()
    try:
        infer = RemoteInference([a for a, _ in pipes])
        rng = np.random.default_rng(0)

        def st(n, own):
            return {"n": n, "n_own": own, "ent": rng.normal(size=(n, fx.F)).astype(np.float32),
                    "type": rng.integers(0, 20, n), "cur": rng.integers(0, 10, n),
                    "glob": rng.normal(size=30).astype(np.float32), "avail": None, "h": None}
        for _ in range(3):
            out = infer.request([("current", st(9, 4)), (str(past), st(5, 2))])
            assert [len(r["order"]) for r in out] == [4, 2] and [r["version"] for r in out] == [3, -1]
            assert all(len(r["logp"]) == len(r["order"]) and np.isfinite(r["value"]) for r in out)
        assert infer.nets.version == 3
    finally:
        stop.set()
        server.join(timeout=20)
        if server.is_alive():
            server.terminate()


def test_inference_server_pipeline_answers_concurrent_games(tmp_path):
    """Rounds in a pipeline (the next launched before the last is answered): games asking at once, from
    threads of their own, each get their own answers (the values of a direct call)."""
    import os
    import threading
    import torch.multiprocessing as mp
    from warcraftsim.fullgame.model import FullGameNet
    from warcraftsim.fullgame.selfplay import Inference, RemoteInference, SharedRows, inference_main, publish
    torch.manual_seed(0)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=64, layers=1, memory=True).eval()
    net.allowed[:] = True
    publish(net, 7, tmp_path)
    spec = SharedRows(str(tmp_path / "rows"), 8, 30, 30, 64, create=True).spec
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(4)]
    stop = ctx.Event()
    cfg = {"run_dir": str(tmp_path), "device": "cpu", "learner_pid": os.getpid(), "infer_batch": 8, "compile": False,
           "max_past": 2, "shared_rows": spec, "infer_pipeline": 1}
    server = ctx.Process(target=inference_main, args=(cfg, [b for _, b in pipes], stop), daemon=True)
    server.start()
    try:
        infer = RemoteInference([a for a, _ in pipes], SharedRows(*spec), [0, 2, 4, 6])
        direct = Inference(None, torch.device("cpu"), 8, compile_=False, thread=False)
        errors = []

        def game(seed):
            rng = np.random.default_rng(seed)
            for _ in range(6):
                n = int(rng.integers(3, 14))
                st = {"n": n, "n_own": min(3, n), "ent": rng.normal(size=(n, fx.F)).astype(np.float32),
                      "type": rng.integers(1, 20, n), "cur": rng.integers(0, 10, n),
                      "glob": rng.normal(size=30).astype(np.float32), "avail": None,
                      "h": rng.normal(size=64).astype(np.float32)}
                got = infer.request([("current", st)])[0]
                want = direct._finish(direct._launch(net, [st]))[0]
                if abs(got["value"] - want["value"]) > 1e-5 or got["version"] != 7:
                    errors.append((seed, got["value"], want["value"]))
        threads = [threading.Thread(target=game, args=(s,)) for s in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        assert not errors
    finally:
        stop.set()
        server.join(timeout=20)
        if server.is_alive():
            server.terminate()


def test_inference_server_as_a_thread(tmp_path):
    """--infer-in-learner: the same server as a thread of the learner's process answers the games."""
    import os
    import threading
    import torch.multiprocessing as mp
    from warcraftsim.fullgame.model import FullGameNet
    from warcraftsim.fullgame.selfplay import RemoteInference, SharedRows, inference_main, publish
    torch.manual_seed(0)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=64, layers=1, memory=True).eval()
    net.allowed[:] = True
    publish(net, 4, tmp_path)
    spec = SharedRows(str(tmp_path / "rows"), 4, 30, 30, 64, create=True).spec
    pipes = [mp.get_context("spawn").Pipe() for _ in range(2)]
    stop = threading.Event()
    cfg = {"run_dir": str(tmp_path), "device": "cpu", "learner_pid": os.getpid(), "infer_batch": 8, "compile": False,
           "max_past": 2, "shared_rows": spec, "infer_pipeline": 1}
    server = threading.Thread(target=inference_main, args=(cfg, [b for _, b in pipes], stop, True), daemon=True)
    server.start()
    try:
        infer = RemoteInference([a for a, _ in pipes], SharedRows(*spec), [0, 2])
        rng = np.random.default_rng(0)
        for n in (7, 3):
            st = {"n": n, "n_own": 2, "ent": rng.normal(size=(n, fx.F)).astype(np.float32),
                  "type": rng.integers(1, 20, n), "cur": rng.integers(0, 10, n),
                  "glob": rng.normal(size=30).astype(np.float32), "avail": None, "h": None}
            out = infer.request([("current", st)])
            assert out[0]["version"] == 4 and len(out[0]["order"]) == 2 and np.isfinite(out[0]["value"])
    finally:
        stop.set()
        server.join(timeout=20)
    assert not server.is_alive()


def test_inference_server_through_shared_rows(tmp_path):
    """The view steps and answers through shared memory (SharedRows), not pickled: a game's two sides
    in its rows, the same values (and memory states) as a direct call."""
    import os
    import torch.multiprocessing as mp
    from warcraftsim.fullgame.model import FullGameNet
    from warcraftsim.fullgame.selfplay import Inference, RemoteInference, SharedRows, inference_main, publish
    torch.manual_seed(0)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=64, layers=1, memory=True).eval()
    net.allowed[:] = True
    torch.nn.init.normal_(net.mem_out.weight, std=0.3)
    publish(net, 5, tmp_path)
    past = tmp_path / "past.pt"
    torch.save({"model": net.state_dict(), "config": net.config}, past)
    spec = SharedRows(str(tmp_path / "rows"), 4, 30, 30, 64, create=True).spec
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(2)]
    stop = ctx.Event()
    cfg = {"run_dir": str(tmp_path), "device": "cpu", "learner_pid": os.getpid(), "infer_batch": 8, "compile": False,
           "max_past": 2, "shared_rows": spec}
    server = ctx.Process(target=inference_main, args=(cfg, [b for _, b in pipes], stop), daemon=True)
    server.start()
    try:
        infer = RemoteInference([a for a, _ in pipes], SharedRows(*spec), [0, 2])
        direct = Inference(None, torch.device("cpu"), 8, compile_=False, thread=False)
        rng = np.random.default_rng(0)

        def st(n, own, h):
            return {"n": n, "n_own": own, "ent": rng.normal(size=(n, fx.F)).astype(np.float32),
                    "type": rng.integers(1, 20, n), "cur": rng.integers(0, 10, n),
                    "glob": rng.normal(size=30).astype(np.float32), "avail": None,
                    "h": rng.normal(size=64).astype(np.float32) if h else None}
        for n in (9, 4, 12):  # (fewer entities than the last time too: the rows' leftovers must not count)
            sts = [st(n, min(4, n), True), st(n - 2, 2, False)]
            out = infer.request([("current", sts[0]), (str(past), sts[1])])
            want = direct._finish(direct._launch(net, sts))
            assert [len(r["order"]) for r in out] == [min(4, n), 2] and [r["version"] for r in out] == [5, -1]
            for r, w in zip(out, want):
                assert abs(r["value"] - w["value"]) < 1e-5 and abs(r["entropy"] - w["entropy"]) < 1e-4
                assert r["h"].shape == (64,) and np.abs(r["h"] - w["h"]).max() < 1e-5
    finally:
        stop.set()
        server.join(timeout=20)
        if server.is_alive():
            server.terminate()


@pytest.mark.parametrize("memory", [False, True])
def test_packed_network_call_matches_evaluate(memory):
    """The actors' network call packs a batch into one tensor (and its outputs into one): the
    orders it samples have the log-probabilities and values evaluate() gives for the same steps."""
    from warcraftsim.fullgame.model import evaluate
    from warcraftsim.fullgame.selfplay import Inference
    net = _net(memory)
    if memory:
        torch.nn.init.normal_(net.mem_out.weight, std=0.3)
    rng = np.random.default_rng(1)
    sts = []
    for n, own in ((9, 4), (5, 5), (12, 1)):
        avail = rng.random(30) < 0.5
        avail[0] = True
        sts.append({"n": n, "n_own": own, "ent": rng.normal(size=(n, fx.F)).astype(np.float32),
                    "type": rng.integers(0, 20, n), "cur": rng.integers(0, 10, n),
                    "glob": rng.normal(size=30).astype(np.float32), "avail": avail,
                    "h": rng.normal(size=64).astype(np.float32) if memory and n != 5 else None})
    infer = Inference(None, torch.device("cpu"), 8, compile_=False, thread=False)
    calls = [infer._launch(net, sts[:2]), infer._launch(net, sts[2:])]  # (two calls, then one wait)
    infer.wait()
    res = infer._finish(calls[0]) + infer._finish(calls[1])
    assert [len(r["order"]) for r in res] == [4, 5, 1]
    E = 12
    ent, typ, cur = torch.zeros(3, E, fx.F), torch.zeros(3, E, dtype=torch.long), torch.zeros(3, E, dtype=torch.long)
    mask, order = torch.zeros(3, E, dtype=torch.bool), torch.zeros(4, 3, E, dtype=torch.long)
    for i, (st, r) in enumerate(zip(sts, res)):
        n, o = st["n"], st["n_own"]
        ent[i, :n], typ[i, :n], cur[i, :n], mask[i, :n] = (torch.from_numpy(st["ent"]), torch.from_numpy(st["type"]),
                                                          torch.from_numpy(st["cur"]), True)
        for k, f in enumerate(("order", "tgt", "bx", "by")):
            order[k, i, :o] = torch.from_numpy(r[f])
        assert bool(st["avail"][r["order"]].all())  # only orders it could pay for
    glob = torch.from_numpy(np.stack([st["glob"] for st in sts]))
    avail = torch.from_numpy(np.stack([st["avail"] for st in sts]))
    n_own = torch.tensor([st["n_own"] for st in sts])
    h0 = torch.from_numpy(np.stack([st["h"] if st["h"] is not None else np.zeros(64, np.float32) for st in sts]))
    with torch.no_grad():
        ev = evaluate(net, ent, typ, cur, mask, glob, n_own, *order[:, :, :fx.MAX_OWN], avail,
                      seq=(3, 1, h0, torch.zeros(3, 1, dtype=torch.bool)) if memory else None)
    for i, r in enumerate(res):
        o = sts[i]["n_own"]
        assert np.abs(ev["logp"][i, :o].numpy() - r["logp"]).max() < 1e-4
        assert abs(float(ev["value"][i]) - r["value"]) < 1e-4
        assert ("h" in r) == memory


def test_minibatches_of_similar_sizes():
    """The learner's minibatches: every step once an epoch, and steps of similar entity counts
    together (a minibatch pads to its widest step)."""
    from warcraftsim.fullgame.selfplay import minibatches
    rng = np.random.default_rng(0)
    sizes = rng.integers(5, 110, 8192)
    padded = {}
    for group in (1, 8):
        mbs = minibatches(sizes, 256, group, np.random.RandomState(0))
        assert len(mbs) == 32 and sorted(np.concatenate(mbs).tolist()) == list(range(8192))
        padded[group] = np.mean([sizes[m].max() for m in mbs])
    assert padded[8] < 0.65 * padded[1]
    odd = minibatches(sizes[:1000], 256, 8, np.random.RandomState(0))
    assert sorted(np.concatenate(odd).tolist()) == list(range(1000)) and sorted(len(m) for m in odd) == [232, 256, 256, 256]


@pytest.mark.parametrize("memory", [False, True])
def test_ppo_update_runs_on_minibatches_by_size(memory):
    """One PPO update over steps of different sizes (minibatches cut by entity count, the clone's KL
    term, the statistics read once at the end; with memory over sequences of them): finite losses,
    and the network moved."""
    import types

    from warcraftsim.fullgame.model import act
    from warcraftsim.fullgame.selfplay import ppo_update
    net, ref = _net(memory), _net(memory)
    rng = np.random.default_rng(0)
    steps = []
    for i in range(24):
        n, own = int(rng.integers(3, 13)), int(rng.integers(1, 4))
        st = {"n": n, "n_own": own, "ent": rng.normal(size=(n, fx.F)).astype(np.float32), "type": rng.integers(0, 20, n),
              "cur": rng.integers(0, 10, n), "glob": rng.normal(size=30).astype(np.float32)}
        with torch.no_grad():
            a = act(net, torch.from_numpy(st["ent"])[None], torch.from_numpy(st["type"])[None], torch.from_numpy(st["cur"])[None],
                    torch.ones(1, n, dtype=torch.bool), torch.from_numpy(st["glob"])[None], torch.tensor([own]))
        steps.append({**st, **{k: a[k][0, :own].numpy() for k in ("order", "tgt", "bx", "by", "logp")}, "avail": None,
                      "adv": float(rng.normal()), "ret": float(rng.normal())})
        if i % 2:  # the advisor's labels (on-policy distillation): an order, a unit or a point target
            steps[-1].update(y_order=rng.integers(0, 4, own), y_ptr=np.where(rng.random(own) < 0.5, rng.integers(0, n, own), -1),
                             y_x=rng.integers(0, 128, own), y_y=rng.integers(0, 128, own))
    args = types.SimpleNamespace(epochs=2, minibatch=8, pad_groups=2, seq_len=4 if memory else 1, bf16=0, clip=0.2,
                                 vf_coef=0.5, ent_coef=0.01, ref_kl=0.2, bc_coef=0.0, max_grad_norm=0.5, opd_coef=0.1,
                                 noise_scale=1)
    before = net.value_head[0].weight.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    chunks = [steps[a:a + 8] for a in range(0, 24, 8)] if memory else None  # (three games' pieces)
    ref.allowed[:, 1:] = False  # (orders only the learner may give: the cloning loss allows more as it goes)
    held = {k: v.detach().clone() for k, v in net.state_dict().items()}
    parts = ppo_update(net, ref, opt, steps, args, False, torch.device("cpu"), chunks, measure=True, terms=True)
    assert {"all", "all adam", "group value head", "term policy", "term value", "term kl"} <= set(parts)
    assert all(np.isfinite(v) for pair in parts.values() for v in pair)
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in held.items())  # (a measurement takes no step)
    out = ppo_update(net, ref, opt, steps, args, False, torch.device("cpu"), chunks)
    assert {"loss/policy", "loss/value", "loss/entropy", "loss/kl", "loss/clipfrac", "loss/ref_kl", "grad_norm",
            "loss/opd", "opd/acc", "opd/steps"} <= set(out)
    assert all(np.isfinite(v) for v in out.values()) and 0 <= out["loss/ref_kl"] < 10
    assert float((net.value_head[0].weight - before).abs().max()) > 0


def test_cloning_loss_on_shuffled_steps_with_memory():
    """Self-play's auxiliary cloning loss draws shuffled steps (no lanes): a network with memory
    takes each as a game's first step."""
    from warcraftsim.fullgame.bc import losses
    net = _net(True)
    rng = np.random.default_rng(0)
    B, E, O = 4, 6, 3
    b = {"ent": torch.from_numpy(rng.normal(size=(B, E, fx.F)).astype(np.float32)), "type": torch.from_numpy(rng.integers(0, 20, (B, E))),
         "cur": torch.from_numpy(rng.integers(0, 10, (B, E))), "mask": torch.ones(B, E, dtype=torch.bool),
         "glob": torch.from_numpy(rng.normal(size=(B, 30)).astype(np.float32)), "n_own": torch.full((B,), O),
         "y_order": torch.from_numpy(rng.integers(0, 5, (B, E))), "y_ptr": torch.full((B, E), -1),  # (labels as wide as the view)
         "y_x": torch.from_numpy(rng.integers(0, fx.BINS, (B, E))), "y_y": torch.from_numpy(rng.integers(0, fx.BINS, (B, E))),
         "avail": torch.ones(B, 30, dtype=torch.bool), "ret": torch.zeros(B)}
    loss, _ = losses(net, b, torch.device("cpu"), None, value_coef=0.0, stats=False)
    loss.backward()
    assert torch.isfinite(loss) and net.mem_in.weight.grad is not None


def test_league_with_an_exploiter(tmp_path):
    """--exploiter-share: games between the learner and its exploiter are a launch kind of their
    own (out of the others' shares alike); the learner's results against it are kept and restored,
    and its snapshots join the league under their own name."""
    lg = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=4, pfsp="hard", exploiter_share=0.2)
    spec = lg.spec()
    p = {x["kind"]: x["p"] for x in spec["launch"]}
    assert abs(p["exploit"] - 0.2) < 1e-9 and abs(sum(x["p"] for x in spec["launch"]) - 1.0) < 1e-9
    assert abs(p["agents"] - 0.4) < 1e-9
    for o in (1.0, -1.0, -1.0, 0.0):
        lg.member("exploiter").record(o)
    assert abs(lg.train_keys()["league/exploiter_vs_main"] - (1 - 1.5 / 4)) < 1e-9
    lg.add_snapshot(tmp_path / "x.pt", 100, name="exploiter:100")
    lg.exploiter_resets = 2
    lg.write()
    again = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=4, pfsp="hard", exploiter_share=0.2)
    (tmp_path / "x.pt").write_bytes(b"")
    again.restore(json.loads((tmp_path / "league.json").read_text()))
    assert again.exploiter.recent == lg.exploiter.recent and again.exploiter_resets == 2
    assert any(m.name == "exploiter:100" for m in again.past)
    plain = League(tmp_path, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=4, pfsp="hard")
    assert plain.member("exploiter") is None and all(x["kind"] != "exploit" for x in plain.spec()["launch"])


def test_shaping_counts_held_resources_against_a_player():
    import types

    from warcraftsim.fullgame.selfplay import shaped
    obs = types.SimpleNamespace(players={0: types.SimpleNamespace(gold=1000, lumber=200), 1: types.SimpleNamespace(gold=100, lumber=0)})
    mat = {0: 5000.0, 1: 4000.0}
    assert shaped(obs, mat, 0.0) is mat
    assert shaped(obs, mat, 0.5) == {0: 5000.0 - 600.0, 1: 4000.0 - 50.0}


def test_cloning_sides_winners_and_short_games():
    from warcraftsim.fullgame.bc import sides_of
    g = lambda res, secs: {"meta": {"result": res, "game_seconds": secs}}  # noqa: E731
    won1 = g({"0": "DEFEAT", "1": "VICTORY"}, 250.0)
    assert sides_of(won1) == (0, 1) and sides_of(won1, winners=True) == (1,)
    assert sides_of(won1, max_minutes=4) == () and sides_of(won1, winners=True, max_minutes=6) == (1,)
    assert sides_of(g({"0": "TIE", "1": "TIE"}, 900.0), winners=True) == ()
    late = {"meta": {"result": {"0": "VICTORY", "1": "DEFEAT"}, "game_seconds": 700.0, "steps": 1400,
                     "step_seconds": 0.5, "takeover": {"player": 0, "step": 800}}}  # decided 5 min after it
    assert sides_of(late, winners=True, max_minutes=6) == (0,)
    late["meta"]["takeover"]["step"] = 1500  # the game ended before the takeover
    assert sides_of(late, winners=True, max_minutes=6) == ()


def test_shadow_games_learn_from_the_advised_side():
    from warcraftsim.fullgame.bc import sides_of
    from warcraftsim.fullgame.collect import command_row
    from warcraftsim.protocol import Build, ImmediateOrder, PointOrder, ShadowAI, TargetOrder, encode_commands, command_ops
    lost = {"meta": {"result": {"0": "DEFEAT", "1": "VICTORY"}, "game_seconds": 300.0, "shadow": {"player": 0}}}
    assert sides_of(lost, winners=True) == (0, 1)  # the advised side counts whoever won
    assert sides_of(lost, winners=True, max_minutes=4) == (0,)
    assert command_ops(encode_commands([ShadowAI(0), ImmediateOrder(5, 851972)])) == [95, 3]
    assert command_row(7, ImmediateOrder(5, 851972)) == (7, 5, 851972, 0, 0, 0, 0)
    assert command_row(7, PointOrder(5, 851983, 100.4, -20.0)) == (7, 5, 851983, 1, 100, -20, 0)
    assert command_row(7, TargetOrder(5, 852018, 9)) == (7, 5, 852018, 2, 0, 0, 9)
    assert command_row(7, Build(5, "hhou", 10.0, 20.0))[2:4] == (int.from_bytes(b"hhou", "big"), 1)


def test_fixed_shape_minibatches_for_cuda_graphs():
    """collate_seq pads to a width and to fixed sequences, and with labels gives the advisor's label
    arrays even when no step has any (a CUDA graph captured with them found none: a KeyError)."""
    import torch

    from warcraftsim.fullgame.selfplay import collate_seq
    st = {"ent": np.zeros((3, fx.F), np.float16), "type": np.zeros(3, np.int16), "cur": np.zeros(3, np.int16),
          "glob": np.zeros(30, np.float32), "n": 3, "n_own": 1, "avail": None, "h": None, "logp": np.zeros(1, np.float32),
          "adv": 0.0, "ret": 0.0, **{k: np.zeros(1, np.int16) for k in ("order", "tgt", "bx", "by")}}
    mb = collate_seq([[st, st]], torch.device("cpu"), width=32, B=2, T=4, labels=True)
    assert mb["ent"].shape == (8, 32, fx.F) and mb["valid"].tolist() == [True, True] + [False] * 6
    assert not mb["y_has"].any() and mb["y_order"].shape == (8, 32) and mb["seq"][:2] == (2, 4)


def test_a_restarted_run_draws_other_launches():
    from warcraftsim.fullgame.selfplay import game_rng
    draws = lambda cfg, w, k: [game_rng(cfg, w, k).random() for _ in range(3)]  # noqa: E731
    a = {"seed": 0, "start_update": 100}
    assert draws(a, 1, 2) == draws(dict(a), 1, 2)  # (a thread's stream is its own, and repeatable)
    assert draws(a, 1, 2) != draws(a, 2, 1) and draws(a, 0, 16) != draws(a, 1, 0)
    assert draws(a, 1, 2) != draws({"seed": 0, "start_update": 101}, 1, 2)
    assert draws({"seed": 0}, 1, 2) == draws({"seed": 0, "start_update": 0}, 1, 2)


def test_checkpoint_keeps_adam_state(tmp_path):
    from warcraftsim.fullgame.selfplay import load_optimizer, save_checkpoint

    net = torch.nn.Linear(3, 2)
    net.config = {}
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for steps in (10, 20, 30, 40):
        net(torch.randn(4, 3)).sum().backward()
        opt.step()
        save_checkpoint(tmp_path / f"{steps:016d}.pt", net, opt, {}, steps, steps, keep_opt=2)
    assert sorted(p.name for p in tmp_path.glob("*.adam")) == [f"{30:016d}.adam", f"{40:016d}.adam"]
    fresh = torch.optim.Adam(net.parameters(), lr=5e-5)
    assert load_optimizer(fresh, tmp_path / f"{40:016d}.pt", "cpu", 5e-5)
    assert fresh.param_groups[0]["lr"] == 5e-5
    assert torch.equal(fresh.state[net.weight]["exp_avg"], opt.state[net.weight]["exp_avg"])
    older = torch.optim.Adam(net.parameters())  # (its own not kept: the nearest saved one's, 30's)
    assert load_optimizer(older, tmp_path / f"{10:016d}.pt", "cpu", 5e-5)
    assert older.state[net.weight]["step"] == 3


def test_set_dropout():
    from warcraftsim.fullgame.model import FullGameNet
    from warcraftsim.fullgame.selfplay import set_dropout

    net = FullGameNet(n_types=5, n_cur=5, n_orders=7, G=4, d=16, heads=2, layers=1, dropout=0.1)
    set_dropout(net, 0.0)
    assert all(m.p == 0.0 for m in net.modules() if isinstance(m, torch.nn.Dropout))
    assert all(m.dropout == 0.0 for m in net.modules() if isinstance(m, torch.nn.MultiheadAttention))
    assert net.config["dropout"] == 0.0


def test_material_counts_hero_levels():
    from types import SimpleNamespace

    from warcraftsim.fullgame.trace import material

    ua = np.zeros((3, 32), np.int32)
    ua[:, 1] = [10, 20, 10]  # types: a hero type (10), a footman type (20)
    ua[:, 2] = [0, 0, 1]  # owners
    ua[:, 6], ua[:, 7] = [500, 420, 250], [500, 420, 500]  # hit points, maximum
    ua[:, 14] = [3, 0, 5]  # hero levels (0: not a hero)
    obs = SimpleNamespace(unit_array=ua)
    values = {"10": 525, "20": 135}
    assert material(obs, values) == {0: 660.0, 1: 262.5}
    # level 3: two levels above the first; the enemy's level-5 hero at half its hit points
    assert material(obs, values, 100.0) == {0: 860.0, 1: 0.5 * (525 + 400)}


def test_grow_model_plays_as_before():
    import importlib.util
    from pathlib import Path

    from warcraftsim.fullgame.model import FullGameNet

    spec = importlib.util.spec_from_file_location("grow_model", Path(__file__).parents[2] / "scripts" / "grow_model.py")
    gm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gm)
    torch.manual_seed(0)
    net = FullGameNet(n_types=5, n_cur=5, n_orders=7, G=6, d=16, heads=2, layers=1, memory=True).eval()
    opt = torch.optim.Adam(net.parameters())
    net.value_head[-1].bias.sum().backward()
    opt.step()
    big = gm.grow(net, 3)
    ent, typ, cur = torch.randn(2, 4, fx.F), torch.randint(0, 5, (2, 4)), torch.randint(0, 5, (2, 4))
    mask, glob = torch.ones(2, 4, dtype=torch.bool), torch.randn(2, 6)
    with torch.no_grad():
        assert torch.allclose(net.encode(ent, typ, cur, mask, glob)[1], big.encode(ent, typ, cur, mask, glob)[1], atol=1e-5)
    state = gm.grow_adam(opt.state_dict(), net, big)
    opt2 = torch.optim.Adam(big.parameters())
    opt2.load_state_dict(state)
    assert torch.equal(opt2.state[big.value_head[-1].bias]["exp_avg"], opt.state[net.value_head[-1].bias]["exp_avg"])


def test_frame_is_the_duel_maps_old_one_by_default():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-3000, 3000, 50), rng.uniform(-3000, 3000, 50)
    for sign in (1.0, -1.0):
        fx_, fy_ = fx.frame_xy(x, y, sign)
        assert np.allclose(fx_, sign * x / 3072.0) and np.allclose(fy_, y / 3072.0)
        bx, by = fx.world_bins(x, y, sign)
        old = lambda v: np.clip(((v + 3072.0) / 6144.0 * 128).astype(np.int64), 0, 127)  # noqa: E731
        assert (bx == old(sign * x)).all() and (by == old(y)).all()
        wx, wy = fx.bins_world(int(bx[0]), int(by[0]), sign)
        assert abs(wx - x[0]) <= 24.1 and abs(wy - y[0]) <= 24.1


def test_frame_anchored_at_own_start_on_a_larger_map():
    saved = (fx.STARTS, fx.BIN_RANGE)
    try:
        fx.set_geometry(((-5184.0, 2944.0), (4672.0, 2944.0)), 3.25)
        assert fx.BINS == 416
        for sign, (ox, oy) in ((1.0, (-5184.0, 2944.0)), (-1.0, (4672.0, 2944.0))):
            px, py = fx.frame_xy(ox + 300 * sign, oy - 200, sign)  # (in front of its base, a little south)
            assert np.isclose(px, -2300 / 3072 + 300 / 3072) and np.isclose(py, -200 / 3072)
            bx, by = fx.world_bins(ox + 300 * sign, oy - 200, sign)
            wx, wy = fx.bins_world(int(bx), int(by), sign)
            assert abs(wx - (ox + 300 * sign)) <= 24.1 and abs(wy - (oy - 200)) <= 24.1
    finally:
        fx.set_geometry(*saved)
        import os
        os.environ.pop("WARCRAFTSIM_MAP_GEOMETRY", None)


def test_grow_bins_plays_as_before():
    import importlib.util
    from pathlib import Path

    from warcraftsim.fullgame.model import FullGameNet

    spec = importlib.util.spec_from_file_location("grow_bins", Path(__file__).parents[2] / "scripts" / "grow_bins.py")
    gb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gb)
    torch.manual_seed(0)
    net = FullGameNet(n_types=5, n_cur=5, n_orders=7, G=6, d=16, heads=2, layers=1, memory=True).eval()
    big, off = gb.grow(net, 416)
    assert off == 144 and big.bins == 416
    z = torch.randn(3, 2, 16)
    x = torch.randint(0, 128, (3, 2))
    with torch.no_grad():
        assert torch.allclose(net.point_x(z), big.point_x(z)[..., off:off + 128])
        assert torch.allclose(net.y_logits(z, x), big.y_logits(z, x + off)[..., off:off + 128], atol=1e-5)
        assert torch.softmax(big.point_x(z), -1)[..., :off].sum(-1).max() < 0.05


def test_league_inherited_by_a_fork(tmp_path):
    """A fork starts with its parent's league: the past snapshots that fit, renamed after the
    parent (steps count per run), with their records; the curriculum levels; room kept for the
    fork's own first snapshot, the parent's first kept."""
    parent = tmp_path / "fgself-1"
    parent.mkdir()
    lg = League(parent, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=3, pfsp="hard",
                curriculum=(0.3, 0.1, 0.9, 100), mode="tax")
    lg.past = [Member(f"past:{s}", path=str(parent / f"{s}.pt"), steps=s) for s in (0, 10, 20, 30)]
    lg.past[1].wins, lg.past[1].recent = 3.0, [1.0, 1.0, 1.0]
    lg.past.append(Member("past:fgself-0/5", path=str(parent / "old.pt"), steps=5))
    lg.curriculum("script:ai-normal", 1.0)
    lg.write()
    child = League(tmp_path / "fgself-2", ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=3,
                   pfsp="hard", curriculum=(0.3, 0.1, 0.9, 100), mode="tax")
    names = child.inherit(json.loads((parent / "league.json").read_text()), "fgself-1",
                          lambda p: not p.endswith("20.pt"))
    assert names == ["past:fgself-1/0", "past:fgself-0/5"]  # (the first, the newest; 20 didn't fit)
    full = League(tmp_path / "fgself-3", ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=9,
                  pfsp="hard", curriculum=(0.3, 0.1, 0.9, 100), mode="tax")
    full.inherit(json.loads((parent / "league.json").read_text()), "fgself-1", lambda p: True)
    m = full.member("past:fgself-1/10")
    assert m is not None and m.wins == 3.0 and m.recent == [1.0, 1.0, 1.0]
    assert full.level[("script:ai-normal", "")] == pytest.approx(0.2)
    assert full.scripts["script:ai-normal"].games == 0  # (the records against the AI stay the parent's)


def test_league_inherit_skips_fixed_members(tmp_path):
    """A fork takes its parent's past snapshots, not its fixed members (--league-add's: its own --league-add adds
    them again), and they take no room of --max-past: the parent's first snapshot kept (audit 7: index 0, a fixed
    member then, had been kept and a snapshot dropped)."""
    parent = tmp_path / "fgself-1"
    parent.mkdir()
    lg = League(parent, ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=3, pfsp="hard")
    lg.past = [Member("fixed:fgself-130/5.pt", path=str(parent / "f.pt"), steps=0)]
    lg.past += [Member(f"past:{s}", path=str(parent / f"{s}.pt"), steps=s) for s in (0, 10, 20)]
    lg.write()
    child = League(tmp_path / "fgself-2", ["normal"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=3, pfsp="hard")
    names = child.inherit(json.loads((parent / "league.json").read_text()), "fgself-1", lambda p: True)
    assert names == ["past:fgself-1/0", "past:fgself-1/20"]


def test_gradient_noise_scale():
    """NoiseMeter and NoiseScale on gradients drawn as G + noise / sqrt(b) (per-step noise S = I * s2):
    |G|^2 and tr(S) come out unbiased, their averaged ratio is B_simple = tr(S) / |G|^2; in Adam's metric
    with the same denominator for every weight the same; the one part ("other") the whole."""
    from warcraftsim.fullgame.selfplay import NoiseMeter, NoiseScale
    g = torch.Generator().manual_seed(0)
    d, k, b, s2 = 1000, 32, 256.0, 4.0
    G = torch.randn(d, generator=g) * 0.05  # |G|^2 ~ 2.5, tr(S) = 4000: B_simple ~ 1600
    net = torch.nn.Module()
    net.w = torch.nn.Parameter(torch.zeros(d))
    opt = torch.optim.Adam(net.parameters())
    net.w.grad = torch.ones(d)
    opt.step()  # (Adam's state: the same v for every weight)
    ns, out = NoiseScale(), {}
    for _ in range(200):
        meter = NoiseMeter(net, opt)
        for row in G + torch.randn(k, d, generator=g) * (s2 / b) ** 0.5:
            meter.add("all", [row])
        out = ns.add(meter.parts(b), minibatch=256)
    want = d * s2 / float((G ** 2).sum())
    assert out["grad/noise_scale"] == pytest.approx(want, rel=0.1)
    assert out["grad/noise_scale_adam"] == pytest.approx(out["grad/noise_scale"], rel=1e-3)
    assert out["grad/noise_group/other"] == pytest.approx(out["grad/noise_scale"], rel=1e-6)
    assert out["grad/snr"] == pytest.approx(256 / out["grad/noise_scale"])


def test_exploiter_versions_served_as_snapshots(tmp_path):
    """The exploiter's weights as numbered files (the newest few kept) and exploiter.json naming the
    newest: an exploiter game plays that file like a past snapshot."""
    from warcraftsim.fullgame.selfplay import exploiter_key, publish_exploiter
    net = _net(True)
    for v in range(5):
        publish_exploiter(net, v, tmp_path, {}, keep=3)
    assert [p.name for p in sorted((tmp_path / "exploiter").glob("*.pt"))] == ["00000002.pt", "00000003.pt", "00000004.pt"]
    key = exploiter_key({"run_dir": str(tmp_path)})
    assert key.endswith("00000004.pt")
    ck = torch.load(key, weights_only=False)
    assert ck["version"] == 4 and ck["config"] == net.config and set(ck["model"]) == set(net.state_dict())


def test_shaping_anneal_in_the_league_spec(tmp_path):
    """--shaping-anneal: the weight falls linearly to 0 over that many updates and reaches the games through the
    league's spec (each game keeps the weight it started with)."""
    import types

    from warcraftsim.fullgame.selfplay import shaping_now
    args = types.SimpleNamespace(shaping=0.5, shaping_anneal=100)
    assert [shaping_now(args, u) for u in (0, 50, 100, 150)] == [0.5, 0.25, 0.0, 0.0]
    lg = League(tmp_path, ["insane"], {"ai": 0.5, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard")
    assert "shaping" not in lg.spec()
    lg.shaping = 0.25
    assert lg.spec()["shaping"] == 0.25


def test_material_worker_cap():
    """--worker-cap: a player's workers count only as much as that many of them in the shaping's material."""
    import types

    from warcraftsim.fullgame.trace import material
    code = lambda s: int.from_bytes(s.encode(), "big")  # noqa: E731
    unit = lambda t, owner: types.SimpleNamespace(owner=owner, flags=0, type_id=code(t), hp=10, max_hp=10, hero_level=0)  # noqa: E731
    obs = types.SimpleNamespace(units=[unit("hpea", 0) for _ in range(30)] + [unit("hfoo", 0), unit("hpea", 1)])
    values = {str(code("hpea")): 75, str(code("hfoo")): 135}
    assert material(obs, values) == {0: 30 * 75 + 135, 1: 75}
    capped = material(obs, values, worker_cap=20)
    assert capped[0] == pytest.approx(20 * 75 + 135) and capped[1] == 75


def test_reward_parts_gdpo():
    """--reward-parts (GDPO): the value head split per reward plays as before; each part's GAE over a chunk with the
    network's own part values, normalized on its own (a near-constant part not blown up past the floor), summed; a
    chunk's last step without its game's end is neutral; a PPO update fits each part's value."""
    import types

    from warcraftsim.fullgame.model import act, split_value
    from warcraftsim.fullgame.selfplay import PART_NAMES, parts_pass, ppo_update
    net = _net(True)
    g, glob = torch.randn(5, 64), torch.randn(5, 30)
    v0 = net.value(g, glob)
    net = split_value(net, len(PART_NAMES))
    assert net.config["vparts"] == 3 and torch.allclose(net.value(g, glob), v0, atol=1e-6)
    rng = np.random.default_rng(1)
    chunks = []
    for c in range(3):
        chunk = []
        for i in range(6):
            n, own = 4, 2
            st = {"n": n, "n_own": own, "ent": rng.normal(size=(n, fx.F)).astype(np.float32), "type": rng.integers(0, 20, n),
                  "cur": rng.integers(0, 10, n), "glob": rng.normal(size=30).astype(np.float32), "h": None}
            with torch.no_grad():
                a = act(net, torch.from_numpy(st["ent"])[None], torch.from_numpy(st["type"])[None],
                        torch.from_numpy(st["cur"])[None], torch.ones(1, n, dtype=torch.bool),
                        torch.from_numpy(st["glob"])[None], torch.tensor([own]))
            st.update({k: a[k][0, :own].numpy() for k in ("order", "tgt", "bx", "by", "logp")})
            st.update(avail=None, done=c == 0 and i == 5, adv=0.0, ret=0.0,
                      rparts=np.array([1.0 if c == 0 and i == 5 else 0.0, rng.normal() * 0.1, 1e-4 * rng.normal()], np.float32))
            chunk.append(st)
        chunks.append(chunk)
    args = types.SimpleNamespace(seq_len=4, minibatch=8, bf16=0, gamma=0.99, lam=0.95, upgo=1.0, part_floor=0.1,
                                 part_weights="1,1,1", epochs=1, pad_groups=1, clip=0.2, vf_coef=0.5, ent_coef=0.0, ref_kl=0.0,
                                 bc_coef=0.0, max_grad_norm=0.5, opd_coef=0.0)
    out = parts_pass(net, chunks, args, torch.device("cpu"))
    assert set(out) == {f"parts/{p} {w}" for p in PART_NAMES for w in ("adv std", "return")}
    last = chunks[0][-1]  # (the game's end: its own GAE, outcome part)
    assert last["ret_parts"][0] == pytest.approx(1.0, abs=1e-5) and np.isfinite(last["adv"])
    for c in chunks[1:]:  # (no end: the last step bootstraps only)
        assert c[-1]["adv"] == 0.0 and np.allclose(c[-1]["ret_parts"], c[-1]["vp"])
    s = chunks[1][0]
    nxt = chunks[1][1]
    assert s["advp"][1] == pytest.approx(s["rparts"][1] + 0.99 * nxt["vp"][1] - s["vp"][1] + 0.99 * 0.95 * nxt["advp"][1], rel=1e-4, abs=1e-6)
    trained = [st for c in chunks for st in (c if c[-1]["done"] else c[:-1])]
    A = np.stack([st["advp"] for st in trained])
    assert A[:, 2].std() < 0.1 * A[:, 0].std()  # (the strategy part: tiny; held at the floor, not scaled up to 1)
    steps = [st for c in chunks for st in c]
    before = net.value_head[2].weight.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    res = ppo_update(net, None, opt, steps, args, False, torch.device("cpu"), chunks)
    assert np.isfinite(res["loss/value"]) and float((net.value_head[2].weight - before).abs().max()) > 0


def test_adam_state_matched_by_name_for_added_parameters(tmp_path):
    """A network with parameters added since its checkpoint (--opsd-*: the privileged path, registered among the
    others): Adam's state of the parameters it shares, by name; the new ones from zero (not a fresh optimizer)."""
    from warcraftsim.fullgame.model import FullGameNet
    from warcraftsim.fullgame.selfplay import load_optimizer, save_checkpoint

    small = dict(n_types=5, n_cur=2, n_orders=7, G=12, d=16, layers=1, priv=4)
    old = FullGameNet(**small)
    opt = torch.optim.Adam(old.parameters(), lr=1e-3)
    for p in old.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    save_checkpoint(tmp_path / f"{5:016d}.pt", old, opt, {}, 5, 5)
    new = FullGameNet(**small, privileged=True)
    new.load_state_dict(old.state_dict(), strict=False)
    fresh = torch.optim.Adam(new.parameters(), lr=5e-5)
    assert not load_optimizer(torch.optim.Adam(new.parameters()), tmp_path / f"{5:016d}.pt", "cpu", 5e-5)  # (no net)
    assert load_optimizer(fresh, tmp_path / f"{5:016d}.pt", "cpu", 5e-5, new)
    names = dict(new.named_parameters())
    assert torch.equal(fresh.state[names["order.2.weight"]]["exp_avg"], opt.state[dict(old.named_parameters())["order.2.weight"]]["exp_avg"])
    assert names["priv_pol.0.weight"] not in fresh.state and fresh.param_groups[0]["lr"] == 5e-5


def test_production_counts_expansions_and_creeps():
    """A hall finished far from its player's start at a gold mine is an expansion; one at home is not. A neutral
    unit killed by a player is a creep."""
    from types import SimpleNamespace as NS

    from warcraftsim.fullgame.trace import Production

    code = lambda c: int.from_bytes(c.encode(), "big")  # noqa: E731
    player = NS(gold=0, lumber=0, food_used=5, food_cap=12, gold_gathered=0, lumber_gathered=0, start_x=0.0, start_y=0.0)
    units = [NS(id=1, type_id=code("ngol"), owner=15, x=300.0, y=0.0), NS(id=2, type_id=code("ngol"), owner=15, x=4000.0, y=0.0),
             NS(id=10, type_id=code("htow"), owner=0, x=600.0, y=200.0), NS(id=11, type_id=code("htow"), owner=0, x=3700.0, y=300.0),
             NS(id=20, type_id=code("nkob"), owner=12, x=2000.0, y=0.0), NS(id=21, type_id=code("hfoo"), owner=0, x=2000.0, y=10.0)]
    ev = lambda k, a, b=0, c=0: NS(kind=k, a=a, b=b, c=c)  # noqa: E731
    obs = NS(players={0: player, 1: player}, units=units, events=[], game_time=1.0)
    prod = Production()
    prod.step(obs)
    prod.step(NS(**{**vars(obs), "events": [ev(3, 10, code("htow")), ev(3, 11, code("htow")), ev(1, 20, 21)], "game_time": 300.0}))
    row = prod.row(0, obs)
    assert (row["expansions"], row["expansion_t"], row["halls_home"], row["creeps"]) == (1, 300, 1, 1)


def test_production_records_first_completions_and_the_order():
    """The episode row's "first" (each type's first completion, game seconds) and "order" (the first completions in
    order): the early decisions with their timing, for mining choices that decide games (scripts/levers)."""
    from types import SimpleNamespace as NS

    from warcraftsim.fullgame import trace
    from warcraftsim.fullgame.trace import Production

    code = lambda c: int.from_bytes(c.encode(), "big")  # noqa: E731
    player = NS(gold=0, lumber=0, food_used=5, food_cap=12, gold_gathered=0, lumber_gathered=0, start_x=0.0, start_y=0.0)
    units = [NS(id=10, type_id=code("htow"), owner=0, x=0.0, y=0.0), NS(id=11, type_id=code("hbar"), owner=0, x=50.0, y=0.0),
             NS(id=12, type_id=code("halt"), owner=0, x=90.0, y=0.0)]
    ev = lambda k, a, b=0, c=0: NS(kind=k, a=a, b=b, c=c)  # noqa: E731
    obs = NS(players={0: player, 1: player}, units=units, events=[], game_time=1.0)
    prod = Production()
    prod.step(obs)
    prod.step(NS(**{**vars(obs), "events": [ev(6, 10, 50, code("hpea"))], "game_time": 20.4}))
    prod.step(NS(**{**vars(obs), "events": [ev(3, 11, code("hbar"))], "game_time": 95.0}))
    prod.step(NS(**{**vars(obs), "events": [ev(6, 12, 51, code("Hamg")), ev(6, 10, 52, code("hpea"))], "game_time": 130.6}))
    prod.step(NS(**{**vars(obs), "events": [ev(9, 11, code("Rhde"), 1)], "game_time": 300.0}))
    row = prod.row(0, obs)
    assert row["first"] == {"hpea": 20, "hbar": 95, "Hamg": 131, "Rhde": 300}
    assert row["order"] == [["hpea", 20], ["hbar", 95], ["Hamg", 131], ["Rhde", 300]]
    assert prod.row(1, obs)["first"] == {} and row["trained"]["hpea"] == 2
    for i in range(trace.ORDER_N + 4):  # (the order keeps the first ORDER_N)
        prod._first(0, f"x{i:03d}", 400 + i)
    assert len(prod.row(0, obs)["order"]) == trace.ORDER_N and len(prod.row(0, obs)["first"]) == 4 + trace.ORDER_N + 4


def test_production_counts_a_haunted_mine_as_an_expansion():
    """Undead expand with a haunted gold mine (no hall needed): one finished far from its start counts."""
    from types import SimpleNamespace as NS

    from warcraftsim.fullgame.trace import Production

    code = lambda c: int.from_bytes(c.encode(), "big")  # noqa: E731
    player = NS(gold=0, lumber=0, food_used=5, food_cap=12, gold_gathered=0, lumber_gathered=0, start_x=0.0, start_y=0.0)
    units = [NS(id=2, type_id=code("ngol"), owner=15, x=4000.0, y=0.0), NS(id=11, type_id=code("ugol"), owner=0, x=4000.0, y=0.0)]
    obs = NS(players={0: player, 1: player}, units=units, events=[], game_time=1.0)
    prod = Production()
    prod.step(obs)
    prod.step(NS(**{**vars(obs), "events": [NS(kind=3, a=11, b=code("ugol"), c=0)], "game_time": 400.0}))
    assert prod.row(0, obs)["expansions"] == 1


def test_production_counts_deaths_of_units_already_gone():
    """A dead unit is mostly gone from the step that reports its death: its owner as last seen counts it (the step's
    own table had missed ~half of the deaths, kills and creeps; audit 8)."""
    from types import SimpleNamespace as NS

    from warcraftsim.fullgame.trace import Production

    code = lambda c: int.from_bytes(c.encode(), "big")  # noqa: E731
    player = NS(gold=0, lumber=0, food_used=5, food_cap=12, gold_gathered=0, lumber_gathered=0, start_x=0.0, start_y=0.0)
    units = [NS(id=5, type_id=code("hfoo"), owner=0, x=0.0, y=0.0), NS(id=6, type_id=code("ogru"), owner=1, x=10.0, y=0.0),
             NS(id=7, type_id=code("nkob"), owner=12, x=20.0, y=0.0)]
    obs = NS(players={0: player, 1: player}, units=units, events=[], game_time=1.0)
    prod = Production()
    prod.step(obs)
    gone = NS(players={0: player, 1: player}, units=[units[1]], game_time=2.0,
              events=[NS(kind=1, a=5, b=6, c=0), NS(kind=1, a=7, b=6, c=0)])  # (the footman and the kobold removed)
    prod.step(gone)
    assert (prod.lost[0], prod.kills[1], prod.creeps[1]) == (1, 1, 1)


def test_league_keeps_fixed_opponents(tmp_path):
    """--league-add: a "fixed:" member stays however many snapshots come; the others keep the first and the newest."""
    from warcraftsim.fullgame.selfplay import League, Member
    lg = League(tmp_path, ["normal"], {"ai": 0.25, "self": 0.5, "past": 0.5}, max_past=2, pfsp="hard")
    lg.past.insert(0, Member("fixed:fgself-130/5534555.pt", path="x.pt", steps=0))
    for s in (1, 2, 3, 4):
        lg.add_snapshot(tmp_path / f"{s}.pt", s)
    assert [m.name for m in lg.past] == ["fixed:fgself-130/5534555.pt", "past:1", "past:4"]


def test_league_fixed_opponents_by_pfsp(tmp_path):
    """--league-add-pfsp: the fixed opponents' share goes to the ones that beat the learner (PFSP, floor 0.05); off: evenly,
    as before."""
    from warcraftsim.fullgame.selfplay import League, Member
    lg = League(tmp_path, ["normal"], {"ai": 0.25, "self": 0.5, "past": 0.5}, max_past=4, pfsp="hard")
    lg.fixed_share = 0.6
    weak, strong = Member("fixed:a/1.pt", path="a.pt", steps=0), Member("fixed:b/2.pt", path="b.pt", steps=0)
    weak.recent, strong.recent = [1.0] * 48, [0.0] * 48  # (smoothed: 0.98 -> the floor 0.05; 0.02 -> 0.96)
    lg.past = [weak, strong, Member("past:1", path="1.pt", steps=1)]
    even = {a["name"]: a["p"] for a in lg.spec()["agents"]}
    assert abs(even["fixed:a/1.pt"] - 0.5 * 0.6 / 2) < 1e-12 and even["fixed:a/1.pt"] == even["fixed:b/2.pt"]
    lg.fixed_pfsp = True
    by = {a["name"]: a["p"] for a in lg.spec()["agents"]}
    w = 0.98 ** 2
    assert abs(by["fixed:b/2.pt"] - 0.5 * 0.6 * w / (w + 0.05)) < 1e-9 and abs(by["fixed:a/1.pt"] - 0.5 * 0.6 * 0.05 / (w + 0.05)) < 1e-9
    assert abs(sum(by.values()) - sum(even.values())) < 1e-12 and by["past:1"] == even["past:1"]


def test_league_fixed_opponents_share(tmp_path):
    """--league-add-share: the fixed opponents take their share of the past snapshots' games however they did."""
    from warcraftsim.fullgame.selfplay import League, Member
    lg = League(tmp_path, ["normal"], {"ai": 0.25, "self": 0.5, "past": 0.5}, max_past=4, pfsp="hard")
    lg.fixed_share = 0.25
    fx_ = Member("fixed:fgself-130/5534555.pt", path="x.pt", steps=0)
    fx_.recent = [1.0, 1.0]  # (the learner won both: PFSP alone had drawn it 1.5%)
    lg.past = [fx_, Member("past:1", path="1.pt", steps=1), Member("past:2", path="2.pt", steps=2)]
    agents = {a["name"]: a["p"] for a in lg.spec()["agents"]}
    assert abs(agents["fixed:fgself-130/5534555.pt"] - 0.5 * 0.25) < 1e-9
    assert abs(sum(v for k, v in agents.items() if k.startswith("past:")) - 0.5 * 0.75) < 1e-9


def test_curriculum_below_zero_taxes_the_learner():
    """--curriculum-below learner: a level below 0 taxes the learner's income (its side), not a bonus to the AI's;
    above 0, and with the default, as before."""
    from warcraftsim.fullgame.selfplay import curriculum_tax
    assert curriculum_tax(0.3, {}, 1) == {"tax": 0.3}
    assert curriculum_tax(-0.27, {}, 1) == {"tax": -0.27}                                # (a bonus to the AI, as before)
    assert curriculum_tax(-0.27, {"curriculum_below": "ai"}, 1) == {"tax": -0.27}
    assert curriculum_tax(-0.27, {"curriculum_below": "learner"}, 1) == {"tax": 0.27, "tax_side": 1}
    assert curriculum_tax(0.3, {"curriculum_below": "learner"}, 0) == {"tax": 0.3}     # (above 0: the AI's)


def test_anchor_seq_drops_a_wider_memory_state():
    """selfplay.anchor_seq: an anchor's memory starts from the trajectory's h0 only when it is as wide; a d-384 network
    over a d-192 anchor (fgself-285) has the anchor's memory start from zero; no memory: None."""
    import torch
    from types import SimpleNamespace as NS
    from warcraftsim.fullgame.selfplay import anchor_seq
    h0, starts = torch.zeros(4, 384), torch.zeros(4, 8, dtype=torch.bool)
    assert anchor_seq(NS(memory=True, d=384), (4, 8, h0, starts))[2] is h0
    assert anchor_seq(NS(memory=True, d=192), (4, 8, h0, starts)) == (4, 8, None, starts)
    assert anchor_seq(NS(memory=False, d=192), (4, 8, h0, starts)) is None
    assert anchor_seq(NS(memory=True, d=192), None) is None
