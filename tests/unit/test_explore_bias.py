"""--explore-bias P,SIGMA (explore.py), on the CPU: the groups' order classes from a vocabulary; the draw only in a training
game's learner side without a target; the bias added after the masks (a masked class stays masked) and only to its
classes; the stored behaviour log-probability includes it, evaluate() does not; the flag off (or a row without a bias)
gives bit-identical samples and log-probabilities; the bias through every path a call takes (an actor's own Inference, the
shared rows the Python server and the C++ loop read: the loop's layout emulated here, its memcpy of a row's avail; the
remote games' wire); the steps' marker and the update's statistics. The C++ loop itself needs a GPU run
(scripts/check_native_infer.py): its source is unchanged, it copies a row's avail numbers as they are."""

from __future__ import annotations

import random
import types

import numpy as np
import pytest
import torch

from warcraftsim import paths
from warcraftsim.fullgame import explore as X
from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame import selfplay as S
from warcraftsim.fullgame import wire
from warcraftsim.fullgame.model import NEG, FullGameNet, act, evaluate

C, G = 30, 30


def code(c: str) -> int:
    return int.from_bytes(c.encode("latin-1"), "big")


def make_net(seed: int = 0, memory: bool = False) -> FullGameNet:
    torch.manual_seed(seed)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=C, G=G, d=32, layers=1, memory=memory).eval()
    net.allowed[:] = True
    net.order_kind[:] = fx.IMMEDIATE  # (no targets: an action's log-probability is its order's)
    return net


def batch(rng, N: int = 4, E: int = 10):
    avail = torch.from_numpy(rng.random((N, C)) < 0.6)
    avail[:, 0] = True
    return (torch.from_numpy(rng.normal(size=(N, E, fx.F)).astype(np.float32)),
            torch.from_numpy(rng.integers(1, 20, (N, E))), torch.from_numpy(rng.integers(0, 10, (N, E))),
            torch.ones(N, E, dtype=torch.bool),
            torch.from_numpy(rng.normal(size=(N, G)).astype(np.float32)), torch.full((N,), E), avail)


def steps(rng, k: int, bias=None, every: int = 2) -> list[dict]:
    out = []
    for i in range(k):
        n = int(rng.integers(3, 12))
        avail = rng.random(C) < 0.6
        avail[0] = True
        st = {"n": n, "n_own": min(5, n), "ent": rng.normal(size=(n, fx.F)).astype(np.float32),
              "type": rng.integers(1, 20, n), "cur": rng.integers(0, 10, n),
              "glob": rng.normal(size=G).astype(np.float32), "avail": avail, "h": None}
        if bias is not None and i % every == 0:
            st["explore"] = bias
        out.append(st)
    return out


def call(infer, net, sts, seed: int = 5) -> list[dict]:
    torch.manual_seed(seed)  # (an Inference without a generator draws from torch's)
    return infer._finish(infer._launch(net, sts))


def same(a: list[dict], b: list[dict]) -> bool:
    return all(np.array_equal(x[k], y[k]) for x, y in zip(a, b) for k in ("order", "tgt", "bx", "by", "logp")) and \
        all(x["value"] == y["value"] and x["entropy"] == y["entropy"] for x, y in zip(a, b))


# ---- the groups and the draw --------------------------------------------------------------------------------------

def test_groups_of_a_vocabularys_classes():
    want = {("hkee", fx.IMMEDIATE): "tier", ("etoe", fx.IMMEDIATE): "tier", ("Rhme", fx.IMMEDIATE): "research",
            ("Resm", fx.IMMEDIATE): "research", ("htow", fx.POINT): "expand", ("ugol", fx.UNIT): "expand",
            ("harm", fx.POINT): "tech", ("ofor", fx.POINT): "tech", ("edob", fx.POINT): "tech", ("utom", fx.POINT): "tech",
            ("hmtm", fx.IMMEDIATE): "siege_air", ("ugar", fx.IMMEDIATE): "siege_air", ("ehip", fx.IMMEDIATE): "siege_air",
            ("Hamg", fx.IMMEDIATE): "hero", ("Nalc", fx.UNIT): "hero", ("phea", fx.UNIT): "shop",
            ("stwp", fx.UNIT): "shop", ("pman", fx.IMMEDIATE): "shop",
            # in no group: workers, the tier-1 army and its barracks, farms, a necropolis, a tier at a point, moves
            ("hpea", fx.IMMEDIATE): None, ("hfoo", fx.IMMEDIATE): None, ("hbar", fx.POINT): None,
            ("hhou", fx.POINT): None, ("unpl", fx.POINT): None, ("hkee", fx.POINT): None, ("Rhme", fx.POINT): None,
            ("nftb", fx.UNIT): None}
    orders = [[code(c), k] for c, k in want] + [[851986, fx.POINT], [851983, fx.UNIT]]
    groups = X.class_groups({"orders": orders})
    assert groups.shape == (len(orders) + 1,) and groups[0] == -1  # (class 0: no order)
    for i, ((c, k), g) in enumerate(want.items(), start=1):
        assert groups[i] == (X.GROUPS.index(g) if g else -1), (c, k, groups[i])
    assert groups[-1] == groups[-2] == -1
    heroes = X.altar_hero_classes({"orders": orders})
    assert [i for i in range(len(heroes)) if heroes[i]] == [1 + list(want).index(("Hamg", fx.IMMEDIATE))]


def test_a_dead_heros_revival_is_unbiased():
    """A dead hero's own classes (its altar train, a tavern hero's hire: play.BCAgent sends either as its revival) at 0
    while it lies dead (View.dead_heroes), the rest of the step's vector as drawn; the drawn vectors never changed (bug
    finder 17: the hero draw had leaned every revival of the side's first hero)."""
    orders = [[code("Hamg"), fx.IMMEDIATE], [code("Hpal"), fx.IMMEDIATE], [code("Nalc"), fx.UNIT],
              [code("Nalc"), fx.IMMEDIATE], [code("Rhme"), fx.IMMEDIATE], [code("hkee"), fx.IMMEDIATE]]
    vocab = {"orders": orders}
    heroes = X.hero_classes(vocab)
    assert heroes == {code("Hamg"): [1], code("Hpal"): [2], code("Nalc"): [3]}  # (Nalc immediate: no hero class)
    groups = X.class_groups(vocab)
    b = {g: 0.0 for g in X.GROUPS}
    b.update(hero=-1.5, research=0.7, tier=1.1)
    pair = (X.class_bias(groups, b, X.altar_hero_classes(vocab)), X.class_bias(groups, b))
    keep = [p.copy() for p in pair]
    assert X.step_bias(pair, True) is pair[0] and X.step_bias(pair, False, (), heroes) is pair[1]
    got = X.step_bias(pair, False, {code("Hamg"): 77}, heroes)  # (the archmage dead: its revival unbiased)
    assert got.tolist() == pytest.approx([0, 0, -1.5, -1.5, 0, 0.7, 1.1])
    got = X.step_bias(pair, True, [code("Nalc")], heroes)  # (a dead tavern hero: its hire's class, the revival)
    assert got.tolist() == pytest.approx([0, 0, 0, 0, 0, 0.7, 1.1])
    assert X.step_bias(pair, False, [code("hpea")], heroes) is pair[1]  # (no hero class: as drawn)
    assert all(np.array_equal(p, k) for p, k in zip(pair, keep))


def test_class_bias_only_its_groups():
    groups = np.array([-1, 0, 1, -1, 5, 5, 6, 2], np.int8)
    b = {g: float(i + 1) for i, g in enumerate(X.GROUPS)}
    got = X.class_bias(groups, b)
    assert got.dtype == np.float32 and got.tolist() == [0, 1, 2, 0, 6, 6, 7, 3]
    off = np.zeros(8, bool)
    off[4] = True
    assert X.class_bias(groups, b, off).tolist() == [0, 1, 2, 0, 0, 6, 7, 3]
    d = X.draw(1.0, random.Random(0))
    assert list(d) == list(X.GROUPS) and d == X.draw(1.0, random.Random(0)) and len(set(d.values())) == len(X.GROUPS)
    assert X.episode_value(None) is None and set(X.episode_value(d)) == set(X.GROUPS)


def test_spec():
    assert X.spec("") is None and X.spec(None) is None and X.spec("0,1") is None
    assert X.spec("0.5,1") == (0.5, 1.0) and X.spec([0.5, 2]) == (0.5, 2.0)
    for bad in ("0.5", "1.5,1", "0.5,0", "a,b"):
        with pytest.raises(ValueError):
            X.spec(bad)


def test_the_draw_only_in_learner_no_target_training_games():
    cfg = {"explore_bias": [0.5, 1.0]}
    opp = {"kind": "self", "name": "self"}
    base = dict(cfg=cfg, opp=opp, train=True, key="current", trained=True, has_target=False, branch=False)
    assert X.eligible(**base)
    for k, v in (("cfg", {}), ("cfg", {"explore_bias": None}), ("train", False), ("key", "runs/x/past.pt"),
                 ("key", "exploiter"), ("trained", False), ("has_target", True), ("branch", True),
                 ("opp", {"kind": "lexploit", "name": "lx"}), ("opp", {"kind": "ai", "name": "script:ai-insane (real)"})):
        assert not X.eligible(**{**base, k: v}), (k, v)
    for kind in ("ai", "past", "exploiter", "heuristic"):  # (any other training opponent)
        assert X.eligible(**{**base, "opp": {"kind": kind, "name": kind}})


def test_play_one_draws_for_the_learners_side_alone():
    """play_one: the draw after the targets are final (a late start clears them, --late-z sets its own), for `side` only,
    its vector on that side's steps alone; the episode row's key on eligible games."""
    src = (paths.REPO_ROOT / "warcraftsim" / "fullgame" / "selfplay.py").read_text()
    body = src[src.index("def play_one("):src.index("def film_game(")]
    at = body.index("xplore.eligible(cfg, opp, train, keys.get(side), side in trajs, side in zs, grpo is not None)")
    assert at > body.index('if cfg.get("late_z"):') and at > body.index('elif scenario == "base2":')
    assert at < body.index("while True:")
    assert "explore[side] = (" in body and body.count("explore[") == 2  # (set for side, read per step)
    call = ' '.join(body[body.index('sts[s]["explore"] = '):].split(")")[0:3])
    assert 'xplore.step_bias(explore[s], getattr(view, "free_hero", False' in call
    assert 'getattr(view, "dead_heroes", None' in call and "explore_heroes" in body
    assert "explore_heroes = xplore.hero_classes(vocab) if explore else None" in body
    assert 'if s in explore:' in body
    assert '**({"explore_bias": xplore.episode_value(explore_b)} if explore_ok else {})' in body
    assert "random.random() < cfg[\"explore_bias\"][0]" in body  # (no draw at all with the flag off: explore_ok first)
    assert body.index("explore_ok and random.random()") > 0


# ---- acting: after the masks, the behaviour log-probability -------------------------------------------------------

def test_zero_bias_is_bit_identical():
    net, rng = make_net(), np.random.default_rng(0)
    b = batch(rng)
    with torch.no_grad():
        a = act(net, *b, generator=torch.Generator().manual_seed(3))
        z = act(net, *b, generator=torch.Generator().manual_seed(3), order_bias=torch.zeros(4, C))
    for k in ("order", "tgt", "bx", "by", "logp", "value", "entropy"):
        assert torch.equal(a[k], z[k]), k


def test_the_bias_after_the_masks():
    net, rng = make_net(), np.random.default_rng(1)
    ent, typ, cur, mask, glob, n_own, avail = batch(rng)
    avail[:] = True
    avail[:, 5:10] = False
    avail[:, 0] = True
    gen = lambda: torch.Generator().manual_seed(4)  # noqa: E731
    with torch.no_grad():
        plain = act(net, ent, typ, cur, mask, glob, n_own, avail, generator=gen())
        bias = torch.zeros(4, C)
        bias[:, 5:10] = 40.0  # (masked classes: no change at all)
        got = act(net, ent, typ, cur, mask, glob, n_own, avail, generator=gen(), order_bias=bias)
        assert torch.equal(got["order"], plain["order"]) and torch.equal(got["logp"], plain["logp"])
        bias[:, 12] = 40.0  # (an available one: every unit takes it)
        got = act(net, ent, typ, cur, mask, glob, n_own, avail, generator=gen(), order_bias=bias)
        assert bool((got["order"] == 12).all())
        bias = torch.zeros(4, C)
        bias[:, 12], bias[:, 3] = 1.5, -2.0  # (a moderate one: the stored log-probability is the biased distribution's)
        got = act(net, ent, typ, cur, mask, glob, n_own, avail, generator=gen(), order_bias=bias)
        ev = evaluate(net, ent, typ, cur, mask, glob, n_own, got["order"], got["tgt"], got["bx"], got["by"], avail)
    lg = ev["logits"].float()
    want = torch.log_softmax(torch.where(lg > NEG / 2, lg + bias[:, None, :], lg), -1)
    want = want.gather(-1, got["order"].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(got["logp"], want, atol=1e-5)
    unbiased = torch.log_softmax(lg, -1).gather(-1, got["order"].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(ev["logp"], unbiased, atol=1e-5)  # (evaluate: the policy's own, no bias)
    moved = (got["order"] == 12) | (got["order"] == 3)
    assert bool(moved.any()) and not torch.allclose(ev["logp"][moved], got["logp"][moved], atol=1e-3)
    assert bool((avail.gather(1, got["order"]) | (got["order"] == 0)).all())  # (only available orders, as ever)


# ---- the inference paths -----------------------------------------------------------------------------------------

def test_flag_off_and_unbiased_rows_bit_identical():
    """An Inference with the flag and rows without a bias answers exactly as one without the flag; an Inference without
    the flag ignores a bias a row carries (its avail numbers still read as available)."""
    net, rng = make_net(), np.random.default_rng(2)
    sts = steps(rng, 5)
    off = S.Inference(None, torch.device("cpu"), 8, compile_=False, thread=False)
    on = S.Inference(None, torch.device("cpu"), 8, compile_=False, thread=False, explore=True)
    assert same(call(off, net, sts), call(on, net, sts))
    bias = np.zeros(C, np.float32)
    bias[[2, 7, 11, 19]] = [1.2, -0.7, 2.0, 0.4]
    assert same(call(off, net, sts), call(off, net, [{**st, "explore": bias} for st in sts]))


def _to_batch(sts, res, E):
    N = len(sts)
    ent, typ, cur = torch.zeros(N, E, fx.F), torch.zeros(N, E, dtype=torch.long), torch.zeros(N, E, dtype=torch.long)
    mask, acts = torch.zeros(N, E, dtype=torch.bool), torch.zeros(4, N, min(fx.MAX_OWN, E), dtype=torch.long)
    for i, (st, r) in enumerate(zip(sts, res)):
        n, o = st["n"], st["n_own"]
        ent[i, :n], typ[i, :n], cur[i, :n], mask[i, :n] = (torch.from_numpy(st["ent"]), torch.from_numpy(st["type"]),
                                                          torch.from_numpy(st["cur"]), True)
        for k, f in enumerate(("order", "tgt", "bx", "by")):
            acts[k, i, :o] = torch.from_numpy(r[f])
    return (ent, typ, cur, mask, torch.from_numpy(np.stack([st["glob"] for st in sts])),
            torch.tensor([st["n_own"] for st in sts]), *acts, torch.from_numpy(np.stack([st["avail"] for st in sts])))


def test_the_bias_through_an_inference_call():
    """A row with a bias: its log-probabilities the biased distribution's (evaluate's logits plus the bias at the available
    classes), the rows without one in the same call as without the flag."""
    net, rng = make_net(), np.random.default_rng(3)
    bias = np.zeros(C, np.float32)
    bias[[2, 7, 11, 19, 25]] = [1.2, -0.7, 2.5, 0.4, 3.0]
    sts = steps(rng, 6, bias)
    on = S.Inference(None, torch.device("cpu"), 8, compile_=False, thread=False, explore=True)
    off = S.Inference(None, torch.device("cpu"), 8, compile_=False, thread=False)
    got, plain = call(on, net, sts), call(off, net, sts)
    for i in range(1, 6, 2):  # (unbiased rows: the same draws, the same numbers)
        assert all(np.array_equal(got[i][k], plain[i][k]) for k in ("order", "logp"))
    E = max(st["n"] for st in sts)
    with torch.no_grad():
        ev = evaluate(net, *_to_batch(sts, got, E))
    lg = ev["logits"].float()
    for i, st in enumerate(sts):
        o = st["n_own"]
        b = torch.from_numpy(np.where(st["avail"], bias, 0.0) if "explore" in st else np.zeros(C, np.float32))
        want = torch.log_softmax(torch.where(lg[i] > NEG / 2, lg[i] + b, lg[i]), -1)
        want = want.gather(-1, torch.from_numpy(got[i]["order"]).unsqueeze(-1)).squeeze(-1)[:o]
        assert np.abs(want.numpy() - got[i]["logp"]).max() < 1e-4, i
        if "explore" not in st:
            assert np.abs(ev["logp"][i, :o].numpy() - got[i]["logp"]).max() < 1e-4


def gather_like_the_loop(sh, rows: list[int], ns: list[int], E: int, net) -> torch.Tensor:
    """csrc/infer_loop.cpp's Loop::gather: the packed rows from the shared arrays at its offsets (its avail a memcpy)."""
    F, NO = fx.F, net.config["n_orders"]
    Gn = net.config["G"]
    d = net.config["d"] if net.memory else 0
    W = E * (F + 3) + Gn + 1 + NO + d
    a_glob = E * F
    a_typ = a_glob + Gn
    a_cur, a_mask = a_typ + E, a_typ + 2 * E
    a_own = a_mask + E
    a_avail = a_own + 1
    x = np.zeros((len(rows), W), np.float32)
    for i, (row, n0) in enumerate(zip(rows, ns)):
        n = max(1, min(n0, E))
        x[i, :n * F] = sh.ent[row, :n].reshape(-1)
        x[i, a_glob:a_glob + Gn] = sh.glob[row]
        x[i, a_typ:a_typ + n] = sh.typ[row, :n]
        x[i, a_cur:a_cur + n] = sh.cur[row, :n]
        x[i, a_mask:a_mask + n] = 1.0
        x[i, a_own] = min(sh.n_own[row], fx.MAX_OWN)
        x[i, a_avail:a_avail + NO] = sh.avail[row]
    return torch.from_numpy(x)


def test_shared_rows_and_the_loops_layout(tmp_path):
    """SharedRows.write encodes a step's bias into its row's avail numbers (class 0's flags kept, unavailable classes 0);
    the Python server's shared path and the C++ loop's layout (emulated) give the answers the direct path gives."""
    net, rng = make_net(), np.random.default_rng(4)
    bias = np.zeros(C, np.float32)
    bias[[0, 2, 7, 11, 19, 25]] = [9.0, 1.2, -0.7, 2.5, 0.4, 99.0]  # (class 0 never; 99: cut at LIMIT)
    sts = steps(rng, 4, bias)
    sts[0]["shared_noise"] = True
    sh = S.SharedRows(str(tmp_path / "rows"), 4, G, C, 0, create=True)
    for r, st in enumerate(sts):
        sh.write(r, st)
    row = sh.avail[0]
    assert row[0] == 2.0  # (the shared-noise flag)
    for c in range(1, C):
        if not sts[0]["avail"][c]:
            assert row[c] == 0.0
        elif bias[c] != 0:
            assert abs(row[c] - (X.AT + min(bias[c], X.LIMIT))) < 1e-5
        else:
            assert row[c] == 1.0
    assert np.array_equal(sh.avail[1], sts[1]["avail"].astype(np.float32))  # (an unbiased row: as before)
    dec = X.decode(torch.from_numpy(sh.avail[:1].copy()))[0].numpy()
    assert np.abs(dec - np.where(sts[0]["avail"], np.minimum(bias, X.LIMIT), 0.0) * (np.arange(C) > 0)).max() < 1e-4
    direct = S.Inference(None, torch.device("cpu"), 8, compile_=False, thread=False, explore=True)
    shared = S.Inference(None, torch.device("cpu"), 8, compile_=False, thread=False, explore=True, shared=sh)
    want = call(direct, net, sts)
    got = call(shared, net, [{"n": st["n"], "n_own": st["n_own"], "row": r} for r, st in enumerate(sts)])
    assert same(got, want)
    E = max(st["n"] for st in sts)
    x = gather_like_the_loop(sh, [0, 1, 2, 3], [st["n"] for st in sts], E, net)
    torch.manual_seed(5)
    with torch.no_grad():
        out = S.packed_call(net, x, G, C, 0, False, None, False, False, explore=True)
    O = min(fx.MAX_OWN, E)
    for i, st in enumerate(sts):
        o = st["n_own"]
        assert np.array_equal(out[i, :o].numpy().astype(np.int64), want[i]["order"])
        assert np.abs(out[i, 4 * O:4 * O + o].numpy() - want[i]["logp"]).max() < 1e-6


def test_the_wire_carries_the_bias():
    rng = np.random.default_rng(5)
    bias = np.zeros(C, np.float32)
    bias[[2, 7, 11, 19]] = [1.2, -0.7, 2.5, 0.4]
    a, b, c = steps(rng, 3, bias, every=1)
    b["avail"] = None  # (no mask: every nonzero class goes)
    c.pop("explore")
    out = wire.unpack_request(wire.pack_request([("current", a), ("current", b), ("past", c)]))
    assert np.array_equal(out[0][1]["explore"], np.where(a["avail"], bias, 0.0).astype(np.float32))
    assert np.array_equal(out[1][1]["explore"], bias) and "explore" not in out[2][1]
    for (_, got), want in zip(out, (a, b, c)):
        assert np.array_equal(got["glob"], want["glob"]) and got["n_own"] == want["n_own"]
    # (the gateway writes it into the rows as a local game's: the same row numbers)
    enc = np.asarray(a["avail"], np.float32)
    X.encode(enc, out[0][1]["explore"])
    enc2 = np.asarray(a["avail"], np.float32)
    X.encode(enc2, bias)
    assert np.array_equal(enc, enc2)


# ---- learning ----------------------------------------------------------------------------------------------------

def _traj_steps(cfg: dict, rng, biased: bool) -> list[dict]:
    import queue
    q = queue.Queue()
    tr = S.Trajectory({"chunk": 64, "gamma": 0.99, "lam": 0.95, **cfg}, q, {})
    for st in steps(rng, 3, np.ones(C, np.float32) if biased else None, every=1):
        o = st["n_own"]
        tr.add(st, {"order": np.zeros(o, np.int64), "tgt": np.zeros(o, np.int64), "bx": np.zeros(o, np.int64),
                    "by": np.zeros(o, np.int64), "logp": np.zeros(o, np.float32), "value": 0.0, "version": 1})
    return tr.steps


def test_steps_marked_only_with_the_flag():
    rng = np.random.default_rng(6)
    assert all("xb" not in s for s in _traj_steps({}, rng, True))  # (the flag off: steps as before)
    on = {"explore_bias": [0.5, 1.0]}
    assert [s["xb"] for s in _traj_steps(on, rng, True)] == [1.0] * 3
    assert [s["xb"] for s in _traj_steps(on, rng, False)] == [0.0] * 3
    assert all(s["avail"].dtype == bool for s in _traj_steps(on, rng, True))  # (the mask kept, not the encoding)


def test_update_statistics_of_the_biased_units():
    ratio = torch.tensor([[1.0, 1.5, 0.5, 1.1], [0.7, 1.0, 1.3, 1.0]])
    own = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    xb = torch.tensor([1.0, 0.0])
    got = {k: float(v) for k, v in S.explore_counts(ratio, own, xb, 0.2).items()}
    assert got == {"explore/units_n": 3.0, "explore/clip_n": 2.0, "explore/low_n": 1.0, "explore/own_n": 7.0}
    stats = S.explore_stats({"loss/policy": 0.1, **got})
    assert stats == {"loss/policy": 0.1, "explore/unit_share": 3 / 7, "explore/clipfrac": 2 / 3, "explore/clip_low": 1 / 3}
    none = S.explore_stats({**got, "explore/units_n": 0.0})
    assert "explore/clipfrac" not in none and none["explore/unit_share"] == 0.0
    assert S.explore_stats({"loss/policy": 0.1}) == {"loss/policy": 0.1}


def _settings():
    return types.SimpleNamespace(bf16=0, clip=0.2, vf_coef=0.5, ent_coef=0.0, ref_kl=0.0, ref_kl_mode="forward-all",
                                 upgo=0.0, unit_credit=0.0, opd_coef=0.0, teach_coef=0.0, label_norm="units", opsd_coef=0.0,
                                 bc_coef=0.0, max_grad_norm=1.0, minibatch=16, seq_len=4, pad_groups=1, ref2_kl=0.0,
                                 epochs=1)


def _seqs(rng, xb: bool) -> list[list[dict]]:
    out = []
    for q in range(4):
        seq = []
        for t, st in enumerate(steps(rng, 4)):
            o = st["n_own"]
            seq.append({**{k: v for k, v in st.items() if k != "h"}, "ent": st["ent"].astype(np.float16),
                        "logp": (rng.normal(size=o) * 0.5 - 2).astype(np.float32),
                        "order": rng.integers(0, C, o).astype(np.int16), "tgt": np.zeros(o, np.int16),
                        "bx": np.zeros(o, np.int16), "by": np.zeros(o, np.int16), "adv": float(rng.normal()),
                        "ret": float(rng.normal()), "h": np.zeros(32, np.float32) if t == 0 else None,
                        **({"xb": float(q % 2)} if xb else {})})
        out.append(seq)
    return out


def test_the_update_logs_the_biased_units_outside_the_clip():
    """GraphedUpdate's loss (the CUDA-graph update's, here eager on the CPU) and the eager ppo_update: explore/ shares of
    the minibatches' biased units, as counted by hand; without the marker none (and the minibatch's keys as before)."""
    rng = np.random.default_rng(7)
    net = make_net(memory=True)
    args = _settings()
    seqs = _seqs(rng, True)
    mb = S.collate_seq(seqs, torch.device("cpu"), width=32, B=4, T=4)
    assert "xb" in mb and mb["xb"].tolist() == [0.0] * 4 + [1.0] * 4 + [0.0] * 4 + [1.0] * 4
    up = S.GraphedUpdate(net, None, torch.optim.Adam(net.parameters(), lr=1e-3), args, torch.device("cpu"))
    s, _ = up._static(mb, None)
    with torch.no_grad():
        _, out = up._loss(s, None)
        ev = evaluate(net, mb["ent"], mb["type"], mb["cur"], mb["mask"], mb["glob"], mb["n_own"], mb["order"], mb["tgt"],
                      mb["bx"], mb["by"], mb["avail"], seq=(4, 4, s["h0"], None))
    own = mb["own"].float()
    ratio = ((ev["logp"] - mb["logp"]) * own).exp()
    u = own * mb["xb"][:, None]
    outside = (((ratio - 1).abs() > args.clip).float() * u).sum()
    assert abs(float(out["explore/units_n"]) - float(u.sum())) < 1e-6 and float(u.sum()) > 0
    assert abs(float(out["explore/clip_n"]) - float(outside)) < 1e-4
    plain = S.collate_seq(_seqs(np.random.default_rng(7), False), torch.device("cpu"), width=32, B=4, T=4)
    assert "xb" not in plain
    s2, _ = up._static(plain, None)
    with torch.no_grad():
        _, out2 = up._loss(s2, None)
    assert not any(k.startswith("explore/") for k in out2)
    chunks = [q for q in _seqs(np.random.default_rng(8), True)]
    flat = [st for q in chunks for st in q]
    stats = S.ppo_update(net, None, torch.optim.Adam(net.parameters(), lr=1e-4), flat, args, False, torch.device("cpu"),
                         chunks)
    assert 0.0 <= stats["explore/clipfrac"] <= 1.0 and 0.0 <= stats["explore/clip_low"] <= stats["explore/clipfrac"]
    assert 0.0 < stats["explore/unit_share"] < 1.0 and not any(k.endswith("_n") for k in stats)
