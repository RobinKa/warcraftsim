"""Policy specs (fullgame/policyspec.py) and the hero rule, on the CPU: the spec's parsing, the router's network by the side's
race, the hero rule's mask in View.step (only the table's hero before the side's first, every hero after; the other side
and a view without the rule as before), the fixed bias on the spec's own side, the ratings' and the burst's names,
--hero-picks on the training games' agent sides alone, and nothing changed without a spec or the flag."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from warcraftsim import paths  # noqa: E402
from warcraftsim.dashboard import ratings  # noqa: E402
from warcraftsim.fullgame import explore as X  # noqa: E402
from warcraftsim.fullgame import evalworker, featnative, play, policyspec, selfplay  # noqa: E402
from warcraftsim.fullgame import features as fx  # noqa: E402

ROOT = paths.REPO_ROOT
SRC = (ROOT / "warcraftsim" / "fullgame" / "selfplay.py").read_text()


def code(s: str) -> int:
    return int.from_bytes(s.encode(), "big")


def _script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# a vocabulary with every kind of hero order: altar trains (immediate), a tavern hire (unit), an altar hero's unit form
VOCAB = {"types": [code(c) for c in ("htow", "halt", "hpea", "Hamg", "Hpal", "ntav", "ogre", "oalt", "opeo")],
         "current_orders": [], "upgrades": [],
         "orders": [[code("Hamg"), fx.IMMEDIATE], [code("Hpal"), fx.IMMEDIATE], [code("Hmkg"), fx.IMMEDIATE],
                    [code("hfoo"), fx.IMMEDIATE], [code("Nalc"), fx.UNIT], [code("Hamg"), fx.UNIT],
                    [fx.HARVEST, fx.UNIT], [code("Ofar"), fx.IMMEDIATE], [code("Obla"), fx.IMMEDIATE],
                    [code("hkee"), fx.IMMEDIATE], [code("Rhme"), fx.IMMEDIATE]]}
HAMG, HPAL, HMKG, HFOO, NALC, HAMG_U, HARV, OFAR, OBLA, HKEE, RHME = range(1, 12)


def _write(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return path


def _ckpts(tmp_path: Path) -> dict:
    out = {}
    for r in policyspec.RACES:
        p = tmp_path / "ck" / f"{r}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        out[r] = str(p)
    return out


# ---- the hero rule's table ----------------------------------------------------------------------------------------

def test_hero_picks_preset_and_forms(tmp_path):
    t = policyspec.hero_picks("best-2026-12-01")
    assert t["orc"] == {r: "Ofar" for r in policyspec.RACES} and t["human"] == {r: "Hamg" for r in policyspec.RACES}
    assert t["nightelf"] == {"human": "Edem", "orc": "Edem", "nightelf": "Emoo", "undead": "Emoo"}
    assert t["undead"] == {"human": "Udre", "orc": "Udea", "nightelf": "Udea", "undead": "Udre"}
    assert policyspec.pick(t, "undead", "orc") == "Udea" and policyspec.pick(t, "nightelf", "undead") == "Emoo"
    assert policyspec.hero_picks("") is None and policyspec.hero_picks(None) is None
    j = policyspec.hero_picks('{"orc": "Ofar", "undead": {"human": "Udre"}}')
    assert j == {"orc": {r: "Ofar" for r in policyspec.RACES}, "undead": {"human": "Udre"}}
    assert policyspec.pick(j, "undead", "orc") is None and policyspec.pick(j, "human", "orc") is None  # (no rule)
    f = _write(tmp_path / "picks.json", {"human": "Nalc"})  # (a tavern hero: any race's)
    assert policyspec.hero_picks(str(f)) == {"human": {r: "Nalc" for r in policyspec.RACES}}
    assert policyspec.hero_picks(t) == t  # (a table as it is)
    for bad in ('{"elves": "Emoo"}', '{"orc": {"martians": "Ofar"}}', '{"orc": "Hamg"}', '{"orc": "hfoo"}',
                '{"human": "Rhme"}', "no-such-preset", "[1]"):
        with pytest.raises(ValueError):
            policyspec.hero_picks(bad)


def test_hero_mask_keeps_only_the_picks_classes():
    m = policyspec.hero_mask(VOCAB, "Hamg")
    assert m.dtype == bool and m.shape == (len(VOCAB["orders"]) + 1,)
    assert [i for i in range(len(m)) if not m[i]] == [HPAL, HMKG, NALC, OFAR, OBLA]  # (altar and tavern alike)
    assert m[HAMG] and m[HAMG_U] and m[0] and m[HFOO] and m[HARV] and m[HKEE] and m[RHME]
    t = policyspec.hero_mask(VOCAB, "Nalc")
    assert [i for i in range(len(t)) if not t[i]] == [HAMG, HPAL, HMKG, HAMG_U, OFAR, OBLA]
    assert policyspec.hero_mask(VOCAB, "Emoo") is None and policyspec.hero_mask(VOCAB, None) is None  # (no class)
    assert policyspec.pick_problems(policyspec.hero_picks("best-2026-12-01"), VOCAB) == [
        f"hero {c}: no order class in the vocabulary" for c in ("Edem", "Emoo", "Udea", "Udre")]


# ---- the spec file ------------------------------------------------------------------------------------------------

def test_load_a_base_spec_and_a_router(tmp_path):
    ck = _ckpts(tmp_path)
    s = policyspec.load(_write(tmp_path / "specs" / "269-hero.json",
                               {"base": ck["human"], "hero_picks": "best-2026-12-01", "bias": {"tier": 0.5, "shop": 0},
                                "note": "269's EMA with the hero rule"}))
    assert s["name"] == "269-hero" and s["base"] == ck["human"] and s["router"] is None
    assert s["hero_picks"] == policyspec.hero_picks("best-2026-12-01") and s["bias"] == {"tier": 0.5}
    assert all(policyspec.network(s, r) == ck["human"] for r in policyspec.RACES) and policyspec.networks(s) == [ck["human"]]
    r = policyspec.load(_write(tmp_path / "specs" / "router.json", {"router": ck}))
    assert r["base"] is None and r["hero_picks"] is None and r["bias"] is None
    assert [policyspec.network(r, x) for x in policyspec.RACES] == [ck[x] for x in policyspec.RACES]
    same = policyspec.load(_write(tmp_path / "specs" / "two.json", {"router": {**ck, "orc": ck["human"]}}))
    assert policyspec.networks(same) == [ck["human"], ck["undead"], ck["nightelf"]]
    rel = policyspec.load(_write(tmp_path / "specs" / "rel.json", {"base": "ck/human.pt"}), root=tmp_path)
    assert rel["base"] == str(tmp_path / "ck/human.pt")  # (relative paths: the repository's, or `root`)
    assert policyspec.problems(r, VOCAB) == [] and policyspec.problems(s, None) == []
    gone = policyspec.load(_write(tmp_path / "specs" / "gone.json", {"base": str(tmp_path / "nope.pt"),
                                                                     "hero_picks": {"nightelf": "Emoo"}}))
    assert policyspec.problems(gone, VOCAB) == [f"gone: checkpoint {tmp_path / 'nope.pt'} missing",
                                                "gone: hero Emoo: no order class in the vocabulary"]


@pytest.mark.parametrize("obj", [{}, {"base": "a.pt", "router": {}}, {"router": {"human": "a.pt"}}, {"base": ""},
                                 {"base": "a.pt", "extra": 1}, {"base": "a.pt", "bias": {"armies": 1.0}},
                                 {"base": "a.pt", "bias": {"tier": 99.0}}, {"base": "a.pt", "hero_picks": {"orc": "Hamg"}},
                                 [1, 2]])
def test_a_spec_that_does_not_fit(tmp_path, obj):
    with pytest.raises(ValueError):
        policyspec.load(_write(tmp_path / "bad.json", obj))


def test_a_specs_name_is_a_ratings_name(tmp_path):
    with pytest.raises(ValueError):
        policyspec.load(_write(tmp_path / "a spec.json", {"base": "a.pt"}))
    assert policyspec.is_spec("runs/fullgame/specs/x.json") and not policyspec.is_spec("runs/x/ema-1.pt")
    assert not policyspec.is_spec("current") and not policyspec.is_spec(None)


def test_side_specs_by_key(tmp_path):
    ck = _ckpts(tmp_path)
    p = str(_write(tmp_path / "specs" / "r.json", {"router": ck}))
    q = str(_write(tmp_path / "specs" / "cur.json", {"base": ck["orc"]}))
    keys = {0: "current", 1: p}
    assert set(policyspec.side_specs({}, keys, False)) == {1}
    got = policyspec.side_specs({"current_spec": q}, keys, False)
    assert got[0]["name"] == "cur" and got[1]["name"] == "r"
    assert set(policyspec.side_specs({"current_spec": q}, keys, True)) == {1}  # (a training game's current: the learner)
    assert policyspec.side_specs({}, {0: "current", 1: str(ck["orc"])}, False) == {}


def test_teacher_weights_follow_the_rule():
    w = {"Ofar": 4.0}
    assert policyspec.teacher_weights(w, None, "orc") is w and policyspec.teacher_weights(w, "Nalc", "human") is w
    assert policyspec.teacher_weights(w, "Ofar", "orc") == {"Obla": 0.0, "Ofar": 1.0, "Otch": 0.0}
    assert policyspec.teacher_weights({}, "Hblm", "human") == {}  # (not a teacher's first hero: its draw as it was)


# ---- the hero rule in View.step -----------------------------------------------------------------------------------

def _unit(i: int, owner: int, flags: int = 0, typ: str = "hfoo") -> np.ndarray:
    r = np.zeros(fx.ROW_COLS, np.int64)
    r[fx.C_ID], r[fx.C_TYPE], r[fx.C_OWNER], r[fx.C_X], r[fx.C_Y] = i, code(typ), owner, -2000 + 3000 * owner + 10 * i, 0
    r[fx.C_HP] = r[fx.C_MAXHP] = 400
    r[fx.C_FLAGS], r[fx.C_VIS] = flags, 3
    return r


def _base(hero: str | None = None, flags: int = fx.HERO) -> np.ndarray:
    rows = [_unit(1, 0, fx.STRUCTURE, "htow"), _unit(2, 0, fx.STRUCTURE, "halt"), _unit(3, 0, fx.WORKER, "hpea"),
            _unit(11, 1, fx.STRUCTURE, "ogre"), _unit(12, 1, fx.STRUCTURE, "oalt"), _unit(13, 1, fx.WORKER, "opeo")]
    if hero:
        rows.append(_unit(5, 0, flags, hero))
    return np.stack(rows)


def _costs() -> np.ndarray:
    c = np.zeros((len(VOCAB["orders"]) + 1, 3), np.int64)
    c[[HAMG, HPAL, HMKG, HAMG_U, OFAR, OBLA]] = (425, 100, 5)
    c[HFOO], c[NALC], c[HKEE], c[RHME] = (135, 0, 2), (425, 135, 5), (320, 210, 0), (100, 50, 0)
    return c


ME = np.asarray([0, 0, 2000, 800, 5, 30, 0])
NO_EVENTS = np.zeros((0, 5), np.int64)


@pytest.fixture(params=["native", "python"])
def view_path(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(featnative, "lib", lambda: None)
    elif featnative.lib() is None:
        pytest.skip("no featnative library")
    return request.param


def test_the_hero_rule_until_the_first_hero(view_path):
    enc = fx.Encoder(VOCAB, _costs())
    plain, ruled, other = enc.view(0, 1.0, [0, 1]), enc.view(0, 1.0, [0, 1]), enc.view(1, -1.0, [0, 1])
    ruled.hero_pick = policyspec.hero_mask(VOCAB, "Hamg")
    a = plain.step(_base(), ME, NO_EVENTS, 0)["avail"]
    b = ruled.step(_base(), ME, NO_EVENTS, 0)["avail"]
    o = other.step(_base(), ME, NO_EVENTS, 0)["avail"]
    assert a.all() and o.all()  # (no rule: every hero, as before; the other side's view untouched)
    assert [i for i in range(len(b)) if not b[i]] == [HPAL, HMKG, NALC, OFAR, OBLA]
    assert ruled.free_hero and plain.free_hero
    # once the side has its first hero: every hero again (a living one, a dead one, one in training, a hire on its way)
    for rows, setup in ((_base("Hpal"), None), (_base("Hmkg", fx.HERO | fx.DEAD), None),
                        (_base(), lambda v: v.making.__setitem__(2, (2, code("Hamg")))),
                        (_base(), lambda v: setattr(v, "hiring_heroes", frozenset({code("Nalc")})))):
        v = enc.view(0, 1.0, [0, 1])
        v.hero_pick = policyspec.hero_mask(VOCAB, "Hamg")
        if setup is not None:
            v.step(_base(), ME, NO_EVENTS, 0)
            setup(v)
        got = v.step(rows, ME, NO_EVENTS, 1)["avail"]
        q = enc.view(0, 1.0, [0, 1])
        if setup is not None:
            q.step(_base(), ME, NO_EVENTS, 0)
            setup(q)
        want = q.step(rows, ME, NO_EVENTS, 1)["avail"]
        assert np.array_equal(got, want) and not v.free_hero


def test_the_hero_rule_without_the_cost_mask(view_path):
    """An encoder without costs (no availability mask): before the first hero the rule's mask is the step's."""
    enc = fx.Encoder(VOCAB)
    v = enc.view(0, 1.0, [0, 1])
    assert v.step(_base(), ME, NO_EVENTS, 0)["avail"] is None
    v.hero_pick = policyspec.hero_mask(VOCAB, "Hamg")
    got = v.step(_base(), ME, NO_EVENTS, 1)["avail"]
    assert np.array_equal(got, v.hero_pick) and got is not v.hero_pick
    assert v.step(_base("Hamg"), ME, NO_EVENTS, 2)["avail"] is None


# ---- play_one: which network, the rule and the bias on which side ------------------------------------------------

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


def _play(monkeypatch, opp: dict, races=("human", "orc"), side: int = 0, train: bool = False, extra: dict | None = None,
          kinds=("agent", "agent"), vocab: dict | None = None):
    _Bot.made = []
    monkeypatch.setattr(play, "BCAgent", _Bot)
    asked: list = []
    infer = NS(request=lambda items: asked.extend(items) or [None] * len(items))
    cfg = {"map": "echofast2", "values": {}, "shaping_scale": 2000.0, "shaping": 0.5, "gamma": 0.99, "lam": 0.95,
           "chunk": 64, "max_steps": 10, "step_seconds": 0.5, "tie_break": 0.1, "tie_value": -0.5, "float_penalty": 0.5,
           "run_dir": ".", **(extra or {})}
    out: list = []
    ep = selfplay.play_one(_Game(kinds), _obs(False), cfg, vocab or VOCAB, list(races), side, opp, infer,
                           NS(put=out.append), 0, train=train)
    return ep, _Bot.made, asked


def _vs(path: str) -> dict:
    return {"name": f"eval-vs:{path}", "kind": "past", "path": path, "eval_tag": "vs " + "/".join(Path(path).parts[-3::2])}


def test_a_router_plays_its_races_network_on_its_side_alone(monkeypatch, tmp_path):
    ck = _ckpts(tmp_path)
    p = str(_write(tmp_path / "runs" / "fullgame" / "specs" / "router-hero.json",
                   {"router": ck, "hero_picks": {"orc": "Ofar", "human": "Hamg"}}))
    for races, net in ((("human", "orc"), ck["orc"]), (("orc", "undead"), ck["undead"]), (("undead", "human"), ck["human"])):
        ep, bots, asked = _play(monkeypatch, _vs(p), races)  # (head to head: the current policy at 0, the spec at 1)
        assert [k for k, _ in asked] == ["current", net]
        assert ep["spec"] == {"1": {"name": "router-hero", "net": policyspec.rel(net)}}
        assert ep["eval_key"] == "vs fullgame/router-hero.json"
        assert getattr(bots[0].view, "hero_pick", None) is None  # (the other side: no rule)
        if races[1] in ("orc", "human"):
            hero = {"orc": "Ofar", "human": "Hamg"}[races[1]]
            assert np.array_equal(bots[1].view.hero_pick, policyspec.hero_mask(VOCAB, hero))
            assert ep["hero_pick"] == {"1": hero}
        else:
            assert getattr(bots[1].view, "hero_pick", None) is None and "hero_pick" not in ep  # (no rule for undead)
    # an evaluation policy's own games against the AI: its side is `side`
    ep, bots, asked = _play(monkeypatch, {"name": "script:ai-insane (real)", "kind": "ai", "eval_key": p},
                            ("orc", "human"), kinds=("agent", "ai"))
    assert [k for k, _ in asked] == [ck["orc"]] and len(bots) == 1
    assert ep["eval_key"] == p and ep["hero_pick"] == {"0": "Ofar"}


def test_the_bias_on_the_specs_side_alone(monkeypatch, tmp_path):
    ck = _ckpts(tmp_path)
    p = str(_write(tmp_path / "specs" / "biased.json", {"base": ck["human"], "bias": {"tier": 2.0, "research": -1.0}}))
    ep, bots, asked = _play(monkeypatch, _vs(p), ("human", "human"))
    sts = dict(asked)
    assert "explore" not in sts["current"]  # (the current policy's side: no bias)
    b = sts[ck["human"]]["explore"]  # (before the first hero: free_hero; the altar heroes' trains left at 0)
    assert b[HKEE] == pytest.approx(2.0) and b[RHME] == pytest.approx(-1.0) and b[HFOO] == 0 and b[HAMG] == 0
    pair = policyspec.bias_pair(VOCAB, {"tier": 2.0, "research": -1.0})
    assert np.array_equal(b, pair[0]) and np.array_equal(X.step_bias(pair, False), pair[1])
    assert "explore_bias" not in ep and "hero_pick" not in ep  # (an evaluation game: no --explore-bias row)


def test_a_current_spec_plays_the_current_sides_of_evaluation_games(monkeypatch, tmp_path):
    ck = _ckpts(tmp_path)
    q = str(_write(tmp_path / "specs" / "cur.json", {"router": ck}))
    ep, _, asked = _play(monkeypatch, {"name": "script:ai-insane (real)", "kind": "ai"}, ("undead", "orc"),
                         extra={"current_spec": q}, kinds=("agent", "ai"))
    assert [k for k, _ in asked] == [ck["undead"]] and ep["eval_key"] == "current"
    assert ep["spec"] == {"0": {"name": "cur", "net": policyspec.rel(ck["undead"])}}


def test_hero_picks_on_the_training_games_agent_sides(monkeypatch):
    table = policyspec.hero_picks("best-2026-12-01")
    # self-play: both sides the learner's, each its race's rule
    ep, bots, asked = _play(monkeypatch, {"name": "self", "kind": "past", "path": "/c/p.pt"}, ("human", "orc"),
                            train=True, extra={"hero_picks": table})
    assert [k for k, _ in asked] == ["current", "/c/p.pt"]  # (the networks as before)
    assert np.array_equal(bots[0].view.hero_pick, policyspec.hero_mask(VOCAB, "Hamg"))
    assert np.array_equal(bots[1].view.hero_pick, policyspec.hero_mask(VOCAB, "Ofar"))
    assert ep["hero_pick"] == {"0": "Hamg", "1": "Ofar"} and "spec" not in ep
    # the built-in AI's side: no view, no rule
    ep, bots, _ = _play(monkeypatch, {"name": "script:ai-insane", "kind": "ai"}, ("orc", "human"), train=True,
                        extra={"hero_picks": table}, kinds=("agent", "ai"))
    assert len(bots) == 1 and ep["hero_pick"] == {"0": "Ofar"}
    # an evaluation game of the run: its current policy plays with the rule too (policyspec.side_rule: trained with
    # the rule, the masked heroes' logits never learned)
    ep, bots, _ = _play(monkeypatch, {"name": "script:ai-insane (real)", "kind": "ai"}, ("orc", "human"), train=False,
                        extra={"hero_picks": table}, kinds=("agent", "ai"))
    assert np.array_equal(bots[0].view.hero_pick, policyspec.hero_mask(VOCAB, "Ofar")) and ep["hero_pick"] == {"0": "Ofar"}


def test_nothing_changes_without_a_spec_or_the_flag(monkeypatch):
    for train in (False, True):
        ep, bots, asked = _play(monkeypatch, {"name": "past", "kind": "past", "path": "/c/p.pt"}, train=train)
        assert [k for k, _ in asked] == ["current", "/c/p.pt"]
        assert all(getattr(b.view, "hero_pick", None) is None for b in bots)
        assert all("explore" not in st for _, st in asked)
        assert "spec" not in ep and "hero_pick" not in ep


def test_play_one_resolves_specs_before_the_targets_and_the_bias_after_the_draw():
    body = SRC[SRC.index("def play_one("):SRC.index("def film_game(")]
    at = body.index("specs = policyspec.side_specs(cfg, keys, train)")
    assert body.index("keys[s] = policy_key(cfg, opp, s, side)") < at < body.index("zs: dict[int, dict] = {}")
    assert body.index("explore[side] = (") < body.index("explore.update(") < body.index("explore_heroes = ")
    assert "table = policyspec.side_rule(cfg, specs, keys, s, train)" in body
    assert "hero_weights=policyspec.teacher_weights(" in body


# ---- the evaluation worker, burst_prep, the ratings, ops ----------------------------------------------------------

def test_the_worker_checks_specs_and_decodes_a_bias(tmp_path, capsys):
    ck = _ckpts(tmp_path)
    vocab = _write(tmp_path / "vocab.json", VOCAB)
    plain = str(_write(tmp_path / "specs" / "plain-hero.json", {"base": ck["human"], "hero_picks": {"human": "Hamg"}}))
    biased = str(_write(tmp_path / "specs" / "tier.json", {"base": ck["human"], "bias": {"tier": 1.0}}))
    cfg = {"vocab": str(vocab), "eval_checkpoints": [ck["orc"], plain], "current_spec": ""}
    assert evalworker.spec_check(cfg, {}) is False
    assert evalworker.spec_check({**cfg, "eval_checkpoints": [], "current_spec": biased}, {}) is True
    assert evalworker.spec_check({"vocab": str(vocab), "eval_checkpoints": [ck["orc"]]}, {}) is False
    bad = str(_write(tmp_path / "specs" / "ne.json", {"base": ck["human"], "hero_picks": {"nightelf": "Emoo"}}))
    with pytest.raises(SystemExit, match="Emoo"):
        evalworker.spec_check({**cfg, "eval_checkpoints": [bad]}, {})
    src = (ROOT / "warcraftsim" / "fullgame" / "evalworker.py").read_text()
    assert '**({"explore": True} if cfg.get("spec_bias") else {})' in src  # (the calls as before without a biased spec)
    assert 'cfg["spec_bias"] = spec_check(cfg, keys)' in src


def test_run_config_carries_a_current_spec(tmp_path):
    run = tmp_path / "burst-x"
    run.mkdir()
    c = {"map": "echo100", "eval_ai": "insane", "races": "all", "eval_checkpoints": "[PosixPath('runs/fullgame/specs/a.json')]"}
    (run / "run.json").write_text(json.dumps({"config": c}))
    cfg, keys = evalworker.run_config(run, "h", 4, "0+0")
    assert cfg["current_spec"] == "" and keys == {str(ROOT / "runs/fullgame/specs/a.json"): "runs/fullgame/specs/a.json"}
    (run / "run.json").write_text(json.dumps({"config": {**c, "current_spec": "runs/fullgame/specs/cur.json"}}))
    cfg, _ = evalworker.run_config(run, "h", 4, "0+0")
    assert cfg["current_spec"] == str(ROOT / "runs/fullgame/specs/cur.json")


def test_burst_prep_with_specs(tmp_path, monkeypatch):
    bp = _script("burst_prep")
    ck = _ckpts(tmp_path)
    runs = tmp_path / "runs"
    src = runs / "fgself-1"
    src.mkdir(parents=True)
    (src / "vocab.json").write_text(json.dumps(VOCAB))
    (src / "run.json").write_text(json.dumps({"config": {"map": "echo100", "current_spec": "stale.json"}}))
    monkeypatch.chdir(tmp_path)
    hero = _write(tmp_path / "runs" / "fullgame" / "specs" / "hero.json", {"base": ck["human"], "hero_picks": {"human": "Hamg"}})
    router = _write(tmp_path / "runs" / "fullgame" / "specs" / "router.json", {"router": ck})
    assert bp.main(["burst-a", "fgself-1", ck["orc"], "runs/fullgame/specs/hero.json", "runs/fullgame/specs/router.json",
                    "--runs", str(runs)]) == 0
    c = json.loads((runs / "burst-a" / "run.json").read_text())["config"]
    assert "current_spec" not in c and "hero.json" in c["eval_checkpoints"] and "router.json" in c["eval_checkpoints"]
    assert json.loads((runs / "burst-a" / "burst.json").read_text())["evals"][1] == "runs/fullgame/specs/router.json"
    # a spec as the current policy: its first network starts the worker, run.json names the spec
    assert bp.main(["burst-b", "fgself-1", "runs/fullgame/specs/router.json", ck["orc"], "--runs", str(runs)]) == 0
    c = json.loads((runs / "burst-b" / "run.json").read_text())["config"]
    assert c["current_spec"] == "runs/fullgame/specs/router.json"
    assert [p.name for p in (runs / "burst-b" / "checkpoints").iterdir()] == ["0000000000000001.pt"]
    assert json.loads((runs / "burst-b" / "burst.json").read_text())["current"] == "runs/fullgame/specs/router.json"
    # a spec that does not fit stops it before anything is made
    _write(tmp_path / "runs" / "fullgame" / "specs" / "ne.json", {"base": ck["human"], "hero_picks": {"nightelf": "Emoo"}})
    assert bp.main(["burst-c", "fgself-1", ck["orc"], "runs/fullgame/specs/ne.json", "--runs", str(runs)]) == 1
    assert not (runs / "burst-c").exists()
    assert hero.exists() and router.exists()


def test_burst_prep_gives_the_current_its_own_runs_hero_rule(tmp_path, monkeypatch, capsys):
    """A burst's current from another run than the source plays its own run's hero rule (the worker gives the copied
    config's rule to the current's sides): not the source's rule it was never trained with, nor none for one that was."""
    bp = _script("burst_prep")
    ck = _ckpts(tmp_path)
    runs = tmp_path / "runs"
    monkeypatch.chdir(tmp_path)
    for name, rule in (("fgself-29", "best-2026-12-02"), ("fgself-26", None), ("fgself-28", '{"orc": "Ofar"}')):
        d = runs / name
        (d / "averaged").mkdir(parents=True)
        (d / "vocab.json").write_text(json.dumps(VOCAB))
        (d / "run.json").write_text(json.dumps({"config": {"map": "echo100", **({"hero_picks": rule} if rule else {})}}))
        (d / "averaged" / "ema-0000000000000005.pt").write_bytes(b"x")  # (copied, never read)

    def made(burst: str) -> dict:
        return json.loads((runs / burst / "run.json").read_text())["config"]
    ema = "runs/{}/averaged/ema-0000000000000005.pt".format
    # the source's own checkpoint: its rule, as before, nothing said
    assert bp.main(["burst-a", "fgself-29", ema("fgself-29"), ck["orc"], "--runs", str(runs)]) == 0
    assert made("burst-a")["hero_picks"] == "best-2026-12-02" and "hero rule" not in capsys.readouterr().out
    # a run's checkpoint trained without the rule, in a burst of a run with it: no rule (was the source's)
    assert bp.main(["burst-b", "fgself-29", ema("fgself-26"), ck["orc"], "--runs", str(runs)]) == 0
    assert "hero_picks" not in made("burst-b") and "its own run's (fgself-26: None)" in capsys.readouterr().out
    # one trained with a rule, in a burst of a run without: its own rule (was none)
    assert bp.main(["burst-c", "fgself-26", ema("fgself-29"), ck["orc"], "--runs", str(runs)]) == 0
    assert made("burst-c")["hero_picks"] == "best-2026-12-02"
    assert bp.main(["burst-d", "fgself-29", ema("fgself-28"), ck["orc"], "--runs", str(runs)]) == 0
    assert made("burst-d")["hero_picks"] == '{"orc": "Ofar"}'
    capsys.readouterr()
    # no run's checkpoint (a soup, a file elsewhere): the source's, said
    assert bp.main(["burst-e", "fgself-29", ck["human"], ck["orc"], "--runs", str(runs)]) == 0
    assert made("burst-e")["hero_picks"] == "best-2026-12-02" and "no run's checkpoint" in capsys.readouterr().out
    # a spec as the current: its own rule decides on its sides (policyspec.side_specs), the config as copied
    _write(runs / "fullgame" / "specs" / "hero.json", {"base": ck["human"], "hero_picks": {"human": "Hamg"}})
    assert bp.main(["burst-f", "fgself-26", "runs/fullgame/specs/hero.json", ck["orc"], "--runs", str(runs)]) == 0
    assert "hero_picks" not in made("burst-f") and made("burst-f")["current_spec"] == "runs/fullgame/specs/hero.json"


def test_ratings_name_a_spec_as_its_own_player():
    assert ratings.checkpoint_name("runs/fullgame/specs/269-hero.json") == "spec avg 269-hero"
    assert ratings.checkpoint_name("/home/x/warcraftsim/runs/fullgame/specs/router.json") == "spec avg router"
    assert ratings.checkpoint_name("vs fullgame/269-hero.json") == "spec avg 269-hero"
    assert ratings.checkpoint_name("runs/fgself-269/averaged/ema-0000000026967686.pt") == "fgself-269 avg ema-0000000026967686"
    assert ratings.kind_of("spec avg router") == "average"
    assert ratings.policy_of("spec avg 269-hero") == {"run": "spec", "id": "269-hero", "kind": "average", "variant": ""}
    ai = {"eval": True, "eval_key": "runs/fullgame/specs/269-hero.json", "opponent": "script:ai-insane (real)", "time": 9}
    assert ratings.players_of(ai, "burst-x", 0.0) == ("spec avg 269-hero", ratings.ANCHOR)
    rung = {**ai, "eval_key": "runs/fullgame/specs/269-hero.json @-25%", "opponent": "script:ai-insane (real, agent -25%)"}
    assert ratings.players_of(rung, "burst-x", 0.0) == ("spec avg 269-hero", "insane AI vs -25%")
    vs = {"eval": True, "eval_key": "vs fullgame/269-hero.json", "opponent": "eval-vs:x", "time": 9}
    cur = ratings.checkpoint_name("runs/fgself-269/averaged/ema-0000000026967686.pt")
    assert ratings.players_of(vs, "burst-x", 0.0, current=cur) == (cur, "spec avg 269-hero")
    spec_cur = ratings.checkpoint_name("runs/fullgame/specs/router.json")
    plain = {"eval": True, "eval_key": "current", "opponent": "script:ai-insane (real)", "time": 9}
    assert ratings.players_of(plain, "burst-x", 0.0, current=spec_cur) == ("spec avg router", ratings.ANCHOR)
    r = ratings.Ratings(Path("/nonexistent-runs"), cache="/nonexistent")
    assert r._neutral("spec") == 2  # (never a "+shops" player)


def test_ops_maps_a_specs_rows_and_rates_by_race():
    ops = _script("ops")
    cur = "runs/fgself-269/averaged/ema-0000000026967686.pt"
    evals = ["runs/fullgame/specs/269-hero.json", "runs/fullgame/specs/router.json", "docs/specs/elsewhere.json"]
    f = lambda k: ops.burst_policy(k, cur, evals)  # noqa: E731
    assert f("runs/fullgame/specs/269-hero.json") == (evals[0], "ai")
    assert f("/home/x/warcraftsim/runs/fullgame/specs/router.json @-50%") == (evals[1], "ai")
    assert f("vs fullgame/269-hero.json") == (evals[0], "h2h") and f("vs fullgame/router.json") == (evals[1], "h2h")
    assert f("vs docs/elsewhere.json") == (evals[2], "h2h")  # (a spec outside runs/: by its file's name)
    assert ops.short_name(evals[0]) == "spec avg 269-hero"

    def row(key, race, out, opp="script:ai-insane (real)", orace="orc", **kw):
        return {"eval": True, "eval_key": key, "race": race, "opponent_race": orace, "outcome": out, "opponent": opp, **kw}
    rs = ([row("current", "orc", 1.0)] * 30 + [row("current", "orc", -1.0)] * 10
          + [row(evals[0], "orc", 1.0)] * 36 + [row(evals[0], "orc", -1.0)] * 4
          + [row("vs fullgame/269-hero.json", "human", -1.0, "eval-vs:x", "orc")] * 25
          + [row("vs fullgame/269-hero.json", "human", 1.0, "eval-vs:x", "orc")] * 15
          + [row("current @-25%", "human", 1.0, "script:ai-insane (real, agent -25%)", handicap=25)] * 5
          + [row("mystery", "human", 1.0)] * 9)
    pairs = ops.race_pairs(rs, cur, evals)
    assert pairs[(f"{cur}|orc", "insane AI")] == [30, 10, 0]
    assert pairs[(evals[0] + "|orc", "insane AI")] == [36, 4, 0]
    assert pairs[(cur + "|human", evals[0] + "|orc")] == [15, 25, 0]
    assert pairs[(cur + "|human", "insane AI vs -25%")] == [5, 0, 0] and len(pairs) == 4
    rr = ops.race_ratings(rs, cur, evals)
    assert set(rr) == {cur, evals[0]} and set(rr[cur]) == {"orc", "human"} and set(rr[evals[0]]) == {"orc"}
    assert rr[evals[0]]["orc"][0] > rr[cur]["orc"][0] > 1500  # (36 of 40 against 30 of 40 vs insane)
    tr = lambda *h: {"trained": {"opeo": 5, **{c: 1 for c in h}}}  # noqa: E731
    hr = [{"side": 0, "hero_pick": {"0": "Ofar"}, "prod": tr("Ofar", "Otch"), "opp_prod": tr("Obla")},
          {"side": 1, "hero_pick": {"0": "Ofar"}, "prod": tr("Obla"), "opp_prod": tr("Ofar")},
          {"side": 0, "hero_pick": {"1": "Udea"}, "prod": tr("Ofar"), "opp_prod": tr()},
          {"side": 0, "hero_pick": {"0": "Ofar"}, "prod": tr("Obla")}, {"side": 0, "prod": tr("Obla")}]
    assert ops.hero_rule_line(hr) == "hero rule: 4 sides, 3 made a hero, the table's first in 2"
    assert ops.hero_rule_line(rs) is None
    lines = ops.race_lines(rs, cur, evals, 24)
    assert lines[0].startswith("ratings by own race") and lines[2].startswith("*") and "spec avg 269-hero" in lines[3]
    assert ops.race_lines([], cur, evals, 24) == []


def test_the_training_flag_is_carried():
    assert '"--hero-picks"' in SRC
    assert '**({"hero_picks": policyspec.hero_picks(args.hero_picks)} if args.hero_picks else {})' in SRC
    assert "policyspec.pick_problems(policyspec.hero_picks(args.hero_picks), vocab)" in SRC
    # the remote actors get the learner's actor settings as they are (remoteactor.actor_settings keeps every key)
    from warcraftsim.fullgame import remoteactor
    hello = {"cfg": {"hero_picks": policyspec.hero_picks("best-2026-12-01"), "seed": 0}, "files": {}}
    got = remoteactor.actor_settings(hello, NS(games_per_actor=1, actors=1, name="box", host="h", port=1, wait=1.0),
                                     Path("/tmp/x"), b"k", 0)
    assert got["hero_picks"] == policyspec.hero_picks("best-2026-12-01")


def test_side_rule_follows_the_run_to_its_current_policy():
    from warcraftsim.fullgame import policyspec
    table = policyspec.hero_picks("best-2026-12-02")
    assert "undead" not in table and table["orc"] and table["human"] and table["nightelf"]
    assert policyspec.pick(table, "undead", "orc") is None  # (undead free)
    cfg = {"hero_picks": table}
    keys = {0: "current", 1: "runs/fgself-269/averaged/ema-0000000026967686.pt"}
    assert policyspec.side_rule(cfg, {}, keys, 0, train=True) is table
    assert policyspec.side_rule(cfg, {}, keys, 1, train=True) is table  # (every agent side of a training game)
    assert policyspec.side_rule(cfg, {}, keys, 0, train=False) is table  # (the run's current policy in evaluation)
    assert policyspec.side_rule(cfg, {}, keys, 1, train=False) is None  # (another policy in evaluation: none)
    assert policyspec.side_rule({}, {}, keys, 0, train=False) is None  # (no flag: as before)
    spec = {"hero_picks": {"orc": {"human": "Ofar"}}}
    assert policyspec.side_rule(cfg, {1: spec}, keys, 1, train=False) is spec["hero_picks"]  # (a spec's own)


def test_run_config_carries_the_runs_hero_rule(tmp_path):
    """A run trained with --hero-picks: its evaluation worker (the laptop's games, every burst made from it) plays its
    current policy with the rule (fgself-291's first evaluation rows had played without it)."""
    run = tmp_path / "fgself-x"
    run.mkdir()
    c = {"map": "echo100", "eval_ai": "insane", "races": "all", "eval_checkpoints": "[]"}
    (run / "run.json").write_text(json.dumps({"config": c}))
    cfg, _ = evalworker.run_config(run, "h", 4, "0+0")
    assert "hero_picks" not in cfg  # (no flag: as before)
    (run / "run.json").write_text(json.dumps({"config": {**c, "hero_picks": "best-2026-12-02"}}))
    cfg, _ = evalworker.run_config(run, "h", 4, "0+0")
    assert cfg["hero_picks"] == policyspec.hero_picks("best-2026-12-02") and "undead" not in cfg["hero_picks"]
    assert policyspec.side_rule(cfg, {}, {0: "current", 1: "/p.pt"}, 0, train=False) is cfg["hero_picks"]


# ---- the class bias ("classes") and the build rule ("build_first"), 2026-12-03 ------------------------------------

# the real vocabulary of fgself-296 (291's EMA's line: --full-vocab, --macros 3), frozen as a fixture
REAL = json.loads((ROOT / "tests" / "fixtures" / "vocab-fgself-296.json").read_text())
# a vocabulary with build orders (at a point) beside trains and research
BVOCAB = {"types": [code(c) for c in ("htow", "halt", "hpea", "hbar", "ogre", "oalt", "opeo", "obar")],
          "current_orders": [], "upgrades": [],
          "orders": [[code("halt"), fx.POINT], [code("hbar"), fx.POINT], [code("hars"), fx.POINT],
                     [code("hhou"), fx.POINT], [code("htow"), fx.POINT], [code("hfoo"), fx.IMMEDIATE],
                     [code("Rhde"), fx.IMMEDIATE], [code("obar"), fx.POINT], [code("oalt"), fx.POINT],
                     [code("Hamg"), fx.IMMEDIATE]]}
B_HALT, B_HBAR, B_HARS, B_HHOU, B_HTOW, B_HFOO, B_RHDE, B_OBAR, B_OALT, B_HAMG = range(1, 11)


def _cls(vocab: dict, c: str, kinds=(fx.IMMEDIATE, fx.POINT)) -> list[int]:
    return [i for i, (o, k) in enumerate(vocab["orders"], start=1) if o == code(c) and k in kinds]


def _rawcode(vocab: dict, i: int) -> str:
    return int(vocab["orders"][i - 1][0]).to_bytes(4, "big").decode("latin-1")


def test_class_table_forms():
    assert policyspec.class_table({"Rhde": 2.0, "Rhri": 0}) == {r: {"Rhde": 2.0} for r in policyspec.RACES}  # (flat)
    assert policyspec.class_table({"human": {"Rhde": 2, "Rhri": -1.5}, "orc": {}}) == {"human": {"Rhde": 2.0,
                                                                                                 "Rhri": -1.5}}
    assert policyspec.class_table(None) is None and policyspec.class_table({}) is None
    assert policyspec.class_table({"Rhde": 0}) is None
    for bad in ({"human": {"Rhde": 2.0}, "Rhri": 1.0}, {"Rhd": 1.0}, {"human": {"Rhde x": 1}}, {"Rhde": 99.0},
                {"Rhde": float("nan")}, {"Rhde": "a"}, {"human": 2.0}, [1], "Rhde"):
        with pytest.raises(ValueError):
            policyspec.class_table(bad)


def test_build_table_forms():
    assert policyspec.build_table({"human": "halt", "orc": "obar"}) == {"human": "halt", "orc": "obar"}
    assert policyspec.build_table(None) is None and policyspec.build_table({}) is None
    for bad in ({"elves": "eate"}, {"human": "obar"}, {"human": "Hamg"}, {"human": 1}, {"human": "hal"}, ["halt"], "halt"):
        with pytest.raises(ValueError):
            policyspec.build_table(bad)
    assert policyspec.build_masked("human", "halt") == ("hbar", "hars", "harm", "hgra")
    assert policyspec.build_masked("orc", "obar") == ("oalt", "osld", "obea", "otto")  # (barracks first: the altar too)
    assert policyspec.build_masked("human", "hlum") == policyspec.PRODUCTION["human"]  # (a gate of another kind: all)
    assert policyspec.build_mask(BVOCAB, "human", None) is None
    assert policyspec.build_mask(BVOCAB, "undead", "uaod") is None  # (none of undead's buildings in it: no mask)


def test_load_a_spec_with_classes_and_a_build_rule(tmp_path):
    ck = _ckpts(tmp_path)
    s = policyspec.load(_write(tmp_path / "specs" / "x.json", {"base": ck["human"], "classes": {"human": {"Rhde": 2.0}},
                                                               "build_first": {"human": "halt"}}))
    assert s["classes"] == {"human": {"Rhde": 2.0}} and s["build_first"] == {"human": "halt"}
    assert policyspec.side_classes(s, "human") == {"Rhde": 2.0} and policyspec.side_classes(s, "orc") is None
    assert policyspec.side_build(s, "human") == "halt" and policyspec.side_build(s, "orc") is None
    old = policyspec.load(_write(tmp_path / "specs" / "old.json", {"base": ck["human"], "bias": {"tier": 1.0}}))
    assert old["classes"] is None and old["build_first"] is None  # (absent: neither)
    assert policyspec.side_classes(old, "human") is None and policyspec.side_build(old, "human") is None
    for k, bad in enumerate(({"classes": {"Rhde": 50}}, {"classes": {"human": {"R": 1}}}, {"build_first": {"human": "obar"}},
                             {"build_first": "halt"}, {"classes": {"Rhde": 1.0}, "build": {"human": "halt"}})):
        with pytest.raises(ValueError):
            policyspec.load(_write(tmp_path / f"bad{k}.json", {"base": ck["human"], **bad}))


def test_codes_and_production_in_the_real_vocabulary():
    assert X.code_classes(REAL, "Rhde") == [216] == _cls(REAL, "Rhde")  # (Defend: immediate, at the barracks)
    assert X.code_classes(REAL, "hbar") == [87] == _cls(REAL, "hbar", (fx.POINT,))  # (a build at a point)
    assert X.code_classes(REAL, "Hamg") == [78]  # (the altar's train; not its unit-target revival form)
    assert X.code_classes(REAL, "Nalc") == [] and X.code_classes(REAL, "ugol") == []  # (unit-target forms only)
    for race, codes in policyspec.PRODUCTION.items():
        for c in codes:
            assert policyspec.build_classes(REAL, c) == _cls(REAL, c, (fx.POINT,)) != [], c
        gate = codes[1]  # (the altar)
        m = policyspec.build_mask(REAL, race, gate)
        assert m.dtype == bool and m.shape == (len(REAL["orders"]) + 1,)
        assert {i for i in range(len(m)) if not m[i]} == {k for c in codes if c != gate for k in _cls(REAL, c, (fx.POINT,))}
    m = policyspec.build_mask(REAL, "human", "halt")
    assert [_rawcode(REAL, i) for i in range(1, len(m)) if not m[i]] == ["hbar", "hars", "hgra", "harm"]  # (87, 114, 126, 153)
    for c in ("halt", "htow", "hhou", "hlum", "hbla", "hwtw", "hvlt", "hkee", "Rhde", "hfoo", "Hamg"):
        assert all(m[k] for k in _cls(REAL, c)), c  # (the halls, farms, towers, research buildings, the shop: as they are)
    sp = {"name": "x", "base": __file__, "router": None, "hero_picks": policyspec.hero_picks("best-2026-12-02"),
          "classes": policyspec.class_table({"human": {"Rhde": 2.0, "Nalc": 1.0, "Zzzz": 1.0}}),
          "build_first": policyspec.build_table({"human": "halt", "orc": "otrb", "undead": "ugol"})}
    assert policyspec.problems(sp, REAL) == [
        "x: class Nalc: no immediate or point order class in the vocabulary",
        "x: class Zzzz: no immediate or point order class in the vocabulary",
        "x: build_first undead ugol: no build order class in the vocabulary"]  # (orc's burrow first: fine, all five off)


def test_production_follows_the_tech_tree():
    """PRODUCTION is what trains units or heroes in the game's data (techtree "Trains": a maker of a unit that is no
    upgrade of it), less the halls."""
    from warcraftsim.fullgame import techtree
    try:
        t = techtree.tree()
    except Exception as e:  # noqa: BLE001 (no game archives or StormLib here)
        pytest.skip(f"no game data: {type(e).__name__}: {e}")
    halls = {c for v in techtree.TIERS.values() for c in v}
    trains: dict[str, set] = {}
    for item, makers in t.makers.items():
        for m in makers:
            if item[0] != "R" and item not in t.upgrades.get(m, ()):
                trains.setdefault(m, set()).add(item)
    for race, letter in policyspec.RACE_LETTER.items():
        assert {b for b in trains if b[0] == letter and b not in halls} == set(policyspec.PRODUCTION[race]), race


def test_the_example_specs_fit_the_real_vocabulary(tmp_path):
    base = tmp_path / "runs" / "fgself-291" / "averaged" / "ema-0000000026968463.pt"
    base.parent.mkdir(parents=True)
    base.write_bytes(b"x")
    table = policyspec.hero_picks("best-2026-12-02")
    d = policyspec.load(ROOT / "docs" / "specs" / "291ema-heropick2-defend.json", root=tmp_path)
    assert d["base"] == str(base) and d["hero_picks"] == table and d["bias"] is None and d["build_first"] is None
    assert d["classes"] == {"human": {"Rhde": 2.0}} and policyspec.problems(d, REAL) == []
    pair = policyspec.bias_pair(REAL, d["bias"], policyspec.side_classes(d, "human"))
    assert all(b[216] == 2.0 and np.count_nonzero(b) == 1 for b in pair)
    assert policyspec.bias_pair(REAL, d["bias"], policyspec.side_classes(d, "orc")) is None  # (human's alone)
    a = policyspec.load(ROOT / "docs" / "specs" / "291ema-heropick2-altarfirst.json", root=tmp_path)
    assert a["base"] == str(base) and a["hero_picks"] == table and a["bias"] is None and a["classes"] is None
    assert a["build_first"] == {"human": "halt"} and policyspec.problems(a, REAL) == []
    assert policyspec.bias_pair(REAL, a["bias"], policyspec.side_classes(a, "human")) is None


def test_bias_pair_adds_the_class_bias():
    groups = X.class_groups(REAL)
    old = (X.class_bias(groups, {"research": 1.0}, X.altar_hero_classes(REAL)), X.class_bias(groups, {"research": 1.0}))
    for got in (policyspec.bias_pair(REAL, {"research": 1.0}), policyspec.bias_pair(REAL, {"research": 1.0}, None)):
        assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(got, old))  # (no classes: as before)
    assert policyspec.bias_pair(REAL, None, None) is None and policyspec.bias_pair(REAL, {}, {}) is None
    rhde, rhri, hamg = 216, 291, 78
    for b in policyspec.bias_pair(REAL, None, {"Rhde": 2.0}):
        assert b.dtype == np.float32 and b[rhde] == 2.0 and np.count_nonzero(b) == 1
    both = policyspec.bias_pair(REAL, {"research": 1.0, "hero": 0.5}, {"Rhde": 2.0, "Hamg": 1.5})
    assert both[0][rhde] == both[1][rhde] == 3.0 and both[0][rhri] == both[1][rhri] == 1.0  # (added to the group's)
    # the altar hero: the group's bias only once the side has a hero, a class named here from the start
    assert both[0][hamg] == 1.5 and both[1][hamg] == 2.0
    dead = X.step_bias(both, False, [code("Hamg")], X.hero_classes(REAL))
    assert dead[hamg] == 0 and dead[rhde] == 3.0  # (a dead Archmage's revival: unbiased, explore.step_bias)
    # the same path as the group bias: the available class's number AT + its bias, decoded as the bias
    av = np.ones(len(REAL["orders"]) + 1, np.float32)
    X.encode(av, both[1])
    assert av[rhde] == X.AT + 3.0 and av[0] == 1.0
    assert X.decode(torch.from_numpy(av)[None])[0, rhde].item() == pytest.approx(3.0)


def _brows(*extra) -> np.ndarray:
    return np.stack([_unit(1, 0, fx.STRUCTURE, "htow"), _unit(3, 0, fx.WORKER, "hpea"),
                     _unit(11, 1, fx.STRUCTURE, "htow"), _unit(13, 1, fx.WORKER, "hpea"), *extra])


def test_the_build_rule_until_the_gate_is_started(view_path):
    costs = np.zeros((len(BVOCAB["orders"]) + 1, 3), np.int64)
    costs[1:] = (100, 50, 0)
    enc = fx.Encoder(BVOCAB, costs)
    mask = policyspec.build_mask(BVOCAB, "human", "halt")
    assert [i for i in range(len(mask)) if not mask[i]] == [B_HBAR, B_HARS]
    ruled, plain = enc.view(0, 1.0, [0, 0]), enc.view(0, 1.0, [0, 0])
    ruled.build_first = (code("halt"), mask)
    steps = [(_brows(), False),  # (no altar, a worker perhaps on its way: masked)
             (_brows(_unit(12, 1, fx.STRUCTURE, "halt")), False),  # (the other player's altar: still masked)
             (_brows(_unit(5, 0, fx.STRUCTURE | fx.CONSTRUCTING, "halt")), True),  # (its own frame placed: lifted)
             (_brows(), True)]  # (the frame cancelled, or the altar destroyed: lifted for good)
    for t, (rows, lifted) in enumerate(steps):
        a = ruled.step(rows, ME, NO_EVENTS, t)["avail"]
        b = plain.step(rows, ME, NO_EVENTS, t)["avail"]
        assert b.all()
        if lifted:
            assert np.array_equal(a, b)
        else:  # (the altar, farms, halls, trains, research, another race's buildings: as they are)
            assert [i for i in range(len(a)) if not a[i]] == [B_HBAR, B_HARS]
    assert ruled.build_first_at == 2 and plain.build_first_at is None and plain.build_first is None


def test_the_build_rule_with_the_hero_rule_and_without_the_cost_mask(view_path):
    enc = fx.Encoder(BVOCAB)
    v = enc.view(0, 1.0, [0, 0])
    assert v.step(_brows(), ME, NO_EVENTS, 0)["avail"] is None  # (no rule, no costs: no mask, as before)
    v.build_first = (code("halt"), policyspec.build_mask(BVOCAB, "human", "halt"))
    got = v.step(_brows(), ME, NO_EVENTS, 1)["avail"]
    assert np.array_equal(got, v.build_first[1]) and got is not v.build_first[1]
    assert v.step(_brows(_unit(5, 0, fx.STRUCTURE, "halt")), ME, NO_EVENTS, 2)["avail"] is None
    # both rules: their masks together, each lifted by its own condition
    costs = np.zeros((len(BVOCAB["orders"]) + 1, 3), np.int64)
    w = fx.Encoder(BVOCAB, costs).view(0, 1.0, [0, 0])
    w.build_first = (code("halt"), policyspec.build_mask(BVOCAB, "human", "halt"))
    w.hero_pick = np.ones(len(BVOCAB["orders"]) + 1, bool)
    w.hero_pick[B_HAMG] = False
    a = w.step(_brows(), ME, NO_EVENTS, 0)["avail"]
    assert [i for i in range(len(a)) if not a[i]] == [B_HBAR, B_HARS, B_HAMG]
    a = w.step(_brows(_unit(5, 0, fx.STRUCTURE | fx.CONSTRUCTING, "halt")), ME, NO_EVENTS, 1)["avail"]
    assert [i for i in range(len(a)) if not a[i]] == [B_HAMG]


def test_the_class_bias_and_the_build_rule_on_the_specs_side_alone(monkeypatch, tmp_path):
    ck = _ckpts(tmp_path)
    p = str(_write(tmp_path / "specs" / "rules.json", {"base": ck["human"], "classes": {"human": {"Rhde": 2.0}},
                                                       "build_first": {"human": "halt"}}))
    ep, bots, asked = _play(monkeypatch, _vs(p), ("human", "human"), vocab=BVOCAB)
    sts = dict(asked)
    assert "explore" not in sts["current"]  # (the current policy's side: no bias)
    b = sts[ck["human"]]["explore"]
    assert b[B_RHDE] == pytest.approx(2.0) and np.count_nonzero(b) == 1
    assert getattr(bots[0].view, "build_first", None) is None  # (the other side: no rule)
    assert bots[1].view.build_first[0] == code("halt")
    assert np.array_equal(bots[1].view.build_first[1], policyspec.build_mask(BVOCAB, "human", "halt"))
    assert ep["build_first"] == {"1": "halt"} and ep["build_first_at"] == {"1": None}
    # the spec's side of another race: neither (both by own race)
    ep, bots, asked = _play(monkeypatch, _vs(p), ("human", "orc"), vocab=BVOCAB)
    assert all("explore" not in st for _, st in asked) and getattr(bots[1].view, "build_first", None) is None
    assert "build_first" not in ep and "build_first_at" not in ep
    # the spec as the current policy against the AI: its side
    ep, bots, asked = _play(monkeypatch, {"name": "script:ai-insane (real)", "kind": "ai"}, ("human", "orc"),
                            extra={"current_spec": p}, kinds=("agent", "ai"), vocab=BVOCAB)
    assert [k for k, _ in asked] == [ck["human"]] and asked[0][1]["explore"][B_RHDE] == pytest.approx(2.0)
    assert bots[0].view.build_first[0] == code("halt") and ep["build_first"] == {"0": "halt"}
    # a flat class bias: every race's side of the spec (here its orc side, 1)
    q = str(_write(tmp_path / "specs" / "flat.json", {"base": ck["human"], "classes": {"Rhde": 1.0}}))
    _, _, asked = _play(monkeypatch, _vs(q), ("human", "orc"), vocab=BVOCAB)
    assert "explore" not in dict(asked)["current"]
    assert dict(asked)[ck["human"]]["explore"][B_RHDE] == pytest.approx(1.0)


def test_a_spec_without_the_new_fields_plays_as_before(monkeypatch, tmp_path):
    ck = _ckpts(tmp_path)
    p = str(_write(tmp_path / "specs" / "plain.json", {"base": ck["human"], "hero_picks": {"human": "Hamg"}}))
    ep, bots, asked = _play(monkeypatch, _vs(p), ("human", "human"), vocab=BVOCAB)
    assert all("explore" not in st for _, st in asked)
    assert all(getattr(b.view, "build_first", None) is None for b in bots)
    assert "build_first" not in ep and ep["hero_pick"] == {"1": "Hamg"}


def test_the_worker_decodes_a_class_bias(tmp_path):
    ck = _ckpts(tmp_path)
    vocab = _write(tmp_path / "vocab.json", BVOCAB)
    cls = str(_write(tmp_path / "specs" / "cls.json", {"base": ck["human"], "classes": {"human": {"Rhde": 1.0}}}))
    build = str(_write(tmp_path / "specs" / "build.json", {"base": ck["human"], "build_first": {"human": "halt"}}))
    cfg = {"vocab": str(vocab), "eval_checkpoints": [build], "current_spec": ""}
    assert evalworker.spec_check(cfg, {}) is False  # (a build rule alone: a mask in the view, no bias to decode)
    assert evalworker.spec_check({**cfg, "current_spec": cls}, {}) is True
    bad = str(_write(tmp_path / "specs" / "badcls.json", {"base": ck["human"], "classes": {"Zzzz": 1.0}}))
    with pytest.raises(SystemExit, match="Zzzz"):
        evalworker.spec_check({**cfg, "eval_checkpoints": [bad]}, {})
    nob = str(_write(tmp_path / "specs" / "nob.json", {"base": ck["human"], "build_first": {"undead": "unpl"}}))
    with pytest.raises(SystemExit, match="unpl"):
        evalworker.spec_check({**cfg, "eval_checkpoints": [nob]}, {})
    bp = _script("burst_prep")
    assert bp.spec_check([cls, build, ck["orc"]], BVOCAB) == []
    assert bp.spec_check([nob], BVOCAB) == ["nob: build_first undead unpl: no build order class in the vocabulary"]


def test_play_one_sets_the_build_rule_and_the_class_bias():
    body = SRC[SRC.index("def play_one("):SRC.index("def film_game(")]
    at = body.index("bots[s].view.build_first = (")
    assert body.index("hero_pick[s] = code") < at < body.index("zs: dict[int, dict] = {}")
    assert 'policyspec.bias_pair(vocab, sp["bias"], policyspec.side_classes(sp, races[s]))' in body


# ---- the hold probe ("hold_spending"), 2026-12-07 --------------------------------------------------------------------

def test_hold_table_and_load(tmp_path):
    assert policyspec.hold_table(None) is None and policyspec.hold_table(0) is None and policyspec.hold_table({}) is None
    assert policyspec.hold_table(45) == {r: 45.0 for r in policyspec.RACES}
    assert policyspec.hold_table({"human": 30}) == {"human": 30.0}
    for bad in (-1, 601, "45", True, {"elves": 30}, {"human": 0}):
        with pytest.raises(ValueError):
            policyspec.hold_table(bad)
    ck = _ckpts(tmp_path)
    s = policyspec.load(_write(tmp_path / "specs" / "h.json", {"base": ck["human"], "hold_spending": 45}))
    assert policyspec.side_hold(s, "orc") == 45.0
    old = policyspec.load(_write(tmp_path / "specs" / "o.json", {"base": ck["human"]}))
    assert old["hold_spending"] is None and policyspec.side_hold(old, "human") is None


def test_the_hold_masks_paid_orders_until_its_step(view_path):
    enc = fx.Encoder(VOCAB, _costs())
    plain, held = enc.view(0, 1.0, [0, 1]), enc.view(0, 1.0, [0, 1])
    held.hold_until = 3
    a = plain.step(_base(), ME, NO_EVENTS, 0)["avail"]
    b = held.step(_base(), ME, NO_EVENTS, 0)["avail"]
    c = held.costs_now
    free = (c[:, 0] <= 0) & (c[:, 1] <= 0)
    assert np.array_equal(b, a & free) and not b[HFOO] and not b[RHME] and b[0]  # (no order: always)
    assert (~free).sum() > 0 and b.sum() < a.sum()
    plain.step(_base(), ME, NO_EVENTS, 1), held.step(_base(), ME, NO_EVENTS, 1)
    assert np.array_equal(held.step(_base(), ME, NO_EVENTS, 3)["avail"], plain.step(_base(), ME, NO_EVENTS, 3)["avail"])


def test_the_hold_on_the_specs_side_alone(monkeypatch, tmp_path):
    ck = _ckpts(tmp_path)
    p = str(_write(tmp_path / "specs" / "hold.json", {"base": ck["human"], "hold_spending": {"human": 45}}))
    ep, bots, asked = _play(monkeypatch, _vs(p), ("human", "human"), vocab=BVOCAB)
    assert getattr(bots[0].view, "hold_until", None) is None  # (the current policy's side: none)
    assert bots[1].view.hold_until == 90  # (45 s of 0.5 s steps)
    ep, bots, asked = _play(monkeypatch, _vs(p), ("orc", "orc"), vocab=BVOCAB)
    assert getattr(bots[1].view, "hold_until", None) is None  # (a race left out: none)
