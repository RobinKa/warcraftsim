"""scripts/grow_model.py's widening (--ff, --d with --heads) plays as before, carries Adam's state by name with the new
shapes, and keeps old configs as they were; the source is read in a process configured as its run (the grown 10- and
14-layer starts of fgself-260 and fgself-278..280 had lost 51 of their 176 entity inputs' weights)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame.model import FullGameNet, arch_key, load

_spec = importlib.util.spec_from_file_location("grow_model", Path(__file__).parents[2] / "scripts" / "grow_model.py")
gm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gm)


@pytest.fixture
def fx_state():
    """The features' settings (module globals and their environment variables) put back after the test: read() and
    configure_for set the process up as a checkpoint's run."""
    saved = {k: v for k, v in vars(fx).items() if k.isupper() and not callable(v)}
    env = {k: v for k, v in os.environ.items() if k.startswith("WARCRAFTSIM_")}
    yield
    vars(fx).update(saved)
    for k in [k for k in os.environ if k.startswith("WARCRAFTSIM_")]:
        os.environ.pop(k)
    os.environ.update(env)


def trained(**kw) -> FullGameNet:
    """A small network with no weight zero (a fresh one's zero-initialized memory output would make copies trivially
    equal) and every order allowed."""
    torch.manual_seed(0)
    net = FullGameNet(**{**dict(n_types=7, n_cur=5, n_orders=9, G=12, d=16, heads=2, layers=2, memory=True), **kw}).eval()
    net.allowed[:] = True
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return net


def adam_after_steps(net: FullGameNet, n: int = 3) -> torch.optim.Adam:
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)
    x = gm.probe(net)
    for _ in range(n):
        opt.zero_grad()
        g, u = net.encode(x["ent"], x["typ"], x["cur"], x["mask"], x["glob"])
        (g.pow(2).mean() + u.pow(2).mean() + net.value(net.context(g)[0]).pow(2).mean()).backward()
        opt.step()
    return opt


def test_ff_config_key_round_trips_and_old_configs_stay():
    old = FullGameNet(n_types=7, n_cur=5, n_orders=9, G=12, d=16, heads=2, layers=1)
    assert "ff" not in old.config and old.transformer.layers[0].linear1.out_features == 64  # (4 d, as before)
    wide = FullGameNet(**{**old.config, "ff": 96})
    assert wide.config["ff"] == 96 and wide.transformer.layers[0].linear1.out_features == 96
    again = FullGameNet(**wide.config)
    again.load_state_dict(wide.state_dict())  # (strictly: the actors' and the slots' path)
    assert again.config == wide.config and arch_key(again.config) != arch_key(old.config)
    assert "ff" not in FullGameNet(**{**old.config, "ff": 64}).config  # (the default spelled out: the old key)


def test_old_checkpoint_loads_unchanged(tmp_path):
    """A checkpoint from before the key (no "ff" in its config) loads as it did: 4 d wide, the same architecture key."""
    net = trained()
    torch.save({"model": net.state_dict(), "config": net.config}, tmp_path / "old.pt")
    back, _ = load(tmp_path / "old.pt")
    assert "ff" not in back.config and arch_key(back.config) == arch_key(net.config)
    assert gm.same_play(net, back) == 0.0


def test_widen_ff_plays_as_before_and_carries_adam():
    net = trained()
    opt = adam_after_steps(net)
    torch.manual_seed(1)
    big = gm.widen_ff(net, 100)
    assert big.config["ff"] == 100 and gm.same_play(net, big) == 0.0
    for a, b in zip(net.transformer.layers, big.transformer.layers):
        assert torch.equal(b.linear1.weight[:64], a.linear1.weight) and torch.equal(b.linear2.weight[:, :64], a.linear2.weight)
        assert float(b.linear1.weight[64:].detach().abs().min()) > 0 and not b.linear2.weight[:, 64:].any()  # (new: init'd, silent)
    by_name, group = gm.adam_by_name(opt.state_dict(), net)
    state = gm.adam_for(gm.reshape_moments(by_name, lambda n, v: gm.ff_moment(n, v, 100)), group, big)
    gm.check_adam(state, big)
    opt2 = torch.optim.Adam(big.parameters(), lr=1e-3, eps=1e-5)
    opt2.load_state_dict(state)
    for a, b in ((net.transformer.layers[1].linear1.weight, big.transformer.layers[1].linear1.weight),
                 (net.transformer.layers[1].linear2.weight, big.transformer.layers[1].linear2.weight)):
        s1, s2 = opt.state[a], opt2.state[b]
        assert float(s2["step"]) == float(s1["step"]) == 3.0  # (the step kept)
        old = s2["exp_avg_sq"][:64] if b.shape[0] == 100 else s2["exp_avg_sq"][:, :64]
        new = s2["exp_avg_sq"][64:] if b.shape[0] == 100 else s2["exp_avg_sq"][:, 64:]
        assert torch.equal(old, s1["exp_avg_sq"]) and not new.any()  # (the new slices' moments zero)
    assert torch.equal(opt2.state[big.value_head[-1].bias]["exp_avg"], opt.state[net.value_head[-1].bias]["exp_avg"])


@pytest.mark.parametrize("D,heads", [(32, None), (32, 2), (64, 8), (64, 4), (48, 6), (48, 2)])
def test_widen_d_plays_as_before(D, heads):
    """d to a multiple: the same actions, values, log-probabilities, and every copy of the tokens and the memory the old
    unit (heads kept: their width times m; heads times k: each a copy of an old one)."""
    net = trained()
    big = gm.widen_d(net, D, heads)
    assert big.config["d"] == D and big.config["ff"] == 64  # (the feed-forward stays: --ff widens it)
    assert big.config["heads"] == (heads or 2 * D // 16)
    maps = gm.d_maps(16, D, 2, big.config["heads"])
    assert gm.same_play(net, big, maps) < 1e-5


def test_widen_d_noise_breaks_the_copies_symmetry():
    """The readers' copies differ (the noise) and sum to the old weight: the copies' gradients differ from the start."""
    net = trained()
    big = gm.widen_d(net, 32, noise=0.1)
    w, w2 = net.transformer.layers[0].linear1.weight.detach(), big.transformer.layers[0].linear1.weight.detach()
    halves = w2.view(w2.shape[0], 2, 16)
    assert torch.allclose(halves.sum(1), w, atol=1e-6) and float((halves[:, 0] - halves[:, 1]).abs().max()) > 1e-3
    flat = gm.widen_d(net, 32, noise=0.0).transformer.layers[0].linear1.weight.view(w2.shape[0], 2, 16)
    assert torch.equal(flat[:, 0], flat[:, 1])  # (without noise: twins for good)
    x = gm.probe(big)
    g, u = big.encode(x["ent"], x["typ"], x["cur"], x["mask"], x["glob"])
    (g.pow(2).mean() + u.pow(2).mean()).backward()
    gr = big.ent.weight.grad.view(2, 16, -1)  # (the stream's two copies of each unit: their writers' gradients)
    assert float((gr[0] - gr[1]).abs().max()) > 1e-6


def test_widen_d_carries_adam_moments_with_the_units():
    net = trained()
    opt = adam_after_steps(net)
    big = gm.widen_d(net, 32)
    maps = gm.d_maps(16, 32, 2, 4)
    by_name, group = gm.adam_by_name(opt.state_dict(), net)
    state = gm.adam_for(gm.reshape_moments(by_name, lambda n, v: gm.widen_tensor(n, v, maps, moment=True)), group, big)
    gm.check_adam(state, big)
    opt2 = torch.optim.Adam(big.parameters(), lr=1e-3, eps=1e-5)
    opt2.load_state_dict(state)
    a, b = net.glob[2].weight, big.glob[2].weight  # (d x d: rows copied, columns copied, no split for the moments)
    assert torch.equal(opt2.state[b]["exp_avg_sq"], opt.state[a]["exp_avg_sq"].repeat(2, 2))
    assert float(opt2.state[b]["step"]) == 3.0
    big.train()
    x = gm.probe(big)
    g, u = big.encode(x["ent"], x["typ"], x["cur"], x["mask"], x["glob"])
    (g.pow(2).mean() + u.pow(2).mean()).backward()
    opt2.step()
    assert all(torch.isfinite(p).all() for p in big.parameters())


def test_heads_alone_or_uneven_width_is_refused():
    with pytest.raises(ValueError):
        gm.d_maps(16, 24, 2, 3)  # (not a multiple: a LayerNorm over uneven copies)
    with pytest.raises(ValueError):
        gm.d_maps(16, 32, 2, 3)  # (heads: not a multiple of the old)
    with pytest.raises(ValueError):
        gm.d_maps(16, 32, 2, 8)  # (k = 4 does not divide m = 2)
    with pytest.raises(ValueError):
        gm.d_maps(16, 32, 2, 1)  # (fewer heads: a head wider than any old one)
    with pytest.raises(ValueError):
        gm.widen_ff(trained(), 64)  # (no wider)


def test_every_parameter_has_a_rule():
    """--d covers every parameter of a network with every optional part (privileged view, fine points, value tax,
    value parts): a new module without a rule fails loudly, never widened by a guess."""
    net = FullGameNet(n_types=7, n_cur=5, n_orders=9, G=20, d=16, heads=2, layers=1, memory=True, priv=6, vtax=2,
                      privileged=True, fine=3, vparts=2)
    missing = [n for n, _ in net.named_parameters() if gm._d_specs(n) is None]
    assert not missing, missing
    big = gm.widen_d(net, 32)
    assert {n: tuple(p.shape) for n, p in big.named_parameters()} == {
        n: tuple(p.shape) for n, p in FullGameNet(**{**net.config, "d": 32, "heads": 4, "ff": 64}).named_parameters()}


def test_read_sets_the_process_up_as_the_run(tmp_path, fx_state):
    """A checkpoint of a run with more entity inputs (--inputs 2, --obs-full) read in a process left at the defaults:
    read() gives every input's weights; model.load there had cut them to the process's width (fgself-260's grown start:
    125 of 176 columns)."""
    fx.set_inputs(2)
    fx.set_obs_full(1)
    F_run = fx.F
    net = FullGameNet(n_types=7, n_cur=5, n_orders=9, G=12, d=16, heads=2, layers=1, gx=3, obsfull=1)
    torch.save({"model": net.state_dict(), "config": net.config}, tmp_path / "run.pt")
    fx.set_obs_full(0)
    fx.set_inputs(1)
    assert fx.F < F_run
    cut, _ = load(tmp_path / "run.pt")  # (the old grow_model's read, in a process without the run's settings)
    assert cut.ent.weight.shape[1] < F_run
    got, _ = gm.read(tmp_path / "run.pt")
    assert fx.F == F_run and got.ent.weight.shape[1] == F_run and torch.equal(got.ent.weight, net.ent.weight)


def test_script_grows_a_checkpoint_and_its_adam(tmp_path, fx_state, monkeypatch):
    """The script end to end: deeper, a wider model and feed-forward in one go; the output loads as a run loads it and
    plays as the source, its Adam state fits."""
    net = trained()
    opt = adam_after_steps(net)
    src = tmp_path / "src.pt"
    torch.save({"model": net.state_dict(), "config": net.config}, src)
    torch.save(opt.state_dict(), src.with_suffix(".adam"))
    out = tmp_path / "out.pt"
    monkeypatch.setattr(sys, "argv", ["grow_model.py", str(src), str(out), "--layers", "3", "--d", "32", "--ff", "160"])
    assert gm.main() == 0
    back, ck = load(out)
    assert (back.config["layers"], back.config["d"], back.config["heads"], back.config["ff"]) == (3, 32, 4, 160)
    assert ck["grown_from"] == str(src)
    assert gm.same_play(net, back, gm.d_maps(16, 32, 2, 4)) < 1e-5
    state = torch.load(out.with_suffix(".adam"), weights_only=False)
    gm.check_adam(state, back)
    assert len(state["state"]) == len(opt.state)  # (the new layer's weights: no state, fresh)


def test_widened_networks_in_past_slots_beside_the_old_one():
    """The inference server's past-snapshot slots (PastNet, one network object per architecture and slot) with the old
    network and its deeper, wider and wider-feed-forward versions in turn: each answers as its snapshot does."""
    from warcraftsim.fullgame.selfplay import Inference, PastNet
    net = trained()
    nets = {"old": net, "deeper": gm.grow(net, 3), "ff": gm.widen_ff(net, 96), "d": gm.widen_d(net, 32)}
    swap = PastNet(torch.device("cpu"), slots=2)
    gen = torch.Generator()
    inf = Inference(None, torch.device("cpu"), 4, compile_=False, thread=False, generator=gen)
    rng = np.random.default_rng(0)

    def step(n, own):
        return {"n": n, "n_own": own, "ent": (rng.normal(size=(n, fx.F)) * 0.5).astype(np.float32),
                "type": rng.integers(0, 7, n), "cur": rng.integers(0, 5, n),
                "glob": rng.normal(size=12).astype(np.float32), "avail": None, "h": None}
    sts = [step(9, 3), step(6, 2)]
    for i, k in enumerate(["old", "d", "ff", "old", "deeper", "d"]):
        host = swap.get(k, nets[k], i % 2)
        gen.manual_seed(3)
        got = inf._finish(inf._launch(host, sts))
        gen.manual_seed(3)
        want = inf._finish(inf._launch(nets[k], sts))
        for a, b in zip(got, want):
            assert all(np.array_equal(a[x], b[x]) for x in ("order", "tgt", "bx", "by")), k
            assert abs(a["value"] - b["value"]) < 1e-6 and a["h"].shape == (nets[k].config["d"],)
    assert len({arch for arch, _ in swap.hosts}) == 4


def test_native_loop_rows_carry_each_calls_own_memory_width():
    """The C++ loop's gather and answers (csrc/infer_loop.cpp) take a call's memory width from its row width less the
    inputs before it (NativeServer._width): a narrower past snapshot's own d, not the run's network's (with that, a
    d = 192 league under a network widened to d = 384 had 192 floats written past each of its rows)."""
    from warcraftsim.fullgame.native_infer import NativeServer, memory_width
    net = trained()
    for other in (net, gm.widen_d(net, 32), gm.widen_ff(net, 96), FullGameNet(**{**net.config, "memory": False})):
        for E in (8, 24):
            before_h = E * (fx.F + 3) + other.config["G"] + 1 + other.config["n_orders"]  # (the loop's a_h)
            assert NativeServer._width(None, other, E) - before_h == memory_width(other.config)


def test_native_server_refuses_a_wider_memory_snapshot():
    from warcraftsim.fullgame.native_infer import check_memory_widths
    narrow, wide = trained(), gm.widen_d(trained(), 32)
    check_memory_widths(wide.config, [narrow.config, wide.config])  # (a widened run over its old league: fine)
    with pytest.raises(RuntimeError, match="wider memory"):
        check_memory_widths(narrow.config, [narrow.config, wide.config])  # (the rows hold 16: the tail would be lost)
    check_memory_widths({**narrow.config, "memory": False}, [wide.config])  # (no memory in the rows: zeros, as ever)
