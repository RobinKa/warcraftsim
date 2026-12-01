"""--belief (the robotics note of 2026-12-01, idea 4): the head on the policy's context that predicts the privileged
block's hidden part, its loss and statistics in both update paths, the trunk's share of its gradient (0 in the warm-up),
and networks loaded with and without it (model.adapt_config, load, trained, load_optimizer by name). CPU only: the
CUDA-graph updater's loss (GraphedUpdate._loss) runs eagerly here."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame.model import FullGameNet, evaluate, load, trained
from warcraftsim.fullgame.selfplay import (GraphedUpdate, belief_loss, collate_seq, load_optimizer, ppo_update,
                                           save_checkpoint)

G, PRIV = 40, fx.PRIV  # (the global vector: 17 numbers the player knows, then the privileged block)


@pytest.fixture(autouse=True)
def belief_off():
    yield
    fx.set_belief(False)


def make_net(belief: int = fx.BELIEF_N, seed: int = 0) -> FullGameNet:
    torch.manual_seed(seed)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=G, d=32, layers=1, memory=True, dropout=0.0, priv=PRIV,
                      **({"belief": belief} if belief else {}))
    net.allowed[:] = True
    net.order_kind[10:20] = fx.UNIT
    net.order_kind[20:] = fx.POINT
    return net


def make_chunks(rng, steps: int = 32, seq: int = 8) -> list:
    out = []
    for _ in range(steps):
        n = int(rng.integers(3, 30))
        o = int(rng.integers(1, min(n, 6)))
        out.append({"ent": rng.normal(size=(n, fx.F)).astype(np.float16), "type": rng.integers(0, 20, n).astype(np.int16),
                    "cur": rng.integers(0, 10, n).astype(np.int16), "glob": rng.random(G).astype(np.float32),
                    "n": n, "n_own": o, "logp": (rng.normal(size=o) * 0.1 - 1).astype(np.float32),
                    "adv": float(rng.normal()), "ret": float(rng.normal()), "avail": None,
                    "order": rng.integers(0, 30, o).astype(np.int16), "tgt": rng.integers(0, n, o).astype(np.int16),
                    "bx": rng.integers(0, 50, o).astype(np.int16), "by": rng.integers(0, 50, o).astype(np.int16),
                    "uadv": float(rng.normal()), "h": rng.normal(size=32).astype(np.float32)})
    return [out[a:a + seq] for a in range(0, len(out), seq)]


def settings(**kw) -> types.SimpleNamespace:
    return types.SimpleNamespace(**{**dict(bf16=0, clip=0.2, vf_coef=0.5, ent_coef=0.01, ref_kl=0.1, ref_kl_mode="forward-all",
                                           upgo=1.0, unit_credit=0.0, opd_coef=0.0, opsd_coef=0.0, bc_coef=0.0,
                                           max_grad_norm=1.0, minibatch=16, seq_len=8, pad_groups=1, epochs=1,
                                           belief=1.0), **kw})


def static(net, ref, chunks, args):
    u = GraphedUpdate(net, ref, torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5), args, torch.device("cpu"))
    mb = collate_seq(chunks, torch.device("cpu"), width=32, B=len(chunks), T=8, labels=False)
    s, _ = u._static(mb, None)
    return u, s


def ev_of(net, s) -> dict:
    return evaluate(net, s["ent"], s["type"], s["cur"], s["mask"], s["glob"], s["n_own"], s["order"], s["tgt"], s["bx"],
                    s["by"], s.get("avail"), seq=(s["B"], s["T"], s["h0"], None))


def labels(glob: torch.Tensor) -> torch.Tensor:
    p = glob[..., G - PRIV:]
    return torch.asinh(torch.cat([p[..., 0:5], p[..., 14:23]], -1))  # (the loss's scale: asinh)


def test_slices_are_the_hidden_part():
    assert fx.BELIEF_SLICES == ((0, 5), (14, 23)) and fx.BELIEF_N == 14 and PRIV == 23
    fx.set_belief(True)
    assert fx.BELIEF == 14
    fx.set_belief(False)
    assert fx.BELIEF == 0


def test_loss_and_explained_variance():
    net = make_net()
    glob = torch.rand(10, G)
    y = labels(glob)
    exact = {"belief": y.clone()}
    loss, st = belief_loss(net, exact, glob)
    assert float(loss) == 0 and float(st["belief/ev"]) == pytest.approx(1.0)
    mean = {"belief": y.mean(0, keepdim=True).expand_as(y)}  # (the labels' mean: explained variance 0)
    loss, st = belief_loss(net, mean, glob)
    assert float(st["belief/ev"]) == pytest.approx(0.0, abs=1e-5)
    assert float(loss) == pytest.approx(float(((y - y.mean(0)) ** 2).mean()), rel=1e-5)
    valid = torch.tensor([1] * 6 + [0] * 4)  # (padding steps: no loss)
    off = {"belief": torch.cat([y[:6], y[6:] + 5.0])}
    loss, _ = belief_loss(net, off, glob, valid)
    assert float(loss) == 0
    big = glob.clone()
    big[:, G - PRIV] = 8.0  # (8,000 gold banked: asinh 2.78, the loss bounded where the raw square was 64)
    loss, _ = belief_loss(net, {"belief": torch.zeros_like(y)}, big)
    assert float(loss) < 1.0


def test_trunk_share_of_the_gradient():
    rng = np.random.default_rng(0)
    chunks = make_chunks(rng)
    net = make_net()
    u, s = static(net, None, chunks, settings())
    net.train()
    for share, moved in ((0.0, False), (0.5, True)):
        net.belief_trunk.fill_(share)
        net.zero_grad(set_to_none=True)
        ev = ev_of(net, s)
        assert ev["belief"].shape == (s["glob"].shape[0], fx.BELIEF_N)
        belief_loss(net, ev, s["glob"], s["valid"])[0].backward()
        assert all(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in net.belief_head.parameters())
        trunk = [p.grad for n, p in net.named_parameters() if n.startswith(("transformer.", "mem_", "glob."))]
        assert any(g is not None and bool(g.abs().sum() > 0) for g in trunk) == moved, share


def test_update_paths_carry_the_loss():
    rng = np.random.default_rng(1)
    chunks = make_chunks(rng)
    net, ref = make_net(), make_net(belief=0, seed=1)
    for p in ref.parameters():
        p.requires_grad_(False)
    args = settings()
    u, s = static(net, ref, chunks, args)
    net.train()
    loss, out = u._loss(s, None)
    want, _ = belief_loss(net, ev_of(net, s), s["glob"], s["valid"])
    assert torch.allclose(out["belief/loss"], want, rtol=1e-5) and "belief/ev" in out
    off, out0 = GraphedUpdate(net, ref, torch.optim.Adam(net.parameters()), settings(belief=0.0),
                              torch.device("cpu"))._loss(s, None)
    assert "belief/loss" not in out0
    assert float(loss - off) == pytest.approx(float(want), rel=1e-4)  # (the weight 1: the loss its sum)
    steps = [st for c in chunks for st in c]
    before = net.belief_head[2].weight.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)
    res = ppo_update(net, ref, opt, steps, args, False, torch.device("cpu"), chunks)
    assert {"belief/loss", "belief/ev"} <= set(res) and all(np.isfinite(v) for v in res.values())
    assert float((net.belief_head[2].weight - before).abs().max()) > 0
    first = res["belief/loss"]
    for _ in range(30):  # (the head fits the batch: its error falls)
        res = ppo_update(net, ref, opt, steps, args, False, torch.device("cpu"), chunks)
    assert res["belief/loss"] < 0.5 * first
    warm = ppo_update(net, ref, opt, steps, args, True, torch.device("cpu"), chunks)  # (the value's warm-up: it too)
    assert "belief/loss" in warm
    parts = ppo_update(net, ref, opt, steps, args, False, torch.device("cpu"), chunks, measure=True, terms=True)
    assert "term belief" in parts  # (the noise meter's terms: its own)


def test_loading_with_and_without_the_head(tmp_path):
    plain = make_net(belief=0)
    torch.save({"model": plain.state_dict(), "config": plain.config}, tmp_path / "plain.pt")
    net, _ = load(tmp_path / "plain.pt")  # (a process without --belief: as it was)
    assert not getattr(net, "belief", 0) and not hasattr(net, "belief_head")
    fx.set_belief(True)
    grown, _ = load(tmp_path / "plain.pt")  # (a run with it: the head, new; the rest as saved)
    assert grown.belief == fx.BELIEF_N and grown.config["belief"] == fx.BELIEF_N
    for k, v in plain.state_dict().items():
        assert torch.equal(grown.state_dict()[k], v), k
    torch.save({"model": grown.state_dict(), "config": grown.config}, tmp_path / "grown.pt")
    fx.set_belief(False)
    again, _ = load(tmp_path / "grown.pt")  # (one trained with it, in any process: its head kept)
    assert again.belief == fx.BELIEF_N
    assert torch.equal(again.belief_head[2].weight, grown.belief_head[2].weight)
    st = trained(plain.state_dict(), grown)  # (a restart that turns it on: the network's own head)
    assert torch.equal(st["belief_head.0.weight"], grown.state_dict()["belief_head.0.weight"])
    grown.load_state_dict(st)
    slot = FullGameNet(**grown.config)  # (an actor's network: the config, the weights strictly)
    slot.load_state_dict(grown.state_dict())
    assert float(slot.belief_trunk) == 1.0 and "belief_trunk" not in grown.state_dict()  # (not saved)


def test_adam_state_by_name_for_the_new_head(tmp_path):
    old = make_net(belief=0)
    opt = torch.optim.Adam(old.parameters(), lr=1e-3)
    for p in old.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    path = tmp_path / f"{5:016d}.pt"
    save_checkpoint(path, old, opt, {}, 5, 5)
    new = make_net()
    new.load_state_dict(trained(old.state_dict(), new))
    fresh = torch.optim.Adam(new.parameters(), lr=5e-5)
    assert load_optimizer(fresh, path, "cpu", 5e-5, new)
    olds, news = dict(old.named_parameters()), dict(new.named_parameters())
    for n in ("order.2.weight", "transformer.layers.0.linear1.weight"):
        assert torch.equal(fresh.state[news[n]]["exp_avg"], opt.state[olds[n]]["exp_avg"]), n
    assert all(p not in fresh.state for p in new.belief_head.parameters())  # (the head's: from zero at its first step)


def test_every_trained_network_gets_the_trunk_share():
    """The learner's, the main exploiter's and the league exploiters' slot (a copy of the learner made at the launch,
    LeagueExploiters' slot: its buffer had kept the constructor's 1 for good; bug finder 17) get the warm-up's 0, then
    --belief-trunk; a network without the head and None are skipped."""
    import copy

    from warcraftsim.fullgame.selfplay import belief_shares
    net = make_net()
    xnet, slot = copy.deepcopy(net), copy.deepcopy(net)  # (the main exploiter, --league-exploiters' slot)
    plain = make_net(belief=0)
    args = settings(belief_trunk=0.1)
    belief_shares(args, 5, 100, net, xnet, slot, plain, None)
    assert all(float(m.belief_trunk) == 0.0 for m in (net, xnet, slot))  # (the warm-up: the head alone)
    belief_shares(args, 100, 100, net, xnet, slot, None)
    assert all(float(m.belief_trunk) == pytest.approx(0.1) for m in (net, xnet, slot))
    belief_shares(settings(belief=0.0, belief_trunk=0.1), 200, 100, net, xnet, slot)  # (--belief 0: no share)
    assert all(float(m.belief_trunk) == 0.0 for m in (net, xnet, slot))
    slot.load_state_dict(copy.deepcopy(net.state_dict()))  # (LeagueExploiters.swap_in: the buffer is not in the state)
    assert float(slot.belief_trunk) == 0.0


def test_the_main_loop_sets_the_league_exploiters_slot():
    """The learner's loop passes the league exploiters' slot to belief_shares (its only call site)."""
    import inspect

    from warcraftsim.fullgame import selfplay
    src = inspect.getsource(selfplay.main)
    calls = [line for line in src.splitlines() if "belief_shares(" in line]
    assert len(calls) == 1 and "lxs.slot" in calls[0] and "xnet" in calls[0]
    assert "belief_trunk.fill_" not in src
