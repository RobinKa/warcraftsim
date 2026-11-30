"""selfplay --nan-dump and scripts/nan_replay.py: a non-finite update's batch and starting state saved, and replayed on the
CPU to the minibatch and the cause (a bad row from the games; PPO's ratio overflowing, exp past 88.7, whose 0 * inf in
the value warm-up is NaN)."""

from __future__ import annotations

import importlib.util
import os
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame import selfplay as sp
from warcraftsim.fullgame.model import FullGameNet

_spec = importlib.util.spec_from_file_location("nan_replay", Path(__file__).parents[2] / "scripts" / "nan_replay.py")
nr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nr)


@pytest.fixture
def fx_state():
    """The features' settings put back after the test (the replay sets the process up as the dump's run)."""
    saved = {k: v for k, v in vars(fx).items() if k.isupper() and not callable(v)}
    env = {k: v for k, v in os.environ.items() if k.startswith("WARCRAFTSIM_")}
    globs = (sp.REF_KL_UNITS, sp.TEACH_POINT, sp.TEACH_FLOOR, sp.TEACH_FLOOR_LESSONS, sp.TEACH_FLOOR_PLACE,
             sp.TEACH_FLOOR_POINTER)
    yield
    vars(fx).update(saved)
    for k in [k for k in os.environ if k.startswith("WARCRAFTSIM_")]:
        os.environ.pop(k)
    os.environ.update(env)
    (sp.REF_KL_UNITS, sp.TEACH_POINT, sp.TEACH_FLOOR, sp.TEACH_FLOOR_LESSONS, sp.TEACH_FLOOR_PLACE,
     sp.TEACH_FLOOR_POINTER) = globs


def run_args(**kw):
    return types.SimpleNamespace(**{**dict(
        bf16=0, clip=0.2, vf_coef=0.5, ent_coef=0.0, ref_kl=0.01, ref_kl_mode="forward-all", ref_kl_units="all", upgo=1.0,
        unit_credit=0.0, opd_coef=0.0, opsd_coef=0.0, bc_coef=0.0, max_grad_norm=1.0, minibatch=16, seq_len=8,
        pad_groups=1, epochs=1, lr=3e-5, update_widths="", update_fuse="", update_grad_fuse=0, teach_floor=0.0,
        teach_floor_orders="", teach_floor_place=0.0, teach_floor_pointer=0.0, teach_point=0.5, label_w=1.0), **kw})


def chunks(rng, net: FullGameNet, n_chunks: int = 4, T: int = 16) -> list:
    """Game sides' steps as the learner gets them, acted by the network itself (its own log-probabilities)."""
    out = []
    for _ in range(n_chunks):
        steps, h = [], None
        for _t in range(T):
            n = int(rng.integers(4, 20))
            o = int(rng.integers(1, min(n, 5)))
            ent = (rng.normal(size=(1, n, fx.F)) * 0.5).astype(np.float32)
            typ, cur = rng.integers(0, 20, (1, n)), rng.integers(0, 10, (1, n))
            glob = rng.normal(size=(1, 30)).astype(np.float32)
            with torch.no_grad():
                a = sp.act(net, torch.from_numpy(ent), torch.from_numpy(typ), torch.from_numpy(cur),
                           torch.ones(1, n, dtype=torch.bool), torch.from_numpy(glob), torch.tensor([o]),
                           h=None if h is None else torch.from_numpy(h)[None])
            steps.append({"ent": ent[0].astype(np.float16), "type": typ[0].astype(np.int16), "cur": cur[0].astype(np.int16),
                          "glob": glob[0], "n": n, "n_own": o, "avail": None, "adv": float(rng.normal()),
                          "ret": float(rng.normal() * 0.1), "uadv": float(rng.normal()), "value": float(a["value"][0]),
                          "h": h if h is not None else np.zeros(net.config["d"], np.float32),
                          "logp": a["logp"][0, :o].numpy(),
                          **{k: a[k][0, :o].numpy().astype(np.int16) for k in ("order", "tgt", "bx", "by")}})
            h = a["h"][0].numpy()
        out.append(steps)
    return out


def dump(tmp_path, chunks_, warmup=True) -> tuple[Path, FullGameNet]:
    torch.manual_seed(0)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=32, layers=2, memory=True).eval()
    net.allowed[:] = True
    ref = FullGameNet(**net.config).eval()
    ref.allowed[:] = True
    opt = torch.optim.Adam(net.parameters(), lr=3e-5, eps=1e-5)
    c = chunks_(net)
    path = sp.save_nan_dump(tmp_path / "nan-dump.pt", sp.nan_start(net, opt), net, ref, {}, run_args(), c, warmup, 4,
                            {"loss/policy": float("nan"), "grad_norm": float("nan")})
    return path, net


def test_non_finite_names_the_losses():
    assert sp.non_finite({"loss/policy": float("nan"), "loss/value": 0.1, "grad_norm": float("inf"),
                          "act_ema/distance": float("nan")}) == ["loss/policy", "grad_norm"]


def test_a_clean_batch_replays_finite(tmp_path, fx_state):
    rng = np.random.default_rng(0)
    path, _ = dump(tmp_path, lambda net: chunks(rng, net))
    got = nr.replay(path, out=lambda *_: None)
    assert got["bad_at_start"] == [] and got["first_bad_step"] is None
    assert all(n_bad == 0 for n_bad, _, _ in got["numbers"].values())


def test_a_bad_row_is_found_in_the_batch_and_at_the_start(tmp_path, fx_state):
    rng = np.random.default_rng(0)

    def bad(net):
        c = chunks(rng, net)
        c[2][5]["ent"][1, 3] = np.float16(np.inf)  # (a feature past float16's 65504 in the learner's rows)
        return c
    path, _ = dump(tmp_path, bad)
    got = nr.replay(path, out=lambda *_: None)
    assert got["numbers"]["ent"][0] == 1 and len(got["bad_at_start"]) == 1
    assert got["first_bad_step"] is not None and "ent" in got["describe"]["inputs not finite"]


def test_ratio_overflow_in_the_warm_up_is_named(tmp_path, fx_state):
    """A behaviour log-probability 100 below the learner's: exp(log-ratio) is inf, and the value warm-up's 0 * inf NaN."""
    rng = np.random.default_rng(1)

    def low(net):
        c = chunks(rng, net)
        for st in c[1]:
            st["logp"] = st["logp"] - 100.0
            st["adv"] = -abs(st["adv"]) - 1.0
        return c
    path, _ = dump(tmp_path, low)
    got = nr.replay(path, out=lambda *_: None)
    assert got["numbers"]["logp"][0] == 0  # (every number finite: the batch itself looks clean)
    assert got["bad_at_start"] and got["first_bad_step"] is not None
    assert got["describe"]["log-ratio largest"] > 88.7 and not got["describe"]["outputs not finite"]


def test_restore_puts_back_the_last_finite_state():
    """After a NaN update the network and Adam go back to the update's start (a weight that had no Adam state: none
    again), so the stop's checkpoint and Adam file are finite, a resume's start."""
    torch.manual_seed(0)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=32, layers=1, memory=True)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)
    net.value_head[-1].bias.sum().backward()
    opt.step()  # (the value head's last bias has a state, the rest none)
    start = sp.nan_start(net, opt)
    for p in net.parameters():
        p.grad = torch.full_like(p, float("nan"))
    opt.step()
    assert not torch.isfinite(net.value_head[-1].bias).all() and len(opt.state) == len(list(net.parameters()))
    sp.nan_restore(net, opt, start)
    assert all(torch.equal(v, start[0][k]) for k, v in net.state_dict().items())
    assert list(opt.state) == [net.value_head[-1].bias]
    assert all(torch.isfinite(v).all() for v in opt.state[net.value_head[-1].bias].values() if torch.is_tensor(v))
