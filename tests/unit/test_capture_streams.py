"""Every CUDA graph owner captures on a stream of its own (selfplay.own_stream), on the CPU with torch.cuda's calls
stood in for: the inference networks (the current one and each architecture's past snapshot slots: 34 of them, more than
torch's pool of 32), the learner's update and its noise measurement, a past snapshots' stack; each warms up on the
stream it captures on; none takes a stream from torch's pool (torch.cuda.Stream) or torch.cuda.graph's default capture
stream. Why: a graph keeps the cuBLAS workspace of its capture stream (torch's, per handle and stream), and the pool
hands its first stream out again as its 33rd: with a third architecture's slots (a grown network's league) the
learner's update was captured on the current network's stream (fgself-278..280's NaNs, 282's deadlock) and the Python
server's streams wrapped mid-run (283's illegal memory access). The streams themselves (cuda.bindings) need the GPU: not
made here."""

from __future__ import annotations

import contextlib
import types

import numpy as np
import pytest
import torch

from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame import selfplay
from warcraftsim.fullgame.model import FullGameNet, arch_key
from warcraftsim.fullgame.paststack import PastStack, blank_rows
from warcraftsim.fullgame.selfplay import GraphedUpdate, Inference, PastNet, collate_seq


class FakeStream:
    """A stream as the code under test uses one (wait_stream), with a name."""

    def __init__(self, name: str):
        self.name = name
        self.waited: list = []

    def wait_stream(self, other) -> None:
        self.waited.append(other)

    def __repr__(self) -> str:
        return f"FakeStream({self.name})"


class FakeGraph:
    def register_generator_state(self, gen) -> None:
        pass


@pytest.fixture
def cuda_calls(monkeypatch):
    """torch.cuda's stream, graph and sync calls stood in for; own_stream's streams counted. -> a namespace: `active`
    (the stream stack), `captures` [(graph, stream)], `own` (the streams own_stream made)."""
    ns = types.SimpleNamespace(active=[], captures=[], own=[], current=FakeStream("current"))

    def own_stream(device, priority: int = 0):
        ns.own.append(FakeStream(f"own{len(ns.own)}"))
        return ns.own[-1]

    @contextlib.contextmanager
    def stream(s):
        ns.active.append(s)
        try:
            yield
        finally:
            ns.active.pop()

    @contextlib.contextmanager
    def graph(g, pool=None, stream=None, capture_error_mode="global"):
        assert stream is not None, "captured on torch.cuda.graph's default capture stream (torch's pool's)"
        ns.captures.append((g, stream))
        ns.active.append(stream)
        try:
            yield
        finally:
            ns.active.pop()

    def pool_stream(*a, **k):
        raise AssertionError("a stream from torch's pool (torch.cuda.Stream)")

    monkeypatch.setattr(selfplay, "own_stream", own_stream)
    monkeypatch.setattr(torch.cuda, "Stream", pool_stream)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: ns.current)
    return ns


def small_net(seed: int, layers: int = 1, ff: int = 0) -> FullGameNet:
    torch.manual_seed(seed)
    net = FullGameNet(n_types=7, n_cur=5, n_orders=9, G=12, d=16, heads=2, layers=layers, memory=True, ff=ff).eval()
    net.allowed[:] = True
    return net


def test_own_stream_never_hands_a_stream_out_twice(monkeypatch):
    """40 streams, 40 handles (torch's pool would have given its first again as its 33rd), each kept for good."""
    made = iter(range(1000, 2000))
    wrapped = []
    monkeypatch.setattr(selfplay, "OWN_STREAMS", [])
    monkeypatch.setattr(selfplay, "_new_stream", lambda device, priority: next(made))
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device: wrapped.append((handle, device)) or handle)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: pytest.fail("a stream from torch's pool"))
    got = [selfplay.own_stream(torch.device("cuda", 0)) for _ in range(40)]
    assert len(set(got)) == 40
    # (kept, never destroyed: a graph's reset frees its capture stream's workspace by the stream's handle)
    assert selfplay.OWN_STREAMS == got
    assert all(d == torch.device("cuda", 0) for _, d in wrapped)


def test_own_stream_falls_back_to_the_pool_and_says_so_once(monkeypatch, capsys):
    def fail(device, priority):
        raise RuntimeError("cuda.bindings is not available")
    pool = []
    monkeypatch.setattr(selfplay, "OWN_STREAMS", [])
    monkeypatch.setattr(selfplay, "_POOL_FALLBACK", [])
    monkeypatch.setattr(selfplay, "_new_stream", fail)
    monkeypatch.setattr(torch.cuda, "Stream",
                        lambda device=None, priority=0: pool.append((device, priority)) or len(pool))
    assert [selfplay.own_stream("cuda", priority=-1) for _ in range(3)] == [1, 2, 3]
    assert pool == [(torch.device("cuda"), -1)] * 3 and selfplay.OWN_STREAMS == []
    assert capsys.readouterr().out.count("torch's pool's streams (RuntimeError: cuda.bindings is not available)") == 1


def test_inference_networks_capture_on_their_own_streams(cuda_calls, monkeypatch):
    """The current network and three architectures' past snapshot slots (11 each: 34 networks, past torch's pool of 32):
    each network's graphs all on one stream of its own, its first calls on it too, every network's another."""
    calls = []  # (network, the stream active at the call)
    real_fn = Inference._fn

    def fn(self, net):
        f = real_fn(self, net)
        return lambda x: calls.append((net, cuda_calls.active[-1] if cuda_calls.active else None)) or f(x)
    monkeypatch.setattr(Inference, "_fn", fn)
    cpu = torch.device("cpu")
    infer = Inference(None, cpu, 8, compile_=False, thread=False)
    past = Inference(None, cpu, 4, compile_=False, thread=False)
    swap = PastNet(cpu, slots=11)
    # (as fgself-282's: a widened current network, its architecture's slots, and two older architectures' slots)
    current = small_net(0, layers=1, ff=32)
    archs = [small_net(3, layers=1, ff=32), small_net(1, layers=1), small_net(2, layers=2)]
    assert len({arch_key(n.config) for n in archs}) == 3 and arch_key(current.config) == arch_key(archs[0].config)
    owners = [current]
    for B, E in ((2, 6), (4, 8)):
        infer._graph(current, blank_rows(current, B, E))
    for k, src in enumerate(archs):
        for s in range(swap.slots):
            slot_net = swap.get(f"warm:{k}", src, s)
            owners.append(slot_net)
            for B, E in ((1, 6), (4, 6)):
                past._graph(slot_net, blank_rows(slot_net, B, E))
    assert len(set(map(id, owners))) == 34
    streams = {}
    for g, st in cuda_calls.captures:
        assert st in cuda_calls.own
    for net, st in calls:
        streams.setdefault(id(net), set()).add(st)
    assert len(streams) == 34 and all(len(v) == 1 for v in streams.values())  # (warm-ups and captures: one stream each)
    assert len({next(iter(v)) for v in streams.values()}) == 34  # (no two networks share one)
    assert len(cuda_calls.own) == 34  # (one each, made once: the second shape reused it)
    assert len(cuda_calls.captures) == 2 + 3 * 11 * 2
    assert all(any(w is cuda_calls.current for w in s.waited) for s in cuda_calls.own)  # (after the input's copy)


def make_update():
    torch.manual_seed(0)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=32, layers=1, memory=True, dropout=0.0)
    net.allowed[:] = True
    net.order_kind[10:20] = fx.UNIT
    net.order_kind[20:] = fx.POINT
    args = types.SimpleNamespace(bf16=0, clip=0.2, vf_coef=0.5, ent_coef=0.01, ref_kl=0.0, ref_kl_mode="forward-all",
                                 upgo=1.0, unit_credit=0.0, opd_coef=0.0, opsd_coef=0.0, bc_coef=0.0, max_grad_norm=1.0,
                                 minibatch=16, seq_len=8, pad_groups=1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)
    return GraphedUpdate(net, None, opt, args, torch.device("cpu"))


def update_batch(rng) -> dict:
    out = []
    for t in range(16):
        n = int(rng.integers(3, 20))
        o = int(rng.integers(1, min(n, 6)))
        out.append({"ent": rng.normal(size=(n, fx.F)).astype(np.float16),
                    "type": rng.integers(0, 20, n).astype(np.int16),
                    "cur": rng.integers(0, 10, n).astype(np.int16), "glob": rng.normal(size=30).astype(np.float32),
                    "n": n, "n_own": o, "logp": (rng.normal(size=o) * 0.1 - 1).astype(np.float32),
                    "adv": float(rng.normal()), "ret": float(rng.normal()), "avail": None,
                    "order": rng.integers(0, 30, o).astype(np.int16), "tgt": rng.integers(0, n, o).astype(np.int16),
                    "bx": rng.integers(0, 50, o).astype(np.int16), "by": rng.integers(0, 50, o).astype(np.int16),
                    "uadv": float(rng.normal()), "h": rng.normal(size=32).astype(np.float32)})
    chunks = [out[a:a + 8] for a in range(0, 16, 8)]
    return collate_seq(chunks, torch.device("cpu"), width=32, B=len(chunks), T=8)


def test_learner_update_captures_on_its_own_stream(cuda_calls, monkeypatch):
    """The update's graphs and the noise measurement's, warm-ups and captures, on the updater's own stream (made once);
    the exploiter's updater another; none on torch.cuda.graph's default capture stream."""
    rng = np.random.default_rng(0)
    main, exploiter = make_update(), make_update()
    where = []
    for u in (main, exploiter):
        for name in ("_step", "_backward"):
            real = getattr(u, name)
            monkeypatch.setattr(u, name,
                                lambda s, b, real=real, u=u: where.append((u, cuda_calls.active[-1])) or real(s, b))
    mb = update_batch(rng)
    main._capture(("a",), mb, None)
    main._capture(("b",), mb, None)
    main._capture_grad(("a",), mb, None)
    exploiter._capture(("a",), mb, None)
    assert len(cuda_calls.own) == 2
    mine, theirs = main.capture_stream(), exploiter.capture_stream()
    assert mine is not theirs and {mine, theirs} == set(cuda_calls.own)
    assert [st for _, st in cuda_calls.captures] == [mine, mine, mine, theirs]
    assert where and all(st is (mine if u is main else theirs) for u, st in where)
    assert {u for u, _ in where} == {main, exploiter}
    assert len(cuda_calls.own) == 2  # (capture_stream: the same one each time)


def test_past_stack_warms_up_and_captures_on_its_stream(cuda_calls, monkeypatch):
    """A stack's graphs: its first calls and its captures on its own stream (on the GPU own_stream's)."""
    fx_inputs = fx.INPUTS
    fx.set_inputs(2)
    try:
        src = small_net(4)
        ps = PastStack(src, 2, "cpu", rows=(1,), entities=(6,))
        ps.stream = FakeStream("stack")  # (as on the GPU: PastStack makes it with own_stream there)
        seen = []
        real = ps.call
        monkeypatch.setattr(ps, "call", lambda x, noise=None: seen.append(cuda_calls.active[-1]) or real(x, noise))
        ps.graph(1, 6)
        assert seen == [ps.stream] * 3
        assert [st for _, st in cuda_calls.captures] == [ps.stream]
        assert any(w is cuda_calls.current for w in ps.stream.waited)
    finally:
        fx.set_inputs(fx_inputs)
