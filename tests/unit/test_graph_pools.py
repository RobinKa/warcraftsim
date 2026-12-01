"""--graph-pools: CUDA graphs that never run side by side share one memory pool, on the CPU with torch.cuda's calls
stood in for. An inference network's shapes (the current network's ~30, each past snapshot slot's 6) are replayed one
after the other on that network's stream (the C++ loop's group stream, launch_round's stream per network or slot), so
they share its pool; networks run side by side, so never one another's. The learner's update graphs, its exploiters'
and the noise measurement's are all replayed from the learner's thread on its stream: one pool, captured on one stream
(the caching allocator reuses a pool's blocks only on the stream they were made on). Also: warm_inference captures the
largest shapes first (a later, smaller capture reuses the blocks), and the C++ loop's past snapshots: no network kept
beside the flat weights, and an exploiter's old versions dropped from the GPU and forgotten by the loop (loaded anew if a
game asks again). What memory each saves needs the GPU: scripts/bench_graph_memory.py."""

from __future__ import annotations

import contextlib
import itertools
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame import native_infer, selfplay
from warcraftsim.fullgame.model import FullGameNet, arch_key
from warcraftsim.fullgame.native_infer import NativeServer
from warcraftsim.fullgame.paststack import blank_rows
from warcraftsim.fullgame.selfplay import GraphedUpdate, Inference, PastNet, collate_seq, warm_inference


class FakeStream:
    def __init__(self, name: str):
        self.name = name

    def wait_stream(self, other) -> None:
        pass

    def __repr__(self) -> str:
        return f"FakeStream({self.name})"


class FakeGraph:
    def register_generator_state(self, gen) -> None:
        pass


@pytest.fixture
def cuda_calls(monkeypatch):
    """torch.cuda's graph calls stood in for -> a namespace: `captures` [(graph, pool, stream)], `pools` (the pool
    handles made), `own` (own_stream's streams)."""
    ns = types.SimpleNamespace(captures=[], pools=[], own=[], current=FakeStream("current"))
    counter = itertools.count()

    def own_stream(device, priority: int = 0):
        ns.own.append(FakeStream(f"own{len(ns.own)}"))
        return ns.own[-1]

    def pool_handle():
        ns.pools.append(("pool", next(counter)))
        return ns.pools[-1]

    @contextlib.contextmanager
    def graph(g, pool=None, stream=None, capture_error_mode="global"):
        ns.captures.append((g, pool, stream))
        yield

    monkeypatch.setattr(selfplay, "own_stream", own_stream)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", pool_handle)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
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


# ---- the inference networks -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pools", [1, 0])
def test_a_networks_graphs_share_one_pool(cuda_calls, pools):
    """pools 1: every graph of one network in that network's one pool and on its one capture stream; two networks (the
    current one and a past snapshot slot, which the loop runs side by side) never one pool. pools 0: none given (a pool
    each, as before)."""
    cpu = torch.device("cpu")
    infer = Inference(None, cpu, 8, compile_=False, thread=False, pools=pools)
    past = Inference(None, cpu, 4, compile_=False, thread=False, pools=pools)
    swap = PastNet(cpu, slots=2)
    current = small_net(0)
    slots = [swap.get("warm", small_net(1), k) for k in range(2)]
    for B, E in ((8, 12), (8, 6), (2, 12), (2, 6)):
        infer._graph(current, blank_rows(current, B, E))
    for s in slots:
        for B, E in ((4, 6), (1, 6)):
            past._graph(s, blank_rows(s, B, E))
    by_net = [cuda_calls.captures[:4], cuda_calls.captures[4:6], cuda_calls.captures[6:8]]
    if not pools:
        assert all(pool is None for _, pool, _ in cuda_calls.captures) and cuda_calls.pools == []
        return
    pools_seen = [{pool for _, pool, _ in caps} for caps in by_net]
    streams_seen = [{id(st) for _, _, st in caps} for caps in by_net]
    assert all(len(p) == 1 and None not in p for p in pools_seen)  # (one pool a network)
    assert all(len(s) == 1 for s in streams_seen)  # (captured on one stream, as sharing needs)
    assert len(set().union(*pools_seen)) == 3 and len(cuda_calls.pools) == 3  # (none shared between networks)
    assert infer.graph_pool(current) == next(iter(pools_seen[0]))  # (made once, kept)
    assert len(cuda_calls.pools) == 3


def test_warm_inference_captures_the_largest_shapes_first(monkeypatch):
    """A network's graphs share its pool: the largest first, so each later one fits in the blocks the ones before freed.
    The current network's (rows descending, then entities descending), then each architecture's slots alike; every
    shape still captured once."""
    cpu = torch.device("cpu")
    launched = []

    def launch(self, net, sts):
        launched.append((self is infer, id(net), len(sts), sts[0]["n"]))
    monkeypatch.setattr(Inference, "_launch", launch)
    infer = Inference(None, cpu, 64, compile_=False, thread=False, buckets=(8, 16, 64), entities=(32, 48, 96))
    past = Inference(None, cpu, 16, compile_=False, thread=False, buckets=(4, 16), entities=(48, 96))
    swap = PastNet(cpu, slots=2)
    current, other = small_net(0), small_net(1, layers=2)
    nets = types.SimpleNamespace(current=current, get=lambda key: {"a": other, "b": other}[key])
    warm_inference(nets, infer, past, swap, ["a", "b"])
    live = [(B, E) for mine, _, B, E in launched if mine]
    assert live == [(B, E) for B in (64, 16, 8) for E in (fx.MAX_ENT, 96, 48, 32)]
    slots = [(n, B, E) for mine, n, B, E in launched if not mine]
    per_slot = [(B, E) for B in (16, 4) for E in (fx.MAX_ENT, 96, 48)]
    groups = [slots[i:i + len(per_slot)] for i in range(0, len(slots), len(per_slot))]
    assert len(groups) == 2 * 2  # (two architectures, two slots each)
    for g in groups:
        assert len({n for n, _, _ in g}) == 1 and [(B, E) for _, B, E in g] == per_slot


def test_an_older_architecture_gets_no_more_slots_than_its_snapshots(monkeypatch):
    """A round never holds more snapshots of an architecture than the league lists (an older one's are fixed: the run's
    own snapshots and exploiter versions are the current network's): min(--infer-past-slots, its snapshots), a key
    listed twice (a league member that is also an evaluation checkpoint) counted once; the current network's
    architecture all its slots (none of its snapshots listed yet)."""
    cpu = torch.device("cpu")
    monkeypatch.setattr(Inference, "_launch", lambda self, net, sts: None)
    infer = Inference(None, cpu, 8, compile_=False, thread=False, buckets=(8,), entities=(32,))
    past = Inference(None, cpu, 4, compile_=False, thread=False, buckets=(4,), entities=(32,))
    swap = PastNet(cpu, slots=10)
    current, five, ten = small_net(0), small_net(1, layers=2), small_net(2, layers=3)
    table = {"five-a": five, "five-b": five, "ten-a": ten}
    nets = types.SimpleNamespace(current=current, get=lambda key: table[key])
    warm_inference(nets, infer, past, swap, ["five-a", "five-b", "ten-a", "five-a"], cap_slots=True)
    per_arch = {}
    for arch, slot in swap.hosts:
        per_arch.setdefault(arch, []).append(slot)
    assert {a: sorted(v) for a, v in per_arch.items()} == {arch_key(current.config): list(range(10)),
                                                          arch_key(five.config): [0, 1], arch_key(ten.config): [0]}
    # (the Python server's slot numbers are every architecture's (PastNet.slot): all warmed there, as before)
    swap2 = PastNet(cpu, slots=10)
    warm_inference(nets, infer, past, swap2, ["five-a", "five-b", "ten-a"])
    assert len(swap2.hosts) == 3 * 10
    assert "cap_slots=True" in open(native_infer.__file__).read()


def test_past_rows_flag():
    """--infer-past-rows: empty, as before (4, 16); its largest the most rows a call takes."""
    assert selfplay.past_rows("") == (4, 16) == selfplay.past_rows(None)
    assert selfplay.past_rows("4") == (4,) and selfplay.past_rows([16, 2, 4]) == (2, 4, 16)
    with pytest.raises(ValueError):
        selfplay.past_rows("0,4")
    src = open(selfplay.__file__).read()
    assert "(past, past.max_batch)" in src  # (launch_round cuts a snapshot's rows by the largest)
    nsrc = open(native_infer.__file__).read()
    assert "loop.add_slot(a, self.past.max_batch," in nsrc and "buckets=prows" in nsrc


# ---- the learner's updates --------------------------------------------------------------------------------------------

def make_update(graph_pools: int = 1, share=None, seed: int = 0) -> GraphedUpdate:
    torch.manual_seed(seed)
    net = FullGameNet(n_types=20, n_cur=10, n_orders=30, G=30, d=32, layers=1, memory=True, dropout=0.0)
    net.allowed[:] = True
    net.order_kind[10:20] = fx.UNIT
    net.order_kind[20:] = fx.POINT
    args = types.SimpleNamespace(bf16=0, clip=0.2, vf_coef=0.5, ent_coef=0.01, ref_kl=0.0, ref_kl_mode="forward-all",
                                 upgo=1.0, unit_credit=0.0, opd_coef=0.0, opsd_coef=0.0, bc_coef=0.0, max_grad_norm=1.0,
                                 minibatch=16, seq_len=8, pad_groups=1, graph_pools=graph_pools)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)
    return GraphedUpdate(net, None, opt, args, torch.device("cuda"), share=share)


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


@pytest.fixture
def cpu_update(cuda_calls, monkeypatch):
    """GraphedUpdate made for "cuda" (its pools), its tensors on the CPU (torch.zeros/ones' device ignored)."""
    real_zeros, real_ones = torch.zeros, torch.ones

    def cpu_only(fn):
        return lambda *a, device=None, **k: fn(*a, **k)
    monkeypatch.setattr(torch, "zeros", cpu_only(real_zeros))
    monkeypatch.setattr(torch, "ones", cpu_only(real_ones))
    yield cuda_calls
    monkeypatch.setattr(torch, "zeros", real_zeros)
    monkeypatch.setattr(torch, "ones", real_ones)


def test_exploiters_updates_share_the_main_updates_pool_and_stream(cpu_update):
    """--graph-pools 1: the exploiter's and the league exploiters' updaters (share=the main one) capture into the main
    update's pool, on its capture stream; the noise measurement into the same pool. Without `share`: their own, as
    before."""
    main = make_update()
    xs = make_update(share=main, seed=1)
    lx = make_update(share=main, seed=2)
    assert main.pool is not None and xs.pool == main.pool == lx.pool and main.mpool == main.pool
    assert len(cpu_update.pools) == 1  # (the main one's alone)
    assert xs.capture_stream() is main.capture_stream() is lx.capture_stream()
    assert len(cpu_update.own) == 1
    alone = make_update(seed=3)
    assert alone.pool != main.pool and alone.capture_stream() is not main.capture_stream()


def test_graph_pools_0_keeps_a_pool_each(cpu_update):
    main = make_update(graph_pools=0)
    assert main.mpool != main.pool and len(cpu_update.pools) == 2


def test_shared_updaters_capture_into_one_pool_on_one_stream(cpu_update, monkeypatch):
    """The captures themselves (warm-ups run eagerly on the CPU): the main update's two widths, its noise measurement's
    and the exploiter's, all with the main pool and stream."""
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: cpu_update.current)
    rng = np.random.default_rng(0)
    main = make_update()
    xs = make_update(share=main, seed=1)
    for u in (main, xs):  # (their tensors made for "cuda": on the CPU here)
        u.device = torch.device("cpu")
    mb = update_batch(rng)
    main._capture(("a",), mb, None)
    main._capture(("b",), mb, None)
    main._capture_grad(("a",), mb, None)
    xs._capture(("a",), mb, None)
    assert [pool for _, pool, _ in cpu_update.captures] == [main.pool] * 4
    assert len({id(st) for _, _, st in cpu_update.captures}) == 1


# ---- the C++ loop's past snapshots ------------------------------------------------------------------------------------

def server(tmp_path: Path, nets: dict, keep: int = 2):
    """A NativeServer's snapshot side alone (no loop, no GPU): its networks from `nets` (key -> network), counting loads."""
    ns = NativeServer.__new__(NativeServer)
    loads = []

    def get(key):
        loads.append(key)
        ns.nets.snapshots[key] = nets[key]
        return nets[key]
    ns.nets = types.SimpleNamespace(snapshots={}, get=get)
    ns.cfg = {"run_dir": str(tmp_path)}
    ns.device = torch.device("cpu")
    ns.kept = {}
    ns.swap = PastNet(torch.device("cpu"))  # (packs the snapshots as its slots hold them: one fp32 flat, no plan)
    ns.keep_gpu = keep
    ns.arch_ids = {arch_key(next(iter(nets.values())).config): 0}
    return ns, loads


def test_a_packed_snapshot_keeps_no_network(tmp_path):
    """The loop copies from the flat weights: the network loaded for them is not kept beside them (Nets' cache popped);
    the places handed to the loop are the flat's and the buffers'."""
    net = small_net(0)
    ns, loads = server(tmp_path, {"a": net})
    arch, places, forget = ns._snapshot("a")
    assert arch == 0 and forget == [] and ns.nets.snapshots == {}
    (flat,), buffers, _ = ns.kept["a"]
    assert places[0] == (flat.data_ptr(), flat.numel() * flat.element_size())
    assert [p for p, _ in places[1:]] == [b.data_ptr() for b in net.buffers()]
    offsets, total = selfplay.flat_layout(list(net.parameters()))
    for p, at in zip(net.parameters(), offsets):  # (the weights as the slots lay them out)
        assert torch.equal(flat[at:at + p.numel()], p.detach().reshape(-1))
    ns._snapshot("a")
    assert loads == ["a"]  # (packed once)


def test_old_exploiter_versions_dropped_and_forgotten(tmp_path):
    """Past the newest `keep` versions of an exploiter, the weights are dropped and their keys handed to the loop to
    forget; league members never; a forgotten version a game asks for again is loaded anew (and not forgotten in the
    same call)."""
    vers = [str(tmp_path / "exploiter" / f"{v:08d}.pt") for v in (8, 16, 24, 32)]
    member = str(tmp_path / "checkpoints" / "0000000000001000.pt")
    nets = {k: small_net(i) for i, k in enumerate([member, *vers])}
    ns, loads = server(tmp_path, nets, keep=2)
    assert ns._snapshot(member)[2] == []
    assert ns._snapshot(vers[0])[2] == [] and ns._snapshot(vers[1])[2] == []
    assert ns._snapshot(vers[2])[2] == [vers[0]]
    assert ns._snapshot(vers[3])[2] == [vers[1]]
    assert set(ns.kept) == {member, vers[2], vers[3]}
    arch, places, forget = ns._snapshot(vers[0])  # (a long game's old version: loaded again)
    assert loads.count(vers[0]) == 2 and forget == [] and vers[0] in ns.kept
    assert places[0][0] == ns.kept[vers[0]][0][0].data_ptr()
    assert ns._snapshot(vers[3])[2] == [vers[0]]  # (dropped at the next snapshot's call)


def test_the_loop_forgets_what_python_dropped():
    """csrc/infer_loop.cpp: the callback's third item, the keys dropped, erased from the loop's snapshots (not the key
    it asked for): a later request loads anew instead of copying from freed memory. (The C++ needs the GPU to run.)"""
    src = (Path(native_infer.__file__).with_name("csrc") / "infer_loop.cpp").read_text()
    body = src[src.index("Snapshot* snapshot(const std::string& key)"):]
    body = body[:body.index("void reload()")]
    assert "t.size() > 2" in body and "snapshots_.erase(gone)" in body and "gone != key" in body
    assert body.index("snapshots_.erase(gone)") < body.index("return &(snapshots_[key] = std::move(s));")


def test_keep_on_gpu_below_the_files_kept():
    """A forgotten version is loaded again from its file: the files keep more versions than the GPU."""
    assert 1 <= native_infer.KEEP_ON_GPU < native_infer.KEEP_VERSIONS
