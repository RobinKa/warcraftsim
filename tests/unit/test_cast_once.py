"""--infer-bf16-weights (castonce.py), on the CPU under bf16 autocast (the MHA fast path off, as CUDA's autocast turns it
off): the weights kept as bf16 are the matrix multiplies' (not the biases, norms, embeddings or the fp32 heads); a call
with them answers bit for bit as with fp32 weights, eager and compiled (inductor); a reload into them gives what autocast
gives the new weights; a past snapshot slot with a bf16 flat (PastNet, the C++ loop's byte copies of pack()'s flats into
dst()'s places) answers as the snapshot itself; the self-check refuses a plan that changes the answers. On the GPU:
scripts/bench_speed10.py past --bf16-weights (the captured graphs bit for bit, and their speed)."""

from __future__ import annotations

import copy
import ctypes
import types

import numpy as np
import pytest
import torch

from warcraftsim.fullgame import castonce
from warcraftsim.fullgame import features as fx
from warcraftsim.fullgame.model import FullGameNet, arch_key
from warcraftsim.fullgame.native_infer import NativeServer
from warcraftsim.fullgame.paststack import blank_rows, pack_rows
from warcraftsim.fullgame.selfplay import Inference, PastNet, flat_layout, pack_flat, packed_call

T, C, G, D = 20, 30, 30, 32


@pytest.fixture(autouse=True)
def gpu_like():
    """Hero features in the entities (features.set_inputs 2), and the encoder layers' fused fast path off: CUDA's autocast
    turns it off (TransformerEncoderLayer: "autocast is enabled"), the CPU's does not. Put back after."""
    was, fast = fx.INPUTS, torch.backends.mha.get_fastpath_enabled()
    fx.set_inputs(2)
    torch.backends.mha.set_fastpath_enabled(False)
    yield
    torch.backends.mha.set_fastpath_enabled(fast)
    fx.set_inputs(was)


def _net(seed: int, memory: bool = True, layers: int = 2) -> FullGameNet:
    torch.manual_seed(seed)
    net = FullGameNet(n_types=T, n_cur=10, n_orders=C, G=G, d=D, layers=layers, memory=memory, bins=40).eval()
    with torch.no_grad():
        net.allowed.copy_(torch.rand(T, C, generator=torch.Generator().manual_seed(seed)) < 0.7)
        for p in net.parameters():  # (biases and norms away from their 0 and 1: their rounding would show)
            p.add_(0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(seed + p.numel())))
    return net


def _rows(net: FullGameNet, seed: int, E: int = 24, n_rows: int = 5) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    steps = [{"n": int(n), "n_own": int(rng.integers(0, n + 1)), "ent": rng.random((n, fx.F)).astype(np.float32),
              "type": rng.integers(0, T, n), "cur": rng.integers(0, 10, n), "glob": rng.normal(size=G).astype(np.float32),
              "avail": rng.random(C) < 0.8, "h": rng.normal(size=D).astype(np.float32) if net.memory else None,
              "shared_noise": bool(k % 2)} for k, n in enumerate(rng.integers(2, E + 1, n_rows))]
    x = blank_rows(net, n_rows, E)
    pack_rows(net, x, steps, E)
    return x


def _call(x, mixed: bool = True, seed: int = 3):
    def call(m):
        c = m.config
        return packed_call(m, x, c["G"], c["n_orders"], c["d"] if m.memory else 0, True,
                           torch.Generator().manual_seed(seed), False, mixed)
    return call


def _twin(net, names):
    twin = copy.deepcopy(net)
    castonce.to_bf16(twin, names)
    return twin


@pytest.mark.parametrize("mixed", [True, False])
def test_the_matrix_multiplies_weights_are_kept(mixed):
    """bf16-mixed: the trunk's weight matrices (the encoders, the attention's in- and out-projections, the feed-forward
    layers, the memory core's), none of the biases, norms, embeddings or the heads (fp32 there); bf16: the heads'
    weight matrices too."""
    net = _net(0)
    names = castonce.autocast_bf16(net, _call(_rows(net, 0), mixed))
    trunk = {"ent.weight", "glob.0.weight", "glob.2.weight", "mem_in.weight", "mem_out.weight"} | {
        f"transformer.layers.{i}.{w}" for i in range(2)
        for w in ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "linear1.weight", "linear2.weight")}
    assert trunk <= set(names)
    assert not any(n.endswith("bias") or "norm" in n or "emb" in n for n in names)
    heads = {n for n in names if n.startswith(("order.", "cond.", "query.", "key.", "point_", "value_head."))}
    assert (heads == set()) if mixed else heads
    assert set(names) - heads == trunk


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("memory", [True, False])
def test_bf16_weights_answer_bit_for_bit(mixed, memory):
    """The same answers (orders, targets, points, log-probabilities, value, entropy, memory) bit for bit on new rows."""
    net = _net(1, memory)
    names, note = castonce.plan(net, _call(_rows(net, 1), mixed))
    assert names and "bit for bit" in note
    twin = _twin(net, names)
    assert all(twin.get_parameter(n).dtype == torch.bfloat16 for n in names)
    for seed in range(4):
        call = _call(_rows(net, 10 + seed, E=int(8 + 6 * seed)), mixed, seed)
        assert castonce.same_bits(call(net), call(twin))


def test_compiled_bit_for_bit():
    """Compiled as the server compiles its calls (torch.compile, inductor; its random numbers as eager's here), fp32
    weights and the kept bf16 ones give the same answers bit for bit. A bias kept as bf16 too would not: inductor adds a
    bias inside a fused kernel without rounding its cast (why autocast_bf16 leaves biases out)."""
    import torch._inductor.config as ic
    net = _net(2)
    x = _rows(net, 2)
    names, _ = castonce.plan(net, _call(x))
    biases = [n for n, _ in net.named_parameters() if n.endswith("bias") and n.replace("bias", "weight") in names]
    gen = torch.Generator()

    def compiled(m):
        c = m.config
        return torch.compile(lambda xx: packed_call(m, xx, c["G"], c["n_orders"], c["d"], True, gen, False, True),
                             dynamic=False)
    was = ic.fallback_random
    ic.fallback_random = True
    try:
        outs = []
        for m in (net, _twin(net, names), _twin(net, names + biases)):
            gen.manual_seed(5)
            with torch.no_grad():
                outs.append(compiled(m)(x))
    finally:
        ic.fallback_random = was
    assert castonce.same_bits(outs[0], outs[1])
    assert not castonce.same_bits(outs[0], outs[2])


def test_a_plan_that_changes_the_answers_is_refused(monkeypatch):
    """The self-check: a parameter read in fp32 (a layer norm's) made bf16 changes or breaks the call; plan() then keeps
    none and says why. A call that is not deterministic keeps none either."""
    net = _net(3)
    call = _call(_rows(net, 3))
    names = castonce.autocast_bf16(net, call)
    bad = names + ["transformer.layers.0.norm1.weight"]
    with pytest.raises(RuntimeError):
        call(_twin(net, bad))  # (the CPU's layer norm refuses mixed dtypes; CUDA's would round)
    monkeypatch.setattr(castonce, "autocast_bf16", lambda n, c: ["value_head.0.weight"])  # (fp32 in mixed: changes)
    got, note = castonce.plan(net, call)
    assert got == [] and ("differ" in note or "fails" in note)
    calls = iter(range(100))
    got, note = castonce.plan(net, lambda m: torch.full((2,), float(next(calls))))
    assert got == [] and "deterministic" in note


def test_a_reload_into_bf16_weights_is_autocasts_cast():
    """The current network's reload (Nets: load_state_dict of new fp32 weights into it): the bf16 parameters take the
    new weights rounded as autocast rounds them; the answers are those of an fp32 network with the new weights."""
    net = _net(4)
    call = _call(_rows(net, 4))
    names, _ = castonce.plan(net, call)
    live = _twin(net, names)
    new = {k: v + 0.01 * torch.randn_like(v) if v.is_floating_point() else v for k, v in _net(5).state_dict().items()}
    fresh = _net(4)
    fresh.load_state_dict(new)
    live.load_state_dict(new)
    for n in names:
        assert live.get_parameter(n).dtype == torch.bfloat16
        assert torch.equal(live.get_parameter(n), new[n].to(torch.bfloat16))
    assert castonce.same_bits(call(fresh), call(live))


def _planner(mixed: bool = True):
    def planner(net):
        return castonce.plan(net, _call(_rows(net, 99), mixed))[0]
    return planner


def test_a_slot_with_a_bf16_flat_answers_as_the_snapshot():
    """PastNet with a planner: a slot's planned weights are views of its bf16 flat, the rest of its fp32 flat (only
    theirs: smaller than before), and a snapshot swapped in (the Python copy) answers as the snapshot itself bit for bit,
    back and forth."""
    a, b = _net(6), _net(7)
    swap = PastNet(torch.device("cpu"), slots=1, planner=_planner())
    arch = arch_key(a.config)
    for key, src in [("a", a), ("b", b), ("a", a), ("b", b)]:
        slot = swap.get(key, src, 0)
        assert slot._past_slot and slot is not src
        call = _call(_rows(src, 20 + len(key)))
        assert castonce.same_bits(call(slot), call(src))
    names = swap.plans[arch]
    assert names and all(slot.get_parameter(n).dtype == torch.bfloat16 for n in names)
    net, mine, _, _ = swap.hosts[(arch, 0)]
    half = swap.halves[(arch, 0)]
    assert mine.numel() < flat_layout(list(a.parameters()))[1] and half.dtype == torch.bfloat16
    for n in names:  # (each a view of the bf16 flat at a 512-byte boundary)
        p = net.get_parameter(n)
        assert p.untyped_storage().data_ptr() == half.untyped_storage().data_ptr()
        assert (p.data_ptr() - half.data_ptr()) % 512 == 0


def test_without_a_planner_a_slot_is_as_before():
    """No planner (the flag off): one fp32 flat with every parameter as pack_flat lays them out, no bf16 flat, the
    snapshot's pack() that flat."""
    a = _net(8)
    swap = PastNet(torch.device("cpu"), slots=1)
    slot = swap.get("a", a, 0)
    arch = arch_key(a.config)
    assert swap.plans[arch] == () and not swap.halves
    assert all(p.dtype == torch.float32 for p in slot.parameters())
    (flat,) = swap.pack(a)
    assert torch.equal(flat, pack_flat(a.parameters()))
    assert torch.equal(swap.hosts[(arch, 0)][1], flat)
    assert [n for _, n in swap.dst(arch, 0)][0] == flat.numel() * 4


def test_the_loops_byte_copies_into_a_slot():
    """The C++ loop's swap: each of pack()'s flats (then the buffers) copied byte for byte into dst()'s places, in order
    and sizes alike; the slot then answers as the snapshot bit for bit. NativeServer._snapshot hands the loop exactly
    those places."""
    a, b = _net(9), _net(10)
    swap = PastNet(torch.device("cpu"), slots=1, planner=_planner())
    swap.get("warm", a, 0)
    arch = arch_key(a.config)
    ns = NativeServer.__new__(NativeServer)
    ns.nets = types.SimpleNamespace(snapshots={}, get=lambda key: b)
    ns.cfg, ns.device, ns.kept, ns.keep_gpu, ns.swap = {"run_dir": "/nonexistent"}, torch.device("cpu"), {}, 8, swap
    ns.arch_ids = {arch: 0}
    _, places, forget = ns._snapshot("b")
    dst = swap.dst(arch, 0)
    assert len(places) == len(dst) == 2 + len(list(b.buffers())) and forget == []
    assert [n for _, n in places] == [n for _, n in dst]
    for (s, n), (d, m) in zip(places, dst):
        ctypes.memmove(d, s, m)
    slot = swap.hosts[(arch, 0)][0]
    call = _call(_rows(b, 31))
    assert castonce.same_bits(call(slot), call(b))


def test_inference_keeps_the_current_networks_weights_as_bf16():
    """Inference(cast_once): the current network's planned parameters made bf16 before its first call (_fn), a past
    snapshot slot's left to PastNet; its eager calls then answer as before. (On the CPU Inference turns bf16 off: set
    here as the GPU's would be.)"""
    net = _net(11)
    ref = copy.deepcopy(net)
    inf = Inference(None, torch.device("cpu"), 8, False, thread=False, entities=(24,), mixed=True, cast_once=True)
    assert not inf.cast_once  # (no bf16 on the CPU)
    inf.bf16 = inf.mixed = inf.cast_once = True
    slot = _net(12)
    slot._past_slot = True
    inf._fn(slot)
    assert all(p.dtype == torch.float32 for p in slot.parameters())
    inf._fn(net)
    kept = [n for n, p in net.named_parameters() if p.dtype == torch.bfloat16]
    assert kept and set(kept) == set(castonce.autocast_bf16(ref, _call(_rows(ref, 0))))
    call = _call(_rows(net, 40))
    assert castonce.same_bits(call(net), call(ref))
