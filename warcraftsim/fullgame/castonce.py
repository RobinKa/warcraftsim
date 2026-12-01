"""--infer-bf16-weights: the inference calls' bf16 weights cast once, when the weights change, instead of in every call.

Why: with --infer-precision bf16 or bf16-mixed a call runs under bf16 autocast without its cache (selfplay.packed_call:
the weights copied into a slot or reloaded must be what the graph computes with), so every call casts every weight of
the trunk from fp32 to bf16 again. fgself-288's network (10 layers, d 192): 45 weight matrices, 4.66M of its 5.55M
numbers (the transformer's in-projections, out-projections and feed-forward layers, the entity, global and memory
encoders), each cast its own small kernel in the captured graph (a cuBLAS multiply cannot take it in) and ~28 MB of
memory traffic a call, whatever the call's rows. The past snapshots' calls (~700 a second at ~1.5 rows each in
fgself-288) are chains of small kernels whose cost is per call, not per row.

How: the weights a call reads only through autocast's casts to bf16, and only as matrix multiplies' matrices (found by
tracing one call: autocast_bf16), are kept as bf16 tensors that hold exactly those casts' values: an fp32 number rounded
to bf16 is the same whether autocast's cast or a copy into a bf16 tensor rounds it (round to nearest even, the same
conversion), and autocast passes a bf16 tensor on as it is. So every multiply gets the numbers it got before and a
call's answers are the same bit for bit (checked once per architecture on the device itself, eagerly: plan; compiled by
inductor, on the CPU in tests/unit/test_cast_once.py and on the GPU with scripts/bench_speed10.py past). Anything else
stays fp32: a layer norm's and an embedding's weights, the heads' in fp32 under bf16-mixed, and the biases (see
autocast_bf16).

Where the bf16 copies come from: the current network's are its own parameters made bf16 (selfplay.Inference, live:
Nets' reload copies the new fp32 weights into them, load_state_dict: the same rounding); a past snapshot slot's are
views of a bf16 flat tensor beside its fp32 one (selfplay.PastNet), and a snapshot is packed the same way, so the C++
loop's swap copies both flats (fp32: the other parameters only) as it copied one before."""

from __future__ import annotations

import copy

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _key(t: torch.Tensor) -> tuple:
    return t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype


_A = torch.ops.aten
# ops whose outputs are the same numbers as their input's (views, a copy): followed from a cast to its uses
_PASS = {_A.t.default, _A.transpose.int, _A.permute.default, _A.view.default, _A._unsafe_view.default, _A.expand.default,
         _A.unsqueeze.default, _A.squeeze.dim, _A.squeeze.default, _A.alias.default, _A.slice.Tensor, _A.select.int,
         _A.split.Tensor, _A.split_with_sizes.default, _A.unbind.int, _A.clone.default, _A.as_strided.default,
         _A.detach.default}
# matrix multiplies -> the argument positions of their matrices (not addmm's or baddbmm's added term)
_MATMUL = {_A.mm.default: (0, 1), _A.addmm.default: (1, 2), _A.bmm.default: (0, 1), _A.baddbmm.default: (1, 2)}


class _Reads(TorchDispatchMode):
    """Where each parameter's numbers go in a call (parameters by storage place, shape, strides and dtype): `cast`, the
    parameters cast to bf16; `direct`, those an op reads as they are; `other`, those whose bf16 cast reaches anything but
    a matrix multiply's matrices (through views)."""

    def __init__(self, params: dict):
        super().__init__()
        self.params = params
        self.cast: set[str] = set()
        self.direct: set[str] = set()
        self.other: set[str] = set()
        self.derived: dict[int, str] = {}  # id(tensor) -> the parameter whose bf16 cast it is (or a view of it)
        self.keep: list = []  # (the tensors in `derived` kept alive: their ids stay theirs)

    def _track(self, out, name: str) -> None:
        for t in (out if isinstance(out, (list, tuple)) else [out]):
            if isinstance(t, torch.Tensor):
                self.derived[id(t)] = name
                self.keep.append(t)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        flat = [(i, a) for i, a in enumerate(args)] + [(k, a) for k, a in kwargs.items()]
        tensors = []
        for i, a in flat:  # (lists of tensors too: a foreach op, a cat)
            if isinstance(a, torch.Tensor):
                tensors.append((i, a))
            elif isinstance(a, (list, tuple)):
                tensors += [(i, t) for t in a if isinstance(t, torch.Tensor)]
        to_bf16 = func is _A._to_copy.default and kwargs.get("dtype") == torch.bfloat16 and len(tensors) == 1
        out = func(*args, **kwargs)
        for i, t in tensors:
            name = self.params.get(_key(t))
            if name is not None:
                if to_bf16:
                    self.cast.add(name)
                    self._track(out, name)
                else:
                    self.direct.add(name)
            name = self.derived.get(id(t))
            if name is not None:
                if func in _PASS:
                    self._track(out, name)
                elif i not in _MATMUL.get(func, ()):
                    self.other.add(name)
        return out


def autocast_bf16(net: torch.nn.Module, call) -> list[str]:
    """The names of `net`'s parameters that `call(net)` (a network call under bf16 autocast) reads only through casts to
    bf16 (aten._to_copy to bfloat16, as autocast casts an fp32 operand of a bf16 op) whose numbers reach only matrix
    multiplies' matrices (mm, addmm's, bmm, baddbmm's; through views), in named_parameters' order: the layers' weights.
    Not a bias: added after a multiply, the compiled call (inductor) fuses its cast into the addition and leaves out the
    rounding to bf16 there (it computes in fp32: the bias added unrounded), so a bias kept as bf16 would change the
    compiled call's numbers. A matrix multiply's matrix is always made in bf16 first (cuBLAS reads it from memory), so
    one kept as bf16 gives the same numbers compiled or not. A parameter also read any other way is left out."""
    params = {_key(p): n for n, p in net.named_parameters() if p.dtype == torch.float32}
    reads = _Reads(params)
    with torch.no_grad(), reads:
        call(net)
    return [n for n, _ in net.named_parameters() if n in reads.cast and n not in reads.direct and n not in reads.other]


def to_bf16(net: torch.nn.Module, names) -> None:
    """These parameters of `net` made bf16 in place (each one's data a bf16 copy: the same rounding as autocast's cast)."""
    for n in names:
        p = net.get_parameter(n)
        p.data = p.data.to(torch.bfloat16)


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit for bit equal (NaNs included)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.is_floating_point:
        width = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return torch.equal(a.contiguous().view(width), b.contiguous().view(width))
    return torch.equal(a, b)


def plan(net: torch.nn.Module, call, check: bool = True) -> tuple[list[str], str]:
    """The parameters of `net` to keep as bf16 (autocast_bf16) -> (their names, a note). `call(net)` makes one call and
    returns its output (the same random draws each time it is called). With `check`, a copy of `net` with those
    parameters bf16 must answer `call` bit for bit as `net` does (and `net` as itself, twice), else none is kept: the
    note says why. `net` itself is not changed."""
    names = autocast_bf16(net, call)
    if not names or not check:
        return names, f"{len(names)} parameters"
    with torch.no_grad():
        a, a2 = call(net), call(net)
        if not same_bits(a, a2):
            return [], "the call is not deterministic: no weights kept as bf16"
        twin = copy.deepcopy(net)
        to_bf16(twin, names)
        try:
            b = call(twin)
        except RuntimeError as e:  # (an op that takes its weight as it is: a dtype mismatch)
            return [], f"the call fails with bf16 weights ({str(e)[:80]}): none kept as bf16"
    if not same_bits(a, b):
        diff = float((a.float() - b.float()).abs().nan_to_num(float("inf")).max())
        return [], f"answers differ with bf16 weights (max {diff:.3g}): none kept as bf16"
    n = sum(net.get_parameter(k).numel() for k in names)
    return names, f"{len(names)} parameters ({n / 1e6:.2f}M numbers) kept as bf16, answers bit for bit the same"
