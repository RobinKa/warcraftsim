"""A checkpoint's network grown, playing as before (function-preserving surgery, as OpenAI Five's network grew while its
training went on: Berner et al. 2019, appendix B), and Adam's state (<steps>.adam) carried by parameter name and
reshaped. A run starts from it with selfplay_fork.py --weights; its anchor (--init) keeps its own architecture.

--layers L: deeper. New transformer layers after its last, each the identity at first (its attention's output projection
and its feed-forward's second layer zero: a pre-norm layer then adds nothing to its input); their Adam state empty.

--ff N: a wider feed-forward. Each layer's hidden width from 4 d (or the config's "ff") to N: the new hidden units' first
layer rows and biases as PyTorch initializes them, their second layer's columns zero (they add nothing at first). Adam's
moments of the new slices zero, the old slices' and the step kept (the step is per tensor: reset, the old slices' bias
correction would multiply their first moments by ~10). The new slices' first steps are then up to ~6x the learning rate
(m / sqrt(v) of a steady gradient after k steps from zero moments with an old step: 3.2 at 1, 6.5 at 10, 3.2 at 100).

--d D: a wider model, D an integer multiple m of d (Net2Net's widening, Chen et al. 2016). Every d-wide unit (the residual
stream, the embeddings, the heads' hidden layers, the memory core) is copied m times and every weight reading them is
split in m: its column / m, plus zero-sum noise across the copies (--noise, relative to the copies' own spread). The noise
breaks the copies' symmetry: without it they get the same gradients for good and the wider network stays the old one
twice. A pre-norm LayerNorm over m copies has the old mean and variance, so the normalized copies are the old values'
(an uneven widening, d to anything but a multiple of it, has no such form: a linear layer cannot keep the statistics over
the new width, which depend on each token). The attention: --heads H' (default H m: the head width kept) a multiple k of H
that divides m; each new head a copy of old head h' mod H, its d / H dims repeated m / k times, its queries scaled by
sqrt(k / m) (the logits' 1 / sqrt(head width)); the pointer's queries by 1 / sqrt(m) alike (its 1 / sqrt(d)). The FF width
stays (an explicit "ff" in the config) unless --ff widens it too. Adam's moments copied with the units, the step kept:
the copies' gradients are at most the old ones' (a weight reading the stream: the old gradient; one writing it: 1 / m of
it), so their first steps are no larger than the old network's.

More attention heads at the same d is not function-preserving: nn.MultiheadAttention's head width d / H changes, and a
head's softmax over a part of the dot product is another function. So --heads only goes with --d.

The source is read as its run reads it: this process set up from its config and vocabulary (model.configure_for), the
network built from its config with its weights strictly. (model.load in a process left at the default inputs had cut the
entity weights to that width, 125 of 176 columns: the 10-layer start of fgself-260 and the 14-layer one of fgself-278..280
lost their last 51 entity inputs' weights, which their runs padded back as zeros.)

    python scripts/grow_model.py runs/fgself-41/checkpoints/0000000006414566.pt runs/fullgame/grown/x.pt --layers 5
    python scripts/grow_model.py runs/fgself-269/averaged/ema-0000000026967686.pt runs/fullgame/grown/y.pt --ff 1536
    python scripts/grow_model.py runs/fgself-269/averaged/ema-0000000026967686.pt runs/fullgame/grown/z.pt --d 384
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from warcraftsim.fullgame import features as fx  # noqa: E402
from warcraftsim.fullgame.model import FullGameNet, act, configure_for, noise_shapes  # noqa: E402


def ff_width(config: dict) -> int:
    """A config's feed-forward width (model.FullGameNet: 4 d unless "ff" says otherwise)."""
    return int(config.get("ff") or 4 * int(config["d"]))


def read(path) -> tuple[FullGameNet, dict]:
    """A checkpoint's network exactly as saved: this process configured as its run (configure_for: the entity inputs' and
    the global vector's widths, the masks, the vocabulary's extensions), the network from its config, its weights and
    tables strictly (nothing grown, cut or recomputed)."""
    configure_for(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = FullGameNet(**ck["config"])
    net.load_state_dict(ck["model"])
    return net.eval(), ck


def _device(net: FullGameNet):
    return next(net.parameters()).device


def grow(net: FullGameNet, layers: int) -> FullGameNet:
    """A copy of `net` with `layers` transformer layers, the new ones the identity at first."""
    old = net.config["layers"]
    if layers <= old:
        raise ValueError(f"the network has {old} layers already")
    big = FullGameNet(**{**net.config, "layers": layers}).to(_device(net))
    missing, unexpected = big.load_state_dict(net.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(tuple(f"transformer.layers.{i}." for i in range(old, layers)))
                                  for k in missing), (missing, unexpected)
    with torch.no_grad():
        for i in range(old, layers):
            layer = big.transformer.layers[i]
            for p in (layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias, layer.linear2.weight,
                      layer.linear2.bias):
                p.zero_()
    return big.eval()


FF_GROWN = {"linear1.weight": 0, "linear1.bias": 0, "linear2.weight": 1}  # (a layer's tensors with the hidden width: the dim)


def _ff_dim(name: str) -> int | None:
    m = re.fullmatch(r"transformer\.layers\.\d+\.(.+)", name)
    return FF_GROWN.get(m.group(1)) if m else None


def widen_ff(net: FullGameNet, ff: int) -> FullGameNet:
    """A copy of `net` whose transformer layers' feed-forward is `ff` wide: the old hidden units first, as they were; the
    new ones' first layer as initialized (the caller's random state), their second layer's columns zero."""
    old = ff_width(net.config)
    if ff <= old:
        raise ValueError(f"the feed-forward is {old} wide already")
    big = FullGameNet(**{**net.config, "ff": int(ff)}).to(_device(net))
    mine, theirs = big.state_dict(), net.state_dict()
    with torch.no_grad():
        for k, v in theirs.items():
            dim = _ff_dim(k)
            if dim is None:
                mine[k].copy_(v)
                continue
            if k.endswith("linear2.weight"):
                mine[k].zero_()
            mine[k].narrow(dim, 0, old).copy_(v)
    big.load_state_dict(mine)
    return big.eval()


def _d_specs(name: str) -> list | None:
    """--d: what each dimension of parameter `name` is (None: not d-wide): "D" the model width's units (copied), "D2" two
    of them side by side (mem_in's gate and candidate; order.0's and cond.0's [unit, global] input), "QKV" the attention's
    query, key and value (per head), "A" the attention's inner width (out_proj's input); "<": read (split), else written
    (copied); "D/m" the pointer's queries (written, scaled 1 / sqrt(m)). None: a parameter without a rule (an error)."""
    W = ("D", "<D")  # a d x d layer: writes D, reads D
    rules = [
        (r"mem_in\.weight", ("D2", "<D")), (r"mem_in\.bias", ("D2",)),
        (r"(mem_out|glob\.2|point_y\.0|value_head\.0|priv_pol\.2|priv_proj\.2|point_f\.0|key)\.weight", W),
        (r"(mem_out|glob\.2|point_y\.0|value_head\.0|priv_pol\.2|priv_proj\.2|point_f\.0|key)\.bias", ("D",)),
        (r"(ent|glob\.0|priv_pol\.0|priv_proj\.0|tax_proj)\.weight", ("D", None)),
        (r"(ent|glob\.0|priv_pol\.0|priv_proj\.0|tax_proj)\.bias", ("D",)),
        (r"(type_emb|cur_emb|order_emb|x_emb|fine_x|fine_y)\.weight", (None, "D")),
        (r"transformer\.layers\.\d+\.self_attn\.in_proj_weight", ("QKV", "<D")),
        (r"transformer\.layers\.\d+\.self_attn\.in_proj_bias", ("QKV",)),
        (r"transformer\.layers\.\d+\.self_attn\.out_proj\.weight", ("D", "<A")),
        (r"transformer\.layers\.\d+\.self_attn\.out_proj\.bias", ("D",)),
        (r"transformer\.layers\.\d+\.linear1\.weight", (None, "<D")), (r"transformer\.layers\.\d+\.linear1\.bias", (None,)),
        (r"transformer\.layers\.\d+\.linear2\.weight", ("D", None)), (r"transformer\.layers\.\d+\.linear2\.bias", ("D",)),
        (r"(transformer\.layers\.\d+\.norm[12]|transformer\.norm|cond\.2)\.(weight|bias)", ("D",)),
        (r"(order|cond)\.0\.weight", ("D", "<D2")), (r"(order|cond)\.0\.bias", ("D",)),
        (r"(order\.2|point_x|point_y\.2|value_head\.2|point_f\.2)\.weight", (None, "<D")),
        (r"(order\.2|point_x|point_y\.2|value_head\.2|point_f\.2)\.bias", (None,)),
        (r"query\.weight", ("D/m", "<D")), (r"query\.bias", ("D/m",)),
    ]
    hits = [spec for pat, spec in rules if re.fullmatch(pat, name)]
    if len(hits) > 1:
        raise AssertionError(f"{name}: {len(hits)} rules")
    return hits[0] if hits else None


def d_maps(d: int, D: int, heads: int, heads_new: int) -> dict:
    """--d's index maps, each new unit -> the old unit it copies, and the attention's query scale: "D" the model width's
    (copy c of unit j at c d + j), "D2" two blocks of them, "A" the attention's inner width (new head h' copies old head
    h' mod H, each of its dims repeated r = m / k times: unit (h' mod H) dh + (o mod dh)), "QKV" its three blocks,
    "q" the queries' scale 1 / sqrt(r)."""
    m, k = D // d, heads_new // heads
    if D % d or D <= d:
        raise ValueError(f"--d {D}: an integer multiple of d = {d} (a LayerNorm over uneven copies changes the statistics)")
    if heads_new < heads or heads_new % heads or m % k:
        raise ValueError(f"--heads {heads_new}: a multiple k of {heads} with k dividing {m} (each new head one old head's copy)")
    dh, dh_new = d // heads, D // heads_new
    i = torch.arange(D)
    A = (i // dh_new % heads) * dh + (i % dh_new) % dh
    Dm = i % d
    return {"m": m, "D": Dm, "D2": torch.cat([Dm, d + Dm]), "A": A, "QKV": torch.cat([A, d + A, 2 * d + A]),
            "q": 1.0 / math.sqrt(m // k)}


def _zero_sum(shape, idx: torch.Tensor, dim: int, std: float, generator) -> torch.Tensor:
    """Noise of `shape` whose sum over each group of copies (the positions of one old unit, `idx` along `dim`) is zero."""
    n = torch.randn(shape, generator=generator) * std
    sums = torch.zeros(shape[:dim] + (int(idx.max()) + 1,) + shape[dim + 1:]).index_add_(dim, idx, n)
    counts = torch.zeros(int(idx.max()) + 1).index_add_(0, idx, torch.ones(len(idx)))
    view = [1] * len(shape)
    view[dim] = -1
    return n - (sums / counts.view(view)).index_select(dim, idx)


def widen_tensor(name: str, v: torch.Tensor, maps: dict, noise: float = 0.0, generator=None, moment: bool = False):
    """One tensor of the old network as the wider one's (--d; `moment`: an Adam moment of it, copied with the units, no
    split, scale or noise). A parameter without a rule raises."""
    spec = _d_specs(name)
    if spec is None or len(spec) != v.dim():
        raise ValueError(f"--d: no rule for {name} {tuple(v.shape)}")
    out = v.detach().float().cpu()
    for dim, s in enumerate(spec):
        if s is None:
            continue
        reads = s.startswith("<")
        key = s.lstrip("<").replace("/m", "")
        out = out.index_select(dim, maps[key])
        if moment:
            continue
        if reads:  # (the copies' columns sum to the old one)
            out = out / maps["m"]
            if noise > 0:
                out = out + _zero_sum(tuple(out.shape), maps[key], dim, noise * float(out.std()), generator)
        elif key == "QKV" and maps["q"] != 1.0:  # (the queries: the logits' 1 / sqrt(head width) as before)
            scale = torch.ones(out.shape[dim])
            scale[:out.shape[dim] // 3] = maps["q"]
            view = [1] * out.dim()
            view[dim] = -1
            out = out * scale.view(view)
        elif s == "D/m":  # (the pointer's queries: its 1 / sqrt(d) as before)
            out = out / math.sqrt(maps["m"])
    return out.to(v.dtype)


def widen_d(net: FullGameNet, D: int, heads: int | None = None, noise: float = 0.1, seed: int = 0) -> FullGameNet:
    """A copy of `net` with model width D (a multiple of its d) and `heads` attention heads (None: H D / d), every unit
    copied and every reader split (widen_tensor): the same outputs, the stream's and the memory's units copied."""
    c = net.config
    heads = int(heads or c["heads"] * D // c["d"])
    maps = d_maps(c["d"], D, c["heads"], heads)
    big = FullGameNet(**{**c, "d": int(D), "heads": heads, "ff": ff_width(c)}).to(_device(net))
    g = torch.Generator().manual_seed(seed)
    params = dict(net.named_parameters())
    mine = big.state_dict()
    with torch.no_grad():
        for k, v in net.state_dict().items():
            new = widen_tensor(k, v, maps, noise, g) if k in params else v
            if tuple(new.shape) != tuple(mine[k].shape):
                raise AssertionError(f"{k}: {tuple(new.shape)} for {tuple(mine[k].shape)}")
            mine[k].copy_(new)
    big.load_state_dict(mine)
    return big.eval()


def adam_by_name(state: dict, net: FullGameNet) -> tuple[dict, dict]:
    """An Adam state_dict of `net`'s parameters (one group, in their order) -> ({name: its state}, the group's settings)."""
    names = [n for n, _ in net.named_parameters()]
    assert len(state["param_groups"]) == 1, len(state["param_groups"])
    group = state["param_groups"][0]
    if len(group["params"]) != len(names):
        raise ValueError(f"Adam's state has {len(group['params'])} parameters, the network {len(names)}")
    return ({n: state["state"][i] for n, i in zip(names, group["params"]) if i in state["state"]},
            {k: v for k, v in group.items() if k != "params"})


def adam_for(by_name: dict, group: dict, net: FullGameNet) -> dict:
    """({name: state}, settings) -> an Adam state_dict for `net`'s parameters (those without a state: none, fresh)."""
    names = [n for n, _ in net.named_parameters()]
    return {"state": {i: by_name[n] for i, n in enumerate(names) if n in by_name},
            "param_groups": [{**group, "params": list(range(len(names)))}]}


MOMENTS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")


def reshape_moments(by_name: dict, fn) -> dict:
    """Each parameter's state with its moments as fn(name, moment) gives them; the step (and anything else) kept."""
    return {n: {k: fn(n, v) if k in MOMENTS and torch.is_tensor(v) else v for k, v in st.items()}
            for n, st in by_name.items()}


def ff_moment(name: str, v: torch.Tensor, ff: int) -> torch.Tensor:
    """--ff: a moment of the old network's, zeros for the new hidden units' slices."""
    dim = _ff_dim(name)
    if dim is None:
        return v
    shape = list(v.shape)
    shape[dim] = ff
    out = v.new_zeros(shape)
    out.narrow(dim, 0, v.shape[dim]).copy_(v)
    return out


def grow_adam(state: dict, net: FullGameNet, big: FullGameNet) -> dict:
    """Adam's state_dict for `net`'s parameters, re-indexed for `big`'s (by name; new ones without state)."""
    by_name, group = adam_by_name(state, net)
    return adam_for(by_name, group, big)


def check_adam(state: dict, net: FullGameNet) -> None:
    """Every moment of `state` the shape of its parameter (a mismatch: Adam's fused kernel reads past it)."""
    params = list(net.parameters())
    for i, st in state["state"].items():
        for k, v in st.items():
            if k in MOMENTS and torch.is_tensor(v) and tuple(v.shape) != tuple(params[i].shape):
                raise AssertionError(f"parameter {i} {k}: {tuple(v.shape)} for {tuple(params[i].shape)}")


def probe(net: FullGameNet, seed: int = 0, N: int = 4, E: int = 24) -> dict:
    """Random inputs of the run's widths for a network of `net`'s inputs, and act's draws (noise_shapes): seeded, the same
    for any network that reads what `net` reads."""
    g = torch.Generator().manual_seed(seed)
    c = net.config
    ent = torch.randn(N, E, fx.F, generator=g) * 0.5
    typ = torch.randint(0, c["n_types"], (N, E), generator=g)
    cur = torch.randint(0, c["n_cur"], (N, E), generator=g)
    mask = torch.ones(N, E, dtype=torch.bool)
    mask[:, E - 5:] = False
    glob = torch.randn(N, c["G"], generator=g)
    n_own = torch.randint(1, 8, (N,), generator=g)
    draws = {k: (torch.rand(a, generator=g), torch.rand(b, generator=g)) for k, (a, b) in noise_shapes(net, N, E).items()}
    return {"ent": ent, "typ": typ, "cur": cur, "mask": mask, "glob": glob, "n_own": n_own, "noise": draws}


@torch.no_grad()
def outputs(net: FullGameNet, x: dict, h: torch.Tensor | None) -> dict:
    """encode's tokens and act's outputs (the probe's draws) for the probe's inputs `x`, from memory state `h`."""
    g, u = net.encode(x["ent"], x["typ"], x["cur"], x["mask"], x["glob"])
    out = act(net, x["ent"], x["typ"], x["cur"], x["mask"], x["glob"], x["n_own"], h=h if net.memory else None,
              noise=x["noise"])
    return {"g": g, "u": u, **out}


def same_play(net: FullGameNet, big: FullGameNet, maps: dict | None = None, seed: int = 0) -> float:
    """The largest difference between the two networks' outputs on the probe (encode's tokens, act's value, log-
    probabilities and memory, from a random memory state; a wider network's d-wide outputs as m copies of the old ones,
    `maps`, its memory state the old one's copied); act's actions must be the same."""
    x = probe(net, seed)
    h = torch.randn(x["ent"].shape[0], net.config["d"], generator=torch.Generator().manual_seed(seed + 1))
    m = maps["m"] if maps else 1
    a = outputs(net, x, h)
    b = outputs(big, x, h.index_select(1, maps["D"]) if maps else h)
    for k in ("order", "tgt", "bx", "by"):
        if not torch.equal(a[k], b[k]):
            raise AssertionError(f"act's {k} differ in {int((a[k] != b[k]).sum())} of {a[k].numel()}")
    err = 0.0
    for k in ("g", "u", "h", "value", "logp"):
        if k not in a:
            continue
        y = b[k]
        if k in ("g", "u", "h"):  # (copy c of unit j at c d + j: every copy the old unit)
            y, x0 = y.view(*y.shape[:-1], m, -1), a[k].unsqueeze(-2)
        else:
            x0 = a[k]
        sel = x["mask"] if k == "u" else slice(None)
        err = max(err, float((x0[sel] - y[sel]).abs().max()))
    return err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", type=int, default=0, help="the grown network's transformer layers (deeper)")
    ap.add_argument("--ff", type=int, default=0, help="each transformer layer's feed-forward width (wider)")
    ap.add_argument("--d", type=int, default=0, help="the model width, an integer multiple of the network's (wider)")
    ap.add_argument("--heads", type=int, default=0, help="with --d: the attention heads (default: the head width kept)")
    ap.add_argument("--noise", type=float, default=0.1, help="--d: the split readers' zero-sum noise, relative to their spread")
    ap.add_argument("--seed", type=int, default=0, help="the new units' initialization and the noise")
    ap.add_argument("--tolerance", type=float, default=1e-4, help="the outputs' largest difference allowed (fp32, CPU)")
    a = ap.parse_args()
    if not (a.layers or a.ff or a.d):
        ap.error("nothing to grow: --layers, --ff and/or --d")
    if a.heads and not a.d:
        ap.error("--heads goes with --d: more heads at the same width is not function-preserving (the head width changes)")
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    net, ck = read(a.src)
    adam_path = a.src.with_suffix(".adam")
    adam = None
    if adam_path.exists():
        by_name, group = adam_by_name(torch.load(adam_path, map_location="cpu", weights_only=False), net)
        check_adam(adam_for(by_name, group, net), net)
        adam = [by_name, group]
    steps, big, maps = [], net, None
    if a.layers:
        big = grow(big, a.layers)
        steps.append(f"{net.config['layers']} -> {a.layers} layers")
    if a.d:
        before = big
        big = widen_d(big, a.d, a.heads or None, a.noise, a.seed)
        maps = d_maps(before.config["d"], a.d, before.config["heads"], big.config["heads"])
        if adam is not None:
            adam[0] = reshape_moments(adam[0], lambda n, v: widen_tensor(n, v, maps, moment=True))
        steps.append(f"d {before.config['d']} -> {a.d}, heads {before.config['heads']} -> {big.config['heads']}")
    if a.ff:
        old = ff_width(big.config)
        big = widen_ff(big, a.ff)
        if adam is not None:
            adam[0] = reshape_moments(adam[0], lambda n, v: ff_moment(n, v, a.ff))
        steps.append(f"feed-forward {old} -> {a.ff}")
    err = same_play(net, big, maps)
    if not err < a.tolerance:
        raise SystemExit(f"the grown network plays otherwise: outputs differ by {err:.2e}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**ck, "model": {k: v.detach().cpu() for k, v in big.state_dict().items()}, "config": big.config,
                "grown_from": str(a.src)}, a.out)
    how = ", ".join(steps)
    a.out.with_suffix(".json").write_text(json.dumps({"from": str(a.src), "how": how}))  # (the lineage)
    if adam is not None:
        state = adam_for(adam[0], adam[1], big)
        check_adam(state, big)
        torch.save(state, a.out.with_suffix(".adam"))
    n0, n1 = (sum(p.numel() for p in m.parameters()) for m in (net, big))
    print(f"{a.out}: {how}, {n0:,} -> {n1:,} weights (outputs within {err:.1e})"
          f"{'; Adam state carried' if adam is not None else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
