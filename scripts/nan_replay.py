"""A --nan-dump replayed on the CPU (selfplay: the first update whose losses or gradient norm went non-finite, its batch
and the state it started from): where the NaN comes from.

1. The batch's own numbers: any that are not finite, and the extremes (the behaviour's log-probabilities, the advantages,
   the returns, the values, the entity and global features, the memory states). A row bad from the games shows here.
2. Every minibatch at the starting weights (the losses and the gradient, no step): a minibatch that is not finite there
   is bad data for this network, whatever the order.
3. The update's steps one by one from the starting state (GraphedUpdate's losses, clip and Adam, eager), until one is not
   finite; the minibatches in a seeded order (the run's was np.random's).
At the first non-finite minibatch: whether the network's outputs are (the forward), PPO's log-ratio's largest (exp
overflows past 88.7, and the value warm-up's 0 * inf is NaN), and the first weights whose gradients are not finite.
fp32 by default; --bf16 1: the CPU's bf16 autocast, as the run's matmuls. A replay that stays finite throughout points
at the GPU's kernels or the CUDA graphs (selfplay --cuda-graphs 0 runs the update eager).

    python scripts/nan_replay.py runs/fgself-282/nan-dump.pt
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from warcraftsim.fullgame import selfplay as sp  # noqa: E402
from warcraftsim.fullgame.model import FullGameNet, configure_for, evaluate  # noqa: E402

KEYS = ("logp", "value", "adv", "ret", "uadv", "ent", "glob", "h")


def batch_numbers(steps: list[dict]) -> dict:
    """{key: (values not finite, smallest, largest)} over the batch's steps (KEYS they have)."""
    out = {}
    for k in KEYS:
        vals = [np.asarray(s[k], np.float32).ravel() for s in steps if s.get(k) is not None]
        if not vals:
            continue
        v = np.concatenate(vals)
        fin = v[np.isfinite(v)]
        out[k] = (int((~np.isfinite(v)).sum()), float(fin.min()) if fin.size else float("nan"),
                  float(fin.max()) if fin.size else float("nan"))
    return out


def setup(path, bf16: int, labels: bool):
    """The dump's network, anchor, Adam state and update (GraphedUpdate on the CPU), this process set up as the run."""
    configure_for(path)  # (its config and vocabulary: the run's input widths)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    run = types.SimpleNamespace(**ck["args"])
    run.bf16, run.update_fuse, run.update_grad_fuse = int(bf16), "", 0
    if not labels:
        run.opd_coef = 0.0
    net = FullGameNet(**ck["config"])
    net.load_state_dict(ck["model"])
    ref = None
    if ck.get("ref"):
        ref = FullGameNet(**ck["ref"]["config"])
        ref.load_state_dict(ck["ref"]["model"])
        ref.eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=float(run.lr), eps=1e-5)
    sp.adam_restore(opt, ck["adam"])
    sp.REF_KL_UNITS = getattr(run, "ref_kl_units", "all")  # (main's globals for the losses)
    sp.TEACH_POINT = float(getattr(run, "teach_point", 0.5))
    sp.label_floors(run, ck["vocab"], torch.device("cpu"))
    up = sp.GraphedUpdate(net, ref, opt, run, torch.device("cpu"))
    return ck, run, net, ref, opt, up


def finite_stats(out: dict) -> tuple[dict, list[str]]:
    stats = {k: float(v.detach()) for k, v in out.items() if torch.is_tensor(v) and v.numel() == 1}
    return stats, sp.non_finite(stats)


def describe(net: FullGameNet, s: dict) -> dict:
    """A minibatch at the network's present weights: its inputs not finite, the outputs not finite, PPO's log-ratio's
    largest, and the first weights whose gradients are not finite."""
    seq = (s["B"], s["T"], s["h0"], None)
    bad_in = [k for k, v in s.items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]
    with torch.no_grad():
        ev = evaluate(net, s["ent"], s["type"], s["cur"], s["mask"], s["glob"], s["n_own"], s["order"], s["tgt"],
                      s["bx"], s["by"], s.get("avail"), seq=seq)
        own = s["own"].float()
        lr = (ev["logp"] - s["logp"]) * own
    bad_out = [k for k in ("logits", "logp", "value", "g", "u", "ptr", "xl", "yl") if not torch.isfinite(ev[k]).all()]
    return {"inputs not finite": bad_in, "outputs not finite": bad_out,
            "log-ratio largest": float(lr[torch.isfinite(lr)].max()) if torch.isfinite(lr).any() else float("nan"),
            "log-ratio smallest": float(lr[torch.isfinite(lr)].min()) if torch.isfinite(lr).any() else float("nan")}


def first_bad_grads(net: FullGameNet) -> list[str]:
    return [n for n, p in net.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()][:8]


def replay(path, bf16: int = 0, labels: bool = True, steps_max: int = 0, seed: int = 0, out=print) -> dict:
    """The three passes (the module's doc) -> {"numbers", "bad_at_start" (minibatch indices), "first_bad_step" (or None),
    "describe" (of that step's minibatch, before it)}."""
    ck, run, net, ref, opt, up = setup(path, bf16, labels)
    chunks = ck["chunks"]
    steps = [st for c in chunks for st in c]
    numbers = batch_numbers(steps)
    out(f"{path}: update {ck['update'] + 1}, {len(steps)} steps in {len(chunks)} chunks; the run's statistics: "
        + ", ".join(f"{k} {v:.4g}" for k, v in ck["stats"].items() if k.startswith("loss/") or k == "grad_norm"))
    for k, (n_bad, lo, hi) in numbers.items():
        out(f"  {k}: {n_bad} not finite, from {lo:.4g} to {hi:.4g}")
    up._prepare(steps, ck["warmup"])
    start = {k: v.detach().clone() for k, v in net.state_dict().items()}
    np.random.seed(seed)
    mbs = [(key, mb) for key, mb, _ in up._batches(chunks, None, run.epochs)]
    bad_at_start = []
    for i, (_, mb) in enumerate(mbs):  # (2: each at the starting weights)
        s, _ = up._static(mb, None)
        net.train()
        net.zero_grad(set_to_none=True)
        stats, bad = finite_stats(up._backward(s, None))
        grads = first_bad_grads(net)
        if bad or grads:
            bad_at_start.append(i)
            out(f"  minibatch {i} at the starting weights: {bad} not finite; gradients {grads}; {describe(net, s)}")
    out(f"at the starting weights: {len(bad_at_start)} of {len(mbs)} minibatches not finite")
    net.load_state_dict(start)
    first, why = None, None
    for i, (_, mb) in enumerate(mbs[:steps_max or None]):  # (3: the update's steps)
        s, _ = up._static(mb, None)
        before = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.train()
        opt.zero_grad(set_to_none=True)
        stats, bad = finite_stats(up._step(s, None))
        weights = [n for n, p in net.named_parameters() if not torch.isfinite(p).all()]
        out(f"  step {i}: " + ", ".join(f"{k} {v:.4g}" for k, v in stats.items() if k.startswith("loss/") or k == "grad_norm"))
        if bad or weights:
            grads = first_bad_grads(net)
            net.load_state_dict(before)
            first, why = i, {**describe(net, s), "stats not finite": bad, "gradients not finite": grads}
            out(f"step {i} went non-finite: {why}")
            break
    net.eval()
    if first is None:
        out(f"the {min(len(mbs), steps_max or len(mbs))} steps stayed finite on the CPU ({'bf16' if bf16 else 'fp32'})")
    return {"numbers": numbers, "bad_at_start": bad_at_start, "first_bad_step": first, "describe": why}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dump", type=Path)
    ap.add_argument("--bf16", type=int, default=0, help="the CPU's bf16 autocast (the run's matmuls were bf16)")
    ap.add_argument("--labels", type=int, default=1, help="the label losses as the run had them (0: off)")
    ap.add_argument("--steps", type=int, default=0, help="at most this many steps (0: the whole update)")
    ap.add_argument("--seed", type=int, default=0, help="the minibatches' order")
    a = ap.parse_args()
    torch.set_num_threads(4)
    replay(a.dump, a.bf16, bool(a.labels), a.steps, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
