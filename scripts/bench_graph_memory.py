"""--graph-pools on the GPU: what each CUDA graph owner's memory pool holds, one pool per graph (0, as before) against one
pool per owner (1), and that the answers do not change. Between runs only (the GPU to itself: it captures every shape).

    python3 scripts/bench_graph_memory.py infer  --run runs/fgself-284 [--slots 10] [--past-rows 4]
                 [--archs "layers=10,ff=768;layers=5,ff=768" --members 10,5]
    python3 scripts/bench_graph_memory.py update --run runs/fgself-284 [--widths 32,64,96,128] [--steps 8192]

infer: the inference server's graphs as warm_inference captures them (the run's --infer-rows x --infer-entities for the
current network; --infer-past-entities x --infer-past-rows for each past snapshot slot: --slots of the current network's
architecture, and of each --archs architecture as many as its --members, at most --slots), --graph-pools 0 and then 1:
the GPU memory each set reserves, the pools (count, total, the largest) from the caching allocator's snapshot. Then the exactness check: every graph of the
shared pools replayed on random rows with a fixed seed, every other graph of its network replayed in between on other
rows, and the first graph again: its answers must be the same bit for bit (nothing it keeps was overwritten), and the
same as the pool-per-graph graph's (the same kernels).

update: the learner's update (GraphedUpdate, the run's settings) and its exploiter's (4,096 steps), each one update on
synthetic steps of the run's shapes (some chunks at 140-160 entities so the widest width is captured), --graph-pools 0
(two pools, two capture streams), then 1 (the exploiter's in the main one's), then 0 again: reserved memory after the
main update, after the exploiter's (its warm-up's peak too), and the weights after main, exploiter, main again: bit for
bit the same in both modes (the replays never overlap, so sharing changes no number), or no further apart than the two
runs of mode 0 (if a backward kernel's atomics make runs differ at all).

Prints GiB. Expect (fgself-284's network, three architectures x 10 slots): infer's pools 0 several GiB more than 1; the
exploiter's update adding about the main update's pool in mode 0 and close to nothing in mode 1.
"""

from __future__ import annotations

import argparse
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_speed10 import floor_globals, make_chunks, network, setup, update_args  # noqa: E402
from warcraftsim.fullgame import features as fx  # noqa: E402
from warcraftsim.fullgame import selfplay as S  # noqa: E402
from warcraftsim.fullgame.model import arch_key  # noqa: E402

GiB = 2 ** 30


def pools_now() -> dict:
    """The caching allocator's private pools now: pool id -> reserved bytes (segments), excluding the default pools."""
    out: dict = defaultdict(int)
    for seg in torch.cuda.memory_snapshot():
        pid = tuple(seg.get("segment_pool_id") or (0, 0))
        if pid != (0, 0):
            out[pid] += int(seg["total_size"])
    return dict(out)


def reserved() -> float:
    torch.cuda.synchronize()
    return torch.cuda.memory_reserved() / GiB


def used() -> float:
    """The device's memory in use (the driver's: with what PyTorch does not reserve, e.g. the instantiated graphs' own)."""
    free, total = torch.cuda.mem_get_info()
    return (total - free) / GiB


def describe(before: dict, after: dict) -> str:
    new = {k: v for k, v in after.items() if k not in before}
    if not new:
        return "no new pools"
    v = sorted(new.values())
    return (f"{len(v)} pools, {sum(v) / GiB:.2f} GiB (largest {v[-1] / 2 ** 20:.0f} MiB, median {v[len(v) // 2] / 2 ** 20:.0f} "
            f"MiB, smallest {v[0] / 2 ** 20:.0f} MiB)")


# ---------------------------------------------------------------------------------------------------------------- infer
def random_rows(net, x: torch.Tensor, E: int, rng) -> torch.Tensor:
    """Valid rows for a graph's input [B, W]: random entities (1..E of them), types, orders available."""
    from warcraftsim.fullgame.paststack import pack_rows
    B = x.shape[0]
    c = net.config
    sts = []
    for _ in range(B):
        n = int(rng.integers(1, E + 1))
        avail = rng.random(c["n_orders"]) < 0.9
        avail[0] = True
        ent = rng.random((n, fx.F)).astype(np.float32)
        if fx.OBS_FULL:
            ent[:, fx.A_OBS:fx.A_OBS + 3] = 0.0
        sts.append({"n": n, "n_own": int(min(n, fx.MAX_OWN) * 0.6) or 1, "ent": ent,
                    "type": rng.integers(1, c["n_types"], n), "cur": rng.integers(0, c["n_cur"], n),
                    "glob": rng.normal(size=c["G"]).astype(np.float32), "avail": avail,
                    "h": rng.normal(size=c["d"]).astype(np.float32) if net.memory else None, "shared_noise": False})
    host = torch.zeros(x.shape)
    pack_rows(net, host, sts, E)
    return host.to(x.device)


def warm(nets, infer, past, swap, keys) -> None:
    S.warm_inference(nets, infer, past, swap, keys, cap_slots=True)  # (as the C++ loop's server)


def entities_of(net, W: int, entities) -> int:
    """The entity count of a call's input width W (Inference._launch's row layout)."""
    d = net.config["d"] if net.memory else 0
    return next(e for e in entities if e * (fx.F + 3) + net.config["G"] + 1 + net.config["n_orders"] + d == W)


def bench_infer(a, c: dict, ck: dict, device) -> None:
    prec = S.precision_flags(c.get("infer_precision") or "fp32")
    rows_set = S.infer_rows(str(c.get("infer_rows") or "").strip("[]"), 64)
    ents = tuple(int(x) for x in str(c.get("infer_entities") or "48,96").strip("[]").split(","))
    past_ents = tuple(int(x) for x in str(c.get("infer_past_entities") or "64").strip("[]").split(","))
    prows = S.past_rows(a.past_rows or str(c.get("infer_past_rows") or "").strip("[]"))
    net = network(ck, device).eval()
    others, members = {}, [int(x) for x in a.members.split(",") if x.strip()]
    for k, spec in enumerate(s for s in a.archs.split(";") if s.strip()):
        over = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in spec.split(",") if "=" in kv}
        o = network(ck, device, **over).eval()
        for j in range(members[k] if k < len(members) else a.slots):  # (its snapshots: at most that many slots)
            others[f"arch{k}-{j}"] = o
    archs = {arch_key(net.config)} | {arch_key(o.config) for o in others.values()}
    print(f"current network {ck['config']['layers']} layers, ff {net.config.get('ff', 4 * net.config['d'])}; "
          f"{len(archs)} architectures, up to {a.slots} slots each; past rows {prows}", flush=True)
    sets = {}
    for pools in (0, 1):
        gen = torch.Generator(device=device)
        gen.manual_seed(0)
        before, r0, u0 = pools_now(), reserved(), used()
        t0 = time.time()
        infer = S.Inference(None, device, 64, True, buckets=rows_set, thread=False, entities=ents, fuse=True,
                            generator=gen, capture_mode="global", pools=pools, **prec)
        past = S.Inference(None, device, prows[-1], True, buckets=prows, thread=False, entities=past_ents, fuse=True,
                           generator=gen, capture_mode="global", pools=pools, **prec)
        swap = S.PastNet(device, slots=a.slots)
        nets = types.SimpleNamespace(current=net, get=lambda key: others[key])
        warm(nets, infer, past, swap, list(others))
        r1, after, u1 = reserved(), pools_now(), used()
        n = sum(len(v) for v in infer._graphs.values()) + sum(len(v) for v in past._graphs.values())
        print(f"--graph-pools {pools}: {n} graphs ({len(swap.hosts)} past slots), {r1 - r0:+.2f} GiB reserved "
              f"({u1 - u0:+.2f} GiB used on the device) in {time.time() - t0:.0f} s; {describe(before, after)}", flush=True)
        sets[pools] = (infer, past, swap, gen)
    # exactness: the shared pools' graphs, each answered twice with the others replayed between, and against pools 0
    rng = np.random.default_rng(0)
    worst_again, worst_vs, checked = 0.0, 0.0, 0
    for which in ("current", "past"):
        i1 = sets[1][0] if which == "current" else sets[1][1]
        i0 = sets[0][0] if which == "current" else sets[0][1]
        gen1, gen0 = sets[1][3], sets[0][3]
        nets1 = list(i1._graphs.keys())
        nets0 = list(i0._graphs.keys())
        for n1, n0 in zip(nets1, nets0):
            g1, g0 = i1._graphs[n1], i0._graphs[n0]
            shapes = list(g1)
            for shape in shapes:
                x, graph, out = g1[shape]
                inp = random_rows(n1, x, entities_of(n1, x.shape[1], i1.entities), rng)
                x.copy_(inp)
                gen1.manual_seed(7)
                graph.replay()
                first = out.clone()
                for other in shapes:  # (every other shape of this network, on other rows)
                    if other == shape:
                        continue
                    xo, go, _ = g1[other]
                    xo.copy_(random_rows(n1, xo, entities_of(n1, xo.shape[1], i1.entities), rng))
                    go.replay()
                x.copy_(inp)
                gen1.manual_seed(7)
                graph.replay()
                again = out.clone()
                x0, graph0, out0 = g0[shape]
                x0.copy_(inp)
                gen0.manual_seed(7)
                graph0.replay()
                torch.cuda.synchronize()
                worst_again = max(worst_again, float((again - first).abs().max()))
                worst_vs = max(worst_vs, float((out0 - first).abs().max()))
                checked += 1
    ok = worst_again == 0.0 and worst_vs == 0.0
    print(f"exactness: {checked} graphs; shared pools, answered again after the network's other graphs: max |diff| "
          f"{worst_again:.3g}; against a pool per graph: {worst_vs:.3g} -> {'OK (bit for bit)' if ok else 'DIFFERENT'}",
          flush=True)


# --------------------------------------------------------------------------------------------------------------- update
def bench_update(a, c: dict, ck: dict, device) -> None:
    rng = np.random.default_rng(0)
    base = network(ck, "cpu")
    chunks = make_chunks(base, a.steps, rng, a.ent_mean, a.ent_sd, a.label_share)
    chunks += make_chunks(base, 2 * 64, rng, 150.0, 4.0, a.label_share)  # (the widest width captured too)
    xchunks = make_chunks(base, 4096, rng, a.ent_mean, a.ent_sd, a.label_share)
    xchunks += make_chunks(base, 64, rng, 150.0, 4.0, a.label_share)
    steps = [s for ch in chunks for s in ch]
    xsteps = [s for ch in xchunks for s in ch]
    results = []
    for pools in (0, 1, 0):  # (0 twice: the run-to-run floor, if a backward kernel's atomics make one)
        over = {"graph_pools": pools, **({"update_widths": a.widths} if a.widths else {})}
        args = update_args(c, over)
        args.graph_pools = pools
        torch.manual_seed(0)
        net = network(ck, device).train()
        xnet = network(ck, device).train()
        ref = None
        if args.ref_kl > 0 and int(args.ref_layers) > 0:
            ref = network(ck, device, layers=int(args.ref_layers)).eval()
            for p in ref.parameters():
                p.requires_grad_(False)
        for n in (net, xnet):
            n.allowed[:] = True
        floor_globals(net, device)
        mk = lambda n: torch.optim.Adam(n.parameters(), lr=3e-5, eps=1e-5, capturable=True,  # noqa: E731
                                        **({"fused": True} if args.adam_fused else {}))
        opt, xopt = mk(net), mk(xnet)
        torch.cuda.reset_peak_memory_stats()
        before, r0 = pools_now(), reserved()
        up = S.GraphedUpdate(net, ref, opt, args, device)
        xup = S.GraphedUpdate(xnet, ref, xopt, args, device, share=up if pools else None)
        t0 = time.time()
        up.update(steps, chunks, False, None)
        r1, p1 = reserved(), pools_now()
        peak1 = torch.cuda.max_memory_reserved() / GiB
        xup.update(xsteps, xchunks, False, None)
        r2, p2 = reserved(), pools_now()
        peak2 = torch.cuda.max_memory_reserved() / GiB
        up.update(steps, chunks, False, None)
        r3 = reserved()
        print(f"--graph-pools {pools} (widths {up.widths}): main update {r1 - r0:+.2f} GiB ({describe(before, p1)}; peak "
              f"{peak1:.2f}); the exploiter's first update {r2 - r1:+.2f} GiB ({describe(p1, p2)}; peak {peak2:.2f}); "
              f"main again {r3 - r2:+.2f}; {time.time() - t0:.0f} s", flush=True)
        results.append(([p.detach().float().cpu() for p in net.parameters()],
                        [p.detach().float().cpu() for p in xnet.parameters()]))
        del up, xup, opt, xopt, net, xnet, ref
        torch._dynamo.reset()
        torch.cuda.empty_cache()
    def diff(i: int, j: int, k: int) -> float:
        return max(float((x - y).abs().max()) for x, y in zip(results[i][k], results[j][k]))
    dm, dx, floor_m, floor_x = diff(0, 1, 0), diff(0, 1, 1), diff(0, 2, 0), diff(0, 2, 1)
    verdict = ("OK (bit for bit)" if dm == 0 and dx == 0 else
               "OK (within the run-to-run floor)" if dm <= floor_m and dx <= floor_x else "DIFFERENT")
    print(f"exactness: weights after main, exploiter, main, --graph-pools 1 against 0: max |diff| main {dm:.3g}, exploiter "
          f"{dx:.3g}; 0 against 0 again (the floor): {floor_m:.3g}, {floor_x:.3g} -> {verdict}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("infer", "update"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--slots", type=int, default=10, help="infer: past snapshot slots an architecture")
    ap.add_argument("--archs", default="layers=10,ff=768;layers=5,ff=768",
                    help="infer: the league's other architectures (the current network's config changed), ; separated")
    ap.add_argument("--members", default="10,5", help="infer: each --archs architecture's snapshots in the league "
                    "(fgself-284: 15 of the 10-layer 768, 5 of the 5-layer); its slots at most that many")
    ap.add_argument("--past-rows", default="", help="infer: --infer-past-rows (default the run's, else 4,16)")
    ap.add_argument("--steps", type=int, default=8192, help="update: the main update's steps")
    ap.add_argument("--widths", default="", help="update: --update-widths (default the run's)")
    ap.add_argument("--ent-mean", type=float, default=53.0)
    ap.add_argument("--ent-sd", type=float, default=16.0)
    ap.add_argument("--label-share", type=float, default=0.01)
    a = ap.parse_args()
    c, ck = setup(a.run)
    device = torch.device(a.device)
    print(f"{a.run}: {ck['config']['layers']} layers, d {ck['config']['d']}; torch {torch.__version__}", flush=True)
    (bench_infer if a.mode == "infer" else bench_update)(a, c, ck, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
