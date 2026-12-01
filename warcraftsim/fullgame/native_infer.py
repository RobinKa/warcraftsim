"""The inference server's loop in C++ inside the learner's process (selfplay --infer-native; csrc/infer_loop.cpp).

As a process of its own the server took turns on the GPU with the learner (WSL has no MPS: an update took
5.1 s in the run against 2.2 s alone); as a Python thread of the learner's process its loop waited for the
learner's GIL. Here Python sets up (the networks, every call's CUDA graph, the past-snapshot slots) and a
C++ thread runs the rounds without the GIL. Python is called back only to reload the current network, to
load a new past snapshot, and for the statistics.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import torch

from . import features as fx
from .model import arch_key

_EXT = None
KEEP_VERSIONS = 40  # (publish_exploiter's `keep`: an exploiter's versions its files keep)
# an exploiter's newest versions whose weights the loop keeps on the GPU (each the size of the network's weights: 34 MB at
# fgself-284's 8.5M). Older ones are dropped there and told to the loop (it forgets them), and if a game still asks for
# one, it is loaded again from its file (KEEP_VERSIONS of those). A version every ~75 s in fgself-284, its longest game
# 7.4 minutes of wall time: 8 versions are ~10 minutes. (All 40 had been kept, ~1.4 GB of the GPU's.)
KEEP_ON_GPU = 8


def stale_versions(keys, run_dir: str | Path, keep: int = KEEP_VERSIONS) -> list[str]:
    """Of the snapshots the loop keeps (their keys, paths), the exploiters' versions past each one's newest `keep`
    (selfplay.publish_exploiter's exploiter/<version>.pt, publish_league_exploiter's league-exploiters/<i>/<version>.pt):
    no game plays them now, and each holds ~13 MB of the GPU's (one every 8 updates of each exploiter, for good)."""
    run_dir = Path(run_dir)
    dirs = (run_dir / "exploiter", run_dir / "league-exploiters")
    groups: dict[Path, list[str]] = {}
    for k in keys:
        p = Path(k)
        if p.stem.isdigit() and (p.parent == dirs[0] or p.parent.parent == dirs[1]):
            groups.setdefault(p.parent, []).append(k)
    return [k for ks in groups.values() for k in sorted(ks)[:-keep]]


def memory_width(config: dict) -> int:
    """A network's memory state's width in the rows (its d with a memory core, else none)."""
    return int(config["d"]) if config.get("memory") else 0


def check_memory_widths(current: dict, others: list) -> None:
    """The past snapshots' architectures (`others`: their configs) against the run's network's (`current`): the shared
    rows hold the run's network's memory width, and the loop gives each call its own (narrower: the rest of its row);
    a wider one would lose its memory's tail every step (csrc/infer_loop.cpp), so it is refused here, before a game. (A
    run's network without memory: the rows hold none, and every snapshot's memory starts from zeros each step, as in
    the Python server's rows.)"""
    room = memory_width(current)
    if not room:
        return
    wide = sorted({(memory_width(c), c.get("layers")) for c in others if memory_width(c) > room})
    if wide:
        raise RuntimeError(f"past snapshots with a wider memory than the run's network's {room} ((width, layers): {wide}): "
                           f"the shared rows hold the run's width (play them in a run of their width)")


def build_source(src: Path) -> tuple[Path, str | None]:
    """The source to build: a copy in a folder named by its hash (torch's cache: ~/.cache/torch_extensions/<python,
    cuda>/w3_infer_loop-<hash>/), where torch builds it. One build a source, shared by the checkouts that have it (a
    pinned launch's, codepin.py, and the main tree's: the same path, so none rebuilds another's), and none rebuilt
    under a process that has it loaded when another checkout's source differs. The headers beside it (past_hold.h)
    count as the source and are copied with it. -> (the source, its build folder; the source itself and None, torch's
    default folder, if torch's private helper is gone)"""
    import hashlib

    data = src.read_bytes()
    headers = sorted(src.parent.glob("*.h"))
    digest = hashlib.sha1(data)
    for h in headers:
        digest.update(h.read_bytes())
    try:
        from torch.utils.cpp_extension import _get_build_directory
        d = Path(_get_build_directory(f"w3_infer_loop-{digest.hexdigest()[:12]}", False))
    except Exception:  # noqa: BLE001
        return src, None
    for f in [*headers, src]:  # (the source last: its copy there means the whole set is)
        copy, body = d / f.name, f.read_bytes()
        if not copy.exists() or copy.read_bytes() != body:
            tmp = copy.with_name(f"{f.name}.{os.getpid()}.tmp")
            tmp.write_bytes(body)
            tmp.replace(copy)
    return d / src.name, str(d)


def extension():
    """The compiled loop (torch's JIT build: once, then from its cache)."""
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        # the CUDA headers and runtime from the pip packages torch depends on: one package per library
        # with CUDA 12 (nvidia/cuda_runtime/...), one for all with CUDA 13 (nvidia/cu13/...)
        nv = Path(torch.__file__).resolve().parent.parent / "nvidia"
        incs = sorted(glob.glob(str(nv / "*" / "include")))
        cudart = sorted(glob.glob(str(nv / "*" / "lib" / "libcudart.so.*")))
        if not cudart:
            raise FileNotFoundError(f"no libcudart in {nv}")
        rt = Path(cudart[-1])
        os.environ["PATH"] = f"{Path.home() / '.local' / 'bin'}:{Path(sys.executable).parent}:{os.environ.get('PATH', '')}"  # (ninja)
        src, build = build_source(Path(__file__).with_name("csrc") / "infer_loop.cpp")
        _EXT = load(name="w3_infer_loop", sources=[str(src)], build_directory=build,
                    extra_include_paths=incs, extra_cflags=["-O2"],
                    extra_ldflags=["-ltorch_cuda", "-lc10_cuda", f"-L{rt.parent}", f"-l:{rt.name}", f"-Wl,-rpath,{rt.parent}"])
    return _EXT


class NativeServer:
    """The server's setup in Python and its loop in C++ (start(), stop(), failed())."""

    def __init__(self, cfg: dict, conns: list, device, split=None):
        from .selfplay import (Inference, Nets, PastNet, SharedRows, infer_rows, past_rows, precision_flags,
                               warm_inference)
        assert cfg.get("shared_rows"), "--infer-native needs --infer-shm 1"
        self.cfg, self.conns, self.device = cfg, conns, device
        self.split = split  # (gpu_split.GpuSplit: the loop's streams in its part of the GPU)
        self.nets = Nets(cfg, device)
        while self.nets.current is None:
            time.sleep(1)
            self.nets.reload()
        self.generator = torch.Generator(device=device)
        self.generator.seed()
        top = cfg["infer_batch"]
        fuse = bool(cfg.get("infer_fuse", 0))
        # --infer-precision: the calls' matmuls in fp32 (as before), TF32, bf16, or bf16 for the trunk with the heads in
        # fp32 (bf16-mixed); both networks' graphs alike. The loop only replays them: a slot's graphs cast the fp32
        # weights copied into it at each call (autocast without its cache)
        prec = precision_flags(cfg.get("infer_precision"))
        self.shared = SharedRows(*cfg["shared_rows"])
        # (--graph-pools 1: each network's graphs in one memory pool: the loop replays a network's calls on its group's
        # stream, one after the other)
        pools = int(cfg.get("graph_pools", 1))
        # (--infer-bf16-weights: the weights that only reach bf16 operations kept as bf16, castonce.py: the current
        # network's own parameters, a past slot's a bf16 flat beside its fp32 one; the snapshots packed alike, so a swap
        # copies both flats)
        cast_once = bool(cfg.get("infer_bf16_weights", 0))
        if cast_once and int(cfg.get("infer_past_stack", 0) or 0):
            raise ValueError("--infer-bf16-weights: the past snapshots' slots, not --infer-past-stack's stacks")
        self.infer = Inference(self.nets, device, top, True, buckets=infer_rows(cfg.get("infer_rows"), top),
                               thread=False, entities=tuple(cfg.get("infer_entities", (48, 96))), fuse=fuse,
                               generator=self.generator, capture_mode="thread_local", pools=pools,
                               explore=bool(cfg.get("explore_bias")), cast_once=cast_once, **prec)
        # (--explore-bias: the current network's graphs decode a learner's biased rows' avail numbers, explore.encode; the
        # loop copies a row's avail as it is, so its rows and widths are as before. The past snapshots' graphs: without)
        prows = past_rows(cfg.get("infer_past_rows"))  # (--infer-past-rows)
        self.past = Inference(self.nets, device, prows[-1], True, buckets=prows, thread=False,
                              entities=tuple(cfg.get("infer_past_entities", (64,))), fuse=fuse,
                              generator=self.generator, capture_mode="thread_local", pools=pools, cast_once=cast_once,
                              **prec)
        self.swap = PastNet(device, slots=cfg.get("infer_past_slots", 1),
                            planner=self.past.bf16_plan if self.past.cast_once else None)
        t0 = time.time()
        league = Path(cfg["run_dir"]) / "league.json"
        keys = [m["path"] for m in json.loads(league.read_text()).get("members", []) if m.get("path")] if league.exists() else []
        # (and the evaluation checkpoints: each architecture gets its slots here, a grown network's anchor and
        # older checkpoints another than the current one's)
        keys = keys + list(cfg.get("eval_checkpoints") or [])
        # --infer-past-stack S: each architecture's past snapshots in S stacked slots, a round's calls of it one call
        # (paststack.PastStack), instead of --infer-past-slots' network copies with a call each
        self.stack = int(cfg.get("infer_past_stack", 0) or 0)
        self.stacks: dict[str, object] = {}  # architecture -> its PastStack
        warm_inference(self.nets, self.infer, self.past, self.swap, keys, past_slots=not self.stack, cap_slots=True)
        if self.stack:
            self._warm_stacks(keys, prec, fuse)
        print(f"native inference: graphs captured in {time.time() - t0:.0f} s"
              + (f" ({len(self.stacks)} architectures' past snapshots in stacks of {self.stack})" if self.stack else ""),
              flush=True)
        self.arch_ids: dict[str, int] = {}
        self.kept: dict[str, tuple] = {}  # past snapshots' weights the loop copies from (kept alive here): (flats:
        # PastNet.pack's, buffers, architecture)
        self.keep_gpu = KEEP_ON_GPU
        self.stats_path = Path(cfg["run_dir"]) / "inference.jsonl"
        self.loop = self._build()
        # the league's snapshots packed now (the loop asks for each at its first call): the networks warm_inference
        # loaded for them dropped, their weights kept once, as the flat the loop copies from (they had stayed loaded
        # beside it: up to --max-past + 2 whole networks)
        for key in dict.fromkeys(keys):
            try:
                self._pack(key)
            except Exception as e:  # noqa: BLE001 (the loop's first call for it tries again, as before)
                print(f"native inference: {key} not packed ahead ({type(e).__name__}: {e})", flush=True)
        self.nets.snapshots.clear()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()  # (what loading them left cached)

    def _warm_stacks(self, keys: list, prec: dict, fuse: bool) -> None:
        """--infer-past-stack: a PastStack for each architecture among the current network and `keys` (their slots start
        with that architecture's first network's weights), every shape's graph captured."""
        from .paststack import PastStack, stack_rows
        archs: dict[str, object] = {}
        for key in [None, *keys]:
            src = self.nets.current if key is None else self.nets.get(key)
            archs.setdefault(arch_key(src.config), src)
        rows = stack_rows(self.cfg.get("infer_past_stack_rows") or "", 16)
        for arch, src in archs.items():
            ps = PastStack(src, self.stack, self.device, rows=rows, entities=tuple(self.cfg.get("infer_past_entities", (64,))),
                           fuse=fuse, generator=self.generator, capture_mode="thread_local", **prec)
            ps.warm()
            self.stacks[arch] = ps

    def _width(self, net, E: int) -> int:
        d = net.config["d"] if net.memory else 0
        return E * (fx.F + 3) + net.config["G"] + 1 + net.config["n_orders"] + d

    def _build(self):
        sh, net = self.shared, self.nets.current
        check_memory_widths(net.config, [h[0].config for h in self.swap.hosts.values()]
                            + [ps.config for ps in self.stacks.values()])
        ext = extension()
        loop = ext.Loop()
        d = net.config["d"] if net.memory else 0
        loop.set_rows([a.ctypes.data for a in (sh.ent, sh.typ, sh.cur, sh.glob, sh.n_own, sh.avail, sh.h, sh.out)],
                      fx.MAX_ENT, fx.F, fx.MAX_OWN, net.config["G"], net.config["n_orders"], d)
        loop.set_fds([c.fileno() for c in self.conns])
        loop.set_live(self.infer.max_batch, list(self.infer.buckets), list(self.infer.entities), self._stream())
        graphs = self.infer._graphs[net]
        for B in self.infer.buckets:
            for E in self.infer.entities:
                x, graph, out = graphs[(B, self._width(net, E))]
                loop.add_live_shape(B, E, x.shape[1], out.shape[1], graph, x.data_ptr(), out.data_ptr())
        for (arch, slot), (slot_net, flat, buffers, _) in sorted(self.swap.hosts.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            a = self.arch_ids.setdefault(arch, len(self.arch_ids))
            dst = self.swap.dst(arch, slot)  # (its fp32 flat, with --infer-bf16-weights its bf16 flat, its buffers)
            k = loop.add_slot(a, self.past.max_batch, list(self.past.buckets), list(self.past.entities), dst,
                              self._stream())
            assert k == slot, (k, slot)
            pg = self.past._graphs[slot_net]
            for B in self.past.buckets:
                for E in self.past.entities:
                    x, graph, out = pg[(B, self._width(slot_net, E))]
                    loop.add_slot_shape(a, k, B, E, x.shape[1], out.shape[1], graph, x.data_ptr(), out.data_ptr())
        for arch, ps in self.stacks.items():  # (--infer-past-stack)
            a = self.arch_ids.setdefault(arch, len(self.arch_ids))
            loop.add_stack(a, ps.S, list(ps.rows), list(ps.entities), [ps.dst(s) for s in range(ps.S)], self._stream())
            for (B, E), (x, graph, out) in sorted(ps.graphs.items()):
                loop.add_stack_shape(a, B, E, x.shape[1], out.shape[1], graph, x.data_ptr(), out.data_ptr())
        loop.set_callbacks(self._reload, self._snapshot, self._stats)
        loop.period = self.cfg.get("infer_period", 0.0)
        loop.past_period = self.cfg.get("infer_past_period", 0.0)
        loop.version = self.nets.version
        return loop

    def _stream(self) -> int:
        """A stream for one of the loop's groups (0: a high-priority one from torch's pool, made by the loop)."""
        if self.split is None:
            return 0
        return self.split.stream(0, min(torch.cuda.Stream.priority_range())).cuda_stream

    def _reload(self) -> int:  # (from the loop's thread, the GIL held, on the current network's stream)
        self.nets.reload()
        return int(self.nets.version)

    def _pack(self, key: str) -> tuple:
        """A past snapshot's weights as the loop copies them into a slot (kept here): (flats, buffers, architecture).
        The network loaded for it is not kept (Nets' cache of snapshots: popped), only its flat weights and buffers.
        The flats as its architecture's slots hold them (PastNet.pack: one fp32 flat; with --infer-bf16-weights the
        other parameters' fp32 flat and the bf16 one)."""
        if key not in self.kept:
            src = self.nets.get(key)
            flats = self.swap.pack(src)  # (laid out as the slots' own: PastNet, flat_layout)
            self.kept[key] = (flats, list(src.buffers()), arch_key(src.config))
            self.nets.snapshots.pop(key, None)
        return self.kept[key]

    def _drop_stale(self, key: str) -> list[str]:
        """The exploiters' versions past each one's newest KEEP_ON_GPU (not `key`) dropped from the GPU -> their keys,
        for the loop to forget (a game that asks for one again: loaded anew, _snapshot). After the GPU's work so far:
        a slot's copy from one may still be queued."""
        stale = [k for k in stale_versions(list(self.kept), self.cfg["run_dir"], self.keep_gpu) if k != key]
        if stale:
            if torch.device(self.device).type == "cuda":
                torch.cuda.synchronize(self.device)
            for k in stale:
                del self.kept[k]
        return stale

    def _snapshot(self, key: str):  # (from the loop's thread: a past snapshot it has not seen yet, or one it forgot)
        flats, buffers, arch = self._pack(key)
        forget = self._drop_stale(key)
        if torch.device(self.device).type == "cuda":
            torch.cuda.current_stream().synchronize()  # (made before the loop's streams copy from them)
        if arch not in self.arch_ids:
            raise RuntimeError(f"a past snapshot of an architecture without slots: {key}")
        return self.arch_ids[arch], [(f.data_ptr(), f.numel() * f.element_size()) for f in flats] + \
            [(b.data_ptr(), b.numel() * b.element_size()) for b in buffers], forget

    def _stats(self, s: dict) -> None:
        dt = max(s["dt"], 1e-9)
        calls, rows, rounds = max(s["calls"], 1), max(s["rows"], 1), max(s["rounds"], 1)
        with open(self.stats_path, "a") as f:
            f.write(json.dumps({"time": time.time(), "calls_per_s": round(s["calls"] / dt, 1),
                                "rows_per_s": round(s["rows"] / dt, 1), "rows_per_call": round(s["rows"] / calls, 2),
                                "rounds_per_s": round(s["rounds"] / dt, 1), "past_calls_per_s": round(s["past"] / dt, 1),
                                "round_ms": round(1000 * s["busy"] / rounds, 2), "wait_ms": round(1000 * s["wait"] / rounds, 2),
                                "busy": round(1 - s["idle"] / dt, 3), "entities": round(s["ents"] / rows, 1),
                                "entities_max_mean": round(s["ents_max"] / calls, 1), "native": True,
                                # the past snapshots' calls: their rows, the wait in the hold (--infer-past-period-ms), the
                                # weights copied into slots; each kind's calls by widest row and by rows (8 a bin)
                                "past_rows_per_s": round(s["past_rows"] / dt, 1),
                                "past_rows_per_call": round(s["past_rows"] / max(s["past"], 1), 2),
                                "past_held_ms": round(1000 * s["held_wait"] / max(s["held_rows"], 1), 2),
                                "past_swaps_per_s": round(s["swaps"] / dt, 1),
                                **({"past_stacked_per_s": round(s["stacked"] / dt, 1)} if self.stack else {}),
                                "calls_by_entities": s["wide"], "calls_by_rows": s["nrows"],
                                # rounds launched while the learner was idle / in its update: latency and GPU time
                                **{f"{k}_{ph}": round(1000 * s[k][i] / max(s["n"][i], 1), 2)
                                   for k in ("lat", "gpu", "launch", "tail") for i, ph in enumerate(("idle", "update"))},
                                "rounds_update_share": round(s["n"][1] / max(s["n"][0] + s["n"][1], 1), 2)}) + "\n")

    def start(self) -> None:
        self.loop.start()

    def stop(self) -> None:
        self.loop.stop()

    def failed(self) -> str | None:
        return self.loop.error() if self.loop.failed() else None
