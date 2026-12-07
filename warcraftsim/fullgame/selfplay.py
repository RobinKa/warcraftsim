"""Self-play reinforcement learning on whole games, from a behavior-cloned policy (after AlphaStar).

    python3 -m warcraftsim.fullgame.selfplay --name fgself-1 --init runs/bc/fullgame-1/policy.pt

(the torch Python). Actor processes play games on the duel map and send trajectories to the
learner (this process), which trains the policy and a value head with PPO:
* Actors: each runs a few games (threads) and batches its agents' network calls on the GPU. An
  agent sees and orders as the clone does in fullgame/play.py (play.BCAgent's view and commands).
  Games of one setup (races, built-in AI or not) run one after another in one process
  (GameInstance.restart reloads the map). Actors on other machines (--remote-games,
  fullgame/remoteactor.py there) send their calls and steps over TCP to a gateway here (fullgame/gateway.py).
* The league (league.json): the learner plays itself (both sides train), past snapshots
  (prioritized fictitious self-play: the ones it beats less, more often) and the built-in AI (a
  fixed anchor: the win rate against it is the run's yardstick, "script:ai-<difficulty>").
* Reward: +1 for a win, -1 for a loss, 0 for a tie (the time limit).
* PPO per unit: each own unit's decision (its order, and the targets that order uses) has its own
  clipped ratio; they share the step's advantage (GAE, computed by the actors with the values
  they acted with).
* A KL term towards the behavior-cloned policy (AlphaStar's towards its supervised policy) keeps
  the policy near what it learned from the AI; the value head starts untrained, so the first
  updates train the value only (--value-warmup).

Writes runs/<name>/ as the dashboard reads it: run.json, train.jsonl, episodes.jsonl,
league.json, checkpoints/<agent steps>.pt (play.py and further runs can load them).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import ctypes
import json
import math
import os
import queue
import random
import struct
import subprocess
import sys
import threading
import time
import traceback
import types
import weakref
from collections import Counter, deque
from functools import lru_cache
from itertools import accumulate, repeat
from operator import attrgetter, eq, itemgetter
from pathlib import Path
from typing import Callable

import numpy as np
import torch

# torch.compile's caches on disk (by default under /tmp, a RAM disk on this machine: lost at every reboot, ~1 GB of
# memory held): the inference calls' and the update's compiled kernels are loaded from here at a restart
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache" / "torchinductor"))

from . import drills
from . import explore as xplore
from . import features as fx
from . import modes as zmodes
from . import late as late_game
from . import lateexpand
from . import probe as probe_mod
from . import policyspec
from . import scenarios
from . import strategy as strat
from .collect import claim_slot
from .costs import order_costs, research_steps
from . import featnative
from . import macros
from . import techtree
from .featnative import addr as _faddr, lib as _featlib, to_f16, to_f32_into as _to_f32_into
from .trace import DEAD_FLAG, Production, material, research_material, research_values, shaped_extras, trace_step, unit_values, worker_valued  # noqa: F401
from .play import unit_rows
from .model import (VALUE_INIT_WIDTH, VALUE_MAX, VALUE_MIN, VALUE_SIGMA, FullGameNet, act, adapt_config, anchor_kl,
                    arch_key, evaluate, fine_head, load, point_parts, pointer_label_ok, trained, value_ce)
from .teacher import Teacher, lumber_short, pace as teacher_pace
from ..native import unit_from_row
from .neutral import MERCENARIES as _MERCENARIES
from ..protocol import Build as _Build, Buy as _Buy, ImmediateOrder as _ImmediateOrder, TargetOrder as _TargetOrder, \
    rawcode as _rawcode
from ..rl.league import Member, pfsp_weight

# (resolved: a launch runs from a pinned checkout (codepin.py) whose runs is a link to the main tree's, and the
# paths it writes (league.json, exploiter.json, run.json) stay the main tree's: they outlive the checkout)
RUNS = (Path(__file__).resolve().parents[2] / "runs").resolve()


# ---- actors ---------------------------------------------------------------------------------------

LIVE = ("current", "exploiter")  # the networks the learner trains (published, reloaded); else past snapshots


class Nets:
    """An actor's networks: the learner's current weights and its exploiter's (reloaded when the
    learner publishes new ones) and past snapshots (a few, most recently used)."""

    def __init__(self, cfg: dict, device):
        self.cfg, self.device = cfg, device
        self.current_path = Path(cfg["run_dir"]) / "current.pt"
        self.exploiter_path = Path(cfg["run_dir"]) / "exploiter.pt"
        self.current: FullGameNet | None = None
        self.exploiter: FullGameNet | None = None
        self.version = self.exploiter_version = -1
        self.mtime = self.exploiter_mtime = 0.0
        self.checked = 0.0
        self.snapshots: dict[str, FullGameNet] = {}
        self.reload()

    def _live(self, path: Path, net: FullGameNet | None, version: int, mtime: float) -> tuple:
        try:
            m = path.stat().st_mtime
        except FileNotFoundError:
            return net, version, mtime
        if m == mtime:
            return net, version, mtime
        for _ in range(3):
            try:
                ck = torch.load(path, map_location=self.device, weights_only=False)
                break
            except (EOFError, RuntimeError, OSError):  # being replaced
                time.sleep(0.2)
        else:
            return net, version, mtime
        if net is None:
            net = FullGameNet(**ck["config"]).to(self.device).eval()
        net.load_state_dict(ck["model"])  # (in place: CUDA graphs captured from it stay valid)
        return net, ck["version"], m

    def vocab(self) -> dict:
        if not hasattr(self, "_vocab"):
            self._vocab = json.loads(Path(self.cfg["vocab"]).read_text())
        return self._vocab

    def reload(self) -> None:
        self.checked = time.time()
        self.current, self.version, self.mtime = self._live(self.current_path, self.current, self.version, self.mtime)
        if self.cfg.get("exploiter_share", 0) > 0:
            self.exploiter, self.exploiter_version, self.exploiter_mtime = self._live(
                self.exploiter_path, self.exploiter, self.exploiter_version, self.exploiter_mtime)

    def live_version(self, key: str) -> int:
        return self.version if key == "current" else self.exploiter_version if key == "exploiter" else -1

    def get(self, key: str) -> FullGameNet:
        if key in LIVE:
            if time.time() - self.checked > 5.0:
                self.reload()
            return self.current if key == "current" else self.exploiter
        net = self.snapshots.pop(key, None)
        if net is None:  # (--neutral: its orders in the run's vocabulary's order, as the games decode them)
            net, _ = load(key, self.device, vocab=self.vocab() if fx.NEUTRAL else None)
        self.snapshots[key] = net  # most recently used last
        # the whole league stays loaded (~8 MB each on the GPU): with a cache of 4 and 8+ snapshots
        # it reloaded one from disk on almost every call (83% of an actor's time, the games waiting)
        while len(self.snapshots) > self.cfg["max_past"] + 2:
            self.snapshots.pop(next(iter(self.snapshots)))
        return net


INFER_ROWS = (8, 24, 64)  # the rows the current network's calls pad to (--infer-rows; a CUDA graph per entity count each)
INFER_PRECISIONS = ("fp32", "tf32", "bf16", "bf16-mixed")  # --infer-precision


def precision_flags(prec: str | None) -> dict:
    """--infer-precision -> Inference's keyword arguments (bf16, tf32, mixed); empty or None: fp32."""
    prec = prec or "fp32"
    if prec not in INFER_PRECISIONS:
        raise ValueError(f"--infer-precision {prec}: one of {', '.join(INFER_PRECISIONS)}")
    return {"bf16": prec == "bf16", "tf32": prec == "tf32", "mixed": prec == "bf16-mixed"}


def infer_rows(rows, top: int) -> tuple[int, ...]:
    """--infer-rows: the row counts the current network's calls pad to (the smallest that fits), sorted, each from 1 to
    `top` and `top` always (the inference loop cuts a network's rows into calls of at most `top`). `rows`: the flag's
    text, a list of numbers, or empty (INFER_ROWS)."""
    if isinstance(rows, str):
        rows = [int(x) for x in rows.split(",") if x.strip()]
    given = {int(x) for x in rows or ()}
    if any(b < 1 or b > top for b in given):
        raise ValueError(f"--infer-rows {sorted(given)}: each from 1 to {top}")
    return tuple(sorted((given or {b for b in INFER_ROWS if b <= top}) | {top}))


PAST_ROWS = (4, 16)  # the rows a past snapshot's calls pad to (--infer-past-rows; a CUDA graph per entity count each)


def past_rows(rows) -> tuple[int, ...]:
    """--infer-past-rows: the row counts the past snapshots' calls pad to, sorted; the largest is also the most a call
    takes (more rows: several calls). `rows`: the flag's text, a list, or empty (PAST_ROWS: 4 and 16). 99.7% of
    fgself-284's past calls had at most 4 rows; with each slot's graphs in one memory pool (--graph-pools 1) that pool
    holds its largest graph's peak, the 16 rows' one: --infer-past-rows 4 makes it the 4 rows' (a call of 5-16 rows
    then two to four calls, each row's answer the same; only which random numbers sample it change, as with any
    bucket)."""
    if isinstance(rows, str):
        rows = [int(x) for x in rows.split(",") if x.strip()]
    given = {int(x) for x in rows or ()}
    if any(b < 1 or b > 64 for b in given):
        raise ValueError(f"--infer-past-rows {sorted(given)}: each from 1 to 64")
    return tuple(sorted(given or PAST_ROWS))


@contextlib.contextmanager
def matmul_precision(tf32: bool):
    """float32 matrix multiplies on the TF32 tensor cores inside (--infer-precision tf32): the inference calls are
    compiled and their CUDA graphs captured in it, and a graph keeps the cuBLAS kernels it was captured with. Outside,
    the process's setting as it was (the learner's update: bf16 autocast, its fp32 matmuls IEEE as before). Set
    through torch.set_float32_matmul_precision, whose legacy and per-backend flags agree (setting only
    torch.backends.cuda.matmul.fp32_precision made torch's own reads of allow_tf32 raise), and put back exactly."""
    if not tf32:
        yield
        return
    b = torch.backends
    old = (torch.get_float32_matmul_precision(), b.cuda.matmul.fp32_precision, b.mkldnn.matmul.fp32_precision)
    torch.set_float32_matmul_precision("high")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old[0])
        b.cuda.matmul.fp32_precision, b.mkldnn.matmul.fp32_precision = old[1], old[2]


OWN_STREAMS: list[int] = []  # the streams own_stream made (their handles): never destroyed, see own_stream
_POOL_FALLBACK: list[str] = []  # (why own_stream fell back to torch's pool, once said)


def _new_stream(device: torch.device, priority: int) -> int:
    """A new non-blocking CUDA stream on `device` (the runtime's, through cuda.bindings: torch's own dependency) -> its
    handle."""
    from torch.cuda._utils import _check_cuda_bindings, _cuda_bindings_runtime as rt
    if rt is None:
        raise RuntimeError("cuda.bindings is not available")
    with torch.cuda.device(device):
        return int(_check_cuda_bindings(rt.cudaStreamCreateWithPriority(rt.cudaStreamNonBlocking, int(priority))))


def own_stream(device, priority: int = 0) -> torch.cuda.Stream:
    """A CUDA stream no other caller gets: for capturing CUDA graphs on (Inference's networks, the past snapshots'
    stacks, the learner's update). torch.cuda.Stream hands out the streams of a pool, 32 a priority, round robin: the
    33rd is the first again. cuBLAS's workspace is torch's per (handle, stream), and a graph keeps the one of the stream
    it was captured on, so two graphs captured on one stream count their split-K kernels in the same memory: replayed
    side by side, one waits forever (the GPU at 100%) or reads the other's partial sums (NaNs, illegal addresses).
    With a third architecture's past snapshot slots (a grown network's league: 31 capture streams) the learner's update
    graphs were captured on the current network's stream (fgself-278..280's NaNs, 282's deadlock in its first update),
    and the Python server's ~42 lazily made streams wrapped mid-run (fgself-283's illegal memory access). Kept for the
    process's life: torch frees a capture stream's workspace when one of its graphs is destroyed (CUDAGraph::reset), by
    the stream's handle, so a handle must never come back for another. Without one of its own (no cuda.bindings): the
    pool's, as before, said once."""
    device = torch.device(device)
    try:
        handle = _new_stream(device, priority)
    except Exception as e:  # noqa: BLE001 (the pool's, as before)
        if not _POOL_FALLBACK:
            _POOL_FALLBACK.append(f"{type(e).__name__}: {e}")
            print(f"own_stream: torch's pool's streams ({_POOL_FALLBACK[0]}): CUDA graphs captured on its 33rd and "
                  f"its first share cuBLAS's workspace", flush=True)
        return torch.cuda.Stream(device=device, priority=priority)
    OWN_STREAMS.append(handle)
    return torch.cuda.ExternalStream(handle, device)


def packed_call(net: FullGameNet, x: torch.Tensor, G: int, NO: int, d: int, bf16: bool, generator, guided: bool,
                mixed: bool, noise: dict | None = None, explore: bool = False) -> torch.Tensor:
    """The network's act() from one packed input [B, W] (Inference._launch's rows) to one packed output [B, cols]: its
    calls' function (Inference._fn; paststack.PastStack's per slot). `noise`: act's draws made by the caller (model.act).
    `explore` (--explore-bias, Inference(explore=True)): the rows' avail numbers carry a bias over the order classes
    (explore.encode), added to the order logits after the masks (act's order_bias); a row without one adds zeros."""
    # one tensor in and one out: each copy to or from the GPU is a driver call of its own
    # (seven inputs were seven, seven outputs seven waits)
    B = x.shape[0]
    E = (x.shape[1] - G - 1 - NO - d) // (fx.F + 3)
    a = E * fx.F
    ent, glob = x[:, :a].reshape(B, E, fx.F), x[:, a:a + G]
    a += G
    typ, cur, mask = x[:, a:a + E].long(), x[:, a + E:a + 2 * E].long(), x[:, a + 2 * E:a + 3 * E] > 0.5
    a += 3 * E
    n_own, avail = x[:, a].long(), x[:, a + 1:a + 1 + NO] > 0.5
    # (class 0, "none", always available, carries flags: 2 marks a shared-noise game's row; with guide,
    # + 10 * round(10 * w) a guidance weight w)
    flag = x[:, a + 1]
    tens = torch.floor(flag / 10.0) if guided else torch.zeros_like(flag)
    shared = flag - 10.0 * tens > 1.5
    guide = torch.where(tens > 0, tens / 10.0, torch.ones_like(tens)) if guided else None
    bias = xplore.decode(x[:, a + 1:a + 1 + NO]) if explore else None  # (--explore-bias: avail's numbers past 50)
    # (cache_enabled False: each call casts the weights it reads, so weights copied into them, a reloaded
    # network's or a past snapshot's into its slot, are what the graph computes with)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        out = act(net, ent, typ, cur, mask, glob, n_own, avail, x[:, a + 1 + NO:] if d else None,
                  generator=generator, shared=shared, guide=guide, heads_fp32=mixed,
                  **({"noise": noise} if noise is not None else {}),
                  **({"order_bias": bias} if bias is not None else {}))
    return torch.cat([out["order"].float(), out["tgt"].float(), out["bx"].float(), out["by"].float(),
                      out["logp"].float(), out["value"].float()[:, None], out["entropy"].float()[:, None]]
                     + ([out["h"].float()] if d else []), 1)


class Inference:
    """Batches the network calls of an actor's agents (one per game side) on the GPU."""

    def __init__(self, nets: Nets, device, max_batch: int, compile_: bool = True, buckets: tuple[int, ...] | None = None,
                 thread: bool = True, entities: tuple[int, ...] = (fx.MAX_ENT,), shared: "SharedRows | None" = None,
                 fuse: bool = False, bf16: bool = False, generator: torch.Generator | None = None,
                 capture_mode: str = "global", guide: bool = False, tf32: bool = False, mixed: bool = False,
                 pools: int = 1, explore: bool = False, cast_once: bool = False):
        """`buckets`: the batch sizes its compiled calls pad to (the smallest that fits; default: just
        max_batch); `entities`: likewise the entity counts (a call padded 4 rows of ~47 entities to
        16 x 160: ~50 times the attention). `thread` False: no batching thread of its own (the
        inference server calls _forward). `pools` (--graph-pools): 1, a network's graphs share one memory pool; 0, a
        pool each (as before). `cast_once` (--infer-bf16-weights, with bf16 or bf16-mixed: castonce.py): a network's
        weights that its calls read only through autocast's casts to bf16 kept as bf16 (the current network's own
        parameters made bf16 before its first call; a past snapshot slot's by PastNet, with bf16_plan), so the calls do
        not cast them again each time: the same answers bit for bit."""
        self.nets, self.device, self.max_batch = nets, device, max_batch
        # guide: rows can carry a classifier-free guidance weight (model.act; --eval-guide): every call then runs the
        # network twice, so only the evaluation worker's (its games are all evaluation games)
        self.guide = guide
        # explore (--explore-bias): its calls read a bias over the order classes from the rows' avail numbers
        # (explore.encode: a learner's biased game's rows; any other row's add zeros). The current network's calls
        # alone: only the learner's rows carry one (a past snapshot's Inference, an evaluation worker's: without)
        self.explore = bool(explore)
        self.shared = shared  # view steps given as {"n", "n_own", "row"}: their rows there
        # fuse: the call compiled (torch.compile, inductor: fused kernels) before its CUDA graph is captured.
        # A call was ~150 small kernels on ~10 rows: the GPU waited between them more than it computed.
        self.fuse = fuse and device.type == "cuda"
        if self.fuse:  # (one compile per network object and shape, of the same function: past 8 the rest ran unfused;
            # and the code object's total, which more row and entity buckets reach: per network rows x entities, and
            # 2 x 5 per past slot and architecture)
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 256)
            torch._dynamo.config.accumulated_recompile_limit = max(torch._dynamo.config.accumulated_recompile_limit, 1024)
        # bf16: the network's matmuls in bfloat16 (tensor cores); the sampling and log-probabilities stay fp32
        self.bf16 = (bf16 or mixed) and device.type == "cuda"
        # mixed (--infer-precision bf16-mixed): bf16 for the trunk alone (the encoders, the transformer, the memory core),
        # the heads in fp32 (model.act's heads_fp32: no bf16 rounding of their logits and the value), their matmuls TF32
        self.mixed = mixed and self.bf16
        # tf32: the float32 matmuls on TF32 tensor cores (inputs rounded to 10 bits of mantissa, fp32 sums), set while a
        # call is compiled and captured (matmul_precision); the rest of the call in fp32 as before
        self.tf32 = device.type == "cuda" and ((tf32 and not self.bf16) or self.mixed)
        # cast_once (--infer-bf16-weights): the bf16 weights cast once (castonce.py); nothing to do without bf16
        self.cast_once = bool(cast_once) and self.bf16
        self.plan_notes: dict[str, str] = {}  # architecture -> what bf16_plan found (said once)
        # generator: the sampling's random numbers (an inference thread in the learner's process: the learner's
        # dropout uses the default one, and a capture in one thread must not see the other's draws);
        # capture_mode "thread_local": the other thread's CUDA calls go on while a graph is captured
        self.generator, self.capture_mode = generator, capture_mode
        self.buckets = tuple(sorted(buckets or (max_batch,)))
        self.entities = tuple(sorted(set(entities) | {fx.MAX_ENT}))
        self._hosts: dict[tuple, torch.Tensor] = {}
        self._used: dict[tuple, int] = {}  # the host buffers taken since the last wait() (or begin())
        self.bank = 0  # which set of host buffers: two rounds in flight use two (inference_main's pipeline)
        # the calls as CUDA graphs (one launch instead of ~150 kernels: the network is small, its calls
        # latency-bound). Graphs need fixed shapes: the batch and the entities padded to a bucket.
        # Captured from the eager network, per network and shape, in well under a second. (torch.compile's
        # "reduce-overhead" graphs took 10-20 s a shape, the games waiting, and its guards 0.3 ms a call.)
        self.compile = compile_ and device.type == "cuda"
        self._fns = weakref.WeakKeyDictionary()  # net -> its packed act
        self._graphs = weakref.WeakKeyDictionary()  # net -> {(batch, width): (input, graph, output)}
        # net -> the stream its graphs are captured on: a graph keeps the cuBLAS workspace of the stream it was
        # captured on, and two networks' graphs replayed side by side must not share one (CUDA 13's cuBLAS picks
        # split-K kernels that count in it: two at once and one waited forever, the GPU at 100%). One of its own
        # (own_stream): torch's pool gives its first stream again as its 33rd (capture_stream)
        self._capture = weakref.WeakKeyDictionary()
        # net -> the memory pool all its graphs are captured into (pools 1, --graph-pools): a network's calls run one
        # after the other on one stream (the C++ loop's group stream, launch_round's per network or slot, this object's
        # thread), so its graphs' intermediates can share memory, as the learner's update graphs of every width do.
        # A pool of its own for each graph (pools 0, as before) kept each shape's peak for good: ~30 graphs of the
        # current network and 6 a past snapshot slot (30 slots in a three-architecture league), each at least a 2 MiB
        # and a 20 MiB segment of the caching allocator. Captured on the network's one capture stream, as sharing
        # needs (the allocator reuses a pool's blocks only on the stream they were made on)
        self.pools = int(pools)
        self._pools = weakref.WeakKeyDictionary()
        self.q: queue.Queue = queue.Queue()
        if thread:
            threading.Thread(target=self._run, daemon=True).start()

    def request(self, items: list[tuple[str, dict]]) -> list[dict]:
        """[(net key, a view step)] -> [{order, tgt, bx, by, logp (per own unit), value, version}]
        (and the new state "h" for a network with memory, from the step's "h": the last one or None)."""
        done = threading.Event()
        out: list = [None] * len(items)
        for k, (key, st) in enumerate(items):
            self.q.put((key, st, out, k, done, len(items)))
        done.wait()
        return out

    def _run(self) -> None:
        pending: dict[int, int] = {}
        while True:
            batch = [self.q.get()]
            deadline = time.time() + 0.003  # a few ms for the other games' agents
            while True:
                try:
                    batch.append(self.q.get(timeout=max(0.0, deadline - time.time())))
                except queue.Empty:
                    break
            groups: dict[str, list] = {}
            for item in batch:
                groups.setdefault(item[0], []).append(item)
            for key, items in groups.items():
                try:
                    results = self._forward(self.nets.get(key), [it[1] for it in items])
                except Exception:  # noqa: BLE001 (the games must not hang on it)
                    traceback.print_exc()
                    results = [None] * len(items)
                version = self.nets.live_version(key)
                for (key_, st, out, k, done, n), res in zip(items, results):
                    if res is not None:
                        res["version"] = version
                    out[k] = res
                    pending[id(out)] = pending.get(id(out), 0) + 1
                    if pending[id(out)] == n:
                        del pending[id(out)]
                        done.set()

    def _forward(self, net: FullGameNet, sts: list[dict]) -> list[dict]:
        handle = self._launch(net, sts)
        self.wait()
        return self._finish(handle)

    def bf16_plan(self, net: FullGameNet) -> list[str]:
        """--infer-bf16-weights: the parameters of `net` (fp32) its calls read only through autocast's casts to bf16
        (castonce.plan: traced on one eager call of this object's kind, packed_call with its flags, and checked bit for
        bit against `net` as it is on its device) -> their names; none without bf16 or when the check fails (said)."""
        if not self.cast_once:
            return []
        from . import castonce
        from .paststack import blank_rows, pack_rows
        G, NO, d = net.config["G"], net.config["n_orders"], net.config["d"] if net.memory else 0
        E = min(self.entities)
        rng = np.random.default_rng(0)
        steps = [{"n": n, "n_own": min(n, fx.MAX_OWN) // 2 + 1, "ent": (0.1 * rng.random((n, fx.F))).astype(np.float32),
                  "type": rng.integers(0, net.config["n_types"], n), "cur": rng.integers(0, net.config["n_cur"], n),
                  "glob": (0.1 * rng.standard_normal(G)).astype(np.float32), "avail": None,
                  "h": (0.1 * rng.standard_normal(d)).astype(np.float32) if d else None, "shared_noise": k % 2 == 1}
                 for k, n in enumerate((E, max(2, E // 2), max(2, E // 3)))]
        x = blank_rows(net, len(steps), E)
        pack_rows(net, x, steps, E)
        x = x.to(self.device)
        flags = {"explore": True} if self.explore else {}

        def call(m):
            gen = torch.Generator(device=self.device)
            gen.manual_seed(1234)
            with matmul_precision(self.tf32):
                return packed_call(m, x, G, NO, d, self.bf16, gen, self.guide, self.mixed, **flags)
        if self.device.type == "cuda":  # (on the network's capture stream, as its first calls: _graph)
            stream = self.capture_stream(net)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                names, note = castonce.plan(net, call)
            torch.cuda.current_stream().wait_stream(stream)
        else:
            names, note = castonce.plan(net, call)
        key = arch_key(net.config)
        if self.plan_notes.get(key) != note:
            self.plan_notes[key] = note
            print(f"--infer-bf16-weights: {note} ({net.config.get('layers')} layers, d {net.config.get('d')})", flush=True)
        return names

    def _fn(self, net: FullGameNet):
        """The network's act() from one packed input to one packed output."""
        if net not in self._fns:
            if self.cast_once and not getattr(net, "_past_slot", False) and not getattr(net, "_cast_once", False):
                # (--infer-bf16-weights: the current network's own parameters made bf16 before its first call, so before
                # its graphs; a reload's fp32 weights are copied into them, rounded as autocast rounds them. A past
                # snapshot slot's: PastNet's, views of its bf16 flat)
                from . import castonce
                castonce.to_bf16(net, self.bf16_plan(net))
                net._cast_once = True
            G, NO, d = net.config["G"], net.config["n_orders"], net.config["d"] if net.memory else 0
            ref = weakref.ref(net)  # (not the network itself: the entry would keep it alive)
            bf16, gen, guided, mixed, explore = self.bf16, self.generator, self.guide, self.mixed, self.explore

            def packed_act(x):
                return packed_call(ref(), x, G, NO, d, bf16, gen, guided, mixed,
                                   **({"explore": True} if explore else {}))
            if self.fuse:  # (compiled at the shape's first calls, before its graph's capture)
                packed_act = torch.compile(packed_act, dynamic=False)
            self._fns[net] = packed_act
        return self._fns[net]

    def capture_stream(self, net: FullGameNet) -> torch.cuda.Stream:
        """The stream `net`'s graphs are captured on and their first calls made on: its own (own_stream), so its graphs
        alone keep that stream's cuBLAS workspace. (With torch's pool a network's capture stream had been the 33rd
        stream's too: a past snapshot slot's made later, or the learner's update's in the same process.)"""
        stream = self._capture.get(net)
        if stream is None:
            stream = self._capture[net] = own_stream(self.device)
        return stream

    def graph_pool(self, net: FullGameNet):
        """The memory pool `net`'s graphs are captured into: one for all of them (pools 1), else None (a pool each, as
        torch.cuda.graph makes without one)."""
        if not self.pools:
            return None
        pool = self._pools.get(net)
        if pool is None:
            pool = self._pools[net] = torch.cuda.graph_pool_handle()
        return pool

    def _graph(self, net: FullGameNet, host: torch.Tensor) -> tuple:
        """The call's CUDA graph at the host batch's shape: (its input, the graph, its output). The
        graph reads the network's weights where they are: new ones copied into them are used."""
        per = self._graphs.setdefault(net, {})
        if host.shape not in per:
            fn = self._fn(net)
            x = host.to(self.device)
            stream = self.capture_stream(net)
            with matmul_precision(self.tf32):  # (--infer-precision tf32: compiled and captured with it)
                # (outside the capture: what the first calls set up. On the capture stream too: cuBLAS's workspace is
                # the network's own from the first call on, made outside any graph's memory pool, and the stream the
                # call was asked on, a round's or a torch pool's, never runs a matrix multiply of its own)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        fn(x)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                if self.generator is not None:
                    graph.register_generator_state(self.generator)
                with torch.cuda.graph(graph, pool=self.graph_pool(net), stream=stream,
                                      capture_error_mode=self.capture_mode):
                    out = fn(x)
            per[host.shape] = (x, graph, out)
        return per[host.shape]

    @torch.no_grad()
    def _launch(self, net: FullGameNet, sts: list[dict]) -> tuple:
        """Start a call without waiting for it (-> what _finish needs, after wait()). The server
        starts a round's calls (the current network's and each past snapshot's) one after the other
        and waits once: next to the learner every wait cost a turn of the GPU (a call 2.5 ms, 0.8 alone)."""
        bucket = next((b for b in self.buckets if len(sts) <= b), None)
        fixed = self.compile and bucket is not None
        widest = max(st["n"] for st in sts)
        B, E = (bucket, next(e for e in self.entities if widest <= e)) if fixed else (len(sts), widest)
        G, NO, d = net.config["G"], net.config["n_orders"], net.config["d"] if net.memory else 0
        W = E * (fx.F + 3) + G + 1 + NO + d
        pinned = fixed and self.device.type == "cuda"
        if pinned:  # the same shapes every call: pinned host buffers, reused (a round's calls each their own)
            slot = self._used[(B, W)] = self._used.get((B, W), -1) + 1
            if (B, W, slot, self.bank) not in self._hosts:
                self._hosts[(B, W, slot, self.bank)] = torch.zeros(B, W).pin_memory()
            host = self._hosts[(B, W, slot, self.bank)]
            host.zero_()
        else:
            host = torch.zeros(B, W)
        hb = host.numpy()
        a = E * fx.F
        ent = hb[:, :a].reshape(B, E, fx.F, copy=False)  # (a view)
        glob = hb[:, a:a + G]
        a += G
        typ, cur, mask = (hb[:, a + k * E:a + (k + 1) * E] for k in range(3))
        a += 3 * E
        n_own, avail, hs = hb[:, a], hb[:, a + 1:a + 1 + NO], hb[:, a + 1 + NO:]
        avail[:] = 1.0
        mask[:, 0] = 1.0  # (padding rows: one entity, or attention over nothing gives NaNs)
        if self.shared is not None and "row" in sts[0]:  # the rows gathered at once (zeros past each's entities)
            sh, R = self.shared, len(sts)
            idx = np.fromiter((st["row"] for st in sts), np.int64, R)
            ns = np.fromiter((st["n"] for st in sts), np.int64, R)
            keep = np.arange(E)[None, :] < ns[:, None]
            mask[:R] = keep
            ent[:R] = sh.ent[idx, :E] * keep[..., None]
            typ[:R], cur[:R] = sh.typ[idx, :E] * keep, sh.cur[idx, :E] * keep
            glob[:R], avail[:R] = sh.glob[idx], sh.avail[idx]
            n_own[:R] = np.minimum(sh.n_own[idx], fx.MAX_OWN)
            if d:
                hs[:R] = sh.h[idx, :d]
        else:
            for i, st in enumerate(sts):
                n = st["n"]
                ent[i, :n], typ[i, :n], cur[i, :n], mask[i, :n] = st["ent"], st["type"], st["cur"], 1.0
                glob[i], n_own[i] = st["glob"], min(st["n_own"], fx.MAX_OWN)
                if st.get("avail") is not None:
                    avail[i] = st["avail"]
                if st.get("shared_noise"):  # (see SharedRows.write)
                    avail[i, 0] = 2.0
                if st.get("guide"):  # (--eval-guide: the weight with the flags, see packed_act)
                    avail[i, 0] += 10.0 * round(10.0 * st["guide"])
                xplore.encode(avail[i], st.get("explore"))  # (--explore-bias: as SharedRows.write)
                if d and st.get("h") is not None:  # (none: the game's start, zeros)
                    hs[i] = st["h"]
        own = n_own[:len(sts)].astype(np.int64)
        if pinned:  # queued one behind the other: the input in, the graph, its output out (before it runs again)
            x, graph, packed = self._graph(net, host)
            x.copy_(host, non_blocking=True)
            graph.replay()
            # (the answers' buffer keyed as the input's, by the input's width and its slot: keyed by the answers' own
            # width, two calls of a round padded to 96 and to 160 entities (both 5 x min(MAX_OWN = 96, E) + 2 numbers a
            # row, their slots counted apart) shared one, the last copy won, and the first call read the second's rows)
            key = ("out", B, W, slot, self.bank)
            if key not in self._hosts:
                self._hosts[key] = torch.zeros(B, packed.shape[1]).pin_memory()
            out = self._hosts[key]
            out.copy_(packed, non_blocking=True)
        else:
            with matmul_precision(self.tf32):
                out = self._fn(net)(host.to(self.device))
        return out, own, min(fx.MAX_OWN, E), bool(d)

    def begin(self, bank: int) -> None:
        """A round on this set of host buffers (the other one may still be in flight)."""
        self.bank = bank
        self._used.clear()

    def wait(self, streams: list | None = None) -> None:
        """Until the calls launched (on these streams; default: the current one) are done (sleeping:
        CUDA's default sync spins a core the games need)."""
        if self.device.type == "cuda":
            events = []
            for st in streams or [torch.cuda.current_stream()]:
                done = torch.cuda.Event(blocking=True)
                done.record(st)
                events.append(done)
            for done in events:
                done.synchronize()
        self._used.clear()

    def _finish_shared(self, handle: tuple, rows: list[int], version: int) -> list[tuple]:
        """A call's answers into its rows of the shared memory: [(version, O, memory width)] per row."""
        out, own, O, memory = handle
        p = out.numpy() if out.device.type == "cpu" else out.cpu().numpy()
        R, sh = len(rows), self.shared
        idx = np.asarray(rows, np.int64)
        sh.out[idx, :p.shape[1]] = p[:R]
        width = p.shape[1] - 5 * O - 2 if memory else 0
        return [(version, O, width)] * R

    def _finish(self, handle: tuple) -> list[dict]:
        out, own, O, memory = handle
        p = out.cpu().numpy()
        order, tgt, bx, by = (p[:, k * O:(k + 1) * O].astype(np.int64) for k in range(4))
        logp, value, entropy = p[:, 4 * O:5 * O], p[:, 5 * O], p[:, 5 * O + 1]
        res = []
        for i, o in enumerate(own):
            res.append({"order": order[i, :o], "tgt": tgt[i, :o], "bx": bx[i, :o], "by": by[i, :o],
                        "logp": logp[i, :o].copy(), "value": float(value[i]), "entropy": float(entropy[i])})
            if memory:
                res[-1]["h"] = p[i, 5 * O + 2:].copy()
        return res


ST_FIELDS = ("ent", "type", "cur", "glob", "n", "n_own", "avail", "h", "explore")  # what a call needs of a view step


class SharedRows:
    """The games' requests to the inference server and its answers in shared memory (a file in
    /dev/shm, mapped by each process): a game writes its sides' view steps into rows of its own and
    sends only their numbers; the server gathers a call's rows with a few index operations and writes
    the answers back the same way. (Pickled through the pipes they were ~18% of the server's time and
    ~11% of an actor's, and the server copied its inputs in row by row.) A row is written before its
    message is sent and read after it arrives: the pipe orders them."""

    def __init__(self, path: str, rows: int, G: int, NO: int, d: int, create: bool = False):
        E, F, O = fx.MAX_ENT, fx.F, fx.MAX_OWN
        layout = [("ent", (rows, E, F)), ("typ", (rows, E)), ("cur", (rows, E)), ("glob", (rows, G)), ("n_own", (rows,)),
                  ("avail", (rows, NO)), ("h", (rows, max(d, 1))), ("out", (rows, 5 * O + 2 + max(d, 1)))]
        size = sum(int(np.prod(shape)) for _, shape in layout)
        if create:
            with open(path, "wb") as f:
                f.truncate(4 * size)
        self.mm = np.memmap(path, dtype=np.float32, mode="r+", shape=(size,))
        flat = self.mm.view(np.ndarray)  # (plain arrays over the same pages: a memmap's every slice made another
        at = 0                           # memmap, __array_finalize__ ~5% of an actor's time)
        for name, shape in layout:
            n = int(np.prod(shape))
            setattr(self, name, flat[at:at + n].reshape(shape))
            at += n
        self.spec = (path, rows, G, NO, d)

    def write(self, r: int, st: dict) -> None:
        """A view step into row r (an actor's game; a remote one's entities in float16: F16C's conversion, numpy's
        values)."""
        n = st["n"]
        ent = st["ent"]
        if not (ent.dtype == np.float16 and _to_f32_into(ent, self.ent[r, :n])):
            self.ent[r, :n] = ent
        self.typ[r, :n], self.cur[r, :n] = st["type"], st["cur"]
        self.glob[r], self.n_own[r] = st["glob"], st["n_own"]
        self.avail[r] = st["avail"] if st.get("avail") is not None else 1.0
        if st.get("shared_noise"):  # (class 0 is always available: 2 marks the row, see packed_act)
            self.avail[r, 0] = 2.0
        if st.get("guide"):  # (--eval-guide: the weight with the flags)
            self.avail[r, 0] += 10.0 * round(10.0 * st["guide"])
        # (--explore-bias: a learner's biased game's bias over the order classes, in its available classes' numbers,
        # explore.encode: the C++ loop copies a row's avail as it is, and the current network's calls decode it)
        xplore.encode(self.avail[r], st.get("explore"))
        h = st.get("h")
        self.h[r, :len(h) if h is not None else self.h.shape[1]] = h if h is not None else 0.0

    def answer(self, r: int, n_own: int, info: tuple) -> dict:
        """Row r's answer (an actor's game): info (version, O, memory) from the server."""
        version, O, memory = info
        p, o = self.out[r], min(n_own, fx.MAX_OWN, O)
        # (plain arrays: astype keeps the memmap subclass, and unpickling memmaps cost the learner ~5% of its time. The
        # four choices converted to int64 in one call, each a slice of it; the value and entropy by one tolist: the
        # same numbers, ~half the instructions of a conversion each)
        ints, tail = p[:4 * O].astype(np.int64), p[5 * O:5 * O + 2].tolist()
        res = {"order": ints[:o], "tgt": ints[O:O + o], "bx": ints[2 * O:2 * O + o], "by": ints[3 * O:3 * O + o],
               "logp": p[4 * O:4 * O + o].copy(), "value": tail[0], "entropy": tail[1], "version": version}
        if memory:
            res["h"] = np.array(p[5 * O + 2:5 * O + 2 + memory])
        return res


def pack_request(rid: int, items: list[tuple]) -> bytes:
    """A game's request with shared rows: [(network key, entities, own units, row)] (csrc/infer_loop.cpp's format)."""
    out = [struct.pack("<IB", rid & 0xFFFFFFFF, len(items))]
    for key, n, n_own, row in items:
        kb = key.encode()
        out.append(struct.pack("<HHIH", n, n_own, row, len(kb)) + kb)
    return b"".join(out)


def unpack_request(msg: bytes) -> tuple[int, list[tuple]]:
    rid, count = struct.unpack_from("<IB", msg)
    at, items = 5, []
    for _ in range(count):
        n, n_own, row, kl = struct.unpack_from("<HHIH", msg, at)
        items.append((msg[at + 10:at + 10 + kl].decode(), n, n_own, row))
        at += 10 + kl
    return rid, items


def pack_reply(rid: int, answers: list) -> bytes:
    """[(version, O, memory width) or None (no answer)] for a request's items."""
    return struct.pack("<IB", rid & 0xFFFFFFFF, len(answers)) + b"".join(
        struct.pack("<iHH", *(a if a is not None else (-2, 0, 0))) for a in answers)


def unpack_reply(msg: bytes) -> tuple[int, list]:
    rid, count = struct.unpack_from("<IB", msg)
    out = []
    for k in range(count):
        v, o, w = struct.unpack_from("<iHH", msg, 5 + 8 * k)
        out.append(None if v == -2 else (v, o, w))
    return rid, out


class RemoteInference:
    """An actor's side of the inference server (inference_main): the same request() as Inference, the
    calls made in one process for all the actors' games. Every game thread has a pipe of its own to
    the server and waits on it itself. (Through queues a request took ~32 ms of a 59 ms step, the
    server's call 4.5 of them: a feeder thread and a shared lock on the way in, a feeder, a reader
    thread and an event on the way back, each a wait for some process's GIL.)"""

    def __init__(self, conns: list, shared: SharedRows | None = None, rows: list[int] | None = None):
        """`shared`, `rows`: the view steps go through shared memory, each pipe's game in rows of its own
        (rows[i]: the first of conns[i]'s two)."""
        self.free = list(zip(conns, rows or [0] * len(conns)))
        self.shared = shared
        self.lock = threading.Lock()
        self.local = threading.local()
        self.nets = types.SimpleNamespace(version=-1)  # (the version the server answered with last)

    def request(self, items: list[tuple[str, dict]]) -> list[dict]:
        loc = self.local
        if not hasattr(loc, "conn"):
            with self.lock:
                (loc.conn, loc.row), loc.rid = self.free.pop(), 0
        loc.rid += 1
        sh = self.shared
        if sh is not None:  # (a game's two sides at most: its two rows; binary messages: pack_request)
            assert len(items) <= 2
            for k, (_, st) in enumerate(items):
                sh.write(loc.row + k, st)
            loc.conn.send_bytes(pack_request(loc.rid, [(key, st["n"], int(st["n_own"]), loc.row + k)
                                                       for k, (key, st) in enumerate(items)]))
        else:
            loc.conn.send((loc.rid, [(key, {f: st.get(f) for f in ST_FIELDS}) for key, st in items]))
        while True:
            if not loc.conn.poll(1200):  # (20 minutes: --infer-past-stack's first graph capture took 626 s,
                # and at 5 minutes every waiting game of fgself-272's launch gave up, 163 of them)
                raise RuntimeError("no answer from the inference server for 20 minutes")
            rid, out = unpack_reply(loc.conn.recv_bytes()) if sh is not None else loc.conn.recv()
            if rid == loc.rid:  # (not the answer to a request this thread gave up on)
                break
        if sh is not None:
            out = [None if info is None else sh.answer(loc.row + k, int(items[k][1]["n_own"]), info)
                   for k, info in enumerate(out)]
        for res in out:
            if res is not None and res.get("version", -1) >= 0:
                self.nets.version = res["version"]
        return out


FLAT_ALIGN = 128  # (floats: 512 bytes, the CUDA caching allocator's own alignment, as separate tensors' would be)


def flat_layout(params, align: int = FLAT_ALIGN) -> tuple[list[int], int]:
    """Each parameter's offset in a slot's flat weights (PastNet), each at an `align` boundary (elements), and the total.
    Packed end to end, every parameter after the order head's odd-sized bias (519 classes in fgself-194) sat 12 bytes off
    a 16-byte boundary: 20 of the 102 (the target heads' query, key, point and embedding weights)."""
    offsets, at = [], 0
    for q in params:
        offsets.append(at)
        at += -(-q.numel() // align) * align
    return offsets, at


def pack_flat(params, dtype: torch.dtype | None = None) -> torch.Tensor:
    """The parameters in one flat tensor laid out as flat_layout (zeros between them), on their device: a slot's own
    weights, and the snapshot weights copied into a slot (PastNet; NativeServer's, which the C++ loop copies). `dtype`
    (None: the first parameter's): bf16, a slot's bf16 weights (--infer-bf16-weights, castonce.py), each copied in with
    the rounding autocast's cast gives, at 512-byte boundaries as the fp32 flat's."""
    params = list(params)
    dtype = params[0].dtype if dtype is None else dtype
    align = FLAT_ALIGN * 4 // torch.empty((), dtype=dtype).element_size()
    offsets, total = flat_layout(params, align)
    flat = torch.zeros(total, dtype=dtype, device=params[0].device)
    for q, at in zip(params, offsets):
        flat[at:at + q.numel()].copy_(q.data.reshape(-1))
    return flat


class PastNet:
    """The past snapshots' calls through a few network objects (slots, per architecture): a snapshot's
    weights are copied into a slot before its calls. Its parameters are views of one flat tensor, so
    that is one copy (each view at a 512-byte boundary, flat_layout: packed end to end, a fifth of them were only
    4-byte aligned, and with --infer-precision tf32 the warm-up's capture of a slot failed, "misaligned address"). Each slot has its CUDA graphs and stream: a round's snapshots run side by side.
    (Compiled per snapshot, every new league member stalled all the games for 25-50 s: four shapes to
    compile, every 20 updates.)"""

    def __init__(self, device, slots: int = 1, planner: Callable | None = None):
        """`planner` (--infer-bf16-weights; Inference.bf16_plan): a network -> the names of its parameters a slot keeps
        as bf16 (castonce.py), asked once per architecture with a slot's fresh network; None: every weight fp32, as
        before."""
        self.device, self.slots = device, slots
        self.hosts: dict[tuple, list] = {}  # (architecture, slot) -> [network, its flat weights, its buffers, the snapshot loaded]
        self.flats = weakref.WeakKeyDictionary()  # snapshot network -> (its weights, flat; its buffers)
        self.holding: dict[int, str] = {}  # slot -> the snapshot it holds
        self.planner = planner
        self.plans: dict[str, tuple[str, ...]] = {}  # architecture -> its parameters kept as bf16 (none: empty)
        self.halves: dict[tuple, torch.Tensor] = {}  # (architecture, slot) -> the slot's bf16 flat (with a plan)

    def plan(self, arch: str, net: FullGameNet | None = None) -> tuple[str, ...]:
        """The architecture's parameters a slot keeps as bf16 (asked of the planner with `net`, a fresh fp32 network of
        it, the first time)."""
        if arch not in self.plans:
            self.plans[arch] = tuple(self.planner(net)) if self.planner is not None and net is not None else ()
        return self.plans[arch]

    def split(self, arch: str, net: FullGameNet) -> tuple[list, list]:
        """`net`'s parameters as a slot of `arch` holds them: (those in its fp32 flat, those in its bf16 flat)."""
        keep = set(self.plans.get(arch, ()))
        named = list(net.named_parameters())
        return [p for n, p in named if n not in keep], [p for n, p in named if n in keep]

    def pack(self, src: FullGameNet) -> list[torch.Tensor]:
        """A snapshot's weights as a slot of its architecture holds them, the flats copied into the slot's: [its fp32
        flat] (pack_flat), or with a plan [the other parameters' fp32 flat, the planned ones' bf16 flat]. Its
        architecture's plan must be made (a slot of it made: get)."""
        arch = arch_key(src.config)
        if not self.plans.get(arch):
            return [pack_flat(src.parameters(), torch.float32)]
        rest, half = self.split(arch, src)
        return [pack_flat(rest, torch.float32), pack_flat(half, torch.bfloat16)]

    def dst(self, arch: str, slot: int) -> list[tuple[int, int]]:
        """A slot's places as the C++ loop copies a snapshot into them (NativeServer: in the order of pack()'s flats and
        then the buffers, the snapshot's own): [(address, bytes)]."""
        net, mine, buffers, _ = self.hosts[(arch, slot)]
        flats = [mine] + ([self.halves[(arch, slot)]] if (arch, slot) in self.halves else [])
        return [(f.data_ptr(), f.numel() * f.element_size()) for f in flats] + \
            [(b.data_ptr(), b.numel() * b.element_size()) for b in buffers]

    def slot(self, key: str, taken: set) -> int:
        """A slot for this snapshot in a round (`taken`: the round's slots so far): the one that holds
        it, else a free one, else one already taken (its calls then wait for the other's)."""
        free = [k for k in range(self.slots) if k not in taken]
        held = [k for k in free if self.holding.get(k) == key]
        if held:
            return held[0]
        if free:
            empty = [k for k in free if k not in self.holding]
            return (empty or free)[0]
        return len(taken) % self.slots

    @torch.no_grad()
    def get(self, key: str, src: FullGameNet, slot: int = 0) -> FullGameNet:
        arch = arch_key(src.config)
        self.holding[slot] = key
        host = self.hosts.get((arch, slot))
        if host is None:
            net = FullGameNet(**src.config).to(self.device).eval()
            net.load_state_dict(src.state_dict())
            self.plan(arch, net)  # (--infer-bf16-weights: on the fresh fp32 network, before its weights move)
            rest, half = self.split(arch, net)
            mine = pack_flat(rest, torch.float32)
            for p, at in zip(rest, flat_layout(rest)[0]):
                p.data = mine[at:at + p.numel()].view(p.shape)
            if half:  # (the planned parameters: views of a bf16 flat, read by the calls as autocast's casts were)
                mine16 = self.halves[(arch, slot)] = pack_flat(half, torch.bfloat16)
                for p, at in zip(half, flat_layout(half, FLAT_ALIGN * 2)[0]):
                    p.data = mine16[at:at + p.numel()].view(p.shape)
            net._past_slot = True  # (Inference leaves a slot's weights to it)
            host = self.hosts[(arch, slot)] = [net, mine, list(net.buffers()), key]
        if src not in self.flats:
            self.flats[src] = (self.pack(src), list(src.buffers()), arch)
        flats, buffers, _ = self.flats[src]
        if host[3] != key:
            host[1].copy_(flats[0])
            if len(flats) > 1:
                self.halves[(arch, slot)].copy_(flats[1])
            for mine, theirs in zip(host[2], buffers):
                mine.copy_(theirs)
            host[3] = key
        return host[0]


def launch_round(groups: dict, nets: Nets, infer: Inference, past: Inference, swap: PastNet, top: int,
                 streams: dict | None, priority: int = 0) -> tuple[list, list]:
    """Start a round's calls without waiting for them (-> [(its Inference, handle, the part's items, the
    network's version)], the streams to wait for). `groups`: network key -> [(pipe, index, view step)].
    `streams` (a dict the server keeps them in): every network its own CUDA stream (the current
    network's, each past snapshot slot's), so a round's calls run side by side; one after the other
    they were ~3-4 small calls a round and ~45% of the server's time a wait for the GPU. None: all on
    the current stream."""
    cuda = streams is not None and infer.device.type == "cuda"
    base = torch.cuda.current_stream() if cuda else None
    calls, used, taken = [], [], set()
    for key, items in groups.items():
        live_key = key in LIVE
        fwd, size = (infer, top) if live_key else (past, past.max_batch)
        slot = 0 if live_key else swap.slot(key, taken)
        taken |= set() if live_key else {slot}
        st = None
        if cuda:
            st = streams.get((live_key, key if live_key else slot))
            if st is None:
                st = streams[(live_key, key if live_key else slot)] = torch.cuda.Stream(device=infer.device,
                                                                                         priority=priority)
            if st not in used:  # (after the current stream's work: weights reloaded, snapshots loaded)
                st.wait_stream(base)
                used.append(st)
        with torch.cuda.stream(st) if st is not None else contextlib.nullcontext():
            for a in range(0, len(items), size):
                part = items[a:a + size]
                try:
                    net = nets.get(key)
                    handle = fwd._launch(net if live_key else swap.get(key, net, slot), [it[2] for it in part])
                except Exception:  # noqa: BLE001 (the games must not hang on it)
                    traceback.print_exc()
                    handle = None
                calls.append((fwd, handle, part, nets.live_version(key)))
    return calls, used


def warm_inference(nets: Nets, infer: Inference, past: Inference, swap: PastNet, keys: list[str],
                   past_slots: bool = True, cap_slots: bool = False) -> None:
    """Capture every shape's graph now (the current network's; each past snapshot slot's, for each
    architecture among `keys`): an inference thread next to the learner must not capture later. `past_slots` False
    (--infer-past-stack: the past snapshots' stacks capture their own, NativeServer): the current network's alone."""
    def dummy(n: int, G: int) -> dict:
        return {"n": n, "n_own": 1, "ent": np.zeros((n, fx.F), np.float32), "type": np.zeros(n, np.int64),
                "cur": np.zeros(n, np.int64), "glob": np.zeros(G, np.float32), "avail": None, "h": None}
    net = nets.current
    G = net.config["G"]
    # (the largest shapes first: a network's graphs share one memory pool (Inference.graph_pool), and a capture reuses
    # the blocks the ones before it freed; smallest first, each larger one would add segments of its own)
    for B in reversed(infer.buckets):
        for E in reversed(infer.entities):
            infer.begin(0)
            infer._launch(net, [dummy(E, G)] * B)
            infer.wait()
    archs: dict[str, FullGameNet] = {}
    members: dict[str, int] = {}  # (each architecture's snapshots among `keys`)
    for key in [None, *dict.fromkeys(keys)] if past_slots else ():
        src = net if key is None else nets.get(key)
        archs.setdefault(arch_key(src.config), src)
        if key is not None:
            members[arch_key(src.config)] = members.get(arch_key(src.config), 0) + 1
    mine = arch_key(net.config)
    for arch, src in archs.items():
        # (cap_slots, the C++ loop's, whose slots are an architecture's own: an older architecture than the current
        # network's has the snapshots listed now, a round never holds more of them than that, so no more slots than
        # snapshots (each slot a network copy, its graphs and their pool). The current one's: --infer-past-slots, its
        # new snapshots and exploiter versions come and go. The Python server's slot numbers are shared by the
        # architectures (PastNet.slot): all of them warmed, as before)
        slots = swap.slots if arch == mine or not cap_slots else min(swap.slots, max(1, members.get(arch, 0)))
        for k in range(slots):
            slot_net = swap.get(f"warm:{id(src)}", src, k)
            for B in reversed(past.buckets):
                for E in reversed(past.entities):
                    past.begin(0)
                    past._launch(slot_net, [dummy(E, src.config["G"])] * B)
                    past.wait()
            swap.holding.pop(k, None)  # (nothing real in it yet)
    archs.clear()
    if torch.device(infer.device).type == "cuda":  # (the warm-up calls' blocks, cached on each network's capture
        torch.cuda.empty_cache()  # stream, which runs nothing more: back to the GPU)


def inference_main(cfg: dict, conns: list, stop, in_thread: bool = False) -> None:
    """The inference server: every actor's network calls in one process. The games spent 53% of
    their time waiting for their actor's calls: four actors and the learner took turns on the GPU
    (a context each), and an actor's batches were mostly padding (its 8 games rarely ask at once).
    Here the games' requests batch together, in one context: whatever has arrived while the last
    call ran goes into the next one (no waiting for more)."""
    import signal
    from multiprocessing.connection import wait
    device = torch.device(cfg["device"])
    # in_thread: a thread of the learner's process (--infer-in-learner): one GPU context, so the learner's
    # kernels and these run side by side instead of taking turns (WSL has no MPS); its own high-priority
    # streams and its own random generator, and every graph captured before the loop starts
    priority, generator, mode = 0, None, "global"
    if in_thread:
        alive = lambda: True  # noqa: E731
        if device.type == "cuda":
            priority = torch.cuda.Stream.priority_range()[1]
            torch.cuda.set_stream(torch.cuda.Stream(device=device, priority=priority))
            generator = torch.Generator(device=device)
            generator.seed()
            mode = "thread_local"
    else:
        signal.signal(signal.SIGTERM, _exit)
        _pin(cfg, "server")
        torch.set_num_threads(2)
        alive = lambda: os.getppid() == cfg["learner_pid"]  # noqa: E731
    fx.set_inputs(cfg.get("inputs", 1), bool(cfg.get("privileged")))  # (the rows' width, the snapshots' inputs: model.load)
    fx.set_inputs_summary(cfg.get("inputs_summary", 0))  # (--inputs-summary: the global vector's width)
    fx.set_inputs_camps(cfg.get("inputs_camps", 0))  # (--inputs-camps: the same)
    fx.set_masks(cfg.get("tech_mask", 0), cfg.get("valid_mask", 0))
    fx.set_neutral(cfg.get("neutral", 0))
    fx.set_macros(int(cfg.get("macros", 0) or 0))
    fx.set_spells(int(cfg.get("spells", 0) or 0))
    fx.set_shop_items(int(cfg.get("shop_items", 0) or 0))
    fx.set_full_vocab(int(cfg.get("full_vocab", 0) or 0))
    fx.set_obs_full(int(cfg.get("obs_full", 0) or 0))  # (--obs-full: the rows' width, its entity kinds)
    fx.set_fine(int(cfg.get("fine_points", 0) or 0))  # (--fine-points: the point indices)
    fx.set_macros_off(str(cfg.get("macros_off") or "").split(","))
    fx.set_econ_masks(cfg.get("econ_masks", 0))
    fx.set_order_masks(cfg.get("order_masks", 0))  # (--order-masks: the view's toggles; the networks' own from load)
    fx.set_value_tax(cfg.get("value_tax", 0))  # (--value-tax: the rows' width)
    nets = Nets(cfg, device)
    while nets.current is None and not stop.is_set() and alive():
        time.sleep(1)
        nets.reload()
    top = cfg["infer_batch"]
    shared = SharedRows(*cfg["shared_rows"]) if cfg.get("shared_rows") else None
    fuse = bool(cfg.get("infer_fuse", 0))
    prec = precision_flags(cfg.get("infer_precision"))  # (--infer-precision)
    cast_once = bool(cfg.get("infer_bf16_weights", 0))  # (--infer-bf16-weights: castonce.py)
    infer = Inference(nets, device, top, cfg["compile"], buckets=infer_rows(cfg.get("infer_rows"), top),
                      thread=False, entities=tuple(cfg.get("infer_entities", (48, 96))), shared=shared, fuse=fuse,
                      generator=generator, capture_mode=mode, pools=int(cfg.get("graph_pools", 1)),
                      explore=bool(cfg.get("explore_bias")), cast_once=cast_once, **prec)  # (--explore-bias: the learner's rows' bias)
    prows = past_rows(cfg.get("infer_past_rows"))  # (--infer-past-rows)
    past = Inference(nets, device, prows[-1], cfg["compile"], buckets=prows, thread=False,
                     entities=tuple(cfg.get("infer_past_entities", (64,))),
                     shared=shared, fuse=fuse, generator=generator, capture_mode=mode,  # past snapshots: few calls
                     pools=int(cfg.get("graph_pools", 1)), cast_once=cast_once, **prec)
    swap = PastNet(device, slots=cfg.get("infer_past_slots", 1), planner=past.bf16_plan if past.cast_once else None)
    streams = {} if cfg.get("infer_streams", 0) else None
    if in_thread and device.type == "cuda" and cfg.get("compile", True):
        t0 = time.time()
        league = Path(cfg["run_dir"]) / "league.json"
        keys = [m["path"] for m in json.loads(league.read_text()).get("members", []) if m.get("path")] if league.exists() else []
        warm_inference(nets, infer, past, swap, keys + list(cfg.get("eval_checkpoints") or []))
        print(f"inference thread: graphs captured in {time.time() - t0:.0f} s", flush=True)
    def fresh():
        return {"calls": 0, "past": 0, "past_rows": 0, "rows": 0, "busy": 0.0, "wait": 0.0, "idle": 0.0, "ents": 0, "ents_max": 0,
                "rounds": 0, "t": time.time()}
    stats = fresh()  # -> inference.jsonl
    stats_path = Path(cfg["run_dir"]) / "inference.jsonl"
    live = list(conns)
    t_round = 0.0
    # Rounds in a pipeline (--infer-pipeline): the next round is read and launched while the last one
    # is on the GPU (its host buffers another bank), then the last one is answered. A round was ~4 ms
    # of reading, launching and answering and ~4.5 ms of waiting for the GPU (behind the learner's
    # kernels): one after the other the games' requests waited for both.
    pipeline = bool(cfg.get("infer_pipeline", 0))
    pending = None  # the round in flight: (asked, calls, events, its start)
    bank = 0
    # --infer-past-period-ms (as PastHold in csrc/past_hold.h): a past snapshot's calls at most this often per network, its
    # rows held meanwhile, so a request can be answered rounds after it was read: open[pipe] = [its answer, items to come]
    past_period = cfg.get("infer_past_period", 0.0)
    held: dict[str, list] = {}  # network -> its rows, as in `groups`
    last_past: dict[str, float] = {}
    open_requests: dict = {}

    def next_due() -> float:
        """When the earliest network with held rows may go (inf: nothing held)."""
        return min((last_past[k] + past_period for k in held), default=float("inf"))

    def complete(p) -> None:
        asked, calls, events, t0 = p
        t_wait = time.time()
        for ev in events:
            ev.synchronize()
        stats["wait"] += time.time() - t_wait
        for fwd, handle, part, version in calls:
            rows = [st.get("row") for _, _, st in part]
            try:
                if handle is None:
                    results = [None] * len(part)
                elif rows[0] is not None:  # the answers in the shared memory: (version, O, memory width) each
                    results = fwd._finish_shared(handle, rows, version)
                else:
                    results = fwd._finish(handle)
                    for res in results:
                        res["version"] = version
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                results = [None] * len(part)
            for (c, k, _), res in zip(part, results):
                asked[c][0][1][k] = res
                asked[c][1] -= 1
        for c, (answer, left) in asked.items():
            if left > 0 or open_requests.get(c) is not asked[c]:  # (items still held, or answered already)
                continue
            del open_requests[c]
            try:
                c.send_bytes(pack_reply(answer[0], answer[1])) if shared is not None else c.send(answer)
            except OSError:
                if c in live:
                    live.remove(c)
        stats["rounds"] += 1
        stats["busy"] += time.time() - t0

    while not stop.is_set() and alive():
        if time.time() - stats["t"] >= 10.0 and stats["calls"]:
            dt = time.time() - stats["t"]
            with open(stats_path, "a") as f:
                f.write(json.dumps({"time": time.time(), "calls_per_s": round(stats["calls"] / dt, 1),
                                    "rows_per_s": round(stats["rows"] / dt, 1), "rows_per_call": round(stats["rows"] / stats["calls"], 2),
                                    "rounds_per_s": round(stats["rounds"] / dt, 1),
                                    "past_calls_per_s": round(stats["past"] / dt, 1),
                                    "past_rows_per_s": round(stats["past_rows"] / dt, 1),
                                    "past_rows_per_call": round(stats["past_rows"] / max(stats["past"], 1), 2),
                                    "round_ms": round(1000 * stats["busy"] / max(stats["rounds"], 1), 2),  # requests in to answers out
                                    "wait_ms": round(1000 * stats["wait"] / max(stats["rounds"], 1), 2),  # of it: for the GPU
                                    "busy": round(1 - stats["idle"] / dt, 3), "entities": round(stats["ents"] / stats["rows"], 1),
                                    "entities_max_mean": round(stats["ents_max"] / stats["calls"], 1)}) + "\n")
            stats = fresh()
        t_idle = time.time()
        ready = wait(live, timeout=0 if pending else min(1.0, max(0.0, next_due() - t_idle)))
        if pending is None:
            stats["idle"] += time.time() - t_idle
        if not ready and time.time() < next_due():
            if pending:
                complete(pending)
                pending = None
            continue
        # a round at most every cfg["infer_period"] seconds: every round takes the GPU from the learner
        # for a turn (260 rounds a second left it half of it), and what arrives meanwhile shares the round
        pause = t_round + cfg.get("infer_period", 0.0) - time.time()
        if pause > 0:  # (the round in flight answered meanwhile: its games' requests may join this one)
            if pending:
                complete(pending)
                pending = None
                pause = t_round + cfg.get("infer_period", 0.0) - time.time()
            if pause > 0:
                time.sleep(pause)
            ready = wait(live, timeout=0)
        t_last, t_round = t_round, time.time()
        asked: dict = {}  # game pipe -> open_requests' entry: [(its request's id, the answers), items to come]
        groups: dict[str, list] = {}  # network -> [(pipe, item, view step)]
        for c in ready:
            try:
                rid, items = unpack_request(c.recv_bytes()) if shared is not None else c.recv()
            except (EOFError, OSError):  # its actor is gone
                live.remove(c)
                continue
            asked[c] = open_requests[c] = [(rid, [None] * len(items)), len(items)]
            for k, item in enumerate(items):
                if len(item) == 4:  # (key, entities, own units, its row in the shared memory)
                    key, st = item[0], {"n": item[1], "n_own": item[2], "row": item[3]}
                else:
                    key, st = item
                groups.setdefault(key, []).append((c, k, st))
        if past_period > 0:  # (a request's current row goes now, its past one when that network's turn comes)
            now = time.time()
            for key in [k for k in groups if k not in LIVE]:
                held.setdefault(key, []).extend(groups.pop(key))
            for key in list(held):
                if now >= last_past.get(key, 0.0) + past_period or len(held[key]) >= 16:
                    groups[key] = held.pop(key)
                    last_past[key] = now
                    for c, _, _ in groups[key]:
                        asked.setdefault(c, open_requests[c])
            if not groups and not any(e[1] == 0 for e in asked.values()):
                t_round = t_last  # (all held: no round, and the pace not spent)
                continue
        infer.begin(bank)
        past.begin(bank)
        calls, used = launch_round(groups, nets, infer, past, swap, top, streams, priority)  # all started before the one wait
        events = []
        if device.type == "cuda":  # (recorded now: the next round's work on these streams comes after them)
            for st in used or [torch.cuda.current_stream()]:
                ev = torch.cuda.Event(blocking=True)
                ev.record(st)
                events.append(ev)
        for fwd, _, part, _ in calls:
            ns = [it[2]["n"] for it in part]
            stats["calls"] += 1
            stats["past"] += fwd is past
            stats["past_rows"] += len(part) if fwd is past else 0
            stats["rows"] += len(part)
            stats["ents"] += sum(ns)
            stats["ents_max"] += max(ns)
        this = (asked, calls, events, t_round)
        if pending:
            complete(pending)
        pending = None
        if pipeline:
            pending, bank = this, bank ^ 1
        else:
            complete(this)
    if pending:
        complete(pending)


_ARRAY_SIG = attrgetter("__class__", "dtype", "ndim")  # (pack_steps' test of a key's arrays)
_SHAPE = attrgetter("shape")
_TRAILING = itemgetter(slice(1, None))
_DTYPE_STR: dict = {}  # builtin dtype -> (itself, its string): pickled as the string (~20k instructions less each)
_F32 = np.dtype(np.float32)
# the step arrays Trajectory.add keeps as it was given them (the view's and the network's), each made the learner's
# dtype when its chunk is pickled, all of a key's steps at once (one at a time, at each step, had been ~110k
# instructions a step: ~20k for the entities' float16, ~3.5k each astype). (As "glob", "avail" and "h", always kept
# as given: the view's and the network's arrays are new each step, nothing writes them afterwards.)
RAW_STEP_KEYS = {"ent": np.float16, "type": np.int16, "cur": np.int16, "order": np.int16, "tgt": np.int16,
                 "bx": np.int16, "by": np.int16, "logp": np.float32}


def _f16(a: np.ndarray) -> np.ndarray:
    """to_f16 (featnative's F16C conversion, numpy's values), its addresses without .ctypes (~3x the instructions)."""
    L = _featlib()
    if L is not None and type(a) is np.ndarray and a.dtype is _F32 and a.size:
        try:
            src = ctypes.addressof(ctypes.c_char.from_buffer(a))  # (C order and writable, else an error)
        except (TypeError, ValueError, BufferError):
            return to_f16(a)
        out = np.empty(a.shape, np.float16)
        if L.w3f_to_f16(src, _faddr(out), a.size):
            return out
    return to_f16(a)


def raw_step_value(key: str, v):
    """A RAW_STEP_KEYS value as the learner gets it (the conversion Trajectory.add made at each step)."""
    return _f16(v) if key == "ent" else v.astype(RAW_STEP_KEYS[key])


def _pack_raw(key: str, vals) -> tuple | None:
    """pack_steps' column of a RAW_STEP_KEYS key's raw arrays (blob, lengths, dtype, shape past the first axis): all
    of them converted at once (their concatenation's conversion is their conversions' concatenation: numpy's cast
    each from its own dtype, the entities' F16C after their float32 concatenation, as to_f16 makes each), or None
    when they are not alike (exactly numpy arrays of one shape past the first axis: each converted apart then)."""
    v0 = vals[0]
    if type(v0) is not np.ndarray or not v0.ndim:
        return None
    try:
        if set(map(type, vals)) != {np.ndarray}:
            return None
        if key != "ent":
            conv = np.concatenate(vals, dtype=RAW_STEP_KEYS[key], casting="unsafe")
            return bytearray(conv), list(map(len, vals)), _dtype_name(conv.dtype), v0.shape[1:]
        big = np.concatenate(vals, dtype=np.float32, casting="unsafe")  # (to_f16's: np.ascontiguousarray(a, float32))
    except (AttributeError, ValueError, TypeError):
        return None
    big = np.ascontiguousarray(big)  # (C order: numpy's concatenation of arrays in Fortran order can be in theirs)
    blob = bytearray(2 * big.size)  # (the float16 written in place: no copy of the converted array)
    out = np.frombuffer(blob, np.float16).reshape(big.shape)
    L = _featlib()
    if L is None or not big.size or not L.w3f_to_f16(_faddr(big), _faddr(out), big.size):
        out[...] = to_f16(big)
    return blob, list(map(len, vals)), _dtype_name(out.dtype), v0.shape[1:]


def _dtype_name(dt):
    """A dtype for pack_steps' columns: a builtin's string (numpy's one object for it), any other itself."""
    got = _DTYPE_STR.get(dt)
    if got is not None and got[0] is dt:
        return got[1]
    name = dt.str if np.dtype(dt.str) is dt else dt
    if name is not dt:
        _DTYPE_STR[dt] = (dt, name)
    return name


def pack_steps(steps: list[dict], raw: bool = False) -> tuple:
    """A chunk's steps as a few buffers: each key's arrays (exactly numpy arrays of one dtype, the same shape past the
    first axis) as their bytes one after another (a bytearray) with their lengths (_lengths), its dtype and that
    shape; any other key's values as a list; each step's keys in their order (its layout). A key's values follow the
    layouts' order, then the steps' (unpack_steps takes them so). `raw` (PackedSteps of Trajectory's): the
    RAW_STEP_KEYS arrays as add was given them, converted here. (Each step's ~20 small arrays pickled one by one had
    cost an actor ~40 us a step and the learner ~50 to unpickle; a key's arrays concatenated and pickled as an array
    (~40k instructions each), a key's values gathered by a test per step: ~4M instructions a chunk of 64 steps.)"""
    layouts: dict[tuple, int] = {}
    which = [layouts.setdefault(tuple(s), len(layouts)) for s in steps]
    if len(layouts) == 1:
        groups = [(next(iter(layouts)), steps)]
    else:
        buckets: list[list] = [[] for _ in layouts]
        for s, w in zip(steps, which):
            buckets[w].append(s)
        groups = list(zip(layouts, buckets))
    found: dict = {}  # key -> its values' tuples, a layout's each
    for lay, group in groups:
        if len(lay) > 1:
            for k, col in zip(lay, zip(*map(itemgetter(*lay), group))):
                found.setdefault(k, []).append(col)
        elif lay:
            found.setdefault(lay[0], []).append(tuple(map(itemgetter(lay[0]), group)))
    cols, shared = {}, {}
    for key in dict.fromkeys(k for lay in layouts for k in lay):
        parts = found[key]
        vals = parts[0] if len(parts) == 1 else [v for p in parts for v in p]
        if raw and key in RAW_STEP_KEYS:
            col = _pack_raw(key, vals)
            if col is not None:
                blob, lens, name, trailing = col
                cols[key] = (blob, _lengths(lens, shared), name, trailing)
                continue
            vals = [raw_step_value(key, v) for v in vals]
        v0, same = vals[0], False
        if type(v0) is np.ndarray and v0.ndim and not v0.dtype.hasobject and v0.dtype.itemsize:
            try:
                same = all(map(eq, map(_ARRAY_SIG, vals), repeat((np.ndarray, v0.dtype, v0.ndim))))
            except AttributeError:  # (a None, a number)
                pass
            if same and v0.ndim > 1:
                same = all(map(eq, map(_TRAILING, map(_SHAPE, vals)), repeat(v0.shape[1:])))
        if not same:
            cols[key] = (None, vals)
            continue
        try:
            blob = bytearray().join(vals)
        except TypeError:  # (one not in C order: its copy's bytes, as np.concatenate's)
            blob = bytearray().join([np.ascontiguousarray(v) for v in vals])
        cols[key] = (blob, _lengths(list(map(len, vals)), shared), _dtype_name(v0.dtype), v0.shape[1:])
    return list(layouts), bytes(which) if len(layouts) <= 256 else which, cols


def _lengths(lens: list, shared: dict):
    """A column's arrays' lengths as pickled: (the length, the count) when all are one, else the list (one object for
    the chunk's columns of the same lengths: pickled once)."""
    if lens.count(lens[0]) == len(lens):
        return lens[0], len(lens)
    return shared.setdefault(tuple(lens), lens)


def unpack_steps(packed: tuple) -> list[dict]:
    """pack_steps' steps back: the same keys in the same order, the same values (each array a view of its key's)."""
    layouts, which, cols = packed
    nxt = {}
    for key, col in cols.items():
        if col[0] is None:
            vals = col[1]
        else:
            blob, lens, dt, trailing = col
            if type(lens) is tuple:  # (all of one length)
                k, m = lens
                ends = list(range(k, k * m + 1, k)) if k else [0] * m
            else:
                ends = list(accumulate(lens))
            arr = np.frombuffer(blob, np.dtype(dt) if type(dt) is str else dt)
            if trailing:
                arr = arr.reshape((ends[-1] if ends else 0, *trailing))
            vals = [arr[a:b] for a, b in zip([0, *ends[:-1]], ends)]
        nxt[key] = iter(vals).__next__
    if len(layouts) == 1:
        lay = layouts[0]
        return [{k: nxt[k]() for k in lay} for _ in which]
    made = [[{k: nxt[k]() for k in lay} for _ in range(which.count(w))] for w, lay in enumerate(layouts)]
    its = [iter(m).__next__ for m in made]
    return [its[w]() for w in which]


class PackedSteps(list):
    """A chunk's steps for the learner's queue: pickled as pack_steps' arrays, out of the queue a plain list
    (unpack_steps). The remote games' wire carries the same arrays (wire_packed; the gateway's wire.PackedChunk pickles
    them on as this does). `raw` (Trajectory's chunks): its steps hold the arrays of RAW_STEP_KEYS as Trajectory.add was
    given them, converted when pickled (a key's at once) or when its items are first read (each step's, as add had
    converted them)."""

    def __init__(self, steps=(), raw: bool = False):
        super().__init__(steps)
        self.raw = raw

    def _converted(self) -> None:
        if self.raw:
            for s in list.__iter__(self):
                for k in RAW_STEP_KEYS.keys() & s.keys():
                    s[k] = raw_step_value(k, s[k])
            self.raw = False

    def __iter__(self):
        self._converted()
        return list.__iter__(self)

    def __getitem__(self, i):
        self._converted()
        return list.__getitem__(self, i)

    def __reduce__(self):
        return unpack_steps, (pack_steps(list.copy(self), self.raw),)

    def wire_packed(self):
        """pack_steps' form for the remote games' wire (wire.pack_value): each column's dtype by its name, as the wire
        carries a step's arrays (an array's dtype another object of a builtin one: its name, the same dtype); None
        when one has no such name (the steps then go as the list they are). (Encoded step by step, ~20 small arrays
        each, a chunk had cost a remote actor ~23M instructions, its gateway ~28M and the learner ~7M; the same steps
        reach the learner either way.)"""
        layouts, which, cols = pack_steps(list.copy(self), self.raw)
        for k, col in cols.items():
            if col[0] is not None and type(col[2]) is not str:
                dt = col[2]
                if dt.hasobject or np.dtype(dt.str) != dt:
                    return None
                cols[k] = (col[0], col[1], dt.str, col[3])
        return layouts, which, cols


class Trajectory:
    """One trained side's steps; complete chunks (GAE with the values it acted with) go to the learner.
    `hold` (GRPO, a branch of a game): every step is kept until release() adds the group's advantage."""

    def __init__(self, cfg: dict, out_q, info: dict, hold: bool = False):
        self.cfg, self.out_q, self.info = cfg, out_q, info
        self.steps: list[dict] = []
        self.hold, self.bonus = hold, 0.0

    def add(self, st: dict, res: dict) -> None:
        n = st["n"]
        # (the RAW_STEP_KEYS arrays as given: made float16 / int16 / float32 when their chunk goes, PackedSteps)
        self.steps.append({"ent": st["ent"], "type": st["type"], "cur": st["cur"], "glob": st["glob"], "n": n,
                           "n_own": min(st["n_own"], fx.MAX_OWN),
                           "order": res["order"], "tgt": res["tgt"], "bx": res["bx"], "by": res["by"],
                           "logp": res["logp"], "value": res["value"], "reward": 0.0,
                           "avail": st.get("avail"),
                           "h": st.get("h"),  # the memory's state going in (None: the game's start, or none)
                           "done": False, "version": res["version"]})
        if self.cfg.get("explore_bias"):  # (--explore-bias: 1 a biased game's step, its log-probability the biased
            self.steps[-1]["xb"] = 0.0 if st.get("explore") is None else 1.0  # policy's: the update's explore/ stats)
        if self.cfg.get("unit_credit", 0.0) > 0:  # (--unit-credit: each own unit's id, for its local reward)
            self.steps[-1]["ids"] = st["sel"][:self.steps[-1]["n_own"], fx.C_ID].astype(np.int64)
        if "pent" in st:  # (--opsd-coef: the privileged view of the step, the self-distillation's teacher's)
            self.steps[-1].update(pent=to_f16(st["pent"]), ptype=st["ptype"].astype(np.int16),
                                  pcur=st["pcur"].astype(np.int16), pn=st["pn"], pglob=st["pglob"])
        if self.cfg.get("reward_parts"):  # (--reward-parts: the reward by part, PART_NAMES; "reward" their sum)
            self.steps[-1]["rparts"] = np.zeros(len(PART_NAMES), np.float32)
        if len(self.steps) > self.cfg["chunk"] and not self.hold:
            self.flush(bootstrap=True)

    def end(self, reward: float, parts=None) -> None:
        if self.steps:
            self.steps[-1]["reward"] = reward
            if parts is not None and "rparts" in self.steps[-1]:
                self.steps[-1]["rparts"] = np.asarray(parts, np.float32)
            self.steps[-1]["done"] = True
            if not self.hold:
                self.flush(bootstrap=False)

    def release(self, bonus: float) -> None:
        """GRPO: a held game's steps go to the learner, each advantage plus `bonus` (the game's return
        less its group's mean: the branches of one state that differ only by the actions sampled)."""
        self.bonus = bonus
        self.flush(bootstrap=False)

    def flush(self, bootstrap: bool) -> None:
        """GAE over the steps (the last one only bootstraps the value when the game goes on)."""
        gamma, lam = self.cfg["gamma"], self.cfg["lam"]
        steps = self.steps[:-1] if bootstrap else self.steps
        next_v = self.steps[-1]["value"] if bootstrap else 0.0
        adv = 0.0
        credit, upgo = self.cfg.get("unit_credit", 0.0) > 0, self.cfg.get("upgo", 0.0) > 0
        if upgo and not credit:  # (GAE and UPGO below in one pass: the same numbers, each step's keys in their order)
            bonus, g, v1, q1 = self.bonus, next_v, next_v, -np.inf
            for s in reversed(steps):
                r, v, done = s["reward"], s["value"], s["done"]
                nonterminal = 0.0 if done else 1.0
                delta = r + gamma * next_v * nonterminal - v
                adv = delta + gamma * lam * nonterminal * adv
                s["adv"], s["ret"] = adv + bonus, adv + v
                next_v = v
                G = r if done else r + gamma * (g if q1 >= v1 else v1)
                s["uadv"] = G - v
                q1 = r + (0.0 if done else gamma * v1)
                g, v1 = G, v
            upgo = False
        else:
            for s in reversed(steps):
                nonterminal = 0.0 if s["done"] else 1.0
                delta = s["reward"] + gamma * next_v * nonterminal - s["value"]
                adv = delta + gamma * lam * nonterminal * adv
                s["adv"], s["ret"] = adv + self.bonus, adv + s["value"]
                next_v = s["value"]
        if credit:  # each own unit's short return of its own (unit_rewards), by id
            gl, ahead = self.cfg.get("unit_gamma", 0.8), {}
            for s in reversed(steps):
                ids = s.get("ids")
                if ids is None:
                    continue
                if s["done"]:
                    ahead = {}
                loc = s.get("local")
                g = np.array([(loc[k] if loc is not None else 0.0) + gl * ahead.get(int(u), 0.0)
                              for k, u in enumerate(ids.tolist())], np.float32)
                ahead = dict(zip(ids.tolist(), g.tolist()))
                s["ladv"] = g - g.mean() if len(g) else g  # (relative to the step's other units: the team's
                # credit stays the step's advantage)
        if upgo:  # UPGO (AlphaStar): the return that follows the trajectory while the
            # actions after did at least as well as the value expected (Q >= V), else bootstraps from the value
            boot = self.steps[-1]["value"] if bootstrap else 0.0
            g, v1, q1 = boot, boot, -np.inf  # (the next step's UPGO return, value and action's value; the
            for s in reversed(steps):            # chunk's end bootstraps)
                G = s["reward"] if s["done"] else s["reward"] + gamma * (g if q1 >= v1 else v1)
                s["uadv"] = G - s["value"]
                q1 = s["reward"] + (0.0 if s["done"] else gamma * v1)
                g, v1 = G, s["value"]
        for i in range(0, len(steps), self.cfg["chunk"]):  # (a held game's: in pieces)
            self.out_q.put({"steps": PackedSteps(steps[i:i + self.cfg["chunk"]], raw=True), "info": self.info})
        self.steps = self.steps[-1:] if bootstrap else []


def merge_labels(step: dict, y: dict, teach: bool = False) -> None:
    """A teacher's labels (encoder step_labels: y_order, y_ptr, y_x, y_y) into a recorded step, only the units it
    ordered (y_only); another teacher's labels of the step stay where this one has none. `teach` (the heuristic
    teacher's, --teach): those units marked ("y_teach": their own loss weight, --teach-coef)."""
    if not (y["y_order"] > 0).any():
        return
    n = step["n_own"]
    if teach:
        step["y_teach"] = (step.get("y_teach", np.zeros(n, bool)) | (y["y_order"][:n] > 0))
    elif "y_teach" in step:  # (a unit this one labels anew is no lesson: the builder's label after the teacher's on the
        step["y_teach"] = step["y_teach"] & ~(y["y_order"][:n] > 0)  # same unit, a building's mix lesson and its next
        # target item, had kept --teach-coef's weight, ~10x a builder's label; bug finder 2026-11-10)
    if "y_order" in step:
        on = y["y_order"][:n] > 0
        for k in ("y_order", "y_ptr", "y_x", "y_y"):
            step[k] = np.where(on, y[k][:n], step[k])
    else:
        for k, v in y.items():
            step[k] = v[:n]
    step["y_only"] = True


def label_step(obs, t: int, advised: list[int], spans: dict, sts: dict, held: dict, bots: dict, trajs: dict) -> None:
    """The built-in AI advising (protocol.ShadowAI): its orders given during step t (in the next
    observation, `obs`) label the step each advised side just recorded (its last trajectory step),
    as the demonstrations' encoder labels a recorded game (features.Encoder.step_labels: in the state
    the side acted in, what it could pay for, train orders that started something)."""
    rows = np.asarray([(t, o.unit, o.order, o.kind, o.x, o.y, o.target) for o in obs.issued], np.int64).reshape(-1, 7)
    later = np.asarray([(t + 1, int(e.kind), e.a, e.b, e.c) for e in obs.events], np.int64).reshape(-1, 5)
    for s in advised:
        if s not in spans or not trajs[s].steps or s not in held:
            continue
        bot, step = bots[s], trajs[s].steps[-1]
        y, _ = bot.enc.step_labels(bot.view, sts[s], rows, held[s], later, bot.trees)
        n = step["n_own"]
        for k, v in y.items():
            step[k] = v[:n]


def with_research(mat: dict, prod, value: float, placed: dict | None = None) -> dict:
    """--research-value V: `mat` plus V times what each player's finished research cost (trace.research_material; the
    game's tables). Without it an upgrade read as gold gone (the float penalty's refund at its order, then nothing) while
    a unit read as its cost at once: the base's armies were tier 1 with ~0.4 weapon and armour levels a game, and lost
    102 of 118 games past 18 minutes (fgself-201 against insane). `placed`: each player's levels a late start set up
    ({player: {code: level}}, its state's: no research event, Production reset at step 2), counted as its placed units
    are; an event's level is the game's (GetPlayerTechCount: the placed ones in it), so a level on top costs only its
    own (without them the next level had counted every level below it at once, a windfall of the placed ones' cost)."""
    if not value:
        return mat
    table = research_values()
    out = {}
    for p, v in mat.items():
        levels = prod.research.get(p, {})
        if placed and placed.get(p):
            levels = {**placed[p], **{c: max(n, placed[p].get(c, 0)) for c, n in levels.items()}}
        out[p] = v + value * research_material(levels, table)
    return out


def shaped(obs, mat: dict, penalty: float) -> dict:
    """The material the shaping's potential counts: `mat` (units and buildings, fullgame.trace.material)
    less `penalty` times the gold and lumber each player holds. With a penalty, spending is credited
    when the resources leave the bank (an order), not only when what they buy appears: on duelfast the
    learner held ~3,700 a game (the AI ~800) and its idle barracks trained 5% of the steps."""
    if not penalty:
        return mat
    out = dict(mat)
    for p in out:
        pl = obs.players.get(p)
        if pl is not None:
            out[p] -= penalty * (pl.gold + pl.lumber)
    return out


def potential(obs, side: int, values: dict, scale: float) -> float:
    """Reward shaping's potential: the side's material lead (what its living units and buildings
    cost, times their hit points left, minus the enemy's) over `scale`. Full information: the
    reward is not an input. Training a unit raises it, destroying enemy ones raises it."""
    m = material(obs, values)
    return (m[side] - m[1 - side]) / scale


def _choose(rng: random.Random, options: list[dict]) -> dict:
    total = sum(o["p"] for o in options)
    x = rng.random() * total
    for o in options:
        x -= o["p"]
        if x <= 0:
            return o
    return options[-1]


def game_rng(cfg: dict, wid: int, k: int) -> random.Random:
    """A game thread's draws (races, sides, kinds of launches, opponents). The update the run starts
    from is part of the seed: seeded by the thread alone, every restart of a run began with the same
    launches (on a day of 15 restarts, 43 launches of the real game for human against the normal AI
    and 6 for orc). So is the run's name: forks (all from update 0) drew the same evaluation games
    in the same order, and the current policy got the same matchups in every fork."""
    return random.Random(f"{cfg['seed']}/{Path(cfg.get('run_dir', '')).name}/{cfg.get('start_update', 0)}/{wid}/{k}")


def smoothed_rate(m: Member, window: int = 50) -> float | None:
    """The learner's score against a member, shrunk toward a half by two virtual games ((w + 1) / (n + 2)); None
    unplayed."""
    r = m.recent[-window:]
    return (sum(r) + 1.0) / (len(r) + 2.0) if r else None


def spells_cast(results: dict) -> dict:
    """play.BCAgent.order_results ("Kind:order id" -> (sent, refused)) -> each spell's casts sent (spells.SPELLS)."""
    from .spells import SPELLS
    out = {}
    for _, name, oid, _ in SPELLS:
        n = sum(v[0] for k, v in results.items() if k.endswith(f":{oid}"))
        if n:
            out[name] = n
    return out


def played_by(opp: dict, version) -> str:
    """Who plays a filmed game's first side, for its title: the current policy, or an evaluation's listed checkpoint by
    its name ("fgself-236 avg swa-43-53", "fgself-238/41109888")."""
    key = str(opp.get("eval_key") or "")
    if key and not key.startswith("current"):
        from ..dashboard.ratings import checkpoint_name
        return checkpoint_name(key) or Path(key).stem
    return f"policy v{version}"


def rules_line(map_name: str, scenario: str | None = None, late_start: dict | None = None) -> str:
    """A filmed game's ruleset and start in words (duelmap.rules_label; a scenario's or a late start's after it)."""
    from ..data.duelmap import rules_label
    out = rules_label(map_name)
    if scenario == "late" and late_start:
        out += f" · late start (minute {late_start.get('minute', 0):.0f})"
    elif scenario == "drill" and late_start:  # (drills.py: the stage and how many siege units it placed)
        d = late_start.get("drill") or {}
        out += (f" · fortress drill {d.get('stage', '?')} (minute {late_start.get('minute', 0):.0f}"
                + (f", {d['siege']} siege units placed)" if d.get("siege") else ")"))
    elif scenario:
        out += f" · scenario {scenario}"
    return out


def handicap_levels(spec) -> list:
    """--eval-handicap "0.25,0.5" -> [0.25, 0.5] (taxes on the policy's side in evaluation games against the AI)."""
    return [float(x) for x in str(spec or "").split(",") if x.strip() and 0.0 < float(x) < 1.0]


def curriculum_tax(tax: float, cfg: dict, side: int) -> dict:
    """The opponent's tax fields for a curriculum game at the level's `tax` (League.knobs): > 0 the AI's income taxed;
    < 0 a bonus to the AI's income, or with --curriculum-below learner the learner's (`side`) income taxed by -tax."""
    if tax < 0 and cfg.get("curriculum_below") == "learner":
        return {"tax": -tax, "tax_side": side}
    return {"tax": tax}


def eval_handicap(cfg: dict, rng) -> float:
    """An evaluation matchup's handicap: with chance --eval-handicap-share one of --eval-handicap's levels, else 0."""
    levels = cfg.get("eval_handicap") or []
    if not levels or rng.random() >= cfg.get("eval_handicap_share", 0.0):
        return 0.0
    return float(rng.choice(levels))


def hero_weights(spec) -> dict:
    """--first-hero-weights "Ofar:4,Hamg:4" -> {"Ofar": 4.0, "Hamg": 4.0} (the teacher's first-hero draw; others 1)."""
    out = {}
    for part in str(spec or "").split(","):
        if part.strip():
            code, _, w = part.strip().partition(":")
            out[code] = float(w or 1.0)
    return out


def attack_counts(results: dict) -> dict:
    """play.BCAgent.order_results -> the attacks sent: "unit" (on a unit), "point" (attack-moves); none sent: {}."""
    from .teacher import ATTACK
    out = {"unit": results.get(f"TargetOrder:{ATTACK}", (0, 0))[0], "point": results.get(f"PointOrder:{ATTACK}", (0, 0))[0]}
    return out if out["unit"] or out["point"] else {}


def lesson_casts(results: dict) -> dict:
    """play.BCAgent.order_results ("Kind:order id" -> (sent, refused)) -> the policy's casts sent of the spells the spell
    lesson teaches (--spell-lesson: teacher.SPELL_LESSONS, immolation's on and off), by order string."""
    from .teacher import SPELL_LESSONS, TOGGLES, _spell_tables
    table, info, ids = _spell_tables()
    names = {info[c].order for c in SPELL_LESSONS if c in info and info[c].order}
    names |= {n for _, on, off in TOGGLES.values() for n in (on, off)}
    want = {ids[n]: n for n in names if n in ids}
    out: dict = {}
    for k, (sent, _) in results.items():
        o = k.rpartition(":")[2]
        name = want.get(int(o)) if o.isdigit() else None
        if name is not None and sent:
            out[name] = out.get(name, 0) + sent
    return out


def _json_or_none(line: str):
    """A JSON line, or None for one a machine reset left unfinished (NUL bytes, cut short)."""
    try:
        return json.loads(line)
    except ValueError:
        return None


def label_weight(update: int, warmup: int, ramp: int) -> float:
    """The lessons' (and the advisor's) labels' weight in an update: none in the value warm-up, whose updates have no
    policy gradient to answer them (a fork's first updates had moved the policy by the labels alone: KL 0.07-0.16 from
    one new lesson, and fgself-157 lost 28 points; audit 17), then rising to full over `ramp` updates (--teach-ramp;
    counted from the run's start, so a resume past it is at full weight)."""
    if update < warmup:
        return 0.0
    return 1.0 if ramp <= 0 else min(1.0, (update - warmup + 1) / ramp)


def mine_scale(map_name: str) -> float:
    """A map's gold mines against the real game's (echofast2: 0.5, with its costs; data.duelmap's rules)."""
    try:
        from ..data.duelmap import map_rules
        return float(map_rules(map_name).mine_gold)
    except Exception:  # noqa: BLE001 (another map: the real game's)
        return 1.0


def eval_map_cfg(cfg: dict) -> dict:
    """The settings of a game on --eval-map's map: its map, strategies (--eval-z-pool) and order costs, the rest as
    `cfg` (whatever play_one reads by the map follows: the mine feature's scale, the research steps, the teacher's
    pace)."""
    return {**cfg, "map": cfg["eval_map"], "z_pool": cfg.get("eval_z_pool") or cfg.get("z_pool"),
            "costs_array": np.asarray(cfg["eval_costs"], np.int64) if cfg.get("eval_costs") else None}


def real_game_cfg(cfg: dict) -> dict | None:
    """A training slot's settings for --real-share's launches ("script:ai-X (real)": the built-in AI untaxed): the real
    game, the evaluation games' (eval_map_cfg), when --eval-map names another map than the run's and --real-map is on;
    else None (the run's own map). Until 2026-11-10 they always played the run's map: on echofast2 a "real" launch was
    echofast2 against the untaxed AI, and fgself-200's --real-share 0.5 never played Echo Isles' own rules."""
    if not cfg.get("real_map", 1) or not cfg.get("eval_map") or cfg["eval_map"] == cfg.get("map"):
        return None
    out = {**eval_map_cfg(cfg), "real_launch": True}  # (its rows say the map: play_one)
    # (--real-late-minutes, --real-late-from: the real game's own capture window and late starts' first minute; the run's
    # --late-minutes 8,16 are the training map's late game, on the real map its middle)
    if cfg.get("real_late_minutes"):
        out["late_minutes"] = list(cfg["real_late_minutes"])
    if cfg.get("real_late_from") is not None and cfg["real_late_from"] >= 0:
        out["late_from"] = float(cfg["real_late_from"])
    return out


def agent_difficulty(cfg: dict) -> str:
    """An agent slot's difficulty: normal, a person's income. An agent slot is a computer slot, and the engine gives it
    its difficulty's income (insane: double; docs/reference/engine-notes.md), so the learner had gathered twice what a
    person does until 2026-10-26 (the user: never again, in training or evaluation). Only the advisor (--opd-share)
    takes --opd-difficulty, and not insane (main)."""
    return str(cfg.get("opd_difficulty") or "normal") if cfg.get("opd_share", 0.0) > 0 else "normal"


def matchup(mirror: bool, race: str, opp: str) -> str:
    """The key of the curriculum's level for a learner playing `race` against `opp` (League)."""
    return race if mirror else f"{race}/{opp}"


def balance_tax(spec: dict, races: list[str]) -> tuple[int, float]:
    """A game between agents playing `races` (players 0, 1): (the side whose income is taxed, the
    share taken; 0: none), from the league's balance between the two races (League.balance)."""
    a, b = races
    t = spec.get("balance", {}).get(f"{a}/{b}")
    if t is None:
        t = -spec.get("balance", {}).get(f"{b}/{a}", 0.0)
    return (0 if t > 0 else 1), abs(t)


def value_tax(opp: dict, taxed: int | None, side: int, train: bool = True) -> np.ndarray:
    """--value-tax: a game's taxes as player `side` sees them, for its value alone: [the share of its income the
    opponent loses, the share it loses itself] (opp["tax"] taken from the side `taxed`, play_one's; < 0 a bonus).
    Zeros untaxed and in evaluation games (`train` False)."""
    t = float(opp.get("tax") or 0.0) if taxed is not None and train else 0.0
    return np.array([t if taxed == 1 - side else 0.0, t if taxed == side else 0.0], np.float32)


_BRANCHES: list[dict] = []  # GRPO (--grpo-share): this actor's open groups (its game slots are threads)
_BRANCH_LOCK = threading.Lock()


def run_branch(wid: int, k: int, cfg: dict, vocab: dict, infer: Inference, out_q, name: str) -> bool:
    """GRPO: one branch of an open group of this actor's, if there is one (a slot's game between agents,
    replayed in a fresh launch to its branch step and played on with new samples). When the group's last
    branch ends its held steps go to the learner, each game's advantages plus its return from the branch
    less the group's mean (per trained side). -> whether it played one."""
    from ..runtime.instance import GameInstance
    with _BRANCH_LOCK:
        job = next((j for j in _BRANCHES if j["left"] > 0), None)
        if job is None:
            return False
        job["left"] -= 1
    got = None
    try:
        with GameInstance(job["setup"], name=name, timeout=120) as g:
            obs = g.start()
            grpo = {"replay": job["record"]}
            play_one(g, obs, cfg, vocab, job["races"], job["side"], copy.deepcopy(job["opp"]), infer, out_q, wid,
                     grpo=grpo)
            got = (grpo["trajs"], grpo["ret"], bool(grpo.get("same")))
    except Exception as e:  # noqa: BLE001 (the group goes on without it)
        print(f"actor {wid}/{k}: branch: {type(e).__name__}: {e}", flush=True)
    with _BRANCH_LOCK:
        job["done"].append(got)
        last = len(job["done"]) == job["n"]
        if last:
            _BRANCHES.remove(job)
    if last:
        release_group([d for d in job["done"] if d is not None], cfg.get("grpo_coef", 1.0))
    return True


def state_print(obs) -> int:
    """The players' state as a number (each of their units' type, owner, position and hit points): a branch's
    replay must reach its source's. (Not the neutral units': the critters wander apart from step ~10.)"""
    return hash(tuple(sorted((u.type_id, u.owner, u.x, u.y, u.hp) for u in obs.units if u.owner in (0, 1))))


def release_group(games: list[tuple[dict, dict, bool]], coef: float) -> None:
    """GRPO: each game's held trajectories (trained side -> Trajectory, its return from the branch, whether
    its replay reached the source's state) go to the learner, every advantage plus `coef` times the return
    less the mean of the group's (that side's) exact branches. A branch that is not exact gets nothing
    added: its game was another (fights with creeps do not replay alike, engine notes), and needs two."""
    for s in {s for trajs, _, _ in games for s in trajs}:
        rs = [(trajs[s], ret[s], same) for trajs, ret, same in games if s in trajs]
        exact = [r for _, r, same in rs if same]
        mean = sum(exact) / len(exact) if exact else 0.0
        print(f"grpo group: side {s}, returns {' '.join(f'{r:+.2f}' + ('' if same else '?') for _, r, same in rs)}, "
              f"steps {' '.join(str(len(tr.steps)) for tr, _, _ in rs)}", flush=True)
        for tr, r, same in rs:
            tr.release(coef * (r - mean) if same and len(exact) > 1 else 0.0)


def game_loop(wid: int, k: int, cfg: dict, infer: Inference, out_q, stop, render_q) -> None:
    from ..runtime.instance import Agent, BuiltinAI, GameInstance, GameSetup, exact_cuts
    from . import mapframe
    from .play import BCAgent

    rng = game_rng(cfg, wid, k)
    if cfg.get("avail_mask") and "costs_array" not in cfg:
        cfg["costs_array"] = np.asarray(cfg["costs"], np.int64)
    # videos: each actor's first game slot in turn (together one every video_every minutes); the
    # filmed game runs in a fresh process, so its replay holds just that game
    films = k == 0 and cfg["video_every"] > 0
    period = cfg["video_every"] * 60 * cfg["actors"]
    next_video = time.time() + wid * cfg["video_every"] * 60  # actor 0 at once
    vocab = json.loads(Path(cfg["vocab"]).read_text())
    spec_path = Path(cfg["run_dir"]) / "league_spec.json"
    name = f"fgsp{cfg['slot']}_{wid}_{k}"
    evaluating = k >= cfg["games_per_actor"]  # an evaluation slot (--eval-games-per-actor)
    # --eval-replay-every M: an evaluation game's replay and trace saved too (each actor's first evaluation slot in turn,
    # together one every M minutes; not rendered: the Replays page lists them, kind "eval", to render on request; the
    # user, 2026-11-21: every video was a training game)
    if evaluating and k == cfg["games_per_actor"] and cfg.get("eval_replay_every", 0.0) > 0:
        films, period = True, cfg["eval_replay_every"] * 60 * cfg["actors"]
        next_video = time.time() + wid * cfg["eval_replay_every"] * 60
    if evaluating and cfg.get("eval_map"):  # (--eval-map: its games on another map, with its costs and strategies)
        cfg = eval_map_cfg(cfg)
    paired: list[tuple] = []  # an evaluation slot's next launches: one matchup for every policy in turn
    mirrored: list[tuple] = []  # (--eval-vs) the next launch against a checkpoint: the last one's races swapped
    alive = Path(cfg["run_dir"]) / "remote-eval.alive"  # (scripts/remote_eval.py: its games still arrive)
    began = time.time()
    home_cfg, map_pool = cfg, cfg.get("eval_map_pool" if evaluating else "map_pool")  # (--map-pool: each launch its map)
    real_cfg = real_game_cfg(home_cfg) if not evaluating else None  # (--real-share's launches: --eval-map's game)
    while not stop.is_set() and os.getppid() == cfg["learner_pid"]:
        cfg = home_cfg  # (a real launch's settings were the last launch's alone)
        if map_pool:
            cfg = {**home_cfg, "map": mapframe.draw(rng, map_pool)}
        if evaluating and cfg.get("eval_fallback", 0) > 0:  # --eval-fallback: another machine plays them while
            try:                                            # its games keep coming; these only when they stop
                fresh = time.time() - alive.stat().st_mtime < cfg["eval_fallback"]
            except FileNotFoundError:  # (none yet, a fork's start: as long again for the worker's first games; they had
                fresh = time.time() - began < cfg["eval_fallback"]  # played an unpaired launch or two, audit 7)
            if fresh:
                time.sleep(15)
                continue
        if not evaluating and cfg.get("grpo_share", 0.0) > 0 and run_branch(wid, k, cfg, vocab, infer, out_q, name):
            continue  # (a branch of another slot's game first: its group waits for it)
        try:
            spec = json.loads(spec_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(1)
            continue
        races = [rng.choice(cfg["races"]), rng.choice(cfg["races"])]
        if cfg["mirror"]:  # both sides the same race (balanced by construction)
            races[1] = races[0]
        side = rng.randrange(2)  # the learner's
        if cfg.get("learner_races") and not evaluating:  # (--learner-races: the learner's race weighted, training only)
            names, weights = zip(*cfg["learner_races"].items())
            races[side] = rng.choices(names, weights)[0]
            if cfg["mirror"]:
                races[1 - side] = races[side]
        if evaluating and cfg.get("eval_current_races"):  # (burst_prep --current-races: a race specialist's burst; a
            races[side] = rng.choice(cfg["eval_current_races"])  # head-to-head pair's second game swaps the races, below)
            if cfg["mirror"]:
                races[1 - side] = races[side]
        ai = _choose(rng, spec["launch"])  # {"kind": "agents"} or {"kind": "ai", "difficulty"[, "delay"]}
        # --drills fortress (drills.py): --drill-share of the training launches are drills, whatever the league drew: the
        # learner's side an attacker race (drawn evenly), the other undead, the opponent the league's draw over itself and
        # its past snapshots; each game from a fortress state at that race's stage (the spec's, play_one). No draw at 0
        drill_race = drills.launch(cfg, rng) if not evaluating else None
        if drill_race is not None:
            ai = {"kind": "agents"}
            races[side], races[1 - side] = drill_race, drills.DEFENDER
        versus = None  # (--eval-vs: an evaluation launch of the current policy against a listed checkpoint)
        eval_tax = 0.0  # (--eval-handicap: this evaluation matchup's tax on the policy's side)
        # a probe burst (run.json's probe_plans, fullgame/probe.py: does a fixed plan beat our undead fortress?): every
        # evaluation launch a cell's, the current policy's side the plan's race against undead (the burst's policy or
        # --probe-vs, no target) or the AI, one of its two games with the plan as the side's target, one without
        probe = (probe_mod.launch(cfg["probe_cells"], rng, side, (cfg.get("eval_ai") or ["insane"])[0])
                 if evaluating and cfg.get("probe_cells") else None)
        # --heuristic-share / --eval-heuristic: the learner against the hand-written player (fullgame/heuristic.py),
        # its side in --heuristic-race; a training launch between agents, or an evaluation launch (eval_key "vs heuristic")
        heur = (not evaluating and ai["kind"] == "agents" and drill_race is None and cfg.get("heuristic_share", 0.0) > 0
                and rng.random() < cfg["heuristic_share"]) or (  # (no draw at 0: the runs' other draws as before)
            evaluating and not mirrored and probe is None and cfg.get("eval_heuristic", 0.0) > 0
            and rng.random() < cfg["eval_heuristic"])
        if heur:
            ai = {"kind": "agents"}
            races[1 - side] = cfg.get("heuristic_race") or "orc"
            if map_pool:  # (its building spots read the map's own world positions)
                cfg = home_cfg
        elif probe is not None:
            races, ai, eval_key = probe["races"], probe["ai"], "current"
        elif mirrored or (evaluating and cfg.get("eval_vs", 0.0) > 0 and cfg.get("eval_checkpoints")
                        and rng.random() < cfg["eval_vs"]):
            # each matchup both ways round (the current policy with either race; drawn alone, the races decided:
            # 0 of 19 as human against the checkpoint's orc read as a weaker policy)
            if mirrored:
                races, side, versus = mirrored.pop()
            else:
                versus = rng.choice(cfg["eval_checkpoints"])
                mirrored.append(([races[1], races[0]], side, versus))
            ai = {"kind": "agents"}
        elif evaluating:  # (--eval-games-per-actor: the yardstick only)
            # which policy: the current one, or one of --eval-checkpoints (head to head, at the same time).
            # Each matchup (races, sides, the AI's difficulty) is played by every policy in turn: drawn
            # apart, the policies' matchups differed (the AI's mean record in them 0.45 against 0.50),
            # and the AI-record share depends on the mix.
            if not paired:
                keys = (["current"] + (["current+z"] if cfg.get("eval_z") else []) + (["current+human"] if cfg.get("eval_human")
                        else []) + list(cfg.get("eval_checkpoints") or []))
                if cfg.get("eval_z") and cfg.get("eval_guide", 0.0) > 0 and cfg.get("guide_capable"):
                    keys.insert(2, "current+zg")  # (--eval-guide: its target followed with guidance; the worker's only)
                rng.shuffle(keys)
                diff = rng.choice(cfg.get("eval_ai") or ["normal", "insane"])
                htax = eval_handicap(cfg, rng)  # (--eval-handicap: the matchup's, for every policy in turn)
                paired = [(list(races), side, diff, key, htax) for key in keys]
            races, side, diff, eval_key, eval_tax = paired.pop(0)
            ai = {"kind": "ai", "difficulty": diff, "real": True}
        adv = agent_difficulty(cfg)  # (a person's income; with --opd-share the advisor's, protocol.ShadowAI)
        slots = [Agent(races[0], handicap=cfg["handicap"], difficulty=adv), Agent(races[1], handicap=cfg["handicap"], difficulty=adv)]
        real = bool(ai.get("real"))  # the real game (the yardstick, no curriculum)
        if real and real_cfg is not None:  # (on --eval-map's map, its costs and strategies, as the evaluation games:
            cfg = real_cfg  # until 2026-11-10 these launches played the run's map, echofast2, the AI untaxed alone)
        # --real-agents X: X of the training launches between agents (self, past snapshots) play the real game too, every
        # game of them from a late state of the real map (--real-late-from on: the late game where the base loses; the
        # states captured there in games against the AI hold its two bases and tier 3, which either agent may play)
        real_agents = (not evaluating and not heur and not versus and ai["kind"] == "agents" and real_cfg is not None
                       and drill_race is None  # (a drill: its own start)
                       and cfg.get("real_agents", 0.0) > 0 and rng.random() < cfg.get("real_agents", 0.0))  # (no draw at 0)
        if real_agents:
            cfg = real_cfg
        curr = ai["kind"] == "ai" and "by_race" in ai  # a curriculum game (League.knobs, by the learner's race)
        key = matchup(cfg["mirror"], races[side], races[1 - side])
        if curr:
            ai = {**ai, **ai["by_race"].get(key, {})}
        late = curr and ai.get("delay", 0.0) > 0  # the AI starts late: an agent slot till then
        if evaluating and not versus and not heur and eval_key == "current+human":  # (--eval-human: the policy's slot at
            slots[side] = Agent(races[side], handicap=cfg["handicap"], difficulty="normal")  # a person's income, as every
            # agent slot's now: agent_difficulty)
        if ai["kind"] == "ai":
            slots[1 - side] = (Agent(races[1 - side], handicap=cfg["handicap"], difficulty=ai["difficulty"]) if late
                               else BuiltinAI(races[1 - side], ai["difficulty"], handicap=cfg["handicap"]))
            if curr:  # (the handicap is the launch's: the level when it started)
                slots[side] = Agent(races[side], handicap=int(ai.get("handicap", cfg["handicap"])), difficulty=adv)
        agents_only = ai["kind"] != "ai"
        # GRPO's sources: games between agents with a seed (the built-in AI's games do not replay)
        seeded = (agents_only and not evaluating and cfg.get("grpo_share", 0.0) > 0 and not heur and ai["kind"] != "lexploit"
                  and drill_race is None)  # (a drill's start is its own: no branches)
        # a restart goes on to the next pair of players (--pairs), or reloads the map (1 s).
        # (--scripted-reset: games without the built-in AI reset by script for the same players instead,
        # 0.1 s, but not to a new game: see GameSetup.melee_reset)
        setup = GameSetup(map=cfg["map"], slots=slots, step_seconds=cfg["step_seconds"],
                          max_game_seconds=cfg["max_minutes"] * 60, victory="decisive", window=(320, 240),
                          record_ai_orders=cfg.get("opd_share", 0.0) > 0,
                          draw=False,  # (nobody looks: videos are played back from the replays, drawing)
                          wait_floor_ms=cfg["wait_floor_ms"], melee_reset=agents_only and cfg["scripted_reset"],
                          native_obs=cfg["native_obs"], nice=cfg.get("game_nice", 0), d3d_thread=False,
                          render_threads=0, pairs=cfg.get("pairs", 1),
                          # (evaluation: the exact game, never shim/approx.c's approximations)
                          cuts=(exact_cuts(cfg.get("game_cuts")) if evaluating else cfg.get("game_cuts")) or None,
                          seed=rng.randint(1, cfg.get("grpo_seeds", 8)) if seeded else 0,
                          obs_full=bool(cfg.get("obs_full")))  # (--obs-full: the harness's events 101-109)
        per_launch = cfg["games_per_process"] * (cfg["agent_games_factor"] if agents_only else 1)
        if evaluating:  # (a launch's games share their matchup and opponent: at 8 a launch, 34 of a policy's 40 games head
            per_launch = min(per_launch, EVAL_PER_LAUNCH)  # to head were one matchup; evaluation's verdicts need many)
        try:
            with GameInstance(setup, name=name, timeout=120) as g:
                if map_pool and cfg is not real_cfg:  # (another map's positions as the process's frame reads them)
                    g = mapframe.framed(g, cfg["map"])
                obs = g.start()
                fresh = True
                for n in range(per_launch):
                    if stop.is_set() or os.getppid() != cfg["learner_pid"]:
                        return
                    try:
                        spec = json.loads(spec_path.read_text())
                    except (FileNotFoundError, json.JSONDecodeError):
                        pass
                    opp = ({"name": f"script:ai-{ai['difficulty']}" + (" (real)" if real else ""), "kind": "ai"}
                           if ai["kind"] == "ai" else
                           probe_mod.opponent(cfg) if probe is not None else  # (the probe's undead: the burst's policy)
                           {"name": f"heuristic:{races[1 - side]}", "kind": "heuristic",
                            **({"eval_tag": f"vs heuristic:{races[1 - side]}"} if evaluating else
                               {"strategy": heuristic_strategy(cfg, races[1 - side], rng)})} if heur
                           else {"name": "exploiter", "kind": "exploiter",  # (its newest weights, as the spec names them)
                                 **({"path": spec["exploiter"]} if spec.get("exploiter") else {})} if ai["kind"] == "exploit"
                           else (lx_game(spec, ai["index"], rng) or dict(_choose(rng, spec["agents"])))
                           if ai["kind"] == "lexploit"  # (--league-exploiters: its opponent from the league, by PFSP)
                           else {"name": f"eval-vs:{versus}", "kind": "past", "path": versus,
                                 "eval_tag": "vs " + "/".join(Path(versus).parts[-3::2])} if versus
                           else dict(_choose(rng, spec["agents"])))
                    if not evaluating:  # (--exploiter-z life: its life strategies, the opponent side's targets)
                        with_life_z(spec, opp)
                    if agents_only and not versus and not heur and probe is None and drill_race is None:  # races apart: the
                        # stronger one's income taxed (League.balance; a drill untaxed: its stage moves by the attacker's
                        # score, which the balance's tax, by who is expected to win, would pull toward a half)
                        taxed, share = balance_tax(spec, races)
                        if cfg.get("win_balance"):  # (the model's cap: the races' balance until it is fitted)
                            share = min(share, cfg.get("win_balance", 0.0))
                            if opp.get("kind") in ("exploiter", "lexploit"):  # (--win-balance leaves the races' balance where a fork
                                # found it, and only self and past games get the model's tax: the exploiter's games had
                                # the frozen levels for good, 199 of fgself-193's first 239 taxed, most at the cap of 0.5,
                                # the learner winning 18% when it paid and 75% when the exploiter did; untaxed, as
                                # AlphaStar's, its score and reward are its play's)
                                share = 0.0
                        if share > 0:
                            opp["tax"], opp["tax_side"] = share, taxed
                        if spec.get("win_balance") and opp.get("kind") in ("self", "past"):  # (--win-balance: by who
                            opp["win_balance"] = spec["win_balance"]  # is expected to win, play_one)
                    if real_agents:  # (--real-agents: a late start, play_one; none fits: a game from minute 0)
                        opp["late_only"] = True
                    # on-policy distillation: the built-in AI advises the learner (never in the real game)
                    opp["advise"] = not real and rng.random() < cfg.get("opd_share", 0.0)
                    if evaluating and not versus and not heur and eval_key != "current":
                        opp["eval_key"] = eval_key
                    if probe is not None:  # (the cell's plan game or its control, in turn: probe.game)
                        opp.update(probe_mod.game(probe, n, cfg))
                    if drill_race is not None:  # (--drills: the race's stage now, the spec's; play_one sets it up)
                        opp["drill"] = {"race": drill_race, "stage": drills.stage_of(spec, drill_race), "siege": True}
                    if evaluating and eval_tax > 0 and ai["kind"] == "ai":  # (--eval-handicap: the policy gathers that
                        # much less; a game of its own name and key, so the untaxed yardstick's readers leave it out)
                        pct = int(round(100 * eval_tax))
                        opp["name"] = opp["name"].replace(" (real)", f" (real, agent -{pct}%)")
                        opp["tax"], opp["tax_side"], opp["eval_handicap"] = eval_tax, side, pct
                    if "shaping" in spec:  # (--shaping-anneal: the weight now, the game's for its whole length)
                        opp["shaping"] = spec["shaping"]
                    if curr:  # the curriculum's current knobs for this AI
                        now = next((x.get("by_race", {}).get(key, ai) for x in spec["launch"]
                                    if x.get("difficulty") == ai["difficulty"] and not x.get("real")), ai)
                        opp["curriculum"] = now.get("level", 0.0)
                        if late:
                            opp["start"] = int(round(now.get("delay", 0.0) / cfg["step_seconds"]))
                        if now.get("tax", 0.0) != 0:  # (< 0: a bonus, --curriculum-floor; or the learner's tax)
                            opp.update(curriculum_tax(now["tax"], cfg, side))
                    # a video: the first game of a launch (its replay then holds just this game)
                    film = films and fresh and time.time() >= next_video and ai["kind"] != "lexploit"  # (a league
                    # exploiter's game: no video of the learner's)
                    # GRPO: the first game of a launch (a fresh start, as the branches' launches) may be a source
                    grpo = ({"source": int(rng.uniform(*cfg["grpo_branch"]) / cfg["step_seconds"])}
                            if seeded and n == 0 and not film and rng.random() < cfg["grpo_share"] else None)
                    src_opp = copy.deepcopy(opp) if grpo else None
                    ep = play_one(g, obs, cfg, vocab, races, side, opp, infer, out_q, wid, record=film,
                                  train=not evaluating, grpo=grpo)
                    if grpo and grpo.get("record"):  # (it reached its branch step: a group of branches from there)
                        with _BRANCH_LOCK:
                            _BRANCHES.append({"setup": setup, "record": grpo["record"], "races": list(races),
                                              "side": side, "opp": src_opp, "left": cfg["grpo_group"],
                                              "n": cfg["grpo_group"], "done": []})
                    if film:
                        next_video = time.time() + period
                        film_game(g, ep, cfg, wid, None if evaluating else render_q)  # (an evaluation game: saved, not
                        # rendered)
                    if n + 1 < per_launch:
                        due = films and time.time() >= next_video and ai["kind"] != "lexploit"
                        fresh = due or g._ended  # (a filmed game ended its process: the restart relaunches)
                        obs = g.restart(relaunch=due)
        except Exception as e:  # noqa: BLE001 (a new launch)
            print(f"actor {wid}/{k}: {type(e).__name__}: {e}", flush=True)
            if not getattr(actor_main, "_traced", False):  # (the first one's traceback: a new flag's bug in the games
                actor_main._traced = True                  # had shown only its message, fgself-275)
                import traceback
                traceback.print_exc()
            time.sleep(2)


def lx_game(spec: dict, index: int, rng: random.Random) -> dict | None:
    """A league exploiter's launch's next game (--league-exploiters): its opponent drawn from the league's spec (PFSP,
    League.lx_opponents) -> play_one's `opp` ("name" the opponent's: "main", "exploiter" or a member's; the league
    exploiter plays the learner's side `side` and trains alone); None while the spec has no weights of it published."""
    lx = next((x for x in spec.get("league_exploiters") or () if x.get("index") == index), None)
    if lx is None or not lx.get("path") or not lx.get("opponents"):
        return None
    o = _choose(rng, lx["opponents"])
    return {"name": o["name"], "kind": "lexploit", "lx": index, "lx_path": lx["path"], "vs_kind": o["kind"],
            **({"vs_path": o["path"]} if o.get("path") else {})}


def heuristic_strategy(cfg: dict, race: str, rng: random.Random) -> str:
    """--heuristic-strategy: the hand-written player's strategy in a training game ("" its race's default)."""
    spec = cfg.get("heuristic_strategy") or "default"
    if spec == "default":
        return ""
    from .heuristic import STRATEGIES, strategies
    if spec == "random":
        return rng.choice(strategies(race) or [""])
    return spec if spec in STRATEGIES and STRATEGIES[spec].race == race else ""


def life_matchup(race: str, opp: str) -> str:
    """--exploiter-z life: a life map's key, the player's race against its opponent's ("human/orc")."""
    return f"{race}/{opp}"


def z_short(st: dict | None) -> str:
    """A strategy's short name: its signature (narrow strategies: heroes|army), else its source and first items."""
    if not st:
        return ""
    if st.get("sig"):
        return str(st["sig"])
    first = sorted((st.get("t") or {}).items(), key=itemgetter(1))[:4]
    return f"{st.get('src', '?')}:" + "+".join(c for c, _ in first)


def with_life_z(spec: dict, opp: dict) -> dict:
    """--exploiter-z life: a game's opponent with its life strategies (`opp["z_map"]`, one per matchup) when the league's
    spec has a map under its name ("z_maps": the main exploiter's current life as "exploiter", and each exploiter
    snapshot that joined the league with its own life's): the main exploiter's games, a past member's, and a league
    exploiter's against either. Its side plays them as targets in play_one (life_strategy). Rides in the spec, which
    every machine's games read (the remote machines' too: no file of the run's needed there)."""
    got = (spec.get("z_maps") or {}).get(opp.get("name"))
    if got and opp.get("kind") in ("exploiter", "past", "lexploit"):
        opp["z_map"] = got
    return opp


def life_strategy(opp: dict, races: list[str], s: int, side: int) -> dict | None:
    """--exploiter-z life: side `s`'s target from its player's life strategies (opp["z_map"], with_life_z), the one for
    its matchup. Only the opponent's side has one (1 - side: the main exploiter, an exploiter snapshot in the league,
    or in a league exploiter's game its opponent); None for any other side, without a map, or for a matchup it lacks."""
    zmap = opp.get("z_map")
    if not zmap or s != 1 - side:
        return None
    return zmap.get(life_matchup(races[s], races[1 - s]))


def side_strategy(cfg: dict, pool: dict, key: str, s: int, side: int, races: list[str], opp: dict, record: bool,
                  rng) -> dict | None:
    """The strategy a training game's side `s` (played by `key`) plays toward, unscaled; None: none. The learner's
    current sides --z-share of their games (a filmed game's learner always), drawn for their matchup (winners first);
    --exploiter-z life: the opponent's side with a life map (the main exploiter, an exploiter snapshot that joined the
    league) its life's strategy for the matchup, in every game (life_strategy)."""
    if key == "current":
        if rng.random() < cfg.get("z_share", 0.5) or (record and s == side):
            return strat.sample(pool, races[s], races[1 - s], rng, bool(cfg.get("z_winners", 1)), cfg.get("z_src", ""))
        return None
    return life_strategy(opp, races, s, side)


def target_sides(cfg: dict, pool: dict | None, keys: dict, trained, side: int, races: list[str], opp: dict,
                 record: bool, rng):
    """play_one's target draw in a training game: (side, strategy) for each policy side with a target (`keys`: the
    policies' keys by side; `trained`: the sides with a trajectory), lazily, side by side: the caller draws each one's
    modes before the next side's strategy (the draws' order as before). A current side without a trajectory (a league
    exploiter's opponent) none; without a pool (an evaluation game) none."""
    if pool is None:
        return
    for s in sorted(keys):
        if keys[s] == "current" and s not in trained:
            continue
        st = side_strategy(cfg, pool, keys[s], s, side, races, opp, record, rng)
        if st is not None:
            yield s, st


_POOLS: dict[str, dict] = {}


@lru_cache(maxsize=1)
def trainable_units() -> frozenset:
    """The units a race's building trains (strategy_pool's army mixes; a late start's targets, late.plan_target)."""
    from .techtree import tree
    return frozenset(u for u, ms in tree().makers.items() if any(m[:1] in "houe" for m in ms))


def strategy_pool(cfg: dict) -> dict | None:
    """The run's strategies (--z-pool: fullgame/strategy.py), read once per process."""
    path = cfg.get("z_pool")
    if not path:
        return None
    if path not in _POOLS:
        pool = json.loads(Path(path).read_text())
        if pool.get("shop_items") and not cfg.get("z_shop"):  # (a pool with items bought, a run without --z-shop: as
            bought = {c for v in pool.pop("shop_items").values() for c in v}  # the pool without them)
            pool["strategies"] = [{**s, "t": {c: v for c, v in s["t"].items() if c not in bought}}
                                  for s in pool["strategies"]]
        if fx.NEUTRAL == 2:  # (--neutral 2: no mercenaries to buy, none in the targets)
            from .neutral import MERCENARIES
            pool["strategies"] = [{**s, "t": {c: v for c, v in s["t"].items() if c not in MERCENARIES}}
                                  for s in pool["strategies"]]  # (the items' list stays: it is the inputs' slots)
        # the army mixes: only units a race's building trains (mercenaries, zeppelins, shredders, a morph's other
        # form: a third of the target games' mixes held some, a gap no play could close; audit 4)
        trainable = trainable_units()
        pool["strategies"] = [{**s, "n": {c: v for c, v in (s.get("n") or {}).items()
                                          if not strat.is_army(c) or c in trainable}} for s in pool["strategies"]]
        _POOLS[path] = pool
    return _POOLS[path]


HALLS = {int.from_bytes(c.encode(), "big") for c in
         ("htow", "hkee", "hcas", "ogre", "ostr", "ofrt", "unpl", "unp1", "unp2", "etol", "etoa", "etoe")}
AT_MINES = {"htow", "ogre", "unpl", "etol", "ugol", "egol"}  # (with a hall already: an expansion)
WORKER_TYPES = {"human": "hpea", "orc": "opeo", "undead": "uaco", "nightelf": "ewsp"}
_MINE_CODES: dict = {}  # (race -> its worked mines' types, features.ECON_WORKERS', as features.isin's sorted codes)
# a target's hall or haunted gold mine is its expansion (the starting hall is no item): made only by one far from home
# at a gold mine (trace.Production); a second hall at home had counted (16% of fgself-122's games built one)
EXPANSION_ITEMS = {"htow", "ogre", "unpl", "etol", "ugol"}
RENDER_NICE = 10  # (the run's video renderer: frame-stepped, so a lower priority only slows it; at 0 it took ~2 of the
# 32 threads from the niced games, 6% of the machine)
TEACH_POINT = 0.5  # (--teach-point: the teacher's lessons' place in its loss, distill_loss)
TEACH_FLOOR = None  # (--teach-floor P: (the floored order classes [O+1] on the learner's device, log P); main sets it)
TEACH_FLOOR_PLACE = None  # (--teach-floor-orders moves: (the attack-move's class [O+1], log P): floored with its place)
TEACH_FLOOR_POINTER = None  # (--teach-floor-orders harvest: (the harvest on a unit's class [O+1], log P): with its pointer)
TEACH_FLOOR_LESSONS = None  # (--teach-floor-orders workers: (the workers' train classes [O+1], log P): the teacher's rows only)


FLOOR_GROUPS = ("attack", "spells", "halls", "army", "upgrades", "moves", "harvest", "workers")


def floor_classes(vocab: dict, groups=("attack", "spells")) -> torch.Tensor:
    """--teach-floor's order classes [O+1] (--teach-floor-orders): "attack" an attack on a unit, "spells" the spell
    lesson's spells (teacher.SPELL_LESSONS, immolation's on and off) in any form the vocabulary has them, "halls" the
    expansion lesson's halls (a town hall, great hall or tree of life built at a point; a haunted gold mine on a mine),
    "army" the army lesson's units (teacher.ANTI_AIR, TIER_UNITS: their train orders), "upgrades" the upgrade lesson's
    weapon and armor research (teacher.UPGRADES). ("moves", "harvest" and "workers": floor_place_classes,
    floor_pointer_classes, floor_lesson_classes.)"""
    from .teacher import ANTI_AIR, ATTACK, HALL, SPELL_LESSONS, TIER_UNITS, TOGGLES, UPGRADES, _spell_tables
    from .neutral import fourcc
    bad = set(groups) - set(FLOOR_GROUPS)
    if bad:
        raise SystemExit(f"--teach-floor-orders: unknown {sorted(bad)} (of {FLOOR_GROUPS})")
    oids = set()
    if "spells" in groups:
        _, info, ids = _spell_tables()
        oids = {ids[info[c].order] for c in SPELL_LESSONS if c in info and info[c].order in ids}
        oids |= {ids[n] for _, on, off in TOGGLES.values() for n in (on, off) if n in ids}
    forms = {(ATTACK, fx.UNIT)} if "attack" in groups else set()
    if "halls" in groups:
        forms |= {(fourcc(h), fx.POINT) for r, h in HALL.items() if r != "undead"} | {(fourcc("ugol"), fx.UNIT)}
    if "army" in groups:
        forms |= {(fourcc(u), fx.IMMEDIATE) for t in (ANTI_AIR, TIER_UNITS) for us in t.values() for u in us}
    if "upgrades" in groups:
        forms |= {(fourcc(c), fx.IMMEDIATE) for pairs in UPGRADES.values() for pair in pairs for c in pair}
    m = torch.zeros(len(vocab["orders"]) + 1, dtype=torch.bool)
    for i, (oid, kind) in enumerate(vocab["orders"]):
        m[i + 1] = (int(oid), int(kind)) in forms or int(oid) in oids
    return m


def expand_lesson_from(cfg: dict, late_start: dict | None) -> float:
    """--expand-lesson-from for a game's teachers: S (0: none). In a late start, whose clock starts at 0 at the captured
    game's minute, what is left of S then (a second at least): S is a game second of the game the state is from, and
    a state from minute 8-16 is past it. (A two-base start's state has no minute: S as it is.)"""
    s = float(cfg.get("expand_lesson_from", 0.0) or 0.0)
    if s > 0 and late_start is not None and late_start.get("minute"):
        pace = cfg.get("lesson_time_scale") or teacher_pace(cfg["map"])
        s = max(s - 60.0 * float(late_start["minute"]) / pace, 1.0)
    return s


def expand_lesson_until(cfg: dict, late_start: dict | None) -> float:
    """--expand-lesson-until for a game's teachers: S (0: no limit). In a late start what is left of S then (a second at
    least: a state from past S has no early expansion lessons), as expand_lesson_from."""
    s = float(cfg.get("expand_lesson_until", 0.0) or 0.0)
    if s > 0 and late_start is not None and late_start.get("minute"):
        pace = cfg.get("lesson_time_scale") or teacher_pace(cfg["map"])
        s = max(s - 60.0 * float(late_start["minute"]) / pace, 1.0)
    return s


def creep_lesson_until(cfg: dict, late_start: dict | None) -> float:
    """--creep-lesson-until for a game's teachers: S (0: all game; the teacher's limit is S times its pace). In a late
    start what is left of S then (a second at least: a state from past S has no creep lessons), as expand_lesson_until.
    Taken as it was, a late start from minute 8-16 had its creep lessons for S more seconds of its own clock (fgself-257,
    "the creep lesson as meant", --creep-lesson-until 480: 5,810 of its lessons in late starts, all past minute 8)."""
    s = float(cfg.get("creep_lesson_until", 0.0) or 0.0)
    if s > 0 and late_start is not None and late_start.get("minute"):
        pace = cfg.get("lesson_time_scale") or teacher_pace(cfg["map"])
        s = max(s - 60.0 * float(late_start["minute"]) / pace, 1.0)
    return s


def hunt_press_from(cfg: dict, late_start: dict | None) -> float:
    """--hunt-press for a game's teachers: S (0: none; the teacher's own game second, no pace). In a late start what is
    left of S then (a second at least: a state from past S presses from its start). Taken as it was, a late start from
    minute 8-16 pressed only from S seconds of its own clock, game minute 20-28 at S 720 (fgself-255: a quarter of its
    training games were late starts, the long games the press was for)."""
    s = float(cfg.get("hunt_press", 0.0) or 0.0)
    if s > 0 and late_start is not None and late_start.get("minute"):
        s = max(s - 60.0 * float(late_start["minute"]), 1.0)
    return s


def floor_lesson_classes(vocab: dict, groups=()) -> torch.Tensor | None:
    """--teach-floor-orders workers: the order classes [O+1] floored at --teach-floor on the heuristic teacher's own
    lessons only (the rows marked "y_teach"; distill_loss): the races' workers' train orders, the early expansion
    lesson's worker for the new mine (--expand-lesson-from), and a move at a point, the expansion lesson's acolyte
    walking to a mine it does not see (the teacher's only move). A target's builder labels the train orders too
    (--z-workers: the target's worker count), and those keep their push: floored by class, as floor_classes' groups
    are, a target game's workers would be capped with them. None without the group."""
    from .neutral import fourcc
    from .teacher import RACE_WORKER
    if "workers" not in groups:
        return None
    forms = {(fourcc(w), fx.IMMEDIATE) for w in RACE_WORKER.values()} | {(fx.MOVE, fx.POINT)}
    m = torch.zeros(len(vocab["orders"]) + 1, dtype=torch.bool)
    for i, (oid, kind) in enumerate(vocab["orders"]):
        m[i + 1] = (int(oid), int(kind)) in forms
    return m


def floor_place_classes(vocab: dict, groups=()) -> torch.Tensor | None:
    """--teach-floor-orders moves: the order classes [O+1] whose lessons teach their place alone, under a floor: the
    attack-move (the creep lesson's, the expansion lesson's camp, the hunt lesson's). Such a lesson never pushes its
    order, and pushes its point only while the point's chance given an attack-move is under --teach-floor-place
    (distill_loss). An attack-move is a common order: a floor on the order holds nothing back; the place's loss pulled
    every attack-move to the lesson's cells (fgself-245/246: the armies walked to the camps' spots all game, dead camps
    too, 1,655 orders to one cell in a game), and the order's push alone made the army give 1.4-3.3 attack-moves a step
    (fgself-247); each 0.05-0.18 against insane. None without the group."""
    from .teacher import ATTACK
    if "moves" not in groups:
        return None
    m = torch.zeros(len(vocab["orders"]) + 1, dtype=torch.bool)
    for i, (oid, kind) in enumerate(vocab["orders"]):
        m[i + 1] = (int(oid), int(kind)) == (ATTACK, fx.POINT)
    return m


def floor_pointer_classes(vocab: dict, groups=()) -> torch.Tensor | None:
    """--teach-floor-orders harvest: the order classes [O+1] whose lessons teach their pointer alone, under a floor: the
    harvest order on a unit (a gold mine: the expansion lesson's workers sent to the new mine). Harvest is a common
    order, as the attack-move (floor_place_classes): such a lesson never pushes the order, and pushes its pointer (which
    mine) only while the pointer's chance given the harvest order is under --teach-floor-pointer (distill_loss). None
    without the group."""
    from .teacher import HARVEST
    if "harvest" not in groups:
        return None
    m = torch.zeros(len(vocab["orders"]) + 1, dtype=torch.bool)
    for i, (oid, kind) in enumerate(vocab["orders"]):
        m[i + 1] = (int(oid), int(kind)) == (HARVEST, fx.UNIT)
    return m


def teach_floored(lp_y, y):
    """--teach-floor: a label's log-chance with the floored orders' (attacks on a unit, the spell lesson's spells) capped
    at log P, so their labels push only while the unit's chance of the order is under P (fgself-218: an uncapped lesson
    of a rare order spread it to every unit, 77-84% of the attacks in 20 minutes); the others' as they are."""
    if TEACH_FLOOR is None:
        return lp_y
    fm, lf = TEACH_FLOOR
    return torch.where(fm[y], lp_y.clamp(max=lf), lp_y)
UNTAXED_PAST = 0.25  # (--win-balance: the share of games against past snapshots left untaxed, PFSP's)
WORKER_IDS = {int.from_bytes(c.encode(), "big") for c in WORKER_TYPES.values()}
_FOOD: dict[int, int] = {}


def unit_food() -> dict[int, int]:
    """Unit type id -> its food (the game's tables; --z-modes' army size)."""
    if not _FOOD:
        from ..data.objects import unit_table
        _FOOD.update({int.from_bytes(c.encode(), "big"): u.food for c, u in unit_table().items()})
    return _FOOD
SUPPLY_TYPES = {"human": "hhou", "orc": "otrb", "undead": "uzig", "nightelf": "emow"}
ITEM_NEAR = 1000.0  # (--z-shop: the target builder buys a due item with a hero this near the shop, at home; none from afar)
CANCEL = 851976  # a building's queue: its last unit


class _Unit(tuple):
    """A unit as the target builder reads it (protocol.Unit's names and values: id, type_id, owner, x, y, hp, order,
    flags, type, alive, is_hero, is_structure, is_worker), from a row of the step's table (unit_from_row made a Unit
    with its flags an enum: ~5x the instructions)."""
    __slots__ = ()
    id = property(lambda u: u[0])
    type_id = property(lambda u: u[1])
    owner = property(lambda u: u[2])
    x = property(lambda u: u[3])
    y = property(lambda u: u[4])
    hp = property(lambda u: u[5])
    order = property(lambda u: u[6])
    flags = property(lambda u: u[7])
    type = property(lambda u: _rawcode(u[1]))
    alive = property(lambda u: not u[7] & 1024)
    is_hero = property(lambda u: bool(u[7] & 1))
    is_structure = property(lambda u: bool(u[7] & 2))
    is_worker = property(lambda u: bool(u[7] & 4))


def _unit(r: list) -> _Unit:
    """A row of the step's table (features' columns, as a list) as a _Unit."""
    return _Unit((r[1], r[2], r[3], r[4], r[5], r[7], r[11], r[12]))


_AWAY = 16 | 32  # (UnitFlags.HIDDEN | UnitFlags.LOADED: in a mine, or loaded)
_REPAIR = 852024  # (play.REPAIR)
# the builder's columns of its own rows (id, type, owner, x, y, hp, order, flags) and how a row becomes a unit: the step's
# table (features' columns) or the native one (native.py's)
_ROW_COLS = (fx.C_ID, fx.C_TYPE, fx.C_OWNER, fx.C_X, fx.C_Y, fx.C_HP, fx.C_ORDER, fx.C_FLAGS, _unit)
_UA_COLS = (0, 1, 2, 3, 4, 6, 10, 11, unit_from_row)
_UNIT_COLS = np.array(_ROW_COLS[:8], np.intp)


def _units(rows: np.ndarray, c: tuple) -> list:
    """The builder's units of these rows (`c`: _ROW_COLS, light _Units of their 8 columns; or _UA_COLS, Units)."""
    if c is _ROW_COLS:
        return [_Unit(r) for r in rows[:, _UNIT_COLS].tolist()] if len(rows) else []
    return [unit_from_row(r) for r in rows.tolist()]


class TargetBuilder:  # (uses protocol.Build and ImmediateOrder, imported below with the other commands)
    """--z-build: for a side playing toward a target strategy, the harness starts what the agent leaves
    undone: the earliest target item due by now (its time in the strategy) that is neither made nor under
    way, or, while the player lacks what it needs (the tech tree: a requirement, or a building that makes
    it), the first of those it can start. A building with the worker nearest the town hall (one outside a
    mine; with none, a worker first); a unit, hero, research or a hall's next tier at a building that makes
    it, an idle one first (else a unit or research queued; the game refuses an upgrade or a hero behind
    others, so for its next tier a hall training workers has their queue cancelled, or, taught, gets the
    upgrade as its label). Out of supply, a farm first
    (a unit ordered then waits in its building's queue, never starting, and blocks a next tier behind it). At most one a step, when the player can pay for it; an order that
    starts nothing is given again after 20 steps, and after three refusals not that game. The game's
    events tell what is under way (the agent's own orders too) and which buildings are busy (a building's
    current order reads 0 while it trains). Expansions and everything else stay the agent's."""

    def __init__(self, cfg: dict, vocab: dict, side: int, st: dict, rng: random.Random):
        from . import techtree
        self.side, self.st, self.rng, self.race = side, st, rng, st["race"]
        self.teach = cfg.get("z_build", 0) == 2  # (its orders labels only: a busy building's decision too)
        self.costs = cfg.get("costs_array")
        self.cls = {(int(o), int(k)): c for c, (o, k) in enumerate(vocab["orders"], start=1)}
        self.tree = techtree.tree()
        self.upgraded = {to for tos in self.tree.upgrades.values() for to in tos}  # (a keep, a guard tower)
        self.tried: dict[str, int] = {}
        self.started: dict[str, float] = {}  # items under way -> since (game time)
        self.busy: dict[int, tuple[str, ...]] = {}  # the side's buildings at work -> what they make
        self.site: dict[int, str] = {}  # its buildings under construction -> their types
        self.log: dict[str, list[int]] = {}  # item -> [orders given, accepted by the game] (the episode row)
        self.last = ""
        self.refused: Counter = Counter()  # its orders the game refused, per item (carried out: --z-build 1)
        self.why: list = []  # the refused orders' context (the episode row's z_refusals: the first 40)
        self.agent_now: set = set()
        self.frames: dict[int, tuple[int, int]] = {}  # its buildings under construction -> (hit points, since)
        self.blocked: dict[str, Counter] = {}  # item -> why it was not ordered, per step (the episode row)
        self.why_not = ""
        self.reserve: tuple[int, int, int] | None = None  # (order class, gold, lumber): saved for (View.reserve)
        self.ctx: list = []
        self.z_workers = bool(cfg.get("z_workers", 0))  # (--z-workers: its target's workers, workers())
        self.worker_at = -99.0  # (game time of its last worker order)
        held = st.get("held") or ()  # (--late-z: what a placed base holds and no game event told: a hero's place among
        self.placed_research = {c for c in held if c[:1] == "R"}  # the side's, what its research leads to)
        self.placed_heroes = sum(1 for c in held if techtree.is_hero(c))
        self.shop_items = frozenset()  # (--z-shop: the target's items bought, _buy)
        if cfg.get("z_shop"):
            from .shopitems import ITEM_NAMES
            self.shop_items = frozenset(c for c in st["t"] if c in ITEM_NAMES)

    def observe(self, obs) -> None:
        """The items the side started, finished or cancelled in the step just taken (its events)."""
        rawcode = fx.rawcode
        now = obs.game_time
        for c in [c for c, t0 in self.started.items() if now - t0 > 240]:  # (lost track: one destroyed unfinished)
            del self.started[c]
        if not obs.events:
            return
        owner = getattr(obs, "_owners", None)  # (made once per observation: both sides' builders read it)
        if owner is None:
            ua = getattr(obs, "unit_array", None)  # (the native table's columns, not a Unit object per unit: see _mine)
            owner = dict(zip(ua[:, 0].tolist(), ua[:, 2].tolist())) if ua is not None else {u.id: u.owner for u in obs.units}
            obs._owners = owner
        for e in obs.events:
            k = int(e.kind)
            if owner.get(e.a) != self.side and not (k == 1 and (e.a in self.site or e.a in self.busy)):  # (a dead
                continue  # unit is mostly gone from the step that reports it: its own sites and makers known; audit 8)
            if k == 2:  # construction: a=structure, b=type
                self.site[e.a] = rawcode(e.b)
                self.started[rawcode(e.b)] = now
            elif k in (5, 8, 11):  # training, research, upgrade (b: the type upgraded from)
                made = self.tree.upgrades.get(rawcode(e.b), ()) if k == 11 else (rawcode(e.b),)
                self.busy[e.a] = made
                self.started.update(dict.fromkeys(made, now))
            elif k in (3, 4) or (k == 1 and e.a in self.site):  # finished, cancelled or destroyed
                self.started.pop(self.site.pop(e.a, ""), None)
            elif k in (6, 7, 9, 10, 12, 13) or k == 1:
                for c in self.busy.pop(e.a, ()):
                    self.started.pop(c, None)

    def _own_rows(self, obs):
        """The side's living units' rows, once a step: of the step's table when commands() was given it (features'
        columns: features.own_alive's copy, made once a step for the teacher and the modes too), else of the native
        table (native.py's columns); None without either. self._cols: their columns (_ROW_COLS or _UA_COLS)."""
        if getattr(self, "_rows_of", None) is not obs:
            rows = getattr(self, "_step_rows", None)
            self._rows_of = obs
            if rows is not None and rows[1] is obs:
                self._own, self._cols = fx.own_alive(rows[0], self.side), _ROW_COLS
            else:
                ua = getattr(obs, "unit_array", None)
                self._own = ua[(ua[:, 2] == self.side) & ((ua[:, 11] & fx.DEAD) == 0)] if ua is not None else None
                self._cols = _UA_COLS
        return self._own

    def _mine(self, obs) -> list:
        """The side's living workers (all its living units without the native table) as Unit objects, once a step,
        made from its own rows of the native table only when an order needs them: what order() and resume() pick
        from (every unit of the game made one each step, and their enum flags tested, had been ~10% of an actor's
        time; its army too, ~2%; its buildings: _done)."""
        if getattr(self, "_mine_of", None) is obs:
            return self._mine_list
        own = self._own_rows(obs)
        if own is not None:
            c = self._cols
            mine = _units(own[(own[:, c[7]] & fx.WORKER) > 0], c)
        else:
            mine = [u for u in obs.units if u.owner == self.side and u.alive]
        self._mine_of, self._mine_list = obs, mine
        return mine

    def _done(self, obs) -> list:
        """The side's finished buildings as Unit objects, once a step (order()'s makers and halls: a unit or research
        needs no worker, and most orders end there)."""
        if getattr(self, "_done_of", None) is obs:
            return self._done_list
        own = self._own_rows(obs)
        if own is not None:
            c = self._cols
            fl = own[:, c[7]]
            done = _units(own[(fl & fx.STRUCTURE > 0) & (fl & fx.CONSTRUCTING == 0)], c)
        else:
            done = [u for u in self._mine(obs) if u.is_structure and not int(u.flags) & fx.CONSTRUCTING]
        self._done_of, self._done_list = obs, done
        return done

    def commands(self, obs, made: dict, t: int, step_s: float, ordered=(), rows=None) -> list:
        """`ordered`: the agent's commands this step (the game refuses the same hero or next tier twice: the
        builder's order is then no refusal of its own). `rows`: unit_rows(obs, t), when the caller has them."""
        self._step_rows = (rows, obs) if rows is not None else None
        self.observe(obs)
        self.held = None
        self.lumber_short = False  # (a due item short of lumber this step: the teacher's lumber lesson, Teacher.economy)
        self.agent_now = {fx.rawcode(o) for x in ordered
                          if (o := getattr(x, "building", None) or getattr(x, "item", None) or getattr(x, "order", 0)) >= fx.TYPE_CODE}
        p = obs.players.get(self.side)
        if p is None:
            return []
        if (cmd := self.resume(obs, t)) is not None:
            self.last = "resume"
            self.log.setdefault("resume", [0, 0])[0] += 1
            return [cmd]
        now = obs.game_time
        due = sorted((t0, c) for c, t0 in self.st["t"].items() if t0 <= now and c not in made and c not in self.started)
        food = SUPPLY_TYPES.get(self.race)  # out of supply: a unit ordered waits in its building's queue and
        need = next((int(self.costs[k][2]) for _, c in due if (k := self._class(c))), 0) if self.costs is not None else 0
        supply_first = p.food_cap < 100 and p.food_used + max(2, need) > p.food_cap and food not in self.started
        if supply_first:  # blocks it (a next tier is refused behind it): supply first (by the next item's food:
            due.insert(0, (0.0, food))  # 3-7 food items had waited as "food" with no farm taught; audit 9)
        if not due:
            self.reserve = None
            return self.workers(obs, p, t)
        own = self._own_rows(obs)
        mine = done = None  # (Unit objects: made when an order needs them)
        if own is not None and self._cols is _ROW_COLS and featnative.lib() is not None:  # (featnative.side's, made
            pk = featnative.side(rows, self.side)  # by View.step for this side's rows: its finished buildings' types,
            n_built, n_alive, n_dead, n_heroes, n_done = pk[:5]  # its heroes less the dead ones)
            o = 9 + n_built + n_alive + 3 * n_dead + n_heroes
            types = {fx.rawcode(c) for c in set(pk[o:o + n_done])}
            hero = n_heroes > n_dead
        elif own is not None:  # (the finished buildings' types and a hero from the rows)
            c = self._cols
            fl = own[:, c[7]]
            types = {fx.rawcode(c) for c in set(own[(fl & fx.STRUCTURE > 0) & (fl & fx.CONSTRUCTING == 0), c[1]].tolist())}
            hero = bool((fl & 1).any())
        else:
            mine = self._mine(obs)
            done = [u for u in mine if u.is_structure and not int(u.flags) & fx.CONSTRUCTING]
            types, hero = {u.type for u in done}, any(getattr(u, "is_hero", False) for u in mine)
        have = techtree.counts_as(types | {c for c in made if c[0] == "R"} | self.placed_research, self.race)
        heroes = len({c for c in (*made, *self.started) if techtree.is_hero(c) or fx.is_hero_code(c)}) + self.placed_heroes
        expansion = None if supply_first else self._expansion_reserve(obs, due, p, t, own, rows)  # (--macros: money kept for
        self.first_free = heroes == 0 and not hero  # (a free first hero)  # a due expansion; supply comes first)
        save = expansion
        self.held = save  # (an item after a reserved one: labelled only when affordable net of it, the mask's view; a
        for _, c in due:  # label the mask forbade dropped out of the loss: a reserve in 14-65% of steps; audit 9)
            item = self.next_step(c, have, types, heroes, t)
            if item is None:
                continue
            self.why_not = ""
            if done is None:  # (the workers: made by order() when it needs them)
                done = self._done(obs)
            cmds = self.order(item, obs, mine, done, p, t)
            if not cmds and self.why_not:
                self.blocked.setdefault(item, Counter())[self.why_not] += 1
                self.lumber_short = self.lumber_short or self.why_not == "lumber"
                if self.why_not in ("gold", "lumber") and save is None:  # (the first one short of money)
                    k = self._class(item)
                    save = self.held = (k, int(self.costs[k][0]), int(self.costs[k][1]))
            if cmds:  # (`item`, or a worker to build it; the order last)
                got = self._name(cmds[-1])
                self.tried[got], self.last = t, got
                self.log.setdefault(got, [0, 0])[0] += 1
                self.reserve = save
                return cmds
        self.reserve = save
        return self.workers(obs, p, t)

    def worker_goal(self, obs) -> tuple[int, int]:
        """--z-workers: (the side's workers, alive and in training; how many its target has): its race's start (5, an
        undead's 3) plus the strategy's trained ones ("n": a whole game's, as the pools record them), at most
        features.worker_cap for the mines it works (a hall, a haunted or an entangled mine)."""
        w = WORKER_TYPES.get(self.race)
        own = self._own_rows(obs)
        if w is None or own is None:
            return 0, 0
        c = self._cols
        wc = int.from_bytes(w.encode(), "big")
        mines = _MINE_CODES.get(self.race)  # (features.isin's sorted codes: np.isin's general path took ~60-100 us)
        if mines is None:
            mines = _MINE_CODES[self.race] = fx.codes(int.from_bytes(m.encode(), "big") for m in fx.ECON_WORKERS[self.race][1])
        types = own[:, c[1]]
        have = int((types == wc).sum()) + sum(1 for made in self.busy.values() if w in made)
        start = 3 if self.race == "undead" else 5
        goal = min(start + int((self.st.get("n") or {}).get(w, 0)),
                   fx.worker_cap(self.race, int(fx.isin(types, mines).sum())))
        return have, goal

    def workers(self, obs, p, t: int) -> list:
        """--z-workers: with nothing else to order, the race's worker at an idle hall while the side has fewer than its
        target's (worker_goal), with the money a due item short of it leaves (self.held: _affords); one a hall's
        training time apart (5 game seconds: a worker's on echofast; taught, the label is not carried out)."""
        w = WORKER_TYPES.get(self.race)
        now = obs.game_time
        if not self.z_workers or w is None or now - self.worker_at < 5.0:
            return []
        have, goal = self.worker_goal(obs)
        if have >= goal:
            return []
        makers = {int.from_bytes(m.encode(), "big") for m in self.tree.makers.get(w, ())}
        hall = next((u for u in self._done(obs) if u.type_id in makers and u.id not in self.busy), None)
        code = int.from_bytes(w.encode(), "big")
        k = self.cls.get((code, fx.IMMEDIATE))
        if hall is None or k is None or not self._affords(k, p):
            return []
        self.worker_at, self.last = now, w
        self.ctx = [w, p.gold, p.lumber, p.food_used, p.food_cap, hall.type, ""]
        self.log.setdefault(w, [0, 0])[0] += 1
        return [_ImmediateOrder(hall.id, code)]

    def _expansion_reserve(self, obs, due: list, p, t: int, own=None, rows=None):
        """--macros: a due expansion (the race's hall or a haunted mine among the due items) with the natural free:
        its cost kept from the agent's other orders (the expand order takes its hall's mask), else None. None while a
        worker is on its way to build it (`own`: the side's rows, native columns; the game took the cost at the
        order, and keeping it again had masked every paid order during the walk; audit 8)."""
        site = macros.site
        hall = {"human": "htow", "orc": "ogre", "undead": "ugol", "nightelf": "etol"}.get(self.race)
        if not fx.MACROS or hall is None or self.costs is None or not any(c in (hall, "unpl", "etol") for _, c in due):
            return None
        if own is not None and not {int.from_bytes(c.encode(), "big") for c in (hall, "unpl", "etol")}.isdisjoint(
                own[:, self._cols[6]].tolist()):  # (a worker of its on its way to build one)
            return None
        q = obs.players.get(self.side)
        if q is None:
            return None
        if t - getattr(self, "_site_t", -fx.NATURAL_EVERY) >= fx.NATURAL_EVERY or t < getattr(self, "_site_t", 0):
            # (every few steps; on the step's rows when the caller has them: macros.site's answer is then shared)
            self._site, self._site_t = site(unit_rows(obs, t) if rows is None else rows, (q.start_x, q.start_y)), t
        if self._site is None:
            return None
        k = self.cls.get((int.from_bytes(hall.encode(), "big"), fx.UNIT if hall == "ugol" else fx.POINT))
        if k is None:
            return None
        g, l = int(self.costs[k][0]), int(self.costs[k][1])
        return (k, g, l) if p.gold < g or p.lumber < l else None

    def resume(self, obs, t: int):
        """A human's or orc's building left unfinished (its worker taken away: no hit points gained for 20
        steps; the game keeps the frame, so the item stays under way): the nearest free worker resumes it."""
        TargetOrder, REPAIR = _TargetOrder, _REPAIR
        if self.race != "human":  # (an orc frame takes no repair, not even from its builder: tested 2026-10-24; its
            # resume had been taught 140 times a game as orc, an order the game refuses; audit 6)
            return None
        if self.teach and fx.REPAIR_MASK:  # (--econ-masks 16: the agent sends no repair to a frame, View.chores'
            return None  # repair_ids hold finished buildings only, and the order is masked while none is damaged: the
            # label taught an order that is never sent, 10,947 in 1,676 of fgself-201's human games; bug finder 2026-11-10)
        own = self._own_rows(obs)  # (each frame's id -> its hit points and place; from the rows)
        c = getattr(self, "_cols", _UA_COLS)
        if own is not None and c is _ROW_COLS and featnative.lib() is not None:  # (featnative.side's rows of its units
            r = self._step_rows[0]                                              # under construction: View.step's)
            pk = featnative.side(r, self.side)
            at = 9 + pk[0] + pk[1] + 3 * pk[2] + pk[3] + pk[4] + pk[6] + pk[7]
            frames = ({i: (hp, x, y) for i, x, y, hp in r[pk[at:at + pk[8]]][:, [c[0], c[3], c[4], c[5]]].tolist()}
                      if pk[8] else {})
        else:
            frames = ({i: (hp, x, y) for i, x, y, hp in own[(own[:, c[7]] & fx.CONSTRUCTING) > 0][:, [c[0], c[3], c[4], c[5]]].tolist()}
                      if own is not None else {u.id: (u.hp, u.x, u.y) for u in self._mine(obs) if int(u.flags) & fx.CONSTRUCTING})
        self.frames = {i: (hp, t if hp > self.frames.get(i, (-1, t))[0] else self.frames[i][1])
                       for i, (hp, _, _) in frames.items()}
        tries = self.__dict__.setdefault("resumes", {})  # (each frame at most RESUME_TRIES: a frame the game had removed
        stalled = [i for i, (_, since) in self.frames.items()  # stayed in the table, 202 lessons a game for it; audit 9)
                   if t - since >= 20 and tries.get(i, 0) < RESUME_TRIES]
        if not stalled:
            return None
        away = _AWAY
        workers = [u for u in self._mine(obs) if u.is_worker and not u.is_structure
                   and not fx.building(int(u.flags), u.order) and u.order != REPAIR and not int(u.flags) & away]
        if not workers:
            return None
        f, (hp, x, y) = stalled[0], frames[stalled[0]]
        w = min(workers, key=lambda u: (u.x - x) ** 2 + (u.y - y) ** 2)
        self.frames[f] = (hp, t)  # (another try in 20 steps if it still gains nothing)
        tries[f] = tries.get(f, 0) + 1
        return TargetOrder(w.id, REPAIR, f)

    def next_step(self, c: str, have: set, types: set, heroes: int, t: int, depth: int = 0) -> str | None:
        """The item to start toward `c` now: `c` when the player has what it needs (`have`: techtree.counts_as;
        `types`: its finished buildings, one of which must make `c`), else a missing need's own next step;
        None while every missing need is under way or was tried in the last 20 steps, or none can be made."""
        if c in self.started or t - self.tried.get(c, -99) < 20 or self.refused[c] >= 3:
            return None  # (under way, just tried, or refused three times: tech or a spot the game won't take)
        if c in AT_MINES and types & {h for tiers in techtree.TIERS.values() for h in tiers}:
            return None  # an expansion: the agent's (its gold mine is guarded by creeps)
        if c in self.shop_items:  # (--z-shop: an item needs the race's shop, finished, and what the shop asks for it)
            from .shopitems import ITEM_NEEDS, RACE_SHOPS
            need = techtree.resolve(ITEM_NEEDS[c], self.race) if c in ITEM_NEEDS else None
            miss = [m for m in (RACE_SHOPS[self.race], need) if m is not None and m not in have]
        else:
            miss = techtree.missing(c, self.race, have, heroes if techtree.is_hero(c) else 0, self.tree)
        makers = self.tree.makers.get(c)
        if makers and not types & set(makers) and (int.from_bytes(c.encode(), "big"), fx.POINT) not in self.cls:
            miss.append(makers[0])  # (nothing that makes it: the first type that does)
        if not miss:
            return c
        if depth < 4:
            for m in miss:
                if (n := self.next_step(m, have, types, heroes, t, depth + 1)) is not None:
                    return n
        return None

    def order(self, c: str, obs, mine: list | None, done: list, p, t: int = 0) -> list | None:
        """The commands that start `c` (a Build or an ImmediateOrder), if the side can pay for it now; a
        building without a free worker (all in a mine: a night elf's five wisps in theirs): a worker first.
        `mine`: the side's units (_mine; None: made here when needed), `done`: its finished buildings.
        A next tier at a hall training workers: carried out, the workers' queue cancelled first (the game
        takes no upgrade behind them, and a hall trains them back to back); taught, the upgrade alone (the
        hall's decision to learn)."""
        Build, Buy, ImmediateOrder = _Build, _Buy, _ImmediateOrder
        code = int.from_bytes(c.encode(), "big")
        if c in self.shop_items:
            return self._buy(c, code, obs, done, p)
        if (k := self.cls.get((code, fx.UNIT))) is not None:  # (--neutral: a tavern hero, a mercenary: bought by the
            MERCENARIES = _MERCENARIES  # worker nearest its building, the tavern or a camp)
            if c in MERCENARIES and fx.NEUTRAL == 2:  # (--neutral 2: none to buy)
                self.why_not = "off"
                return None
            from .neutral import LAB, LAB_UNITS  # (--full-vocab: the goblin laboratory's units at it)
            kind = "nmer" if c in MERCENARIES else LAB if c in LAB_UNITS else "ntav"
            rows = getattr(self, "_step_rows", None)
            if rows is not None and rows[1] is obs:  # (its rows of that type, alive: as obs.units' in the same order)
                r = rows[0]
                shops = [_unit(u) for u in r[(r[:, fx.C_TYPE] == int.from_bytes(kind.encode(), "big"))
                                             & (r[:, fx.C_FLAGS] & fx.DEAD == 0)].tolist()]
            else:
                shops = [u for u in obs.units if u.type == kind and u.alive]
            mine = self._mine(obs) if mine is None else mine
            workers = [u for u in mine if u.is_worker and not u.is_structure and not fx.building(int(u.flags), u.order)
                       and u.order != _REPAIR]  # (repairing: a human builder at its frame, play.constructing)
            if not shops or not workers:
                self.why_not = "no shop" if not shops else "no worker"
                return None
            if not self._affords(k, p):
                return None
            hall = next((u for u in done if u.type_id in HALLS), workers[0])
            shop = min(shops, key=lambda u: (u.x - hall.x) ** 2 + (u.y - hall.y) ** 2)
            w = min(workers, key=lambda u: (u.x - shop.x) ** 2 + (u.y - shop.y) ** 2)
            return [Buy(w.id, shop.id, code)]
        if (k := self.cls.get((code, fx.POINT))) is not None:  # a building: the worker nearest the hall
            hall = next((u for u in done if u.type_id in HALLS), None)
            away = _AWAY  # (in a mine, or loaded: refused)
            mine = self._mine(obs) if mine is None else mine
            workers = [u for u in mine if u.is_worker and not u.is_structure and not fx.building(int(u.flags), u.order)
                       and u.order != _REPAIR and not int(u.flags) & away]  # (a human builder at its frame repairs it:
            # its label had pulled builders off their frames, the agent commits them now, play.constructing)
            if not workers:
                self.why_not = "no worker"
                w = WORKER_TYPES.get(self.race)
                return self.order(w, obs, mine, done, p, t) if w and t - self.tried.get(w, -99) >= 20 else None
            if not self._affords(k, p):
                return None
            at = hall or workers[0]
            w = min(workers, key=lambda u: (u.x - at.x) ** 2 + (u.y - at.y) ** 2)
            a, r = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(450, 800)
            return [Build(w.id, code, at.x + r * math.cos(a), at.y + r * math.sin(a))]
        if (k := self.cls.get((code, fx.IMMEDIATE))) is not None:  # trained, researched or upgraded to
            makers = set(self.tree.makers.get(c, ()))
            ids = {int.from_bytes(m.encode(), "big") for m in makers}  # (by type id: Unit.type made a string a unit)
            at = [u for u in done if u.type_id in ids]  # an idle one, else queued (a barracks training units);
            queue = self.teach or (not techtree.is_hero(c) and c not in self.upgraded)  # (the game takes
            b = next((u for u in at if u.id not in self.busy), at[0] if at and queue else None)  # neither behind)
            cancel = []
            if b is None and c in self.upgraded:  # (a hall training workers: their queue cancelled first)
                b = next((u for u in at if set(self.busy[u.id]) <= set(WORKER_TYPES.values())), None)
                cancel = [ImmediateOrder(b.id, CANCEL)] * 6 if b is not None else []
            if b is not None:  # (a refusal's context: item, gold, lumber, food, cap, maker, busy with)
                self.ctx = [c, p.gold, p.lumber, p.food_used, p.food_cap, b.type, ",".join(self.busy.get(b.id, ()))]
            if b is not None and self._affords(k, p):
                return cancel + [ImmediateOrder(b.id, code)]
            self.why_not = self.why_not or ("busy" if at else "no maker")
        return None

    def _buy(self, c: str, code: int, obs, done: list, p) -> list | None:
        """--z-shop: item `c` bought at the side's finished race shop by its living hero nearest one, if that hero is
        within ITEM_NEAR of it (a purchase never calls a hero home from the field) and has a free slot (the step's rows
        tell: a full one's sale lands on the ground), and the side can pay -> [Buy], else None (why_not)."""
        from .shopitems import RACE_SHOPS, full
        k = self.cls.get((code, fx.UNIT))
        shop = int.from_bytes(RACE_SHOPS[self.race].encode(), "big")
        shops = [u for u in done if u.type_id == shop]
        if k is None or not shops:
            self.why_not = "no shop" if k is not None else "off"
            return None
        rows = getattr(self, "_step_rows", None)
        if rows is not None and rows[1] is obs:  # (features' columns: the heroes' items too)
            own = fx.own_alive(rows[0], self.side)
            heroes = [(int(h[fx.C_ID]), float(h[fx.C_X]), float(h[fx.C_Y])) for h in own[own[:, fx.C_FLAGS] & fx.HERO > 0]
                      if not full(h)]
        else:
            heroes = [(u.id, u.x, u.y) for u in obs.units if u.owner == self.side and u.alive and getattr(u, "is_hero", False)]
        near = min((((hx - s.x) ** 2 + (hy - s.y) ** 2, h, s.id) for h, hx, hy in heroes for s in shops), default=None)
        if near is None or near[0] > ITEM_NEAR ** 2:
            self.why_not = "no hero near"
            return None
        if not self._affords(k, p):
            return None
        self.ctx = [c, p.gold, p.lumber, p.food_used, p.food_cap, RACE_SHOPS[self.race], ""]
        return [_Buy(near[1], near[2], code)]

    def _order_id(self, k: int) -> int:
        if not hasattr(self, "_oids"):
            self._oids = {c: o for (o, _), c in self.cls.items()}
        return self._oids.get(k, 0)

    def _class(self, c: str) -> int:
        code = int.from_bytes(c.encode(), "big")
        return (self.cls.get((code, fx.POINT)) or self.cls.get((code, fx.IMMEDIATE))
                or self.cls.get((code, fx.UNIT)) or 0)  # (--neutral: a tavern hero, a mercenary: bought)

    @staticmethod
    def _name(cmd) -> str:
        o = cmd.building if hasattr(cmd, "building") else cmd.item if hasattr(cmd, "item") else cmd.order  # (a Buy: its ware)
        return fx.rawcode(o) if o >= fx.TYPE_CODE else str(o)

    def _affords(self, k: int, p) -> bool:
        if self.costs is None:
            return True
        rows = self.__dict__.get("_cost_rows")  # (the costs' rows as Python's numbers, once a game)
        if rows is None:
            rows = self._cost_rows = self.costs.tolist()
        g, l, f = rows[k]
        if getattr(self, "first_free", False) and fx.is_hero_code(fx.rawcode(self._order_id(k))):
            g = l = 0  # (the first hero: its food only)
        held = getattr(self, "held", None)  # (another item's money kept: the agent's mask leaves this one the rest)
        if held is not None and held[0] != k and g + l > 0:
            g, l = g + held[1], l + held[2]
        self.why_not = "gold" if p.gold < g else "lumber" if p.lumber < l else "food" if f and p.food_used + f > min(p.food_cap, fx.FOOD_MAX) else ""
        return not self.why_not


def label_rows(t: int, cmds: list) -> np.ndarray:
    """Commands as label rows (step, unit, order, kind 0 immediate / 1 point / 2 target, x, y, target): a buy on its
    building, a build or point order at its point, a target order on its unit."""
    from ..protocol import Buy
    return np.asarray([(t, x.unit, x.item, 2, 0, 0, x.shop) if isinstance(x, Buy) else
                       (t, x.unit, getattr(x, "building", getattr(x, "order", 0)),
                        1 if hasattr(x, "x") else 2 if hasattr(x, "target") else 0,
                        int(getattr(x, "x", 0)), int(getattr(x, "y", 0)), getattr(x, "target", 0))
                       for x in cmds], np.int64).reshape(-1, 7)


def target(cfg: dict, view, st: dict, pool: dict, race: str, vocab: dict, modes: dict | None = None) -> dict:
    """A side's target strategy `st` in its view: the input (strategy.vector; with --z-modes, its modes'
    after it: modes.vector) and, with --z-enforce, the orders it allows for the strategies' horizon
    (strategy.allowed) -> `st`."""
    st = zmodes.adapt(st, modes, race)  # (--z-comp: the target agrees with its composition kinds)
    z = strat.vector(st, pool["items"][race])
    shop_w = 2 * cfg.get("z_shop", 0)  # (--z-shop: the items bought, at the block's very end)
    view.z = np.concatenate([z, zmodes.vector(modes)]) if fx.ZDIM - shop_w > strat.ZDIM else z
    if cfg.get("z_mix"):  # (--z-mix: the target army's mix after them)
        view.z = np.concatenate([view.z, strat.mix(st, pool["items"][race])])
    if fx.ZDIM - shop_w == len(view.z) + zmodes.CDIM:  # (--z-comp: the composition kinds' block at the end; zeros: none)
        view.z = np.concatenate([view.z, zmodes.comp_vector(modes)])
    if shop_w:
        view.z = np.concatenate([view.z, strat.shop_vector(st, pool["shop_items"][race])])
    u = zmodes.forbidden(modes, race) if cfg.get("z_forbid_mask") else None
    if u is not None:  # (--z-forbid-mask: its train order masked while as many as allowed live, features.View)
        k = {tuple(o): i for i, o in enumerate(vocab["orders"], start=1)}.get((int.from_bytes(u.encode(), "big"),
                                                                             fx.IMMEDIATE))
        view.forbid = (k, int.from_bytes(u.encode(), "big"), int(zmodes.HORIZON / cfg["step_seconds"]),
                       zmodes.ALLOW.get(u, 0)) if k is not None else None
    army = {c: v for c, v in (st.get("n") or {}).items() if strat.is_army(c) and v > 0}
    view.mix_target = {c: v / sum(army.values()) for c, v in army.items()} if army else {}  # (--macros: mix)
    if cfg.get("z_enforce"):
        view.zmask = strat.allowed(st, pool["items"][race], vocab["orders"])
        view.zmask_until = int(strat.horizon(st) / cfg["step_seconds"])  # (`st` scaled: --z-time-scale)
    return st


def probe_side_target(cfg: dict, opp: dict, bots: dict, races: list[str], side: int, vocab: dict):
    """A probe burst's plan game (probe.py: opp["probe_target"], the cell's plan): (the run's strategies, the plan side's
    modes: none, its target, set in its view by target()); None in the probe's control games and every other game. No
    modes: the cell's plan is one fixed target, the same in all its games (a training or current+z target draws them)."""
    st = opp.get("probe_target")
    if not st or side not in bots:
        return None
    pool = strategy_pool(cfg)
    if pool is None:  # (evalworker.main refuses a probe without one: the target's inputs are the pool's item slots)
        raise ValueError("a probe's plan game needs the run's strategies (z_pool)")
    return pool, {}, target(cfg, bots[side].view, st, pool, races[side], vocab, None)


def play_one(g, obs, cfg: dict, vocab: dict, races: list[str], side: int, opp: dict, infer: Inference,
             out_q, wid: int, record: bool = False, train: bool = True, grpo: dict | None = None) -> dict:
    """One game from its first observation; `record`: also a trace for the video's panel
    (fullgame.overlay), in the returned episode row's "trace". `grpo` (--grpo-share, a seeded game between
    agents): {"source": t} records the game's commands up to step t and the memory then (grpo["record"]);
    {"replay": record} replays them to t without asking the policy (the game is deterministic: the same
    state) and plays on from there, its trained sides' steps held (grpo["trajs"], their returns from t in
    grpo["ret"]) for the group's advantage (game_loop)."""
    from .play import BCAgent

    from ..protocol import Buy, SetResources, ShadowAI, StartAI, TakeResources
    replay = grpo.get("replay") if grpo else None
    source = grpo.get("source", 0) if grpo else 0
    rec = {"cmds": [], "spans": [], "res": [], "prints": [], "t": source} if source else None
    same = None  # (a branch: whether its replay reached its source's state)
    race_ix = [fx.RACES.index(r) if r in fx.RACES else 0 for r in races]
    bots: dict[int, BCAgent] = {}
    keys: dict[int, str] = {}
    trajs: dict[int, Trajectory] = {}
    late = 1 - side if opp.get("start") is not None else None  # the built-in AI's side, idle until opp["start"]
    # the side losing opp["tax"] of what it gathers: the AI's (the curriculum), or an agent's (the balance)
    taxed = opp.get("tax_side", 1 - side) if opp.get("tax") else None
    gathered = None
    prod = Production()  # what both sides make (the episode row: the dashboard's Production tab)
    prod.step(obs)
    heur = None  # (--heuristic-share, heuristic_match.py: the opponent's side played by the hand-written player)
    if opp.get("kind") == "heuristic":
        from .heuristic import HeuristicAgent, PLANS
        cls = opp.get("cls") or HeuristicAgent  # (heuristic_match.py --variant: another version's, side by side)
        heur = cls(1 - side, races[1 - side], plan=opp.get("plan") or None,
                   **({"strategy": opp["strategy"]} if opp.get("strategy") else {}),
                              map_name=cfg["map"], step_seconds=cfg["step_seconds"], log=bool(opp.get("log")))
        heur.begin(obs)
    for s in (0, 1):
        if g.setup.slots[s].kind != "agent" or s == late or (heur is not None and s == heur.side):
            continue
        bot = BCAgent(None, vocab, s, None, costs=cfg.get("costs_array"),  # (a research at its next level's cost: the
                      steps=research_steps(vocab, cfg["map"]) if cfg.get("costs_array") is not None else None)  # map's)
        bot.enc.mine_full = 12500.0 * mine_scale(cfg["map"])
        bot.unit_values = cfg.get("values")  # (its hero deaths' armies around them: their cost, the episode row's)
        bot.begin(obs, race_ix)
        bots[s] = bot
        keys[s] = policy_key(cfg, opp, s, side)
        if s == side and opp.get("eval_key"):  # (an evaluation game of a listed checkpoint: --eval-checkpoints)
            keys[s] = "current" if opp["eval_key"] in ("current+z", "current+zg", "current+human") else opp["eval_key"]
            bot.view.active_f = fx.F  # (all features: a checkpoint's weights past its own are zeros)
        if keys[s] == "current" and train and opp["kind"] != "lexploit":  # (an evaluation game: no steps to train on;
            # a league exploiter's: only it trains)
            trajs[s] = Trajectory(cfg, out_q, {"worker": wid, "opponent": opp["name"]}, hold=replay is not None)
        elif opp["kind"] == "exploiter" and s != side:  # (its steps train the exploiter: League, --exploiter-share)
            trajs[s] = Trajectory(cfg, out_q, {"worker": wid, "opponent": "main", "learner": "exploiter",
                                               **({"version": xv} if (xv := exploiter_version(keys[s])) is not None else {})})
        elif opp["kind"] == "lexploit" and s == side and train:  # (--league-exploiters: its steps train it alone)
            trajs[s] = Trajectory(cfg, out_q, {"worker": wid, "opponent": opp["name"], "learner": "league-exploiter",
                                               "lx": opp["lx"],
                                               **({"version": xv} if (xv := exploiter_version(keys[s])) is not None else {})})
    # a policy spec (policyspec.py: a burst's evaluation policy, head-to-head opponent or current policy given as a .json):
    # each of its sides plays its network for the side's race (its base, or its router's), its hero rule and its fixed
    # bias (below, with --explore-bias's). The hero rule (a spec's hero_picks; --hero-picks on every agent side of a
    # training game, the learner's, its past snapshots' and exploiters'; the built-in AI's and the hand-written player's
    # sides have no view): before the side's first hero only the table's (View.hero_pick, that side's own view)
    specs = policyspec.side_specs(cfg, keys, train) if bots else {}
    for s, sp in specs.items():
        keys[s] = policyspec.network(sp, races[s])
    hero_pick: dict[int, str] = {}
    for s in bots:
        table = policyspec.side_rule(cfg, specs, keys, s, train)
        code = policyspec.pick(table, races[s], races[1 - s]) if table else None
        mask = policyspec.hero_mask(vocab, code) if code else None
        if mask is not None:
            bots[s].view.hero_pick = mask
            hero_pick[s] = code
    # the build rule (a spec's build_first): until the side starts the race's gate building, its other production
    # buildings' build orders masked (View.build_first, that side's own view; policyspec.build_mask)
    build_first: dict[int, str] = {}
    for s, sp in specs.items():
        code = policyspec.side_build(sp, races[s]) if s in bots else None
        mask = policyspec.build_mask(vocab, races[s], code) if code else None
        if mask is not None:
            bots[s].view.build_first = (int.from_bytes(code.encode("latin-1"), "big"), mask)
            build_first[s] = code
    # the hold probe (a spec's hold_spending, policyspec.py): before that game time the side's paid orders masked
    # (View.hold_until, that side's own view)
    for s, sp in specs.items():
        sec = policyspec.side_hold(sp, races[s]) if s in bots else None
        if sec:
            bots[s].view.hold_until = int(round(sec / cfg["step_seconds"]))
    # the late second mine (a spec's late_expand; --late-expand on every agent side of a training game and the run's
    # current policy's in evaluation, policyspec.side_late): once the side's main runs under its share of a full mine,
    # the harness takes its natural (lateexpand.py: View.late_expand, read by that side's agent alone). Not in GRPO's
    # games (a branch replays its source's commands without the agents: the rule's state would not follow)
    late_rules: dict[int, lateexpand.LateExpand] = {}
    for s in bots if grpo is None else ():
        got = (policyspec.side_late(cfg, specs, keys, s, train) or {}).get(races[s])
        if got:
            late_rules[s] = bots[s].view.late_expand = lateexpand.LateExpand(
                s, races[s], got["below"], float(getattr(bots[s].enc, "mine_full", 12500.0)))
    # strategy conditioning (--z-pool): --z-share of the learner's trained sides play toward a strategy drawn for
    # their race (and their opponent's, when the pool has some): the global vector's strategy block, and a
    # reward for the items made by now, theirs against the strategy's (strategy.mismatch); none in evaluation
    zs: dict[int, dict] = {}
    zm: dict[int, dict] = {}  # (--z-modes: each side's modes, modes.draw; --z-comp: its composition kinds too)
    # --scenarios: a share of the training games start in a situation the harness sets up (scenarios.py)
    # (--drills or a probe's drill cell, drills.py: a fortress state at the drill's stage, set up below as a late start)
    drill = opp.get("drill") if replay is None and grpo is None else None
    scenario = ("drill" if drill is not None else
                "late" if opp.get("late_only") and train and replay is None else  # (--real-agents' games)
                random.choice(cfg["scenarios"]) if train and replay is None and cfg.get("scenarios")
                and "(real)" not in str(opp.get("name")) and random.random() < cfg.get("scenario_share", 0.0) else None)
    # (not the untaxed real-game launches: they are the training's yardstick; audit 6)
    def draw_modes(race: str) -> dict:  # (--econ-masks: a workers mode asks no more than the cap lets one base have; it
        # had asked 15-30 at 480 s against caps of 8-20: undead kept it 0 of 305 times; audit 15)
        m = zmodes.draw(random, cfg.get("z_modes", 0.0), cfg.get("z_comp", 0.0)) if cfg.get("z_modes") or cfg.get("z_comp") else {}
        if scenario == "base2":  # (its second hall stands from the start: "expand" given, "no_expand" out of reach)
            m.pop("expand", None)
            m.pop("no_expand", None)
        if scenario == "dry":  # (its main runs dry in minutes: a target that forbids expanding asks it to lose its income)
            m.pop("no_expand", None)
        if "workers" in m and fx.ECON_MASK:
            m["workers"] = float(min(m["workers"], fx.worker_cap(race, 1)))
        return m
    pool = strategy_pool(cfg) if train else None
    # (target_sides, side_strategy: the learner's trained sides --z-share of their games, a filmed game's learner
    # always: its video shows how it plays a target; --exploiter-z life: the opponent's side with a life map, the main
    # exploiter's or an exploiter snapshot's, always, trained or not. The learner's untrained sides (a league exploiter's
    # opponent): none)
    for s, st in target_sides(cfg, pool, keys, trajs, side, races, opp, record, random) if replay is None else ():
        zm[s] = draw_modes(races[s])
        zs[s] = target(cfg, bots[s].view, strat.scaled(st, cfg.get("z_time_scale", 1.0)), pool, races[s], vocab, zm[s])
    if opp.get("eval_key") in ("current+z", "current+zg"):  # (--eval-z: the current policy's evaluation games with a target, AlphaStar's
        pool = strategy_pool(cfg)              # z at test time: drawn as in training, winners of the matchup first)
        st = strat.sample(pool, races[side], races[1 - side], random, True, cfg.get("z_src", "")) if pool else None
        if st is not None:
            zm[side] = draw_modes(races[side])
            zs[side] = target(cfg, bots[side].view, strat.scaled(st, cfg.get("z_time_scale", 1.0)), pool, races[side],
                              vocab, zm[side])
    for s, st in (opp.get("targets") or {}).items():  # (a game rendered on request: each policy side's target, chosen
        if int(s) in bots and st:                      # by render_request.py)
            s, pool = int(s), strategy_pool(cfg)
            zm[s] = draw_modes(races[s])
            zs[s] = target(cfg, bots[s].view, strat.scaled(st, cfg.get("z_time_scale", 1.0)), pool, races[s], vocab, zm[s])
    got = probe_side_target(cfg, opp, bots, races, side, vocab)  # (a probe burst's plan game: probe.py)
    if got is not None:
        pool, zm[side], zs[side] = got
    if replay is not None:  # (the source's targets)
        zs = {s: target(cfg, bots[s].view, st, pool, races[s], vocab, replay.get("zm", {}).get(s))
              for s, st in replay["zs"].items()}
        zm = dict(replay.get("zm", {}))
    if rec is not None:
        rec["zs"], rec["zm"] = dict(zs), dict(zm)
    if opp.get("kind") == "past" and cfg.get("win_balance") and train and random.random() < (cfg.get("pfsp_data") or UNTAXED_PAST):
        opp.pop("tax", None)  # (a share of the games against past snapshots untaxed: PFSP's measure of them)
        opp.pop("tax_side", None)
        opp.pop("win_balance", None)
        taxed = None
    def even_out() -> None:
        nonlocal taxed
        if cfg.get("win_balance") and train and opp.get("kind") in ("self", "past") and replay is None and drill is None:
            # --win-balance: the features of who is expected to win (balance.py), and from the league's model the tax
            # that evens the game out (the favoured side's income); the races' balance until it is fitted
            from .balance import features as balance_features, tax as balance_tax_for
            x = balance_features(races[side], races[1 - side], zs.get(side), zs.get(1 - side), opp["kind"] == "past")
            opp["tb_x"] = [round(float(v), 3) for v in x]
            t = balance_tax_for(opp.get("win_balance"), x, random)
            if t is not None:
                opp.pop("tax", None)
                opp.pop("tax_side", None)
                if abs(t) > 1e-3:
                    opp["tax"], opp["tax_side"] = round(abs(t), 3), (side if t > 0 else 1 - side)
                taxed = opp.get("tax_side") if opp.get("tax") else None
    even_out()
    # --z-modes: each side's modes measured each step (modes.Tracker: their violations, the strategy potential's)
    trackers = {s: zmodes.Tracker(m, s, (obs.players[1 - s].start_x, obs.players[1 - s].start_y), unit_food(),
                                  WORKER_IDS, (obs.players[s].start_x, obs.players[s].start_y), races[s],
                                  float(cfg.get("z_mode_time", 1.0) or 1.0))
                for s, m in zm.items() if m and obs.players.get(1 - s) is not None and obs.players.get(s) is not None}
    viol = {s: 0.0 for s in trackers}
    rows_next = None  # (the step's unit rows, made for the trackers: the next step's)
    made = {s: {} for s in zs}  # each item's first game second, of the sides with a strategy
    made_ver: dict = {}  # (each side's production's key counts when its items were last timed)
    builders = {s: TargetBuilder(cfg, vocab, s, zs[s], random.Random()) for s in zs} if cfg.get("z_build") else {}
    scenario_cmds = (scenarios.commands(scenario, obs, side, races, random.Random())
                     if scenario and scenario not in ("late", "base2", "drill") else [])
    # the scenario "late" (late.py, --late-states): the game starts from a captured mid-game state of its map and races
    # whose start locations are the game's (none fits: a game from the start). Only games between agents: the built-in
    # AI's script starts its build order and hero picks anew at minute 0, and from a placed base it floated 7,500 gold by
    # 5 minutes (11,700 by 15) while training 15 units (2026-10-29, scripts/late_probe.py); not the hand-written
    # player's, nor GRPO's seeded games (their own starts). Without strategy targets (their timings count from minute
    # 0). Steps 0 and 1 set it up (late.commands, late.again): no side acts, no step recorded. With --late-z a person's
    # state keeps the strategy on: each trained side's target is what that person went on to make (late.plan_target, its
    # times counted from the state). The items it holds are not its plan's (no windfall); `made`, as what the sides make
    # below, counts from step 2's reset, so the first steps' potential is 0. Its modes are none (a game's from minute 0).
    # The first drawn targets' inputs go too (cleared below they had stayed in the views, seen and never paid), and the
    # balance is told the targets the game has.
    late_start = late_given = None
    drill_tally = None
    if scenario == "drill":  # (drills.py: a fortress state at the drill's stage, the drill race's side the attacker, set up
        # as a late start is: steps 0-2, no side acts before step 2, the potential and Production from there. No target
        # (z = 0), no modes, no tax: what pays is what the policy we judge does. Not against the built-in AI: its script
        # starts anew at minute 0)
        attacker = next((s for s in (0, 1) if races[s] == drill.get("race")), None)
        got = (drills.setup(cfg, drill, obs, unit_rows(obs, 0), races, attacker, next(iter(bots.values())).trees, random)
               if attacker is not None and len(bots) == 2 and late is None and heur is None and not opp.get("advise")
               and all(obs.players.get(s) is not None for s in (0, 1)) else None)
        if got is None:  # (no state fits, or its commands would not: a game from minute 0, its row without a stage)
            scenario, drill = None, None
        else:
            late_start, scenario_cmds = got
            drill_tally = drills.Tally(late_start, races)
            for d in (zs, zm, made, builders, trackers, viol):
                d.clear()
            for s, bot in bots.items():  # (the drawn targets' inputs too, as a late start's: seen and never paid)
                bot.view.z, bot.view.zmask, bot.view.forbid, bot.view.mix_target = None, None, None, {}
    if scenario == "late":
        if (cfg.get("late_states") and opp.get("kind") != "ai" and grpo is None and late is None and heur is None
                and not opp.get("advise") and all(obs.players.get(s) is not None for s in (0, 1))):
            late_start = late_game.states(cfg.get("late_states"), cfg.get("late_from", 0.0)).pick(
                cfg["map"], races, [(obs.players[s].start_x, obs.players[s].start_y) for s in (0, 1)], random)
        scenario_cmds = late_game.commands(late_start, unit_rows(obs, 0)) if late_start is not None else None
        if scenario_cmds is None:  # (no state fits, or its commands would not fit in a step)
            scenario, late_start, scenario_cmds = None, None, []
        else:
            for d in (zs, zm, made, builders, trackers, viol):
                d.clear()
            for s, bot in bots.items():  # (the first drawn targets' inputs too, --late-z or not: cleared only with it
                # until 2026-11-10, a late start's views had kept them, a target seen and never paid, and the balance's
                # tax counted them: 840 of fgself-201's first 1,524 late starts had drawn one; even_out below)
                bot.view.z, bot.view.zmask, bot.view.forbid, bot.view.mix_target = None, None, None, {}
            if cfg.get("late_z"):
                for s in trajs if pool is not None else ():
                    st = late_game.plan_target(late_start, s, pool["items"][races[s]],
                                               _MERCENARIES if fx.NEUTRAL == 2 else (), trainable_units(),
                                               won_only=cfg.get("late_z") == 2)
                    if keys[s] == "current" and st is not None:  # (not the exploiter's sides, as any target)
                        zs[s] = target(cfg, bots[s].view, strat.scaled(st, cfg.get("z_time_scale", 1.0)), pool, races[s],
                                       vocab, {})
                        made[s] = {}
                        if cfg.get("z_build"):
                            builders[s] = TargetBuilder(cfg, vocab, s, zs[s], random.Random())
            even_out()  # (the balance told the targets the game has)
    # the scenario "base2" (scenarios.py): the agents' sides (bots: not the built-in AI's, not the hand-written player's)
    # start with their naturals running. Its state, in late.py's form, goes the late start's way below: steps 0 to 2 set it
    # up, no side acts before step 2, so the shaping's potential and Production start from it (no gift in the first reward,
    # nothing placed counted as made), the workers get their jobs at step 2. Targets stay on: their expansion is done.
    elif scenario == "base2":
        got = scenarios.base2(obs, sorted(bots), races) if bots and grpo is None and not opp.get("advise") else None
        if got is None:
            scenario = None
        else:
            scenario_cmds, late_start = got
            for s in zs:
                made[s].update(scenarios.base2_made(zs[s]))
    # --late-capture: this share of the training games give their state at a game minute drawn in --late-minutes (late.py;
    # not a late start's: the research it set up gave no events; not a two-base start's: the pool stays games' own; not a
    # dry start's: its dried mains would carry into late starts unlabelled, the dry share no longer --scenarios')
    capture_at = (random.uniform(*cfg.get("late_minutes", late_game.MINUTES)[:2]) * 60.0
                  if cfg.get("late_capture", 0.0) > 0 and train and replay is None
                  and scenario not in ("late", "base2", "dry", "drill")  # (a drill's: its siege placed, not a game's own)
                  and opp.get("kind") != "lexploit"  # (the learner's games' states only)
                  and random.random() < cfg.get("late_capture", 0.0) else None)
    research_seen = {0: {}, 1: {}}  # (each side's research levels, from the game's events: the capture's)
    captured = None
    if cfg.get("privileged") and train:  # (--opsd-*: a teacher game acts on the privileged view; the others give it beside)
        for s in trajs:
            if keys[s] == "current":
                if random.random() < cfg.get("opsd_share", 0.0):
                    bots[s].view.privileged_act = True
                elif cfg.get("opsd_coef", 0.0) > 0:
                    bots[s].view.dual = True
    # --teach: a heuristic teacher's lessons (teacher.py: a tavern hero, a town portal, a potion) label the learner's steps
    teachers = ({s: Teacher(s, races[s], random.Random(), zs.get(s), target_hero=cfg.get("teach", 0) >= 2,
                            lumber=cfg.get("teach", 0) >= 3, burrows=cfg.get("teach", 0) >= 4 or bool(cfg.get("burrow_lesson", 0)),
                            main_low=cfg.get("expand_lesson", 0.0), mine_full=12500.0 * mine_scale(cfg["map"]),
                            saturation=bool(cfg.get("saturation_lesson", 0)), revive=bool(cfg.get("revive_lesson", 0)),
                            militia=bool(cfg.get("militia_lesson", 0)), army=bool(cfg.get("army_lesson", 0)),
                            upgrades=bool(cfg.get("upgrade_lesson", 0)), creep=int(cfg.get("creep_lesson", 0)),
                            pace=cfg.get("lesson_time_scale") or teacher_pace(cfg["map"]),
                            hunt=int(cfg.get("hunt_lesson", 0) == 1 or (cfg.get("hunt_lesson", 0) == 2
                                     and opp.get("kind") in ("self", "past", "exploiter"))),
                            spells=float(cfg.get("spell_lesson", 0.0) or 0.0),
                            attacks=float(cfg.get("attack_lesson", 0.0) or 0.0),
                            hero_weights=policyspec.teacher_weights(hero_weights(cfg.get("first_hero_weights", "")),
                                                                    hero_pick.get(s), races[s]),  # (the hero rule's)
                            hunt_press=hunt_press_from(cfg, late_start),
                            creep_cap=int(cfg.get("creep_lesson_cap", 0) or 0),
                            creep_until=creep_lesson_until(cfg, late_start),
                            expand_from=expand_lesson_from(cfg, late_start),
                            expand_share=float(cfg.get("expand_lesson_share", 1.0)),
                            expand_reserve=int(cfg.get("expand_lesson_reserve", 0) or 0),
                            expand_until=expand_lesson_until(cfg, late_start))
                 for s in trajs if keys[s] == "current"}
                if cfg.get("teach") and replay is None else {})
    # --expand-lesson-reserve is a rule of the agent's, not a lesson: the agent sides without lessons (an evaluation
    # game's, a past opponent's) keep the due hall's cost too (teacher.Teacher.saving: no labels). Kept in training games
    # alone it would be a help the policy has only there: it banks nothing by itself (scripts/expand_probe.py)
    savers = ({s: Teacher(s, races[s], random.Random(), zs.get(s), pace=cfg.get("lesson_time_scale") or teacher_pace(cfg["map"]),
                          expand_from=expand_lesson_from(cfg, late_start),
                          expand_share=float(cfg.get("expand_lesson_share", 1.0)),
                          expand_reserve=int(cfg.get("expand_lesson_reserve", 0) or 0),
                          expand_until=expand_lesson_until(cfg, late_start))
               for s in bots if s not in teachers}
              if cfg.get("expand_lesson_reserve") and cfg.get("expand_lesson_from") and replay is None else {})
    # --teach-heuristic: a target drawn from the hand-written player's games (strategy.from_demos names the strategy) is
    # taught by that strategy itself: a HeuristicAgent of it shadows the side, never carried out, and its macro orders
    # (builds, training, research, tiers) label the side's steps as the teacher's lessons do
    hteach = {}
    if cfg.get("teach_heuristic") and replay is None:
        from .heuristic import STRATEGIES, HeuristicAgent as _HA
        for s in trajs:
            if keys[s] == "current" and (zs.get(s) or {}).get("strategy") in STRATEGIES \
                    and STRATEGIES[zs[s]["strategy"]].race == races[s]:
                hteach[s] = _HA(s, races[s], log=False, map_name=cfg["map"], step_seconds=cfg["step_seconds"],
                                strategy=zs[s]["strategy"])
                hteach[s].begin(obs)
    zphi = {s: 0.0 for s in zs}  # their strategy potentials at the last recorded step
    zdecided: dict[int, float] = {}  # (--z-decided: each side's strategy potential when its win was decided)
    # the built-in AI advises the learner's sides (opp["advise"]): its orders label their steps
    advised = [s for s in trajs if keys[s] == "current"] if opp.get("advise") else []
    for s in advised:
        bots[s].repair_builds = True  # (a builder the advisor pulled away resumes with "repair")
    if fx.VTAX:  # (--value-tax: each agent side's value reads the game's taxes, as they stand now)
        for s, bot in bots.items():
            bot.view.tax = value_tax(opp, taxed, s, train)
    t, t0 = 0, time.time()
    gw0 = getattr(g, "game_wall_total", 0.0)  # (the game's own share of the wall time: the System tab)
    own_rows: dict[int, np.ndarray] = {}  # each trained side's own units at its last recorded step (--unit-credit)
    # --shared-noise: this share of the games sample every policy side's units with one noise vector a step
    # (model._gumbel_argmax: the same marginals, coordinated choices); the episode row says which
    shared_noise = random.random() < cfg.get("shared_noise", 0.0) if replay is None else replay["shared_noise"]
    if rec is not None:
        rec["shared_noise"] = shared_noise
    # --explore-bias P,SIGMA (explore.py): in P of the eligible games (training, the learner's side, no target) that side's
    # order logits lean all game by a bias per order group drawn now, b_g ~ N(0, SIGMA^2); never the opponent side. Its
    # class vectors: before the side's first hero (the altar heroes' trains left out) and after. The episode row's
    # explore_bias: the drawn vector (None: eligible, left unbiased)
    explore: dict[int, tuple] = {}
    explore_b = None
    explore_ok = xplore.eligible(cfg, opp, train, keys.get(side), side in trajs, side in zs, grpo is not None)
    if explore_ok and random.random() < cfg["explore_bias"][0]:
        explore_b = xplore.draw(cfg["explore_bias"][1], random)
        groups = xplore.class_groups(vocab)
        explore[side] = (xplore.class_bias(groups, explore_b, xplore.altar_hero_classes(vocab)),
                         xplore.class_bias(groups, explore_b))
    explore.update({s: pair for s, sp in specs.items()
                    if (pair := policyspec.bias_pair(vocab, sp["bias"], policyspec.side_classes(sp, races[s]))) is not None})
    # (a policy spec's fixed bias on its own sides, its group bias and its class bias for the side's race added:
    # decoded by an Inference(explore=True), the evaluation worker's)
    explore_heroes = xplore.hero_classes(vocab) if explore else None  # (a dead hero's revival: unbiased, step_bias)
    values, scale = worker_valued(cfg["values"], cfg.get("worker_value", 1.0)), cfg["shaping_scale"]  # (--worker-value)
    shaping = opp.get("shaping", cfg["shaping"])  # (the potential goes back to 0 with the weight it was paid with)
    # (--research-value: a late start's research levels, set up with no event, count as its placed units do)
    placed_research = ({s: dict(late_start["sides"][s].get("research") or {}) for s in (0, 1)}
                       if late_start is not None and cfg.get("research_value") else None)
    mat = with_research(shaped_extras(obs, values, material(obs, values, cfg.get("hero_level_value", 0.0),
                                                              cfg.get("worker_cap", 0), cfg.get("mana_value", 0.0)),
                                              cfg.get("hero_xp_value", 0.0), cfg.get("building_hp_value", 1.0),
                                              cfg.get("unit_hp_value", 1.0)), prod, cfg.get("research_value", 0.0), placed_research)
    pot = shaped(obs, mat, cfg.get("float_penalty", 0.0))
    phi = {s: (pot[s] - pot[1 - s]) / scale for s in trajs}  # at the last recorded state
    ret = {s: 0.0 for s in trajs}
    trace: list[dict] = []
    names = {int(k): v for k, v in (cfg.get("order_names") or {}).items()}
    while True:
        # the tax first: the step's commands run in order, and set after an agent's orders the
        # resources undid what they spent (a taxed agent trained for free); the taxed agent sees
        # what it has left
        cmds = []
        if taxed is not None and obs.players.get(taxed) is not None:
            # what is owed of all it has gathered so far (its starting gold and lumber too), less what was taken: a
            # share of each step's 10-20 rounded down had made small taxes none (0.054 took 0.005); taken, not set:
            # an absolute set had undone a sale the harness made before the step's commands (audit 5)
            p = obs.players[taxed]
            if gathered is None:
                gathered = (p.gold_gathered - p.gold, p.lumber_gathered - p.lumber, 0, 0)  # (base, taken)
            base_g, base_l, took_g, took_l = gathered
            og = int(round(opp["tax"] * (p.gold_gathered - base_g))) - took_g
            ol = int(round(opp["tax"] * (p.lumber_gathered - base_l))) - took_l
            og, ol = (min(og, p.gold) if og > 0 else og), (min(ol, p.lumber) if ol > 0 else ol)  # (what it has: the
            if og or ol:                                     # harness stops at 0, and the rest stays owed; audit 6)
                cmds.append(TakeResources(taxed, og, ol))
                p.gold, p.lumber = max(0, p.gold - og), max(0, p.lumber - ol)  # (the taxed agent sees what is left)
                gathered = (base_g, base_l, took_g + og, took_l + ol)
        if t == 0:
            cmds += [ShadowAI(s) for s in advised]
            cmds += scenario_cmds  # (--scenarios: the situation the game starts in)
        held = {s: obs.players.get(s) for s in advised}  # (the labels count what the player could pay for)
        held = {s: np.asarray([t, s, p.gold, p.lumber, p.food_used, p.food_cap, p.upkeep]) for s, p in held.items() if p}
        rows = rows_next if rows_next is not None else unit_rows(obs, t)  # once for both sides
        if late_start is not None and 1 <= t <= 2:  # (a late start's follow-up: the mines it made or uncovered, the
            cmds += late_game.again(late_start, rows)  # entangled ones; late.again)
        if late_start is not None and t == 2:  # (each agent side's placed harvesters back to their captured jobs, before
            # the agents' own orders: theirs for a worker come after and stand; late.jobs)
            late_given = {s: late_game.jobs(late_start, rows, s, races[s], bots[s].trees) for s in bots}
            late_at = len(cmds)
            cmds += [c for s in late_given for c, *_ in late_given[s]]
            if drill_tally is not None:  # (the setup done: the undead's towers and the siege placed, the row's counts)
                drill_tally.begin(rows)
        if cfg.get("unit_credit", 0.0) > 0 and t > 0:  # each own unit's reward of its own for the last step
            for s, tr in trajs.items():
                last = tr.steps[-1] if tr.steps else None
                if last is not None and last.get("ids") is not None and "local" not in last and s in own_rows:
                    last["local"] = unit_rewards(own_rows[s], rows, obs.events, values, scale)
        for s, b in builders.items():  # (--z-build: the agent's orders leave the target's next item's cost)
            if s in bots:
                bots[s].view.reserve = b.reserve
        for s, tc in (*teachers.items(), *savers.items()):  # (--expand-lesson-reserve: the early hall's cost kept while it
            if tc.expand_reserve and s in bots and s not in builders:  # is due; a game without a target has no builder)
                bots[s].view.reserve = tc.hall_reserve(bots[s].enc)
        sts = {s: bot.observe(obs, t, rows) for s, bot in bots.items()}
        if capture_at is not None or record:  # (the research so far: --late-capture's state, a video's upgrades)
            late_game.note_research(research_seen, obs.events, rows)
        if capture_at is not None:  # (--late-capture: the state at its minute)
            if obs.game_time >= capture_at:
                captured = late_game.capture(rows, obs.players, races, cfg["map"], research_seen, obs.game_time,
                                             {u: r for b in bots.values() for u, r in b.view.assign.items()}, mat)
                capture_at = None
        replaying = replay is not None and t < replay["t"]
        if replay is not None and t == replay["t"]:  # (the branch: the memory as it was, the strategy's potential)
            same = state_print(obs) == replay["print"]
            for s, h in replay["h"].items():
                bots[s].h = h
            for s in zs:
                zphi[s] = -cfg.get("z_reward", 0.0) * strat.mismatch(made[s], zs[s], strat.scored(pool, races[s], zs[s]), obs.game_time)
        if rec is not None and t == rec["t"]:
            rec["h"], rec["print"] = {s: bots[s].h for s in bots}, state_print(obs)
        live = [s for s in bots if sts[s] is not None]
        if late_start is not None and t < 2:  # (a late start's setup steps: no side acts)
            live = []
        for s in live:
            sts[s]["h"] = bots[s].h
            if shared_noise:
                sts[s]["shared_noise"] = True
            if opp.get("eval_key") == "current+zg" and s == side and s in zs:  # (--eval-guide)
                sts[s]["guide"] = cfg["eval_guide"]
            if s in explore:  # (--explore-bias: the altar heroes' bias once the side has a hero, View.free_hero; a
                view = bots[s].view  # dead hero's revival none)
                sts[s]["explore"] = xplore.step_bias(explore[s], getattr(view, "free_hero", False),
                                                     getattr(view, "dead_heroes", None) or (), explore_heroes)
        results = infer.request([(keys[s], sts[s]) for s in live]) if live and not replaying else []
        spans = {}
        for s, res in zip(live, results):
            if res is None:
                continue
            c = bots[s].commands(sts[s], res["order"], res["tgt"], res["bx"], res["by"])
            bots[s].h = res.get("h")
            spans[s] = (len(cmds), len(cmds) + len(c))
            cmds += c
            if s in trajs:
                trajs[s].add(sts[s], res)
                own_rows[s] = sts[s]["sel"][:min(sts[s]["n_own"], fx.MAX_OWN)]  # (its local reward: next step)
                phi[s] = (pot[s] - pot[1 - s]) / scale
        if record:
            chose = {s: Counter(fx.order_label(*bots[s].orders[int(c)], names) for c in r["order"] if c)
                     for s, r in zip(live, results) if r is not None}
            trace.append(trace_step(t, obs, mat, chose, upgrades=research_seen, making=prod.making_now(),
                                    value={s: r["value"] for s, r in zip(live, results) if r},
                                    entropy={s: r["entropy"] for s, r in zip(live, results) if r}))
        for s, tc in teachers.items():  # (--teach: never carried out, the side's step just recorded labelled; every
            # step: a lesson the mask allows only on the step the player can pay (a first hero, an altar, the army mix)
            # lost 40-90% of them every other step; audit 6)
            if tc.spells > 0:  # (--spell-lesson: the units' buffs from every step's events, immolation's state)
                tc.note_buffs(obs.events)
            if tc.creep_cap > 0:  # (--creep-lesson-cap: the creeps the side has killed this game)
                tc.creeps_killed = prod.creeps.get(s, 0) if isinstance(prod.creeps, dict) else prod.creeps[s]
            if s in spans and trajs[s].steps:
                av, oix = sts[s].get("avail"), bots[s].enc.order_index
                can = (None if av is None else  # (the units the policy could train now: the army mix teaches only those)
                       lambda u, k=fx.IMMEDIATE, av=av, oix=oix: (c := oix.get((int.from_bytes(u.encode(), "big"), k))) is not None
                       and bool(av[c]))
                b = builders.get(s)  # (the target's next items short of lumber, the side's choppers: the lumber lesson)
                short = bool(b is not None and getattr(b, "lumber_short", False))
                if b is None and cfg.get("teach", 0) >= 4 and (q := obs.players.get(s)) is not None:
                    short = lumber_short(q.gold, q.lumber)  # (--teach 4, no builder: the bank's lumber short of its gold)
                tc.economy = (short, bots[s].view.lumber_now, bots[s].trees)  # (the choppers: the view's of this step,
                # View.step's set of them; read only)
                tc.busy, tc.levels = bots[s].view.busy, bots[s].view.levels  # (audit 16's lessons: idle buildings,
                # research levels; read only)
                if tc.spells > 0 or tc.attacks > 0:  # (--spell-lesson, --attack-lesson: an order the policy could give now, in the vocabulary's form and
                    tc.order_ok = lambda oid, k, av=av, oix=oix: ((c := oix.get((oid, k))) is not None  # its mask)
                                                                  and (av is None or bool(av[c])))
                c = tc.commands(rows, obs.players.get(s), obs.game_time, t, can, getattr(bots[s].view, "pickers", ()))
                q = obs.players.get(s)
                if c and q is not None:
                    me = np.asarray([t, s, q.gold, q.lumber, q.food_used, q.food_cap, q.upkeep])
                    lessons = label_rows(t, c)
                    y, _ = bots[s].enc.step_labels(bots[s].view, sts[s], lessons, me, np.zeros((0, 5), np.int64),
                                                   bots[s].trees, taught=True)
                    merge_labels(trajs[s].steps[-1], y, teach=True)
                    av = sts[s].get("avail")  # (the lessons that teach: labelled, and an order the policy could give)
                    tc.kept = getattr(tc, "kept", 0) + int(((y["y_order"] > 0) & (np.asarray(av)[y["y_order"]] if av is not None
                                                                                   else True)).sum())
        for s, tc in savers.items():  # (--expand-lesson-reserve without lessons: whether the hall is due, for the next step)
            if s in spans:
                tc.saving(rows, obs.players.get(s), obs.game_time, t)
        for s, ha in hteach.items():  # (--teach-heuristic: the strategy's own macro orders as lessons)
            if s in spans and trajs[s].steps and obs.players.get(s) is not None:
                ha.observe(obs, t)
                c = [x for x in ha.commands() if type(x).__name__ == "Build"
                     or (type(x).__name__ == "ImmediateOrder" and x.order >= fx.TYPE_CODE)]
                if c:
                    q = obs.players[s]
                    me = np.asarray([t, s, q.gold, q.lumber, q.food_used, q.food_cap, q.upkeep])
                    y, _ = bots[s].enc.step_labels(bots[s].view, sts[s], label_rows(t, c), me, np.zeros((0, 5), np.int64),
                                                   bots[s].trees, taught=True)
                    merge_labels(trajs[s].steps[-1], y, teach=True)
                    ha.counts["lessons"] += len(c)
        built, given = {}, {}
        for s, b in () if late_start is not None and t < 2 else builders.items():  # (--z-build: after the agents' orders,
            # so a worker it takes is taken; none in a late start's setup, the base not yet there)
            c = b.commands(obs, made[s], t, cfg["step_seconds"], cmds[spans[s][0]:spans[s][1]] if s in spans else (), rows)
            if c and cfg.get("z_build", 0) != 2:
                given[s] = len(cmds) + len(c) - 1  # (its order: last, after a queue's cancels)
            if c and cfg.get("z_build_labels") and s in trajs and s in spans and obs.players.get(s) is not None:
                q = obs.players[s]
                built[s] = (len(cmds) if cfg.get("z_build", 0) != 2 else None, c,
                            np.asarray([t, s, q.gold, q.lumber, q.food_used, q.food_cap, q.upkeep]))
            if cfg.get("z_build", 0) != 2:  # (--z-build 2: a teacher only, its orders labels and never carried out)
                cmds += c
                for x in c if b.shop_items else ():  # (--z-shop: its purchase of an item counted as the side's own,
                    if isinstance(x, _Buy):           # play.BCAgent._count_items: made, not bought again)
                        from .shopitems import RACE_SHOPS
                        bots[s].__dict__.setdefault("buying_at", {})[x.unit] = (x.item, RACE_SHOPS[b.race])
        hspan = None
        if heur is not None:  # (the hand-written player's orders: after the policy's, no trajectory)
            heur.observe(obs, t)
            hc = heur.commands()
            hspan = (len(cmds), len(cmds) + len(hc))
            cmds += hc
        if late is not None and t == opp["start"]:  # the built-in AI takes over its side (after the bots' orders)
            cmds.append(StartAI(late))
        if replaying:  # (the source's commands, which its spans index; what they send workers to harvest)
            if same is None and state_print(obs) != replay["prints"][t]:  # (the first step it differs: a log line)
                same = False
                print(f"actor {wid}: grpo replay differs from step {t} (branch {replay['t']}): {len(obs.units)} units; "
                      f"the step before's commands {[type(c).__name__ for c in replay['cmds'][t - 1]] if t else []}", flush=True)
            cmds, spans, given, built = replay["cmds"][t], replay["spans"][t], {}, {}
            for s_, res_ in replay["res"][t].items():
                bots[s_].sent_resources = res_
        elif rec is not None and t < rec["t"]:
            rec["cmds"].append(list(cmds))
            rec["prints"].append(state_print(obs))
            rec["spans"].append(dict(spans))
            rec["res"].append({s_: list(bots[s_].sent_resources) for s_ in spans})
        obs = g.step(cmds)
        if late_start is not None and t == 0:  # (the views learn the state's research levels, their own and the other
            for s in bots:                      # side's: View.levels, the inputs' upgrades and --obs-full's enemy levels,
                # which only research events set; View.place_levels)
                bots[s].view.place_levels(late_game.levels(late_start, s), late_game.levels(late_start, 1 - s))
        elif late_given:  # (the harvesters' jobs the game took: the views' assignments, before the agents' own orders')
            for s, given_s in late_given.items():
                late_game.noted(bots[s].view, given_s, obs.command_results[late_at:late_at + len(given_s)])
                late_at += len(given_s)
            late_given = None
        for s, at in given.items():  # (the builder's log: its order accepted?)
            if obs.command_results[at]:
                builders[s].log[builders[s].last][1] += 1
            elif builders[s].last not in builders[s].agent_now:  # (not a duplicate of the agent's own)
                builders[s].refused[builders[s].last] += 1
                if len(builders[s].why) < 40 and builders[s].ctx[:1] == [builders[s].last]:
                    builders[s].why.append([round(obs.game_time)] + builders[s].ctx)
        for s, (at, c, me) in built.items():  # (--z-build-labels: the builder's accepted orders label the side's step)
            ok = obs.command_results[at:at + len(c)] if at is not None else [True] * len(c)
            rows = label_rows(t, [x for x, a in zip(c, ok) if a])
            if len(rows) and trajs[s].steps:
                later = np.asarray([(t + 1, int(e.kind), e.a, e.b, e.c) for e in obs.events], np.int64).reshape(-1, 5)
                y, _ = bots[s].enc.step_labels(bots[s].view, sts[s], rows, me, later, bots[s].trees,
                                               taught=cfg.get("z_build", 0) == 2)  # (never carried out: started nothing)
                merge_labels(trajs[s].steps[-1], y)
        if advised:  # the advisor's orders of the step just taken: the labels of the step recorded
            label_step(obs, t, advised, spans, sts, held, bots, trajs)
        for s, (a, b) in spans.items():
            bots[s].accepted(cmds[a:b], obs.command_results[a:b])
        if hspan is not None:
            heur.accepted(cmds[hspan[0]:hspan[1]], obs.command_results[hspan[0]:hspan[1]])
        t += 1
        if late_start is not None and t == 2:  # (a late start: what the sides make from it, not the placed units)
            prod = Production()
        prod.step(obs)
        for s in () if late_start is not None and t < 2 else zs:  # (what each side with a strategy has made: its items'
            ms = made[s]                                          # first times; --late-z: from step 2's reset)
            ver = (len(prod.trained[s]), len(prod.built[s]), len(prod.research[s]), bool(prod.expansions[s]))
            if made_ver.get(s) != ver:  # (their keys are only ever added: the same counts, no new item to time)
                made_ver[s] = ver
                for code in (*prod.trained[s], *prod.built[s], *prod.research[s]):
                    if code in ms or (code in EXPANSION_ITEMS and not prod.expansions[s]):
                        continue  # (a hall or a haunted mine: made only as an expansion, not a second one at home)
                    ms[code] = obs.game_time
            if prod.expansions[s]:  # (an expansion made the target's hall whatever it took: undead's targets name a
                for code in EXPANSION_ITEMS & set(zs[s].get("t") or {}):  # necropolis, the expand order haunts the
                    made[s].setdefault(code, obs.game_time)              # mine; 40 of 123 such games read missed)
            if cfg.get("z_shop"):  # (--z-shop: an item made at the side's first purchase of it, play.BCAgent._count_items)
                got = getattr(bots[s], "first_bought", None)
                for code in pool["shop_items"][races[s]] if got else ():
                    if code in got:
                        ms.setdefault(code, got[code])
        rows_next = unit_rows(obs, t) if trackers else None
        for s, tk in trackers.items():  # (--z-modes: evaluation games too, their rows' report)
            p_ = obs.players.get(s)
            viol[s] = tk.step(rows_next, obs.events, p_.food_used if p_ is not None else 0, obs.game_time)
        mat = with_research(shaped_extras(obs, values, material(obs, values, cfg.get("hero_level_value", 0.0),
                                                                  cfg.get("worker_cap", 0), cfg.get("mana_value", 0.0)),
                                                  cfg.get("hero_xp_value", 0.0), cfg.get("building_hp_value", 1.0),
                                              cfg.get("unit_hp_value", 1.0)), prod, cfg.get("research_value", 0.0), placed_research)
        pot = shaped(obs, mat, cfg.get("float_penalty", 0.0))
        if obs.game_over or t >= cfg["max_steps"]:
            break
        # --shaping-decay (OpenAI Five, its eq. 11): every reward but the outcome times decay^(game minutes / 10),
        # so a long game's large material swings do not drown the win
        fade = cfg["shaping_decay"] ** (obs.game_time / 600.0) if cfg.get("shaping_decay", 0.0) > 0 else 1.0
        for s, tr in trajs.items():  # shaping: gamma * phi(s') - phi(s), for the step just taken
            if s in spans and tr.steps:  # (it recorded a step this time)
                r = fade * shaping * (cfg["gamma"] * (pot[s] - pot[1 - s]) / scale - phi[s])
                r_z = 0.0
                if s in zs:  # the strategy's potential (not returned at the end: following it pays)
                    z_new = -cfg.get("z_reward", 0.0) * strat.mismatch(made[s], zs[s], strat.scored(pool, races[s], zs[s]), obs.game_time)
                    z_new -= cfg.get("z_mode_reward", 0.0) * viol.get(s, 0.0)
                    if cfg.get("z_mix"):  # (--z-mix: the army trained so far against the target's mix)
                        z_new -= cfg.get("z_mix_reward", 0.0) * strat.mix_gap(prod.trained[s], zs[s])
                    r_z = fade * (cfg["gamma"] * z_new - zphi[s])
                    zphi[s] = z_new
                    dec = cfg.get("z_decided", 0.0)  # (the opponent down to this share of the side's material: the
                    if dec > 0 and s not in zdecided and mat[1 - s] < dec * mat[s]:  # win decided, its potential kept)
                        zdecided[s] = z_new
                if tr.steps and "rparts" in tr.steps[-1]:
                    tr.steps[-1]["rparts"][1:] += (r, r_z)
                r += r_z
                if tr.steps:
                    tr.steps[-1]["reward"] += r
                    ret[s] += r
                    if record and trace:
                        trace[-1].setdefault("reward", {})[str(s)] = round(r, 4)
    outcome = {}
    for s in (0, 1):
        r = obs.players.get(s)
        res = r.result.name if r is not None else "TIE"
        outcome[s] = 1.0 if res == "VICTORY" else -1.0 if res == "DEFEAT" else 0.0
    lead = {s: (mat[s] - mat[1 - s]) / scale for s in (0, 1)}
    for s, tr in trajs.items():
        # the end: the outcome; a tie (the time limit) goes to the side ahead in material; and the
        # potential back to 0 (so the shaping only moves credit around and sums to ~0 over a game)
        terminal = (outcome[s] if outcome[s] != 0.0
                    else cfg.get("tie_value", 0.0) + cfg["tie_break"] * math.tanh(2.0 * lead[s]))
        fade = cfg["shaping_decay"] ** (obs.game_time / 600.0) if cfg.get("shaping_decay", 0.0) > 0 else 1.0
        last = terminal - fade * shaping * phi.get(s, 0.0)
        z_back = 0.0
        if outcome[s] > 0 and s in zdecided and s in zphi:  # (--z-decided: a win's strategy potential as when it was
            z_back = fade * (zdecided[s] - zphi[s])  # decided: target items made while the beaten side was kept alive
            last += z_back  # earned nothing; fgself-161's learner left undead's last mine ~170 s, making overdue items)
        tr.end(last, (terminal, -fade * shaping * phi.get(s, 0.0), z_back))
        ret[s] += last
        if record and trace:
            trace[-1].setdefault("reward", {})[str(s)] = round(last, 4)
    me, other = obs.players.get(side), obs.players.get(1 - side)
    ep = {
        "time": time.time(), "worker": wid, "opponent": opp["name"], "outcome": outcome[side],
        "return": round(ret.get(side, outcome[side]), 4), "material_lead": round(lead[side], 3), "length": t, "game_time": obs.game_time, "wall_seconds": round(time.time() - t0, 1),
        # a step's wall time: the game simulating (from the orders sent to the next observation), the rest waiting for
        # its orders (the actor's Python, the inference round)
        **({"step_game_ms": round(1000 * (g.game_wall_total - gw0) / t, 2),
            "step_wall_ms": round(1000 * (time.time() - t0) / t, 2)} if t and hasattr(g, "game_wall_total") else {}),
        "races": races, "side": side, "race": races[side], "opponent_race": races[1 - side],
        "gold": prod.row(side, obs)["gold"], "opponent_gold": prod.row(1 - side, obs)["gold"],  # (this game's)
        "orders": bots[side].issued if side in bots else 0,
        **({"curriculum": opp["curriculum"], "handicap": g.setup.slots[side].handicap,
            "ai_delay": opp.get("start", 0) * cfg["step_seconds"], "ai_tax": (-opp.get("tax", 0.0) if opp.get("tax_side") == side else opp.get("tax", 0.0))}
           if "curriculum" in opp else {}),
        # games between agents: the share of the learner's income taken (< 0: of the opponent's)
        **({"balance_tax": opp["tax"] if opp["tax_side"] == side else -opp["tax"]} if "tax_side" in opp else {}),
        **({"tb_x": opp["tb_x"]} if "tb_x" in opp else {}),  # (--win-balance: the game's features, balance.py)
        "prod": prod.row(side, obs), "opp_prod": prod.row(1 - side, obs), **({"advised": True} if advised else {}),
        **({"heuristic_lessons": hteach[side].counts["lessons"], "heuristic_teacher": zs[side]["strategy"]}
           if side in hteach else {}),
        **({"heuristic_strategy": heur.plan.name} if heur is not None and heur.plan.name else {}),
        **({"heuristic": heur.summary() if opp.get("log") else {k: v for k, v in heur.summary().items()
                                                                  if k in ("issued", "refused", "counts")}}
           if heur is not None else {}),
        **({"max_own": bots[side].view.max_own, "max_ent": bots[side].view.max_ent} if side in bots else {}),
        **({"shared_noise": shared_noise} if cfg.get("shared_noise", 0.0) > 0 else {}),
        **({"explore_bias": xplore.episode_value(explore_b)} if explore_ok else {}),  # (--explore-bias: None, unbiased)
        # (a policy spec's sides: the spec, the network its race played; the hero rule's first hero by side)
        **({"spec": {str(s): {"name": sp["name"], "net": policyspec.rel(keys[s])} for s, sp in specs.items()}}
           if specs else {}),
        **({"hero_pick": {str(s): c for s, c in hero_pick.items()}} if hero_pick else {}),
        # (the build rule's sides: the gate building, and the game second it was started at, None: never)
        **({"build_first": {str(s): c for s, c in build_first.items()},
            "build_first_at": {str(s): (None if (k := getattr(bots[s].view, "build_first_at", None)) is None
                                        else round(k * cfg["step_seconds"], 1)) for s in build_first}}
           if build_first else {}),
        # (the late second mine's sides: asked, the camp, the hall's start and finish, the workers moved, the gold from the
        # second mine; lateexpand.LateExpand.report)
        **({"late_expand": {str(s): r.report() for s, r in late_rules.items()}} if late_rules else {}),
        **({"z_build": builders[side].log, "z_refusals": builders[side].why,
            "z_blocked": {c: dict(v) for c, v in builders[side].blocked.items()}} if side in builders else {}),
        **({"z_modes": trackers[side].report()} if side in trackers else {}),
        **({"taught": teachers[side].taught, "taught_kept": getattr(teachers[side], "kept", 0)} if side in teachers else {}),
        **({"hunt_lessons": teachers[side].hunt_lessons, "hunt_found_at": teachers[side].hunt_found_at}
           if side in teachers and cfg.get("hunt_lesson") else {}),  # (--hunt-lesson; found_at: game seconds, or None)
        **({"left": left_at_tie(unit_rows(obs, t))} if outcome[side] == 0 else {}),  # (a tie: what each side has left)
        **({"buy_orders": bots[side].bought, "buys": dict(getattr(bots[side], "buys", {}))}
           if side in bots and getattr(bots[side], "bought", 0) else {}),
        **({k: dict(getattr(bots[side], k, {})) for k in ("shop_bought", "merchant_bought", "item_uses", "items_gone")}
           if side in bots and fx.SHOP_ITEMS else {}),  # (--shop-items: BCAgent._count_items, accepted)
        **({"full_orders": dict(bots[side].full_sent)}  # (--full-vocab: its special orders, name -> [sent, taken, not sent])
           if side in bots and getattr(bots[side], "full", None) is not None else {}),
        **({"pickup_orders": getattr(bots[side], "pickup_orders", 0), "picked_up": getattr(bots[side], "picked_up", 0)}
           if side in bots and fx.MACROS >= 2 else {}),  # (--macros 2: items off the ground)
        **({"auto_skills": getattr(bots[side], "auto_skills", 0)} if side in bots and fx.MACROS >= 3 else {}),
        **({"noop_repairs": bots[side].noop_repairs} if side in bots and getattr(bots[side], "noop_repairs", 0) else {}),
        **({"frame_cancels": bots[side].frame_cancels} if side in bots and getattr(bots[side], "frame_cancels", 0) else {}),
        **({"futile_orders": bots[side].futile_orders} if side in bots and getattr(bots[side], "futile_orders", 0) else {}),
        # (--econ-masks bit 512: the gold orders not sent at a full mine, the engine's workers sent to the trees from one,
        # the lumber harvests sent instead of either, and the steps the harvest class was masked: human and orc)
        **({"gold_full_masked": getattr(bots[side], "gold_full_masked", 0),
            "gold_full_engine": getattr(bots[side], "gold_full_engine", 0),
            "gold_full_lumber": getattr(bots[side], "gold_full_lumber", 0),
            "gold_full_steps": getattr(bots[side].view, "gold_full_steps", 0)}
           if side in bots and fx.GOLD_CAP and races[side] in fx.GOLD_CAP_WORKERS else {}),
        # (--econ-masks bits 1024, 2048: town portal escapes sent and landed, heroes' attacks into too strong camps not sent;
        # 8192: buys and town portal sales not sent, the item classes masked)
        **(bots[side].hero_rule_counts() if side in bots and (fx.HERO_ESCAPE or fx.CAMP_MASK or fx.BUY_MASK) else {}),
        # (each of the learner's hero deaths: play.BCAgent._hero_death's record; logging only)
        **({"hero_deaths": bots[side].hero_deaths} if side in bots and getattr(bots[side], "hero_deaths", None) else {}),
        # (--inputs-summary: the enemy towers the learner's side knows at the end, its View.summary's fortress)
        **({"towers_seen": bots[side].view.towers_seen()}
           if side in bots and fx.SUMMARY and getattr(bots[side], "view", None) is not None else {}),
        # (--inputs-camps: the game seconds at which the learner's side cleared a camp, its View.camps' slots; logging)
        **({"camps_cleared_at": bots[side].view.camps_cleared()}
           if side in bots and fx.CAMPS and getattr(bots[side], "view", None) is not None else {}),
        # (--order-masks 2: the toggle classes the view's mask turned off, summed over the game's steps)
        **({"toggles_masked": bots[side].view.toggles.masked}
           if side in bots and getattr(getattr(bots[side], "view", None), "toggles", None) is not None else {}),
        **({k: getattr(bots[side], k) for k in ("militia_back", "militia_skipped", "stood_down_n") if getattr(bots[side], k, 0)}
           if side in bots else {}),
        **({"over_budget": bots[side].over_budget} if side in bots and getattr(bots[side], "over_budget", 0) else {}),
        **{k: getattr(bots[side], k) for k in ("full_queue", "upgrading_refused", "loaded_orders", "frame_orders",
                                                 "repeat_orders", "edge_orders", "quick_cancels")  # (--order-masks bits 8, 16, 32)
           if side in bots and getattr(bots[side], k, 0)},  # (the agent's orders not sent, by why; audit 11)
        **({"refused_ctx": bots[side].refused_ctx} if side in bots and getattr(bots[side], "refused_ctx", None) else {}),
        # the orders the game refused (the learner's side): their share, and the kinds refused most (audit 4: never measured)
        **({"refused_share": round(sum(r for _, r in bots[side].order_results.values())
                                   / max(sum(n for n, _ in bots[side].order_results.values()), 1), 4),
            "refused": dict(sorted(((k, r) for k, (n, r) in bots[side].order_results.items() if r),
                                   key=lambda kv: -kv[1])[:12])}
           if side in bots and getattr(bots[side], "order_results", None) else {}),
        **({"map": cfg["map"], "base": "left" if obs.players[side].start_x < fx.MAP_CX else "right"}
           if (cfg.get("map_pool") or cfg.get("eval_map_pool")) and obs.players.get(side) is not None else {}),
        **({"map": cfg["map"]} if cfg.get("real_launch") else {}),  # (--real-share's launches on --eval-map's map)
        **({"scenario": scenario} if scenario else {}),
        **({"late_minute": late_start["minute"]} if scenario == "late" else {}),  # (the state's minute)
        **({"late_replay": late_start["replay"]} if scenario == "late" and late_start.get("replay") else {}),
        # (a state of people's games, late.from_demo: its replay)
        # (a drill, drills.Tally: its stage, the siege units placed and alive at the end, those made, the undead's towers
        # at the start and of them killed, the source state; Production started at step 2, so "made" is the game's own)
        **(drill_tally.row(unit_rows(obs, t), prod.trained[drill_tally.attacker]) if drill_tally is not None else {}),
        **({"late_captured": captured["minute"]} if captured else {}),  # (--late-capture: this game's state at it)
        **({"spells": cast} if fx.SPELLS and side in bots and (cast := spells_cast(getattr(bots[side], "order_results", {})))
           else {}),  # (--spells: the learner's casts of each, sent to the game; audit 13 found no way to tell)
        **({"attacks": at} if side in bots and (at := attack_counts(getattr(bots[side], "order_results", {}))) else {}),
        # (the learner's attacks sent: on a unit, attack-moves; --attack-lesson's measure, proposals 13)
        **({"spell_casts": sc} if cfg.get("spell_lesson") and side in bots
           and (sc := lesson_casts(getattr(bots[side], "order_results", {}))) else {}),  # (--spell-lesson: the taught
        # spells' casts the learner sent, its own; "taught" counts the lessons, "spell <ability>")
        **({"z_t": {c: round(v) for c, v in zs[side]["t"].items()},
            "z_made": {c: round(v) for c, v in made[side].items()}} if side in zs else {}),
        **({"z_mix_gap": round(strat.mix_gap(prod.trained[side], zs[side]), 3),
            "z_n": {c: v for c, v in zs[side]["n"].items() if strat.is_army(c)}} if side in zs and zs[side].get("n") else {}),
        **({"z": zs[side]["src"] + (" won" if zs[side]["won"] else ""), "z_items": len(zs[side]["t"]),
            "z_miss": strat.mismatch(made[side], zs[side], strat.scored(pool, races[side], zs[side]), obs.game_time),
            # (which: the strategy's items due by now and not made; made and not in it)
            "z_missed": sorted(c for c, t0 in zs[side]["t"].items() if t0 <= min(obs.game_time, strat.horizon(zs[side])) and made[side].get(c, 1e9) > min(obs.game_time, strat.horizon(zs[side]))),
            "z_extra": sorted(c for c, t0 in made[side].items() if t0 <= min(obs.game_time, strat.horizon(zs[side])) and zs[side]["t"].get(c, 1e9) > min(obs.game_time, strat.horizon(zs[side])) and c in strat.scored(pool, races[side], zs[side]) and c not in (zs[side].get("held") or ()))} if side in zs else {}),
        **({"branch": round(replay["t"] * cfg["step_seconds"]), "branch_same": same} if replay is not None else {}),
        # (a probe burst, probe.py: the game's cell, its plan, "" in the cell's control games, and the opponent policy;
        # the read-out, probe.summary, finds the towers and siege in "prod"/"opp_prod")
        **({k: opp.get(k, "") for k in ("probe_cell", "probe_plan", "probe_vs")} if opp.get("probe_cell") else {}),
        **({k: opp[k] for k in ("probe_drill", "probe_siege") if k in opp} if opp.get("probe_cell") else {}),  # (a drill
        # cell's stage and whether the game had the siege: probe.summary's two halves)
        "slot_difficulty": g.setup.slots[side].difficulty,  # (its income: insane's doubles it; agent_difficulty)
        # (the exploiter's version that played: a game begun before its restart is not the new one's, League.recorded)
        **({"exploiter_version": xv} if opp.get("kind") == "exploiter" and (xv := exploiter_version(keys.get(1 - side)))
           is not None else {}),
        # (--exploiter-z life: the opponent's side played its life's strategy, the main exploiter's or an exploiter
        # snapshot's: its short name and what it missed of it by the end. The row's "z" stays the learner's side's alone)
        **({"opp_z": z_short(zs[1 - side]),
            "opp_z_miss": strat.mismatch(made[1 - side], zs[1 - side], strat.scored(pool, races[1 - side], zs[1 - side]),
                                         obs.game_time)}
           if opp.get("z_map") and (1 - side) in zs and keys.get(1 - side) != "current" else {}),
        # (--league-exploiters: the row is the league exploiter's, at `side`; its version, and what it played)
        **({"league_exploiter": opp["lx"], "opponent_kind": opp.get("vs_kind"),
            **({"exploiter_version": xv} if (xv := exploiter_version(keys.get(side))) is not None else {})}
           if opp.get("kind") == "lexploit" else {}),
        **({} if train else {"eval": True, "eval_key": (opp.get("eval_tag") or opp.get("eval_key") or "current")
                             + (f" @-{opp['eval_handicap']}%" if opp.get("eval_handicap") else ""),
                             **({"handicap": opp["eval_handicap"]} if opp.get("eval_handicap") else {})})}
    if captured:  # (--late-capture: the state with how its game ended, the learner's line of late-states.jsonl)
        captured.update(winner=next((s for s in (0, 1) if outcome[s] > 0), None), end_minute=round(obs.game_time / 60.0, 2),
                        run=Path(cfg["run_dir"]).name, learner=side, opponent=opp["name"], time=round(time.time()))
    out_q.put({"episode": dict(ep),  # (a copy: the queue pickles later, and a filmed game's trace goes into ep below;
               **({"late_state": captured} if captured else {})})  # 354 rows of 0.1-1.5 MB in the episode files; audit 3)
    if grpo is not None:
        grpo["same"] = same
        if rec is not None and "h" in rec and t > rec["t"] + 20:  # (the game reached its branch with a minute to go)
            grpo["record"] = rec
        grpo["trajs"], grpo["ret"] = trajs, ret
    if record:  # the video's panel: A = the learner's side
        who = {"self": "itself", "ai": "built-in AI"}.get(opp["kind"], opp["name"])
        other = (f"built-in AI {opp['name'].split('-', 1)[1]}" if opp["kind"] == "ai"
                 else "itself" if opp["kind"] == "self" else "its exploiter" if opp["kind"] == "exploiter"
                 else f"snapshot {opp['name']}")
        ep["trace"] = {"steps": trace, "gamma": cfg["gamma"], "shared_noise": shared_noise, "outcome": {str(s): v for s, v in outcome.items()},
                       # (the video's panel: the value without the shaping's potential, overlay.FullGameOverlay)
                       "shaping": {"weight": shaping, "scale": scale, "penalty": cfg.get("float_penalty", 0.0)},
                       "title": f"{Path(cfg['run_dir']).name} · {played_by(opp, infer.nets.version)} · vs {who}",
                       # (a training game or an evaluation game, and whose: the Replays page's filter)
                       "kind": "train" if train else "eval",
                       # (the ruleset the game was played by, and how it started: the panel's line under the title;
                       # the user, 2026-11-20)
                       "rules": rules_line(cfg["map"], scenario, late_start)
                       + (f" · agent at -{opp['eval_handicap']}% income" if opp.get("eval_handicap") else ""),
                       # (the game's tax: the side losing that share of what it gathers, the AI's curriculum or an
                       # agent's balance; < 0 a bonus. The panel shows it beside that side's economy)
                       **({"tax": {"player": int(taxed), "share": float(opp["tax"])}} if taxed is not None and opp.get("tax") else {}),
                       # (the learner's target strategy, if it had one: the panel shows it, made and due)
                       **({"target": {"t": dict(zs[side]["t"]), "made": dict(made[side]), "src": zs[side].get("src", ""),
                                      "enforced": bool(cfg.get("z_enforce"))}} if side in zs else {}),
                       # (and the other side's, an agent's in self-play: the panel's strip shows both)
                       **({"target_b": {"t": dict(zs[1 - side]["t"]), "made": dict(made[1 - side]),
                                        "src": zs[1 - side].get("src", "")}} if (1 - side) in zs else {}),
                       "sides": [{"player": side, "name": f"learner ({races[side]})", "kind": "agent"},
                                 {"player": 1 - side, "name": f"{other} ({races[1 - side]})",
                                  "kind": "ai" if opp["kind"] == "ai" else "agent"}]}
    return ep


def film_game(g, ep: dict, cfg: dict, wid: int, render_q) -> None:
    """Save the game's replay (and the trace for its panel) and queue it for the renderer
    process (render_main): rendering in the actor took its games' GIL for minutes."""
    run_dir = Path(cfg["run_dir"])
    stem = f"game-{int(ep['time'])}-a{wid}"
    try:
        (run_dir / "replays").mkdir(parents=True, exist_ok=True)  # (an evaluation burst's folder has none yet)
        replay = g.save_replay(run_dir / "replays" / f"{stem}.w3g")
    except Exception as e:  # noqa: BLE001
        print(f"video: replay not saved: {e}", flush=True)
        return
    trace = ep.pop("trace", None)
    calib = {}
    if trace is not None:
        replay.with_suffix(".trace.json").write_text(json.dumps(trace))
        # value calibration (the dashboard's Learning tab): the learner's first value and the
        # discounted return that followed it
        steps, me = trace.get("steps") or [], str(ep["side"])
        v0 = (steps[0].get("value") or {}).get(me) if steps else None
        if v0 is not None:
            gamma = trace.get("gamma", cfg["gamma"])  # (not g: that's the game)
            ret = 0.0
            for st in reversed(steps):
                ret = (st.get("reward") or {}).get(me, 0.0) + gamma * ret
            calib = {"value0": v0, "return0": round(ret, 4)}
    row = {"episode": ep.get("episode_id", ""), "title": f"{ep['race']} vs {ep['opponent_race']} ({ep['opponent']})",
           "outcome": ep["outcome"], "return": ep["return"], **calib,
           "sub": f"{ep['game_time'] / 60:.1f} game minutes · material lead {ep['material_lead']:+.2f} · return {ep['return']:+.2f}",
           "opponent": ep["opponent"], "game_time": ep["game_time"]}
    if render_q is not None:  # (None: saved for the Replays page only, --eval-replay-every)
        render_q.put((g.setup, str(replay), stem, trace, row, time.time()))


def render_main(cfg: dict, render_q, stop) -> None:
    """The run's video renderer: one game at a time (the game's own renderer and sound), here or on --video-host;
    listed in media.jsonl for the dashboard. When it falls behind, the older games are skipped."""
    import signal

    from ..runtime import reaper
    signal.signal(signal.SIGTERM, _exit)
    _pin(cfg, "games")
    try:
        while not stop.is_set() and os.getppid() == cfg["learner_pid"]:
            try:
                job = render_q.get(timeout=2)
            except queue.Empty:
                continue
            while True:  # the newest waiting game
                try:
                    job = render_q.get_nowait()
                except queue.Empty:
                    break
            try:
                render_video(cfg, job)
            except Exception as e:  # noqa: BLE001 (one video fewer)
                print(f"video: {job[2]} not rendered: {e}", flush=True)
    finally:
        reaper.reap()


def render_video(cfg: dict, job: tuple, nice: int = RENDER_NICE) -> Path:
    """One filmed game's video (film_game's job: its replay with the policy's panel), listed in the run's
    media.jsonl -> the video's file. The run's renderer's, and a game rendered on request's (render_request.py:
    `nice` 0, its process niced already)."""
    from ..video import render_replay
    from .overlay import FullGameOverlay
    run_dir = Path(cfg["run_dir"])
    setup, replay, stem, trace, row, t = job
    host, speed = cfg.get("video_host") or "", float(cfg.get("video_speed") or 1.0)
    if host or speed != 1.0:  # (--video-host, --video-speed; without them the row stays as it was: real time, here)
        row = {**row, "recorded_speed": speed, "recorded_on": host or "local"}
    out = run_dir / "videos" / f"{stem}.mp4"
    if host:  # (video_host.py: a failure skips this video, render_main says why)
        from .video_host import render_on_host
        part = out.with_name(f"{stem}.part.mp4")
        render_on_host(host, run_dir, stem, part, speed=speed, game_seconds=float(row.get("game_time") or 2400.0))
        part.replace(out)
    else:
        out = render_replay(setup, Path(replay), out, name=f"fgvid{cfg['slot']}", speed=speed,
                            crf=28, overlay=FullGameOverlay(trace) if trace else None, fit_all=True,
                            max_steps=cfg["max_steps"] + 40, nice=nice)
    with open(run_dir / "media.jsonl", "a") as f:
        f.write(json.dumps({"time": time.time(), "kind": "video", "file": str(out.relative_to(run_dir)), **row}) + "\n")
    return out


def _exit(*_):
    raise SystemExit(0)


def _interrupt(*_):
    raise KeyboardInterrupt


def _pin(cfg: dict, who: str) -> None:
    """The calling process on its CPUs (--pin): the learner and the inference server a core each of
    their own, the actors and their games (which inherit it) on the rest."""
    cpus = (cfg.get("cpus") or {}).get(who)
    if cpus:
        os.sched_setaffinity(0, cpus)


def actor_main(wid: int, cfg: dict, out_q, stop, render_q, conns: list | None = None) -> None:
    import signal

    from ..runtime import reaper
    signal.signal(signal.SIGTERM, _exit)
    _pin(cfg, "games")
    fx.ACTIVE_F = cfg.get("features", fx.F)  # (a spawned process: the learner's setting, --features)
    fx.set_geometry(*cfg.get("map_geometry", (fx.STARTS, fx.BIN_RANGE)))  # (and the map's frame)
    fx.set_bounds(cfg.get("map_bounds"))  # (--order-masks bit 16: the map's bounds; None without it)
    fx.set_z(cfg.get("z_dim", 0))  # (and the global vector's strategy block)
    fx.set_inputs(cfg.get("inputs", 1), bool(cfg.get("privileged")))  # (and the inputs: --inputs, the masks, --opsd-*)
    fx.set_inputs_summary(cfg.get("inputs_summary", 0))  # (--inputs-summary: the global vector's width; the box's games
    # take it from the gateway's cfg, remoteactor.actor_settings)
    fx.set_inputs_camps(cfg.get("inputs_camps", 0))  # (--inputs-camps: the same)
    fx.set_masks(cfg.get("tech_mask", 0), cfg.get("valid_mask", 0))
    fx.set_neutral(cfg.get("neutral", 0))
    fx.set_macros(int(cfg.get("macros", 0) or 0))
    fx.set_spells(int(cfg.get("spells", 0) or 0))
    fx.set_shop_items(int(cfg.get("shop_items", 0) or 0))
    fx.set_full_vocab(int(cfg.get("full_vocab", 0) or 0))
    fx.set_obs_full(int(cfg.get("obs_full", 0) or 0))  # (--obs-full: the rows' width, its entity kinds)
    fx.set_fine(int(cfg.get("fine_points", 0) or 0))  # (--fine-points: the point indices)
    fx.set_macros_off(str(cfg.get("macros_off") or "").split(","))
    fx.set_econ_masks(cfg.get("econ_masks", 0))
    fx.set_order_masks(cfg.get("order_masks", 0))  # (--order-masks: the view's toggles; the networks' own from load)
    fx.set_value_tax(cfg.get("value_tax", 0))  # (--value-tax: the rows' width)
    if cfg.get("remote"):  # (fullgame/remoteactor.py: the calls and the steps over TCP to the learner's gateway)
        from .remoteactor import NetInference
        out_q = NetInference(cfg["remote"])  # (its request() and the learner's queue's put() both)
    out_q.cancel_join_thread()  # exiting must not wait to flush trajectories nobody reads any more
    torch.set_num_threads(1)
    try:
        if cfg.get("remote"):
            sys.setswitchinterval(0.001)
            infer = out_q
        elif conns is not None:  # the inference server makes the network calls (no GPU context here)
            sys.setswitchinterval(0.001)  # (a game thread woken by its answer waits for the GIL: 5 ms by default)
            shared = SharedRows(*cfg["shared_rows"]) if cfg.get("shared_rows") else None
            per = cfg["games_per_actor"] + cfg.get("eval_games_per_actor", 0)
            infer = RemoteInference(conns, shared, [2 * (wid * per + k) for k in range(len(conns))])
        else:  # (the actor's own network calls on the GPU)
            device = torch.device(cfg["device"])
            nets = Nets(cfg, device)
            while nets.current is None and not stop.is_set() and os.getppid() == cfg["learner_pid"]:
                time.sleep(1)
                nets.reload()
            infer = Inference(nets, device, 2 * cfg["games_per_actor"], cfg["compile"],
                              explore=bool(cfg.get("explore_bias")))  # (its calls are every network's: past ones add zeros)
        evals = cfg.get("eval_games_per_actor", 0)
        if cfg.get("eval_games"):  # (--eval-games: that many in all, the first actors one more than the rest)
            evals = cfg["eval_games"] // cfg["actors"] + (wid < cfg["eval_games"] % cfg["actors"])
        threads = [threading.Thread(target=game_loop, args=(wid, k, cfg, infer, out_q, stop, render_q), daemon=True)
                   for k in range(cfg["games_per_actor"] + evals)]
        for th in threads:
            th.start()
            time.sleep(2)  # launches spread out
        while not stop.is_set() and os.getppid() == cfg["learner_pid"]:  # the learner gone (killed): stop too
            time.sleep(1)
    finally:
        reaper.reap()  # the games (multiprocessing children skip atexit)


# ---- the league -----------------------------------------------------------------------------------

LX_PREFIX = "lexploiter:"  # (--league-exploiters: a league exploiter's snapshot in the league, "lexploiter:<i>-<steps>")
LX_MIN_GAMES = 50  # (its games since it last joined or restarted before its score counts, as the main exploiter's 50)
LX_KEEP = 8  # (its snapshots kept in the league at most, all of them together: the oldest goes; each is a network the
# inference loop keeps, ~13 MB)


EXPLOITER_PREFIXES = ("exploiter:", LX_PREFIX)  # (the main exploiter's snapshots that beat the learner; the league
# exploiters')


def exploiter_launch_share(exploiter_share: float, league_exploiters: int, league_exploiter_share: float) -> float:
    """The launches' share the exploiters take out of every other kind's (League.spec's `took`): the main exploiter's and
    each league exploiter's. At 1 or more the agents' and the built-in AI's launches got 0 or a negative chance (_choose
    then never drew the first kinds: --league-exploiters 4 --league-exploiter-share 0.25 with --exploiter-share 0.1)."""
    return (exploiter_share if exploiter_share > 0 else 0.0) + (league_exploiter_share * league_exploiters
                                                                if league_exploiters > 0 else 0.0)


def kept_for_good(name: str) -> bool:
    """A league member the past snapshots' rotation (--max-past) never takes out: --league-add's ("fixed:"), and the
    exploiters' snapshots, the main exploiter's and the league exploiters' (among the learner's own, one every 40
    updates, ~83 s in fgself-193, a snapshot joined as the newest was gone after 5 more: ~7 minutes in the league)."""
    return name.startswith(("fixed:", *EXPLOITER_PREFIXES))


class LeagueExploiterRecord:
    """A league exploiter's side of the league (--league-exploiters): its newest published weights, the version its
    current weights' life began with (an earlier life's games count for none), its results against each opponent (its
    own wins: 1), its recorded games since it last joined or restarted, and how often it joined and restarted."""

    def __init__(self, index: int):
        self.index = index
        self.path: str | None = None
        self.life = 0
        self.records: dict[str, Member] = {}
        self.games = 0
        self.joins = self.resets = 0


class League:
    def __init__(self, run_dir: Path, ai: list[str], shares: dict, max_past: int, pfsp: str,
                 curriculum: tuple[float, float, float, int] | None = None, mode: str = "hp",
                 races: tuple[str, ...] = ("",), mirror: bool = True, balance: tuple[float, float] | None = None,
                 exploiter_share: float = 0.0, tie: float = 0.0, floor: float = 0.0, win_balance: float = 0.0,
                 league_exploiters: int = 0, league_exploiter_share: float = 0.0):
        """`curriculum`: (start level, step, the knob at level 1, base handicap): games against the
        built-in AI get easier or harder towards a 50% score, a level per difficulty in [0, 1] that
        a loss raises by `step`, a win lowers (a tie leaves it). At 0 the game is the real one; None:
        no curriculum. The level's knobs (knobs()), by `mode`:
        * "hp": from 0 to 0.5 the learner's units get more hit points (its handicap from the base to
          100, the AI's staying at the base); from 0.5 to 1 also the AI starts late (its units idle
          till then; protocol.StartAI), up to the knob in seconds. Twice the hit points let a small
          army win fights: the learner stopped needing to spend, which it needs in the real game.
        * "delay": the late start alone. The learner learned to rush the idle AI: 65% of its wins
          came before the AI started.
        * "tax": the AI plays from the start, but loses this share of what it gathers (and of its
          starting gold and lumber), up to the knob (e.g. 0.9): a poorer opponent, nothing idle.
        `floor` < 0 (mode "tax"): the level goes on below 0 as the learner keeps winning, and the
        tax turns into a bonus: the AI gets that share of what it gathers on top (level -0.5 at a
        knob of 0.9: 45% more income), a richer opponent and longer games. The real game's launches
        never have one.
        A level per difficulty and learner's race (`races`): one per difficulty settled where night
        elf games (96% won) balanced human and orc ones (7-14%), and neither end taught anything.
        Without `mirror` matchups, a level per difficulty and matchup ("human/nightelf": the learner
        human, the AI night elf).

        `balance` (step, the tax at level 1), for games between agents of different races (the races
        are not balanced on duelrush: night elf won 78% of the built-in AI's games, undead 29%): a
        level in [-1, 1] per pair of races ("human/orc": > 0 the first one's income is taxed, < 0
        the second's), which a win of the first raises by `step` and a loss lowers. Only the
        learner's games against itself move it (the same player on both sides: the races alone
        differ); games against past snapshots are taxed the same.

        `tie`: how far a tie moves a curriculum level, as a share of a loss's step (0: not at all; on
        duelfast 78% of the curriculum games tied at the time limit, so the levels stood still while
        the learner won 1%).

        `exploiter_share` (AlphaStar's main exploiter): that share of launches are games between the
        learner and its exploiter, a second network that trains only against it (both sides train,
        each its own network). "exploiter" (a member) holds the learner's results against the
        current exploiter; the exploiter's snapshots that beat it join the league ("exploiter:N").

        `league_exploiters` (AlphaStar's league exploiters): that many more networks, each in `league_exploiter_share`
        of the launches against an opponent PFSP (hard, by its own results) draws from the whole league: the past
        snapshots, the fixed members, the current learner ("main") and the main exploiter. Only it trains in those
        games. It joins the league for good ("lexploiter:<i>-<steps>") when its PFSP-weighted score reaches the
        threshold or after a timeout (the learner: lx_after_update)."""
        self.run_dir, self.shares, self.max_past, self.pfsp = run_dir, shares, max_past, pfsp
        self.scripts = {f"script:ai-{d}": Member(f"script:ai-{d}") for d in ai}
        self.rule, self.mode, self.races, self.tie = curriculum, mode, tuple(races), tie
        self.floor = floor if mode == "tax" else 0.0
        self.mirror = mirror
        self.keys = self.races if mirror else tuple(matchup(False, a, b) for a in self.races for b in self.races)
        self.level = {(n, k): curriculum[0] for n in self.scripts for k in self.keys} if curriculum else {}
        self.balance_rule = balance
        self.balance = ({f"{a}/{b}": 0.0 for i, a in enumerate(self.races) for b in self.races[i + 1:]}
                        if balance and not mirror else {})
        # with a curriculum some launches play the real game (the yardstick: "script:ai-X (real)")
        self.real = {f"{n} (real)": Member(f"{n} (real)") for n in self.scripts} if curriculum else {}
        self.real_share = 0.0  # (set by the learner: --real-share)
        self.past: list[Member] = []
        self.self_member = Member("self")
        self.exploiter_share = exploiter_share
        self.exploiter = Member("exploiter") if exploiter_share > 0 else None
        self.exploiter_resets = 0
        # (the exploiter's newest published weights, publish_exploiter: the spec names them, so the remote machines' games
        # play them too; they had read exploiter.json, which is only here, and every exploiter launch there died at its
        # first game: none of fgself-193's 705 games on the box was one)
        self.exploiter_path: str | None = None
        self.exploiter_life = 0  # (the version its current life began with: games of an earlier one count for none)
        # (--exploiter-z life: its current life's strategies, one per matchup, the spec's z_maps["exploiter"]; and the
        # lives drawn in the run)
        self.exploiter_z: dict | None = None
        self.exploiter_z_lives = 0
        self.lx = [LeagueExploiterRecord(i) for i in range(league_exploiters)]  # (--league-exploiters)
        self.lx_share = league_exploiter_share if league_exploiters > 0 else 0.0
        if exploiter_launch_share(exploiter_share, league_exploiters, league_exploiter_share) >= 1.0:
            raise ValueError("the exploiters' launch shares add up to 1 or more: spec()'s other launches would get none "
                             "or a negative chance")
        self.shaping: float | None = None  # (--shaping-anneal: the shaping's weight now, in the spec)
        self.drills: drills.Ladder | None = None  # (--drills: the attacker races' stages, in the spec; set by the learner)
        self.past_recent: deque = deque(maxlen=300)  # (the learner's newest results against past snapshots)
        # --win-balance: games between agents taxed by who is expected to win (balance.py; the races' balance until fitted)
        from .balance import Balance
        self.win_balance = Balance(win_balance) if win_balance > 0 else None

    def matchup(self, race: str, opp: str) -> str:
        return matchup(self.mirror, race, opp)

    def knobs(self, name: str, race: str = "") -> dict:
        """At the level of AI `name` and the learner's `race` (or matchup): the learner's handicap
        (hit points in percent), the AI's late start (seconds) and the share of the AI's income taken."""
        _, _, top, base = self.rule
        lv = self.level[(name, race)]
        if self.mode == "tax":
            return {"handicap": base, "delay": 0.0, "tax": round(lv * top, 3)}
        if self.mode == "delay":
            return {"handicap": base, "delay": round(lv * top, 1), "tax": 0.0}
        hp = base + int(min(1.0, 2 * lv) * (100 - base) / 10.0 + 0.5) * 10  # (handicaps in steps of 10)
        return {"handicap": hp, "delay": round(max(0.0, 2 * lv - 1) * top, 1), "tax": 0.0}

    def curriculum(self, name: str, outcome: float, race: str = "") -> None:
        """A game against the built-in AI `name` with the learner playing `race` ended (+1 / 0 / -1
        for the learner): that level moves."""
        key = (name, race)
        if key in self.level:
            move = -outcome if outcome != 0 else self.tie  # (a win lowers it, a loss raises it)
            self.level[key] = min(1.0, max(self.floor, self.level[key] + self.rule[1] * move))

    def balanced(self, race: str, opp: str, outcome: float) -> None:
        """A game of the learner against itself, `race` against `opp`, ended (`outcome` for `race`)."""
        pair, sign = f"{race}/{opp}", 1.0
        if pair not in self.balance:
            pair, sign = f"{opp}/{race}", -1.0
        if pair in self.balance:
            self.balance[pair] = min(1.0, max(-1.0, self.balance[pair] + self.balance_rule[0] * sign * outcome))

    def balance_taxes(self) -> dict:
        """Per pair of races, the share of the first one's income taken (< 0: of the second's)."""
        return {k: round(v * self.balance_rule[1], 3) for k, v in self.balance.items()}

    def member(self, name: str) -> Member | None:
        if name == "self":
            return self.self_member
        if name == "exploiter":
            return self.exploiter
        return self.scripts.get(name) or self.real.get(name) or next((m for m in self.past if m.name == name), None)

    def recorded(self, e: dict) -> Member | None:
        """The member whose record a game's episode row `e` goes into (PFSP's weights, the exploiter's score), or None.
        Not an evaluation game (no league game); with --win-balance not a taxed one, which tells nothing of the
        opponent's strength (8-33% won untaxed, 42-100% taxed; audit 4), nor a past snapshot's where the learner played
        a target (35% won with one, 54% without; audit 5); not a scenario's (another game: 0.37-0.69 won where the
        normal ones 0.49-0.80; audit 6), except for the exploiter's own record: in its games both networks start from
        the same situation, the sides drawn, and without them its score had counted 4 of its 218 games in fgself-193
        (4 in 5 started in a scenario, the races apart taxed): ~26 in its 300 updates, short of the 50 its score
        needs, so it could never join the league."""
        m = self.member(e["opponent"])
        if m is None or e.get("eval") or e.get("league_exploiter") is not None:  # (a league exploiter's: lx_record)
            return None
        if e.get("drill_stage"):  # (a drill: the races drawn for it, its start edited at a stage; drills.Ladder's game,
            return None           # not a measure of the opponent, --pfsp-data's or not)
        taxed = self.win_balance is not None and bool(e.get("balance_tax"))
        # (--pfsp-data: a past snapshot's games with a target or in a scenario count too: their bias is about the same
        # against every snapshot, so PFSP's order of them holds, and without them ~1% of its games reached its records)
        data = getattr(self, "pfsp_data", 0.0) > 0 and m in self.past
        pulled = self.win_balance is not None and bool(e.get("z_t")) and m in self.past and not data
        scen = bool(e.get("scenario")) and m is not self.exploiter and not data
        # (a game the exploiter's earlier life played, begun before its restart and ended after: not the new one's. With
        # its games counted, a restart at 70% would fill the fresh one's 50 games with its predecessor's within minutes)
        old = m is self.exploiter and e.get("exploiter_version", self.exploiter_life) < self.exploiter_life
        return None if taxed or pulled or scen or old else m

    def add_snapshot(self, path: Path, steps: int, name: str | None = None, z_path: Path | None = None,
                     z_map: dict | None = None) -> None:
        """`z_path`, `z_map` (--exploiter-z life: an exploiter snapshot's life strategies): its side plays them as its
        targets in every game it plays (the spec's z_maps, with_life_z)."""
        self.past.append(Member(name or f"past:{steps}", path=str(path), steps=steps,
                                z_path=str(z_path) if z_path else None, z_map=z_map or None))
        movable = [i for i, m in enumerate(self.past) if not kept_for_good(m.name)]  # (--league-add's: for good)
        if len(movable) > self.max_past:  # keep the first (the clone) and the newest
            del self.past[movable[1]]
        self._trim_lx()

    def _trim_lx(self) -> None:
        """The exploiters' snapshots: LX_KEEP at most of the main exploiter's and of the league exploiters' each, the
        oldest out first."""
        for prefix in EXPLOITER_PREFIXES:
            got = [i for i, m in enumerate(self.past) if m.name.startswith(prefix)]
            for i in reversed(got[:max(0, len(got) - LX_KEEP)]):
                del self.past[i]

    def restore(self, summary: dict) -> None:
        """Members and records from a league.json (resuming a run)."""
        for row in summary.get("members", []):
            if row["name"] in self.scripts or row["name"] in self.real:
                m = self.scripts.get(row["name"]) or self.real[row["name"]]
            elif row.get("path") and Path(row["path"]).exists():
                m = Member(row["name"], path=row["path"], steps=row.get("steps", 0))
                with_z_file(m, row.get("z_file"))  # (--exploiter-z life: an exploiter snapshot's strategies)
                self.past.append(m)
            else:
                continue
            m.wins, m.losses, m.draws = row.get("wins", 0.0), row.get("losses", 0.0), row.get("draws", 0.0)
            m.recent = list(row.get("recent") or [])
        self._restore_levels(summary)
        if self.exploiter is not None and summary.get("exploiter"):
            x = summary["exploiter"]
            self.exploiter.wins, self.exploiter.losses, self.exploiter.draws = x.get("wins", 0.0), x.get("losses", 0.0), x.get("draws", 0.0)
            self.exploiter.recent = list(x.get("recent") or [])
            self.exploiter_resets = summary.get("exploiter_resets", 0)
        for row in summary.get("league_exploiters") or []:  # (--league-exploiters: their records and counts)
            if 0 <= row.get("index", -1) < len(self.lx):
                x = self.lx[row["index"]]
                x.path, x.life, x.games = row.get("path"), row.get("life", 0), row.get("games", 0)
                x.joins, x.resets = row.get("joins", 0), row.get("resets", 0)
                for r in row.get("records") or []:
                    m = x.records[r["name"]] = Member(r["name"])
                    m.wins, m.losses, m.draws = r.get("wins", 0.0), r.get("losses", 0.0), r.get("draws", 0.0)
                    m.recent = list(r.get("recent") or [])
        me = summary.get("self") or {}
        self.self_member.wins, self.self_member.losses = me.get("wins", 0.0), me.get("losses", 0.0)
        self.self_member.draws, self.self_member.recent = me.get("draws", 0.0), list(me.get("recent") or [])

    def inherit(self, summary: dict, run: str, usable: Callable[[str], bool]) -> list[str]:
        """A new run takes over the league of `run` (its league.json: a fork starts with its parent's
        opponents, not a league of one): its past snapshots that `usable` takes (this map's point
        bins, the run's orders), with their records (PFSP weighs them at once), and its curriculum
        levels and balance (the parent's last levels fit the fork's start, its weights). Snapshots
        are renamed "past:<run>/<steps>" (steps count per run); those named after a run keep their
        names. The records against the built-in AI and itself stay the parent's (the new run's
        charts start clean). The parent's fixed members (--league-add) are not taken: the fork's own --league-add
        adds them again. Returns the members taken."""
        taken = []
        for row in summary.get("members", []):
            if (not row.get("path") or row["name"] in self.scripts or row["name"] in self.real or row["name"].startswith("fixed:")
                    or not usable(row["path"])):
                continue
            kind, _, rest = row["name"].partition(":")
            m = Member(row["name"] if "/" in rest else f"{kind}:{run}/{rest}", path=row["path"], steps=row.get("steps", 0))
            with_z_file(m, row.get("z_file"))  # (--exploiter-z life: an exploiter snapshot keeps its strategies)
            m.wins, m.losses, m.draws = row.get("wins", 0.0), row.get("losses", 0.0), row.get("draws", 0.0)
            m.recent = list(row.get("recent") or [])
            self.past.append(m)
            taken.append(m.name)
        movable = [i for i, m in enumerate(self.past) if not kept_for_good(m.name)]
        extra = len(movable) - (self.max_past - 1)  # (room for the new run's own first snapshot; the first kept, and
        for i in reversed(movable[1:1 + extra] if extra > 0 else []):  # fixed members: audit 7)
            del self.past[i]
        self._trim_lx()
        self._restore_levels(summary)
        return [m.name for m in self.past]

    def _restore_levels(self, summary: dict) -> None:
        """The curriculum levels and the balance between races from a league.json."""
        for n, v in (summary.get("level") or {}).items():  # "script:ai-X|race" (runs from before races: every race)
            name, _, race = n.partition("|")
            if not race:
                keys = [(name, k) for k in self.keys]
            elif not self.mirror and "/" not in race:  # (a run of mirror matchups goes on with mixed ones)
                keys = [(name, self.matchup(race, b)) for b in self.races]
            else:
                keys = [(name, race)]
            for key in keys:
                if key in self.level:
                    self.level[key] = min(1.0, max(self.floor, v))  # (a parent's bonus levels: this run's floor)
        self.balance.update({k: v for k, v in (summary.get("balance") or {}).items() if k in self.balance})
        if self.drills is not None and summary.get("drills"):  # (--drills: a resumed run's stages, a fork's parent's)
            self.drills.restore(summary["drills"])

    def spec(self, real_share: float = 0.0) -> dict:
        """What the actors draw from: per launch built-in AI or agents; per agent game an opponent.
        With a curriculum, `real_share` of the AI launches play the real game ("real": its own launch
        kind; an extra draw after the races' made night elf rare: 1 of 38 real launches)."""
        ai_share = self.shares["ai"] if self.scripts else 0.0
        launch = [{"kind": "agents", "p": 1.0 - ai_share}]
        if self.exploiter is not None or self.lx:  # (out of every other kind's share alike)
            took = (self.exploiter_share if self.exploiter is not None else 0.0) + self.lx_share * len(self.lx)
            launch = [{"kind": "agents", "p": (1.0 - ai_share) * (1 - took)}]
            launch += [{"kind": "exploit", "p": self.exploiter_share}] if self.exploiter is not None else []
            launch += [{"kind": "lexploit", "index": x.index, "p": self.lx_share} for x in self.lx]
            ai_share *= 1 - took
        if self.level and real_share > 0:
            launch += [{"kind": "ai", "difficulty": n.split("-", 1)[1], "real": True,
                        "p": ai_share * real_share / len(self.scripts)} for n in self.scripts]
            ai_share *= 1.0 - real_share
        launch += [{"kind": "ai", "difficulty": n.split("-", 1)[1], "p": ai_share / len(self.scripts),
                    **({"by_race": {k: dict(self.knobs(n, k), level=self.level[(n, k)]) for k in self.keys}}
                       if self.level else {})}
                   for n in self.scripts]
        agents = [{"name": "self", "kind": "self", "p": self.shares["self"] if self.past else 1.0}]
        if self.past:
            fixed = [m for m in self.past if m.name.startswith("fixed:")]  # (--league-add: their share of the past's
            rest = [m for m in self.past if not m.name.startswith("fixed:")]  # games set, --league-add-share: by PFSP a
            f_share = getattr(self, "fixed_share", 0.25) if fixed and rest else 1.0 if fixed else 0.0  # fixed one won
            if getattr(self, "fixed_pfsp", False) and fixed:  # (--league-add-pfsp: their share split by PFSP between
                fw = [max(pfsp_weight(0.5 if (p := smoothed_rate(m)) is None else p, self.pfsp), 0.05) for m in fixed]
                agents += [{"name": m.name, "kind": "past", "path": m.path,  # them: split evenly, the strongest of 4
                            "p": self.shares["past"] * f_share * x / sum(fw)} for m, x in zip(fixed, fw)]  # had 1.2%
            else:  # of fgself-243's games, the two it beats 84-92% as many)
                agents += [{"name": m.name, "kind": "past", "path": m.path,  # 2 of 2 had 1.5% of the games: it beat us 58%)
                            "p": self.shares["past"] * f_share / len(fixed)} for m in fixed]
            w = [max(pfsp_weight(0.5 if (p := smoothed_rate(m)) is None else p, self.pfsp), 0.05) for m in rest]
            # (2 of 2 won had weighed a snapshot 0 for good; audit 5. Unplayed: the smoothing's prior, a half: 1.0 had
            # weighed it 4 times an even one, and one game moved it ninefold; audit 11)
            total = sum(w) or 1.0
            agents += [{"name": m.name, "kind": "past", "path": m.path, "p": self.shares["past"] * (1 - f_share) * x / total}
                       for m, x in zip(rest, w)]
        model = self.win_balance.coef() if self.win_balance is not None else None
        # (--exploiter-z life: the life strategies by the player's name, the opponent's in its games: with_life_z)
        z_maps = {m.name: m.z_map for m in self.past if m.z_map}
        if self.exploiter is not None and self.exploiter_z:
            z_maps["exploiter"] = self.exploiter_z
        return {"launch": launch, "agents": agents, **({"balance": self.balance_taxes()} if self.balance else {}),
                **({"z_maps": z_maps} if z_maps else {}),
                **({"exploiter": self.exploiter_path} if self.exploiter is not None and self.exploiter_path else {}),
                **({"league_exploiters": [{"index": x.index, "path": x.path, "opponents": self.lx_opponents(x.index)}
                                          for x in self.lx]} if self.lx else {}),
                **({"win_balance": model} if model else {}),
                **({"shaping": self.shaping} if self.shaping is not None else {}),
                **({"drills": self.drills.spec()} if self.drills is not None else {})}  # (--drills: each race's stage)

    def lx_opponents(self, i: int) -> list[dict]:
        """League exploiter `i`'s opponents and their chances (PFSP, hard, by its own smoothed score against each, an
        unplayed one at a half; at least 0.05 of the weight's scale): the current learner ("main"), the main exploiter's
        newest weights, and every league member. Each with its "rate", the score used."""
        rec = self.lx[i].records
        cands = [{"name": "main", "kind": "main"}]
        if self.exploiter is not None and self.exploiter_path:
            cands.append({"name": "exploiter", "kind": "exploiter", "path": self.exploiter_path})
        cands += [{"name": m.name, "kind": "past", "path": m.path} for m in self.past]
        played = [smoothed_rate(rec[c["name"]]) if c["name"] in rec else None for c in cands]
        rates = [0.5 if r is None else r for r in played]
        w = [max(pfsp_weight(r, "hard"), 0.05) for r in rates]
        total = sum(w)
        return [{**c, "p": x / total, "rate": r} for c, r, x in zip(cands, rates, w)]

    def lx_score(self, i: int) -> float | None:
        """League exploiter `i`'s score against the league: its smoothed score against each opponent, weighted as PFSP
        draws them (the opponents it does worst against count most, unplayed ones at a half: it must beat them all);
        None before LX_MIN_GAMES games since it last joined or restarted."""
        if self.lx[i].games < LX_MIN_GAMES:
            return None
        return sum(o["p"] * o["rate"] for o in self.lx_opponents(i))

    def lx_record(self, e: dict) -> bool:
        """A league exploiter's game (its episode row: "league_exploiter", its outcome, "opponent" the one it played)
        into its records, unless an evaluation game, an earlier life's, or taxed (--win-balance: none are)."""
        i = e.get("league_exploiter")
        if i is None or not 0 <= i < len(self.lx) or e.get("eval"):
            return False
        x = self.lx[i]
        if e.get("exploiter_version", x.life) < x.life:
            return False
        if self.win_balance is not None and e.get("balance_tax"):
            return False
        x.records.setdefault(e["opponent"], Member(e["opponent"])).record(e["outcome"])
        x.games += 1
        return True

    def write(self) -> None:
        spec = self.run_dir / "league_spec.json"
        tmp = spec.with_suffix(".tmp")
        drawn = self.spec(self.real_share)
        tmp.write_text(json.dumps(drawn))
        tmp.replace(spec)
        # (a member's "weight": its chance in the agents' games as the spec draws it: PFSP over the smoothed scores with
        # its floor, the fixed members' share. pfsp_weight of the raw score had shown an unplayed snapshot at 1.0 and one
        # won 4 of 4 at 0.0, while the spec drew them at a half's weight and at the 0.05 floor: the dashboard's column
        # read as if the newest snapshot took the past's games)
        share = {a["name"]: a["p"] for a in drawn["agents"] if a.get("kind") == "past"}

        def row(m: Member) -> dict:
            p = m.win_rate()
            return {"name": m.name, "steps": m.steps, "games": m.games, "wins": m.wins, "losses": m.losses,
                    "draws": m.draws, "win_rate": p, "weight": share.get(m.name) if m.path else None,
                    "path": m.path, "recent": m.recent, **({"z_file": m.z_path} if m.z_path else {})}
        summary = {"pfsp": self.pfsp, "members": [row(m) for m in [*self.scripts.values(), *self.real.values(), *self.past]],
                   "self": row(self.self_member), "level": {f"{n}|{r}": v for (n, r), v in self.level.items()},
                   "balance": self.balance,
                   **({"win_balance": self.win_balance.summary()} if self.win_balance is not None else {}),
                   **({"drills": self.drills.summary()} if self.drills is not None else {}),
                   **({"exploiter": row(self.exploiter), "exploiter_resets": self.exploiter_resets} if self.exploiter else {})}
        if self.lx:  # (their records against members still in the league only)
            here = {"main", "exploiter", *(m.name for m in self.past)}
            for x in self.lx:
                x.records = {k: v for k, v in x.records.items() if k in here}
            summary["league_exploiters"] = [{"index": x.index, "path": x.path, "life": x.life, "games": x.games,
                                             "joins": x.joins, "resets": x.resets, "score": self.lx_score(x.index),
                                             "records": [row(m) for m in x.records.values()]} for x in self.lx]
        tmp = self.run_dir / "league.json.tmp"
        tmp.write_text(json.dumps(summary))
        tmp.replace(self.run_dir / "league.json")

    def train_keys(self) -> dict:
        out = {f"league/{n}": m.win_rate() for n, m in [*self.scripts.items(), *self.real.items()] if m.win_rate() is not None}
        if self.past_recent:  # (the newest games: each member's last 50 had let an old, rarely drawn one dominate)
            out["league/past"] = sum(self.past_recent) / len(self.past_recent)
        if self.self_member.win_rate() is not None:
            out["league/self"] = self.self_member.win_rate()
        out["league/members"] = len(self.past)
        used = {"tax": ("tax",), "delay": ("delay",)}.get(self.mode, ("handicap", "delay"))  # (the others stay put)
        for (n, r), lv in self.level.items():  # the curriculum: its levels and knobs
            short = f"{n.split(':', 1)[1]} {r}".strip()
            out[f"curriculum/{short} level"] = lv
            out.update({f"curriculum/{short} {k}": v for k, v in self.knobs(n, r).items() if k in used})
        out.update({f"balance/{k} tax": v for k, v in self.balance_taxes().items()} if self.balance else {})
        if self.win_balance is not None:  # (--win-balance: the model's weights, log-odds for a side)
            sm = self.win_balance.summary()
            out.update({f"win balance/{k}": v for k, v in sm["weights"].items()})
            out["win balance/tax"], out["win balance/games"] = sm["beta"], sm["games"]
        if self.drills is not None:  # (--drills: each attacker race's stage, 0-4, and its window's score)
            for r, k in self.drills.stage.items():
                out[f"drills/{r} stage"] = k
                if self.drills.recent[r]:
                    out[f"drills/{r} score"] = sum(self.drills.recent[r]) / len(self.drills.recent[r])
        if self.exploiter is not None:
            if self.exploiter.win_rate() is not None:
                out["league/exploiter_vs_main"] = 1.0 - self.exploiter.win_rate()  # (the exploiter's score)
            out["league/exploiter_resets"] = self.exploiter_resets
        for x in self.lx:  # (--league-exploiters)
            if (sc := self.lx_score(x.index)) is not None:
                out[f"league/lexploiter{x.index}_score"] = sc
            if "main" in x.records and x.records["main"].win_rate() is not None:
                out[f"league/lexploiter{x.index}_vs_main"] = x.records["main"].win_rate()
            out[f"league/lexploiter{x.index}_joins"] = x.joins
            out[f"league/lexploiter{x.index}_resets"] = x.resets
        if self.lx:
            out["league/lexploiter_members"] = sum(1 for m in self.past if m.name.startswith(LX_PREFIX))
        if any(m.z_map for m in self.past):  # (--exploiter-z life: the members that play their life's strategies)
            out["league/z_members"] = sum(1 for m in self.past if m.z_map)
        return out


# ---- the learner ----------------------------------------------------------------------------------

def to_device(a, device) -> torch.Tensor:
    """A host array on the device through pinned memory. From pageable memory the CUDA driver stages the
    copy itself, synchronously, holding the context's lock while the stream's earlier kernels finish: the
    inference loop in the learner's process waited ~4 ms a round on it during updates."""
    x = torch.as_tensor(a)
    if torch.device(device).type == "cuda":
        x = x.pin_memory()
    return x.to(device, non_blocking=True)


def _ladv_std(steps: list[dict]) -> float:
    """The spread of the units' own advantages over a batch (1 when there are none)."""
    parts = [s["ladv"] for s in steps if s.get("ladv") is not None and len(s["ladv"])]
    return float(np.concatenate(parts).std()) + 1e-8 if parts else 1.0


def _uadv_stats(steps: list[dict]) -> tuple[float, float]:
    """The UPGO advantages' mean and spread over a batch (0, 1 when there are none)."""
    u = np.array([s["uadv"] for s in steps if "uadv" in s], np.float32)
    return (float(u.mean()), float(u.std()) + 1e-8) if len(u) else (0.0, 1.0)


def unit_rewards(own: np.ndarray, rows: np.ndarray, events, values: dict, scale: float) -> np.ndarray:
    """Each own unit's reward of its own for the step just taken (--unit-credit; OpenAI Five's per-hero
    reward): the material it lost or regained (its value times the change of its hit points' fraction;
    buildings do not count, their hit points grow as they are built), plus the material of the enemy units
    it killed (DEATH events' killer), over the shaping's scale. `own`: the step's own unit rows (features'
    columns), `rows`: every unit after the step."""
    now = {int(r[fx.C_ID]): r for r in rows}
    out = np.zeros(len(own), np.float32)
    index = {int(u): k for k, u in enumerate(own[:, fx.C_ID].tolist())}
    for k, r in enumerate(own):
        if int(r[fx.C_FLAGS]) & fx.STRUCTURE:
            continue
        v, m = values.get(str(int(r[fx.C_TYPE])), 0), max(int(r[fx.C_MAXHP]), 1)
        after = now.get(int(r[fx.C_ID]))
        hp1 = 0 if after is None or int(after[fx.C_FLAGS]) & fx.DEAD else int(after[fx.C_HP])
        out[k] += v * (hp1 - int(r[fx.C_HP])) / m
    for e in events:
        if int(e.kind) == 1 and int(e.b) in index:  # (EventKind.DEATH: a dead, b killer, c its type)
            out[index[int(e.b)]] += values.get(str(int(e.c)), 0)
    return out / scale


def collate(steps: list[dict], device, width: int | None = None, with_labels: bool = False) -> dict:
    """A minibatch of steps as padded tensors. `width`: pad the entities to it (CUDA graphs: a few
    fixed shapes); `with_labels`: the advisor's label arrays even when no step has any."""
    B, E = len(steps), max(max(s["n"] for s in steps), width or 0)
    O = min(fx.MAX_OWN, E)
    G = len(steps[0]["glob"])
    # (the entities as the steps bring them, float16, made float32 on the device: the same numbers, half the bytes to
    # fill, pin and copy; --obs-full's 176 channels had made them ~23 MB a minibatch. Any other dtype: float32 here)
    half = all(type(s["ent"]) is np.ndarray and s["ent"].dtype == np.float16 for s in steps)
    ent = np.zeros((B, E, fx.F), np.float16 if half else np.float32)
    typ, cur = np.zeros((B, E), np.int64), np.zeros((B, E), np.int64)
    mask = np.zeros((B, E), bool)
    glob = np.zeros((B, G), np.float32)
    n_own = np.zeros(B, np.int64)
    acts = {k: np.zeros((B, O), np.int64) for k in ("order", "tgt", "bx", "by")}
    logp = np.zeros((B, O), np.float32)
    n_orders = next((len(s["avail"]) for s in steps if s.get("avail") is not None), 0)
    avail = np.ones((B, n_orders), bool) if n_orders else None
    for i, s in enumerate(steps):
        if avail is not None and s.get("avail") is not None:
            avail[i] = s["avail"]
        n, o = s["n"], s["n_own"]
        ent[i, :n], typ[i, :n], cur[i, :n], mask[i, :n], glob[i], n_own[i] = s["ent"], s["type"], s["cur"], True, s["glob"], o
        for k in acts:
            acts[k][i, :o] = s[k]
        logp[i, :o] = s["logp"]
    t = lambda a: to_device(a, device)  # noqa: E731
    labels = {}
    if with_labels or any("y_order" in s for s in steps):  # the advisor's labels (on-policy distillation; others: none)
        labels = {"y_order": np.zeros((B, O), np.int64), **{k: np.full((B, O), -1, np.int64) for k in ("y_ptr", "y_x", "y_y")}}
        has, only, teach = np.zeros(B, bool), np.zeros(B, bool), np.zeros((B, O), bool)
        for i, s in enumerate(steps):
            if "y_order" in s:
                has[i] = True
                only[i] = bool(s.get("y_only", False))
                for k in labels:
                    labels[k][i, :s["n_own"]] = s[k]
                if "y_teach" in s:  # (the heuristic teacher's units, --teach-coef)
                    teach[i, :min(len(s["y_teach"]), O)] = s["y_teach"][:O]
        labels = {**{k: t(v) for k, v in labels.items()}, "y_has": t(has), "y_only": t(only), "y_teach": t(teach),
                  "y_any": bool(has.any())}
    priv = {}
    if any("pent" in s for s in steps):  # (--opsd-coef: the privileged views, their own width; none: phas False)
        PE = _width(max(O, *(s.get("pn", 1) for s in steps)))  # (at least the batch's own units: the orders' width)
        pent = np.zeros((B, PE, fx.F), np.float32)
        ptyp, pcur = np.zeros((B, PE), np.int64), np.zeros((B, PE), np.int64)
        pmask, pglob, phas = np.zeros((B, PE), bool), np.zeros((B, G), np.float32), np.zeros(B, bool)
        for i, s in enumerate(steps):
            if "pent" in s:
                n = s["pn"]
                pent[i, :n], ptyp[i, :n], pcur[i, :n], pmask[i, :n], pglob[i], phas[i] = s["pent"], s["ptype"], s["pcur"], True, s["pglob"], True
            else:
                pmask[i, 0] = True  # (attention over nothing gives NaNs)
        priv = {"pent": to_device(pent, device), "ptype": to_device(ptyp, device), "pcur": to_device(pcur, device),
                "pmask": to_device(pmask, device), "pglob": to_device(pglob, device), "phas": to_device(phas, device)}
    ladv = None
    if any(s.get("ladv") is not None for s in steps):  # (--unit-credit: each own unit's share of the credit)
        ladv = np.zeros((B, O), np.float32)
        for i, s in enumerate(steps):
            if s.get("ladv") is not None:
                o = min(len(s["ladv"]), O)
                ladv[i, :o] = s["ladv"][:o]
    return {"ent": t(ent).float(), "type": t(typ), "cur": t(cur), "mask": t(mask), "glob": t(glob), "n_own": t(n_own), **labels, **priv,
            **({"ladv": t(ladv)} if ladv is not None else {}),
            **({"uadv": t(np.array([s.get("uadv", 0.0) for s in steps], np.float32))}  # (--upgo)
               if any("uadv" in s for s in steps) else {}),
            **({"xb": t(np.array([s.get("xb", 0.0) for s in steps], np.float32))}  # (--explore-bias: biased steps)
               if any("xb" in s for s in steps) else {}),
            **{k: t(v) for k, v in acts.items()}, "logp": t(logp), "avail": t(avail) if avail is not None else None,
            "adv": t(np.array([s["adv"] for s in steps], np.float32)),
            "ret": t(np.array([s["ret"] for s in steps], np.float32)),
            **({"ret_parts": t(np.stack([s["ret_parts"] if s.get("ret_parts") is not None else np.zeros(len(PART_NAMES), np.float32)
                                         for s in steps]))} if any(s.get("ret_parts") is not None for s in steps) else {}),
            "own": torch.arange(O, device=device)[None] < t(n_own)[:, None]}


def minibatches(sizes: np.ndarray, size: int, group: int, rng=np.random) -> list[np.ndarray]:
    """An epoch's minibatches (indices). A minibatch is padded to its widest step, and at random
    that is twice the mean (91 entities for a mean of 41: attention costs the square). So the steps,
    in random order, are cut into groups of `group` minibatches, each group sorted by entity count
    and cut into its minibatches (49 entities with 8), which then come in random order. `group` 1:
    at random."""
    order = rng.permutation(len(sizes))
    if group <= 1:
        return [order[a:a + size] for a in range(0, len(order), size)]
    out = []
    for a in range(0, len(order), size * group):
        part = order[a:a + size * group]
        part = part[np.argsort(sizes[part], kind="stable")]
        out += [part[b:b + size] for b in range(0, len(part), size)]
    return [out[i] for i in rng.permutation(len(out))]


def pieces(chunks: list[list[dict]], seq_len: int) -> list[list[dict]]:
    """The chunks (consecutive steps of one game side) cut into sequences of at most seq_len steps."""
    return [c[a:a + seq_len] for c in chunks for a in range(0, len(c), seq_len)]


def collate_seq(seqs: list[list[dict]], device, width: int | None = None, B: int | None = None, T: int | None = None,
                labels: bool = False) -> dict:
    """Sequences as collate() batches of B * T steps (T: the longest; shorter ones padded with steps
    that have no units, "valid" False), plus "seq" for evaluate(): (B, T, the first steps' states
    [B, d], no starts: a sequence stays in one game)."""
    T = max(T or 0, max(len(q) for q in seqs))
    seqs = seqs + [[] for _ in range((B or len(seqs)) - len(seqs))]  # (empty: all padding)
    B = len(seqs)
    first = next(q[0] for q in seqs if q)
    G = len(first["glob"])
    pad = {"ent": np.zeros((1, fx.F), np.float16), "type": np.zeros(1, np.int16), "cur": np.zeros(1, np.int16),
           "glob": np.zeros(G, np.float32), "n": 1, "n_own": 0, "logp": np.zeros(0, np.float32), "adv": 0.0, "ret": 0.0,
           "avail": None, **{k: np.zeros(0, np.int16) for k in ("order", "tgt", "bx", "by")}}
    flat = [q[t] if t < len(q) else pad for q in seqs for t in range(T)]
    mb = collate(flat, device, width, with_labels=labels)
    mb["valid"] = to_device(np.array([t < len(q) for q in seqs for t in range(T)], bool), device)
    d = next((len(q[0]["h"]) for q in seqs if q and q[0].get("h") is not None), None)
    h0 = None
    if d is not None:
        h0 = to_device(np.stack([q[0]["h"] if q and q[0].get("h") is not None else np.zeros(d, np.float32)
                                 for q in seqs]), device)
    mb["seq"] = (B, T, h0, None)
    return mb


def distill_loss(net: FullGameNet, ev: dict, mb: dict, autocast, teach_scale: float = 0.0,
                 norm: str = "lessons") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """On-policy distillation: the cloning loss (bc.losses: the order, then its target given the
    teacher's order) on the learner's own steps that the built-in AI advised (mb["y_has"]), from
    the PPO pass's network outputs; the share of the teacher's orders (not "none") the policy likes most; and the
    heuristic teacher's part of the loss. `norm` (--label-norm): the teacher's lessons averaged over themselves
    ("lessons": a minibatch with one carried the whole --teach-coef, ~2,500 times a PPO unit's decision, 61% of
    updates clipped; audit 11) or over the labelled steps' own units as the builder's labels ("units")."""
    own = mb["own"] & mb["y_has"][:, None]
    y = mb["y_order"]
    lp = torch.log_softmax(ev["logits"].float(), -1)
    lp_y = teach_floored(lp.gather(-1, y.unsqueeze(-1)).squeeze(-1), y)
    if TEACH_FLOOR_LESSONS is not None and "y_teach" in mb:  # (--teach-floor-orders workers: the floor on the teacher's
        # own lessons of these classes, floor_lesson_classes; a builder's label of the same order keeps its push)
        lp_y = torch.where(TEACH_FLOOR_LESSONS[0][y] & mb["y_teach"], lp_y.clamp(max=TEACH_FLOOR_LESSONS[1]), lp_y)
    every = (own & (lp_y > -1e4)).float()  # (an order the unit can't get now: none of its business)
    if "y_only" in mb:  # (--z-build-labels: those steps label only the units the builder ordered, and each
        own = own & ((y > 0) | ~mb["y_only"][:, None])  # counts as one of all the step's own units: averaged over
    ok = (own & (lp_y > -1e4)).float()                   # the labelled ones alone, a rare label pulled the policy away)
    y_x, y_y, y_f = point_parts(mb["y_x"], mb["y_y"])  # (--fine-points: the labels' bins, and their sub-cell)
    # --teach-floor-orders moves: an attack-move's lesson teaches its place alone, and only while that place's chance
    # given an attack-move is under the floor (`mv`: such a label; `ok_all`: with them). Its order is never pushed: an
    # attack-move is a common order, a floor on it holds nothing back, and with the order pushed the army gave 1.4-3.3
    # attack-moves a step (0.15 before; fgself-245..247, 0.05-0.18 against insane)
    ok_all, mv = ok, None
    if TEACH_FLOOR_PLACE is not None:
        mv = (TEACH_FLOOR_PLACE[0][y] & (y_x >= 0)).float()
        ok = ok * (1 - mv)
    # --teach-floor-orders harvest: the same for a harvest on a unit and its pointer (`hv`: such a label): which mine is
    # taught, only while that mine's chance given the harvest order is under the floor; the order never (a worker's
    # commonest order: the expansion lesson's workers must not make every worker harvest again every step)
    hv = None
    if TEACH_FLOOR_POINTER is not None:
        hv = (TEACH_FLOOR_POINTER[0][y] & (mb["y_ptr"] >= 0)).float()
        ok = ok * (1 - hv)
    denom = every.sum().clamp(min=1)
    l_order = -(lp_y * ok).sum() / denom
    # (masked means, not boolean indexing: every index or any() was a wait for the GPU)
    share = ok.sum() / denom
    with torch.no_grad():
        issued = ok * (y > 0)
        acc = ((lp[..., 1:].argmax(-1) + 1 == y) * issued).sum() / issued.sum().clamp(min=1)
    g_, u_, mask_, ent_, typ_ = ev["g"], ev["u"], mb["mask"], mb["ent"], mb.get("type")
    y_ptr, y_teach, own_units = mb["y_ptr"], mb.get("y_teach"), mb["own"]
    if "lab_idx" in mb:  # (--update-label-rows: the labelled steps alone through the target heads below. Every term from
        # here on weighs the other steps 0 (their `ok`, the floors' masks and the teacher's lessons are 0 off the labelled
        # steps), so the sums are the same, in another order; the padding indices, `lab_ok` False, weigh 0 too)
        rows, keep = mb["lab_idx"], mb["lab_ok"]

        def pick(t):
            return None if t is None else t.index_select(0, rows)
        kf = keep.float()[:, None]
        g_, u_, mask_, ent_, typ_ = pick(g_), pick(u_), pick(mask_), pick(ent_), pick(typ_)
        y, y_x, y_y, y_f, y_ptr, lp_y = pick(y), pick(y_x), pick(y_y), pick(y_f), pick(y_ptr), pick(lp_y)
        ok, ok_all = pick(ok) * kf, pick(ok_all) * kf
        mv = None if mv is None else pick(mv) * kf
        hv = None if hv is None else pick(hv) * kf
        y_teach = None if y_teach is None else pick(y_teach) & keep[:, None]
        own_units = pick(own_units) & keep[:, None]
    ptr, xl, z = net.target_logits(g_, u_, mask_, y, ent_, typ_)  # (the caller's autocast)
    yl = net.y_logits(z, y_x)
    ok_ptr, push_h = ok, None
    if hv is not None:  # (the harvest lessons whose mine is under the floor: the pointer's loss alone)
        with torch.no_grad():
            pp = torch.log_softmax(ptr.float(), -1).gather(-1, y_ptr.clamp(min=0).long().unsqueeze(-1)).squeeze(-1)
            push_h = hv * (pp < TEACH_FLOOR_POINTER[1]).float()
        ok_ptr = ok + ok_all * push_h
    l_ptr = (_masked_ce(ptr, y_ptr, pointer_label_ok(net, ptr, y_ptr, ok_ptr))  # (--order-masks 1)
             * (share if hv is None else ok_ptr.sum() / denom))  # (the pointer's own rows' share)
    ok_pt, push = ok, None
    if mv is not None:  # (the attack-move's lessons whose place is under the floor: the place's loss alone)
        with torch.no_grad():
            pl = (torch.log_softmax(xl.float(), -1).gather(-1, y_x.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                  + torch.log_softmax(yl.float(), -1).gather(-1, y_y.clamp(min=0).unsqueeze(-1)).squeeze(-1))
            push = mv * (pl < TEACH_FLOOR_PLACE[1]).float()
        ok_pt = ok + ok_all * push
    l_pt = _masked_ce(xl, y_x, ok_pt) + _masked_ce(yl, y_y, ok_pt)
    if y_f is not None and fine_head(net):  # (the sub-cell given the labels' bins)
        l_pt = l_pt + _masked_ce(net.fine_logits(z, y_x, y_y), y_f, ok_pt)
    l_pt = l_pt * (share if mv is None else ok_pt.sum() / denom)  # (the place's own rows' share)
    out = l_order + l_ptr + 0.5 * l_pt
    teach = torch.zeros((), device=out.device)
    if teach_scale and y_teach is not None:  # (the heuristic teacher's lessons: rare, their own weight, --teach-coef)
        tm = (y_teach & own_units & (lp_y > -1e4)).float()
        tm_p = tm  # (the lessons whose place is taught: all, but of the attack-move's only those under the floor)
        tm_all = tm
        if mv is not None:
            tm_p = tm * (1 - mv) + tm * push
            tm = tm * (1 - mv)
        tm_q = tm  # (the lessons whose pointer is taught: all, but of the harvest's only those under the floor)
        if hv is not None:
            tm = tm * (1 - hv)
            tm_q = tm + tm_all * push_h
        # (a lesson's place too, as the labels' l_pt: the hall at the natural, the camp's attack-move, the altar's spot,
        # the tree to chop. Without it a point lesson's order had --teach-coef and its place only --opd-coef's share
        # of l_pt, ~10-20x less: the policy learned "build a hall" and built it at home; bug finder 2026-11-10)
        # (--teach-point W: the place's weight; 0: as before 2026-11-10, the order and the pointer only)
        t_pt = torch.zeros((), device=out.device)
        if TEACH_POINT > 0:
            t_pt = _masked_ce(xl, y_x, tm_p) + _masked_ce(yl, y_y, tm_p)
            if y_f is not None and fine_head(net):
                t_pt = t_pt + _masked_ce(net.fine_logits(z, y_x, y_y), y_f, tm_p)
        if norm == "units" and (mv is not None or hv is not None):  # (the place's mean over its own lessons, `tm_p`,
            # the pointer's over `tm_q`)
            teach = (-(lp_y * tm).sum() + _masked_ce(ptr, y_ptr, pointer_label_ok(net, ptr, y_ptr, tm_q)) * tm_q.sum()
                     + TEACH_POINT * t_pt * tm_p.sum()) / denom
        elif norm == "units":
            teach = (-(lp_y * tm).sum() + (_masked_ce(ptr, y_ptr, pointer_label_ok(net, ptr, y_ptr, tm))
                     + TEACH_POINT * t_pt) * tm.sum()) / denom
        else:
            teach = (-(lp_y * tm).sum() / tm.sum().clamp(min=1)
                     + _masked_ce(ptr, y_ptr, pointer_label_ok(net, ptr, y_ptr, tm_q)) + TEACH_POINT * t_pt)
        out = out + teach_scale * teach
    return out, acc, teach.detach()


def opsd_loss(net: FullGameNet, ev: dict, mb: dict, seq) -> torch.Tensor:
    """--opsd-coef: KL(teacher || policy) over each own unit's order, the teacher the same network given the step's
    privileged view (no gradient through it; own units come first in both views), on the steps that have one."""
    with torch.no_grad():
        evt = evaluate(net, mb["pent"], mb["ptype"], mb["pcur"], mb["pmask"], mb["pglob"], mb["n_own"], mb["order"],
                       mb["tgt"].clamp(max=mb["pent"].shape[1] - 1),  # (the player's view's pointers: only the orders'
                       mb["bx"], mb["by"], mb["avail"], seq=seq)      # logits are used, but gathered within its width)
        lt = torch.log_softmax(evt["logits"].float(), -1)
    ls = torch.log_softmax(ev["logits"].float(), -1)
    kl = (lt.exp() * (lt - ls)).sum(-1)  # [N, O]
    w = mb["own"].float() * mb["phas"].float()[:, None]
    return (kl * w).sum() / w.sum().clamp(min=1)


def _masked_ce(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Cross-entropy [N, O, K] logits against labels [N, O] (-1: none) averaged over the labelled
    entries with weight > 0 (0 when there are none), with no GPU sync."""
    has = (y >= 0).float() * weight
    ce = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.clamp(min=0).flatten(), reduction="none")
    return (ce * has.flatten()).sum() / has.sum().clamp(min=1)


# the network's parts for their own noise scales (NoiseMeter): parameter name prefixes
NOISE_GROUPS = (("input", ("ent.", "type_emb.", "cur_emb.", "glob.", "priv_proj.", "tax_proj.")),
                ("memory", ("mem_",)),
                *((f"layer {i}", (f"transformer.layers.{i}.",)) for i in range(16)),
                ("order head", ("order.", "order_emb.")),
                ("target heads", ("cond.", "query.", "key.", "point_x.", "x_emb.", "point_y.", "fine_x.", "fine_y.", "point_f.")),
                ("value head", ("value_head.",)))


def noise_group(name: str) -> str:
    return next((g for g, pre in NOISE_GROUPS if name.startswith(pre)), "other")


class NoiseMeter:
    """A measurement pass's gradients (ppo_update(measure=True)) per key ("all": the whole loss; "term
    <name>": one of its terms), per weight tensor: the sum of the minibatches' squared norms and the
    sum of their gradients, plain and in Adam's metric (each gradient divided by Adam's denominator,
    sqrt(v / (1 - beta2^t)) + eps: the direction Adam steps in; the weights stay put, so the sum's
    preconditioned norm is the preconditioned sum's). parts() gives |G|^2 (the true gradient's) and
    tr(S) (one step's gradient noise) for the whole network and per part (NOISE_GROUPS): with |G_B|^2 =
    |G|^2 + tr(S)/B for a batch of B steps, the minibatches (b steps) and their mean (k*b) give
    unbiased estimates of both."""

    def __init__(self, net: FullGameNet, opt):
        named = list(net.named_parameters())
        self.params = [p for _, p in named]
        groups = [noise_group(n) for n, _ in named]
        self.groups = {g: torch.tensor([x == g for x in groups], device=self.params[0].device) for g in dict.fromkeys(groups)}
        hp = opt.param_groups[0]
        self.denom = []  # (a weight without Adam's state yet: out of Adam's metric)
        for p in self.params:
            st = opt.state.get(p, {})
            t = float(st["step"]) if "step" in st else 0.0
            self.denom.append((st["exp_avg_sq"] / (1 - hp["betas"][1] ** t)).sqrt() + hp["eps"]
                              if "exp_avg_sq" in st and t > 0 else None)
        self.adam = torch.tensor([d is not None for d in self.denom], device=self.params[0].device)
        self.acc: dict[str, list] = {}
        self.sq: dict[str, torch.Tensor] = {}
        self.sqa: dict[str, torch.Tensor] = {}
        self.k: dict[str, int] = {}

    def add(self, key: str, grads) -> None:
        if key not in self.acc:
            self.acc[key] = [torch.zeros_like(p) for p in self.params]
            self.sq[key], self.sqa[key] = (torch.zeros(len(self.params), device=self.params[0].device) for _ in range(2))
            self.k[key] = 0
        idx = [i for i, g in enumerate(grads) if g is not None]
        g = [grads[i].float() for i in idx]
        torch._foreach_add_([self.acc[key][i] for i in idx], g)
        ix = torch.tensor(idx, device=self.sq[key].device)
        self.sq[key][ix] += torch.stack(torch._foreach_norm(g)).pow(2)
        ia = [j for j, i in enumerate(idx) if self.denom[i] is not None]
        if ia:
            pre = torch._foreach_div([g[j] for j in ia], [self.denom[idx[j]] for j in ia])
            self.sqa[key][ix[ia]] += torch.stack(torch._foreach_norm(pre)).pow(2)
        self.k[key] += 1

    def parts(self, b: float) -> dict[str, tuple[float, float]]:
        """{name: (|G|^2, tr(S))}: "all" and "all adam", "group <part>" (plain), "term <name>" (plain)."""
        out = {}
        for key, acc in self.acc.items():
            k = self.k[key]
            if k < 2:
                continue
            big = torch.stack(torch._foreach_norm(acc)).pow(2) / (k * k)
            small = self.sq[key] / k
            ia = [i for i, d in enumerate(self.denom) if d is not None]
            bigA = torch.zeros_like(big)
            if ia:
                bigA[ia] = torch.stack(torch._foreach_norm(torch._foreach_div([acc[i] for i in ia],
                                                                              [self.denom[i] for i in ia]))).pow(2) / (k * k)

            def pair(sm: torch.Tensor, bg: torch.Tensor) -> tuple[float, float]:
                sm, bg = float(sm), float(bg)
                return (k * bg - sm) / (k - 1), (sm - bg) * k * b / (k - 1)
            if key == "all":
                out["all"] = pair(small.sum(), big.sum())
                out["all adam"] = pair((self.sqa[key] / k)[self.adam].sum(), bigA[self.adam].sum())
                for g, m in self.groups.items():
                    out[f"group {g}"] = pair(small[m].sum(), big[m].sum())
            else:
                out[key] = pair(small.sum(), big.sum())
        return out


class NoiseScale:
    """The gradient noise scale B_simple = tr(S) / |G|^2 (McCandlish et al. 2018, "An Empirical Model
    of Large-Batch Training", appendix A), in agent steps: the batch beyond which a larger one buys
    proportionally fewer steps (the critical batch size's estimate; OpenAI Five sized its batches by
    it). Measured every --noise-scale updates on the batch at the weights it starts from, an extra pass
    without steps (ppo_update(measure=True)): measured over the update's first epoch instead, Adam's
    steps between the minibatches made their gradients partly cancel, and |G|^2 came out < 0 in 95% of
    fgself-76's updates. The measurements' |G|^2 and tr(S) are averaged first (an exponential mean
    with its start's bias corrected), then divided: one batch's |G|^2 can be < 0. One measurement's
    |G|^2 and tr(S) vary by three orders of magnitude: the means are kept in the run (`path`, read again
    on a resume, a fork's from its parent's) over ~20 measurements; started anew at every restart over
    ~10, the scale had jumped 5,000 to 450,000 in a morning of restarts (2026-10-24)."""

    def __init__(self, decay: float = 0.95, path: Path | None = None, parent: Path | None = None):
        self.decay, self.path = decay, path
        self.mean: dict[str, list] = {}  # name -> [measurements, |G|^2's mean, tr(S)'s mean]
        for src in (path, parent):
            try:
                self.mean = {k: list(v) for k, v in json.loads(Path(src).read_text()).items()}
                break
            except (TypeError, OSError, ValueError):
                continue

    def add(self, parts: dict[str, tuple[float, float]], minibatch: int) -> dict:
        """The noise scales from a measurement's parts (NoiseMeter.parts) as train.jsonl keys: the whole
        network's (grad/noise_scale; in Adam's metric grad/noise_scale_adam), a step's signal to noise
        (grad/snr: the minibatch over the noise scale), each part's (grad/noise_group/<part>) and each
        loss term's (grad/noise_term/<term>); a scale whose |G|^2 averages <= 0 is left out (none yet)."""
        out = {}
        if "all" in parts:
            out["grad/g2"], out["grad/trace"] = parts["all"]
        for name, (g2, tr) in parts.items():
            m = self.mean.setdefault(name, [0, 0.0, 0.0])
            m[0] += 1
            m[1] = self.decay * m[1] + (1 - self.decay) * g2
            m[2] = self.decay * m[2] + (1 - self.decay) * tr
            if m[1] <= 0:
                continue
            scale = m[2] / m[1]  # (the start's bias, 1 - decay^n, is the same in both: it cancels)
            key = ("grad/noise_scale" if name == "all" else "grad/noise_scale_adam" if name == "all adam"
                   else f"grad/noise_group/{name[6:]}" if name.startswith("group ") else f"grad/noise_term/{name[5:]}")
            out[key] = scale
            if name == "all":
                out["grad/snr"] = minibatch / scale
        if self.path is not None:
            try:
                tmp = Path(self.path).with_suffix(".tmp")
                tmp.write_text(json.dumps(self.mean))
                tmp.replace(self.path)
            except OSError:
                pass
        return out


PART_NAMES = ("outcome", "shaping", "strategy")  # --reward-parts: the rewards each with its value and advantage


@torch.no_grad()
def parts_pass(net: FullGameNet, chunks: list[list[dict]], args, device) -> dict:
    """--reward-parts (GDPO, the user's idea): each reward part's advantage on its own, then normalized on its own
    and summed (args.part_weights), so one part's scale does not drown the others'. The parts' values from the
    network now (a pass over the batch, no gradient), GAE per part over each chunk; a chunk's last step without
    its game's end only bootstraps (its next state is the next chunk's): neutral. A part whose advantages spread
    less than args.part_floor times the outcome's is not blown up to the others' size (saturated: SAW's point).
    Sets each step's "adv", "ret", "ret_parts" and with UPGO "uadv" (on the sums) -> statistics."""
    K = net.config["vparts"]
    seqs = pieces(chunks, args.seq_len)
    per_mb = max(1, args.minibatch // args.seq_len)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(device.type == "cuda" and args.bf16))
    was = net.training
    net.eval()
    for a in range(0, len(seqs), per_mb):
        part = seqs[a:a + per_mb]
        mb = collate_seq(part, device, B=len(part), T=args.seq_len)
        with autocast:
            g, _ = net.encode(mb["ent"], mb["type"], mb["cur"], mb["mask"], mb["glob"])
            if net.memory:
                B, T, h0, _ = mb["seq"]
                g = net.context_seq(g.view(B, T, -1), h0)[0].reshape(B * T, -1)
            vp = net.value_parts(g, mb["glob"]).float().cpu().numpy()
        T = mb["seq"][1]  # (collate_seq's rows: each sequence padded to T steps)
        for b, q in enumerate(part):
            for t, st in enumerate(q):
                st["vp"] = vp[b * T + t]
    net.train(was)
    gamma, lam = args.gamma, args.lam
    trained, neutral = [], []
    for c in chunks:
        last = c[-1]
        n = len(c) if last["done"] else len(c) - 1
        next_v, adv = (np.zeros(K, np.float32) if last["done"] else last["vp"]), np.zeros(K, np.float32)
        for st in reversed(c[:n]):
            nonterminal = 0.0 if st["done"] else 1.0
            delta = st["rparts"] + gamma * next_v * nonterminal - st["vp"]
            adv = delta + gamma * lam * nonterminal * adv
            st["advp"], st["ret_parts"] = adv.copy(), adv + st["vp"]
            next_v = st["vp"]
        if args.upgo > 0:  # (UPGO on the sums, as Trajectory.flush)
            boot = 0.0 if last["done"] else float(last["vp"].sum())
            g_, v1, q1 = boot, boot, -np.inf
            for st in reversed(c[:n]):
                rr, v = float(st["rparts"].sum()), float(st["vp"].sum())
                G = rr if st["done"] else rr + gamma * (g_ if q1 >= v1 else v1)
                st["uadv"] = G - v
                q1 = rr + (0.0 if st["done"] else gamma * v1)
                g_, v1 = G, v
        trained += c[:n]
        if not last["done"]:
            neutral.append(last)
    A = np.stack([st["advp"] for st in trained]) if trained else np.zeros((1, K), np.float32)
    mean, std = A.mean(0), A.std(0)
    scale = np.maximum(std, args.part_floor * std[0]) + 1e-8
    w = np.asarray([float(x) for x in args.part_weights.split(",")][:K], np.float32)
    for st in trained:
        st["adv"] = float((w * (st["advp"] - mean) / scale).sum())
        st["ret"] = float(st["ret_parts"].sum())
    um = float(np.mean([st["uadv"] for st in trained])) if trained and args.upgo > 0 else 0.0
    for st in neutral:  # (the batch's mean: no push either way)
        st["adv"], st["ret_parts"], st["ret"] = 0.0, st["vp"].copy(), float(st["vp"].sum())
        if args.upgo > 0:
            st["uadv"] = um
    out = {}
    for k, name in enumerate(PART_NAMES[:K]):
        out[f"parts/{name} adv std"] = float(std[k])
        out[f"parts/{name} return"] = float(np.mean([st["ret_parts"][k] for st in trained])) if trained else 0.0
    return out


ANCHOR2: list = []  # (--ref2: a second KL anchor's network, set by main; none without it)


REF_KL_UNITS = "all"  # (--ref-kl-units: main sets it)


def nan_start(net: FullGameNet, opt) -> tuple:
    """--nan-dump: the network's state and Adam's an update starts from (copies, where they are)."""
    return {k: v.detach().clone() for k, v in net.state_dict().items()}, adam_snapshot(opt)


@torch.no_grad()
def nan_restore(net: FullGameNet, opt, start: tuple) -> None:
    """--nan-dump: the network and Adam back to nan_start's state (a parameter without a state then: none again, not the
    update's NaN moments), so the stop's checkpoint and Adam file are the last finite ones, a resume's start."""
    net.load_state_dict(start[0])
    adam_restore(opt, start[1])
    for q, saved in zip([q for g in opt.param_groups for q in g["params"]], start[1]):
        if not saved:
            opt.state.pop(q, None)


def non_finite(stats: dict) -> list[str]:
    """An update's losses and gradient norm that came out NaN or infinite."""
    return [k for k, v in stats.items()
            if (k.startswith("loss/") or k == "grad_norm") and isinstance(v, float) and not math.isfinite(v)]


def save_nan_dump(path: Path, start: tuple, net: FullGameNet, ref: FullGameNet | None, vocab: dict, args, chunks: list,
                  warmup: bool, update: int, stats: dict) -> Path:
    """--nan-dump: a non-finite update's batch (its chunks, as the update took them) and what it started from (nan_start;
    the anchor's weights), its flags and statistics: scripts/nan_replay.py replays it minibatch by minibatch."""
    def cpu(v):
        return v.detach().cpu() if torch.is_tensor(v) else v
    model, adam = start
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": {k: cpu(v) for k, v in model.items()}, "config": dict(net.config), "vocab": vocab,
                "adam": [{k: cpu(v) for k, v in st.items()} for st in adam],
                "ref": ({"model": {k: cpu(v) for k, v in ref.state_dict().items()}, "config": dict(ref.config)}
                        if ref is not None else None),
                "chunks": [list(c) for c in chunks], "warmup": bool(warmup), "update": int(update), "stats": dict(stats),
                "args": dict(vars(args))}, tmp)
    tmp.replace(path)
    return path


def label_floors(args, vocab: dict, device) -> None:
    """The label losses' floors (--teach-floor, --teach-floor-orders, --teach-floor-place, --teach-floor-pointer) in the
    run's vocabulary, into the module's globals distill_loss reads (main sets them; scripts/nan_replay.py as main)."""
    global TEACH_FLOOR, TEACH_FLOOR_LESSONS, TEACH_FLOOR_PLACE, TEACH_FLOOR_POINTER
    TEACH_FLOOR = None
    if args.teach_floor > 0:  # (--teach-floor: the classes floored, in the run's vocabulary)
        TEACH_FLOOR = (floor_classes(vocab, tuple(g for g in args.teach_floor_orders.split(",") if g)).to(device),
                       math.log(args.teach_floor))
        print(f"--teach-floor {args.teach_floor}: {int(TEACH_FLOOR[0].sum())} order classes' labels capped", flush=True)
    TEACH_FLOOR_LESSONS = None
    if args.teach_floor > 0:  # (--teach-floor-orders workers: floored on the teacher's own lessons only)
        lm = floor_lesson_classes(vocab, tuple(g for g in args.teach_floor_orders.split(",") if g))
        if lm is not None:
            TEACH_FLOOR_LESSONS = (lm.to(device), math.log(args.teach_floor))
            print(f"--teach-floor-orders workers: the teacher's lessons of {int(lm.sum())} train orders capped at "
                  f"{args.teach_floor}", flush=True)
    TEACH_FLOOR_PLACE = None
    if args.teach_floor > 0 or args.teach_floor_place > 0:  # (--teach-floor-orders moves: the attack-move's lessons
        # floored with their place; with --teach-floor-place alone too: at --teach-floor 0 it had been ignored and the
        # attack-move's lessons pushed without a limit, as before the flag; no run had that pair; bug finder 11)
        pm = floor_place_classes(vocab, tuple(g for g in args.teach_floor_orders.split(",") if g))
        if pm is not None:
            place = args.teach_floor_place or args.teach_floor
            TEACH_FLOOR_PLACE = (pm.to(device), math.log(place))
            print(f"--teach-floor-orders moves: the attack-move's lessons teach their place alone, under {place}", flush=True)
    TEACH_FLOOR_POINTER = None
    if args.teach_floor > 0 or args.teach_floor_place > 0 or args.teach_floor_pointer > 0:  # (--teach-floor-orders harvest)
        hm = floor_pointer_classes(vocab, tuple(g for g in args.teach_floor_orders.split(",") if g))
        if hm is not None:
            pointer = args.teach_floor_pointer or args.teach_floor_place or args.teach_floor
            TEACH_FLOOR_POINTER = (hm.to(device), math.log(pointer))
            print(f"--teach-floor-orders harvest: a harvest lesson teaches its mine alone, under {pointer}", flush=True)


def anchor_units(ent, own):
    """--ref-kl-units macro: `own` [N, O] kept only for the units that are workers or buildings (their features' flag
    channels): the anchor's KL then pulls on production and economy alone, the army and the heroes free (the anchor
    probe, 2026-11-24: 73% of the term was on army units and heroes, the anchor's known value on macro). "all": `own`."""
    if REF_KL_UNITS == "all":
        return own
    from . import ordermasks as om
    O = own.shape[1]
    w = ((ent[:, :O, om.CH_STRUCT] > 0.5) | (ent[:, :O, om.CH_WORKER] > 0.5)).to(own.dtype)
    return own * w


def anchor_seq(ref, seq):
    """An anchor's memory sequence for evaluate: the trajectory's (B, T, h0, starts), its h0 (the current network's memory
    state at the sequence's start) only when the anchor's memory is as wide; a wider network over a d-192 anchor
    (fgself-285, d 384: the update failed on a 192 x 384 broadcast) has the anchor's memory start each sequence from
    zero instead. None for an anchor without memory."""
    if seq is None or not getattr(ref, "memory", False):
        return None
    B, T, h0, starts = seq
    if h0 is not None and h0.shape[-1] != ref.d:
        h0 = None
    return (B, T, h0, starts)


def second_anchor_kl(ev: dict, b: dict, own, n_units, seq, args):
    """--ref2: the KL term towards the second anchor (--ref2-kl-mode), per unit summed over the units as the first
    anchor's; None without one."""
    if not ANCHOR2 or getattr(args, "ref2_kl", 0.0) <= 0:
        return None
    r2 = ANCHOR2[0]
    with torch.no_grad():
        ev2 = evaluate(r2, b["ent"], b["type"], b["cur"], b["mask"], b["glob"], b["n_own"], b["order"], b["tgt"], b["bx"],
                       b["by"], b.get("avail"), seq=anchor_seq(r2, seq))
    return (anchor_kl(ev, ev2, args.ref2_kl_mode) * own).sum() / n_units


def belief_shares(args, update: int, belief_from: int, *nets) -> None:
    """--belief: each trained network's share of the head's gradient its trunk gets (belief_trunk, in place: the
    update's CUDA graphs read it), 0 in this launch's warm-up (updates before `belief_from`), then --belief-trunk:
    the learner's, the main exploiter's and the league exploiters' slot (bug finder 17: the slot, a copy of the learner
    made at the launch, had kept the buffer's 1 for good, no warm-up and ten times the trunk's share). None and
    networks without the head: skipped."""
    share = args.belief_trunk if update >= belief_from and args.belief > 0 else 0.0
    for m in nets:
        if m is not None and getattr(m, "belief", 0):
            m.belief_trunk.fill_(share)


def belief_loss(net: FullGameNet, ev: dict, glob: torch.Tensor, valid: torch.Tensor | None = None) -> tuple:
    """--belief: the head's mean squared error on the privileged block's hidden part (features.BELIEF_SLICES: the
    opponent's resources and its side's units) over the steps with units, and its explained variance in the batch (1 -
    the error over the labels' variance; static shapes, no syncs): (the loss, the statistics). The labels through asinh:
    the block's scales are ~0-1 early, but a banked 8,000 gold is 8 and a late army's hit points 5-10, and on the raw
    numbers one late game's batch had 17x the loss of the one before and the head's gradient alone passed the clip
    (fgself-289's first launch: grad_norm 1.15 against 0.14)."""
    p = glob[..., glob.shape[-1] - net.priv:].float()
    y = torch.asinh(torch.cat([p[..., a:b] for a, b in fx.BELIEF_SLICES], -1))
    se = (ev["belief"].float() - y) ** 2
    w = valid.float()[:, None] if valid is not None else torch.ones_like(se[:, :1])
    n = w.sum().clamp(min=1)
    loss = (se * w).sum() / n / se.shape[-1]
    mean = (y * w).sum(0) / n
    var = (((y - mean) ** 2) * w).sum() / n
    with torch.no_grad():
        explained = 1 - (se * w).sum() / n / var.clamp(min=1e-8)
    return loss, {"belief/loss": loss.detach(), "belief/ev": explained}


def bins_value_loss(net: FullGameNet, ev: dict, ret: torch.Tensor, valid: torch.Tensor | None = None) -> tuple:
    """--value-bins: the value's loss, HL-Gauss's cross-entropy (model.value_ce) mean over the steps (`valid` [N]: the
    padding steps out) -> (the loss, its statistics: "value/mse" the expectation's squared error, as loss/value was
    without bins; "value/width" the histograms' spread, the returns' units: near a Gaussian of this width the
    cross-entropy pulls on the trunk as a squared error times 1 / width^2; "value/clipped" the returns outside the bins'
    span, which the target clips). No host syncs: the CUDA-graph update calls it."""
    lg = ev["vlogits"]
    ce = value_ce(net, lg, ret)
    with torch.no_grad():
        y = ret.float() if ret.dim() == lg.dim() - 1 else ret.float().unsqueeze(-1)  # [N, parts]
        p = torch.softmax(lg.float(), -1)
        c = net.value_centers
        m = (p * c).sum(-1)
        width = ((p * c * c).sum(-1) - m * m).clamp(min=0).sqrt().mean(-1)
        se = ((m - y) ** 2).sum(-1)
        clipped = ((y < net.value_edges[0]) | (y > net.value_edges[-1])).float().mean(-1)
    if valid is None:
        return ce.mean(), {"value/mse": 0.5 * se.mean(), "value/width": width.mean(), "value/clipped": clipped.mean()}
    n = valid.sum().clamp(min=1)
    mean = lambda x: (x * valid).sum() / n  # noqa: E731
    return mean(ce), {"value/mse": 0.5 * mean(se), "value/width": mean(width), "value/clipped": mean(clipped)}


def explore_counts(ratio: torch.Tensor, own: torch.Tensor, xb: torch.Tensor, clip: float) -> dict:
    """--explore-bias: a minibatch's own units in biased games' steps (xb [N]: 1 such a step), those whose ratio
    pi_theta / pi_biased is outside the clip range and those under it, and all its own units: sums (explore_stats makes
    the update's shares of them; a mean of the minibatches' sums over another such mean is their sums' share)."""
    u = own * xb[:, None]
    return {"explore/units_n": u.sum(), "explore/clip_n": (((ratio - 1).abs() > clip).float() * u).sum(),
            "explore/low_n": ((ratio < 1 - clip).float() * u).sum(), "explore/own_n": own.sum()}


def explore_stats(stats: dict) -> dict:
    """An update's statistics with explore_counts' sums made train.jsonl's shares, in place: explore/unit_share (the
    biased units of all), explore/clipfrac (of the biased units, the ratio outside the clip range: no gradient on the
    clipped side) and explore/clip_low (of them, under 1 - clip); the last two only with biased units in the batch."""
    n = stats.pop("explore/units_n", None)
    if n is None:
        return stats
    clipped, low, own = stats.pop("explore/clip_n", 0.0), stats.pop("explore/low_n", 0.0), stats.pop("explore/own_n", 0.0)
    stats["explore/unit_share"] = float(n) / max(float(own), 1e-9)
    if n > 0:
        stats["explore/clipfrac"] = float(clipped) / float(n)
        stats["explore/clip_low"] = float(low) / float(n)
    return stats


def ppo_update(net: FullGameNet, ref: FullGameNet | None, opt, steps: list[dict], args, warmup: bool, device,
               chunks: list[list[dict]] | None = None, bc_iter=None, measure: bool = False, terms: bool = False) -> dict:
    """PPO epochs over the steps; for a network with memory over sequences cut from `chunks` (the
    actors' pieces of trajectories, in order), from the states the actors had. `bc_iter`: batches
    of demonstrations (bc.Steps) whose cloning loss joins each minibatch's, times args.bc_coef.
    `measure`: one pass and no steps, only the gradient noise's parts at these weights (NoiseMeter.parts;
    `terms`: also each loss term's, a backward pass each)."""
    advs = np.array([s["adv"] for s in steps], np.float32)
    mean, std = float(advs.mean()), float(advs.std()) + 1e-8
    lstd = _ladv_std(steps)
    umean, ustd = _uadv_stats(steps)
    if getattr(args, "opd_coef", 0.0) > 0:  # the advisor's orders become orders the unit type can get (as cloning's do)
        typ_y = [(s["type"][:s["n_own"]], s["y_order"]) for s in steps if "y_order" in s]
        if typ_y:
            ty = torch.from_numpy(np.concatenate([a for a, _ in typ_y]).astype(np.int64))
            yy = torch.from_numpy(np.concatenate([b for _, b in typ_y]).astype(np.int64))
            keep = yy > 0
            net.allowed[ty[keep].to(net.allowed.device), yy[keep].to(net.allowed.device)] = True
    if ref is not None:  # the orders each unit type can get: the cloning loss adds the demonstrations' (a
        # pair only the learner allowed had the clone's logit at -1e9: a KL of 96 and a gradient norm
        # of 726 in one of fgself-11's first updates)
        ref.allowed.copy_(net.allowed)
    for r2 in ANCHOR2:  # (--ref2: the second anchor too, as GraphedUpdate's batch does: the labels' new pairs had stayed
        r2.allowed.copy_(net.allowed)  # -1e9 there in this path, the exploiters' and the noise meter's)
    stats: dict[str, list[torch.Tensor]] = {}  # (kept on the GPU until the end: a float() each was a wait for it)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(device.type == "cuda" and args.bf16))
    net.train()
    seqs = pieces(chunks, args.seq_len) if net.memory else None
    per_mb = max(1, args.minibatch // args.seq_len)
    sizes = np.array([s["n"] for s in steps])
    params = list(net.parameters())
    meter = NoiseMeter(net, opt) if measure else None
    for epoch in range(1 if measure else args.epochs):
        if seqs is None:
            batches = (collate([steps[i] for i in idx], device)
                       for idx in minibatches(sizes, args.minibatch, args.pad_groups))
        else:  # (sequences of similar widths together too: a sequence pads to its minibatch's widest step)
            widths = np.array([max(s["n"] for s in q) for q in seqs])
            batches = (collate_seq([seqs[i] for i in idx], device) for idx in minibatches(widths, per_mb, args.pad_groups))
        for mb in batches:
            seq = mb.get("seq")
            # every forward pass of the minibatch in one autocast region: bf16 matmuls (the losses and
            # log-probabilities in fp32), and a weight cast to bf16 once, not once per pass
            autocast.__enter__()  # (left before the backward pass, below)
            ev = evaluate(net, mb["ent"], mb["type"], mb["cur"], mb["mask"], mb["glob"], mb["n_own"],
                          mb["order"], mb["tgt"], mb["bx"], mb["by"], mb["avail"], seq=seq)
            ev["value"] = ev["value"].float()
            own = mb["own"].float()
            n_units = own.sum().clamp(min=1)
            adv = ((mb["adv"] - mean) / std)[:, None]
            if "ladv" in mb and getattr(args, "unit_credit", 0.0) > 0:  # (each unit's own share: --unit-credit)
                adv = adv + args.unit_credit * mb["ladv"] / lstd
            if "uadv" in mb and getattr(args, "upgo", 0.0) > 0:  # (UPGO's share: --upgo)
                adv = adv + args.upgo * ((mb["uadv"] - umean) / ustd)[:, None]
            log_ratio = (ev["logp"] - mb["logp"]) * own
            ratio = log_ratio.exp()
            pg = -(torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv) * own).sum() / n_units
            vstats = {}
            if "vlogits" in ev:  # (--value-bins: HL-Gauss's cross-entropy; the value itself, as above, its expectation)
                v_loss, vstats = bins_value_loss(net, ev, mb["ret_parts"] if "ret_parts" in mb and "vparts" in ev
                                                 else mb["ret"], mb["valid"].float() if "valid" in mb else None)
            else:
                se = (((ev["vparts"].float() - mb["ret_parts"]) ** 2).sum(-1) if "ret_parts" in mb and "vparts" in ev
                      else (ev["value"] - mb["ret"]) ** 2)  # (--reward-parts: each part's value its own return)
                if "valid" in mb:  # (the padding steps: no units, no value target)
                    valid = mb["valid"].float()
                    v_loss = 0.5 * (se * valid).sum() / valid.sum()
                else:
                    v_loss = 0.5 * se.mean()
            entropy = (ev["entropy"] * own).sum() / n_units
            loss = args.vf_coef * v_loss - args.ent_coef * entropy
            l_belief = None
            if "belief" in ev and getattr(args, "belief", 0.0) > 0:  # (--belief: in the value's warm-up too)
                l_belief, bstats = belief_loss(net, ev, mb["glob"], mb.get("valid"))
                loss = loss + args.belief * l_belief
                vstats = {**vstats, **bstats}
            if not warmup:
                loss = loss + pg
            ref_kl = torch.zeros((), device=device)
            if ref is not None and args.ref_kl > 0:
                with torch.no_grad():
                    ev_ref = evaluate(ref, mb["ent"], mb["type"], mb["cur"], mb["mask"], mb["glob"], mb["n_own"],
                                      mb["order"], mb["tgt"], mb["bx"], mb["by"], mb["avail"],
                                      seq=anchor_seq(ref, seq))
                kl = anchor_kl(ev, ev_ref, getattr(args, "ref_kl_mode", "reverse"))
                ref_kl = (kl * anchor_units(mb["ent"], own)).sum() / n_units  # (--ref-kl-units)
                # also while the value warms up: it shares the network's trunk, so training it alone
                # moved the policy too (the KL to the clone doubled in the first five updates)
                loss = loss + args.ref_kl * ref_kl
            ref2_kl = second_anchor_kl(ev, mb, own, n_units, seq, args)
            if ref2_kl is not None:
                loss = loss + args.ref2_kl * ref2_kl
                stats.setdefault("loss/ref2_kl", []).append(ref2_kl.detach())
            if getattr(args, "opsd_coef", 0.0) > 0 and "pent" in mb:  # (self-distillation, privileged information)
                l_opsd = opsd_loss(net, ev, mb, seq)
                loss = loss + args.opsd_coef * l_opsd
                stats.setdefault("loss/opsd", []).append(l_opsd.detach())
            if getattr(args, "opd_coef", 0.0) > 0 and mb.get("y_any"):
                l_opd, opd_acc, l_teach = distill_loss(net, ev, mb, autocast, getattr(args, "teach_coef", 0.0) / args.opd_coef,
                                                       getattr(args, "label_norm", "lessons"))
                loss = loss + args.opd_coef * getattr(args, "label_w", 1.0) * l_opd  # (label_weight: none in the warm-up)
                stats.setdefault("loss/opd", []).append(l_opd.detach())
                stats.setdefault("loss/teach", []).append(l_teach)
                stats.setdefault("opd/acc", []).append(opd_acc)
                stats.setdefault("opd/steps", []).append(mb["y_has"].float().mean())
            if bc_iter is not None and args.bc_coef > 0:  # DAgger's labels as an auxiliary loss (not a fine-tune:
                from .bc import losses as bc_losses  # cloning afterwards overwrote what RL had learned)
                l_bc, _ = bc_losses(net, next(bc_iter), device, None, value_coef=0.0, stats=False)
                loss = loss + args.bc_coef * l_bc
                stats.setdefault("loss/bc", []).append(l_bc.detach())
            autocast.__exit__(None, None, None)
            if meter is not None:  # (the gradients at these weights, unclipped; no step)
                if terms:  # each term's, and the whole loss's as their sum
                    named = {"value": args.vf_coef * v_loss}
                    if not warmup:
                        named["policy"] = pg
                    if ref is not None and args.ref_kl > 0:
                        named["kl"] = args.ref_kl * ref_kl
                    if ref2_kl is not None:
                        named["kl2"] = args.ref2_kl * ref2_kl
                    if l_belief is not None:
                        named["belief"] = args.belief * l_belief
                    if args.ent_coef or getattr(args, "opd_coef", 0.0) > 0 or (bc_iter is not None and args.bc_coef > 0):
                        named["other"] = loss - sum(named.values())
                    grads = {n: torch.autograd.grad(v, params, retain_graph=True, allow_unused=True) for n, v in named.items()}
                    for n, g in grads.items():
                        meter.add(f"term {n}", g)
                    whole = [None if all(g[i] is None for g in grads.values()) else
                             sum(g[i] for g in grads.values() if g[i] is not None) for i in range(len(params))]
                else:
                    whole = torch.autograd.grad(loss, params, allow_unused=True)
                meter.add("all", whole)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
            opt.step()
            with torch.no_grad():
                approx_kl = (((ratio - 1) - log_ratio) * own).sum() / n_units
                clipfrac = (((ratio - 1).abs() > args.clip).float() * own).sum() / n_units
                xstats = explore_counts(ratio, own, mb["xb"], args.clip) if "xb" in mb else {}  # (--explore-bias)
            for k, v in (("loss/policy", pg), ("loss/value", v_loss), ("loss/entropy", entropy), ("loss/kl", approx_kl),
                         ("loss/clipfrac", clipfrac), ("loss/ref_kl", ref_kl), ("grad_norm", gn), *vstats.items(),
                         *xstats.items()):
                stats.setdefault(k, []).append(v.detach())
    net.eval()
    if meter is not None:
        return meter.parts(len(steps) / max(1, meter.k.get("all", 1)))
    return explore_stats({k: float(torch.stack(v).float().mean()) for k, v in stats.items()})


RESUME_TRIES = 3  # the target builder's resume of a stalled frame, at most this often a frame
EVAL_PER_LAUNCH = 2  # an evaluation launch's games at most (--games-per-process is the training games')
WIDTHS = (32, 48, 64, 96, 128, fx.MAX_ENT)  # the padded entity counts the update's CUDA graphs are captured for


def _width(n: int, widths: tuple = WIDTHS) -> int:
    return next(w for w in widths if w >= n)


def update_widths(text: str) -> tuple:
    """--update-widths: the padded entity counts, sorted, up to fx.MAX_ENT always (empty: WIDTHS)."""
    given = {int(x) for x in str(text or "").split(",") if x.strip()}
    if any(w < 1 or w > fx.MAX_ENT for w in given):
        raise ValueError(f"--update-widths {text}: each from 1 to {fx.MAX_ENT}")
    return tuple(sorted(given | {fx.MAX_ENT})) if given else WIDTHS


class _WholeLoss(torch.nn.Module):
    """GraphedUpdate._loss as a module over the network's parameters, for torch.func.functional_call: it swaps them
    in the module tree, and _loss reads the same network objects (their buffers stay the real ones: --update-grad-fuse)."""

    def __init__(self, net: FullGameNet, loss):
        super().__init__()
        self.net, self.loss = net, loss

    def forward(self, s: dict, b: dict | None) -> tuple:
        return self.loss(s, b)


class Intake:
    """The actors' queue as the learner's collect loop reads it: get() gives the messages in the order they arrived.
    With --learner-intake (`ahead`), fill() reads messages ahead while the update would otherwise sleep (its pauses,
    --update-pause-ms; with 2 also its waits for the GPU): get() then gives those first, and the collect loop handles
    each as before, in the same order, so the batches are the same. Reading ahead stops while the messages waiting
    hold a batch's steps (the queue's own bound then holds the actors back, as before).

    Why: the learner's cycle was strictly sequential, collect (~0.43 s in fgself-195) then update (~1.1 s), and out_q
    holds at most a batch's messages (batch_steps // chunk), so during the update the actors' puts blocked once it was
    full and the collect loop then received and unpickled ~100 MB (~0.26 s) and waited for the rest. Here the update's
    idle moments receive and unpickle, and the actors' puts keep going."""

    def __init__(self, q, batch_steps: int, ahead: int = 0):
        self.q, self.limit, self.ahead = q, int(batch_steps), int(ahead)
        self.pending: deque = deque()
        self.steps = 0  # (the trajectory steps in the messages read ahead, not yet taken)
        self.read = 0  # (messages read ahead since the last stats())
        self.read_steps = 0
        self.seconds = 0.0  # (spent reading them)
        # (a read ahead that failed: the queue's error, raised by get() after the messages read before it, where the
        # collect loop had met it. Raised inside the update it had read as a CUDA-graph failure: the batch's minibatches
        # applied so far, then the eager update again over the same batch, and the graphs gone for the run)
        self.error: BaseException | None = None

    @staticmethod
    def _steps(msg) -> int:
        steps = msg.get("steps") if isinstance(msg, dict) else None
        return len(steps) if steps is not None else 0

    def get(self, timeout: float):
        """The next message: one read ahead, else from the queue (queue.Empty after `timeout`)."""
        if self.pending:
            msg = self.pending.popleft()
            self.steps -= self._steps(msg)
            return msg
        if self.error is not None:
            e, self.error = self.error, None
            raise e
        return self.q.get(timeout=timeout)

    def fill(self, seconds: float, wait: bool = False) -> None:
        """For `seconds`: messages read ahead (while those waiting hold less than a batch's steps), the rest of the
        time asleep. `wait` (the update waiting for the GPU): back as soon as one message is read (the caller polls the
        GPU between); none read, asleep for the rest as well (no spinning once a batch waits)."""
        end = time.monotonic() + seconds
        while self.ahead and self.steps < self.limit and self.error is None:
            left = end - time.monotonic()
            if left <= 0:
                return
            t = time.monotonic()
            try:
                msg = self.q.get(timeout=left)
            except queue.Empty:
                break
            except Exception as e:  # noqa: BLE001 (the queue's: the collect loop's to meet, get())
                self.error = e
                break
            self.pending.append(msg)
            n = self._steps(msg)
            self.steps += n
            self.read += 1
            self.read_steps += n
            self.seconds += time.monotonic() - t
            if wait:
                return
        left = end - time.monotonic()
        if left > 0:
            time.sleep(left)

    def stats(self) -> dict:
        """The reading ahead since the last call (train.jsonl's intake/ keys): messages, their steps, seconds spent;
        and the steps waiting now (read ahead for the next batch)."""
        out = {"intake/messages": self.read, "intake/steps": self.read_steps, "intake/seconds": round(self.seconds, 3),
               "intake/waiting_steps": self.steps}
        self.read = self.read_steps = 0
        self.seconds = 0.0
        return out


def with_label_rows(mb: dict, seqs: list[list[dict]], B: int, T: int, K: int, device) -> bool:
    """--update-label-rows K: the minibatch's labelled steps' rows (collate_seq's: sequence-major, B sequences of T)
    as mb["lab_idx"] [K] (the rest padded with 0) and mb["lab_ok"] [K] (which are real), when at most K have labels;
    distill_loss then runs the labels' target heads on those rows alone. More: nothing added (the whole minibatch, as
    before) -> whether added."""
    seqs = list(seqs) + [[]] * (B - len(seqs))
    rows = np.flatnonzero([t < len(q) and "y_order" in q[t] for q in seqs for t in range(T)])
    if len(rows) > K:
        return False
    mb["lab_idx"] = to_device(np.pad(rows, (0, K - len(rows))).astype(np.int64), device)
    mb["lab_ok"] = to_device(np.arange(K) < len(rows), device)
    return True


class GraphedUpdate:
    """The update's minibatch step (every forward pass, the losses, the backward pass, the gradient's
    clip and Adam's step) as CUDA graphs, one per shape: the minibatch's entities padded to WIDTHS,
    the cloning batch's alike. A replay is a few launches where eager PyTorch made ~2,000: the update
    was bound by its own Python (3.7 s for 8,192 steps alone, ~10 s next to the games, with 1.8 s of
    kernels). The same losses as ppo_update: padding steps and entities are masked out (only dropout
    draws other numbers). Needs a network with memory (sequences), CUDA, and Adam(capturable=True)."""

    def __init__(self, net: FullGameNet, ref: FullGameNet | None, opt, args, device, share: "GraphedUpdate | None" = None):
        """`share` (--graph-pools 1): another updater whose memory pool and capture stream this one's graphs use (the
        exploiters' updaters the main one's): their replays are serialized, all from the learner's thread on its
        stream, so one graph's intermediates may lie where another's were. Each with its own (as before) the exploiter's
        first capture needed a second full set of the widest minibatch's activations (fgself-284's OOMs)."""
        self.net, self.ref, self.opt, self.args, self.device = net, ref, opt, args, device
        self.graphs: dict[tuple, tuple] = {}
        # --learner-intake: Intake.fill, called in the update's pauses instead of sleeping (idle_waits: and while it
        # waits for the GPU before them); None: sleep as before
        self.idle: Callable | None = None
        self.idle_waits = False
        self._done_event = None
        cuda = device.type == "cuda"  # (on the CPU only _backward and _step are of use: tests)
        self.share = share
        self.pools = int(getattr(args, "graph_pools", 1) or 0)
        self.pool = share.pool if share is not None else torch.cuda.graph_pool_handle() if cuda else None
        self.mgraphs: dict[tuple, tuple] = {}  # (the noise measurement's: GraphedUpdate.measure)
        # (--graph-pools 1: the update's pool too. Its gradients, kept by its graphs, stay put; what else it holds is
        # a replay's own, read before any other graph runs: measure reads each replay's gradients at once)
        self.mpool = self.pool if self.pools else torch.cuda.graph_pool_handle() if cuda else None
        self._own: torch.cuda.Stream | None = None  # (its graphs' capture stream: capture_stream)
        self.widths = update_widths(getattr(args, "update_widths", ""))  # (--update-widths)
        self.mean = torch.zeros((), device=device)
        self.std = torch.ones((), device=device)
        self.pg_coef = torch.ones((), device=device)
        self.label_coef = torch.ones((), device=device)  # (the labels' weight this update: label_weight)
        self.lstd = torch.ones((), device=device)  # (the units' own advantages' spread: --unit-credit)
        self.umean, self.ustd = torch.zeros((), device=device), torch.ones((), device=device)  # (--upgo)
        self._losses = self._loss
        mode = getattr(args, "update_fuse", "") or ""
        if mode:  # --update-fuse: the forward passes and the losses compiled (inductor: fused kernels; max-autotune:
            import torch._dynamo.config as dc  # its matrix multiplies tuned too) before the step's graph is captured,
            for k in ("cache_size_limit", "recompile_limit"):  # as the inference server's calls (a compiled function
                if hasattr(dc, k):  # per shape: the entity widths, with the labels' keys or not)
                    setattr(dc, k, max(getattr(dc, k), 64))
            self._losses = torch.compile(self._loss, mode=mode, dynamic=False)
        # --update-grad-fuse: the gradients computed inside one compiled function with the forward passes and the
        # losses. (Without it the backward is compiled too, but apart: torch.compile's AOTAutograd cuts the traced
        # forward and backward in two, and loss.backward() runs the second through its CompiledFunctionBackward node;
        # here both are one program, nothing kept for a later backward.) Over detached weights: AOTAutograd then has
        # no differentiation of its own to do (the anchor's likewise). Without --update-fuse: eager (the tests).
        self._grads, self._unused = None, set()
        self._named = [("net." + n, p) for n, p in net.named_parameters()]
        if getattr(args, "update_grad_fuse", 0):
            from torch.func import functional_call, grad_and_value
            whole = _WholeLoss(net, self._loss)
            fn = grad_and_value(lambda params, s, b: functional_call(whole, params, (s, b)), has_aux=True)
            self._grads = torch.compile(fn, mode=mode, dynamic=False) if mode else fn
            if ref is not None:
                ref.requires_grad_(False)

    def _backward(self, s: dict, b: dict | None) -> dict:
        """The forward passes, the losses and the gradients into the weights' .grad: the statistics."""
        if self._grads is None:
            loss, out = self._losses(s, b)
            loss.backward()
            return out
        grads, (_, out) = self._grads({n: p.detach() for n, p in self._named}, s, b)
        for n, p in self._named:  # (as backward's: None for a weight the loss doesn't reach, which Adam then leaves
            p.grad = None if n in self._unused else grads[n]  # alone; torch.func's zeros would move it by its momentum)
        return out

    def _find_unused(self, s: dict, b: dict | None) -> None:
        """--update-grad-fuse: the weights this shape's loss doesn't reach (one eager pass before its capture)."""
        if self._grads is not None:
            loss, _ = self._loss(s, b)
            got = torch.autograd.grad(loss, [p for _, p in self._named], allow_unused=True)
            self._unused = {n for (n, _), g in zip(self._named, got) if g is None}

    def _step(self, s: dict, b: dict | None) -> dict:
        """One minibatch's step on the static inputs `s` (and the cloning batch `b`): no GPU syncs."""
        out = self._backward(s, b)
        out["grad_norm"] = torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.args.max_grad_norm, foreach=True)
        self.opt.step()
        return out

    def _loss(self, s: dict, b: dict | None) -> tuple:
        """The step's forward passes and losses: (the loss, the statistics)."""
        net, ref, args = self.net, self.ref, self.args
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=bool(args.bf16), cache_enabled=False):
            seq = (s["B"], s["T"], s["h0"], None)
            ev = evaluate(net, s["ent"], s["type"], s["cur"], s["mask"], s["glob"], s["n_own"],
                          s["order"], s["tgt"], s["bx"], s["by"], s.get("avail"), seq=seq)
            value = ev["value"].float()
            own = s["own"].float()
            n_units = own.sum().clamp(min=1)
            adv = ((s["adv"] - self.mean) / self.std)[:, None]
            if "ladv" in s and getattr(args, "unit_credit", 0.0) > 0:  # (each unit's own share: --unit-credit)
                adv = adv + args.unit_credit * s["ladv"] / self.lstd
            if "uadv" in s and getattr(args, "upgo", 0.0) > 0:  # (UPGO's share: --upgo)
                adv = adv + args.upgo * ((s["uadv"] - self.umean) / self.ustd)[:, None]
            log_ratio = (ev["logp"] - s["logp"]) * own
            ratio = log_ratio.exp()
            pg = -(torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv) * own).sum() / n_units
            valid = s["valid"].float()
            vstats = {}
            if "vlogits" in ev:  # (--value-bins: HL-Gauss's cross-entropy; static shapes, no syncs)
                v_loss, vstats = bins_value_loss(net, ev, s["ret_parts"] if "ret_parts" in s and "vparts" in ev
                                                 else s["ret"], valid)
            else:
                se = (((ev["vparts"].float() - s["ret_parts"]) ** 2).sum(-1) if "ret_parts" in s and "vparts" in ev
                      else (value - s["ret"]) ** 2)  # (--reward-parts: each part's value its own return)
                v_loss = 0.5 * (se * valid).sum() / valid.sum().clamp(min=1)
            entropy = (ev["entropy"] * own).sum() / n_units
            loss = args.vf_coef * v_loss - args.ent_coef * entropy + self.pg_coef * pg
            if "belief" in ev and getattr(args, "belief", 0.0) > 0:  # (--belief)
                l_belief, bstats = belief_loss(net, ev, s["glob"], valid)
                loss = loss + args.belief * l_belief
                vstats = {**vstats, **bstats}
            out = {"loss/policy": pg, "loss/value": v_loss, "loss/entropy": entropy, **vstats}
            ref_kl = torch.zeros((), device=self.device)
            if ref is not None and args.ref_kl > 0:
                with torch.no_grad():
                    ev_ref = evaluate(ref, s["ent"], s["type"], s["cur"], s["mask"], s["glob"], s["n_own"],
                                      s["order"], s["tgt"], s["bx"], s["by"], s.get("avail"), seq=anchor_seq(ref, seq))
                ref_kl = (anchor_kl(ev, ev_ref, getattr(args, "ref_kl_mode", "reverse"))
                          * anchor_units(s["ent"], own)).sum() / n_units  # (--ref-kl-units)
                loss = loss + args.ref_kl * ref_kl
            out["loss/ref_kl"] = ref_kl
            ref2_kl = second_anchor_kl(ev, s, own, n_units, seq, args)
            if ref2_kl is not None:
                loss = loss + args.ref2_kl * ref2_kl
                out["loss/ref2_kl"] = ref2_kl
            if getattr(args, "opsd_coef", 0.0) > 0 and "pent" in s:  # (self-distillation, privileged information)
                l_opsd = opsd_loss(net, ev, s, seq)
                loss = loss + args.opsd_coef * l_opsd
                out["loss/opsd"] = l_opsd
            if getattr(args, "opd_coef", 0.0) > 0:
                l_opd, opd_acc, l_teach = distill_loss(net, ev, s, None, getattr(args, "teach_coef", 0.0) / args.opd_coef,
                                                       getattr(args, "label_norm", "lessons"))
                loss = loss + args.opd_coef * self.label_coef * l_opd
                out.update({"loss/opd": l_opd, "loss/teach": l_teach, "opd/acc": opd_acc, "opd/steps": s["y_has"].float().sum() / valid.sum().clamp(min=1)})
            if b is not None:
                from .bc import losses as bc_losses
                l_bc, _ = bc_losses(net, {k: v for k, v in b.items() if k != "width"}, self.device, None, value_coef=0.0,
                                    stats=False, width=b["width"])
                loss = loss + args.bc_coef * l_bc
                out["loss/bc"] = l_bc
        with torch.no_grad():
            out["loss/kl"] = (((ratio - 1) - log_ratio) * own).sum() / n_units
            out["loss/clipfrac"] = (((ratio - 1).abs() > args.clip).float() * own).sum() / n_units
            if "xb" in s:  # (--explore-bias: the biased games' units against the clip; static shapes, no syncs)
                out.update(explore_counts(ratio, own, s["xb"], args.clip))
        return loss, out

    def _static(self, mb: dict, b: dict | None) -> tuple[dict, dict | None]:
        s = {k: v.clone() for k, v in mb.items() if isinstance(v, torch.Tensor)}
        B, T, h0, _ = mb["seq"]
        s["B"], s["T"] = B, T
        s["h0"] = (h0.clone() if h0 is not None else torch.zeros(B, self.net.d, device=self.device))
        if b is not None:
            b = {**{k: v.to(self.device).clone() for k, v in b.items() if isinstance(v, torch.Tensor)}, "width": b["width"]}
        return s, b

    def _fill(self, s: dict, mb: dict, sb: dict | None, b: dict | None) -> None:
        for k, v in mb.items():
            if isinstance(v, torch.Tensor) and k in s:
                s[k].copy_(v, non_blocking=True)
        h0 = mb["seq"][2]
        s["h0"].copy_(h0) if h0 is not None else s["h0"].zero_()
        if sb is not None:
            for k, v in b.items():
                if isinstance(v, torch.Tensor):
                    sb[k].copy_(v, non_blocking=True)

    def capture_stream(self) -> torch.cuda.Stream:
        """The stream its graphs are warmed up and captured on: its own (own_stream). torch.cuda.graph's default
        capture stream and the warm-ups' torch.cuda.Stream() came from torch's pool: with the native inference loop's 31
        capture streams in the process (three architectures' past snapshot slots) the update's graphs were captured on
        the current network's stream, sharing its cuBLAS workspace, and replayed beside its calls (fgself-282 deadlocked
        in its first update; 278-280 went NaN). With `share`: the shared updater's (a pool's blocks are reused only on
        the stream they were made on; the graphs then share its cuBLAS workspace too, safe as they never run side by
        side), and its warm-ups reuse the blocks the other's warm-ups left cached on that stream."""
        if self.share is not None:
            return self.share.capture_stream()
        if self._own is None:
            self._own = own_stream(self.device)
        return self._own

    def _capture(self, key: tuple, mb: dict, b: dict | None) -> tuple:
        """Warm up on its capture stream (cuBLAS, autotuning), put the weights and Adam's state back, then
        capture the step (capturing runs nothing)."""
        s, sb = self._static(mb, b)
        params = [p for p in self.net.parameters()]
        saved = [p.detach().clone() for p in params]
        state = {id(p): {k: v.clone() for k, v in self.opt.state[p].items() if isinstance(v, torch.Tensor)}
                 for p in params if p in self.opt.state}
        allowed = self.net.allowed.clone()
        side = self.capture_stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._find_unused(s, sb)
            for _ in range(2):
                self.opt.zero_grad(set_to_none=True)
                self._step(s, sb)
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():
            for p, v in zip(params, saved):
                p.copy_(v)
            for p in params:
                for k, v in self.opt.state[p].items() if p in self.opt.state else ():
                    if isinstance(v, torch.Tensor):  # (as before; a state the warm-up made: zero)
                        v.copy_(state[id(p)][k]) if id(p) in state and k in state[id(p)] else v.zero_()
            self.net.allowed.copy_(allowed)
        self.opt.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        # (thread_local: an inference thread may run alongside)
        with torch.cuda.graph(graph, pool=self.pool, stream=side, capture_error_mode="thread_local"):
            out = self._step(s, sb)
        self.graphs[key] = (graph, s, sb, out)
        return self.graphs[key]

    def _capture_grad(self, key: tuple, mb: dict, b: dict | None) -> tuple:
        """The noise measurement's step (the forward passes, the losses and the backward pass; no clip, no step: the
        weights stay put) as a graph of its own, in a pool of its own: its gradients are read after each replay."""
        s, sb = self._static(mb, b)
        params = list(self.net.parameters())
        side = self.capture_stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._find_unused(s, sb)
            for _ in range(2):
                for p in params:
                    p.grad = None
                self._backward(s, sb)
        torch.cuda.current_stream().wait_stream(side)
        for p in params:
            p.grad = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.mpool, stream=side, capture_error_mode="thread_local"):
            self._backward(s, sb)
        grads = [p.grad for p in params]
        for p in params:
            p.grad = None  # (the update's graphs have their own)
        self.mgraphs[key] = (graph, s, sb, grads)
        return self.mgraphs[key]

    def measure(self, steps: list[dict], chunks: list[list[dict]], warmup: bool) -> dict:
        """ppo_update(measure=True)'s gradient noise parts at these weights (NoiseMeter.parts: one pass over the batch,
        no steps), each minibatch's gradient from a captured graph (eager, the pass had taken ~4 s of a ~1.5 s update;
        its terms one by one stay eager: ppo_update(terms=True))."""
        self._prepare(steps, warmup)
        self.net.train()
        meter = NoiseMeter(self.net, self.opt)
        for key, mb, b in self._batches(chunks, None, 1):
            graph, s, sb, grads = self.mgraphs.get(key) or self._capture_grad(key, mb, b)
            self._fill(s, mb, sb, b)
            graph.replay()
            meter.add("all", grads)
        self.net.eval()
        return meter.parts(len(steps) / max(1, meter.k.get("all", 1)))

    def _prepare(self, steps: list[dict], warmup: bool) -> np.ndarray:
        """The batch's advantage statistics and the orders the teacher's labels allow, into the graphs' inputs."""
        args, net, device = self.args, self.net, self.device
        advs = np.array([s["adv"] for s in steps], np.float32)
        self.mean.fill_(float(advs.mean()))
        self.std.fill_(float(advs.std()) + 1e-8)
        self.lstd.fill_(_ladv_std(steps))
        um, us = _uadv_stats(steps)
        self.umean.fill_(um)
        self.ustd.fill_(us)
        self.pg_coef.fill_(0.0 if warmup else 1.0)
        self.label_coef.fill_(float(getattr(args, "label_w", 1.0)))
        if getattr(args, "opd_coef", 0.0) > 0:  # the advisor's orders become orders the unit type can get
            typ_y = [(s["type"][:s["n_own"]], s["y_order"]) for s in steps if "y_order" in s]
            if typ_y:
                ty = to_device(np.concatenate([a for a, _ in typ_y]).astype(np.int64), device)
                yy = to_device(np.concatenate([c for _, c in typ_y]).astype(np.int64), device)
                net.allowed[ty, yy] = True  # ("none" sets class 0: always allowed)
        if self.ref is not None:
            self.ref.allowed.copy_(net.allowed)
        for r2 in ANCHOR2:
            r2.allowed.copy_(net.allowed)
        return advs

    def _batches(self, chunks: list[list[dict]], bc_iter, epochs: int):
        """The minibatches made on the CPU (their copies to the GPU queued): (their graph's key, the minibatch, the
        cloning batch)."""
        args, device = self.args, self.device
        seqs = pieces(chunks, args.seq_len)
        per_mb = max(1, args.minibatch // args.seq_len)
        labels = getattr(args, "opd_coef", 0.0) > 0
        K = int(getattr(args, "update_label_rows", 0) or 0) if labels else 0
        for _ in range(epochs):
            widths = np.array([max(s["n"] for s in q) for q in seqs])
            for idx in minibatches(widths, per_mb, args.pad_groups):
                width = _width(int(widths[idx].max()), self.widths)
                mb = collate_seq([seqs[i] for i in idx], device, width=width, B=per_mb, T=args.seq_len, labels=labels)
                if K:  # (--update-label-rows: the labelled steps' rows, as collate_seq lays the steps out)
                    with_label_rows(mb, [seqs[i] for i in idx], per_mb, args.seq_len, K, device)
                b = None
                if bc_iter is not None and args.bc_coef > 0:
                    b = dict(next(bc_iter))
                    bw = _width(int(b["mask"].any(0).nonzero().max()) + 1, self.widths)  # (on the CPU: no wait)
                    b = {k: (v[:, :bw] if v.dim() >= 2 and v.shape[1] == b["mask"].shape[1] else v) for k, v in b.items()}
                    if b["mask"].shape[1] < bw:  # (pad to the width)
                        b = {k: (torch.nn.functional.pad(v, (0, 0) * (v.dim() - 2) + (0, bw - v.shape[1]))
                                 if v.dim() >= 2 and v.shape[1] == b["mask"].shape[1] else v) for k, v in b.items()}
                    b = {k: (v.contiguous().pin_memory() if isinstance(v, torch.Tensor) else v)  # (see to_device)
                         for k, v in b.items()}
                    b["width"] = bw
                yield (width, b["width"] if b is not None else 0, mb["pent"].shape[1] if "pent" in mb else 0,
                       tuple(sorted(k for k, v in mb.items() if isinstance(v, torch.Tensor)))), mb, b

    def _pause(self, seconds: float) -> None:
        """--update-pause-ms: wait for the minibatch on the GPU, then leave the GPU to the inference loop for `seconds`.
        With an intake (--learner-intake: `idle`, Intake.fill) the learner reads the actors' queue ahead meanwhile
        instead of sleeping (2: and while it waits for the GPU, until its minibatch is done), the same GPU work
        and pause after it; else it sleeps as before."""
        stream = torch.cuda.current_stream()
        if self.idle is not None and self.idle_waits:
            if self._done_event is None:
                self._done_event = torch.cuda.Event()
            done = self._done_event
            done.record(stream)
            while not done.query():  # (a message read takes ~1 ms: so late by at most that)
                self.idle(0.001, wait=True)
        stream.synchronize()
        if self.idle is not None:
            self.idle(seconds)
        else:
            time.sleep(seconds)

    def update(self, steps: list[dict], chunks: list[list[dict]], warmup: bool, bc_iter=None) -> dict:
        args, net = self.args, self.net
        advs = self._prepare(steps, warmup)
        net.train()
        outs: list[dict] = []
        pause = getattr(args, "update_pause_ms", 0)
        batches = self._batches(chunks, bc_iter, args.epochs)
        nxt = next(batches, None)
        while nxt is not None:
            key, mb, b = nxt
            if key in self.graphs:
                graph, s, sb, out = self.graphs[key]
                self._fill(s, mb, sb, b)
            else:
                graph, s, sb, out = self._capture(key, mb, b)
            graph.replay()
            outs.append({k: v.detach().clone() for k, v in out.items()})
            nxt = next(batches, None)  # (made while the GPU runs this one)
            if pause > 0 and nxt is not None:  # then the GPU to the inference loop for a moment (--update-pause-ms)
                self._pause(pause / 1000)
        net.eval()
        keys = dict.fromkeys(k for o in outs for k in o)  # (some only in some minibatches: --opsd-coef's, with a privileged view)
        stats = explore_stats({k: float(torch.stack([o[k] for o in outs if k in o]).float().mean()) for k in keys})
        return {**stats, "adv/std": float(advs.std())} if stats else stats  # (the scale a GRPO bonus meets)


def set_dropout(net: torch.nn.Module, p: float) -> None:
    """Every dropout of the network at p (the transformer's: attention, residual, feed-forward), saved
    with its config. The actors act in eval mode, without dropout; trained with it, an update's ratios
    and KL count the dropout's noise (--rl-dropout)."""
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = p
        elif isinstance(m, torch.nn.MultiheadAttention):
            m.dropout = p
    if isinstance(getattr(net, "config", None), dict):
        net.config["dropout"] = p


class EmaAnchor:
    """--ref-ema: the KL anchor follows the policy slowly. After each update every weight of the anchor moves `tau` of
    the way to the policy's (p_ref += tau * (p_net - p_ref)): a half-life of ln 2 / tau updates. The KL still stops
    sudden jumps, without --init's pull back for good (a rolling anchor, --ref-update, jumped and was worse: fgself-82).
    Only the weights both have with the same shape and type follow (a grown policy's others stay --init's); the buffers
    (the vocabulary's tables, the temperatures) stay as they are. In place, in the weights' own fp32 (--bf16 casts only
    the matmuls), so the CUDA graphs go on reading the same tensors."""

    def __init__(self, ref: FullGameNet, net: FullGameNet, tau: float, init: str = ""):
        own = dict(net.named_parameters())
        pairs = [(n, p, own[n]) for n, p in ref.named_parameters()
                 if n in own and p.is_floating_point() and own[n].shape == p.shape and own[n].dtype == p.dtype]
        self.tau, self.init_path = tau, init
        self.names = [n for n, _, _ in pairs]
        self.refs = [p for _, p, _ in pairs]
        self.nets = [q for _, _, q in pairs]
        self.left = sum(1 for _ in ref.parameters()) - len(pairs)  # (the anchor's weights that stay --init's)
        self.init = [p.detach().clone() for p in self.refs]  # (--init's: how far the anchor has moved)
        self.init_norm = torch.stack(torch._foreach_norm(self.init)).norm() if self.init else None

    @torch.no_grad()
    def step(self) -> None:
        if self.refs:
            torch._foreach_lerp_(self.refs, self.nets, self.tau)

    @torch.no_grad()
    def distances(self) -> dict:
        """The anchor's distance from --init and from the policy, each over --init's norm (L2 over all its weights)."""
        if not self.refs:
            return {}
        moved = torch.stack(torch._foreach_norm(torch._foreach_sub(self.refs, self.init))).norm()
        gap = torch.stack(torch._foreach_norm(torch._foreach_sub(self.nets, self.refs))).norm()
        a, b = (torch.stack([moved, gap]) / self.init_norm.clamp_min(1e-12)).tolist()
        return {"ref_ema/from_init": a, "ref_ema/to_policy": b}

    def state(self) -> dict:
        return {"weights": {n: p.detach().cpu() for n, p in zip(self.names, self.refs)}, "tau": self.tau,
                "init": self.init_path}

    @torch.no_grad()
    def resume(self, checkpoint: Path) -> str | None:
        """The anchor saved with `checkpoint` (<steps>.ref, save_checkpoint), else the newest saved before it -> its
        file's name; None (none saved, or another --init's): the anchor stays --init, as at a run's start."""
        ck = Path(checkpoint)
        path = ck.with_suffix(".ref")
        if not path.exists():
            older = [p for p in ck.parent.glob("[0-9]*.ref")
                     if p.stem.isdigit() and ck.stem.isdigit() and int(p.stem) <= int(ck.stem)]
            path = max(older, key=lambda p: int(p.stem), default=None)
        if path is None:
            return None
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved.get("init") != self.init_path:
            print(f"note: {path.name} moved from {saved.get('init')}, not this run's --init: the anchor from --init", flush=True)
            return None
        own = dict(zip(self.names, self.refs))
        for k, v in saved["weights"].items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
        return path.name


class ActEma:
    """--act-ema H: the games play an exponential moving average of the weights instead of the raw ones (the literature
    note of 2026-11-26, idea 1: a run's raw policy rates 100-250 below its own weight average, so every training game, its
    own sides, the self-play opponent and the league's snapshots, was played by a policy far weaker than the one judged).
    After each update every floating weight and buffer of `act` moves 1 - 0.5 ** (steps / H) of the way to the learner's
    (a half-life of H agent steps); the others are copied. `act` is what publish() sends to the games (current.pt), so
    the behaviour log-probabilities and values the games record, PPO's ratio and GAE, are the average's; the league's
    snapshots are its weights. Saved with every checkpoint as averaged/ema-<steps>.pt (the ratings: "<run> avg ema-...")
    and taken up again on a resume; a fork starts it from its starting weights."""

    def __init__(self, net: FullGameNet, half_life: float):
        self.net, self.half_life = net, float(half_life)
        self.act = type(net)(**net.config).to(next(net.parameters()).device).eval()
        self.act.load_state_dict(net.state_dict())
        for q in self.act.parameters():
            q.requires_grad_(False)
        sa, sn = self.act.state_dict(), net.state_dict()  # (views of the modules' own tensors: in place updates them)
        self.fa = [sa[k] for k in sa if sa[k].is_floating_point()]
        self.fn = [sn[k] for k in sa if sa[k].is_floating_point()]
        self.oa = [sa[k] for k in sa if not sa[k].is_floating_point()]
        self.on = [sn[k] for k in sa if not sa[k].is_floating_point()]

    @torch.no_grad()
    def step(self, steps: int) -> float:
        """The average a step towards the learner's weights after an update of `steps` agent steps -> the share moved."""
        tau = 1.0 - 0.5 ** (max(int(steps), 0) / self.half_life)
        if self.fa:
            torch._foreach_lerp_(self.fa, self.fn, tau)
        for a, n in zip(self.oa, self.on):
            a.copy_(n)
        return tau

    @torch.no_grad()
    def distance(self) -> float:
        """How far the average is from the learner's weights, over their norm (L2 over all floating weights)."""
        if not self.fa:
            return 0.0
        d = torch.stack(torch._foreach_norm(torch._foreach_sub(self.fa, self.fn))).norm()
        return float(d / torch.stack(torch._foreach_norm(self.fn)).norm().clamp_min(1e-12))

    @staticmethod
    def path(run_dir: Path, checkpoint: str | Path) -> Path:
        """The average's file beside a checkpoint: averaged/ema-<the checkpoint's steps>.pt."""
        return Path(run_dir) / "averaged" / f"ema-{Path(checkpoint).stem}.pt"

    def save(self, run_dir: Path, vocab: dict, agent_steps: int, update: int) -> Path:
        dest = self.path(run_dir, f"{agent_steps:016d}.pt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        torch.save({"model": {k: v.detach().cpu() for k, v in self.act.state_dict().items()}, "config": self.act.config,
                    "vocab": vocab, "agent_steps": agent_steps, "update": update, "act_ema": self.half_life}, tmp)
        tmp.replace(dest)
        return dest

    def resume(self, run_dir: Path, checkpoint: str | Path | None) -> Path | None:
        """The average as it was at `checkpoint` (a resume) -> its file; None (none saved: it starts from the weights)."""
        if checkpoint is None:
            return None
        src = self.path(run_dir, checkpoint)
        if not src.exists():
            return None
        self.act.load_state_dict(torch.load(src, map_location=next(self.act.parameters()).device,
                                            weights_only=False)["model"])
        return src


def save_checkpoint(path: Path, net: FullGameNet, opt, vocab: dict, agent_steps: int, update: int, keep_opt: int = 3,
                    ema: EmaAnchor | None = None) -> None:
    """A checkpoint, and Adam's state next to it (<steps>.adam; the newest `keep_opt` kept): a fork or a
    resume from it goes on with the optimizer's moments instead of fresh ones (a fresh Adam's first steps
    are ~lr per weight whatever the gradient: forks lost ~10 points of the AI's record in their first
    20 minutes). With `ema` (--ref-ema) also the moving anchor's weights (<steps>.ref, all kept: a resume from
    any checkpoint goes on with its anchor; not "<steps>.ref.pt", which the checkpoints' "[0-9]*.pt" globs would take)."""
    for obj, dest in (({"model": net.state_dict(), "config": net.config, "vocab": vocab, "agent_steps": agent_steps,
                        "update": update}, path), (opt.state_dict(), path.with_suffix(".adam")),
                      *(((ema.state(), path.with_suffix(".ref")),) if ema is not None else ())):
        tmp = dest.with_name(dest.name + ".tmp")  # (whole or not at all: a learner stopped while saving left a
        with open(tmp, "wb") as fh:                # truncated checkpoint, and the resume failed on it)
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())  # (on disk before the rename: a machine reset at 11:13 on 2026-10-28 left the
        os.replace(tmp, dest)      # renamed newest checkpoint and its Adam state empty, 0 bytes)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)  # (the renames themselves)
    finally:
        os.close(dfd)
    for old in sorted(path.parent.glob("[0-9]*.adam"))[:-keep_opt]:
        old.unlink(missing_ok=True)


def load_optimizer(opt, checkpoint: Path, device, lr: float, net: FullGameNet | None = None) -> bool:
    """Adam's state saved with `checkpoint` (save_checkpoint), if there is one that fits; this run's lr. With `net`
    (the network `opt` steps), a network with parameters added since (--opsd-*: the privileged path) takes the state
    of those it shares by name (the checkpoint's config gives the saved order), the new ones from zero."""
    path = Path(checkpoint).with_suffix(".adam")
    if not path.exists():  # (only the newest few are kept: a fork from an earlier checkpoint takes the nearest one's,
        near = sorted(Path(checkpoint).parent.glob("[0-9]*.adam"),  # a fresh Adam cost forks ~10 points early on)
                      key=lambda q: abs(int(q.stem) - int(Path(checkpoint).stem)) if q.stem.isdigit() and Path(checkpoint).stem.isdigit() else 1 << 62)
        if not near or not near[0].stem.isdigit():
            print(f"note: no Adam state saved with {Path(checkpoint).name} or beside it: a fresh one", flush=True)
            return False
        print(f"note: no Adam state saved with {Path(checkpoint).name}: the nearest one's, {near[0].name}", flush=True)
        path = near[0]
    capturable = [g.get("capturable", False) for g in opt.param_groups]
    fused = [g.get("fused") for g in opt.param_groups]  # (--adam-fused: this run's, whatever the saved state's run used)
    saved = torch.load(path, map_location=device, weights_only=False)
    try:
        opt.load_state_dict(saved)
    except (ValueError, RuntimeError, KeyError) as e:
        remapped = _by_name(saved, checkpoint, net) if net is not None else None
        try:
            if remapped is None:
                raise ValueError("no names to match")
            opt.load_state_dict(remapped)
            print(f"note: Adam's state in {path} matched by name ({len(remapped['state'])} of "
                  f"{len(remapped['param_groups'][0]['params'])} parameters; the others from zero)", flush=True)
        except (ValueError, RuntimeError, KeyError) as e2:
            print(f"note: Adam's state in {path} does not fit ({e}; {e2}); a fresh one", flush=True)
            return False
    w = dict(net.named_parameters()).get("glob.0.weight") if net is not None else None
    if w is not None and any(torch.is_tensor(v) and v.dim() == 2 and v.shape != w.shape for v in opt.state.get(w, {}).values()):
        # the policy's inputs grown in the middle (model.grow_glob): its state the same way (padded at the end, the
        # clock's and the privileged inputs' columns had taken others' state)
        from .model import glob_layout, grow_glob
        old_ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        _, gx_old, z_old, G_old = glob_layout(old_ck)
        for k, v in list(opt.state[w].items()):  # (--inputs-summary's columns cut too: a restart without them)
            if torch.is_tensor(v) and v.dim() == 2 and v.shape[0] == w.shape[0] and v.shape[1] != w.shape[1]:
                grown = grow_glob(v, net.config, gx_old, z_old, G_old, bool(old_ck["config"].get("privileged")))
                if grown.shape == w.shape:  # (else padded at the end, below)
                    opt.state[w][k] = grown
    head = net.value_head[-1] if net is not None and getattr(net, "vbins", 0) else None
    for p in head.parameters() if head is not None else ():  # (--value-bins over a scalar head's state, a fork: the
        st = opt.state.get(p, {})  # binned layer is new (model.bin_value), its moments from zero and its step 0 as a
        if any(torch.is_tensor(v) and v.dim() > 0 and v.shape != p.shape for v in st.values()):  # fresh Adam's; padded
            for k, v in list(st.items()):  # below, its first bin's row would have had the scalar's moments)
                if torch.is_tensor(v):
                    st[k] = torch.zeros_like(p) if v.dim() > 0 else torch.zeros_like(v)
                elif isinstance(v, (int, float)):
                    st[k] = type(v)(0)
    for g in opt.param_groups:  # inputs added since (model.load: columns at the end of a weight): their state zeros
        for p in g["params"]:
            for k, v in opt.state.get(p, {}).items():
                if torch.is_tensor(v) and v.dim() == p.dim() and v.dim() > 0 and v.shape != p.shape:
                    pad = v.new_zeros(p.shape)
                    pad[tuple(slice(0, s) for s in v.shape)] = v
                    opt.state[p][k] = pad
    for g, c, f in zip(opt.param_groups, capturable, fused):
        g["lr"], g["capturable"], g["fused"] = lr, c, f
    print(f"Adam's state from {path}", flush=True)
    return True


def _by_name(saved: dict, checkpoint: Path, net: FullGameNet) -> dict | None:
    """`saved` (an Adam state dict of one parameter group, in the order of the checkpoint's network's parameters)
    for `net`'s parameters: each one's state by its name; None when the checkpoint has no config."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "config" not in ck or len(saved.get("param_groups", [])) != 1:
        return None
    with torch.device("meta"):
        old = [n for n, _ in FullGameNet(**ck["config"]).named_parameters()]
    if len(old) != len(saved["param_groups"][0]["params"]):
        return None
    at = {n: saved["param_groups"][0]["params"][i] for i, n in enumerate(old)}
    state = {}
    for i, (n, _) in enumerate(net.named_parameters()):
        if n in at and at[n] in saved["state"]:
            state[i] = saved["state"][at[n]]
    return {"state": state, "param_groups": [{**saved["param_groups"][0], "params": list(range(len(list(net.parameters()))))}]}


def publish(net: FullGameNet, version: int, run_dir: Path, name: str = "current.pt", **extra) -> None:
    """The weights as the actors reload them (current.pt; exploiter.pt with `extra` since: a resume reads it)."""
    tmp = run_dir / f"{name}.tmp"
    torch.save({"model": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "config": net.config,
                "version": version, **extra}, tmp)
    tmp.replace(run_dir / name)


def run_start_state(run_dir: Path, net: FullGameNet, device) -> dict | None:
    """A resumed run's starting weights as `net`'s state (its first checkpoint, checkpoints/0...0.pt, saved at its first
    launch: a fork's --start-weights), on `device`; None without one or when it no longer fits `net`. The exploiter
    starts over from them (on a resume `net` holds --init's, the anchor's, until the run's checkpoint is loaded)."""
    first = run_dir / "checkpoints" / f"{0:016d}.pt"
    if not first.exists():
        return None
    state = trained(torch.load(first, map_location=device, weights_only=False)["model"], net)
    own = net.state_dict()
    if set(state) != set(own) or any(tuple(state[k].shape) != tuple(own[k].shape) for k in own):
        return None
    return {k: v.detach().to(device=own[k].device, dtype=own[k].dtype).clone() for k, v in state.items()}


def left_at_tie(rows: np.ndarray) -> dict:
    """What each side has left when a game ends undecided (the episode row's "left"): its living buildings by type, how
    many of them the other side sees at that moment, its army (heroes with it) and its workers. Why a tie did not end:
    a base the other side never found (buildings, none seen), or one it sees and does not take (81% of the ties of
    fgself-251/252 had undead on a side, with eight nerubian towers in the long games)."""
    out, fl = {}, rows[:, fx.C_FLAGS]
    for s in (0, 1):
        own = rows[(rows[:, fx.C_OWNER] == s) & (fl & fx.DEAD == 0)]
        f = own[:, fx.C_FLAGS]
        b = own[f & fx.STRUCTURE > 0]
        types: dict = {}
        for c in b[:, fx.C_TYPE].tolist():
            types[fx.rawcode(int(c))] = types.get(fx.rawcode(int(c)), 0) + 1
        out[str(s)] = {"buildings": types, "seen": int(((b[:, fx.C_VIS] >> (1 - s)) & 1).sum()),
                       "army": int((f & (fx.STRUCTURE | fx.WORKER) == 0).sum()), "workers": int((f & fx.WORKER > 0).sum())}
    return out


def adam_snapshot(opt) -> list[dict]:
    """An optimizer's state per parameter, in the parameters' order (copies): what adam_restore puts back."""
    return [{k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in opt.state.get(q, {}).items()}
            for g in opt.param_groups for q in g["params"]]


def adam_restore(opt, snapshot: list[dict]) -> None:
    """`opt`'s state set to `snapshot` (adam_snapshot of an optimizer over the same parameters) in place: the CUDA
    graphs keep its tensors' addresses. --exploiter-adam saved: an exploiter starts over with the Adam state its
    starting weights were saved with. With the state zeroed it fell from the start's level to 0.39-0.40 against the
    learner in each of its three lives (fgself-244): the first steps of a fresh Adam on trained weights are the
    damage forks without an .adam file showed."""
    params = [q for g in opt.param_groups for q in g["params"]]
    for q, saved in zip(params, snapshot):
        st = opt.state[q]
        for k, v in saved.items():
            if isinstance(v, torch.Tensor) and isinstance(st.get(k), torch.Tensor):
                st[k].copy_(v)
            else:
                st[k] = v.detach().clone() if isinstance(v, torch.Tensor) else v


def adam_copy(src, dst) -> None:
    """`src`'s Adam state into `dst` (an optimizer over parameters of the same shapes, in the same order), in place where
    `dst` has the tensor: the CUDA graphs keep its addresses. A parameter `src` has no state for (never stepped) gets
    `dst`'s zeroed, a fresh Adam's. --exploiter-reset-to main: a new exploiter life with the main's moments."""
    dparams = [(q, bool(g.get("capturable") or g.get("fused"))) for g in dst.param_groups for q in g["params"]]
    sparams = [q for g in src.param_groups for q in g["params"]]
    if len(dparams) != len(sparams) or any(tuple(q.shape) != tuple(p.shape) for (q, _), p in zip(dparams, sparams)):
        raise ValueError("adam_copy: the optimizers' parameters differ")
    for (q, on_device), p in zip(dparams, sparams):
        saved, st = src.state.get(p, {}), dst.state[q]
        if not saved:
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    v.zero_()
            continue
        for k, v in saved.items():
            if isinstance(v, torch.Tensor) and isinstance(st.get(k), torch.Tensor) and st[k].shape == v.shape:
                st[k].copy_(v)
            elif isinstance(v, torch.Tensor):  # (a step count where `dst` keeps it: on the device for a capturable or
                st[k] = v.detach().to(q.device if (k != "step" or on_device) else "cpu").clone()  # fused one)
            else:
                st[k] = v


def exploiter_from_main(xnet, xopt, net, opt) -> None:
    """--exploiter-reset-to main (ROA-Star's exploitative exploiters): a new exploiter life from the main network's
    latest weights (`net`'s state; with --act-ema the trained weights, not the average the games play) and its Adam
    state (`opt`'s), copied in place: the exploiter's CUDA graphs keep their tensors' addresses. On the learner's
    stream, as publish() reads the weights after an update and the start's reset copies x_init (no device-wide
    synchronize: the inference loop's work in this process goes on)."""
    xnet.load_state_dict(net.state_dict())
    adam_copy(opt, xopt)


LIFE_Z_FILE = "exploiter.z.json"  # (--exploiter-z life: the main exploiter's current life's strategies, in run_dir)


def draw_life_z(pool: dict, rng: random.Random, src: str = "") -> dict[str, dict]:
    """--exploiter-z life: one strategy per matchup (the exploiter's race against its opponent's: 16), drawn as the
    learner's targets are (strategy.sample: winners of the matchup first; `src`: --z-src), copies of the pool's."""
    out = {}
    for a in strat.RACES:
        for b in strat.RACES:
            st = strat.sample(pool, a, b, rng, winners=True, src=src)
            if st is not None:
                out[life_matchup(a, b)] = json.loads(json.dumps(st))
    return out


def save_life_z(path: Path, zmap: dict, life: int, lives: int = 0, steps: int = 0) -> Path:
    """A life's strategies as a file (exploiter.z.json for the current life; checkpoints/exploiter-<steps>.z.json beside
    a snapshot that joined the league): `life` the exploiter's version it began with, `lives` the run's lives drawn."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"life": int(life), "lives": int(lives), "steps": int(steps), "map": zmap}))
    tmp.replace(path)
    return path


def load_life_z(path) -> dict | None:
    """save_life_z's file ({"life", "lives", "steps", "map"}), None when missing or unreadable."""
    try:
        got = json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return None
    return got if isinstance(got, dict) and isinstance(got.get("map"), dict) else None


def with_z_file(m: Member, path: str | None) -> Member:
    """A league member's life strategies from its file (league.json's "z_file": an exploiter snapshot's,
    --exploiter-z life); a file gone leaves it without, as before (said once)."""
    if not path:
        return m
    got = load_life_z(path)
    if got is None:
        print(f"note: {m.name}: its life strategies ({path}) are gone: it plays without targets", flush=True)
        return m
    m.z_path, m.z_map = str(path), got["map"] or None
    return m


def start_life_z(run_dir: Path, pool: dict, life: int, steps: int, seed: str, src: str = "",
                 keep: bool = True) -> tuple[dict, int, bool]:
    """--exploiter-z life: the main exploiter's strategies for its life that began at version `life` -> (map, the run's
    lives drawn, whether drawn now). `keep` (the learner's start): the saved map when it is that life's (a resume keeps
    it); else, and at every restart, a new draw (seeded by the run and the life), saved as exploiter.z.json."""
    path = Path(run_dir) / LIFE_Z_FILE
    saved = load_life_z(path)
    if keep and saved is not None and saved.get("life") == life and saved["map"]:
        return saved["map"], int(saved.get("lives", 1)), False
    lives = int(saved.get("lives", 0)) + 1 if saved is not None else 1
    zmap = draw_life_z(pool, random.Random(f"{seed}/exploiter-z/{life}"), src)
    save_life_z(path, zmap, life, lives, steps)
    return zmap, lives, True


def life_z_line(zmap: dict, life: int) -> str:
    """The console's line for a new life's strategies."""
    return (f"exploiter life from version {life}: its targets ({len(zmap)} matchups) "
            + ", ".join(f"{k} {z_short(v)}" for k, v in zmap.items()))


def save_exploiter_opt(xopt, run_dir: Path, version: int, since: int) -> None:
    """The exploiter's Adam state (exploiter.adam, with its weights' version and its updates since its restart): written
    with the run's checkpoints and at its stop; a resume takes it back when it is of exploiter.pt's life
    (load_exploiter_opt). exploiter.pt is written every exploiter update; its Adam state, 2x the size, not."""
    tmp = run_dir / "exploiter.adam.tmp"
    torch.save({"version": int(version), "since": int(since), "state": xopt.state_dict()}, tmp)
    tmp.replace(run_dir / "exploiter.adam")


def load_exploiter_opt(xopt, run_dir: Path, version: int, since: int, device, lr: float) -> bool:
    """exploiter.adam into `xopt` if it was saved in the life of the weights resumed (`version` - `since`: the version
    at its last restart) and not after them; this run's lr and its optimizer's flags (as load_optimizer)."""
    path = run_dir / "exploiter.adam"
    if not path.exists():
        return False
    saved = torch.load(path, map_location=device, weights_only=False)
    v, n = int(saved.get("version", -1)), int(saved.get("since", -1))
    if v - n != version - since or v > version:  # (another life: its moments were zeroed at the restart since)
        return False
    flags = [(g.get("capturable", False), g.get("fused")) for g in xopt.param_groups]
    try:
        xopt.load_state_dict(saved["state"])
    except (ValueError, RuntimeError, KeyError):
        return False
    for g, (c, f) in zip(xopt.param_groups, flags):
        g["lr"], g["capturable"], g["fused"] = lr, c, f
    return True


def shaping_now(args, update: int) -> float:
    """--shaping-anneal: the shaping's weight at this run's `update` (linearly to 0)."""
    return round(args.shaping * max(0.0, 1.0 - update / args.shaping_anneal), 4)


def publish_exploiter(xnet: FullGameNet, version: int, run_dir: Path, vocab: dict, keep: int = 40) -> str:
    """The exploiter's weights as a numbered file (exploiter/<version>.pt, the newest `keep` kept) and
    exploiter.json naming the newest: an exploiter game plays the version named at its start, served
    like a past snapshot (by path: the native inference loop serves the current network and
    snapshots; a new path is loaded once). `keep` covers the longest game (40 game minutes, ~3 wall
    minutes) many times over: the loop copies a snapshot's weights from the learner's copy, which
    NativeServer drops for versions past the newest `keep`. Returns the file's path (League.exploiter_path:
    the league's spec names it for every machine's games)."""
    xdir = run_dir / "exploiter"
    xdir.mkdir(exist_ok=True)
    path = xdir / f"{version:08d}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"model": {k: v.detach().cpu() for k, v in xnet.state_dict().items()}, "config": xnet.config,
                "vocab": vocab, "version": version}, tmp)
    tmp.replace(path)
    tmp = run_dir / "exploiter.json.tmp"
    tmp.write_text(json.dumps({"version": version, "path": str(path)}))
    tmp.replace(run_dir / "exploiter.json")
    for old in sorted(xdir.glob("[0-9]*.pt"))[:-keep]:
        old.unlink(missing_ok=True)
    return str(path)


def exploiter_key(cfg: dict) -> str:
    """The exploiter's newest weights (publish_exploiter): an exploiter game's key for its whole length."""
    return json.loads((Path(cfg["run_dir"]) / "exploiter.json").read_text())["path"]


def _tensor_copy(d: dict) -> dict:
    return {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


class LeagueExploiters:
    """--league-exploiters N (AlphaStar's league exploiters): N networks trained in turn in one slot, a network with its
    Adam and its update's CUDA graphs (GraphedUpdate, `updater`). Before an exploiter's update its weights and Adam's
    moments are copied into the slot's own tensors (in place: the captured graphs keep reading the same addresses), and
    after it back out: one set of graphs (~3.5 GB on the GPU) whatever N, each exploiter adding only its weights and
    moments (~40 MB). Each one's entry in `nets`: "state" (its weights and buffers), "adam" (its moments by the slot's
    parameter index; None: fresh), "buf"/"chunks" (its steps), "version" (its updates), "since" (its updates since it
    last joined the league or restarted: the timeout's), "age" (since its weights restarted: the value's warm-up),
    "life" (the version its weights' life began with), "stats" (its last update's).
    Files, run_dir/league-exploiters/<i>/: <version>.pt each version games play (publish, the newest 40), state.pt its
    weights and counts after every update (a resume's), adam.pt its moments with the run's checkpoints."""

    def __init__(self, n: int, slot: FullGameNet, opt, start: dict, run_dir: Path, vocab: dict, updater=None,
                 adam0: list | None = None):
        self.slot, self.opt, self.updater = slot, opt, updater
        self.start, self.run_dir, self.vocab = start, Path(run_dir), vocab
        self.params = list(slot.parameters())
        # (--exploiter-adam saved: each life starts with the Adam state of the run's starting weights, adam_snapshot's
        # list in the parameters' order; None: zeroed, the fresh-Adam damage the main exploiter had, fgself-244)
        self.adam0 = adam0
        self.nets = [{"state": _tensor_copy(start), "adam": self._fresh_adam(), "buf": [], "chunks": [], "version": 0,
                      "since": 0, "age": 0, "life": 0, "stats": {}} for _ in range(n)]

    def _fresh_adam(self) -> dict | None:
        """A new life's moments: the start's (--exploiter-adam saved), else None (zeroed at swap_in)."""
        if not self.adam0:
            return None
        return {k: _tensor_copy(st) for k, st in enumerate(self.adam0) if st}

    def dir(self, i: int) -> Path:
        d = self.run_dir / "league-exploiters" / str(i)
        d.mkdir(parents=True, exist_ok=True)
        return d

    @torch.no_grad()
    def swap_in(self, i: int) -> None:
        """Exploiter `i`'s weights and Adam's moments into the slot (a fresh one's moments zeroed in place)."""
        x = self.nets[i]
        self.slot.load_state_dict(x["state"])  # (copied in place)
        for k, p in enumerate(self.params):
            st = self.opt.state.get(p)
            saved = (x["adam"] or {}).get(k)
            if saved is None:
                for v in (st or {}).values():
                    if isinstance(v, torch.Tensor):
                        v.zero_()  # (step 0: Adam's next step counts from 1, as a fresh optimizer's)
            elif st and set(st) == set(saved) and all(
                    not isinstance(v, torch.Tensor) or st[n].shape == v.shape for n, v in saved.items()):
                for n, v in saved.items():
                    if isinstance(v, torch.Tensor):
                        st[n].copy_(v)
                    else:
                        st[n] = v
            else:  # (none yet: eager, or before the graphs' capture, which then keeps these tensors)
                self.opt.state[p] = _tensor_copy(saved)

    @torch.no_grad()
    def swap_out(self, i: int) -> None:
        """The slot's weights and Adam's moments back into exploiter `i`'s."""
        x = self.nets[i]
        for k, v in self.slot.state_dict().items():
            x["state"][k].copy_(v)
        adam = x["adam"] if x["adam"] is not None else {}
        for k, p in enumerate(self.params):
            st = self.opt.state.get(p)
            if not st:
                continue
            cur = adam.get(k)
            if cur is None or set(cur) != set(st):
                adam[k] = _tensor_copy(st)
            else:
                for n, v in st.items():
                    if isinstance(v, torch.Tensor):
                        cur[n].copy_(v)
                    else:
                        cur[n] = v
        x["adam"] = adam

    def update(self, i: int, ref, args, device) -> dict:
        """A PPO update of exploiter `i` on its steps (no cloning loss), in the slot."""
        x = self.nets[i]
        warmup = x["age"] < args.value_warmup
        self.swap_in(i)
        stats = None
        if self.updater is not None:
            try:
                stats = self.updater.update(x["buf"], x["chunks"], warmup, None)
            except Exception:  # noqa: BLE001 (the eager update from here on)
                traceback.print_exc()
                print("the league exploiters' CUDA-graph update failed: the eager one from now on", flush=True)
                self.updater = None
        if stats is None:
            stats = ppo_update(self.slot, ref, self.opt, x["buf"], args, warmup, device, x["chunks"], None)
        self.swap_out(i)
        x["buf"], x["chunks"] = [], []
        x["version"] += 1
        x["since"] += 1
        x["age"] += 1
        x["stats"] = stats
        return stats

    @torch.no_grad()
    def restart(self, i: int) -> None:
        """Exploiter `i` from the run's starting weights, its moments fresh; a new life from its next version on."""
        x = self.nets[i]
        for k, v in self.start.items():
            x["state"][k].copy_(v)
        x["adam"], x["age"], x["since"], x["life"] = self._fresh_adam(), 0, 0, x["version"]

    def _model(self, i: int) -> dict:
        return {k: v.detach().cpu() for k, v in self.nets[i]["state"].items()}

    def publish(self, i: int, keep: int = 40) -> str:
        """Exploiter `i`'s weights as the version games play (league-exploiters/<i>/<version>.pt; the newest `keep`
        kept, as publish_exploiter's) -> its path, which the league's spec names (League.lx[i].path)."""
        d = self.dir(i)
        path = d / f"{self.nets[i]['version']:08d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save({"model": self._model(i), "config": self.slot.config, "vocab": self.vocab,
                    "version": self.nets[i]["version"]}, tmp)
        tmp.replace(path)
        for old in sorted(d.glob("[0-9]*.pt"))[:-keep]:
            old.unlink(missing_ok=True)
        return str(path)

    def snapshot(self, i: int, path: Path, agent_steps: int) -> None:
        """Exploiter `i`'s weights as a league member's checkpoint (it joins the league for good)."""
        torch.save({"model": self._model(i), "config": self.slot.config, "vocab": self.vocab,
                    "agent_steps": agent_steps, "version": self.nets[i]["version"]}, path)

    def save_state(self, i: int) -> None:
        x = self.nets[i]
        tmp = self.dir(i) / "state.pt.tmp"
        torch.save({"model": self._model(i), "config": self.slot.config,
                    **{k: x[k] for k in ("version", "since", "age", "life")}}, tmp)
        tmp.replace(self.dir(i) / "state.pt")

    def save_adams(self) -> None:
        """Every exploiter's moments (adam.pt, with its version and life): with the run's checkpoints and at its stop."""
        for i, x in enumerate(self.nets):
            if x["adam"] is None:
                continue
            tmp = self.dir(i) / "adam.pt.tmp"
            torch.save({"version": x["version"], "life": x["life"], "adam": x["adam"]}, tmp)
            tmp.replace(self.dir(i) / "adam.pt")

    def load(self, i: int, device) -> bool:
        """A resume: exploiter `i`'s weights and counts from its state.pt, and its moments from adam.pt when they are of
        the same life and not newer. False: none saved (it goes on from the starting weights)."""
        d = self.run_dir / "league-exploiters" / str(i)
        if not (d / "state.pt").exists():
            return False
        ck = torch.load(d / "state.pt", map_location=device, weights_only=False)
        x = self.nets[i]
        got = trained(ck["model"], self.slot)
        for k, v in got.items():
            if k in x["state"] and x["state"][k].shape == v.shape:
                x["state"][k].copy_(v)
        for k in ("version", "since", "age", "life"):
            x[k] = int(ck.get(k, 0))
        if (d / "adam.pt").exists():
            a = torch.load(d / "adam.pt", map_location=device, weights_only=False)
            if a.get("life") == x["life"] and a.get("version", 1 << 62) <= x["version"]:
                x["adam"] = {int(k): v for k, v in a["adam"].items()}
        return True


def lx_after_update(league: "League", lxs: LeagueExploiters, i: int, args, agent_steps: int, rng: random.Random,
                    run_dir: Path) -> str | None:
    """After league exploiter `i`'s update (AlphaStar's rule): it joins the league for good ("lexploiter:<i>-<steps>")
    when its score against the league (League.lx_score) reaches --league-exploiter-reset, or after
    --league-exploiter-timeout updates since it last joined; then with --league-exploiter-restart's chance it starts over
    from the run's starting weights (its records cleared: a new life), else it goes on with its weights and records (its
    new snapshot, unplayed, now weighs in its score: it must beat itself too). -> "joined", "restarted" or None."""
    x, rec = lxs.nets[i], league.lx[i]
    score = league.lx_score(i)
    if not ((score is not None and score >= args.league_exploiter_reset) or x["since"] >= args.league_exploiter_timeout):
        return None
    path = Path(run_dir) / "checkpoints" / f"lexploiter{i}-{agent_steps:016d}.pt"
    lxs.snapshot(i, path, agent_steps)
    league.add_snapshot(path, agent_steps, name=f"{LX_PREFIX}{i}-{agent_steps}")
    rec.joins += 1
    rec.games = 0
    x["since"] = 0
    restart = rng.random() < args.league_exploiter_restart
    print(f"league exploiter {i} joins the league after {x['version'] - x['life']} updates of its life "
          f"(score {'-' if score is None else f'{score:.2f}'}){': it starts over' if restart else ''}", flush=True)
    if not restart:
        return "joined"
    lxs.restart(i)
    rec.life, rec.records = x["life"], {}
    rec.resets += 1
    return "restarted"


def exploiter_version(key: str | None) -> int | None:
    """The version of the exploiter's weights a game's key names (publish_exploiter's exploiter/<version>.pt), else None."""
    stem = Path(key).stem if key else ""
    return int(stem) if stem.isdigit() else None


def policy_key(cfg: dict, opp: dict, s: int, side: int) -> str:
    """The network that plays player `s` of a game between agents (the learner's `side`, against `opp`): the learner's
    current weights, else the opponent's by path. The exploiter's: the version the league's spec named at the game's
    start (opp["path"], game_loop: every machine's games read the spec), else exploiter.json (this machine's only)."""
    if opp["kind"] == "lexploit":  # (--league-exploiters: it plays `side`; its opponent the learner or a member)
        return opp["lx_path"] if s == side else "current" if opp.get("vs_kind") == "main" else opp["vs_path"]
    if s == side or opp["kind"] == "self":
        return "current"
    if opp["kind"] == "exploiter":
        return opp.get("path") or exploiter_key(cfg)
    return opp["path"]


def git_info() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        subject = subprocess.run(["git", "log", "-1", "--format=%s"], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "warcraftsim"], cwd=root, capture_output=True,
                                    text=True, timeout=10).stdout.strip())
        return {"commit": commit, "subject": subject, "dirty": dirty}
    except Exception:  # noqa: BLE001
        return {}


def value_bins_error(args) -> str | None:
    """--value-bins' flags: what is wrong with them (main's ap.error), None when nothing is."""
    if not args.value_bins:
        return None
    if args.value_bins < 2:
        return f"--value-bins {args.value_bins}: 0 (a scalar value) or at least 2 bins"
    if not args.value_max > args.value_min:
        return f"--value-min {args.value_min} --value-max {args.value_max}: the span's top above its bottom"
    if not args.value_sigma > 0 or not args.value_init_width > 0:
        return "--value-sigma and --value-init-width: above 0"
    if args.reward_parts:
        return "--value-bins with --reward-parts: not supported (the exploiters' batches have no returns per part)"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", type=Path, required=True, help="a behavior-cloned policy (fullgame/bc.py) or checkpoint")
    ap.add_argument("--eval-games-per-actor", type=int, default=0,
                    help="each actor's extra games that only evaluate: the real game against the built-in AI (normal "
                         "or insane, races at random), never advised, nothing trained on; episodes have eval: true "
                         "(the real-game yardstick sooner and steadier, the training's mix unchanged)")
    ap.add_argument("--inputs", type=int, default=1, help="2: also each hero's abilities (level, ready, cooldown, "
                    "learnable) and items, what each building makes, and the time of day (features.set_inputs; older "
                    "checkpoints read them with zero weights)")
    ap.add_argument("--inputs-summary", type=int, default=0, help="1 (with --inputs 2 or 3): 15 summary numbers more in "
                    "the global vector after the clock, from what the player sees (features.View.summary): the enemy "
                    "towers it knows, their hit points and those near the enemy's main hall; the enemy air seen in the "
                    "last 60 s and its cost, its own units that hit air and their cost; its gold workers per worked mine "
                    "(mean, max), its workers on gold, on lumber, idle and building, its gold and lumber gathered in the "
                    "last 60 s (docs/proposals/loss-analysis-2026-11-28.md, item 3). A network loaded without them reads "
                    "them with zero weights (model.adapt_config); 0: the global vector as before")
    ap.add_argument("--inputs-camps", type=int, default=0, help="1 (with --inputs 2 or 3): the map's creep camps as a "
                    "player knows them, 16 camps x 9 numbers more in the global vector after the clock and "
                    "--inputs-summary's (features.CAMPS, herorules.CampSlots: the map's creeps at the first look, then as "
                    "seen; the camps in the order of their distance from the player's start): each camp's place, its "
                    "strength left over its first look's and sqrt(strength / 250), cleared, the nearest hero's group over "
                    "twice the camp (log2 / 4) and whether --econ-masks bit 2048's test lets that hero in, that hero's "
                    "distance / 10000, the seconds since it was seen / 300 (docs/proposals/creeping-analysis-2026-11-29.md, "
                    "proposal 1). A network loaded without them reads them with zero weights (model.adapt_config); "
                    "episode rows: camps_cleared_at. 0: the global vector as before")
    ap.add_argument("--neutral", type=int, default=0, help="the neutral buildings' wares as orders (a tavern's heroes, "
                    "mercenaries, the goblin merchant's items: protocol.Buy) and the tavern heroes' skills and spells "
                    "(neutral.py: every network loaded grows to the extended vocabulary); 2: no mercenaries")
    ap.add_argument("--z-mix", type=int, default=0, help="a target's army mix as an input (each item's share of its "
                    "army units, strategy.mix; the strategy block grows) and in its reward (--z-mix-reward)")
    ap.add_argument("--z-mix-reward", type=float, default=0.0, help="--z-mix: the strategy potential's term for the "
                    "army trained against the target's mix (minus this times their total variation, 0 to 1)")
    ap.add_argument("--macros", type=int, default=0, help="the agent's own orders for what the game spreads over many "
                    "(macros.py: 1 expand, creep, mix; 2 also pick up, a hero takes the items lying near; 3 also a skill "
                    "point left unspent 10 s is spent as the built-in AI would; every network loaded grows to them)")
    ap.add_argument("--fine-points", type=int, default=0, help="S (odd, e.g. 7): finer point targets, each point bin cut "
                    "into S x S sub-cells that a fine head picks given the x and y bins (model.grow_fine: the policy "
                    "grows one, its last layer zero, its bias --fine-centre's prior; the anchor and past snapshots "
                    "without one play their bins' centres, as before). 0: the bins alone (a policy with a fine head: "
                    "its size)")
    ap.add_argument("--fine-centre", type=float, default=0.9, help="--fine-points: the grown fine head's chance of the "
                    "middle sub-cell (the bin's centre, the point as before) at the start; 1 / S^2 or less: uniform")
    ap.add_argument("--spells", type=int, default=0, help="1: the melee heroes' spells the demonstrations never gave "
                    "(War Stomp, Hex, Banish, Far Sight, Scout; spells.py) as orders: every network loaded grows to "
                    "them, rare at first, only the hero with the ability may give one (needs --neutral)")
    ap.add_argument("--obs-full", type=int, default=0, help="1: what a person playing sees that the inputs lacked "
                    "(fullgame/obsfull.py; docs/reference/observation-coverage.md): each unit's state (stunned, snared, "
                    "polymorphed..., its magic buffs, its buffs, move speed and armor now), upgrade levels as tooltips show "
                    "them, a hero's items and charges, production and construction progress, and corpses, items on the "
                    "ground and area spells in progress as entities (the harness's events 101-109, the shim's buff lists); "
                    "the maps' creep types the vocabulary lacked. A network loaded grows to them with zero weights, the new "
                    "entity kinds hidden by an attention bias of -30 (--obs-fade), out of the target pointer (needs "
                    "--neutral)")
    ap.add_argument("--obs-fade", type=int, default=0, help="--obs-full: the new entity kinds' attention bias rises from "
                    "-8 to 0 over this many of the learner's updates (published with the weights; 0: kept at -30, hidden)")
    ap.add_argument("--full-vocab", type=int, default=0, help="1: every order a player can give that the vocabulary lacks "
                    "(fullvocab.py, from the game's tables: units, towers, research, unit abilities with their autocast "
                    "and morph pairs, patrol, hold position, attack ground, rally points, dropping, giving, selling and "
                    "picking up items, the goblin laboratory; scripts/order_coverage.py): every network loaded grows to "
                    "them, each rare at first (its category's bias below no order), masked by tech, mana and cooldown "
                    "(needs --neutral, --spells 1 and --shop-items 1)")
    ap.add_argument("--shop-items", type=int, default=0, help="1: the race shops' items as orders (arcane vault, voodoo "
                    "lounge, tomb of relics, ancient of wonders: potions, salves, rods, staffs, orbs; shopitems.py), and "
                    "every item slot's use in the form the item takes (on itself, a unit, a point): every network loaded "
                    "grows to them, rare at first; a hero buys at its side's finished shop, walking there, with a free "
                    "slot and what the item needs (needs --neutral)")
    ap.add_argument("--z-shop", type=int, default=0, help="K: the targets' items bought (the pool's K race-shop items "
                    "per race, strategy.py --z-shop): their first purchases in the strategy block's end (2 K inputs, "
                    "older networks grow them with zero weights) and in the strategy reward as other items; the target "
                    "builder buys a due one with a hero near the shop (needs --shop-items and a pool with them)")
    ap.add_argument("--memory-fade", type=int, default=0, help="inputs 3: the remembered enemies fade into the learner's "
                    "attention over this many updates (its bias on them from -8 to 0; older networks and the anchor "
                    "keep them hidden at -30); 0: as loaded")
    ap.add_argument("--teach-coef", type=float, default=0.0, help="--teach: the cloning loss's weight on the heuristic "
                    "teacher's lessons alone (rare among the target builder's labels: under --opd-coef they barely moved "
                    "the new orders)")
    ap.add_argument("--opsd-share", type=float, default=0.0, help="self-distillation with privileged information (the "
                    "user's idea): this share of the learner's training games act on the privileged view (every enemy "
                    "unit, the opponent's resources: the network learns to use it); never in evaluation")
    ap.add_argument("--opsd-coef", type=float, default=0.0, help="the other games' steps: a KL from the same network's "
                    "orders given the privileged view (no gradient through it) to its orders given the player's")
    ap.add_argument("--scenarios", default="", help="scenarios (scenarios.py: clash, raid, rich, natural, base2; late.py: late; "
                    "comma-separated; one named twice is drawn twice as often) a share of the training games start in "
                    "(late: games between agents only, else a game from the start; base2: the agents' sides with their "
                    "naturals running, in a game against the built-in AI only the learner's; dry: both mains with "
                    "25-60%% of their gold, both naturals' camps cleared: expand or lose the income)")
    ap.add_argument("--scenario-share", type=float, default=0.0, help="--scenarios: the share of the training games")
    ap.add_argument("--late-capture", type=float, default=0.0, help="late-game starts (late.py): this share of the "
                    "training games give their state at a game minute drawn in --late-minutes, a line of the run's "
                    "late-states.jsonl (none from a decided game or a late start)")
    ap.add_argument("--late-minutes", default="8,16", help="--late-capture: the range of the game minute captured")
    ap.add_argument("--real-agents", type=float, default=0.0, help="this share of the training launches between agents "
                    "(self, past snapshots) play --eval-map's real game, every game from a late state of the real map "
                    "(none that fits: from minute 0). The base loses past 18 minutes of the real game (102 of 118 losses "
                    "against insane, fgself-201), and its late starts were all on the training map")
    ap.add_argument("--real-late-minutes", default="", help="the real game's games (--real-share's, --real-agents'): the "
                    "range of the game minute --late-capture takes their state at (empty: --late-minutes)")
    ap.add_argument("--real-late-from", type=float, default=-1.0, help="late starts in the real game: only states "
                    "captured at this minute or later (-1: --late-from)")
    ap.add_argument("--late-from", type=float, default=0.0, help="the late starts: only --late-states' states captured at "
                    "this game minute or later (0: all). The base loses past 18 minutes (102 of 118 losses against insane, "
                    "fgself-201), and --late-minutes 8,16 were set for echofast2, where those were late")
    ap.add_argument("--late-states", default="", help="the scenario \"late\" (--scenarios ...,late): the files of "
                    "captured states it starts from (comma-separated; each read again for new lines every 10 minutes), "
                    "a state of the game's map and races whose start locations are the game's. PATH:W: that file's "
                    "states are a share W of the late starts (e.g. people's, runs/fullgame/late-states-human-129.jsonl:0.5"
                    "; late.States), the files without a weight share the rest; without weights all states alike")
    ap.add_argument("--drills", default="", choices=("", "fortress"), help="fortress drills (fullgame/drills.py; "
                    "docs/proposals/robotics-literature-2026-12-01.md idea 1): --drill-share of the training launches "
                    "start at the undead fortress (a captured state, --drill-states) with the learner's side a human, "
                    "orc or night elf attacker, at its race's stage (S0: 4-6 siege units placed, the towers at half "
                    "hit points; S1: full towers; S2: the siege building and tier done, +600 gold +300 lumber; S3: the "
                    "tier-2 hall; S4: the state as captured), a race's stage up after its last 30 drills scored above "
                    "0.55, down below 0.2. The opponent the league's draw over itself and its past snapshots as undead; "
                    "untaxed, no target, no reward of their own. Empty: none")
    ap.add_argument("--drill-share", type=float, default=0.0, help="--drills: the share of the training launches (drawn "
                    "before the league's kind: 0.1 is ~1,100 of the ~10,800 games of 27M steps)")
    ap.add_argument("--drill-states", default=drills.DEFAULT_STATES, help="--drills: the fortress states "
                    "(scripts/fortress_states.py; the box's games need it there too: scripts/box_games.sh copies it)")
    ap.add_argument("--late-z", type=int, default=0, help="2: as 1, only the winner's plan (the other side no target; fgself-169's 1 had the winners' and the losers': with a target 38%%, head to head 42%%). 1: in a late start from a state with plans (scripts/"
                    "late_from_demos.py --plans 1: people's games), each trained side's target is what that person went on "
                    "to make from then (late.plan_target, with --z-pool's slots); a state without plans: no target, no "
                    "input (0, as before: no target or reward in a late start, the input drawn before it stays)")
    ap.add_argument("--eval-human", type=int, default=0, help="1: evaluation games of the current policy from a slot at a "
                    "person's income too (current+human; since 2026-10-26 every agent slot is at a person's income, "
                    "agent_difficulty, so these are the same games as current's)")
    ap.add_argument("--macros-off", default="", help="macro orders masked, comma-separated (mix, creep, expand): the "
                    "policy learns their low-level orders itself, from the lessons and rewards")
    ap.add_argument("--spells-bias", type=float, default=0.0, help="a fork's start (--start-weights): each spell's order "
                    "logit set to no order's less this (spells grown at -8 were never sampled; 0: as loaded)")
    ap.add_argument("--army-lesson", type=int, default=0, help="1 (with --teach): audit 16's army lesson: once enemy air "
                    "units were seen and too few of the army hit air, the race's anti-air unit it has least of; else (no "
                    "target mix) at tier 2 with an army of one type, a tier unit (teacher.ANTI_AIR, TIER_UNITS; against 4+ "
                    "air units the policy won 1 of 232)")
    ap.add_argument("--upgrade-lesson", type=int, default=0, help="1 (with --teach): audit 16's upgrade lesson: from 8 "
                    "game minutes (times --lesson-time-scale) the idle blacksmith / war mill / graveyard / hunter's hall "
                    "researches the next weapon or armor level of the army's main class (1.06 levels a game, the AI 3.72)")
    ap.add_argument("--creep-lesson", type=int, default=0, help="1 (with --teach): audit 16's creep lesson: from 3.5 game "
                    "minutes (times --lesson-time-scale), healthy heroes, 6+ army units and no enemy army near its halls: "
                    "the heroes and the army near them attack-move to the nearest camp they are 2x stronger than (0-2 "
                    "creeps a game, the AI 13-20); 2: the heroes only")
    ap.add_argument("--hunt-press", type=float, default=0.0, help="--hunt-lesson: from this game second the lesson presses: "
                    "an army of 4 and no enemy army unit seen for 45 s are enough (whatever it cleared, enemy buildings "
                    "in view too), the whole army goes to the nearest enemy building it knows, else a mine not seen "
                    "lately, else the enemy's start (0: the hunt lesson's own conditions, which met 8%% of the games "
                    "between agents; a side far ahead called its army home again and again)")
    ap.add_argument("--creep-lesson-cap", type=int, default=0, help="--creep-lesson: none for the rest of a game once the "
                    "side has killed this many creeps (0: no cap: ~13 lessons a game, the army left for the camps whatever "
                    "else went on, fgself-245)")
    ap.add_argument("--creep-lesson-until", type=float, default=0.0, help="--creep-lesson: none after this many game "
                    "seconds (times --lesson-time-scale; 0: all game)")
    ap.add_argument("--lesson-time-scale", type=float, default=0.0, help="audit 16's lessons' game times scaled (0: "
                    "teacher.pace, 0.5 on faster rules such as echofast2, else 1)")
    ap.add_argument("--hunt-lesson", type=int, default=0, help="1 (with --teach): the hunt lesson: no enemy building in "
                    "view, no enemy army seen for 2 minutes, 3 or more of the buildings it saw gone and an army: half the "
                    "army attack-moves to the nearest building it remembers, else to the nearest gold mine not in sight "
                    "lately (teacher.py; ties at 40 minutes with the winner's army at a dead main: scripts/hunt_probe.py); 2: only "
                    "in games between agents (the ties are there; fgself-175's lesson in every game cost ~9 points "
                    "against insane)")
    ap.add_argument("--spell-lesson", type=float, default=0.0, help="X (with --teach): the hero spell lesson: a hero's "
                    "area spell (blizzard, flame strike, shockwave, impale, carrion swarm, breath of fire, ...), nova "
                    "(thunder clap, war stomp, fan of knives, ...), immolation, or spell on an enemy hero (mana burn, "
                    "hex, sleep, entangling roots, ...), when a person would cast it (3 units in its area in reach; "
                    "immolation on in a fight, off after; an enemy hero in reach), labelled with chance X at most every "
                    "10 s a hero's spell (teacher.SPELL_LESSONS; the masks allow them, the policy gave them ~1e-4-1e-3 "
                    "of its probability there: 2026-11-11). 0: none")
    ap.add_argument("--teach-floor", type=float, default=0.0, help="P: the labels of attacks on a unit and of the spell "
                    "lesson's spells push only while the unit's chance of the order is under P (selfplay.teach_floored: "
                    "a lesson makes a rare order possible, RL decides how much of it pays; fgself-218's uncapped attack "
                    "lesson spread the order to every unit). 0: no floor")
    ap.add_argument("--teach-floor-orders", default="attack,spells", help="the orders --teach-floor caps: attack (on a "
                    "unit), spells (the spell lesson's), halls (the expansion lesson's halls and haunted mine), army (the army lesson's "
                    "anti-air and tier units' train orders), upgrades (the upgrade lesson's weapon and armor research), moves (the "
                    "attack-move's lessons, the creep lesson's: the place alone is taught, under --teach-floor-place; the order never), "
                    "harvest (a harvest on a unit, the expansion lesson's workers: which mine alone is taught, under "
                    "--teach-floor-pointer; the order never), workers (the races' workers' train orders and a move at a "
                    "point on the teacher's own lessons: the early expansion lesson's worker for the new mine, an "
                    "acolyte's walk to a mine it does not see; a target builder's labels of them are not capped)")
    ap.add_argument("--teach-floor-place", type=float, default=0.0, help="--teach-floor-orders moves: the floor on an "
                    "attack-move lesson's place, its point's chance given an attack-move (0: --teach-floor's)")
    ap.add_argument("--teach-floor-pointer", type=float, default=0.0, help="--teach-floor-orders harvest: the floor on a "
                    "harvest lesson's mine, its pointer's chance given the harvest order (0: --teach-floor-place's, else "
                    "--teach-floor's)")
    ap.add_argument("--eval-handicap", default="", help="the handicap ladder: taxes on the policy's side in evaluation "
                    "games against the AI, e.g. 0.25,0.5 (it gathers that much less; a fixed yardstick with room above "
                    "the untaxed insane AI's ~0.95). Their rows: eval_key '<key> @-25%%', opponent '... (real, agent -25%%)'")
    ap.add_argument("--eval-handicap-share", type=float, default=0.0, help="the share of the evaluation matchups against "
                    "the AI played with one of --eval-handicap's levels (every policy plays the matchup at that level)")
    ap.add_argument("--eval-replay-every", type=float, default=0.0, help="M: an evaluation game's replay and trace saved "
                    "every M minutes (not rendered: the dashboard's Replays page lists them as kind 'eval', to render on "
                    "request). 0: none, as before")
    ap.add_argument("--hero-xp-value", type=float, default=0.0, help="V: the shaping's material counts each living hero's "
                    "experience at V a point (creeping pays as it happens: a creep is neither side's material; the "
                    "learner killed ~1 creep a game, the insane AI 3-8). 0: none")
    ap.add_argument("--building-hp-value", type=float, default=1.0, help="W: a finished building's missing hit points "
                    "count W of their share of its cost in the shaping's material (1: as before, damage pays at once; "
                    "0: a building is worth its cost while it stands, so chipping one pays nothing until it falls)")
    ap.add_argument("--unit-hp-value", type=float, default=1.0, help="W: as --building-hp-value for units and heroes (0: a "
                    "unit is worth its cost until it dies: the kill pays, not the damage; the user, 2026-11-21: units left "
                    "alive at low hit points)")
    ap.add_argument("--worker-value", type=float, default=1.0, help="W: the shaping's material counts each worker W times "
                    "its cost, both sides' (killing the enemy's workers pays more, losing one's own costs more; audit 20: "
                    "long games were won where the AI's economy broke). 1: as before")
    ap.add_argument("--first-hero-weights", default="", help="the teacher's first hero (a game without a target) drawn with "
                    "these weights, e.g. Ofar:4,Hamg:4 (others 1; empty: a third each, as before). Audit 20: the first hero "
                    "decided orc and human games (Far Seer 0.93 against 0.40-0.62, Archmage 0.95 against ~0.77)")
    ap.add_argument("--hero-picks", default="", help="the hero rule (policyspec.py) on every agent side of the training "
                    "games (the learner's, its past snapshots' and exploiters'; never the built-in AI's): until the side's "
                    "first hero is trained or hired, every other hero class is masked (altar and tavern), so its first "
                    "hero is the table's. A preset (best-2026-12-01: orc Far Seer, human Archmage, night elf Demon Hunter "
                    "vs human and orc and Priestess vs night elf and undead, undead Dreadlord vs human and undead and Death "
                    "Knight vs orc and night elf), a JSON object {own race: hero code or {opponent race: hero code}} or "
                    "its file. The teacher's first hero lesson follows it. Empty: off")
    ap.add_argument("--late-expand", default="", help="the late second mine (policyspec.py's late_expand, lateexpand.py) "
                    "on every agent side of the training games (as --hero-picks: the learner's, its past snapshots' and "
                    "exploiters'; never the built-in AI's) and the current policy's in evaluation: once the side's main "
                    "mine holds under this share of a full one, its base is safe and its bank covers the hall, the "
                    "harness takes its natural (the army clears the camp under the teacher's checks, the expand order "
                    "builds the hall at people's spot, the dry main's gold workers move over); once a game, no labels. "
                    "A share (0.3), a JSON object ({\"below\": 0.3} or by own race) or its file. Empty: off")
    ap.add_argument("--attack-lesson", type=float, default=0.0, help="X (with --teach): attacks on a unit where the "
                    "engine's attack-move picks last (workers have its lowest priority; the policy attack-moves, ~1%% of "
                    "its attacks on a unit): an enemy worker in reach of the side's army with no enemy army unit near it, "
                    "or a hurt enemy hero (under 40%% of its hit points) in reach; the nearest 3 army units labelled to "
                    "attack it, looked at every 5 s, given with chance X (teacher.ATTACK_*). 0: none")
    ap.add_argument("--militia-lesson", type=int, default=0, help="1 (with --teach): human's militia lesson: militia "
                    "and no enemy unit near them nor a hall, the hall ends the town bell (audit 16: militia idled, their "
                    "back to work refused, in 175 of 207 human games)")
    ap.add_argument("--teach-ramp", type=int, default=100, help="updates after the value warm-up over which the labels' "
                    "weight (--teach, --opd-*) rises from 0 to full (none during the warm-up; audit 17: one new lesson "
                    "alone had moved a fork's policy by KL 0.07-0.16 in its first updates); 0: full at once")
    ap.add_argument("--burrow-lesson", type=int, default=0, help="1: orc's burrow stand-down lesson (--teach 4's) without "
                    "--teach 4's lumber lesson in every game (audit 16: games with 200+ orders to peons inside burrows won "
                    "0 of 69)")
    ap.add_argument("--z-decided", type=float, default=0.0, help="a won game's strategy potential (the target reward) "
                    "taken as when the opponent's material first fell below this share of the side's (0: off; e.g. 0.15): "
                    "target items made while a beaten opponent is kept alive earn nothing (the user saw night elf leave "
                    "undead's last mine alone while it finished target items)")
    ap.add_argument("--saturation-lesson", type=int, default=0, help="1: the lumber lesson (--teach 3) also whenever "
                    "a side has more workers than its finished halls' mines take (teacher.SATURATED each), not chopping "
                    "nor building: one is sent to chop (the user saw human's peasants queue at the mine)")
    ap.add_argument("--revive-lesson", type=int, default=0, help="1: with --teach, a lesson to revive a dead hero at the "
                    "side's finished altar whenever the policy could (its order's mask: the money, the food, the death "
                    "~8 s ago, no revival under way; heroes stayed dead in 48%% of 143 deaths of fgself-150..156's "
                    "recorded games, and the policy chose the revival in 2.4%% of the steps it could pay for it). "
                    "--econ-masks 2 (bit 2; 3 with the economy masks) keeps the revival's gold from other orders")
    ap.add_argument("--expand-lesson", type=float, default=0.0, help="the teacher's expansion lessons (--teach) in every "
                    "game, a target's or not, once the main gold mine holds less than this share of a full one (0: only a "
                    "target's due expansion; audit 15: on echofast2 the main ran dry at 12-13 minutes, unexpanded)")
    ap.add_argument("--expand-lesson-from", type=float, default=0.0, help="S: in a game without a target the teacher's "
                    "expansion lessons from game second S (a real game's; times the teacher's pace on faster rules), once "
                    "the side has a living hero and 6 army units and no enemy army in sight near its halls, then for the "
                    "rest of the game: the camp (the heroes and the army near them, when twice its strength), the hall, "
                    "the workers sent there and trained for it (teacher.Teacher._early_camp, _early_workers, _early_train; "
                    "scripts/expand_probe.py). 0: none. In a late start (its clock starts at 0) S less the state's "
                    "minute. Meant with --teach-floor-orders halls,moves,harvest,workers")
    ap.add_argument("--expand-lesson-share", type=float, default=1.0, help="--expand-lesson-from: the share of the "
                    "sides without a target that get it (drawn a side a game)")
    ap.add_argument("--expand-lesson-until", type=float, default=0.0, help="--expand-lesson-from: no camp or hall lesson, and "
                    "nothing kept for the hall, after this game second (times the lessons' pace; a hall taken still gets "
                    "its workers). 0: no limit (fgself-254 expanded at 15.7 minutes and lost to insane: the money came "
                    "out of the army while the AI attacked, the income after the game was decided)")
    ap.add_argument("--expand-lesson-reserve", type=int, default=0, help="--expand-lesson-from: while the hall is due "
                    "(the natural free, its camp gone, no builder on its way) its cost is kept from the side's other "
                    "paid orders, as a target's builder keeps its next item's (the view's reserve), for this many steps "
                    "a game at most. The hall's lesson is given only when the policy could pay for it, and it banks "
                    "nothing: 65 of 2,520 due steps (scripts/expand_probe.py). 0: nothing kept")
    ap.add_argument("--econ-masks", type=int, default=0, help="bit 1: mask a tech building's build order (features."
                    "ECON_TECH: a slaughterhouse, a sanctum, a workshop...) while a copy the player has is idle (making "
                    "nothing, under construction, or a worker on its way), and the worker's train order once the "
                    "player has as many as its mines need (features.worker_cap: 5 a mine and lumber workers; audit 12). "
                    "Bit 2 (2, or 3 with bit 1): a dead hero the altar would take now (food free) keeps its revival's "
                    "gold from the player's other paid orders (View.revive_reserve; in 94%% of the steps with a hero "
                    "dead the player had less gold than its revival). Bit 4: night elf's wisps beside its mines' 10 (~8 "
                    "choppers), not 15 (features.LEAN_REST). Bits 8, 16, 32 (View.chores; audit 16): Detonate only "
                    "with an enemy summon near a wisp; repair only on a building below 70%% or damaged with an enemy "
                    "near; human's call to arms only with an enemy near a hall, its end and back to work only with militia. "
                    "Bit 64 (View.futile; audit 17): orders the game refuses: a harvest at full (or just refused) haunted "
                    "and entangled mines, Death Coil and Holy Light on targets they can't take, a burrowed crypt fiend's "
                    "or stone gargoyle's orders but its way back (by type), an item slot's use with no item there usable "
                    "without a target (and sent as the item's use: the slot's order is refused). Bit 256 (features."
                    "TREE_HARVEST): a peasant's, peon's, ghoul's or wisp's right-click on a tree sent as the harvest "
                    "order: right-clicked, the game shows its current order as smart for its whole first trip, no "
                    "harvester to the agent, and the policy moved it away and sent it back every step (undead's first "
                    "ghoul in target games: scripts/ghoul_probe.py). Bit 512 (features.GOLD_CAP; the weakness analysis "
                    "of 2026-11-28: human and orc stacked 7-12 workers on one mine): human's and orc's gold mines take "
                    "5 gold workers (6 while one walks there from 1,000 or farther: teacher.SATURATED). A gold harvest "
                    "or a worker's right-click on a full mine is not sent, the worker harvests the tree nearest the "
                    "mine's hall instead (one chopping already: nothing); the harvest order class is masked while every "
                    "mine a hall of the player's works is full; a worker the computer slot's engine sends to a full "
                    "mine by itself (a new or idle one) goes to the trees too. Episode rows: gold_full_masked, "
                    "gold_full_engine, gold_full_lumber, gold_full_steps. Bits 1024 and 2048 (herorules.py; the weakness "
                    "analysis' hero-death records: 1.6 deaths a game, 53%% with a town portal unused, 38%% far from the "
                    "army, a quarter of those to creeps), all races. 1024 (features.HERO_ESCAPE), a town portal escape: "
                    "a hero holding a portal, below 35%% of its hit points and lower than 2 s before, in a fight it is "
                    "losing (the strength, teacher._power, of the enemy and creep units it sees within 900 above 1.5 "
                    "times its own side's there) with no hall of the player's within 1,200, reads the portal to its "
                    "nearest finished hall, at most once in 30 s; it replaces the policy's order to the hero, whose "
                    "orders then wait out the cast. 2048 (features.CAMP_MASK), no lone hero into a stronger camp: a "
                    "hero's attack (attack-move, patrol, attack, a right-click on an enemy or a creep) within 600 of a "
                    "creep camp's centre is not sent while the hero and the player's units within teacher.ESCORT are "
                    "not teacher.CREEP_MARGIN times the camp's strength, or the hero has no army near and the camp is "
                    "stronger than it (the camps: the map's creeps at the first look, then as the agent sees them). "
                    "Episode rows: tp_escapes, tp_escapes_home (the hero by its hall after the cast), "
                    "hero_camp_masked; a hero death within 30 s of an escape has escape_s. 4096 (with 1024; "
                    "features.ESCAPE_LATE): the escape below 15%% of the hero's hit points instead of 35%% (the portal's "
                    "cast makes the hero immune: it need only start before the death). 8192 (features.BUY_MASK; the items "
                    "analysis of 2026-11-29: a buy is a committed walk, a median 25 s to the merchant, 34%% never "
                    "delivered, the hero dead within 30 s after 16-24%%), no detours, no futile buys: a hero's item "
                    "bought only with a shop that sells it (its race's finished shop, the goblin merchant) within 1,000 "
                    "of it (shopitems.BUY_NEAR), no dust of appearance before the player has seen an enemy unit that can "
                    "turn invisible (blademaster, shade, sorceress, crypt fiend, archer, huntress, priestess of the "
                    "moon), never the tome of retraining, no second town portal or dust while the hero holds one; with "
                    "1024 no town portal sold. In the network's mask while no hero of the player's may buy it "
                    "(View.buy_masks: acting and the update alike), the hero given the order checked by the agent (not "
                    "sent); the teacher's town portal lesson only within 1,000 of the merchant. Episode rows: "
                    "buys_masked (by reason: tome, dust, held, far), sells_masked, buy_classes_masked. Always, the bit "
                    "or not: an escape or a town portal ends a buy walk (the policy's orders reach the hero after the "
                    "cast). "
                    "16384 (with 2048; features."
                    "CAMP_MOVES; the creeping analysis of 2026-11-29: 412 of 492 hero deaths to creeps were to the "
                    "goblin merchant's guard, the hero alone on a shopping trip): bit 2048's test also on a hero's move "
                    "and right-click on a point or unit (one's own, a neutral one, a remembered enemy's place) and on its "
                    "buy at a shop (the one it would walk to) within 600 of such a camp. Episode rows: "
                    "hero_camp_masked_moves, hero_camp_masked_buys")
    ap.add_argument("--order-masks", type=int, default=0, help="orders the game refuses, masked (ordermasks.py; bug "
                    "finder 10: fgself-225's refused orders). Bit 1: a unit-target spell's or ability's target only on "
                    "the entities its AbilityData targs1 lets it take (its side, the caster itself, a building, air or "
                    "ground, a hero, a machine, an ancient), and the order only while one in view does (in the "
                    "network, from the entities' features: acting and the update alike). Bit 2: a toggle against its "
                    "state (immolation, mana shield on while on, off while off: --obs-full's buff events; the "
                    "robo-goblin's morph and its way back by form). Bit 4 (with --valid-mask): a skill learned only by "
                    "a hero type that has it (an unknown type, a hexed hero, a summoned clockwerk goblin had learned "
                    "any). Bit 8 (the agent's, not the network's): an attack-move or a move for a unit that reads that "
                    "order already, to within 256 of the point its last one went to, is not sent (the game starts the "
                    "unit's swing over at every new order: attack-moved every step a footman, an archer and a crypt "
                    "fiend never hit, a death knight dealt 30%%; scripts/order_probe.py). Bit 16 (the agent's): a building aimed outside the "
                    "map is not sent (the old point bins' top edge, 1,100 above Echo Isles: a third of the ziggurats, "
                    "refused after taking their cost from the step's budget). Bit 32 (the agent's): a building's cancel "
                    "within 10 steps of a train, research or tier of its the game took is not sent (the policy's train/"
                    "cancel loops: a crypt fiend trained and cancelled 305 times in one game, a hall's first worker 26). "
                    "0: none, as before")
    ap.add_argument("--z-workers", type=int, default=0, help="with --z-build: the builder also orders (taught: labels) "
                    "the race's worker at an idle hall while the side has fewer than its target's workers (its start's "
                    "plus the strategy's trained ones, \"n\"; at most features.worker_cap for its mines), after the due "
                    "items and only with the money they leave (audit 12: the agent trained ~5 where the targets had 13-14)")
    ap.add_argument("--label-norm", choices=("lessons", "units"), default="lessons", help="the teacher's lessons in "
                    "the cloning loss averaged over themselves (lessons: a minibatch with one carries the whole --teach-coef) "
                    "or over the labelled steps' own units, as the builder's labels (units)")
    ap.add_argument("--teach", type=int, default=0, help="a heuristic teacher (teacher.py: a tavern hero with a worker, "
                    "a town portal, a potion when a hero is low) labels the learner's steps, never carried out; "
                    "--opd-coef the labels' weight; needs --neutral 1. 2: with a target, its first hero from the altar "
                    "taught too (when that is its first hero). 3: and lumber, when the target's next item is short of it. "
                    "4: and lumber in games without a builder while the bank's lumber is under half its gold, and (orc) "
                    "a burrow with peons inside stands down when no enemy unit is near it (audit 12)")
    ap.add_argument("--tech-mask", type=int, default=0, help="mask the orders the player lacks the tech for "
                    "(features.TechMask: buildings, tiers, research levels, the hero limit)")
    ap.add_argument("--valid-mask", type=int, default=0, help="mask each hero's orders it can't carry out now: an "
                    "ability not learned, cooling down or without the mana, no skill point, an empty item slot (needs "
                    "--inputs 2)")
    ap.add_argument("--features", type=int, default=fx.F, help="the unit features in use (features.ACTIVE_F): the "
                                                                "rest are zeros (29: as before 2026-10-12, 50: without "
                                                                "the last order, 55: all)")
    ap.add_argument("--eval-checkpoints", type=Path, nargs="+", help="the evaluation games also play these "
                                                                    "checkpoints (each game one of them or the current "
                                                                    "policy, at random; episodes' eval_key): head to "
                                                                    "head, at the same time")
    ap.add_argument("--eval-games", type=int, default=0, help="evaluation games in all instead (as --eval-games-per-"
                                                            "actor; 4: ~600 a hour, each actor's slot cost ~2.5%% of "
                                                            "the training's throughput)")
    ap.add_argument("--rl-dropout", type=float, default=-1.0, help="the network's dropout in the updates (the actors "
                                                                 "act without; -1: the checkpoint's, 0.1 from cloning)")
    ap.add_argument("--eval-ai", default="normal,insane", help="the evaluation games' built-in AI, one of these at "
                                                              "random (a name twice: twice as often)")
    ap.add_argument("--order-temperature", type=float, help="the policy's order head samples at this temperature, "
                                                            "acting and training alike (saved with its checkpoints; "
                                                            "default: the starting weights')")
    ap.add_argument("--target-temperature", type=float, help="the policy's target heads (unit, x, y) sample at this "
                                                            "temperature (model.FullGameNet, acting and training "
                                                            "alike; saved in its checkpoints); default: the "
                                                            "checkpoint's (1.0 before)")
    ap.add_argument("--start-weights", type=Path, help="a new run's starting weights: another run's checkpoint (the "
                                                      "lineage's parent; scripts/selfplay_fork.py); --init stays the "
                                                      "KL anchor and the vocabulary")
    ap.add_argument("--memory", type=int, default=-1, help="1: the policy gets a memory core (a new one does nothing "
                                                            "at first), 0: none; -1: as --init")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--timesteps", type=float, default=50e6, help="agent steps to train on")
    ap.add_argument("--actors", type=int, default=4, help="actor processes (each a GPU context: few, with many games)")
    ap.add_argument("--games-per-actor", type=int, default=8)
    ap.add_argument("--games-per-process", type=int, default=6, help="games of one setup per launch")
    ap.add_argument("--pairs", type=int, default=5,
                    help="games per load of the map, each with two players of its own (GameSetup.pairs): the next "
                         "game starts in 0.1 s, and one in this many reloads the map (1: every game does)")
    ap.add_argument("--scripted-reset", type=int, default=0,
                    help="1: games without the built-in AI restart by script (0.1 s) instead of reloading the map (1 s). "
                         "Not the same game: a player's heroes stay counted through it (after the first game's hero the "
                         "next one needed the second tier, a third was refused), and its food count drifted")
    ap.add_argument("--agent-games-factor", type=int, default=4,
                    help="games without the built-in AI: this many times as many per launch (--ai-share is a share of "
                         "launches; with 0.75 and 4, 43%% of the games are against the AI)")
    ap.add_argument("--map", default="duelrush")
    ap.add_argument("--map-pool", default="", help="training games on these maps, each launch drawing one: "
                    "\"echofast2,lastrefugefast2:0.25,amazoniafast2:0.25\" (a map without a weight: 1). They must play by "
                    "--map's rules; each game's positions in --map's frame (fullgame/mapframe.py). Evaluation games stay as "
                    "--eval-map says. Default: every game on --map")
    ap.add_argument("--races", default="all")
    ap.add_argument("--learner-races", default="", help="the learner's race in training games, weighted (e.g. "
                                                        "human:2,undead:2,orc:1,nightelf:1; evaluation games stay "
                                                        "uniform); '': as --races")
    ap.add_argument("--mirror", type=int, default=1, help="both sides play the same race (on duelrush the races "
                                                           "are far from balanced: night elf beat the others 96%%)")
    ap.add_argument("--eval-fallback", type=float, default=0.0, help="seconds: the evaluation games here wait while "
                    "another machine's games keep arriving (scripts/remote_eval.py marks remote-eval.alive) and play "
                    "when none came for this long (0: they always play)")
    ap.add_argument("--z-pool", type=Path, help="strategy conditioning (AlphaStar's z): the strategies "
                    "(fullgame/strategy.py) a trained side's target is drawn from; the network needs a strategy block "
                    "(scripts/grow_strategy.py)")
    ap.add_argument("--z-share", type=float, default=0.5, help="the share of the learner's trained sides given a "
                    "strategy (the rest and every evaluation game: none)")
    ap.add_argument("--z-modes", type=float, default=0.0, help="more kinds of strategy conditioning (modes.py: no rush, "
                    "rush, expand, workers, creeping, harass, scouting, ...): each kind's chance to be on in a game with a "
                    "target, its switch and parameter in the strategy block (older networks grow it with zero weights)")
    ap.add_argument("--z-mode-reward", type=float, default=0.1, help="--z-modes: the strategy potential's weight of "
                    "one whole violation (a build target's item: --z-reward)")
    ap.add_argument("--z-comp", type=float, default=0.0, help="the army's composition kinds (modes.COMP_KINDS: a cap "
                    "on one unit type's share of the army's food, a basic unit forbidden, a number of the army's types "
                    "by 600 s): each one's chance in a game with a target, paid as --z-modes' (--z-mode-reward), its "
                    "block at the strategy block's end (older networks grow it with zero weights); the target is "
                    "changed to agree (modes.adapt)")
    ap.add_argument("--z-forbid-mask", type=int, default=0, help="--z-comp: 1 also masks a forbidden unit's train "
                    "order until 900 s (undead's ghouls: once 3 live)")
    ap.add_argument("--reward-parts", type=int, default=0, help="GDPO (the user's idea): a value and an advantage per "
                    "reward (outcome, shaping, strategy), each normalized on its own, summed with --part-weights "
                    "(parts_pass; the value head grows, model.split_value)")
    ap.add_argument("--part-weights", default="1,1,1", help="--reward-parts: each part's weight")
    ap.add_argument("--part-floor", type=float, default=0.1, help="--reward-parts: a part's advantages are not scaled up "
                    "past this share of the outcome's spread (a saturated part stays small)")
    ap.add_argument("--z-reward", type=float, default=0.02, help="the strategy reward: its potential is minus this "
                    "per item of the race's list made by one of the side and its strategy by now, not both")
    ap.add_argument("--z-winners", type=int, default=1, help="draw the strategies of players who won (if any)")
    ap.add_argument("--z-enforce", type=int, default=0, help="with --z-pool: a side with a target may only train, "
                    "build and research the target's items (and workers and supply) for the strategies' horizon "
                    "(the availability mask; strategy.allowed)")
    ap.add_argument("--eval-vs", type=float, default=0.0, help="this share of the evaluation launches play the current "
                    "policy against one of --eval-checkpoints (agents both sides, no tax; their rows' eval_key \"vs "
                    "<run>/<checkpoint>\"): a yardstick beyond the built-in AI")
    ap.add_argument("--eval-guide", type=float, default=0.0, help="with --eval-z: the evaluation worker also plays "
                    "current+zg, current+z's games with classifier-free guidance toward the target (model.act: the order "
                    "logits free + w * (with - free)) at this weight w (e.g. 2; 0: none)")
    ap.add_argument("--eval-map", default="", help="the evaluation games' map, if not the training's (e.g. train on "
                    "echofast, evaluate on (2)EchoIsles: the real game); the same map frame")
    ap.add_argument("--eval-z-pool", type=Path, default=None, help="with --eval-map: the strategies its current+z games "
                    "draw from (default --z-pool)")
    ap.add_argument("--grpo-share", type=float, default=0.0, help="GRPO from mid-game branches: this share of the "
                    "training games between agents (the first of a launch, seeded: such games replay exactly) are a "
                    "source; at a random step in --grpo-branch, --grpo-group fresh games replay its commands to "
                    "there and play on with new samples, and each branch's advantages get --grpo-coef times its "
                    "return from the branch less its group's mean (engine notes: determinism; run_branch)")
    ap.add_argument("--grpo-group", type=int, default=4, help="branches per group")
    ap.add_argument("--grpo-coef", type=float, default=1.0, help="the group-relative return's weight in a branch's advantages")
    ap.add_argument("--grpo-seeds", type=int, default=8, help="the seeds games between agents draw from (a built map each)")
    ap.add_argument("--grpo-branch", default="60-480", help="the branch step's range, game seconds")
    ap.add_argument("--z-build", type=int, default=0, help="with --z-pool: the harness starts the target's due "
                    "items that the agent leaves undone, and what they need first (TargetBuilder, the tech tree: "
                    "buildings with a worker near the town hall; units, heroes, research and tiers at an idle "
                    "building; training and current+z evaluation games); 2: a teacher only, its orders labels for "
                    "--z-build-labels and never carried out (the agent has to make its target itself)")
    ap.add_argument("--z-build-labels", type=int, default=0, help="with --z-build and --opd-coef > 0: the builder's "
                    "accepted orders label the agent's step for the distillation loss (only the units it ordered), so the "
                    "agent learns to make its target's buildings and heroes itself")
    ap.add_argument("--z-mode-time", type=float, default=1.0, help="X: the z-modes' deadlines and spans times X (modes.py: "
                    "scout by 120 s, expand 240-480 s, ... are echofast's; 2 on the real map, whose economy runs about "
                    "half as fast: bug finder 9 found twice fgself-201's violations there)")
    ap.add_argument("--z-time-scale", type=float, default=1.0, help="the targets' times scaled (faster rules: e.g. 0.45 "
                    "on echofast, half costs and a third of the build times)")
    ap.add_argument("--eval-z", type=int, default=0, help="with --z-pool: the current policy also plays evaluation "
                    "games with a target strategy (eval_key current+z: the same weights, paired on the same matchups)")
    ap.add_argument("--z-src", default="", choices=["", "human", "ai", "heuristic"], help="draw only the strategies of people's "
                    "replays (human) or of the built-in AI's games (ai); default: both")
    ap.add_argument("--heuristic-share", type=float, default=0.0,
                    help="this share of the training launches between agents play the learner against the hand-written "
                         "player (fullgame/heuristic.py, the user's idea: a scripted opponent stronger than the learner); "
                         "its side plays --heuristic-race and makes no trajectory")
    ap.add_argument("--eval-heuristic", type=float, default=0.0,
                    help="this share of the evaluation launches play the current policy against the hand-written player "
                         "(eval_key 'vs heuristic:<race>': a yardstick that does not move)")
    ap.add_argument("--heuristic-race", default="orc", choices=["human", "orc", "undead", "nightelf"],
                    help="the hand-written player's race (orc is the one tuned: 2026-10-25)")
    ap.add_argument("--heuristic-strategy", default="default",
                    help="its strategy in training games (heuristic.STRATEGIES): 'default' (the race's tuned one), "
                         "'random' (one of the race's drawn per game) or a name; evaluation games always the default")
    ap.add_argument("--teach-heuristic", type=int, default=0,
                    help="1: a target drawn from the hand-written player's games (a pool built from its "
                         "demonstrations: strategy.py --demos) is taught by that strategy: a scripted player of it "
                         "shadows the side and its builds, training, research and tiers label the steps (--teach-coef)")
    ap.add_argument("--exploiter-share", type=float, default=0.0,
                    help="AlphaStar's main exploiter: this share of launches are games between the learner and a "
                         "second network that trains only against it (League; 0: none)")
    ap.add_argument("--exploiter-batch", type=int, default=4096, help="the exploiter's steps per update")
    ap.add_argument("--exploiter-reset", type=float, default=0.7,
                    help="the exploiter's score against the learner (its last 50 games) at which its weights join the "
                         "league and it starts over from the run's starting weights")
    ap.add_argument("--exploiter-adam", choices=("fresh", "saved"), default="fresh", help="the exploiter's Adam state when "
                    "it starts over: fresh (zeroed), or saved: the one the run's starting weights were saved with (zeroed, "
                    "it fell to 0.39-0.40 against the learner in every life of fgself-244)")
    ap.add_argument("--exploiter-timeout", type=int, default=300, help="updates after which it starts over anyway")
    ap.add_argument("--exploiter-z", choices=("off", "life"), default="off",
                    help="life (ROA-Star's conditioned exploiters; needs --exploiter-share and --z-pool): at each of "
                         "its lives' starts the main exploiter draws one strategy per matchup (16, winners first, "
                         "--z-src) and plays every game of that life toward it as its target (its own of the "
                         "matchup, as the learner's targets are built: modes, --z-time-scale); a resume keeps the "
                         "life's (exploiter.z.json). Its snapshots that join the league keep theirs "
                         "(checkpoints/exploiter-<steps>.z.json): every game against them gives their side those "
                         "targets. Episode rows: opp_z, opp_z_miss. off: none")
    ap.add_argument("--exploiter-reset-to", choices=("start", "main"), default="start",
                    help="where a new main exploiter life starts (its launch and each restart): start, the run's "
                         "starting weights (with --exploiter-adam's Adam state); main, the main network's latest "
                         "weights and its Adam state (ROA-Star's exploitative exploiters)")
    ap.add_argument("--exploiter-publish", type=int, default=8,
                    help="the exploiter's updates between the versions new games play (and at a restart): a version a "
                         "game is each another network for the inference loop to run; one every update (~18 s) "
                         "kept ~10 in play and saturated the loop (the main policy's steps 1,600 -> 750 a second)")
    ap.add_argument("--league-exploiters", type=int, default=0,
                    help="AlphaStar's league exploiters: this many more networks, each from the run's starting weights, "
                         "each in --league-exploiter-share of the launches against an opponent drawn from the whole "
                         "league by PFSP (hard, its own results): past snapshots, --league-add's, the current learner, "
                         "the main exploiter; only it trains there. It joins the league for good at "
                         "--league-exploiter-reset or after --league-exploiter-timeout updates, then restarts with "
                         "--league-exploiter-restart's chance. All train in one slot (one set of update graphs, "
                         "~3.5 GB; each adds ~40 MB). Their steps per update and versions: --exploiter-batch, "
                         "--exploiter-publish. 0: none")
    ap.add_argument("--league-exploiter-share", type=float, default=0.05,
                    help="each league exploiter's share of the launches (a launch between agents plays "
                         "--agent-games-factor times a built-in AI launch's games)")
    ap.add_argument("--league-exploiter-reset", type=float, default=0.7,
                    help="its score against the league (each opponent's smoothed score weighted as PFSP draws them, "
                         "after 50 games since it last joined) at which it joins the league")
    ap.add_argument("--league-exploiter-timeout", type=int, default=300,
                    help="its updates since it last joined after which it joins anyway (AlphaStar: either way)")
    ap.add_argument("--league-exploiter-restart", type=float, default=0.25,
                    help="the chance it starts over from the run's starting weights on joining (else it goes on)")
    ap.add_argument("--balance-step", type=float, default=0.02,
                    help="without --mirror: how far a game of the learner against itself moves the tax between "
                         "its two races (League: the winner's income taxed more, towards a 50%% score; 0: no tax)")
    ap.add_argument("--balance-max", type=float, default=0.9, help="the tax between two races at the end of its range")
    ap.add_argument("--win-balance", type=float, default=0.0, help="games between agents (self-play, past snapshots) "
                    "taxed by who is expected to win: a logistic model of the outcome from both sides' races, targets "
                    "and the tax (balance.py), the favoured side's income taxed by the share that evens it out, at most "
                    "this; 0: the races' balance only (--balance-step)")
    ap.add_argument("--value-tax", type=int, default=0,
                    help="1: the value (never the policy) reads each training game's tax, the share of its income the "
                         "opponent loses and the share it loses itself (the AI's by the curriculum, an agent's by "
                         "--win-balance; 0 untaxed and in evaluation games): two numbers after the privileged block, "
                         "their weights zero at first (model.FullGameNet.tax_proj)")
    ap.add_argument("--handicap", type=int, default=50)
    ap.add_argument("--step-seconds", type=float, default=0.5)
    ap.add_argument("--max-minutes", type=float, default=4.0)
    ap.add_argument("--wait-floor-ms", type=int, default=5)
    ap.add_argument("--ai", default="easy,normal", help="built-in AI anchors: difficulties (comma-separated; '' for none)")
    ap.add_argument("--ai-share", type=float, default=0.25, help="share of launches against the built-in AI")
    ap.add_argument("--curriculum", type=float, default=0.75,
                    help="the starting level of the curriculum against the built-in AI (League: the learner's hit "
                         "points up to twice the AI's, then the AI starting late), moved towards a 50%% score; "
                         "-1: none, the real game")
    ap.add_argument("--curriculum-step", type=float, default=0.02, help="how much a loss raises the level (a win lowers it)")
    ap.add_argument("--curriculum-tie", type=float, default=0.0,
                    help="a tie raises the level by this share of a loss's step (0: a tie leaves it)")
    ap.add_argument("--curriculum-delay", type=float, default=120.0,
                    help="the knob at level 1: the AI's late start (seconds; modes hp and delay) or the share of "
                         "its income taken (mode tax, e.g. 0.9)")
    ap.add_argument("--curriculum-below", default="ai", choices=("ai", "learner"), help="mode tax, a level below 0 (--curriculum-floor): "
                    "ai: a bonus to the AI's income (fgself-85: the insane AI with 90%% more still lost ~85%%: the rush wins "
                    "before income matters); learner: the learner's income taxed by -level x --curriculum-delay, as the "
                    "evaluation's handicap rungs (at -25%% the best policies win ~0.5 and lose the long games they reach)")
    ap.add_argument("--curriculum-floor", type=float, default=0.0,
                    help="mode tax: the lowest level; below 0 the tax becomes a bonus to the AI's income (its share "
                         "the level times --curriculum-delay), so a learner that keeps winning meets a richer AI")
    ap.add_argument("--bc-data", type=Path, nargs="*", default=[],
                    help="demonstration collections (e.g. takeover games from the policy's own states) whose cloning "
                         "loss joins each PPO minibatch, times --bc-coef")
    ap.add_argument("--bc-coef", type=float, default=0.02)
    ap.add_argument("--bc-batch", type=int, default=256)
    ap.add_argument("--bc-winners", type=int, default=0, help="the cloning loss: only the side that won each game")
    ap.add_argument("--bc-z", type=int, default=1, help="with --z-pool: the cloning loss's sides with their own strategy "
                    "as the input (strategy.hindsight: what each made and when; AlphaStar's supervised policy learned "
                    "what a strategy means so), the sides the pool lacks left out")
    ap.add_argument("--bc-max-minutes", type=float, default=0.0, help="the cloning loss: only games decided within this many minutes")
    ap.add_argument("--bc-workers", type=int, default=4, help="the cloning loss's data workers (2 kept the learner "
                                                                 "waiting ~18%% of its time)")
    ap.add_argument("--opd-share", type=float, default=0.0,
                    help="on-policy distillation: the share of games (not the real game) in which the built-in AI "
                         "advises the learner's side (protocol.ShadowAI: its orders are labels, undone); the "
                         "learner's steps there get its labels and a cloning loss towards them (--opd-coef)")
    ap.add_argument("--opd-coef", type=float, default=0.05, help="the distillation loss's weight (--opd-share)")
    ap.add_argument("--opd-difficulty", default="normal", help="the advising AI's difficulty (--opd-share; the agent "
                    "slot's too, so its income: not insane, which doubles it)")
    ap.add_argument("--real-share", type=float, default=0.1, help="with a curriculum: the share of launches against "
                                                                   "the built-in AI that play the real game (the yardstick)")
    ap.add_argument("--real-map", type=int, default=1, help="1: --real-share's launches play --eval-map's game when it "
                    "names another map (its map, costs and --eval-z-pool), as the evaluation games; 0: the run's map with "
                    "the AI untaxed (every run before 2026-11-10: on echofast2 they never played Echo Isles' own rules)")
    ap.add_argument("--curriculum-mode", default="hp", choices=("hp", "delay", "tax"),
                    help="the curriculum's knobs (League): the learner's hit points then the AI's late start, the "
                         "late start alone, or a tax on the AI's income")
    ap.add_argument("--self-share", type=float, default=0.5, help="of the agent games: against itself")
    ap.add_argument("--snapshot-every", type=int, default=20, help="updates between league snapshots")
    ap.add_argument("--max-past", type=int, default=12)
    ap.add_argument("--league-add-share", type=float, default=0.25, help="--league-add's opponents' share of the games "
                    "against past snapshots, split evenly between them (the rest: the other snapshots by PFSP)")
    ap.add_argument("--league-add-pfsp", type=int, default=0, help="1: --league-add's opponents split their share by PFSP "
                    "(the ones that beat the learner more: --pfsp's weighting, floor 0.05); 0: evenly")
    ap.add_argument("--league-add", type=Path, nargs="*", default=[], help="checkpoints the league keeps as opponents "
                    "for good (\"fixed:<run>/<steps>\": drawn as past snapshots are, by PFSP; never replaced by newer ones)")
    ap.add_argument("--league-from", help="a new run starts with this run's league (a name under --runs, or its directory): "
                    "its past snapshots that fit (this map's point bins, the same orders) with their records, "
                    "and its curriculum levels and balance (scripts/selfplay_fork.py: the parent's)")
    ap.add_argument("--pfsp", default="hard")
    ap.add_argument("--research-value", type=float, default=0.0, help="the shaping's material also counts this times what "
                    "each player's finished research cost (each level, the game's tables): an upgrade reads as what it "
                    "bought, as a unit does, not as gold gone (0: off; the base made ~0.4 weapon and armour levels a game "
                    "and lost 102 of 118 games past 18 minutes against insane)")
    ap.add_argument("--mana-value", type=float, default=0.0, help="each living unit's mana counts this much material a point in the shaping's potential: a spell spends it at its cast and earns it back by what it destroys, so a wasted cast is no longer free (0: off; the heroes spammed their spells once --spell-lesson taught them, fgself-208/209)")
    ap.add_argument("--teach-point", type=float, default=0.5, help="the weight of a lesson's place (x, y, the fine sub-cell) in the teacher's loss (--teach); 0: the order and the pointer only, as before 2026-11-10 (7dfea5b; fgself-203 with it: 33%% head to head against fgself-197)")
    ap.add_argument("--pfsp-data", type=float, default=0.0, help="PFSP with data (the league plan's item 6): this share of the games against past snapshots untaxed under --win-balance (0: 0.25, as before), and those with a target or in a scenario count in the snapshots' records too (their bias is about the same against each); before, ~1%% of them reached the records (taxed, a target, a scenario each took a game out) and PFSP drew the league about evenly")
    ap.add_argument("--batch-steps", type=int, default=8192, help="agent steps per update")
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--pad-groups", type=int, default=8,
                    help="minibatches are cut from groups of this many, sorted by entity count: they pad to their widest "
                         "step (1: minibatches at random)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--value-bins", type=int, default=0, help="HL-Gauss (Farebrother et al. 2024, 'Stop Regressing'): the "
                    "value head's K logits over K bins uniform on [--value-min, --value-max], trained by cross-entropy on "
                    "the return's Gaussian-smoothed histogram; the value the actors' GAE, UPGO and the statistics read is "
                    "its expectation (0: the scalar value and its squared error, as before). A scalar policy's head is "
                    "converted at the start (model.bin_value: its expected value the old one, state by state); a network "
                    "with bins keeps them. Not with --reward-parts")
    ap.add_argument("--value-min", type=float, default=VALUE_MIN, help="--value-bins: the bins' span, the returns' "
                    "units; returns outside are clipped (train.jsonl's value/clipped). A return is about gamma^(T-t) * "
                    "outcome - shaping * phi_t: fgself-267/268's ended within -5.2..+4.9 at --shaping 0.5")
    ap.add_argument("--value-max", type=float, default=VALUE_MAX, help="--value-bins: the bins' span's top")
    ap.add_argument("--value-sigma", type=float, default=VALUE_SIGMA, help="--value-bins: the target Gaussian's width, in "
                    "bin widths")
    ap.add_argument("--value-init-width", type=float, default=VALUE_INIT_WIDTH, help="--value-bins on a scalar head: "
                    "the first histograms' width (the returns' units), Gaussians around the old value; the cross-entropy "
                    "then pulls on the trunk as the squared error did times 1 / width^2 (--vf-coef 0.5 * width^2: as before)")
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--ref-kl", type=float, default=0.05, help="the KL term towards the initial (cloned) policy")
    ap.add_argument("--ref2", type=Path, default=None, help="a second KL anchor beside --init (a checkpoint of the run's "
                    "vocabulary: a clone of people's games, bc --like-run), with its own weight and direction")
    ap.add_argument("--ref2-kl", type=float, default=0.0, help="--ref2's KL term's weight (0: none)")
    ap.add_argument("--ref2-kl-mode", default="forward-acting", choices=["reverse", "forward", "forward-all", "forward-acting"],
                    help="--ref2's term's direction and heads, as --ref-kl-mode")
    ap.add_argument("--ref-kl-units", default="all", choices=["all", "macro"], help="the units the anchor's KL term "
                    "takes: all, or macro (workers and buildings only: the army and the heroes free of the anchor; the "
                    "anchor probe found 73%% of the term on them and the anchor's known value on production)")
    ap.add_argument("--ref-kl-mode", default="reverse", choices=["reverse", "forward", "forward-all", "forward-acting"],
                    help="that term's direction and heads (model.anchor_kl): reverse KL over the orders (as before), "
                         "forward KL over the orders (AlphaStar's direction: rare orders keep their weight), "
                         "forward over the orders and their targets, or forward-acting: as forward-all with the orders "
                         "given one (no 'none'), weighted by the policy's chance of giving one (an anchor cloned from "
                         "people: what to order, never whether to)")
    ap.add_argument("--value-warmup", type=int, default=-1, help="first updates: the value head only (default: 10, "
                                                                  "2 when BC trained the value head)")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--noise-scale", type=int, default=10, help="every this many updates, the gradient noise scale "
                    "(grad/noise_scale, in agent steps: the critical batch size's estimate; NoiseScale) from an extra "
                    "pass over the batch without steps (0: never); also per part of the network and in Adam's metric")
    ap.add_argument("--noise-terms", type=int, default=50, help="every this many updates (a multiple of --noise-scale), "
                    "the noise scale of each loss term too (policy, value, KL: a backward pass each)")
    ap.add_argument("--bf16", type=int, default=1, help="the updates' matmuls in bfloat16")
    ap.add_argument("--game-cuts", type=int, default=0, help="the training games' W3SIM_CUTS (shim/cuts.c: equivalent "
                                                            "speedups of the game's own code; 1529: all verified ones, "
                                                            "~28%% less CPU a game step); 0: none. Bits from 2^44 on "
                                                            "are approximations (shim/approx.c, not the real game: "
                                                            "only with the user's approval; evaluation games drop them)")
    ap.add_argument("--unit-credit", type=float, default=0.0, help="each own unit's advantage also gets this much of "
                                                                 "a share of its own (OpenAI Five's team spirit: the "
                                                                 "material it lost and killed over the next few steps, "
                                                                 "relative to the step's other units, normalised); 0: "
                                                                 "the step's advantage for all its units")
    ap.add_argument("--unit-gamma", type=float, default=0.8, help="the discount of that share's return (0.8: ~5 steps)")
    ap.add_argument("--upgo", type=float, default=0.0, help="each step's advantage also gets this much of its UPGO "
                                                          "advantage (AlphaStar: the return follows the trajectory "
                                                          "while the actions after did at least as well as the value "
                                                          "expected, else the value; normalised); 0: off")
    ap.add_argument("--shared-noise", type=float, default=0.0, help="this share of the games (per game, at random) "
                                                                  "sample each policy side's units' targets (unit, x, y) "
                                                                  "with one noise vector a step (the same distributions, "
                                                                  "coordinated choices: a group's target points had "
                                                                  "scattered); the episode rows say which, for an A/B")
    ap.add_argument("--explore-bias", default="", help="P,SIGMA: exploration held for a whole game (explore.py; the "
                                                       "robotics note of 2026-12-01, idea 2). In a share P of the "
                                                       "learner's no-target training games (its side only; never an "
                                                       "evaluation game, a target game, a --real-share launch) a bias per "
                                                       "order group (tier, research, expansion, tech buildings, siege and "
                                                       "air, a second or tavern hero, shop buys) drawn for the game, "
                                                       "N(0, SIGMA^2), is added to those classes' order logits after the "
                                                       "masks; the behaviour log-probabilities include it, the update's "
                                                       "evaluate() does not (train.jsonl explore/clipfrac; the episode "
                                                       "rows' explore_bias). Empty: off")
    ap.add_argument("--belief", type=float, default=0.0, help="the belief head's loss weight (the robotics note of "
                    "2026-12-01, idea 4: privileged labels, not privileged actions): a head on the policy's context "
                    "predicts the privileged block's hidden part (the opponent's resources and units, features."
                    "BELIEF_SLICES) by mean squared error; every network the run loads gets the head (new weights), "
                    "the games never read it (train.jsonl belief/loss, belief/ev). 0: off")
    ap.add_argument("--belief-trunk", type=float, default=1.0, help="--belief: the share of the head's gradient the "
                    "trunk (the transformer, the memory) gets after the warm-up; the head itself the whole. The trunk's "
                    "weight is --belief times it; Adam steps the head alike at any --belief, but the head's gradient "
                    "counts in the update's clipped norm: keep --belief small (0.1) rather than this share")
    ap.add_argument("--belief-warmup", type=int, default=100, help="--belief: this launch's first updates the head "
                    "alone learns (the trunk's share 0)")
    ap.add_argument("--update-pause-ms", type=float, default=0.0, help="after each minibatch of the CUDA-graph update, "
                                                                     "wait for it and leave the GPU to the inference "
                                                                     "loop this long (during the update its rounds took "
                                                                     "~10x their GPU time; the learner waits for data "
                                                                     "about as long as it updates)")
    ap.add_argument("--learner-intake", type=int, default=0, choices=(0, 1, 2),
                    help="the learner reads the actors' queue ahead during the CUDA-graph update instead of only between "
                         "updates (Intake): 1 in its pauses (--update-pause-ms) instead of sleeping, 2 also while it "
                         "waits for the GPU before them; the collect loop then takes those messages first, in the same "
                         "order (the same batches). 0: as before")
    ap.add_argument("--update-fuse", default="", help="the update's forward passes and losses compiled before its CUDA "
                    "graphs are captured (torch.compile's mode: default, max-autotune-no-cudagraphs; empty: eager)")
    ap.add_argument("--update-grad-fuse", type=int, default=0, help="with --update-fuse: the gradients computed inside "
                    "the compiled function, as one program with the forward passes and the losses (torch.func.grad_and_value "
                    "over the weights); else torch.compile compiles the backward apart and loss.backward() runs it")
    ap.add_argument("--adam-fused", type=int, default=0, help="Adam's fused kernel instead of its foreach operations")
    ap.add_argument("--update-widths", default="", help="the padded entity counts of the update's minibatches, comma-"
                    "separated, each a CUDA graph per shape (up to 160 always; empty: 32,48,64,96,128,160)")
    ap.add_argument("--cuda-graphs", type=int, default=1, help="the update's minibatch steps as CUDA graphs (GraphedUpdate; "
                                                             "networks with memory)")
    ap.add_argument("--graph-pools", type=int, default=1, help="1: CUDA graphs that never run side by side share one "
                    "memory pool: each inference network's shapes (the current network's and each past snapshot slot's), "
                    "and the learner's update with its exploiters' updates and the noise measurement (captured on one "
                    "stream). 0: a pool per inference graph and per updater, as before (fgself-284: 15.6 of 23.6 GB in "
                    "private pools)")
    ap.add_argument("--nan-dump", type=int, default=0, help="1: an update whose losses or gradient norm come out "
                    "non-finite stops the run, saving the batch and the state it started from (the network's, Adam's, the "
                    "anchor's) to nan-dump.pt in the run's folder, for scripts/nan_replay.py (the CPU, minibatch by "
                    "minibatch). The 14-layer starts went NaN in their first updates and then hung the GPU, with "
                    "nothing kept to see why (fgself-278..280). Costs a copy of the weights and Adam's state each update")
    ap.add_argument("--compile", type=int, default=1, help="the actors' network calls as CUDA graphs")
    ap.add_argument("--infer-period-ms", type=float, default=4.0,
                    help="the inference server makes a round of calls at most this often (0: whenever requests wait)")
    ap.add_argument("--pin", type=int, default=0,
                    help="1: the learner and the inference server on a core each of their own, the games on the rest")
    ap.add_argument("--game-nice", type=int, default=10,
                    help="the games' niceness: they yield the CPU to the inference server, the actors and the learner")
    ap.add_argument("--central-inference", type=int, default=1,
                    help="1: one inference server makes every actor's network calls (one GPU context, batches over all "
                         "games); 0: each actor its own")
    ap.add_argument("--native-obs", type=int, default=1, help="observations parsed in C (warcraftsim.native)")
    ap.add_argument("--infer-native", type=int, default=0, help="the inference server's loop in C++ in the learner's "
                                                                  "process (native_infer: one GPU context, no GIL)")
    ap.add_argument("--infer-in-learner", type=int, default=0, help="the inference server as a thread of the learner's "
                                                                     "process: one GPU context, no turns on the GPU")
    ap.add_argument("--infer-fuse", type=int, default=1, help="the inference server's calls compiled (fused kernels) "
                                                               "before their CUDA graphs are captured: 30%% less GPU a round")
    ap.add_argument("--infer-entities", default="48,96", help="the entity counts the current network's calls are "
                                                               "padded to (each a CUDA graph per batch bucket; up to 160 always)")
    ap.add_argument("--infer-past-entities", default="64", help="the same for the past snapshots' calls")
    ap.add_argument("--infer-past-rows", default="", help="the row counts the past snapshots' calls are padded to, comma-"
                    "separated, the largest the most a call takes (empty: 4,16). 4: no 16-row graphs, whose peak had set "
                    "each slot's memory pool (--graph-pools 1) for 0.3%% of the past calls (fgself-284)")
    ap.add_argument("--infer-rows", default="", help="the row counts the current network's calls are padded to, comma-"
                    "separated (each a CUDA graph per entity count; 64 always; empty: 8,24,64). A row's answer does not "
                    "depend on the others: finer steps pad less, at the cost of more graphs at the start")
    ap.add_argument("--infer-precision", default="fp32", choices=INFER_PRECISIONS,
                    help="the inference calls' matrix multiplies: fp32 (as before), tf32 (TF32 tensor cores: inputs "
                         "rounded to 10 bits of mantissa, sums in fp32), bf16 (autocast, as the learner's update) or "
                         "bf16-mixed (the trunk in bf16, the heads and the value in fp32 with TF32 multiplies: no bf16 "
                         "rounding of their large logits); the sampling, log-probabilities and values in fp32 either way. "
                         "Not the same numbers: the games' orders and values change by the rounding "
                         "(docs/reference/optimization-log.md)")
    ap.add_argument("--gpu-split", type=int, default=0, help="with --infer-native: this many of the GPU's SMs the "
                                                            "inference loop's alone, the rest the learner's (CUDA green "
                                                            "contexts, gpu_split.py); 0: both on all")
    ap.add_argument("--infer-pipeline", type=int, default=1, help="the inference server reads and launches the "
                                                                   "next round while the last one is on the GPU")
    ap.add_argument("--infer-shm", type=int, default=1, help="the games' view steps and answers through shared "
                                                              "memory (SharedRows), not pickled through the pipes")
    ap.add_argument("--infer-streams", type=int, default=1, help="the inference server runs a round's networks "
                                                                  "side by side, a CUDA stream each")
    ap.add_argument("--infer-past-slots", type=int, default=4, help="past snapshots a round runs side by side "
                                                                     "(a network copy each)")
    ap.add_argument("--infer-bf16-weights", type=int, default=0, help="with --infer-precision bf16 or bf16-mixed: the "
                    "inference calls' weights that only reach bf16 operations kept as bf16, cast once when they change "
                    "(a reload, a snapshot copied into a slot) instead of in every call (castonce.py: fgself-288's network "
                    "cast 45 weight matrices, 4.7M numbers, in each of its ~800 calls a second, a kernel each). The same "
                    "answers bit for bit (checked per architecture at the start); 0: off, as before")
    ap.add_argument("--update-label-rows", type=int, default=0, help="the CUDA-graph update runs the labels' target heads "
                    "(distill_loss: the pointer, x and y given the teacher's orders) on a minibatch's labelled steps alone "
                    "when at most this many of its steps have labels (else on all, as before): the same losses in another "
                    "summation order; ~1%% of steps carry labels, the heads ran on all 256 rows (~5%% of an update's FLOPs). "
                    "0: off")
    ap.add_argument("--infer-past-stack", type=int, default=0, help="with --infer-native: each architecture's past "
                    "snapshots in this many stacked slots, a round's calls of them ONE call (paststack.py: the slots' "
                    "weights stacked, torch.func.vmap; ~85%% of the calls were past snapshots' at ~1.5 rows each); 0: "
                    "--infer-past-slots' network copies, a call each, as before")
    ap.add_argument("--infer-past-stack-rows", default="", help="--infer-past-stack: the rows per slot its calls pad to "
                    "(each slot's rows; more in a round: several calls); empty: 1,2,4")
    ap.add_argument("--infer-past-period-ms", type=float, default=0.0, help="a past snapshot's calls at most this often per "
                    "network, so that its rows batch up (a game against one waits at most this much longer, the current "
                    "network's calls keep every round; 0: every round)")
    ap.add_argument("--remote-games", type=int, default=0, help="game slots for actors on other machines "
                                                                "(fullgame/remoteactor.py there): their calls and steps come "
                                                                "over TCP to a gateway here (fullgame/gateway.py)")
    ap.add_argument("--remote-gateways", type=int, default=1, help="--remote-games: gateway processes, the slots split "
                    "among them on one port (one holds ~40 games before its GIL holds them back)")
    ap.add_argument("--remote-port", type=int, default=8770, help="the gateway's TCP port (--remote-games)")
    ap.add_argument("--remote-bind", default="0.0.0.0", help="the gateway's address (e.g. this machine's LAN or "
                                                             "Tailscale address only)")
    ap.add_argument("--remote-key", default="", help="the key file remote actors must have (default: wire.KEY_PATH, "
                                                     "made at the gateway's first start)")
    ap.add_argument("--remote-codec", default="zstd", choices=("zstd", "zlib", "none"),
                    help="the remote games' frames' compression (none: uncompressed, ~80 MB/s at 64 games, and neither "
                         "side spends its CPU on it: zstd took ~0.4M instructions a remote game's step on the remote "
                         "machine, ~0.15M at its gateway; the same messages either way). zstd falls back to zlib where "
                         "a side has no zstd")
    ap.add_argument("--wine", default="", help="another Wine's bin folder (e.g. GE-Proton's files/bin; "
                                              "runtime.wine.use_wine): its own prefixes")
    ap.add_argument("--fsync", type=int, default=0, help="with --wine (a Proton build): Wine's synchronization "
                                                         "on futexes, not wineserver (WINEFSYNC)")
    ap.add_argument("--ntsync", type=int, default=0, help="with --wine (a Proton build): Wine's synchronization "
                                                          "in the kernel's ntsync driver (WINENTSYNC; /dev/ntsync)")
    ap.add_argument("--avail-mask", type=int, default=1, help="mask the orders the player can't pay for yet")
    ap.add_argument("--chunk", type=int, default=64, help="steps per trajectory piece an actor sends")
    ap.add_argument("--seq-len", type=int, default=16, help="a network with memory: steps per training sequence "
                                                            "(from the state the actor had at its first)")
    ap.add_argument("--checkpoint-every", type=int, default=20)
    ap.add_argument("--video-every", type=float, default=10.0,
                    help="minutes between game videos (0: none; the actors take turns). Rendering one takes 3.4 cores for "
                         "about its game's length (the game on a software renderer; see --video-host, --video-speed)")
    ap.add_argument("--video-host", default="", help="record the run's videos on this machine over ssh (e.g. "
                    "tora-ms-a2@tora-ms-a2: fullgame/video_host.py; one at a time there, a failure skips the video). "
                    "Default: here")
    ap.add_argument("--video-speed", type=float, default=1.0, choices=(1.0, 2.0, 4.0, 8.0),
                    help="game seconds a video second of the run's videos (above 1: every 2nd, 4th or 8th frame, recorded "
                         "that much faster; the sound sped up, at its pitch; the dashboard's 0.5x and 0.25x play them back at "
                         "the game's speed)")
    ap.add_argument("--shaping", type=float, default=1.0, help="weight of the material-lead reward shaping (0: none)")
    ap.add_argument("--shaping-decay", type=float, default=0.0, help="every reward but the outcome (the shaping, the "
                    "strategy's) times this ^ (game minutes / 10) (OpenAI Five: 0.6; 0: none)")
    ap.add_argument("--ref-update", type=int, default=0, help="every this many updates the KL anchor becomes the current "
                    "policy (a rolling anchor: the KL still stops sudden jumps, but no longer pulls back to the start's "
                    "habits; 0: the anchor stays --init)")
    ap.add_argument("--ref-ema", type=float, default=0.0, help="after each update every weight of the KL anchor moves "
                    "this share of the way to the policy's (an anchor from --init that follows slowly: a half-life of "
                    "ln 2 / this updates, 0.000115 ~6,000; EmaAnchor). Saved with each checkpoint (<steps>.ref) and taken "
                    "up again on a resume; a fork (a new run) starts it from --init again. 0: the anchor stays --init")
    ap.add_argument("--act-ema", type=float, default=0.0, help="the games play an exponential moving average of the "
                    "weights with this half-life in agent steps (ActEma; e.g. 3500000, about the 17-27M average's mean "
                    "age), not the raw weights: the behaviour policy of PPO's ratio and GAE, the self-play opponent and "
                    "the league's snapshots are the average's. Saved as averaged/ema-<steps>.pt with each checkpoint. 0: off")
    ap.add_argument("--worker-cap", type=int, default=0, help="the shaping's material counts a player's workers only as "
                    "much as this many (0: all; trace.material)")
    ap.add_argument("--shaping-anneal", type=int, default=0, help="updates over which the shaping's weight falls to 0 "
                    "(linearly, from this run's start; 0: it stays): a game keeps the weight it started with, so its "
                    "potential still goes back to 0 at its end")
    ap.add_argument("--shaping-scale", type=float, default=2000.0, help="material (gold + lumber cost) worth 1 of potential")
    ap.add_argument("--hero-level-value", type=float, default=0.0, help="the shaping's material: a hero also counts this "
                                                                       "much for each level above the first (its cost "
                                                                       "alone does not grow as it levels)")
    ap.add_argument("--float-penalty", type=float, default=0.0,
                    help="the shaping's potential counts the gold and lumber a player holds at minus this (0: not at "
                         "all): spending is credited at the order")
    ap.add_argument("--tie-break", type=float, default=0.5, help="a tie's reward: this times tanh(2 x material lead)")
    ap.add_argument("--tie-value", type=float, default=0.0,
                    help="added to a tie's reward (e.g. -0.5: a tie at the time limit counts almost as a loss)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", help="default: cuda if available (asking opens the GPU driver)")
    ap.add_argument("--resume", action="store_true", help="continue the run --name: its latest checkpoint, league and counts")
    ap.add_argument("--resume-weights", type=Path, help="with --resume: this checkpoint's weights instead of the latest's "
                                                        "(a roll back; scripts/selfplay_restart.py --weights)")
    ap.add_argument("--title", default="", help="a new run's change in a few words (summary.txt: the lineage shows it); "
                    "with --resume: the restart's short name (the lineage's subtitle)")
    ap.add_argument("--note", default="", help="the run's notes (notes.md); with --resume, why it was restarted (the "
                                                "restart's marker on the dashboard's charts)")
    args = ap.parse_args(argv)
    global REF_KL_UNITS
    REF_KL_UNITS = args.ref_kl_units  # (--ref-kl-units: anchor_units, both update paths)
    global TEACH_POINT
    TEACH_POINT = float(args.teach_point)  # (--teach-point: distill_loss)
    if exploiter_launch_share(args.exploiter_share, args.league_exploiters, args.league_exploiter_share) >= 1.0:
        ap.error("--exploiter-share plus --league-exploiters x --league-exploiter-share must stay below 1 (the "
                 "agents' and the built-in AI's launches get what is left)")
    if args.exploiter_z == "life" and not (args.exploiter_share > 0 and args.z_pool):
        ap.error("--exploiter-z life needs --exploiter-share above 0 and --z-pool")
    if args.exploiter_reset_to == "main" and not args.exploiter_share > 0:
        ap.error("--exploiter-reset-to main needs --exploiter-share above 0 (the main exploiter's lives)")
    if args.opd_share > 0 and args.opd_difficulty == "insane":
        ap.error("--opd-difficulty insane doubles the learner's income (agent_difficulty)")
    if "late" in args.scenarios.split(",") and not args.late_states:
        ap.error("the scenario late starts from captured states: --late-states")
    try:
        [late_game.weighted(x) for x in args.late_states.split(",") if x]
    except ValueError as e:
        ap.error(str(e))
    if len(args.late_minutes.split(",")) != 2:
        ap.error("--late-minutes: two game minutes, the capture's range (8,16)")
    if args.real_late_minutes and len(args.real_late_minutes.split(",")) != 2:
        ap.error("--real-late-minutes: two game minutes, the capture's range in the real game (16,28)")
    if args.real_agents > 0 and (not args.eval_map or args.eval_map == args.map or not args.late_states):
        ap.error("--real-agents: an --eval-map other than --map (the real game) and --late-states")
    if args.real_agents > 0:  # (its late starts' states of the real game that pass the minute now, said at the start)
        rfrom = args.real_late_from if args.real_late_from >= 0 else args.late_from
        got = late_game.count_from([x for x in args.late_states.split(",") if x], args.eval_map, rfrom)
        print(f"--real-agents {args.real_agents:g}: {sum(got.values())} states of {args.eval_map} at minute {rfrom:g} or "
              "later now (" + ", ".join(f"{Path(f).parent.name}/{Path(f).name} {n}" for f, n in got.items()) + "); the "
              "games none fits play from minute 0", flush=True)
    if args.late_from > 0 and "late" in args.scenarios.split(","):  # (--late-from: the states that pass it now, said at
        # the start: a late start none fits plays a game from minute 0, silently; the captures so far were at 8-16)
        got = late_game.count_from([x for x in args.late_states.split(",") if x], args.map, args.late_from)
        print(f"--late-from {args.late_from:g}: {sum(got.values())} states of {args.map} at that minute or later now ("
              + ", ".join(f"{Path(f).parent.name}/{Path(f).name} {n}" for f, n in got.items()) + ")"
              + ("; WARNING: no late start until a listed file has some" if not sum(got.values()) else ""), flush=True)
    if bool(args.drills) != (args.drill_share > 0):
        ap.error("--drills fortress and --drill-share above 0 go together")
    if args.drills:  # (its states of the run's map per attacker race, said at the start: a race without any plays none)
        got = drills.count(args.drill_states, args.map)
        if not sum(got.values()):
            ap.error(f"--drills: no fortress state of {args.map} in {args.drill_states} (scripts/fortress_states.py)")
        print(f"--drills {args.drills} {args.drill_share:g}: {args.drill_states} has " + ", ".join(
            f"{r} {n}" for r, n in got.items()) + f" states of {args.map}", flush=True)
    if args.learner_intake and not args.update_pause_ms > 0:
        ap.error("--learner-intake reads the actors' queue in the update's pauses: --update-pause-ms above 0")
    if value_bins_error(args):
        ap.error(value_bins_error(args))
    try:  # (--explore-bias: P,SIGMA checked before any game starts)
        xplore.spec(args.explore_bias)
    except ValueError as e:
        ap.error(str(e))
    try:  # (--hero-picks: the table checked before any game starts; its heroes in the vocabulary, below)
        policyspec.hero_picks(args.hero_picks)
    except ValueError as e:
        ap.error(f"--hero-picks: {e}")
    try:  # (--late-expand: its table checked before any game starts; its halls in the vocabulary, below)
        policyspec.late_table(args.late_expand)
    except ValueError as e:
        ap.error(f"--late-expand: {e}")
    for c in args.eval_checkpoints or []:  # (a policy spec is the evaluation worker's: scripts/burst_prep.py)
        if policyspec.is_spec(c):
            ap.error(f"--eval-checkpoints {c}: a policy spec plays in a burst (scripts/burst_prep.py, the evaluation "
                     f"worker), not in the run's own evaluation games")
    fx.ACTIVE_F = args.features  # (the cloning loss's data workers fork from here: they inherit it)
    os.environ["WARCRAFTSIM_FEATURES"] = str(args.features)  # (and processes started anew: actors, videos)
    if args.valid_mask and args.inputs < 2:
        raise SystemExit("--valid-mask reads the hero features: --inputs 2")
    fx.set_inputs(args.inputs, args.opsd_share > 0 or args.opsd_coef > 0)  # (before any network is loaded: model.load
    # gives older ones the new inputs; --opsd-*: the privileged channels)
    if args.inputs_summary and args.inputs < 2:
        ap.error("--inputs-summary puts its numbers after the clock: --inputs 2 or 3")
    if args.inputs_camps and args.inputs < 2:
        ap.error("--inputs-camps puts its numbers after the clock: --inputs 2 or 3")
    fx.set_inputs_summary(args.inputs_summary)  # (before any network is loaded: model.adapt_config gives them zero weights)
    fx.set_inputs_camps(args.inputs_camps)  # (the same)
    fx.set_masks(args.tech_mask, args.valid_mask)
    fx.set_neutral(args.neutral)
    fx.set_macros(args.macros)
    if args.spells and not args.neutral:  # (model.load extends a vocabulary, and the actors put a network's orders in
        ap.error("--spells needs --neutral")  # the run's, in its --neutral path)
    fx.set_spells(args.spells)
    if args.league_exploiters > 0 and not args.league_exploiter_share > 0:
        ap.error("--league-exploiters needs --league-exploiter-share above 0")
    if args.shop_items and not args.neutral:  # (as --spells: model.load's --neutral path grows a network to them)
        ap.error("--shop-items needs --neutral")
    fx.set_shop_items(args.shop_items)
    if args.full_vocab and not (args.neutral and args.spells and args.shop_items):  # (its orders after theirs: model.load)
        ap.error("--full-vocab needs --neutral, --spells 1 and --shop-items 1")
    fx.set_full_vocab(args.full_vocab)
    if args.obs_full and not args.neutral:  # (its creep types after the others: model.load)
        ap.error("--obs-full needs --neutral")
    fx.set_obs_full(args.obs_full)
    if args.z_shop:  # (the items as orders, and pools whose strategies hold them)
        if not args.shop_items or not args.z_pool:
            ap.error("--z-shop needs --shop-items and --z-pool")
        for p_ in (args.z_pool, args.eval_z_pool):
            got = json.loads(Path(p_).read_text()).get("shop_items") or {} if p_ else None
            if got is not None and any(len(got.get(r, ())) != args.z_shop for r in strat.RACES):
                ap.error(f"--z-shop {args.z_shop}: {p_} has no {args.z_shop} items bought per race (strategy.py --z-shop)")
    fx.set_fine(args.fine_points)  # (--fine-points; a policy with a fine head sets it again below, with its size)
    fx.set_macros_off(args.macros_off.split(","))
    if args.econ_masks & 16384 and not args.econ_masks & 2048:
        ap.error("--econ-masks bit 16384 widens bit 2048's camp test: add 2048")
    fx.set_econ_masks(args.econ_masks)
    fx.set_order_masks(args.order_masks)  # (--order-masks: before any network is loaded, model.load sets their tables)
    fx.set_value_tax(args.value_tax)  # (--value-tax: model.load gives every network the taxes' inputs, zero at first)
    fx.set_belief(args.belief > 0)  # (--belief: model.load gives every network the head, new weights)
    # the strategy block with the modes' part (--z-comp: it too, its kinds off), the target army's mix, the composition
    # kinds and the items bought, as asked: model.load grows older networks' (zero weights)
    if (width := strat.block_width(args.z_modes, args.z_mix, args.z_comp, args.z_shop)):
        fx.set_z(width)
    from ..data.duelmap import parse_duel_name
    if parse_duel_name(args.map) is None:  # another map than the duel maps: its own frame for the positions
        from ..data.mapbuild import stock_map_path    # and point targets (features.set_geometry; the actors
        fx.set_geometry(*fx.map_geometry(stock_map_path(args.map)))  # inherit it through the environment)
        print(f"map frame: starts {fx.STARTS}, point bins over +-{fx.BIN_RANGE:g} ({fx.BINS})", flush=True)
        if args.order_masks & fx.EDGE_ORDERS:  # (--order-masks bit 16: buildings aimed outside the map are not sent)
            fx.set_bounds(fx.map_bounds(stock_map_path(args.map)))
            print(f"map bounds: {fx.MAP_BOUNDS} (buildings aimed more than {fx.EDGE_MARGIN:g} outside: not sent)", flush=True)
    map_pool = None
    if args.map_pool:  # (--map-pool: checked here, drawn by each launch, game_loop)
        from . import mapframe
        map_pool = [list(p) for p in mapframe.parse_pool(args.map_pool, args.map)]
        if args.grpo_share > 0 or args.teach_heuristic:
            raise SystemExit("--map-pool: not with GRPO's replayed launches or --teach-heuristic's shadow player")
        print(f"map pool: {map_pool}; frames {[(m, 'turned %.1f' % f.deg if (f := mapframe.frame_for(m)) else 'home') for m, _ in map_pool]}", flush=True)
    if args.eval_games:  # (in all: each actor's pipes and rows for the most any actor gets)
        args.eval_games_per_actor = -(-args.eval_games // args.actors)
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.wine:  # (before any game or child process: they read the environment)
        from ..runtime import wine
        wine.use_wine(args.wine, bool(args.fsync), bool(args.ntsync))
        wine.ensure_template()  # (here, once: not by the actors' games at once)
    import signal
    signal.signal(signal.SIGTERM, _interrupt)  # kill: a clean stop (status, a checkpoint, the actors)

    run_dir = args.runs / args.name
    for sub_dir in ("checkpoints", "replays", "videos"):
        (run_dir / sub_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    split = None
    if args.gpu_split and device.type == "cuda" and args.central_inference and args.infer_native:
        from .gpu_split import GpuSplit
        split = GpuSplit(args.gpu_split)  # (before anything else on the GPU: the learner's work all on its part)
        torch.cuda.set_stream(split.stream(1))
        print(f"GPU split: {split.small_sms} SMs for the inference loop, {split.rest_sms} for the learner", flush=True)
    torch.set_num_threads(4)  # the games need the cores
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # --neutral: the vocabulary of the weights it trains (its last checkpoint's, or the start's), when they have one
    # extended already: the anchor's orders put in its order (one extended in another process could list a toggle's
    # two orders the other way round, neutral.reorder)
    weights_vocab = None
    if fx.NEUTRAL:
        from .neutral import extended
        own = sorted((run_dir / "checkpoints").glob("[0-9]*.pt")) if args.resume else []
        src = args.resume_weights or (own[-1] if own else None) or (args.start_weights if not own else None)
        if src is not None:
            weights_vocab = torch.load(src, map_location="cpu", weights_only=False).get("vocab")
            weights_vocab = weights_vocab if weights_vocab is not None and extended(weights_vocab) else None
            if weights_vocab is not None and fx.MACROS:  # (--macros: its orders after theirs, as model.load adds them)
                from .macros import extend as with_macros
                weights_vocab = with_macros(weights_vocab)
            if weights_vocab is not None and fx.SPELLS:  # (--spells: and the heroes' spells after them, spells.py)
                from .spells import extend as with_spells
                weights_vocab = with_spells(weights_vocab)
            if weights_vocab is not None and fx.SHOP_ITEMS:  # (--shop-items: and the shops' items after them)
                from .shopitems import extend as with_shop_items
                weights_vocab = with_shop_items(weights_vocab)
            if weights_vocab is not None and fx.FULL_VOCAB:  # (--full-vocab: and every order left after them)
                from .fullvocab import extend as with_full_vocab
                weights_vocab = with_full_vocab(weights_vocab)
            if weights_vocab is not None and fx.OBS_FULL:  # (--obs-full: and the maps' creep types after them)
                from .obsfull import extend as with_obs_full
                weights_vocab = with_obs_full(weights_vocab)
    net, ck = load(args.init, device, None if args.memory < 0 else bool(args.memory), vocab=weights_vocab)
    vocab = ck["vocab"]
    trained_for = ck.get("value_reward")  # the rewards BC's value head learned (fullgame/bc.py)
    ours = {"gamma": args.gamma, "shaping": args.shaping, "shaping_scale": args.shaping_scale, "tie_break": args.tie_break}
    if trained_for and trained_for != ours:
        print(f"note: the value head learned the returns of {trained_for}, this run's rewards are {ours}", flush=True)
    if args.value_warmup < 0:  # a value head BC trained on these rewards needs only a short warm-up
        args.value_warmup = 2 if trained_for == ours else 10
    (run_dir / "vocab.json").write_text(json.dumps(vocab))
    if args.hero_picks:  # (a hero with no class in the run's vocabulary would leave its side no first hero)
        bad = policyspec.pick_problems(policyspec.hero_picks(args.hero_picks), vocab)
        if bad:
            raise SystemExit("--hero-picks: " + "; ".join(bad))
        print(f"--hero-picks {args.hero_picks}: the first hero of every agent side of the training games is "
              f"{policyspec.hero_picks(args.hero_picks)}", flush=True)
    if policyspec.late_table(args.late_expand):  # (a hall with no class in the run's vocabulary: its cost unknown)
        bad = policyspec.late_problems(policyspec.late_table(args.late_expand), vocab)
        if bad:
            raise SystemExit("--late-expand: " + "; ".join(bad))
        print(f"--late-expand {args.late_expand}: the late second mine on every agent side of the training games: "
              f"{policyspec.late_table(args.late_expand)}", flush=True)
    ref = copy.deepcopy(net).eval() if args.ref_kl > 0 else None
    if ref is not None:
        for p in ref.parameters():
            p.requires_grad_(False)
    ANCHOR2.clear()
    if args.ref2 is not None and args.ref2_kl > 0:  # (--ref2: the second anchor, in the run's vocabulary)
        r2, ck2 = load(args.ref2, device, None if args.memory < 0 else bool(args.memory), vocab=vocab if fx.NEUTRAL else None)
        if ck2.get("vocab", {}).get("orders") != vocab.get("orders"):
            raise SystemExit(f"--ref2 {args.ref2}: its orders are not the run's (bc --like-run the run it anchors)")
        r2.eval()
        for p in r2.parameters():
            p.requires_grad_(False)
        ANCHOR2.append(r2)
        print(f"--ref2 {args.ref2}: a second anchor, KL {args.ref2_kl_mode} x{args.ref2_kl}", flush=True)
    label_floors(args, vocab, device)
    if args.resume:  # (a resumed grown network: its own shapes)
        cks = sorted((run_dir / "checkpoints").glob("[0-9]*.pt"))
        src = args.resume_weights if args.resume_weights else (cks[-1] if cks else None)
        if src is not None:
            cfg_saved = torch.load(src, map_location="cpu", weights_only=False).get("config")
            if cfg_saved is not None and arch_key(cfg_saved) != arch_key(net.config):  # (fgself-260, 10 layers: the
                net, _ = load(src, device, None if args.memory < 0 else bool(args.memory),  # resume built --init's 5
                              vocab=vocab if fx.NEUTRAL else None)  # and failed on the checkpoint's layers 5-9)
                print(f"resume: the network's shapes from {Path(src).name} (not --init's)", flush=True)
    if args.start_weights and not args.resume:  # a new run from another run's checkpoint (--init stays the anchor)
        start, _ = load(args.start_weights, device, None if args.memory < 0 else bool(args.memory), vocab=vocab if fx.NEUTRAL else None)
        if arch_key(start.config) != arch_key(net.config):  # a grown network (scripts/grow_model.py): its own
            net = start                                     # shapes (the anchor keeps the init's)
        else:
            net.load_state_dict(start.state_dict())
            net.config["target_temperature"] = start.config.get("target_temperature", 1.0)
            net.config["order_temperature"] = start.config.get("order_temperature", 1.0)
        del start
        if args.spells_bias > 0 and vocab.get("spells"):  # (--spells-bias: the spells' rows from "no order"'s less this,
            from .spells import SPELLS  # as a fork starts: grown at -8 they were 1/2981 as likely, never sampled, so never
            at = {(int(o), int(k)): i + 1 for i, (o, k) in enumerate(vocab["orders"])}  # learned (9 casts in ~13,800
            rows = [at[(oid, kind)] for _, _, oid, kind in SPELLS if (oid, kind) in at]  # games; audit 15)
            with torch.no_grad():
                b = net.order[2].bias
                b[rows] = b[0] - args.spells_bias
            print(f"--spells-bias {args.spells_bias}: {len(rows)} spells' biases from no order's", flush=True)
    if args.target_temperature is not None:  # (the policy's, saved with its checkpoints; the anchor keeps its own)
        net.target_temp.fill_(args.target_temperature)
        net.config["target_temperature"] = args.target_temperature
    if args.order_temperature is not None:  # (alike, the order head's)
        net.order_temp.fill_(args.order_temperature)
        net.config["order_temperature"] = args.order_temperature
    fx.set_z(net.config.get("z", 0))  # the global vector's strategy block (scripts/grow_strategy.py), as the policy's
    G = fx.Encoder(vocab).G
    for what, n in [("the starting weights" if args.start_weights else "--init", net), ("the anchor (--init)", ref)] + \
            [("the second anchor (--ref2)", r) for r in ANCHOR2] + \
            [(str(c), FullGameNet(**adapt_config(torch.load(c, map_location="cpu", weights_only=False)["config"])))
             for c in args.eval_checkpoints or []]:
        if n is not None and n.bins != fx.BINS:  # (their point targets must be this map's bins)
            raise SystemExit(f"{what} has {n.bins} point bins, {args.map}'s frame {fx.BINS}: scripts/grow_bins.py")
        if n is not None and n.config["G"] != G:  # (a run's rows have one width: the inference loop packs them alike)
            raise SystemExit(f"{what} reads {n.config['G']} global numbers, the run's {G} (a strategy block of "
                             f"{fx.ZDIM}): scripts/grow_strategy.py")
    if args.ref_update > 0 and ref is not None and arch_key(ref.config) != arch_key(net.config):
        raise SystemExit("--ref-update copies the policy into the anchor: --init must have the starting weights' architecture")
    if args.ref_ema > 0 and (ref is None or args.ref_update > 0):
        raise SystemExit("--ref-ema moves the KL anchor: it needs --ref-kl above 0, and not --ref-update")
    if args.z_pool and not fx.ZDIM:
        raise SystemExit("--z-pool needs a network with a strategy block: scripts/grow_strategy.py")
    if net.vbins and not args.value_bins:  # (a fork of a run with --value-bins, or its resume: its histograms, as before)
        args.value_bins, args.value_min, args.value_max, args.value_sigma = (
            net.vbins, net.config["vmin"], net.config["vmax"], net.config["vsigma"])
    if args.value_bins and args.reward_parts:  # (the exploiters' batches have no returns per part to fit histograms to)
        raise SystemExit("--value-bins with --reward-parts: not supported")
    if args.reward_parts:  # (a value per reward: the old value is the first, the others start at zero)
        from .model import split_value
        net = split_value(net, len(PART_NAMES))
    if args.value_bins:  # (HL-Gauss: model.bin_value; the anchor's value head is never read, it stays as it is)
        from .model import bin_value
        was = bool(net.vbins)
        try:
            net = bin_value(net, args.value_bins, args.value_min, args.value_max, args.value_sigma, args.value_init_width)
        except ValueError as e:
            raise SystemExit(f"--value-bins: {e}") from e
        if args.ref_update > 0 and ref is not None and arch_key(ref.config) != arch_key(net.config):
            raise SystemExit("--ref-update copies the policy into the anchor: with --value-bins it needs --init with "
                             "the same value bins")
        print(f"--value-bins {net.vbins}: HL-Gauss over [{net.config['vmin']}, {net.config['vmax']}], sigma "
              f"{net.value_sigma:.4f} ({net.config['vsigma']} bins)" + ("" if was else
              f"; the scalar value's head converted (Gaussians of width {args.value_init_width} around its value)"),
              flush=True)
        if min(-net.config["vmin"], net.config["vmax"]) < 1 + 10 * args.shaping:
            print(f"note: --shaping {args.shaping}: returns may reach +-{1 + 10 * args.shaping:g} (material leads of ~10 "
                  f"x --shaping-scale), past the bins' span", flush=True)
    if not args.fine_points and net.fine:  # (a fork of a run with --fine-points: its policy's sub-cells, as before)
        args.fine_points = net.fine
    if args.fine_points > 1:  # --fine-points: the policy's fine head (model.grow_fine: a prior at first); the anchor
        from .model import grow_fine  # and past snapshots without one play their bins' centres (sample_points)
        if args.ref_update > 0 and ref is not None and ref.fine != args.fine_points:
            raise SystemExit("--ref-update copies the policy into the anchor: with --fine-points it needs --init with "
                             "the same fine head")
        net = grow_fine(net, args.fine_points, args.fine_centre)
        fx.set_fine(args.fine_points)
        print(f"fine points: {args.fine_points} x {args.fine_points} sub-cells per point bin", flush=True)
    if args.rl_dropout >= 0:  # the updates' dropout (the actors act without: eval mode)
        set_dropout(net, args.rl_dropout)
    graphed = bool(args.cuda_graphs) and device.type == "cuda" and bool(net.memory)
    if args.update_grad_fuse and not (graphed and args.update_fuse):
        raise SystemExit("--update-grad-fuse is GraphedUpdate's, and needs --update-fuse (eager it would be slower)")
    update_widths(args.update_widths)  # (a mistake in them stops the run here)
    if args.update_label_rows < 0:
        raise SystemExit("--update-label-rows: a number of steps (0: off)")
    if args.infer_past_stack:  # (the stacks are the C++ loop's: NativeServer)
        if args.infer_past_stack < 0 or not (args.central_inference and args.infer_native):
            raise SystemExit("--infer-past-stack: a number of slots, with --central-inference 1 --infer-native 1")
        if args.infer_bf16_weights:
            raise SystemExit("--infer-bf16-weights: the past snapshots' slots (PastNet), not --infer-past-stack's stacks")
        from .paststack import stack_rows
        stack_rows(args.infer_past_stack_rows, 16)
    infer_rows(args.infer_rows, 64)  # (likewise: before the games start)
    # (--adam-fused: one kernel for all the weights where the foreach path launches one per operation; it reads the step
    # count on the GPU and takes the addresses by value, so a CUDA graph replays it: ATen/native/cuda/fused_adam_utils.cuh)
    adam_kw = {"fused": True} if args.adam_fused else {}
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5, capturable=graphed, **adam_kw)
    ema = None  # --ref-ema: the anchor follows the policy (from --init: the anchor as it is here; a resume's below)
    if args.ref_ema > 0:
        ema = EmaAnchor(ref, net, args.ref_ema, str(Path(args.init).resolve()))
        print(f"--ref-ema {args.ref_ema}: the anchor follows {len(ema.refs)} of the policy's weights (half-life "
              f"{math.log(2) / args.ref_ema:,.0f} updates; {ema.left} of the anchor's stay --init's)", flush=True)
    if args.start_weights and not args.resume:
        load_optimizer(opt, args.start_weights, device, args.lr, net)
    # the main exploiter (--exploiter-share): a second network, from the run's starting weights
    # (as AlphaStar's from the supervised agent), trained on its games against the learner alone
    x_init = ({k: v.detach().clone() for k, v in net.state_dict().items()}
              if args.exploiter_share > 0 or args.league_exploiters > 0 else None)  # (--league-exploiters' too)
    xnet = copy.deepcopy(net) if args.exploiter_share > 0 else None
    xopt = torch.optim.Adam(xnet.parameters(), lr=args.lr, eps=1e-5, capturable=graphed, **adam_kw) if xnet is not None else None
    slot, slot_lock = claim_slot(args.runs)
    races = list(fx.RACES) if args.races == "all" else args.races.split(",")
    ai = [d for d in args.ai.split(",") if d]
    # (the lineage's parent: the run the starting weights come from, else the anchor)
    init_rel = os.path.relpath((args.start_weights or args.init).resolve(), args.runs.resolve().parent)
    info = {"name": args.name, "kind": "run", "trainer": "fullgame", "task": f"fullgame_{args.map}",
            "status": "launching", "created": time.time(), "timesteps": int(args.timesteps),
            "envs": args.actors * args.games_per_actor, "init_from": init_rel, "init_steps": 0,
            "description": (f"Self-play on whole games ({args.map}) from a behavior-cloned policy: PPO per unit, "
                            f"a league of itself, past snapshots and the built-in AI ({', '.join(ai) or 'none'})"),
            "config": {k: str(v) for k, v in vars(args).items()},
            "spaces": fx.describe_spaces(vocab, None if vocab.get("order_names") else fx.demo_order_names(args.runs),
                                         "two per game against itself or a past snapshot, one against the built-in AI"),
            "inputs": {"init": str(args.init), **({"start_weights": str(args.start_weights)} if args.start_weights else {}),
                       "bc_data": [str(d) for d in (args.bc_data or [])],
                       **({"advisor": f"built-in AI ({args.opd_difficulty})"} if args.opd_share > 0 else {})},
            "launch": {"command": "python3 -m warcraftsim.fullgame.selfplay " + " ".join(sys.argv[1:] if argv is None else argv),
                       "argv": list(sys.argv[1:] if argv is None else argv), "git": git_info(),
                       "code": str(Path(__file__).resolve().parents[2])}}  # (the checkout it runs: codepin.py)

    resumed = None
    if args.resume and (run_dir / "run.json").exists():  # the run goes on: its weights, league and counts
        old = json.loads((run_dir / "run.json").read_text())
        rows = [r for r in map(_json_or_none, open(run_dir / "train.jsonl", errors="replace")) if r is not None] \
            if (run_dir / "train.jsonl").exists() else []  # (a line a machine reset left half written: skipped)
        cks = sorted((run_dir / "checkpoints").glob("[0-9]*.pt"))
        # --resume-weights: an earlier checkpoint's weights instead (a roll back; the counts and league go on)
        src = args.resume_weights if args.resume_weights else (cks[-1] if cks else None)
        if src:
            last = torch.load(src, map_location=device, weights_only=False)
            net.load_state_dict(trained(last["model"], net))
            if ema is not None:  # (--ref-ema: the anchor as it was at that checkpoint)
                got = ema.resume(src)
                print(f"--ref-ema: the anchor {'from ' + got if got else 'from --init (none saved)'}", flush=True)
            if (not load_optimizer(opt, src, device, args.lr, net) and args.start_weights
                    and Path(src).stem == f"{0:016d}"):  # (a resume before the first checkpoint: the fork's start's
                load_optimizer(opt, args.start_weights, device, args.lr, net)  # state, as the fork had; audit 13)
        resumed = {"steps": rows[-1]["agent_steps"] if rows else 0, "update": rows[-1]["epoch"] if rows else 0,
                   "episodes": sum(1 for _ in open(run_dir / "episodes.jsonl")) if (run_dir / "episodes.jsonl").exists() else 0,
                   "checkpoint": Path(src).name if src else None,
                   **({"rolled_back_to": str(args.resume_weights)} if args.resume_weights else {})}
        # what this launch takes in (the lineage: a new anchor or new demonstrations enter the run here)
        info.update(created=old.get("created", info["created"]), init_from=old.get("init_from", info["init_from"]),
                    inputs=old.get("inputs") or info["inputs"],
                    resumes=old.get("resumes", []) + [{"time": time.time(), **resumed, **({"note": args.note} if args.note else {}),
                                                       **({"title": args.title} if args.title else {}),
                                                       "inputs": info["inputs"], "argv": info["launch"]["argv"],
                                                       "git": info["launch"]["git"], "code": info["launch"]["code"]}],
                    first_launch=old.get("first_launch") or {k: old.get("launch", {}).get(k) for k in ("git", "code", "argv")})
        # (each resume's code with it, and the first launch's kept: launch.git is the latest one's; audit 17. Its
        # command line too: the dashboard shows a restart's flags against the launch before, and the first's was lost)

    def save_info():
        try:  # notes written on the restarts since (by hand, in run.json) stay
            notes = {r["time"]: r["note"] for r in json.loads((run_dir / "run.json").read_text()).get("resumes", [])
                     if r.get("note")}
            for r in info.get("resumes", []):
                if not r.get("note") and r["time"] in notes:
                    r["note"] = notes[r["time"]]
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
            pass
        tmp = run_dir / "run.json.tmp"
        tmp.write_text(json.dumps(info, indent=1))
        tmp.replace(run_dir / "run.json")
    save_info()
    if args.note and resumed is None:  # (resuming, it is the restart's note: a marker on the dashboard's charts)
        (run_dir / "notes.md").write_text(args.note + "\n")
    if args.title and resumed is None:
        (run_dir / "summary.txt").write_text(args.title + "\n")

    league = League(run_dir, ai, {"ai": args.ai_share, "self": args.self_share, "past": 1.0 - args.self_share},
                    args.max_past, args.pfsp,
                    curriculum=((args.curriculum, args.curriculum_step, args.curriculum_delay, args.handicap)
                                if args.curriculum >= 0 else None), mode=args.curriculum_mode, races=tuple(races),
                    mirror=bool(args.mirror),
                    balance=(args.balance_step, args.balance_max) if args.balance_step > 0 else None,
                    exploiter_share=args.exploiter_share, tie=args.curriculum_tie, floor=args.curriculum_floor,
                    win_balance=args.win_balance, league_exploiters=args.league_exploiters,
                    league_exploiter_share=args.league_exploiter_share)
    league.pfsp_data = args.pfsp_data  # (--pfsp-data: League.recorded)
    league.real_share = args.real_share
    if args.drills and args.drill_share > 0:  # (--drills: the stages, before the league's restore or inheritance)
        league.drills = drills.Ladder()
    if args.shaping_anneal > 0:  # (the games from the start: the weight at this run's update)
        league.shaping = shaping_now(args, resumed["update"] if resumed else 0)
    def usable(path: str) -> bool:
        if not Path(path).exists():
            return False
        c = torch.load(path, map_location="cpu", weights_only=False)
        if fx.NEUTRAL and c.get("vocab"):  # (--neutral: model.load extends it)
            from .neutral import extend_vocab
            c["vocab"] = extend_vocab(c["vocab"])
        if fx.MACROS and c.get("vocab"):  # (--macros: and its orders after them)
            from .macros import extend as with_macros
            c["vocab"] = with_macros(c["vocab"])
        if c.get("vocab") and (fx.SPELLS or vocab.get("spells")):  # (--spells: and the heroes' spells, as model.load)
            from .spells import extend as with_spells
            c["vocab"] = with_spells(c["vocab"])
        if c.get("vocab") and (fx.SHOP_ITEMS or vocab.get("shop_items")):  # (--shop-items: and the shops' items)
            from .shopitems import extend as with_shop_items
            c["vocab"] = with_shop_items(c["vocab"])
        if c.get("vocab") and (fx.FULL_VOCAB or vocab.get("full_vocab")):  # (--full-vocab: and every order left)
            from .fullvocab import extend as with_full_vocab
            c["vocab"] = with_full_vocab(c["vocab"])
        if c.get("vocab") and (fx.OBS_FULL or vocab.get("obs_full")):  # (--obs-full: and the maps' creep types)
            from .obsfull import extend as with_obs_full
            c["vocab"] = with_obs_full(c["vocab"])
        from .neutral import same_orders  # (--neutral: a reordering of the run's fits, Nets.get)
        return (c["config"].get("bins", 128) == fx.BINS and c.get("vocab") is not None
                and (c["vocab"] == vocab or bool(fx.NEUTRAL) and same_orders(c["vocab"], vocab))
                and adapt_config(c["config"])["G"] == net.config["G"])  # (the run's rows' width: a strategy block or none)
    if resumed is not None and (run_dir / "league.json").exists():
        league.restore(json.loads((run_dir / "league.json").read_text()))
        if league.win_balance is not None and (run_dir / "episodes.jsonl").exists():
            from collections import deque as _deque
            with open(run_dir / "episodes.jsonl") as fh:  # (its newest games between agents: the model again)
                rows = [json.loads(line) for line in _deque((x for x in fh if '"tb_x"' in x and '"scenario"' not in x),
                                                                maxlen=3000)]
            league.win_balance.restore([(r["tb_x"], r.get("balance_tax", 0.0), (r["outcome"] + 1.0) / 2.0) for r in rows])
    else:
        if args.league_from:  # (a fork: its parent's opponents, then its own start)
            src = Path(args.league_from) if Path(args.league_from).is_dir() else args.runs / args.league_from

            taken = league.inherit(json.loads((src / "league.json").read_text()), src.name, usable)
            if league.win_balance is not None:  # (--win-balance: the parent's records of taxed games no measure of the
                for m in league.past:           # snapshots for PFSP; its newest games between agents the model's start)
                    m.recent = []
                if (src / "episodes.jsonl").exists():
                    from collections import deque as _deque
                    with open(src / "episodes.jsonl") as fh:
                        rows = [json.loads(line) for line in _deque((x for x in fh if '"tb_x"' in x and '"scenario"' not in x),
                                                                maxlen=3000)]
                    league.win_balance.restore([(r["tb_x"], r.get("balance_tax", 0.0), (r["outcome"] + 1.0) / 2.0)
                                                for r in rows])
            print(f"league from {src.name}: {len(taken)} past snapshots ({', '.join(taken)})", flush=True)
        first = run_dir / "checkpoints" / f"{0:016d}.pt"
        torch.save({**ck, "model": net.state_dict(), "config": net.config, "vocab": vocab, "agent_steps": 0}, first)
        torch.save(opt.state_dict(), first.with_suffix(".adam"))  # (a resume from it goes on with the fork's Adam: a
        # bare checkpoint had restarted fgself-154 with a fresh one, silently; audit 13)
        league.add_snapshot(first, 0)  # the clone itself (a fork: its start), a past opponent
    league.fixed_share = args.league_add_share
    league.fixed_pfsp = bool(args.league_add_pfsp)
    for path in args.league_add:  # --league-add: opponents of the league's for good (newer snapshots replace them not)
        name = "fixed:" + "/".join(Path(path).parts[-3::2])
        if any(m.name == name for m in league.past):
            continue
        if not usable(str(path)):
            print(f"--league-add {path}: left out (its point bins, vocabulary or inputs differ from the run's)", flush=True)
            continue
        league.past.insert(0, Member(name, path=str(path), steps=0))
        print(f"league: {name} added for good", flush=True)
    league.write()
    act = None  # --act-ema: the average the games play (from the start's weights; a resume's as it was saved)
    if args.act_ema > 0:
        act = ActEma(net, args.act_ema)
        got = act.resume(run_dir, resumed.get("checkpoint") if resumed else None)
        print(f"--act-ema: the games play a moving average of the weights (half-life {args.act_ema:,.0f} agent steps), "
              f"{'from ' + str(got) if got else 'from the weights'}", flush=True)
    publish(act.act if act is not None else net, resumed["update"] if resumed else 0, run_dir)
    # --obs-fade / --memory-fade: only for a network that has never seen the new entities. A fork of a run that faded them in
    # (its start weights' bias near 0) had them hidden again from its update 0 for the fade's length (every fork of
    # fgself-197 spent ~600 updates nearly blind to corpses, items and area spells; 2026-11-10)
    def _faded(key: str) -> bool:
        if not args.start_weights:
            return False
        try:
            b = torch.load(args.start_weights, map_location="cpu", weights_only=False)["model"].get(key)
        except (OSError, RuntimeError, KeyError):
            return False
        return b is not None and float(b.max()) > -1.0
    obs_fade_on = args.obs_fade > 0 and bool(net.config.get("obsfull")) and not _faded("kind_bias")
    memory_fade_on = args.memory_fade > 0 and bool(net.config.get("ghost")) and not _faded("ghost_bias")
    if args.obs_fade > 0 and net.config.get("obsfull") and not obs_fade_on:
        print("--obs-fade: the start network already sees the new entity kinds (its bias ~0): no fade", flush=True)
    x_update = x_since = 0  # the exploiter's updates (its weights' version), and since its last restart
    x_adam0 = None  # (--exploiter-adam saved: the Adam state its starting weights were saved with, adam_snapshot)
    if x_init is not None and resumed is not None:  # (the exploiters' restarts from the run's starting weights: on a
        got = run_start_state(run_dir, net, device)    # resume `net` held --init's when x_init was taken, and the
        if got is not None:                            # exploiter had started over from the anchor's, fgself-100's
            x_init = got                               # for fgself-193)
        else:
            print("note: no starting weights in checkpoints/: the exploiters start over from --init's", flush=True)
    if xnet is not None:
        if resumed is not None and not (run_dir / "exploiter.pt").exists():  # (an exploiter new at this resume: from
            xnet.load_state_dict(x_init)                                    # them too)
        if resumed is not None and (run_dir / "exploiter.pt").exists():  # (it goes on too)
            xck = torch.load(run_dir / "exploiter.pt", map_location=device, weights_only=False)
            xnet.load_state_dict(trained(xck["model"], xnet))
            x_update, x_since = xck["version"], xck.get("since", 0)
            if load_exploiter_opt(xopt, run_dir, x_update, x_since, device, args.lr):
                print(f"the exploiter's Adam state from exploiter.adam (version {x_update})", flush=True)
    if args.exploiter_adam == "saved" and x_init is not None:  # (the start's Adam state: the exploiters' at each of
        # their starts, the main exploiter's and the league exploiters'. Under `xnet` alone it was read only with
        # --exploiter-share: --league-exploiters without it had zeroed moments every life, silently; bug finder 12)
        kept = run_dir / "exploiter.start.adam"  # (the start's, kept for the resumes: the checkpoints' .adam files go)
        holder = xnet if xnet is not None else net  # (the same shapes: only the optimizer's state is read)
        tmp = torch.optim.Adam(holder.parameters(), lr=args.lr, eps=1e-5, capturable=graphed, **adam_kw)
        got = False
        if resumed is None:
            src = args.start_weights
            got = (src is not None and Path(src).with_suffix(".adam").exists()
                   and load_optimizer(tmp, src, device, args.lr, holder))
            if got:
                torch.save(tmp.state_dict(), kept)
        elif kept.exists():
            flags = [(g.get("capturable", False), g.get("fused")) for g in tmp.param_groups]
            tmp.load_state_dict(torch.load(kept, map_location=device, weights_only=False))
            for g, (c, f) in zip(tmp.param_groups, flags):
                g["lr"], g["capturable"], g["fused"] = args.lr, c, f
            got = True
        if got:
            x_adam0 = adam_snapshot(tmp)
            if xnet is not None and x_since == 0:  # (a new life: from them; one resumed went on with exploiter.adam)
                xopt.load_state_dict(tmp.state_dict())
            print("--exploiter-adam saved: the exploiters start over with the Adam state of the run's starting "
                  "weights", flush=True)
        else:
            print("--exploiter-adam saved: no Adam state with the run's starting weights: a fresh one", flush=True)
        del tmp
    if xnet is not None and args.exploiter_reset_to == "main" and x_since == 0:  # (a new life, at the launch or an
        exploiter_from_main(xnet, xopt, net, opt)  # exploiter new at this resume: the main's weights and Adam state)
        print("--exploiter-reset-to main: the exploiter's life starts from the main's weights and Adam state", flush=True)
    if xnet is not None:
        publish(xnet, x_update, run_dir, "exploiter.pt", since=x_since)  # (its "since" kept: a second resume reads it)
        league.exploiter_path = publish_exploiter(xnet, x_update, run_dir, vocab)
        league.exploiter_life = x_update - x_since
        if args.exploiter_z == "life":  # (its life's strategies: a resume keeps the life's, else a new draw)
            league.exploiter_z, league.exploiter_z_lives, drawn = start_life_z(
                run_dir, strategy_pool({"z_pool": str(args.z_pool), **({"z_shop": args.z_shop} if args.z_shop else {})}),
                league.exploiter_life, resumed["steps"] if resumed else 0, f"{args.seed}/{args.name}", args.z_src)
            print(("" if drawn else "(kept) ") + life_z_line(league.exploiter_z, league.exploiter_life), flush=True)
        league.write()  # (the spec names it before any game starts, the remote machines' too)
    lxs = None  # --league-exploiters: their networks, trained in turn in one slot (LeagueExploiters)
    if args.league_exploiters > 0:  # (not `slot`: the run's own, claim_slot's, goes to the actors)
        lx_net = copy.deepcopy(net)
        lx_opt = torch.optim.Adam(lx_net.parameters(), lr=args.lr, eps=1e-5, capturable=graphed, **adam_kw)
        lxs = LeagueExploiters(args.league_exploiters, lx_net, lx_opt, x_init, run_dir, vocab, adam0=x_adam0)
        if x_adam0 is not None:
            print("--exploiter-adam saved: the league exploiters start each life with the starting weights' Adam state", flush=True)
        for li, lxn in enumerate(lxs.nets):
            if resumed is not None and lxs.load(li, device):
                print(f"league exploiter {li}: version {lxn['version']} ({lxn['since']} updates since it joined, "
                      f"{'its Adam state' if lxn['adam'] is not None else 'a fresh Adam'})", flush=True)
            league.lx[li].life = lxn["life"]
            league.lx[li].path = lxs.publish(li)
        league.write()  # (the spec names them before any game starts)
    cfg = {"run_dir": str(run_dir), "device": str(device), "vocab": str(run_dir / "vocab.json"), "races": races,
           "learner_races": {k: float(v) for k, v in (kv.split(":") for kv in args.learner_races.split(",") if kv)},
           "map": args.map, **({"map_pool": map_pool} if map_pool else {}),
           "handicap": args.handicap, "step_seconds": args.step_seconds,
           "max_minutes": args.max_minutes, "max_steps": int(args.max_minutes * 60 / args.step_seconds) + 20,
           "wait_floor_ms": args.wait_floor_ms, "games_per_actor": args.games_per_actor,
           "eval_games_per_actor": args.eval_games_per_actor, "eval_games": args.eval_games,
           "games_per_process": args.games_per_process, "chunk": args.chunk, "gamma": args.gamma, "lam": args.lam,
           "seed": args.seed, "start_update": resumed["update"] if resumed else 0, "slot": slot,
           "video_every": args.video_every, "video_host": args.video_host, "video_speed": args.video_speed,
           "scripted_reset": bool(args.scripted_reset),
           "agent_games_factor": args.agent_games_factor, "mirror": bool(args.mirror), "learner_pid": os.getpid(),
           "actors": args.actors, "values": unit_values(), "shaping": args.shaping, "shaping_scale": args.shaping_scale,
           "shaping_decay": args.shaping_decay,
           "tie_break": args.tie_break, "tie_value": args.tie_value, "compile": bool(args.compile), "native_obs": bool(args.native_obs),
           "real_share": args.real_share, "curriculum_below": args.curriculum_below, "real_map": args.real_map, "infer_batch": 64, "infer_streams": args.infer_streams, "infer_pipeline": args.infer_pipeline,
           "infer_fuse": args.infer_fuse, "game_cuts": args.game_cuts, "shared_noise": args.shared_noise,
           "explore_bias": list(xplore.spec(args.explore_bias) or ()) or None,  # (--explore-bias: [P, SIGMA], None off)
           # (--hero-picks: {own race: {opponent race: hero}}, policyspec.hero_picks; only when on, so the remote actors'
           # settings, which the gateway sends them, are as before without it)
           **({"hero_picks": policyspec.hero_picks(args.hero_picks)} if args.hero_picks else {}),
           # (--late-expand: {own race: {"below": share}}, policyspec.late_table; only when on, as --hero-picks)
           **({"late_expand": policyspec.late_table(args.late_expand)} if policyspec.late_table(args.late_expand) else {}),
           "unit_credit": args.unit_credit, "unit_gamma": args.unit_gamma, "upgo": args.upgo,
           "hero_level_value": args.hero_level_value,
           "features": args.features, "eval_checkpoints": [str(c) for c in args.eval_checkpoints or []],
           "inputs": args.inputs, "inputs_summary": args.inputs_summary, "inputs_camps": args.inputs_camps, "tech_mask": args.tech_mask, "valid_mask": args.valid_mask, "neutral": args.neutral, "macros": args.macros, "spells": args.spells, "shop_items": args.shop_items, "full_vocab": args.full_vocab, "obs_full": args.obs_full, "fine_points": args.fine_points, "macros_off": args.macros_off, "econ_masks": args.econ_masks, "order_masks": args.order_masks, "value_tax": args.value_tax, "expand_lesson": args.expand_lesson, "expand_lesson_from": args.expand_lesson_from, "expand_lesson_share": args.expand_lesson_share, "expand_lesson_reserve": args.expand_lesson_reserve, "expand_lesson_until": args.expand_lesson_until, "saturation_lesson": args.saturation_lesson, "z_decided": args.z_decided, "burrow_lesson": args.burrow_lesson, "militia_lesson": args.militia_lesson, "army_lesson": args.army_lesson, "upgrade_lesson": args.upgrade_lesson, "creep_lesson": args.creep_lesson, "creep_lesson_cap": args.creep_lesson_cap, "creep_lesson_until": args.creep_lesson_until, "hunt_press": args.hunt_press, "hunt_lesson": args.hunt_lesson, "spell_lesson": args.spell_lesson, "attack_lesson": args.attack_lesson, "first_hero_weights": args.first_hero_weights, "worker_value": args.worker_value, "hero_xp_value": args.hero_xp_value, "eval_replay_every": args.eval_replay_every, "building_hp_value": args.building_hp_value, "unit_hp_value": args.unit_hp_value, "lesson_time_scale": args.lesson_time_scale, "revive_lesson": args.revive_lesson, "eval_human": args.eval_human, "teach": args.teach, "privileged": args.opsd_share > 0 or args.opsd_coef > 0,
           "opsd_share": args.opsd_share, "opsd_coef": args.opsd_coef,
           "scenarios": [x for x in args.scenarios.split(",") if x], "scenario_share": args.scenario_share,
           "late_capture": args.late_capture, "late_minutes": [float(x) for x in args.late_minutes.split(",")], "late_from": args.late_from, "research_value": args.research_value, "real_agents": args.real_agents,
           "real_late_minutes": [float(x) for x in args.real_late_minutes.split(",")] if args.real_late_minutes else None,
           "real_late_from": args.real_late_from,
           "late_states": [x for x in args.late_states.split(",") if x], "late_z": args.late_z,
           # (--drills: the share of the training launches, their states; the stages come with the league's spec)
           "drills": args.drills, "drill_share": args.drill_share, "drill_states": args.drill_states,
           "eval_ai": [d for d in args.eval_ai.split(",") if d],
           "eval_handicap": handicap_levels(args.eval_handicap), "eval_handicap_share": args.eval_handicap_share,
           "map_geometry": [fx.STARTS, fx.BIN_RANGE], "map_bounds": list(fx.MAP_BOUNDS) if fx.MAP_BOUNDS else None,
           "infer_entities": [int(x) for x in args.infer_entities.split(",")],
           "infer_past_entities": [int(x) for x in args.infer_past_entities.split(",")],
           "infer_past_rows": list(past_rows(args.infer_past_rows)),
           "infer_rows": list(infer_rows(args.infer_rows, 64)), "infer_precision": args.infer_precision,
           "infer_past_slots": args.infer_past_slots, "infer_past_period": args.infer_past_period_ms / 1000.0,
           "infer_past_stack": args.infer_past_stack, "infer_past_stack_rows": args.infer_past_stack_rows,
           "graph_pools": args.graph_pools, "infer_bf16_weights": args.infer_bf16_weights,
           "game_nice": args.game_nice, "pairs": args.pairs,
           "exploiter_share": args.exploiter_share, "float_penalty": args.float_penalty,
           "infer_period": args.infer_period_ms / 1000.0,
           "avail_mask": bool(args.avail_mask),
           "opd_share": args.opd_share, "opd_difficulty": args.opd_difficulty,
           "costs": order_costs(vocab, args.map).tolist() if args.avail_mask else None, "max_past": args.max_past,
           "eval_fallback": args.eval_fallback, "worker_cap": args.worker_cap, "pfsp_data": args.pfsp_data, "mana_value": args.mana_value, "z_dim": fx.ZDIM, "z_pool": str(args.z_pool) if args.z_pool else "", "z_share": args.z_share, "win_balance": args.win_balance,
           "z_reward": args.z_reward, **({"z_shop": args.z_shop} if args.z_shop else {}), "z_mix": args.z_mix, "z_mix_reward": args.z_mix_reward, "reward_parts": args.reward_parts, "z_modes": args.z_modes, "z_mode_reward": args.z_mode_reward, "z_mode_time": args.z_mode_time, "z_comp": args.z_comp, "z_forbid_mask": args.z_forbid_mask, "z_winners": args.z_winners, "z_src": args.z_src, "eval_z": args.eval_z,
           "z_enforce": args.z_enforce, "z_time_scale": args.z_time_scale, "z_build": args.z_build, "z_build_labels": args.z_build_labels, "z_workers": args.z_workers,
           "grpo_share": args.grpo_share, "grpo_group": args.grpo_group, "grpo_coef": args.grpo_coef,
           "grpo_seeds": args.grpo_seeds, "grpo_branch": [float(x) for x in args.grpo_branch.split("-")],
           "eval_map": args.eval_map, "eval_z_pool": str(args.eval_z_pool) if args.eval_z_pool else "", "eval_vs": args.eval_vs,
           "heuristic_share": args.heuristic_share, "eval_heuristic": args.eval_heuristic, "heuristic_race": args.heuristic_race,
           "heuristic_strategy": args.heuristic_strategy, "teach_heuristic": args.teach_heuristic,
           "eval_guide": args.eval_guide,
           "eval_costs": order_costs(vocab, args.eval_map).tolist() if args.eval_map and args.avail_mask else None,
           "order_names": vocab.get("order_names") or {str(k): v for k, v in fx.demo_order_names(args.runs).items()}}
    if args.pin and (os.cpu_count() or 0) >= 16:
        # the learner's Python is what bounds an update, and the inference server what the games wait
        # for: each gets a core (both of its threads) that no game runs on. (CPUs 2k and 2k + 1 are a core.)
        every = sorted(os.sched_getaffinity(0))
        cfg["cpus"] = {"learner": every[:2], "server": every[2:4], "games": every[4:]}
    ctx = torch.multiprocessing.get_context("spawn")
    # the actors wait when the learner is a batch behind (unbounded, faster actors piled up steps the
    # learner then trained on several updates late: 3 after ten minutes, and growing)
    out_q, stop, render_q = ctx.Queue(maxsize=max(32, args.batch_steps // args.chunk)), ctx.Event(), ctx.Queue()
    # a pipe per game to the inference server: [actor][game] -> (the game's end, the server's)
    pipes = [[ctx.Pipe() for _ in range(args.games_per_actor + args.eval_games_per_actor)] if args.central_inference
             else None for _ in range(args.actors)]
    # --remote-games: the gateway's slots, as a local actor's games: a pipe each to the server, two rows each after
    # the local games' (fullgame/gateway.py)
    if args.remote_games and not (args.central_inference and args.infer_shm):
        raise SystemExit("--remote-games needs --central-inference 1 and --infer-shm 1")
    remote_pipes = [ctx.Pipe() for _ in range(args.remote_games)]
    local_rows = 2 * args.actors * (args.games_per_actor + args.eval_games_per_actor)
    shared_path = None
    if args.central_inference and args.infer_shm:  # the view steps and answers: two rows a game
        shared_path = f"/dev/shm/warcraftsim-{args.name}-{os.getpid()}.rows"
        c = net.config
        cfg["shared_rows"] = SharedRows(shared_path, local_rows + 2 * args.remote_games, c["G"], c["n_orders"],
                                        c["d"] if net.memory else 0, create=True).spec
    actors = [ctx.Process(target=actor_main, args=(w, cfg, out_q, stop, render_q, pipes[w] and [a for a, _ in pipes[w]]),
                          daemon=True) for w in range(args.actors)]
    if remote_pipes:
        from .gateway import gateway_main
        files = {"vocab": Path(cfg["vocab"]).read_text(),
                 "z_pool": Path(cfg["z_pool"]).read_text() if cfg.get("z_pool") else None,
                 # (the real game's strategies: --real-share's launches there, real_game_cfg)
                 **({"eval_z_pool": Path(cfg["eval_z_pool"]).read_text()} if cfg.get("eval_z_pool") else {})}
        hello = {"run": args.name, "cfg": cfg, "files": files, "start_update": cfg["start_update"],
                 "wine": {"wine": args.wine, "fsync": bool(args.fsync), "ntsync": bool(args.ntsync)}}
        from . import wire
        wire.pack_value(hello)  # (a setting the wire cannot carry: here, not at a remote machine's first connection)
        wire.load_key(args.remote_key or None, create=True)  # (made once, before several gateways look for it)
        n_gw = max(1, min(args.remote_gateways, len(remote_pipes)))
        for g in range(n_gw):  # (each its share of the slots and of their rows)
            a0, a1 = g * len(remote_pipes) // n_gw, (g + 1) * len(remote_pipes) // n_gw
            actors.append(ctx.Process(target=gateway_main, args=(cfg, [a for a, _ in remote_pipes[a0:a1]],
                                                                 local_rows + 2 * a0, out_q, stop,
                                                                 {"port": args.remote_port, "bind": args.remote_bind,
                                                                  "key": args.remote_key or None, "hello": hello,
                                                                  "index": g if n_gw > 1 else None,
                                                                  "codecs": {"zstd": ("zstd", "zlib"), "zlib": ("zlib",),
                                                                             "none": ()}[args.remote_codec]}),
                                      daemon=True))
    server_conns = [b for ps in pipes for _, b in ps] + [b for _, b in remote_pipes] if args.central_inference else []
    infer_thread = native = None
    if args.central_inference and args.infer_native:
        pass  # (set up below, after the actors started: its graphs take ~1 minute)
    elif args.central_inference and args.infer_in_learner:
        infer_thread = threading.Thread(target=inference_main, args=(cfg, server_conns, stop, True),
                                        daemon=True, name="inference")
    elif args.central_inference:
        actors.append(ctx.Process(target=inference_main, args=(cfg, server_conns, stop), daemon=True))
    if args.video_every > 0:
        actors.append(ctx.Process(target=render_main, args=(cfg, render_q, stop), daemon=True))
    for p in actors:
        p.start()
    if infer_thread is not None:
        infer_thread.start()
    if args.central_inference and args.infer_native:  # the server's loop in C++ in this process (native_infer)
        from .native_infer import NativeServer
        native = NativeServer(cfg, server_conns, device, split)
        native.start()
    _pin(cfg, "learner")  # (after the others started: they would inherit it)
    from .sysstat import Sampler  # the machine's time by part of the run (system.jsonl: the dashboard's System tab)
    Sampler(run_dir / "system.jsonl", slot=slot).start()
    info.update(status="training", started=time.time())
    save_info()
    t0 = time.time()
    agent_steps, update, episodes = ((resumed["steps"], resumed["update"], resumed["episodes"]) if resumed
                                     else (0, 0, 0))
    belief_from = update + args.belief_warmup  # (--belief: this launch's warm-up, the head alone)
    bc_iter = None
    updater = GraphedUpdate(net, ref, opt, args, device) if graphed else None
    intake = Intake(out_q, args.batch_steps, args.learner_intake)  # (--learner-intake: read ahead in the update's pauses)
    if updater is not None and args.learner_intake:
        updater.idle, updater.idle_waits = intake.fill, args.learner_intake >= 2
    noise = NoiseScale(path=run_dir / "noise_scale.json",  # (--noise-scale; a fork's start: its parent's means)
                       parent=(args.runs / args.league_from / "noise_scale.json") if args.league_from else None)
    # the exploiter's updates as CUDA graphs too (eager, an update of 4,096 steps took the learner ~3-5 s
    # every ~15 s: a quarter of its time)
    # (--graph-pools 1: in the main update's memory pool and on its capture stream; their replays are the learner's
    # thread's, one after the other)
    shared = updater if args.graph_pools else None
    x_updater = GraphedUpdate(xnet, ref, xopt, args, device, share=shared) if graphed and xnet is not None else None
    if lxs is not None and graphed:  # (one set of graphs for all the league exploiters)
        lxs.updater = GraphedUpdate(lxs.slot, ref, lxs.opt, args, device, share=shared)
    lx_rng = random.Random(f"{args.seed}/league-exploiters")  # (their restarts' draws)
    if args.bc_data:  # demonstrations for the auxiliary cloning loss, encoded by loader workers, epoch after epoch
        from .bc import Steps, as_is
        bc_paths = sorted(p for d in args.bc_data for p in d.glob("game*.npz") if ".tmp" not in p.name)
        bc_set = Steps(bc_paths, vocab, args.bc_batch, cfg["values"], order_costs(vocab, args.map), arrays=True,
                       winners=bool(args.bc_winners), max_minutes=args.bc_max_minutes,
                       strategies=strategy_pool(cfg) if args.z_pool and args.bc_z else None)

        def bc_cycle():
            epoch = 0
            while True:
                bc_set.epoch, epoch = epoch, epoch + 1
                # (workers forked, as before Python 3.14 made forkserver the default: nothing pickled)
                for b in torch.utils.data.DataLoader(bc_set, batch_size=None, num_workers=args.bc_workers, collate_fn=as_is,
                                                     worker_init_fn=lambda _i: _pin(cfg, "games"),
                                                     multiprocessing_context="fork" if args.bc_workers else None):
                    yield {k: torch.from_numpy(v) for k, v in b.items()}
        bc_iter = bc_cycle()
        print(f"auxiliary cloning loss: {len(bc_paths)} games, x{args.bc_coef}", flush=True)
    buf: list[dict] = []
    chunks: list[list[dict]] = []
    stale = []
    xbuf: list[dict] = []
    xchunks: list[list[dict]] = []
    x_stats: dict = {}

    def exploiter_update() -> None:
        """A PPO update of the exploiter on its steps (no cloning loss: it is to find what beats the
        learner, not to play like the AI), then a restart when it beats the learner often enough
        (its weights join the league) or has not in --exploiter-timeout updates."""
        nonlocal xbuf, xchunks, x_update, x_since, xopt, x_stats, x_updater
        x_stats = None
        if x_updater is not None:
            try:
                x_stats = x_updater.update(xbuf, xchunks, x_since < args.value_warmup, None)
            except Exception:  # noqa: BLE001 (the eager update from here on)
                traceback.print_exc()
                print("the exploiter's CUDA-graph update failed: the eager one from now on", flush=True)
                x_updater = None
        if x_stats is None:
            x_stats = ppo_update(xnet, ref, xopt, xbuf, args, x_since < args.value_warmup, device, xchunks, None)
        xbuf, xchunks = [], []
        x_update += 1
        x_since += 1
        xm = league.exploiter
        score = None if len(xm.recent) < 50 else 1.0 - xm.win_rate()
        if (score is not None and score >= args.exploiter_reset) or x_since >= args.exploiter_timeout:
            if score is not None and score >= args.exploiter_reset:
                path = run_dir / "checkpoints" / f"exploiter-{agent_steps:016d}.pt"
                torch.save({"model": xnet.state_dict(), "config": xnet.config, "vocab": vocab, "agent_steps": agent_steps,
                            "update": x_update}, path)
                # (--exploiter-z life: it keeps its life's strategies in the league, the file beside its checkpoint)
                zp = (save_life_z(path.with_suffix(".z.json"), league.exploiter_z, league.exploiter_life,
                                  league.exploiter_z_lives, agent_steps) if league.exploiter_z else None)
                league.add_snapshot(path, agent_steps, name=f"exploiter:{agent_steps}", z_path=zp,
                                    z_map=league.exploiter_z)
            print(f"exploiter restarts after {x_since} updates (its score against the learner: "
                  f"{'-' if score is None else f'{score:.2f}'})", flush=True)
            if args.exploiter_reset_to == "main":  # (the main's latest weights and Adam state, in place)
                exploiter_from_main(xnet, xopt, net, opt)
            else:
                xnet.load_state_dict(x_init)  # (in place: the graphs keep their weights' addresses)
                if x_adam0 is not None:  # (--exploiter-adam saved: the start's Adam state, in place)
                    adam_restore(xopt, x_adam0)
                elif x_updater is not None:  # (Adam's state zeroed in place, alike: a fresh optimizer)
                    for st in xopt.state.values():
                        for v in st.values():
                            if isinstance(v, torch.Tensor):
                                v.zero_()
                else:
                    xopt = torch.optim.Adam(xnet.parameters(), lr=args.lr, eps=1e-5)
            xm.recent = []
            league.exploiter_resets += 1
            x_since = 0
            league.exploiter_life = x_update  # (its first version, published below)
            if args.exploiter_z == "life":  # (a new life: new strategies, in the spec with its first version below)
                league.exploiter_z, league.exploiter_z_lives, _ = start_life_z(
                    run_dir, strategy_pool(cfg), x_update, agent_steps, f"{args.seed}/{args.name}", args.z_src, keep=False)
                print(life_z_line(league.exploiter_z, x_update), flush=True)
        torch.save({"model": {k: v.detach().cpu() for k, v in xnet.state_dict().items()}, "config": xnet.config,
                    "version": x_update, "since": x_since}, run_dir / "exploiter.pt.tmp")
        (run_dir / "exploiter.pt.tmp").replace(run_dir / "exploiter.pt")
        if x_since == 0 or x_update % args.exploiter_publish == 0:  # (a version for new games: see the flag)
            league.exploiter_path = publish_exploiter(xnet, x_update, run_dir, vocab)
        league.write()

    def league_exploiter_update(i: int) -> None:
        """League exploiter `i`'s update, then whether it joins the league (lx_after_update), its state saved and, at
        --exploiter-publish's beat or after it joined, a version for new games."""
        lxs.update(i, ref, args, device)
        lx_after_update(league, lxs, i, args, agent_steps, lx_rng, run_dir)
        lxn = lxs.nets[i]
        lxs.save_state(i)
        if lxn["since"] == 0 or lxn["version"] % args.exploiter_publish == 0:
            league.lx[i].path = lxs.publish(i)
        league.write()

    try:
        while agent_steps < args.timesteps:
            if native is not None and native.failed():
                raise RuntimeError(f"the native inference loop failed: {native.failed()}")
            t_collect = time.time()
            while len(buf) < args.batch_steps:
                try:
                    msg = intake.get(timeout=600)  # (those read ahead first: Intake)
                except queue.Empty:
                    raise RuntimeError("no trajectories from the actors for 10 minutes")
                if "episode" in msg:
                    e = msg["episode"]
                    if e.get("league_exploiter") is not None:  # (--league-exploiters: its game, its row and records,
                        league.lx_record(e)                      # apart from the learner's games)
                        with open(run_dir / "league-exploiters.jsonl", "a") as f:
                            f.write(json.dumps(e) + "\n")
                        continue
                    episodes += 1
                    e["episode"] = episodes
                    scen = bool(e.get("scenario"))  # (a scenario's game is another game: 0.37-0.69 won where the
                    # normal ones 0.49-0.80; out of the curriculum and the win balance; audit 6)
                    m = league.recorded(e)  # (the member whose record it goes into, if any)
                    if m is not None:
                        m.record(e["outcome"])
                        if m in league.past:
                            league.past_recent.append(1.0 if e["outcome"] > 0.5 else 0.0 if e["outcome"] < -0.5 else 0.5)
                    if "curriculum" in e and not scen:
                        league.curriculum(e["opponent"], e["outcome"], league.matchup(e["race"], e["opponent_race"]))
                    if (e["opponent"] == "self" and e["race"] != e["opponent_race"] and league.win_balance is None
                            and not e.get("drill_stage")):  # (a drill: its races and its start the drill's)
                        league.balanced(e["race"], e["opponent_race"], e["outcome"])  # (--win-balance: the model's
                        # games had driven it to 0.88 of undead's income, then the fallback of a fork; audit 5)
                    if league.win_balance is not None and "tb_x" in e and not scen:  # (--win-balance: the model's games)
                        league.win_balance.add(e["tb_x"], e.get("balance_tax", 0.0), e["outcome"])
                    if league.drills is not None and e.get("drill_stage"):  # (--drills: the attacker's score moves its
                        moved = league.drills.record(e["race"], e["drill_stage"], e["outcome"], episodes)  # race's stage)
                        if moved:
                            print(f"drills: {e['race']} {moved} to {league.drills.spec()[e['race']]} "
                                  f"({league.drills.moves[-1]['score']:.2f} over its last {drills.WINDOW} at "
                                  f"{e['drill_stage']})", flush=True)
                            league.write()  # (the spec: the actors' next drills at the new stage)
                    with open(run_dir / "episodes.jsonl", "a") as f:
                        f.write(json.dumps(e) + "\n")
                    if msg.get("late_state"):  # (--late-capture: the game's state at its minute, late.py)
                        late_game.append(run_dir / "late-states.jsonl", msg["late_state"])
                    continue
                if (msg.get("info") or {}).get("learner") == "league-exploiter":  # (--league-exploiters)
                    li = msg["info"].get("lx", -1)
                    if lxs is not None and 0 <= li < len(lxs.nets) and msg["info"].get("version", 1 << 62) >= league.lx[li].life:
                        lxn = lxs.nets[li]  # (an earlier life's game, ended after its restart: not the fresh one's)
                        lxn["buf"] += msg["steps"]
                        lxn["chunks"].append(msg["steps"])
                        if len(lxn["buf"]) >= args.exploiter_batch:
                            league_exploiter_update(li)
                    continue
                if (msg.get("info") or {}).get("learner") == "exploiter":
                    if msg["info"].get("version", league.exploiter_life) < league.exploiter_life:
                        continue  # (an earlier life's game, ended after its restart: not the fresh network's to learn)
                    xbuf += msg["steps"]
                    xchunks.append(msg["steps"])
                    if len(xbuf) >= args.exploiter_batch:
                        exploiter_update()
                    continue
                buf += msg["steps"]
                chunks.append(msg["steps"])
                stale += [update - s["version"] for s in msg["steps"] if s["version"] >= 0]
            t_train = time.time()
            steps, buf, batch_chunks, chunks = buf, [], chunks, []
            warmup = update < args.value_warmup
            args.label_w = label_weight(update, args.value_warmup, args.teach_ramp)
            stats = None
            if native is not None:  # (the inference loop's statistics: rounds during the update apart)
                native.loop.learner_busy = 1
            measured = {}
            belief_shares(args, update, belief_from, net, xnet, lxs.slot if lxs is not None else None)  # (--belief)
            if memory_fade_on:  # (published with the weights: the actors see it too)
                net.ghost_bias.fill_(-8.0 * max(0.0, 1.0 - update / args.memory_fade))
            if obs_fade_on:  # (--obs-fade: the new entity kinds, likewise; not in a fork of a network that sees them)
                net.kind_bias.fill_(-8.0 * max(0.0, 1.0 - update / args.obs_fade))
            part_stats = parts_pass(net, batch_chunks, args, device) if args.reward_parts else {}  # (--reward-parts)
            if args.noise_scale > 0 and update % args.noise_scale == 0:  # (at the weights the update starts from)
                t_noise = time.time()
                terms = args.noise_terms > 0 and update % args.noise_terms == 0
                parts = None
                if updater is not None and not terms:  # (graphed; each term's gradient stays the eager pass's)
                    try:
                        parts = updater.measure(steps, batch_chunks, warmup)
                    except Exception:  # noqa: BLE001 (a measurement only: the eager pass instead)
                        traceback.print_exc()
                        print("graphed noise measurement failed: the eager one", flush=True)
                if parts is None:
                    parts = ppo_update(net, ref, opt, steps, args, warmup, device, batch_chunks, None, measure=True,
                                       terms=terms)
                measured = {**noise.add(parts, args.minibatch), "perf/noise": time.time() - t_noise}
            nan_from = nan_start(net, opt) if args.nan_dump else None  # (--nan-dump: what the update starts from)
            if updater is not None:
                try:
                    stats = updater.update(steps, batch_chunks, warmup, bc_iter)
                except Exception:  # noqa: BLE001 (the eager update from here on)
                    traceback.print_exc()
                    print("CUDA-graph update failed: the eager one from now on", flush=True)
                    updater = None
            if stats is None:
                stats = ppo_update(net, ref, opt, steps, args, warmup, device, batch_chunks, bc_iter)
            if nan_from is not None and non_finite(stats):  # (before the act average and the games take the weights)
                dump = save_nan_dump(run_dir / "nan-dump.pt", nan_from, net, ref, vocab, args, batch_chunks, warmup,
                                     update, stats)
                nan_restore(net, opt, nan_from)  # (the stop's checkpoint: the last finite state, a resume's start)
                raise RuntimeError(f"--nan-dump: update {update + 1} went non-finite ({', '.join(non_finite(stats))}); "
                                   f"its batch and the state it started from: {dump} (scripts/nan_replay.py)")
            if ema is not None:  # --ref-ema: the anchor a step towards the updated policy (outside the graphs)
                ema.step()
                stats.update(ema.distances())
            stats.update(measured)
            stats.update(part_stats)
            if net.config.get("ghost"):
                stats["memory/ghost_bias"] = float(net.ghost_bias)
            if act is not None:  # --act-ema: the average a step towards the updated weights, then the games get it
                stats["act_ema/tau"] = act.step(len(steps))
                stats["act_ema/distance"] = act.distance()
            update += 1
            agent_steps += len(steps)
            publish(act.act if act is not None else net, update, run_dir)
            if native is not None:
                native.loop.learner_busy = 0
            if update % args.snapshot_every == 0:
                path = run_dir / "checkpoints" / f"{agent_steps:016d}.pt"
                save_checkpoint(path, net, opt, vocab, agent_steps, update, ema=ema)
                # (--act-ema: the league's snapshot is the average the games played, not the raw weights)
                league.add_snapshot(act.save(run_dir, vocab, agent_steps, update) if act is not None else path, agent_steps)
            elif update % args.checkpoint_every == 0:
                save_checkpoint(run_dir / "checkpoints" / f"{agent_steps:016d}.pt", net, opt, vocab, agent_steps, update, ema=ema)
                if act is not None:
                    act.save(run_dir, vocab, agent_steps, update)
            if xopt is not None and (update % args.snapshot_every == 0 or update % args.checkpoint_every == 0):
                save_exploiter_opt(xopt, run_dir, x_update, x_since)  # (a resume's exploiter goes on with its moments)
            if lxs is not None and (update % args.snapshot_every == 0 or update % args.checkpoint_every == 0):
                lxs.save_adams()
            if args.ref_update > 0 and ref is not None and update % args.ref_update == 0:  # --ref-update: a rolling
                ref.load_state_dict(net.state_dict())  # anchor (in place: the CUDA graphs keep their weights' addresses)
                print(f"the anchor moved to update {update}", flush=True)
            if args.shaping_anneal > 0:  # the shaping's weight to 0 over --shaping-anneal updates of this run
                league.shaping = shaping_now(args, update)
            league.write()
            now = time.time()
            if x_stats:  # the exploiter's last update
                stats.update({f"exploiter/{k.split('/')[-1]}": v for k, v in x_stats.items()})
                stats["exploiter/updates"] = x_update
            if league.exploiter_z is not None:  # (--exploiter-z life: the lives drawn so far, the current one's map)
                stats["exploiter/z_life"] = league.exploiter_z_lives
                stats["exploiter/z_matchups"] = len(league.exploiter_z)
            for li, lxn in enumerate(lxs.nets if lxs is not None else ()):  # (--league-exploiters: each one's last update)
                stats.update({f"lexploiter{li}/{k.split('/')[-1]}": v for k, v in lxn["stats"].items()})
                stats[f"lexploiter{li}/updates"] = lxn["version"]
            row = {"agent_steps": agent_steps, "epoch": update, "time": now, "uptime": now - t0,
                   "SPS": len(steps) / max(now - t_collect, 1e-9), "lr": args.lr, "value_warmup": warmup,
                   "perf/rollout": t_train - t_collect, "perf/train": now - t_train,
                   "staleness": sum(stale) / len(stale) if stale else 0.0, **stats, **league.train_keys(),
                   **(intake.stats() if args.learner_intake else {})}
            stale = []
            with open(run_dir / "train.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"update {update}: {agent_steps} steps, {row['SPS']:.0f} steps/s, {episodes} games; "
                  f"policy {stats.get('loss/policy', 0):.4f} value {stats.get('loss/value', 0):.4f} "
                  f"kl {stats.get('loss/kl', 0):.4f} ref_kl {stats.get('loss/ref_kl', 0):.4f} "
                  f"{json.dumps(league.train_keys())}", flush=True)
        info["status"] = "finished"
    except KeyboardInterrupt:
        info["status"] = "stopped"
    except Exception as e:  # noqa: BLE001
        info["status"] = f"failed: {type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        info["finished"] = time.time()
        save_info()
        save_checkpoint(run_dir / "checkpoints" / f"{agent_steps:016d}.pt", net, opt, vocab, agent_steps, update, ema=ema)
        if act is not None:  # (--act-ema: the average beside it, for the resume)
            act.save(run_dir, vocab, agent_steps, update)
        if xopt is not None:
            try:
                save_exploiter_opt(xopt, run_dir, x_update, x_since)
            except Exception as e:  # noqa: BLE001 (the stop goes on: the actors still to end)
                print(f"the exploiter's Adam state not saved: {type(e).__name__}: {e}", flush=True)
        if lxs is not None:
            try:
                lxs.save_adams()
            except Exception as e:  # noqa: BLE001
                print(f"the league exploiters' Adam states not saved: {type(e).__name__}: {e}", flush=True)
        stop.set()
        for p in actors:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
        if native is not None:
            native.stop()
        if shared_path:
            Path(shared_path).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
