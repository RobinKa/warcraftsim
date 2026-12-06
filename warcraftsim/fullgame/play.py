"""Play a behavior-cloned whole-game policy (fullgame/bc.py) against the built-in AI.

    python3 -m warcraftsim.fullgame.play runs/bc/fullgame-1/policy.pt --games 20 --race human --ai-race orc

(the torch Python). The agent takes a computer slot without an AI: every order its units get
comes from the policy. Each step it sees what the demonstrations' players saw (fullgame/features:
its own units, the enemy's and neutral units it can see, resources, supply, time, races,
upgrades), and each own unit gets the order the policy samples (or none): an order at once
(train, research, stop, ...), at a point (move, build: the order is the building's type), on a unit
(attack, harvest, repair, ...), on a tree (harvest: the tree nearest the chosen point) or a hero
skill to learn.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
from collections import Counter, deque
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..protocol import (Build, Buy, Command, DropItem, EventKind, ImmediateOrder, LearnSkill, NeutralPointOrder,
                        Observation, PickUp, PickUpAt, PointOrder, TargetDestructable, TargetOrder, UseItem)
from ..runtime.instance import Agent, BuiltinAI, GameInstance, GameSetup
from . import features as fx
from .collect import Films, series
from .model import load, sample_points
from .neutral import is_ware, nearest_shop, sells

TYPE_CODE = fx.TYPE_CODE  # orders at or above this are unit / building / upgrade / ability codes


def rawcode_or(order: int) -> str:
    from ..protocol import rawcode
    return rawcode(order) if order and order >= TYPE_CODE else str(order)


def unit_rows(obs: Observation, t: int) -> np.ndarray:
    """The observation's units as rows of collect.UNIT_COLS, then a hero's items and abilities (features.ROW_COLS:
    its 6 items' types, per ability slot its level and cooldown left in 0.1 s; zeros for others)."""
    ua = getattr(obs, "unit_array", None)
    if ua is not None:  # (native observations: the table's first 31 columns are these, after the step)
        cols = fx.ROW_COLS
        out = np.empty((len(ua), cols), np.int64)
        fill = unit_rows.__dict__.get("fill")  # (in C, fullgame.trace.fill_rows: imported once; numpy's casting copy
        if fill is None:                       # had been ~30k instructions a step)
            from .trace import fill_rows as fill
            unit_rows.fill = fill
        if not fill(ua, t, out, cols):
            out[:, 0] = t
            out[:, 1:] = ua[:, :cols - 1]
        return out
    return np.asarray([(t, u.id, u.type_id, u.owner, u.x, u.y, u.facing, u.hp, u.max_hp, u.mana, u.max_mana,
                        u.order, int(u.flags), u.visible_to, u.resource, u.hero_level, u.hero_xp, u.skill_points,
                        *(tuple(u.items) + (0,) * 6)[:6],
                        *(v for lv, cd in (tuple(u.abilities) + ((0, 0.0),) * 4)[:4] for v in (lv, int(round(cd * 10)))))
                       for u in obs.units], np.int64).reshape(-1, fx.ROW_COLS)


_LAZY: dict = {}  # (sibling modules imported on first use: an import statement in a function took ~5k instructions)


def _shopitems():
    return _lazy("shopitems")


def _lazy(name: str):
    m = _LAZY.get(name)
    if m is None:
        import importlib
        m = _LAZY[name] = importlib.import_module(f".{name}", __package__)
    return m


def _featnative():
    return _LAZY.get("featnative") or _lazy("featnative")


def _macros():
    return _LAZY.get("macros") or _lazy("macros")


def _herodata():
    return _LAZY.get("herodata") or _lazy("herodata")


REPAIR = 852024  # the order a worker resumes a building with
QUEUE_MAX = 7  # a building's queue: at most this many units and research
LOADED = 32  # (UnitFlags.LOADED: in a burrow or a transport)
RESTORE, RENEW = 852202, 852161  # (undead acolytes' and night elf wisps' repairs: finished buildings only)
# buildings a player needs one of (altars, the upgrade buildings, the shops): a second never sent (each unit samples
# its own order: 2-3 workers had built one in a step; a second altar, war mill or graveyard in 24-52% of short won
# games; audit 8)
ONE_OF = {int.from_bytes(c.encode(), "big") for c in ("halt", "oalt", "uaod", "eate", "hbla", "ofor", "ugrv", "edob",
                                                      "hvlt", "ovln", "utom", "eden", "otto", "usap", "obea")}
ATTACK = 851983
# (a patrol on a point: an attack-move there and back, its units fighting what they meet on the way; --econ-masks bit
# 2048's camp test takes it as an attack, BCAgent._into_camp)
PATROL = 851990
EXPAND, CREEP, MIX, PICKUP = 990001, 990002, 990003, 990004  # (macros.EXPAND, .CREEP, .MIX, .PICKUP)
HAUNT = int.from_bytes(b"ugol", "big")
WISP = int.from_bytes(b"ewsp", "big")
REFUSED_CTX = 40  # (refused orders a game whose context is kept)
MINE_WORKERS, MINE_NEAR = fx.MINE_WORKERS, fx.MINE_NEAR  # (a haunted or entangled mine's workers at most; how near)
# (--econ-masks bit 64: a morphed form's type -> its way back, the unmorphed form's -> that order: features.MORPHED)
MORPHED_BACK = {int.from_bytes(f.encode(), "big"): back for f, (_, back) in fx.MORPHED.items()}
UNMORPHED = {int.from_bytes(b.encode(), "big"): back for _, (b, back) in fx.MORPHED.items()}
HIDDEN = 16  # (UnitFlags.HIDDEN: a worker inside a gold mine)
MACHINES = fx.REPAIR_MACHINES  # (repairable)
MINED_BY = {"undead": HAUNT, "nightelf": int.from_bytes(b"egol", "big")}  # (their own; humans and orcs: a plain one)
EXPAND_HALLS = {r: int.from_bytes(h.encode(), "big") for r, h in (("human", "htow"), ("orc", "ogre"), ("nightelf", "etol"))}
CANCEL = 851976  # a building's queue: its last unit
# a frame's orders the game may take (_futile: a building under construction casts nothing): its cancel, its rally point
# (setrally; a right-click on a point or a unit)
FRAME_ORDERS = frozenset((CANCEL, 851980, fx.SMART))
ALTARS = [int.from_bytes(c.encode(), "big") for c in ("halt", "oalt", "uaod", "eate")]
ENTANGLE = 852147  # a tree of life's entangle gold mine (tested 2026-10-23: given 840 from the mine, it uproots, walks
# nearer and the mine is entangled ~9 s on)
TREES_OF_LIFE = [int.from_bytes(c.encode(), "big") for c in ("etol", "etoa", "etoe")]
NGOL, EGOL = int.from_bytes(b"ngol", "big"), int.from_bytes(b"egol", "big")
# the episode row's hero deaths (BCAgent._watch_heroes, _hero_death; weakness analysis 2026-11-28, section 2: the policy's
# hero died first in 49 of 58 losses, 57 of 141 deaths at level 1, and the traces could not say why)
HERO_TRACK_S, HERO_HP_EVERY = 10.0, 2.0  # (its hit points over the last 10 s, a share every 2 s)
HERO_NEAR, HERO_HALL_NEAR, HERO_DEATHS_MAX = 1200.0, 1500.0, 40  # (the armies around it; a hall near; records a game)
CREEP_OWNER = 12  # (neutral hostile)
# (--econ-masks bits 2048 and 16384: what BCAgent._into_camp kept from a camp -> the episode row's count of it)
CAMP_MASKED = {"attack": "hero_camp_masked", "move": "hero_camp_masked_moves", "buy": "hero_camp_masked_buys"}
ILLUSION = 512  # (UnitFlags.ILLUSION)
HALL_CODES = fx.codes(int.from_bytes(c.encode(), "big") for c in (
    "htow", "hkee", "hcas", "ogre", "ostr", "ofrt", "unpl", "unp1", "unp2", "etol", "etoa", "etoe"))
PORTAL_ITEM = int.from_bytes(b"stwp", "big")
HEAL_ITEMS = frozenset(int.from_bytes(c.encode(), "big") for c in (  # (shopitems.HEALS, the creeps' drops, the
    "phea", "pghe", "hslv", "sreg", "shea", "pres", "hlst", "rej1", "rej2", "rej3", "rej4", "rej5", "rej6"))  # teacher's)
# (as features.isin's sorted arrays: per step)
TREE_CODES, ALTAR_CODES, MINED_CODES = fx.codes(TREES_OF_LIFE), fx.codes(ALTARS), fx.codes(MINED_BY.values())
HARVESTING_CODES = fx.codes(list(fx.HARVESTING) + [fx.SMART])
ENTANGLE_NEAR, ENTANGLE_EVERY = 1200.0, 20  # (a tree this near a mine no one entangled: the order, again after so
# many steps until it is)
TIERS = {int.from_bytes(c.encode(), "big") for c in ("hkee", "hcas", "ostr", "ofrt", "unp1", "unp2", "etoa", "etoe")}
MILITIA_ORDERS = frozenset((fx.MILITIA_CONVERT, fx.MILITIA_CALL, fx.MILITIA_OFF, fx.TOWNBELL_ON, fx.TOWNBELL_OFF,
                            fx.MILITIA_UNCONVERT))  # (BCAgent._militia)
REVIVE = 852039  # an altar's revival of a dead hero: a target order on it (its training order is refused; tested
# 2026-10-22: accepted ~7 s after the death, at 425 x 0.4 gold for a level 1 hero)
BUY_REACH, BUY_ARRIVED = 500.0, 6  # (a buyer this near its shop this many steps: free again, _release_buyers)
SKILL_WAIT_STEPS = 20  # (--macros 3: a skill point unspent this long, 10 s, is spent for the policy)
PICKUP_COMMIT_STEPS = 8  # (a hero sent to pick up an item: 4 s to walk there, macros.PICKUP_NEAR at ~300 a second,
# unless it picks something up before)
BUY_COMMIT_STEPS = 120  # (a unit sent to buy: 60 s to walk there, the harness keeps the purchase pending meanwhile; a
# worker from its start reached the tavern, unseen, in 77 steps)
BUY_JUMP, BUY_SPEED = 600.0, 522.0  # (a buyer moved farther than this plus the engine's top speed times the seconds since it
# was seen last was moved, not walking: a town portal's ~3,000-8,000, a staff of teleportation's; its walk is over,
# _end_buy. A hero walks 270-320 a second, ~150 a step)
FRAME_NEAR = 450.0  # (a worker repairing this near a frame of its player's constructs it: recorded human games, the
# repairing builder's distance to its frame's centre a median 113-280 by type, a town hall's 280)


def constructing(own: np.ndarray, repairing, frames) -> set:
    """The ids of the workers among `repairing` (ids: workers whose current order is repair) within FRAME_NEAR of one of
    `frames` (ids: the player's buildings under construction), of the player's rows `own`: those building a frame (a
    human builder's order while it constructs is "repair", as a helper's)."""
    if not len(repairing) or not len(frames):
        return set()
    ids = own[:, fx.C_ID]
    fr = own[fx.isin(ids, fx.codes(frames))][:, [fx.C_X, fx.C_Y]].astype(np.float64)
    rp = own[fx.isin(ids, fx.codes(repairing))]
    if not len(fr) or not len(rp):
        return set()
    d = np.hypot(rp[:, None, fx.C_X] - fr[None, :, 0], rp[:, None, fx.C_Y] - fr[None, :, 1]).min(1)
    return set(rp[d < FRAME_NEAR, fx.C_ID].tolist())


class BCAgent:
    """The policy playing one player of a live game."""

    def __init__(self, net, vocab: dict, player: int, device, temperature: float = 1.0, order_temperature: float = 1.0,
                 costs=None, steps=None):
        """`costs` (costs.order_costs): orders the player can't pay for yet are masked; `steps` (costs.research_steps):
        a research at the cost of the level the player would research next."""
        self.net, self.enc, self.player, self.device = net, fx.Encoder(vocab, costs, steps), player, device
        self.temperature = temperature
        self.order_temperature = order_temperature  # sharpens the choice among orders only
        self.orders = [(0, 0)] + [tuple(o) for o in vocab["orders"]]  # class -> (order id, kind)
        self.view = None
        self.trees: dict[int, tuple[int, int]] = {}
        self.issued = 0
        # a worker repairing counts as building too: with the built-in AI advising (collect.Shadow) a
        # builder the AI pulled away is sent back to its building with "repair", and the policy then
        # gave it another order (human buildings started by 2 minutes, finished: 1.2 a game, 4.2 without)
        self.repair_builds = False
        self.full = None  # (--full-vocab: its orders' checks, fullvocab.Checks; the class its orders start at)
        if vocab.get("full_vocab"):
            from . import fullvocab
            self.full = fullvocab.Checks(vocab)
            self.full_from = int((vocab.get("full_vocab_from") or {}).get("orders", len(vocab["orders"]))) + 1
            self.full_sent: dict[str, list[int]] = {}  # (order name -> [sent, accepted]: the episode row)
            self.cooling: dict[tuple[int, int], int] = {}  # ((unit, class) -> the step its ability is ready again)
            self.timed_sent: dict[int, tuple[int, int]] = {}  # (unit -> (class, steps of its cooldown) sent this step)
            self.autocast: dict[tuple[int, str], bool] = {}  # ((unit, ability) -> on: its autocast, an ancient rooted)
            self.toggles_sent: dict[int, tuple[str, bool]] = {}  # (unit -> (ability, the state asked) sent this step)

    def begin(self, obs: Observation, races: list[int]) -> None:
        rows = unit_rows(obs, 0)
        sign = self.enc.side(rows, self.player)
        self.view = self.enc.view(self.player, sign, races)
        p = obs.players.get(self.player)  # (its start: --macros' expand finds its natural from it)
        self.view.start = (p.start_x, p.start_y) if p is not None and hasattr(p, "start_x") else None
        self.trees = {d.id: (d.x, d.y) for d in (obs.destructables or [])}
        self.h = None  # the memory core's state (FullGameNet.memory)
        self.building_since: dict[int, int] = {}  # worker -> the step it started its building order
        self.buying_since: dict[int, int] = {}  # unit -> the step it was sent to buy (protocol.Buy: on its way)
        self.last_point: dict[int, tuple] = {}  # unit -> (order, x, y) of its attack-move or move (--order-masks bit 8)
        self._hero_rows: dict[int, deque] = {}  # hero -> its rows of the last 10 s (_watch_heroes)
        self.hero_deaths: list[dict] = []  # (the game's: the episode row's)
        self.t = 0
        if self.full is not None:  # (--full-vocab: the cooldowns and autocasts, a new game's; the view's mask reads them)
            self.cooling.clear()
            self.autocast.clear()
            self.view.cooling = self.cooling
            self.view.autocast = self.autocast

    def accepted(self, cmds: list[Command], results: list[bool]) -> None:
        """The game's answer to the last step's orders: accepted train / research orders queue, and
        accepted orders set what the workers harvest (View.assign)."""
        if not cmds:  # (no order sent: nothing below changes; ~half the steps)
            self.__dict__.setdefault("order_results", {})
            self.__dict__.setdefault("refused_ctx", [])
            return
        rule = self.view.__dict__.get("late_expand")
        if rule is not None:  # (the late second mine: its hall refused, its workers moved; lateexpand.py)
            rule.results(cmds, results)
        self.view.record_orders((c.unit, c.order, 0) for c, ok in zip(cmds, results)
                                if ok and isinstance(c, ImmediateOrder))
        # each unit's last order and its target (features.A_LAST), as the recorded orders give them
        self.view.note_orders([(c.unit, getattr(c, "order", getattr(c, "building", 0)), 1, c.x, c.y, 0) if hasattr(c, "x")
                               else (c.unit, c.order, 2, 0, 0, c.target) if hasattr(c, "target")
                               else (c.unit, c.order, 0, 0, 0, 0)
                               for c, ok in zip(cmds, results)
                               if ok and hasattr(c, "unit") and (hasattr(c, "order") or hasattr(c, "building"))],
                              self.t, self.trees)
        held = self.view.__dict__.setdefault("held_jobs", {}) if fx.GOLD_CAP else None
        for c, ok, res in zip(cmds, results, getattr(self, "sent_resources", [])):
            unit = getattr(c, "unit", None)
            if ok and unit is not None:
                if held is not None:  # (--econ-masks bit 512: a job kept over a militia's or a burrow's stretch, below)
                    if res is None and ((isinstance(c, ImmediateOrder) and c.order in fx.BACK_TO_WORK_CALLS)
                                        or (isinstance(c, TargetOrder) and c.order == fx.BOARD)):
                        job = self.view.assign.get(unit)
                        if job is not None:  # (none now: the one kept at its call stays, for its back to work)
                            held[unit] = job
                    else:
                        held.pop(unit, None)
                if res is None:
                    self.view.assign.pop(unit, None)
                else:
                    self.view.assign[unit] = res
                    self.view.added(unit)  # (the view's forgetting of gone units: View.added)
                    if res == "gold" and hasattr(c, "target"):  # (its mine: another one is a transfer, not redundant)
                        self.view.mine_of[unit] = c.target
        pending = getattr(self.view, "expanding", None)
        if pending is not None and any(not ok and getattr(c, "unit", None) == pending[1]  # (a refused expand: no other
                                       and (getattr(c, "building", None) in EXPAND_HALLS.values() or getattr(c, "order", None) == HAUNT)
                                       for c, ok in zip(cmds, results)):  # blocked for its 60 s; audit 8)
            self.view.expanding = None
        if fx.ORDER_MASKS & fx.REPEAT_ORDERS:  # (--order-masks bit 8: each unit's attack-move or move the game took,
            last = self.__dict__.setdefault("last_point", {})  # until its next order of another kind; commands())
            for c, ok in zip(cmds, results):
                unit = getattr(c, "unit", None)
                if ok and unit is not None:
                    if isinstance(c, PointOrder) and c.order in (ATTACK, fx.MOVE):
                        last[unit] = (c.order, float(c.x), float(c.y))
                    else:
                        last.pop(unit, None)
        if fx.ORDER_MASKS & fx.QUICK_CANCELS:  # (--order-masks bit 32: each building's last train, research or tier the
            trained = self.__dict__.setdefault("trained_at", {})  # game took, and when; commands())
            for c, ok in zip(cmds, results):
                if ok and isinstance(c, ImmediateOrder) and c.order >= TYPE_CODE:
                    trained[c.unit] = self.t
        buying = getattr(self, "buying_since", {})
        tally = self.__dict__.setdefault("order_results", {})  # (per kind of order: sent, refused; the episode row)
        ctx = self.__dict__.setdefault("refused_ctx", [])  # (the first refused orders' context: the episode row)
        rows = getattr(self, "rows", None)
        for c, ok in zip(cmds, results):
            o = getattr(c, "order", None) or getattr(c, "building", None) or getattr(c, "item", None) or getattr(c, "ability", 0)
            key = f"{type(c).__name__}:{fx.rawcode(int(o)) if isinstance(o, int) and o >= TYPE_CODE else o}"
            sent, refused = tally.get(key, (0, 0))
            tally[key] = (sent + 1, refused + (not ok))
            if not ok and len(ctx) < REFUSED_CTX and rows is not None:
                ctx.append(self._refusal(c, key, rows))
        if fx.FUTILE_MASK:  # (--econ-masks bit 64: a mine that refused a harvest is full for a while, its miners
            full = self.view.__dict__.setdefault("full_mines", {})  # mining with their current order 0 at times)
            for c, ok in zip(cmds, results):
                if not ok and isinstance(c, TargetOrder) and c.order == fx.HARVEST:
                    full[c.target] = self.t
        if fx.SHOP_ITEMS:
            sent = self.__dict__.setdefault("use_sent", {})
            uses = self.__dict__.setdefault("item_uses", {})
            for c, ok in zip(cmds, results):  # (the policy's uses; the game answers False for a point's use, and acts)
                if isinstance(c, UseItem) and (c.unit, c.slot) in sent:
                    code, kind = sent.pop((c.unit, c.slot))
                    if ok or kind == fx.POINT:
                        uses[code] = uses.get(code, 0) + 1
        for c, ok in zip(cmds, results):  # (a revival the altar took: under way, View.tech_allowed)
            if ok and isinstance(c, TargetOrder) and c.order == REVIVE:
                self.view.__dict__.setdefault("reviving", {})[c.target] = self.t
        picking = getattr(self, "picking_since", {})
        for c, ok in zip(cmds, results):  # (a buy or a pick-up the game refused: the unit is free again)
            if not ok and isinstance(c, Buy):
                buying.pop(c.unit, None)
                getattr(self, "hiring", {}).pop(c.unit, None)  # (its money no longer kept; audit 10)
            elif not ok and isinstance(c, PickUp):
                picking.pop(c.unit, None)
        if self.full is not None:  # (--full-vocab: a timed ability the game took cools down; its special orders' answers)
            pending = self.__dict__.pop("full_pending", {})
            for c, ok in zip(cmds, results):
                unit = getattr(c, "unit", None)
                got = self.timed_sent.get(unit) if unit is not None else None
                if got is not None and ok:
                    self.cooling[(unit, got[0])] = self.t + got[1]
                tg = self.full.toggle_ids.get(getattr(c, "order", None)) if isinstance(c, (ImmediateOrder, PointOrder)) else None
                if tg is not None:  # (an autocast on or off, a root or unroot, old orders too; taken: switched; refused: it
                    self.autocast[(unit, tg[0])] = tg[1]  # was so already, scripts/vocab_probe.py)
                name = pending.get(id(c))
                if name is not None and ok:
                    self.full_sent[name][1] += 1
            self.timed_sent.clear()
            self.toggles_sent.clear()

    def _sample(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Categorical(logits=logits / self.temperature).sample()

    def observe(self, obs: Observation, t: int, rows: np.ndarray | None = None) -> dict | None:
        """This step's view (features.View.step), or None when the player has no units. `rows`:
        unit_rows(obs, t) when already made (both sides of a self-play game share them)."""
        picking = getattr(self, "picking_since", {})
        rows = unit_rows(obs, t) if rows is None else rows
        self.rows = rows
        if fx.SHOP_ITEMS:
            self._count_items(rows, obs.events, obs.game_time)
        for e in obs.events:
            if int(e.kind) == int(EventKind.TREE_DEATH):
                if self.trees.pop(e.a, None) is not None:
                    self.__dict__.setdefault("_fallen", []).append(e.a)  # (_nearest_tree: its table marks them)
            elif int(e.kind) == int(EventKind.ITEM_PICKUP):
                picking.pop(e.a, None)  # (a hero sent to pick up an item: free again once it holds one)
                if e.c and (rows[:, fx.C_ID] == e.a).any() and int(rows[rows[:, fx.C_ID] == e.a][0, fx.C_OWNER]) == self.player:
                    self.picked_up = getattr(self, "picked_up", 0) + 1  # (an item off the ground: the episode row)
        self.t = t
        p = obs.players.get(self.player)
        me = (np.asarray([t, self.player, p.gold, p.lumber, p.food_used, p.food_cap, p.upkeep, p.gold_gathered,
                          p.lumber_gathered, p.structures, int(p.result)]) if p is not None else None)
        self.me = me
        events = np.asarray([(t, int(e.kind), e.a, e.b, e.c) for e in obs.events], np.int64).reshape(-1, 5)
        q = obs.players.get(1 - self.player)  # (the privileged block: the value only, features.View.priv)
        opp = (np.asarray([t, 1 - self.player, q.gold, q.lumber, q.food_used, q.food_cap, q.upkeep]) if q is not None
               else None)
        self.view.ground = getattr(obs, "ground", ())  # (--macros 2: the items lying on the ground, macros.pickable)
        hiring = getattr(self, "hiring", {})  # (a tavern hero's hire on its way: its money kept, View.hire_class; it
        self.view.hire_class = next((self.enc.order_index.get((oid, fx.UNIT)) for oid in hiring.values()), None)
        self.view.hire_free = bool(set(hiring) & getattr(self, "free_hires", set()))  # (the first hero's: free, its
        # money not kept; its full price had been, audit 11)
        self.view.hiring_heroes = frozenset(hiring.values())  # counts as a hero: the masks' hero count, audit 10)
        st = self.view.step(rows, me, events, t, opp)
        self.now = getattr(obs, "game_time", t * self.view.step_seconds)  # (the game second: lateexpand's times)
        self._watch_heroes(rows, obs.events, self.now)  # (the episode row's hero deaths: logging only)
        # the workers busy with a building order (features.building), and since when (the view's own entities' workers
        # on a building order, repairing, and its frames, when featnative made them: View._marks)
        # (a human builder's current order while it constructs is "repair", not the building's: recorded games, 9,464 of
        # 9,583 human frame-steps with a worker near had one repairing and none on the type. Committed then only on its
        # walk, the policy pulled builders off their frames, which stalled for good (no resume under --econ-masks 16, no
        # cancel): a repairing worker this near a frame of its player's is building it; bug finder 2026-11-10)
        own = st["sel"][:st["n_own"]]
        marks = getattr(self.view, "_marks", None)
        if marks is not None:
            busy = set(marks[0]) | (set(marks[1]) if self.repair_builds else constructing(own, marks[1], marks[2]))
            self._frames_of = (st, marks[2])
        else:
            cur = own[:, fx.C_ORDER]  # (by masks: a unit at a time, numpy's scalars, had been ~1% of an actor's time)
            work = own[:, fx.C_FLAGS] & fx.WORKER > 0
            to_build = (cur >= fx.TYPE_CODE) | ((cur == REPAIR) if self.repair_builds else False)
            busy = set(own[work & to_build, fx.C_ID].tolist())
            if not self.repair_builds:
                busy |= constructing(own, own[work & (cur == REPAIR), fx.C_ID].tolist(),
                                     own[own[:, fx.C_FLAGS] & fx.CONSTRUCTING > 0, fx.C_ID].tolist())
            self._frames_of = None
        self.building_since = {u: self.building_since.get(u, t) for u in busy}
        return st if st["n_own"] > 0 else None

    def commands(self, st: dict, order, tgt, bx, by) -> list[Command]:
        """The orders sampled for the view's own units (order class, pointer, x and y bins per unit;
        sequences over the first min(n_own, MAX_OWN) units) as game commands."""
        out: list[Command] = []
        self._release_buyers(st["sel"][:st["n_own"]])
        if self.full is not None:
            self.timed_sent.clear()
            self.toggles_sent.clear()
        expanded = False  # (--macros: one expand order a step)
        built: set[int] = set()  # (one building of a kind a step)
        queue: dict[int, int] = {}  # (this step's train and research orders a building)
        me, costs = getattr(self, "me", None), self.enc.costs  # the step's money, spent order by order (each order's
        budget = [int(me[2]), int(me[3])] if me is not None and costs is not None else None  # mask checks it alone:
        # a tier taken, then two builds refused at 212 gold; 32-140 paid orders refused a training game; audit 9)
        if costs is not None and getattr(self.view, "free_hero", False) and self.enc.costs_first is not None:
            costs = self.enc.costs_first  # (the first hero free: the mask's costs, View.step)
        if costs is not None and self.enc.level_rows and getattr(self.view, "costs_now", None) is not None:
            costs = self.view.costs_now  # (the mask's, View.step: a research at its next level's cost too; a dead hero's
            # revival at its price, below)
        hire = getattr(self.view, "hire_class", None)
        kept = {r[0]: (r[1], r[2]) for r in (getattr(self.view, "reserve", None), getattr(self.view, "revive_kept", None))
                if r is not None}  # (as the mask, --econ-masks bit 2's revival too;
        if hire is not None and costs is not None and not getattr(self.view, "hire_free", False):  # (the target's next
            kept[hire] = (int(costs[hire][0]), int(costs[hire][1]))  # item and a hire on its way keep theirs)
        # a dead hero's revival the policy chose this step: its money kept before the step's other orders (its order
        # had paid nothing, so the step's other orders spent the gold first and the game refused it: fgself-155's
        # refused revivals mostly at 85-500 gold, the level 1 revival's 85 and more)
        dead = self.view.dead_heroes
        revival = getattr(self.view, "costs_now", None)  # (the mask's costs: a dead hero's order at its revival's)
        if dead and revival is not None and budget is not None:
            for i in np.flatnonzero(np.asarray(order[:min(st["n_own"], fx.MAX_OWN, len(order))])).tolist():
                c = int(order[i])
                if self.orders[c][1] in (fx.IMMEDIATE, fx.UNIT) and self.orders[c][0] in dead and c not in kept:
                    g, l = int(revival[c][0]), int(revival[c][1])
                    if g <= budget[0] - sum(v[0] for v in kept.values()) and l <= budget[1] - sum(v[1] for v in kept.values()):
                        kept[c] = (g, l)  # (one it can't pay keeps nothing from the rest)
        if budget is not None:
            budget = [budget[0] - sum(v[0] for v in kept.values()), budget[1] - sum(v[1] for v in kept.values())]

        def pay(c: int, table=None) -> bool:
            if budget is None or c is None:
                return True
            back = kept.pop(c, (0, 0))  # (a kept item itself: its own money back)
            budget[0], budget[1] = budget[0] + back[0], budget[1] + back[1]
            tab = costs if table is None else table  # (a revival: the mask's costs, its revival's price)
            g, l = int(tab[c][0]), int(tab[c][1])
            # (only for what it costs, as the mask's max(0, ...): a lumber-short reserve put the lumber below 0, and every
            # order was refused, a footman or a worker too: 230 a target game, armies never trained; audit 10)
            if (g > 0 and g > max(0, budget[0])) or (l > 0 and l > max(0, budget[1])):
                self.over_budget = getattr(self, "over_budget", 0) + 1
                return False
            budget[0] -= g
            budget[1] -= l
            return True

        def produce(unit: int, oid: int, c) -> bool:
            """A train, research or tier order at a building: not at a hall upgrading (the game refuses all of it),
            not to a full queue, paid from the step's budget; counted in the step's queue."""
            if unit in frames:  # (a frame trains nothing: hero orders at altar frames refused; audit 11)
                self.frame_orders = getattr(self, "frame_orders", 0) + 1
                return False
            if unit in self.view.own_buildings:
                m = self.view.making.get(unit)
                if m is not None and m[0] == 4:  # (a tier under way: refused, ~1,500 workers a game at a keep; audit 10)
                    self.upgrading_refused = getattr(self, "upgrading_refused", 0) + 1
                    return False
                if self.view.queued.get(unit, 0) + queue.get(unit, 0) >= QUEUE_MAX:  # (a full queue refuses it)
                    self.full_queue = getattr(self, "full_queue", 0) + 1
                    return False
            if not pay(c):
                return False
            queue[unit] = queue.get(unit, 0) + 1
            return True
        self.last_sent: list[tuple[int, int]] = []  # (order id, kind) of what it sent: the video's panel
        self.sent_resources: list[str | None] = []  # per command: what it sends the worker to harvest (accepted())
        sel = st["sel"]
        self.view_n_own = st["n_own"]
        own_sel = sel[:st["n_own"]]
        fr = getattr(self, "_frames_of", None)  # (its frames: observe's, of this step's view)
        frames = set(fr[1]) if fr is not None and fr[0] is st else set(
            own_sel[(own_sel[:, fx.C_FLAGS] & fx.CONSTRUCTING) > 0, fx.C_ID].tolist())
        n = min(st["n_own"], fx.MAX_OWN, len(order))
        has_militia = bool((own_sel[:, fx.C_TYPE] == fx.MILITIA_T).any())
        repair_ids = getattr(self.view, "repair_ids", None) if fx.REPAIR_MASK else None  # (--econ-masks bit 16)
        gold = self.view.__dict__.get("gold") if fx.GOLD_CAP else None  # (--econ-masks bit 512: this step's gold workers,
        gold_worker = fx.GOLD_CAP_WORKERS.get(fx.RACES[self.view.races[self.player]]) if gold is not None else None
        gold_added: dict[int, int] = {}  # View.step's; human and orc only. The step's gold orders sent, by mine)
        escape = self._escapes() if fx.HERO_ESCAPE else None  # (--econ-masks bit 1024: hero -> its town portal's use)
        camps = self.view.__dict__.get("creeps_known") if fx.CAMP_MASK else None  # (--econ-masks bit 2048: View.step's)
        # the late second mine (a policy spec's "late_expand", selfplay --late-expand; lateexpand.py): its orders of the
        # step (appended below, after the policy's), the hall's cost taken from the step's budget first; its units
        # (the camp's group, the builder, the workers it moves) get none of the policy's orders while it holds them;
        # once the hall is done a harvest pointed at the dry main goes to the new mine while that has room
        rule = self.view.__dict__.get("late_expand")
        rule_out = rule.step(self, budget, costs) if rule is not None and getattr(self, "rows", None) is not None else ()
        held = rule.held if rule is not None else None
        moved = rule.moved_to if rule is not None else None
        for i in np.flatnonzero(np.asarray(order[:n])).tolist():  # (the units given an order: most are given none)
            c = int(order[i])
            oid, kind = self.orders[c]
            if kind == fx.UNIT:
                ttype = int(sel[int(tgt[i]), fx.C_TYPE])
                res = fx.harvest_resource(oid, kind, fx.GOLD_MINES[0] if oid == fx.HARVEST else ttype)
            else:
                res = fx.harvest_resource(oid, kind, None)
            unit = int(sel[i, fx.C_ID])
            if escape and unit in escape:  # (--econ-masks bit 1024: the hero reads its town portal instead, below)
                continue
            if held and unit in held:  # (the late second mine's units: its order instead, below)
                rule.held_orders += 1
                continue
            same = True  # (gold from another mine than its own: a transfer, not redundant)
            gold_mine = None
            if res == "gold" and kind == fx.UNIT:
                gold_mine = mine = self._mine(sel, int(tgt[i]), i)  # (its own mine looked for only when it has none)
                if (moved is not None and oid == fx.HARVEST and mine is not None and mine == moved[0]
                        and rule.room(self, sel, gold, gold_added, unit)):  # (the dry main's: the new mine, lateexpand)
                    gold_mine = mine = moved[1]
                    rule.rewritten += 1
                same = mine is None or mine == (self.view.mine_of[unit] if unit in self.view.mine_of else self._mine(sel, -1, i))
            current = int(sel[i, fx.C_ORDER])
            if current == fx.SMART and int(sel[i, fx.C_TYPE]) == WISP and self._at_own_mine(sel, i):  # (a wisp
                current = fx.HARVEST  # mining shows "smart": a harvest re-sent was refused, 318 a game; one walking
                # on a right-click elsewhere is not mining: its harvest goes out; audit 6)
            if fx.redundant(oid, kind, current, res, self.view.assign.get(unit), same):
                continue  # it harvests that already
            if self.committed(unit):
                continue  # on its way to build, or building: another order would cancel it
            if int(sel[i, fx.C_FLAGS]) & LOADED:  # (a peon in a burrow, a unit in a transport: the game refuses its orders,
                self.loaded_orders = getattr(self, "loaded_orders", 0) + 1  # moves orc's most refused kind; audit 10)
                continue
            if gold_mine is not None and gold_worker is not None and int(sel[i, fx.C_TYPE]) == gold_worker:
                # (--econ-masks bit 512: a mine with its gold workers takes no more, the step's sent ones counted; the
                # worker harvests the tree nearest the mine's hall instead, or nothing if it chops already. The mine:
                # the harvest's (_mine's), a right-click's own target; one not a plain mine has no count)
                at = gold_mine if oid == fx.HARVEST else int(sel[int(tgt[i]), fx.C_ID])
                if gold.full(at, unit, gold_added.get(at, 0)):
                    self.gold_full_masked = getattr(self, "gold_full_masked", 0) + 1
                    tree = self._to_trees(unit, current, gold, at, (float(sel[i, fx.C_X]), float(sel[i, fx.C_Y])))
                    if tree is not None:
                        self.last_sent.append((fx.HARVEST, fx.TREE))
                        out.append(tree)
                        self.sent_resources += [None] * (len(out) - len(self.sent_resources) - 1) + ["lumber"]
                    continue
                gold_added[at] = gold_added.get(at, 0) + 1
            masked = (self._into_camp(sel, i, oid, kind, int(tgt[i]), int(bx[i]), int(by[i]), st, camps)
                      if camps is not None and (oid in (ATTACK, fx.SMART, PATROL) or fx.CAMP_MOVES)
                      and int(sel[i, fx.C_FLAGS]) & fx.HERO else "")
            if masked:  # (--econ-masks bit 2048: into a creep camp too strong for the hero's group; not sent, what it did.
                name = CAMP_MASKED[masked]  # bit 16384: its moves and buys there too, counted apart)
                setattr(self, name, getattr(self, name, 0) + 1)
                continue
            if self.full is not None and c >= self.full_from:  # (--full-vocab: its orders in the form the game takes them,
                got = self._full(sel, i, c, oid, kind, int(tgt[i]), int(bx[i]), int(by[i]), st["n_own"], pay)  # or none)
                if got is not None:
                    tally = self.full_sent.setdefault(self.full.names.get(c, str(c)), [0, 0, 0])
                    if got is False:
                        tally[2] += 1  # (not sent: the unit can't now)
                        self.futile_orders = getattr(self, "futile_orders", 0) + 1
                    else:
                        tally[0] += 1
                        self.last_sent.append((oid, kind))
                        out.append(got)
                        self.__dict__.setdefault("full_pending", {})[id(got)] = self.full.names.get(c, str(c))
                    continue
            if fx.SHOP_ITEMS and fx.USESLOT <= oid < fx.USESLOT + 6:  # (--shop-items: as the item takes it, or not sent)
                use = self._use_item(sel, i, oid, kind, int(tgt[i]), int(bx[i]), int(by[i]), st["n_own"])
                if use is None:
                    self.futile_orders = getattr(self, "futile_orders", 0) + 1
                else:
                    self.last_sent.append((oid, kind))
                    out.append(use)
                continue
            if fx.FUTILE_MASK and self._futile(sel, i, oid, kind, int(tgt[i])):  # (--econ-masks bit 64: one the game
                self.futile_orders = getattr(self, "futile_orders", 0) + 1     # refuses; not sent, what it did)
                continue
            if oid in MILITIA_ORDERS or (res is not None and int(sel[i, fx.C_TYPE]) == fx.MILITIA_T):
                # human's militia orders in the forms the game takes (features.MILITIA_*, tested 2026-10-26): back to
                # work a militia's own immediate order, wherever it points (refused on a peasant, ~1,650 of the sampled
                # refusals; on a hall ~450), and a militia's harvest or tree (refused: 57 and 53 a game) its back to
                # work; a peasant's call to arms its own immediate one; the bell's end only with militia (audit 16)
                c2 = self._militia(sel, i, oid, has_militia)
                if c2 is not None:
                    self.last_sent.append((oid, kind))
                    out.append(c2)
                continue
            if kind == fx.POINT and fx.ORDER_MASKS & fx.REPEAT_ORDERS and oid in (ATTACK, fx.MOVE) and current == oid:
                # (--order-masks bit 8: the unit reads that order, given for this place: again, the game starts its swing
                # over; not sent, what it did)
                was = self.__dict__.get("last_point", {}).get(unit)
                if was is not None and was[0] == oid:
                    px, py = fx.bins_world(int(bx[i]), int(by[i]), self.view.sign)
                    if (px - was[1]) ** 2 + (py - was[2]) ** 2 <= fx.REPEAT_NEAR ** 2:
                        self.repeat_orders = getattr(self, "repeat_orders", 0) + 1
                        continue
            self.last_sent.append((oid, kind))
            if kind == fx.IMMEDIATE and oid == MIX:  # (--macros: the building trains its target's army mix)
                unit_code = _macros().mix_choice(getattr(self.view, "mix_target", None) or {}, getattr(self.view, "mix_have", {}),
                                       fx.rawcode(int(sel[i, fx.C_TYPE])), getattr(self.view, "mix_can", lambda u: False))
                if unit_code is not None:  # (as any train order: it had skipped the queue and the budget, ~160-216
                    uid = int.from_bytes(unit_code.encode(), "big")  # refused a target game; audit 10)
                    if produce(unit, uid, self.enc.order_index.get((uid, fx.IMMEDIATE))):
                        out.append(ImmediateOrder(unit, uid))
            elif kind == fx.IMMEDIATE and oid == CREEP:  # (--macros: to the natural's camp, attack-moving; not again to a
                at = getattr(self.view, "creep_at", None)  # unit attack-moving already)
                if at is not None and int(sel[i, fx.C_ORDER]) != ATTACK:
                    out.append(PointOrder(unit, ATTACK, int(at[0]), int(at[1])))
            elif kind == fx.IMMEDIATE and oid == EXPAND:  # (--macros: the natural taken, macros.py; one worker a step)
                where = getattr(self.view, "expand_site", None)
                race = fx.RACES[self.view.races[self.player]]
                if where is not None and not expanded and pay(self.view.enc.expand_via.get(race)):  # (its hall's cost)
                    expanded = True
                    self.view.expanding = (self.t + fx.EXPAND_PENDING_STEPS, unit)
                    mine, _, _, hx, hy = where
                    out.append(TargetOrder(unit, HAUNT, mine) if race == "undead" else Build(unit, EXPAND_HALLS[race], hx, hy))
            elif kind == fx.IMMEDIATE and oid == PICKUP:  # (--macros 2: the nearest item lying near the hero)
                if unit in getattr(self.view, "pickers", ()):
                    out.append(PickUp(unit, int(_macros().PICKUP_NEAR)))
                    self.pickup_orders = getattr(self, "pickup_orders", 0) + 1
                    self.__dict__.setdefault("picking_since", {})[unit] = self.t
            elif kind == fx.IMMEDIATE and oid in self.view.dead_heroes:  # (a dead hero's order at an altar: its revival,
                if unit not in frames and pay(c, revival):  # paid at its revival's price; not at an altar's frame)
                    out.append(TargetOrder(unit, REVIVE, self.view.dead_heroes[oid]))
            elif kind == fx.IMMEDIATE and oid in TIERS and unit in self.view.busy and self.view.making.get(unit, (4,))[0] != 4:
                # (a hall's next tier while it trains workers: its queue cancelled first; the game takes no upgrade
                # behind them, so the order was refused while a hall trained workers back to back: human targets
                # missed their keep and won 4 of 26 in the real game; the target builder did this already)
                if pay(c):  # (the tier's cost: it had bypassed the step's budget; audit 10)
                    out += [ImmediateOrder(unit, CANCEL)] * 6 + [ImmediateOrder(unit, oid)]
            elif kind == fx.IMMEDIATE and oid == CANCEL and (int(sel[i, fx.C_FLAGS]) & fx.CONSTRUCTING or not (
                    self.view.queued.get(unit, 0) > 0 or self.view.making.get(unit, (4,))[0] < 4)):
                # (and nothing queued: a cancel there undoes a tier under way, a fortress aborted in a replay; audit 11)
                # (a frame cancelled: a quarter of its cost lost, and the game removes it outright; the policy cancelled
                # its own frames 2-10 times a game, the cancel learned from the demonstrations' training queues; audit 9)
                self.frame_cancels = getattr(self, "frame_cancels", 0) + 1
            elif (kind == fx.IMMEDIATE and oid == CANCEL and fx.ORDER_MASKS & fx.QUICK_CANCELS
                  and self.t - self.__dict__.get("trained_at", {}).get(unit, -10 ** 9) <= fx.QUICK_CANCEL_STEPS):
                # (--order-masks bit 32: a cancel just after the building's train the game took, the policy's train/
                # cancel loop: not sent, what it did)
                self.quick_cancels = getattr(self, "quick_cancels", 0) + 1
            elif kind == fx.IMMEDIATE and fx.FUTILE_MASK and fx.USESLOT <= oid < fx.USESLOT + 6:
                slot = oid - fx.USESLOT  # (--econ-masks bit 64: the item's use, the form the game takes; its slot's
                # immediate order refused for every item tried, scripts/undead_probe.py. A salve on the hero itself: used
                # without a target it did nothing, features.SELF_TARGET_ITEMS)
                held = int(sel[i, fx.C_ITEM0 + slot]) if sel.shape[1] > fx.C_ITEM0 + 5 else 0
                out.append(UseItem(unit, slot, target=unit) if held in fx.SELF_TARGET_ITEMS else UseItem(unit, slot))
            elif kind == fx.IMMEDIATE:
                if oid >= TYPE_CODE:
                    if produce(unit, oid, c):  # (a hero too: the first one's cost 0, the mask's costs)
                        out.append(ImmediateOrder(unit, oid))
                elif costs is None or not (int(costs[c][0]) > 0 or int(costs[c][1]) > 0) or pay(c):
                    # (an ability that costs money, --full-vocab's destroyer form (fullvocab.MORPH_COSTS: the game takes
                    # the units' difference): paid from the step's budget as a train is, else the step's later paid
                    # orders spent it too and the game refused one of them)
                    out.append(ImmediateOrder(unit, oid))
            elif kind == fx.SKILL:
                out.append(LearnSkill(unit, oid))
            elif kind == fx.POINT:
                x, y = fx.bins_world(int(bx[i]), int(by[i]), self.view.sign)
                if oid < TYPE_CODE:
                    out.append(PointOrder(unit, oid, x, y))
                elif fx.ORDER_MASKS & fx.EDGE_ORDERS and self._home_map() and fx.outside_map(x, y):
                    # (--order-masks bit 16: a building outside the map, refused wherever the harness tries around it:
                    self.edge_orders = getattr(self, "edge_orders", 0) + 1  # not sent, its money left in the step's budget)
                elif oid not in built and not (oid in ONE_OF and self._has_building(oid)) and pay(c):  # (each unit
                    built.add(oid)  # samples its own order: 2-3 workers had built one building in a step, and a second
                    out.append(Build(unit, oid, x, y))  # altar, war mill or graveyard came in 24-52% of short won games;
                    # audit 8)
            elif kind == fx.UNIT and oid in self.view.dead_heroes:  # (a dead tavern hero's hire: its revival at an altar of
                altar = self._altar(sel[:st["n_own"]])            # the player's; tested 2026-10-23: 0.4 of its gold, as
                if altar is not None and pay(c, revival):         # an altar hero's)
                    out.append(TargetOrder(altar, REVIVE, self.view.dead_heroes[oid]))
            elif kind == fx.UNIT and oid >= TYPE_CODE and is_ware(oid):  # bought at a neutral building (neutral.py):
                shop = sel[int(tgt[i])]                    # the one pointed at, if it sells it, else the nearest that
                # (--econ-masks bit 8192: an item only from a shop within BUY_NEAR of the hero, and none that
                # shopitems.buy_masked refuses: not sent, what it did; buys_masked by reason. View.buy_masks masked the
                # classes no hero could buy; this is the hero given the order)
                reach = _shopitems().BUY_NEAR if fx.BUY_MASK and oid in _shopitems().ITEM_CODES else None
                why = (_shopitems().buy_masked(oid, sel[i], getattr(self.view, "invis_seen", False)) if reach is not None
                       else None)
                if fx.SHOP_ITEMS and oid in _shopitems().ITEM_CODES:  # (--shop-items: the side's own race shop, or the
                    # merchant; with a free slot and the money, the step's budget as for any paid order)
                    si = _shopitems()
                    race, now = fx.RACES[self.view.races[self.player]], self.t * self.view.step_seconds
                    shop = None if why else si.pick_shop(sel, oid, i, int(tgt[i]), st["n_own"], race, now, reach)
                    if shop is None and why is None and reach is not None and si.pick_shop(
                            sel, oid, i, int(tgt[i]), st["n_own"], race, now) is not None:
                        why = "far"  # (a shop sells it, farther: the walk)
                    if shop is not None and (si.full(sel[i]) or not pay(c)):
                        shop = None
                    if shop is None:
                        self.futile_orders = getattr(self, "futile_orders", 0) + 1
                else:
                    if not sells(int(shop[fx.C_TYPE]), oid):  # does (a new order's pointer has no reason to pick the
                        shop = nearest_shop(sel, oid, sel[i])  # tavern: no hire in thousands of games)
                    if reach is not None:  # (the merchant's items without --shop-items)
                        if why is None and shop is not None and not self._within(shop, sel[i], reach):
                            near = nearest_shop(sel, oid, sel[i])
                            shop = near if near is not None and self._within(near, sel[i], reach) else None
                            why = None if shop is not None else "far"
                        if why is not None:
                            shop = None
                            self.futile_orders = getattr(self, "futile_orders", 0) + 1
                if why is not None:
                    masked = self.__dict__.setdefault("buys_masked", {})
                    masked[why] = masked.get(why, 0) + 1
                hero = fx.is_hero_code(fx.rawcode(oid))
                hiring = self.__dict__.setdefault("hiring", {})
                if hero and (hiring or oid in built or not pay(c)):  # (one tavern hire at a time: 60% of the games with
                    shop = None  # hires had ordered two or three heroes; audit 10)
                if shop is not None:
                    if hero:  # (paid at the sale, ~33 s later: its money kept meanwhile; 10,475 hire orders had made
                        hiring[unit] = oid  # 308 hires, the money spent during the walk; audit 8)
                        free = self.__dict__.setdefault("free_hires", set())
                        if getattr(self.view, "free_hero", False):
                            free.add(unit)
                        else:
                            free.discard(unit)
                        built.add(oid)
                    out.append(Buy(unit, int(shop[fx.C_ID]), oid))
                    self.__dict__.setdefault("buying_since", {})[unit] = (self.t, float(shop[fx.C_X]), float(shop[fx.C_Y]))
                    self.bought = getattr(self, "bought", 0) + 1
                    if fx.SHOP_ITEMS:  # (which building: the sale's pick-up event, _count_items)
                        self.__dict__.setdefault("buying_at", {})[unit] = (oid, fx.rawcode(int(shop[fx.C_TYPE])))
                    buys = self.__dict__.setdefault("buys", {})  # (the episode row: each ware by its buyers' type)
                    key = f"{fx.rawcode(oid)} by {fx.rawcode(int(sel[i, fx.C_TYPE]))}"
                    buys[key] = buys.get(key, 0) + 1
            elif kind == fx.UNIT and oid >= TYPE_CODE:  # a building made on a unit: undead's haunted gold mine, on a
                mine = self._mine(sel, int(tgt[i]), i, plain=True)  # gold mine (it went down the buy path to the goblin
                if mine is not None and pay(c):                     # merchant before: undead never expanded)
                    out.append(TargetOrder(unit, oid, mine))
            elif kind == fx.UNIT and int(tgt[i]) >= st.get("ghost0", len(sel)):  # an enemy it remembers (inputs 3):
                if oid in (ATTACK, fx.SMART):  # where it saw it (attack: attack-move); nothing else reaches it
                    g = sel[int(tgt[i])]
                    out.append(PointOrder(unit, oid, int(g[fx.C_X]), int(g[fx.C_Y])))
            elif kind == fx.UNIT:
                target = sel[int(tgt[i])]
                if oid == fx.HARVEST:  # (a mine the player's workers can mine: the one pointed at, else the nearest;
                    mine = gold_mine if res == "gold" else self._mine(sel, int(tgt[i]), i)  # 77% of the clone's harvest
                    # orders pointed elsewhere; the mine found above, once)
                    if mine is None:
                        continue
                    out.append(TargetOrder(unit, oid, mine))
                elif oid in (REPAIR, RESTORE, RENEW) and (not self._repairable(target) or int(sel[i, fx.C_ORDER]) == oid
                                                          or (oid == REPAIR and repair_ids is not None
                                                              and int(target[fx.C_ID]) not in repair_ids)):  # (nothing
                    # to repair there, or repairing already: the game refuses both,
                    self.noop_repairs = getattr(self, "noop_repairs", 0) + 1  # ~1,000-1,500 a game as human and orc,
                    continue  # 11-35% of the policy's orders since fgself-100; not sent: what it did, as before)
                else:
                    out.append(TargetOrder(unit, oid, int(target[fx.C_ID])))
            elif kind == fx.TREE and self.trees:
                x, y = fx.bins_world(int(bx[i]), int(by[i]), self.view.sign)
                # (--econ-masks bit 256: a harvester's right-click on a tree as the harvest order, features.TREE_HARVEST)
                out.append(TargetDestructable(unit, fx.tree_order(oid, int(sel[i, fx.C_TYPE])), self._nearest_tree(x, y)))
            if len(out) > len(self.sent_resources):  # (aligned with out: accepted() pairs them; a tier's queue cancels
                self.sent_resources += [None] * (len(out) - len(self.sent_resources) - 1) + [res]  # before it: none;
                # one entry for its seven commands had paired the step's later orders with others' resources; audit 4)
        if gold is not None:  # (--econ-masks bit 512: the engine's workers past their mine's count, to the trees)
            guard = self._gold_guard(gold, out, gold_added)
            if guard:
                self.sent_resources += [None] * (len(out) - len(self.sent_resources))
                out += guard
                self.sent_resources += ["lumber"] * len(guard)
        if rule_out:  # (the late second mine's orders: after the policy's, so a unit it takes is taken; before a town
            self.sent_resources += [None] * (len(out) - len(self.sent_resources))  # portal escape, which then wins)
            for c, res in rule_out:
                out.append(c)
                self.sent_resources.append(res)  # (a worker it moves: the view's gold worker of the new mine, accepted())
        if fx.MACROS and fx.RACES[self.view.races[self.player]] == "nightelf" and getattr(self, "rows", None) is not None:
            out += self._entangle(self.rows)  # (--macros: the expansion's mine; the policy has no entangle order)
        if fx.MACROS >= 3 and getattr(self, "rows", None) is not None:
            out += self._auto_skills(self.rows, out)  # (--macros 3: a skill point the policy left unspent)
        if fx.BURROW_MASK and fx.RACES[self.view.races[self.player]] == "orc" and getattr(self, "rows", None) is not None:
            out += self._stand_down(self.rows)  # (--econ-masks 128: peons back to work once the burrow is safe)
        if escape:  # (--econ-masks bit 1024: in place of the policy's orders to those heroes, above)
            self.last_sent += [(fx.USESLOT + c.slot, fx.POINT) for c in escape.values()]
            out += escape.values()
        self.sent_resources += [None] * (len(out) - len(self.sent_resources))
        self.issued += len(out)
        return out

    def _full(self, sel: np.ndarray, i: int, c: int, oid: int, kind: int, k: int, bx: int, by: int, n_own: int, pay):
        """--full-vocab: unit row i's order of class `c` (one fullvocab.extend added; pointer row `k`, point bins bx, by) ->
        the command the game takes (an item dropped, given, sold or picked up; the laboratory's reveal; an item of a race
        shop's that shopitems leaves out bought; an order with a partner aimed at the right one), False: not sent (the unit
        can't now: its mana, its cooldown, no partner, no item there), None: the usual path's (a unit ability once its
        mana and cooldown allow, a train, a build, a generic order)."""
        from . import fullvocab as fv
        ch = self.full
        unit, row = int(sel[i, fx.C_ID]), sel[i]
        own = sel[:n_own]
        alive = own[(own[:, fx.C_FLAGS] & (fx.DEAD | fx.CONSTRUCTING)) == 0]
        if not ch.unit_ok(c, row, self.t, self.cooling, self.autocast):
            return False
        if c in ch.night and not ch.is_night(self.t, self.view.step_seconds):
            return False
        if c in ch.timed:
            cool = ch.timed[c].get(int(row[fx.C_TYPE]), (0.0, 0.0))[1]
            if cool > 0:
                self.timed_sent[unit] = (c, int(math.ceil(cool / max(self.view.step_seconds, 1e-3))))

        def nearest(rows: np.ndarray):
            if not len(rows):
                return None
            d = (rows[:, fx.C_X] - row[fx.C_X]) ** 2 + (rows[:, fx.C_Y] - row[fx.C_Y]) ** 2
            return rows[int(d.argmin())]

        def pointed_or_nearest(ok: np.ndarray, rows: np.ndarray):
            if 0 <= k < len(sel) and (rows[:, fx.C_ID] == sel[k, fx.C_ID]).any() and ok[rows[:, fx.C_ID] == sel[k, fx.C_ID]].any():
                return sel[k]
            return nearest(rows[ok])
        if c in ch.item:
            verb, slot = ch.item[c]
            if len(row) <= fx.C_ITEM0 + slot or not row[fx.C_ITEM0 + slot]:
                return False
            if verb == "sell" and fx.BUY_MASK and fx.HERO_ESCAPE and int(row[fx.C_ITEM0 + slot]) == PORTAL_ITEM:
                # (--econ-masks bit 8192 with 1024: no town portal sold, the escape reads it; 15 of 124 sell or give
                # orders in 200 traces sold one. fullvocab.Checks.mask masked the slot's sale while no hero held another)
                self.sells_masked = getattr(self, "sells_masked", 0) + 1
                return False
            if verb == "drop":
                x, y = fx.bins_world(bx, by, self.view.sign)
                return DropItem(unit, slot, x, y)
            if verb == "give":  # (to another hero of the player's with a free slot: the pointed one, else the nearest)
                heroes = alive[(alive[:, fx.C_FLAGS] & fx.HERO > 0) & (alive[:, fx.C_ID] != unit)]
                ok = (heroes[:, fx.C_ITEM0:fx.C_ITEM0 + 6] == 0).any(1) if len(heroes) and heroes.shape[1] > fx.C_ITEM0 + 5 \
                    else np.zeros(len(heroes), bool)
                t = pointed_or_nearest(ok, heroes)
                return False if t is None else DropItem(unit, slot, target=int(t[fx.C_ID]))
            shops = sel[np.isin(sel[:, fx.C_TYPE], fv.PAWN_SHOPS)
                        | (np.isin(sel[:, fx.C_TYPE], fv.RACE_SHOP_CODES) & (sel[:, fx.C_OWNER] == self.player)
                           & (sel[:, fx.C_FLAGS] & fx.CONSTRUCTING == 0))]
            t = pointed_or_nearest(np.ones(len(shops), bool), shops)
            return False if t is None else DropItem(unit, slot, target=int(t[fx.C_ID]))
        if c == ch.pickup:
            x, y = fx.bins_world(bx, by, self.view.sign)
            return PickUpAt(unit, x, y, fv.PICKUP_RADIUS)
        if c == ch.reveal:  # (the goblin laboratory nearest: its reveal at the point; its units: the usual Buy, neutral.seller)
            rows = getattr(self, "rows", sel)
            lab = nearest(rows[(rows[:, fx.C_TYPE] == fv.LAB) & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)])
            if lab is None or not pay(c):
                return False
            x, y = fx.bins_world(bx, by, self.view.sign)
            return NeutralPointOrder(unit, int(lab[fx.C_ID]), oid, x, y)
        if oid >= TYPE_CODE and kind == fx.UNIT and fx.rawcode(oid) in ch.extra_items:  # (its race's own shop, finished)
            shops = alive[np.isin(alive[:, fx.C_TYPE], fv.RACE_SHOP_CODES)]
            t = nearest(shops)
            if t is not None and fx.BUY_MASK:  # (--econ-masks bit 8192: as commands' buy path, the shop within reach)
                why = _shopitems().buy_masked(oid, row, getattr(self.view, "invis_seen", False),
                                                self._within(t, row, _shopitems().BUY_NEAR))
                if why is not None:
                    masked = self.__dict__.setdefault("buys_masked", {})
                    masked[why] = masked.get(why, 0) + 1
                    return False
            if t is None or (len(row) > fx.C_ITEM0 + 5 and (row[fx.C_ITEM0:fx.C_ITEM0 + 6] != 0).all()) or not pay(c):
                return False
            return Buy(unit, int(t[fx.C_ID]), oid)
        partner = ch.partner.get(c)
        if partner is not None:
            p = partner.get(int(row[fx.C_TYPE]))
            if p is None:
                return False
            ok = None
            if p == fv.GOLD_MINE:  # (a tree's entangle: a gold mine the macro's _entangle would take, the pointed one,
                # else the nearest: within ENTANGLE_NEAR of the tree, none entangled within 300 of it, not hidden. Any
                # mine had been taken: in fgself-284's night elf games 4,380 entangles were sent and 102 taken (7.2
                # refused a game); 23% of the 2,627 sampled refusals at the hidden gold mine under an entangled or
                # haunted one (flags 18), the main tree's nearest, the rest at other mines anywhere on the map. A tree
                # that takes one far off uproots and walks to it (ENTANGLE: tested at 840), leaving its base; bug
                # finder 16)
                rows = getattr(self, "rows", sel)
                fl = rows[:, fx.C_FLAGS]
                cand = rows[(rows[:, fx.C_TYPE] == p) & (fl & (fx.DEAD | HIDDEN) == 0)]
                held = rows[(rows[:, fx.C_TYPE] == EGOL) & (fl & fx.DEAD == 0)]
                ok = np.hypot(cand[:, fx.C_X] - row[fx.C_X], cand[:, fx.C_Y] - row[fx.C_Y]) <= ENTANGLE_NEAR
                for h in held:
                    ok &= np.hypot(cand[:, fx.C_X] - h[fx.C_X], cand[:, fx.C_Y] - h[fx.C_Y]) >= 300.0
            else:
                cand = alive[alive[:, fx.C_TYPE] == p]
            t = pointed_or_nearest(np.ones(len(cand), bool) if ok is None else ok, cand)
            return False if t is None else TargetOrder(unit, oid, int(t[fx.C_ID]))
        if c == ch.ground:  # (attack ground: refused beyond the unit's range, scripts/vocab_probe.py)
            x, y = fx.bins_world(bx, by, self.view.sign)
            reach = ch.range.get(int(row[fx.C_TYPE]), 0.0)
            if reach and math.hypot(x - row[fx.C_X], y - row[fx.C_Y]) > reach:
                return False
        if oid == fv.order_ids().get("unsummon"):  # (a building of the player's, the one pointed at only)
            if not (0 <= k < n_own and int(sel[k, fx.C_FLAGS]) & fx.STRUCTURE):
                return False
        return None

    def _militia(self, sel: np.ndarray, i: int, oid: int, has_militia: bool):
        """A militia order (or a militia's harvest) of unit row i as the game takes it (features.MILITIA_*), or None: not
        sent (one the game refuses)."""
        unit, utype, cur = int(sel[i, fx.C_ID]), int(sel[i, fx.C_TYPE]), int(sel[i, fx.C_ORDER])
        if utype == fx.MILITIA_T and oid not in (fx.MILITIA_CONVERT, fx.MILITIA_CALL, fx.TOWNBELL_ON, fx.TOWNBELL_OFF):
            if cur in (fx.MILITIA_OFF, fx.MILITIA_UNCONVERT):  # (on its way back already)
                return None
            self.militia_back = getattr(self, "militia_back", 0) + 1
            return ImmediateOrder(unit, fx.MILITIA_OFF)
        if utype == fx.PEASANT_T and oid in (fx.MILITIA_CONVERT, fx.MILITIA_CALL):
            return None if cur in (fx.MILITIA_CONVERT, fx.MILITIA_CALL) else ImmediateOrder(unit, fx.MILITIA_CALL)
        if oid == fx.TOWNBELL_ON or (oid == fx.TOWNBELL_OFF and has_militia):
            return ImmediateOrder(unit, oid)
        self.militia_skipped = getattr(self, "militia_skipped", 0) + 1  # (a peasant's back to work, a militia's call to
        return None                                                     # arms, the bell's end with no militia)

    def _nearest_tree(self, x: float, y: float) -> int:
        """min(self.trees, key=its squared distance to (x, y)), the same tree: the distances in numpy first (the dict of
        ~2,000 trees walked in Python had taken 1.4 ms an order), then the few nearest by the Python key itself (numpy's
        square and Python's ** 2 differ in the last bit now and then: a near tie)."""
        # (trees are only taken away: the table of all, made once, with the fallen ones marked (observe's list of
        # them): the same distances, the fallen ones +inf, the candidates in the same order as a table of the ones left)
        fallen = self.__dict__.get("_fallen")
        if getattr(self, "_tree_of", None) is self.trees and fallen:
            pos = self._tree_pos
            for k in fallen:
                j = pos.get(k)
                if j is not None and self._tree_alive[j]:
                    self._tree_alive[j] = False
                    self._tree_left -= 1
            fallen.clear()
        if getattr(self, "_tree_of", None) is not self.trees or self._tree_left != len(self.trees):
            ids = list(self.trees)
            self._tree_xy = np.array([self.trees[k] for k in ids], float).reshape(-1, 2)
            self._tree_ids, self._tree_of, self._tree_left = ids, self.trees, len(ids)
            self._tree_pos = {k: j for j, k in enumerate(ids)}
            self._tree_alive = np.ones(len(ids), bool)
            if fallen:
                fallen.clear()
        d = (self._tree_xy[:, 0] - x) ** 2 + (self._tree_xy[:, 1] - y) ** 2
        if self._tree_left != len(self._tree_ids):
            d = np.where(self._tree_alive, d, np.inf)
        near = np.flatnonzero(d <= d.min() * (1 + 1e-9) + 1e-6).tolist()
        return min((self._tree_ids[j] for j in near), key=lambda k: (self.trees[k][0] - x) ** 2 + (self.trees[k][1] - y) ** 2)

    def _auto_skills(self, rows: np.ndarray, given: list) -> list[Command]:
        """--macros 3: a hero of the player's with a skill point it has not spent for SKILL_WAIT_STEPS learns the
        ability the built-in AI's order for it names (herodata.next_skill). The policy spent its points on 2.8% of
        the steps it had one: 51 of 128 heroes ended their games with points unspent, and 4 of 42 that reached level
        6 learned their ultimate (the AI's 68 of 68; audit 3)."""
        next_skill = _herodata().next_skill
        if rows.shape[1] < fx.ROW_COLS:
            return []
        learning = {c.hero for c in given if isinstance(c, LearnSkill)}
        wait = self.__dict__.setdefault("skill_since", {})
        if _featnative().lib() is not None:  # (its living heroes with a point, in their rows' order: featnative.side's,
            pk = _featnative().side(rows, self.player)  # made by View.step for these rows)
            at = 9 + pk[0] + pk[1] + 3 * pk[2] + pk[3] + pk[4] + pk[6]
            heroes = rows[pk[at:at + pk[7]]] if pk[7] else rows[:0]
        else:
            heroes = rows[rows[:, fx.C_SKILLPTS] > 0]  # (the few with a point first: the other masks over those)
            heroes = heroes[(heroes[:, fx.C_OWNER] == self.player) & (heroes[:, fx.C_FLAGS] & fx.HERO != 0)
                            & (heroes[:, fx.C_FLAGS] & fx.DEAD == 0)]
        out: list[Command] = []
        for r in heroes:
            hid = int(r[fx.C_ID])
            since = wait.setdefault(hid, self.t)
            if hid in learning:
                wait[hid] = self.t
                continue
            if self.t - since < SKILL_WAIT_STEPS:
                continue
            code = next_skill(fx.rawcode(int(r[fx.C_TYPE])), [int(r[fx.C_ABIL0 + 2 * k]) for k in range(4)],
                              int(r[fx.C_HLEVEL]))
            if code is not None:
                out.append(LearnSkill(hid, int.from_bytes(code.encode(), "big")))
                wait[hid] = self.t
                self.auto_skills = getattr(self, "auto_skills", 0) + 1
        for hid in [h for h in wait if h not in set(heroes[:, fx.C_ID].tolist())]:
            del wait[hid]  # (spent, or dead)
        return out

    def _entangle(self, rows: np.ndarray) -> list[Command]:
        """Night elves: a finished tree of life of the player's within ENTANGLE_NEAR of a gold mine no one has
        entangled entangles it (the expand order builds a tree of life at the natural; its mine is mined once
        entangled, and the policy has no order for that)."""
        if _featnative().lib() is not None:  # (in C: the same trees, mines and distances)
            out: list[Command] = []
            sent = self.__dict__.setdefault("entangle_sent", {})
            for tid, mid in _featnative().entangle(rows, self.player, TREE_CODES, NGOL, EGOL, ENTANGLE_NEAR, 300.0):
                if self.t - sent.get(tid, -ENTANGLE_EVERY) >= ENTANGLE_EVERY:
                    sent[tid] = self.t
                    out.append(TargetOrder(tid, ENTANGLE, mid))
            return out
        fl = rows[:, fx.C_FLAGS]
        trees = rows[(rows[:, fx.C_OWNER] == self.player) & fx.isin(rows[:, fx.C_TYPE], TREE_CODES)
                     & (fl & (fx.CONSTRUCTING | fx.DEAD) == 0)]
        mines = rows[(rows[:, fx.C_TYPE] == NGOL) & (fl & fx.DEAD == 0)]
        if not len(trees) or not len(mines):
            return []
        held = rows[(rows[:, fx.C_TYPE] == EGOL) & (fl & fx.DEAD == 0)]
        sent = self.__dict__.setdefault("entangle_sent", {})
        out: list[Command] = []
        for tree in trees:
            d = np.hypot(mines[:, fx.C_X] - tree[fx.C_X], mines[:, fx.C_Y] - tree[fx.C_Y])
            m = mines[int(np.argmin(d))]
            if d.min() > ENTANGLE_NEAR or (np.hypot(held[:, fx.C_X] - m[fx.C_X], held[:, fx.C_Y] - m[fx.C_Y]) < 300).any():
                continue
            tid = int(tree[fx.C_ID])
            if self.t - sent.get(tid, -ENTANGLE_EVERY) >= ENTANGLE_EVERY:
                sent[tid] = self.t
                out.append(TargetOrder(tid, ENTANGLE, int(m[fx.C_ID])))
        return out

    @staticmethod
    def _altar(own: np.ndarray) -> int | None:
        """A finished altar of the player's (`own`: its units' rows), its id, or None."""
        done = own[fx.isin(own[:, fx.C_TYPE], ALTAR_CODES) & (own[:, fx.C_FLAGS] & (fx.CONSTRUCTING | fx.DEAD) == 0)]
        return int(done[0, fx.C_ID]) if len(done) else None

    def _mine(self, sel: np.ndarray, k: int, i: int, plain: bool = False) -> int | None:
        """The gold mine an order pointing at row `k` goes to: that one if the player's workers can mine it, else the
        nearest such to the mine pointed at (or to unit row `i`); its id, None with none in view. Mined: a plain gold
        mine by humans and orcs, the player's own haunted one by undead, its entangled one by night elves (a harvest
        on any other was refused: 195 a game as undead, 434 as night elf; fgself-138). `plain`: a plain gold mine,
        a haunted gold mine's site."""
        race = fx.RACES[self.view.races[self.player]] if self.view is not None else "human"
        want = fx.GOLD_MINES[0] if plain else MINED_BY.get(race, fx.GOLD_MINES[0])
        mined = not plain and race in MINED_BY  # (its own, finished, with room: a haunted or entangled mine takes 5
        # workers, the 6th's and an unfinished one's harvest refused: 550-741 a game with an expansion and 15+ workers;
        # audit 6. The step's candidates once, then Python's numbers: the same mines, the same integer distances)
        cands = self._mine_cands(sel, want, mined)
        if mined:
            uid = int(sel[i, fx.C_ID])
            full = self.view.__dict__.get("full_mines") if fx.FUTILE_MASK and self.view is not None else None
            cands = [c for c in cands if len(c[4]) - c[4].count(uid) < MINE_WORKERS
                     and not (full and 0 <= self.t - full.get(c[1], -fx.MINE_FULL_STEPS) < fx.MINE_FULL_STEPS)]
        n = len(sel)
        if 0 <= k < n:
            for c in cands:
                if c[0] == k:
                    return c[1]
        if not cands:
            return None
        r = k if 0 <= k < n and int(sel[k, fx.C_TYPE]) in fx.GOLD_MINES else i
        rx, ry = int(sel[r, fx.C_X]), int(sel[r, fx.C_Y])
        best = None
        for c in cands:  # (the first of the nearest, as argmin)
            d = (c[2] - rx) ** 2 + (c[3] - ry) ** 2
            if best is None or d < best[0]:
                best = (d, c[1])
        return best[1]

    def _mine_cands(self, sel: np.ndarray, want: int, mined: bool) -> list:
        """_mine's candidates of this step's rows: [(row, id, x, y, its miners' ids or None)] of the rows of type
        `want` (`mined`: the player's own, finished), in their order; once per rows and kind."""
        memo = self.__dict__.get("_cands")
        if memo is None or memo[0] is not sel:
            memo = self._cands = (sel, {})
        got = memo[1].get((want, mined))
        if got is None:
            ok = sel[:, fx.C_TYPE] == want
            if mined:
                ok &= (sel[:, fx.C_OWNER] == self.player) & (sel[:, fx.C_FLAGS] & fx.CONSTRUCTING == 0)
            js = np.flatnonzero(ok).tolist()
            vals = sel[js][:, [fx.C_ID, fx.C_X, fx.C_Y]].tolist() if js else []
            got = memo[1][(want, mined)] = [(j, v[0], v[1], v[2], self._miner_ids(sel, j) if mined else None)
                                            for j, v in zip(js, vals)]
        return got

    def _stand_down(self, rows: np.ndarray) -> list:
        """--econ-masks bit 128: each finished burrow of the player's holding peons (the burrow nearest a loaded peon)
        that no enemy unit it sees has come within fx.MILITIA_NEAR of for fx.BURROW_SAFE_STEPS steps stands down (its
        peons back to work; View.chores keeps the safe ones, burrows_safe)."""
        safe = getattr(self.view, "burrows_safe", set())
        since = self.__dict__.setdefault("burrow_safe_since", {})
        for b in list(since):
            if b not in safe:
                del since[b]
        for b in safe:
            since.setdefault(b, self.t)
        own = fx.own_list(rows, self.player)  # (Python's numbers: numpy's masks on a step's rows had been ~70k a step)
        loaded = [u for u in own if u[fx.O_TYPE] == fx.PEON_T and u[fx.O_FL] & fx.LOADED_FLAG]
        burrows = [u for u in own if u[fx.O_ID] in safe] if loaded else []
        if not loaded or not burrows:
            return []
        bxy = [(float(u[fx.O_X]), float(u[fx.O_Y]), u[fx.O_ID]) for u in burrows]
        full = set()
        for u in loaded:  # (the burrow nearest each loaded peon, the first of the nearest: numpy's argmin of the same
            x, y, best, bd = u[fx.O_X], u[fx.O_Y], None, 0.0  # doubles' squares)
            for bx, by, b in bxy:
                d = (bx - x) * (bx - x) + (by - y) * (by - y)
                if best is None or d < bd:
                    best, bd = b, d
            full.add(best)
        last = self.__dict__.setdefault("stood_down", {})
        out = []
        for b in sorted(full):
            if self.t - since.get(b, self.t) >= fx.BURROW_SAFE_STEPS and self.t - last.get(b, -10 ** 9) >= fx.BURROW_SAFE_STEPS:
                last[b] = self.t
                out.append(ImmediateOrder(b, fx.STANDDOWN))
        self.stood_down_n = getattr(self, "stood_down_n", 0) + len(out)
        return out

    def _escapes(self) -> dict[int, Command]:
        """--econ-masks bit 1024: this step's town portal escapes (herorules.escapes: a hurt hero in a lost fight away
        from home) -> hero id -> its portal's use at its hall. The cast committed as a portal the policy reads
        (committed: the policy's orders wait shopitems.PORTAL_STEPS); counted in tp_escapes, and in tp_escapes_home once
        the hero stands within herorules.ESCAPE_HOME of that hall (_landed: the game answers False for a point's use
        whatever it does, so this is what says the portal worked)."""
        rows = getattr(self, "rows", None)
        if rows is None or self.view is None:
            return {}
        hr = _lazy("herorules")
        landing = self.__dict__.setdefault("escape_landing", {})
        if landing:
            self._landed(rows, landing, hr)
        escaped = self.__dict__.setdefault("escaped_at", {})
        casting = self.__dict__.setdefault("casting_until", {})
        got = hr.escapes(rows, self.player, self.t, self.view.step_seconds, self.__dict__.get("_hero_rows") or {},
                         escaped, casting)
        out: dict[int, Command] = {}
        for hid, slot, x, y in got:
            out[hid] = UseItem(hid, slot, x=x, y=y)
            self._end_buy(hid)  # (a buy walk under way ends: the policy's orders after the cast, not 60 s on)
            casting[hid] = self.t + _shopitems().PORTAL_STEPS
            escaped[hid] = self.t
            landing[hid] = (self.t, x, y)
            self.tp_escapes = getattr(self, "tp_escapes", 0) + 1
        return out

    def _landed(self, rows: np.ndarray, landing: dict, hr) -> None:
        """--econ-masks bit 1024: each escape under way (hero -> its step, the hall's x, y) landed (the hero living within
        ESCAPE_HOME of the hall: tp_escapes_home) or given up PORTAL_STEPS + LAND_SLACK steps on."""
        for hid, (t0, x, y) in list(landing.items()):
            r = rows[rows[:, fx.C_ID] == hid]
            if len(r) and not int(r[0, fx.C_FLAGS]) & fx.DEAD and (
                    (float(r[0, fx.C_X]) - x) ** 2 + (float(r[0, fx.C_Y]) - y) ** 2 <= hr.ESCAPE_HOME ** 2):
                self.tp_escapes_home = getattr(self, "tp_escapes_home", 0) + 1
                del landing[hid]
            elif self.t - t0 > _shopitems().PORTAL_STEPS + hr.LAND_SLACK:
                del landing[hid]

    def _into_camp(self, sel: np.ndarray, i: int, oid: int, kind: int, k: int, bx: int, by: int, st: dict, camps) -> str:
        """--econ-masks bit 2048: whether hero row i's attack (an attack-move or a patrol on a point; an attack on a
        unit, or a right-click on another player's or a creep's; at a remembered enemy: an attack-move to where it was
        seen) goes into a creep camp too strong for its group (herorules.camp_blocked) -> "attack", or "" (not blocked,
        or not an attack). A patrol fights what it meets as an attack-move does: the test had let it through, 40 of the
        heroes' 1,746 patrols in 65 recorded games of fgself-276, burst-276 and burst-probe went to within 600 of a
        camp's centre (6 in a game's first 10 minutes; 361 attack-moves the test let through went there). Without bit
        16384 a right-click on a point is a move, on one's own or a neutral unit no attack: not looked at. With bit
        16384 (features.CAMP_MOVES) the same test on its moves -> "move": a move or a right-click on a point, a move on
        a unit, a right-click on one's own or a neutral unit or at a remembered enemy (sent as a right-click where it
        was seen), each at its point or its target's place; and on its buy of a ware -> "buy", at the shop it would walk
        to (the one the buy path below picks: shopitems.pick_shop with --shop-items, else the one pointed at if it sells
        it, else the nearest that does): the goblin merchant stands ~190 from its guard's centre."""
        rows = getattr(self, "rows", None)
        if rows is None:
            return ""
        what = "attack"
        if kind == fx.POINT:
            if oid not in (ATTACK, PATROL):
                if not (fx.CAMP_MOVES and oid in (fx.MOVE, fx.SMART)):
                    return ""
                what = "move"
            x, y = fx.bins_world(bx, by, self.view.sign)
        elif kind == fx.UNIT and 0 <= k < len(sel):
            target = sel[k]
            ghost = k >= st.get("ghost0", len(sel))
            if oid >= TYPE_CODE:  # (a ware: bought at a shop the hero walks to)
                if not fx.CAMP_MOVES or ghost or not is_ware(oid):
                    return ""
                if fx.SHOP_ITEMS and oid in _shopitems().ITEM_CODES:
                    target = _shopitems().pick_shop(sel, oid, i, k, st["n_own"], fx.RACES[self.view.races[self.player]],
                                                    self.t * self.view.step_seconds)
                elif not sells(int(target[fx.C_TYPE]), oid):
                    target = nearest_shop(sel, oid, sel[i])
                if target is None:
                    return ""
                what = "buy"
            elif oid == fx.SMART and (ghost or int(target[fx.C_OWNER]) not in (1 - self.player, CREEP_OWNER)):
                if not fx.CAMP_MOVES:
                    return ""
                what = "move"
            elif oid == fx.MOVE and fx.CAMP_MOVES and not ghost:  # (a move on a remembered enemy is not sent: below)
                what = "move"
            elif oid not in (ATTACK, fx.SMART):
                return ""
            x, y = float(target[fx.C_X]), float(target[fx.C_Y])
        else:
            return ""
        if not camps.near(x, y):  # (no camp known near the point: the step's other looks need not be made)
            return ""
        camps.update(rows, self.player, self.t, force=True)  # (what it sees now: once a step at most)
        return what if _lazy("herorules").camp_blocked(camps, rows, self.player, sel[i], x, y) else ""

    def hero_rule_counts(self) -> dict:
        """--econ-masks bits 1024, 2048 and 8192: the episode row's counts. tp_escapes: town portal escapes sent,
        tp_escapes_home: those after which the hero stood by its hall; hero_camp_masked: heroes' attacks into a creep camp
        too strong for them not sent; buys_masked ({reason: n}), sells_masked, buy_classes_masked: bit 8192's; with
        bit 16384 hero_camp_masked_moves and hero_camp_masked_buys: their moves (right-clicks) there and their buys at a
        shop such a camp guards."""
        out = {}
        if fx.HERO_ESCAPE:
            out["tp_escapes"] = getattr(self, "tp_escapes", 0)
            out["tp_escapes_home"] = getattr(self, "tp_escapes_home", 0)
        if fx.CAMP_MASK:
            out["hero_camp_masked"] = getattr(self, "hero_camp_masked", 0)
        if fx.BUY_MASK:  # (bit 8192: the buy orders not sent by reason, shopitems.BUY_REASONS; the town portal sales not
            out["buys_masked"] = dict(getattr(self, "buys_masked", {}))  # sent; the item classes the network's mask
            out["sells_masked"] = getattr(self, "sells_masked", 0)        # took out, summed over the steps)
            out["buy_classes_masked"] = getattr(self.view, "buy_classes_masked", 0) if self.view is not None else 0
        if fx.CAMP_MOVES:
            out["hero_camp_masked_moves"] = getattr(self, "hero_camp_masked_moves", 0)
            out["hero_camp_masked_buys"] = getattr(self, "hero_camp_masked_buys", 0)
        return out

    def _to_trees(self, unit: int, current: int, gold, mine: int, xy: tuple) -> Command | None:
        """--econ-masks bit 512: a worker kept off a full gold mine harvests the tree nearest that mine's hall (nearest
        `xy`, the worker, with no hall by it; the harvest order, as bit 256 sends a right-click on a tree) -> the
        command, or None: on lumber already (the view has it chopping, in a harvest cycle), a gold worker of another
        mine that has room for it (a transfer kept off: it mines on where it is), or no tree known."""
        if self.view.assign.get(unit) == "lumber" and (current in fx.HARVESTING or current == fx.SMART):
            return None
        own = gold.of.get(unit)  # (bug finder 14: a transfer between two worked mines into a full one had sent a gold
        if own is not None and own != mine and not gold.full(own, unit):  # worker off its own mine to the full one's
            return None  # trees; 271's two-base games masked 56-61 gold orders a game against 10-16 with one base)
        if not self.trees:
            return None
        hx, hy = gold.hall.get(mine) or xy
        self.gold_full_lumber = getattr(self, "gold_full_lumber", 0) + 1
        return TargetDestructable(unit, fx.HARVEST, self._nearest_tree(hx, hy))

    def _gold_guard(self, gold, given: list, added: dict) -> list[Command]:
        """--econ-masks bit 512: the engine's workers (View.auto_gold: no assignment, a harvest or right-click begun with
        no order of the agent's, within fx.AUTO_GOLD_STEPS, not in the mine) past their mine's count (its gold workers
        not given an order this step, and this step's gold orders sent there, `added`) to the trees, the newest first
        (then the farthest from the mine): the computer slot sends a newly trained worker, and an idle one, to the mine
        by itself, past the agent's mask."""
        auto = self.view.__dict__.get("auto_gold")
        if not auto:
            return []
        sent = {getattr(c, "unit", None) for c in given}
        out: list[Command] = []
        for m, ws in gold.on.items():
            stay = [w for w in ws if w not in sent]
            n_far = sum(1 for w in gold.far[m] if w not in sent)
            surplus = len(stay) + added.get(m, 0) - (fx.GOLD_SATURATED if n_far else fx.GOLD_FULL)
            if surplus <= 0:
                continue
            mx, my = gold.mines[m]
            new = sorted((w for w in stay if w in auto and self.t - auto[w] <= fx.AUTO_GOLD_STEPS and w not in gold.hidden),
                         key=lambda w: (-auto[w], -((gold.pos[w][0] - mx) ** 2 + (gold.pos[w][1] - my) ** 2), w))
            for w in new[:surplus]:
                cmd = self._to_trees(w, fx.HARVEST, gold, m, gold.pos[w])
                if cmd is not None:
                    out.append(cmd)
                    self.gold_full_engine = getattr(self, "gold_full_engine", 0) + 1
        return out

    def _watch_heroes(self, rows: np.ndarray, events, now: float) -> None:
        """Each living hero of the player's: its rows of the last HERO_TRACK_S seconds; one alive at the step before and
        dead now (its row dead, as a dead hero stays in the rows until revived, or its death event) has died: its record
        in hero_deaths (the episode row's; no behaviour changes): _hero_death."""
        own = fx.own_alive(rows, self.player)
        heroes = own[own[:, fx.C_FLAGS] & fx.HERO > 0].tolist() if len(own) else []
        hist = self.__dict__.setdefault("_hero_rows", {})
        alive = {r[fx.C_ID]: r for r in heroes}
        gone = [h for h in hist if h not in alive]
        if gone:
            killers = {int(e.a): int(e.b) for e in events if int(e.kind) == int(EventKind.DEATH)}
            dead = set(rows[(rows[:, fx.C_FLAGS] & fx.DEAD > 0) & fx.isin(rows[:, fx.C_ID], fx.codes(gone)), fx.C_ID].tolist())
            deaths = self.__dict__.setdefault("hero_deaths", [])
            for h in gone:
                past = hist.pop(h)
                if (h in dead or h in killers) and len(deaths) < HERO_DEATHS_MAX:
                    deaths.append(self._hero_death(rows, past, killers.get(h), now))
        keep = max(1, int(round(HERO_TRACK_S / max(self.view.step_seconds if self.view is not None else 0.5, 1e-3)))) + 1
        for h, r in alive.items():
            past = hist.get(h)
            if past is None:
                past = hist[h] = deque(maxlen=keep)
            past.append(r)

    def _hero_death(self, rows: np.ndarray, past, killer: int | None, now: float) -> dict:
        """A hero's death record (game second `now`, the step its death was seen): its type and level; its hit points'
        share every HERO_HP_EVERY seconds over the last HERO_TRACK_S (oldest first; the last its last row alive); the
        player's and the enemy's army units within HERO_NEAR of where it last stood ([count, material]: the units'
        cost, gold + lumber; heroes count, workers, buildings and illusions not; the true state, seen or not), creeps
        there likewise; the nearest hall of the player's (its distance; near_hall: within HERO_HALL_NEAR); the player's
        army's centre (its units but heroes, anywhere): its distance and size; whether it held a town portal or a
        healing item (tp, heal: unused, as it died with them); the killer's type."""
        last = past[-1]
        x, y, hid, p = last[fx.C_X], last[fx.C_Y], last[fx.C_ID], self.player
        step_s = self.view.step_seconds if self.view is not None else 0.5
        every = max(1, int(round(HERO_HP_EVERY / max(step_s, 1e-3))))
        seq = list(past)
        hp = [round(r[fx.C_HP] / max(r[fx.C_MAXHP], 1), 2) for r in seq[::-1][::every][::-1]]
        live = rows[rows[:, fx.C_FLAGS] & (fx.DEAD | fx.STRUCTURE | ILLUSION) == 0]
        near = (live[:, fx.C_X] - x) ** 2 + (live[:, fx.C_Y] - y) ** 2 <= HERO_NEAR ** 2
        army = (live[:, fx.C_FLAGS] & fx.WORKER == 0) & (live[:, fx.C_ID] != hid)
        owner = live[:, fx.C_OWNER]
        values = self.__dict__.get("unit_values") or {}

        def side(mask) -> list:
            types = live[mask, fx.C_TYPE].tolist()
            return [len(types), int(sum(values.get(str(t), 0) for t in types))]
        rec = {"s": round(float(now), 1), "hero": fx.rawcode(int(last[fx.C_TYPE])), "lvl": int(last[fx.C_HLEVEL]),
               "hp": hp, "own": side(near & army & (owner == p)), "enemy": side(near & army & (owner == 1 - p))}
        creeps = side(near & (owner == CREEP_OWNER))
        if creeps[0]:
            rec["creeps"] = creeps
        own_all = rows[rows[:, fx.C_OWNER] == p]
        halls = own_all[fx.isin(own_all[:, fx.C_TYPE], HALL_CODES) & (own_all[:, fx.C_FLAGS] & fx.DEAD == 0)]
        d = np.hypot(halls[:, fx.C_X] - x, halls[:, fx.C_Y] - y) if len(halls) else None
        rec["hall_d"] = int(d.min()) if d is not None else None
        rec["near_hall"] = bool(d is not None and d.min() <= HERO_HALL_NEAR)
        mine = live[(owner == p) & (live[:, fx.C_FLAGS] & (fx.WORKER | fx.HERO) == 0)]
        rec["army_n"] = len(mine)
        rec["army_d"] = (int(math.hypot(float(mine[:, fx.C_X].mean()) - x, float(mine[:, fx.C_Y].mean()) - y))
                         if len(mine) else None)
        items = [v for v in last[fx.C_ITEM0:fx.C_ITEM0 + 6] if v] if len(last) > fx.C_ITEM0 + 5 else []
        rec["tp"] = PORTAL_ITEM in items
        rec["heal"] = any(v in HEAL_ITEMS for v in items)
        k = rows[rows[:, fx.C_ID] == killer] if killer else rows[:0]
        rec["killer"] = fx.rawcode(int(k[0, fx.C_TYPE])) if len(k) else None
        esc = self.__dict__.get("escaped_at", {}).get(hid)  # (--econ-masks bit 1024: died within ESCAPE_GAP_S of a town
        if esc is not None and (self.t - esc) * step_s <= _lazy("herorules").ESCAPE_GAP_S:  # portal escape: how long
            rec["escape_s"] = round((self.t - esc) * step_s, 1)  # after it; died in the cast, or after the landing)
        return rec

    def _refusal(self, c, key: str, rows: np.ndarray) -> list:
        """A refused order's context: [its kind, the unit's type, flags and current order, the target's type, whose
        (own / enemy / neutral), flags and hit points' share, the player's gold and lumber], for what the game refuses
        and why."""
        def row(i):
            k = np.flatnonzero(rows[:, fx.C_ID] == i)
            return rows[k[0]] if len(k) else None
        u = row(getattr(c, "unit", getattr(c, "hero", -1)))
        out = [key] + ([fx.rawcode(int(u[fx.C_TYPE])), int(u[fx.C_FLAGS]), int(u[fx.C_ORDER])] if u is not None else [None] * 3)
        t = row(c.target) if hasattr(c, "target") else None
        if t is not None:
            whose = "own" if int(t[fx.C_OWNER]) == self.player else "enemy" if int(t[fx.C_OWNER]) == 1 - self.player else "neutral"
            out += [fx.rawcode(int(t[fx.C_TYPE])), whose, int(t[fx.C_FLAGS]), round(int(t[fx.C_HP]) / max(int(t[fx.C_MAXHP]), 1), 2)]
        me = getattr(self, "me", None)
        return out + ([int(me[2]), int(me[3])] if me is not None else [])  # (the player's gold and lumber)

    def _miners(self, sel: np.ndarray, j: int, i: int) -> int:
        """Workers of the player's at mine row j (within MINE_NEAR, harvesting, or in it), not counting unit row i.
        (Each mine's, once a step: every gold harvest ordered had counted them again for every mine.)"""
        ids = self._miner_ids(sel, j)
        return len(ids) - ids.count(int(sel[i, fx.C_ID]))

    def _miner_ids(self, sel: np.ndarray, j: int) -> list:
        """The ids of the player's workers at mine row j (_miners'), once per step's rows and mine."""
        n = getattr(self, "view_n_own", None)
        memo = self.__dict__.get("_miners_at")
        if memo is None or memo[0] is not sel or memo[1] != n:
            memo = self._miners_at = (sel, n, {})
        ids = memo[2].get(j)
        if ids is None:
            own = sel[:n] if n is not None else sel
            w = own[own[:, fx.C_FLAGS] & fx.WORKER > 0]
            near = np.hypot(w[:, fx.C_X] - sel[j, fx.C_X], w[:, fx.C_Y] - sel[j, fx.C_Y]) < MINE_NEAR
            mining = fx.isin(w[:, fx.C_ORDER], HARVESTING_CODES) | (w[:, fx.C_FLAGS] & HIDDEN > 0)
            ids = memo[2][j] = w[near & mining, fx.C_ID].tolist()
        return ids

    def _at_own_mine(self, sel: np.ndarray, i: int) -> bool:
        """A unit row within MINE_NEAR of one of the player's entangled or haunted gold mines."""
        m = sel[fx.isin(sel[:, fx.C_TYPE], MINED_CODES) & (sel[:, fx.C_OWNER] == self.player)]
        return bool(len(m)) and bool((np.hypot(m[:, fx.C_X] - sel[i, fx.C_X], m[:, fx.C_Y] - sel[i, fx.C_Y]) < MINE_NEAR).any())

    def _futile(self, sel: np.ndarray, i: int, oid: int, kind: int, k: int) -> bool:
        """--econ-masks bit 64 (features.FUTILE_MASK): unit row i's order one the game refuses (tested in real games,
        scripts/undead_probe.py): a burrowed crypt fiend's or a stone gargoyle's order but its way back, that way back on
        the unmorphed form; Death Coil or Holy Light on a unit that can't take it (features.spell_targets: own full
        health, the caster itself, an enemy of the kind it heals); a priest's heal, a moon well's recharge or a healing
        wave on a unit of its own at full health (features.FULL_HEALTH_FUTILE; the recharge with its mana full too); mana
        burn on a unit without mana (features.NO_MANA_FUTILE); a unit's right-click on a point and the order 851973
        (features.REFUSED_ALWAYS); an item slot's immediate use that its item can't
        make (features.item_use_now: none, passive, or one that needs a target; the others go out as the item's use).
        (A harvest at a full mine: _mine.)"""
        row = sel[i]
        typ = int(row[fx.C_TYPE])
        back = MORPHED_BACK.get(typ)
        if back is not None:
            return not (kind == fx.IMMEDIATE and oid == back)
        if kind == fx.IMMEDIATE and UNMORPHED.get(typ) == oid:
            return True
        if oid in fx.REFUSED_ALWAYS:  # (features.REFUSED_ALWAYS: refused in every form)
            return True
        if oid == fx.SMART and kind == fx.POINT and not int(row[fx.C_FLAGS]) & (fx.STRUCTURE | fx.HERO):
            return True  # (a building's sets its rally; a hero's: not among the refusals seen nor probed, left as it was)
        if (int(row[fx.C_FLAGS]) & (fx.STRUCTURE | fx.CONSTRUCTING) == fx.STRUCTURE | fx.CONSTRUCTING
                and oid < TYPE_CODE and oid not in FRAME_ORDERS):  # (a frame's ability: moon wells' recharge, a pit's
            # sacrifice, a burrow's battle stations, 1% of fgself-284's sampled refusals; its trains: produce)
            return True
        if oid == fx.MOVE and int(row[fx.C_FLAGS]) & fx.STRUCTURE:  # (a building's move: a rooted ancient's, which the
            # policy can't uproot (fullvocab's "uproot" left out); refused, 5.9 a night elf game in fgself-284's first
            # 4,198 training games, 88% of the 1,518 sampled move refusals a tree of life's or of ages'; bug finder 16)
            return True
        if oid in fx.NO_MANA_FUTILE and kind == fx.UNIT and 0 <= k < len(sel) and sel[k][fx.C_MAXMANA] <= 0:
            return True  # (features.NO_MANA_FUTILE: nothing to burn)
        if kind != fx.SKILL and oid < TYPE_CODE and fx.mana_short(row, oid, kind):  # (a unit's spell without its mana)
            return True
        if oid in fx.FUTILE_SPELLS and kind == fx.UNIT:
            return not (0 <= k < len(sel) and k != i and bool(fx.spell_targets(oid, sel[k:k + 1], self.player)[0]))
        if oid in fx.FULL_HEALTH_FUTILE and kind == fx.UNIT and 0 <= k < len(sel):  # (a heal on one of its own at full
            tr = sel[k]  # health: features.FULL_HEALTH_FUTILE)
            if int(tr[fx.C_OWNER]) == self.player and tr[fx.C_HP] >= tr[fx.C_MAXHP] and (
                    not fx.FULL_HEALTH_FUTILE[oid] or tr[fx.C_MANA] >= tr[fx.C_MAXMANA]):
                return True
        if kind == fx.IMMEDIATE and fx.USESLOT <= oid < fx.USESLOT + 6 and len(row) > fx.C_ITEM0 + 5:
            return not fx.item_use_now(int(row[fx.C_ITEM0 + oid - fx.USESLOT]), row)
        return False

    def _use_item(self, sel: np.ndarray, i: int, oid: int, kind: int, k: int, bx: int, by: int, n_own: int):
        """--shop-items: unit row i's item slot order as the item takes it (protocol.UseItem; shopitems.USES), or None:
        no item there that takes that form, or no target for it."""
        si = _shopitems()
        row = sel[i]
        slot = oid - fx.USESLOT
        item = int(row[fx.C_ITEM0 + slot]) if len(row) > fx.C_ITEM0 + 5 else 0
        if not si.use_ok(item, kind, row):
            return None
        how = si.use_target(sel, item, kind, i, k, fx.bins_world(bx, by, self.view.sign) if kind == fx.POINT else (0.0, 0.0),
                            n_own)
        if how is None:
            return None
        unit = int(row[fx.C_ID])
        self.__dict__.setdefault("use_sent", {})[(unit, slot)] = (fx.rawcode(item), fx.POINT if how[0] == "point" else kind)
        if how[0] == "now":
            return UseItem(unit, slot)
        if how[0] == "unit":
            return UseItem(unit, slot, target=how[1])
        if item == si.code("stwp"):
            self.__dict__.setdefault("casting_until", {})[unit] = self.t + si.PORTAL_STEPS
            self._end_buy(unit)  # (as an escape's: no walk to buy after the cast)
        return UseItem(unit, slot, x=how[1], y=how[2])

    def _count_items(self, rows: np.ndarray, events, now: float = 0.0) -> None:
        """--shop-items: the episode row's counts: `shop_bought` and `merchant_bought`, each item that reached a hero from
        a purchase, by where it was ordered (protocol.EventKind.ITEM_PICKUP, not off the ground), and `items_gone`, each
        item that left a living hero's inventory (its last charge used, by an order or by the engine: an agent's slot is a
        computer slot, and its heroes use some items by themselves; dropped on no order of the policy's). `first_bought`:
        each item's first purchase, at game second `now` (selfplay --z-shop: the target's item made)."""
        buying = self.__dict__.setdefault("buying_at", {})
        for e in events:
            if buying and int(e.kind) == int(EventKind.ITEM_PICKUP) and not e.c:  # (to the buyer, or a hero near the shop)
                buyer = next((u for u, v in buying.items() if v[0] == e.b), None)
                if buyer is not None and (rows[rows[:, fx.C_ID] == e.a, fx.C_OWNER] == self.player).any():
                    _, where = buying.pop(buyer)
                    self.__dict__.get("buying_since", {}).pop(buyer, None)  # (it has it: free at once, not after 3 s in
                    self.__dict__.get("buy_near", {}).pop(buyer, None)      # reach, _release_buyers)
                    name = "shop_bought" if where in _shopitems().RACE_SHOPS.values() else "merchant_bought"
                    got = self.__dict__.setdefault(name, {})
                    got[fx.rawcode(e.b)] = got.get(fx.rawcode(e.b), 0) + 1
                    self.__dict__.setdefault("first_bought", {}).setdefault(fx.rawcode(e.b), now)
        fl = rows[:, fx.C_FLAGS]
        heroes = rows[(rows[:, fx.C_OWNER] == self.player) & (fl & fx.HERO > 0) & (fl & fx.DEAD == 0)]
        if rows.shape[1] <= fx.C_ITEM0 + 5:
            return
        held = self.__dict__.setdefault("held_items", {})
        gone = self.__dict__.setdefault("items_gone", {})
        for h in heroes.tolist():
            now = tuple(h[fx.C_ITEM0:fx.C_ITEM0 + 6])
            was = held.get(h[fx.C_ID])
            if was is not None and was != now:
                left = Counter(x for x in was if x) - Counter(x for x in now if x)
                for x, n in left.items():
                    gone[fx.rawcode(x)] = gone.get(fx.rawcode(x), 0) + n
            held[h[fx.C_ID]] = now

    def _repairable(self, row: np.ndarray) -> bool:
        """A repair's target: a building or a machine of the player's that is damaged or unfinished (a frame: while the
        player has the lumber it costs, or the gold of one that costs none)."""
        fl = int(row[fx.C_FLAGS])
        human = fx.rawcode(int(row[fx.C_TYPE]))[:1] == "h"  # (only a human frame takes helpers: an orc one refused, tested
        return (int(row[fx.C_OWNER]) == self.player and (fl & fx.STRUCTURE or int(row[fx.C_TYPE]) in MACHINES)  # 2026-10-23;
                and ((int(row[fx.C_HP]) < int(row[fx.C_MAXHP]) and not fl & fx.CONSTRUCTING)  # undead and night elf ones
                     or (fl & fx.CONSTRUCTING and human)) and self._can_power_build(row))  # build themselves; a repair
        # costs a share of the building's price as a power build does: refused without its lumber, 80% of the repairs
        # refused; audit 10)

    def _has_building(self, oid: int) -> bool:
        """The player has a building of type `oid` (finished or a frame) or a worker on its way to build one."""
        rows = getattr(self, "rows", None)
        if rows is None:
            return False
        own = fx.own_alive(rows, self.player)  # (the side's living rows: features' copy, made once per rows)
        return bool(((own[:, fx.C_TYPE] == oid) | (own[:, fx.C_ORDER] == oid)).any())

    def _can_power_build(self, row: np.ndarray) -> bool:
        """A helper at a frame costs a share of the building's price as it builds (AbilityData Ahrp: 0.15), and the game
        refuses the order with none of the lumber (tested 2026-10-24: 5 gold and no lumber refused, no gold and 5
        lumber or 1 and 1 taken): ~275 refused a game as human, a frame's helpers sent on after the lumber ran out."""
        me, enc = getattr(self, "me", None), self.view.enc
        k = enc.order_index.get((int(row[fx.C_TYPE]), fx.POINT)) or enc.order_index.get((int(row[fx.C_TYPE]), fx.IMMEDIATE))
        if me is None or k is None or enc.costs is None:  # (an upgraded type, a keep: its upgrade order's row; audit 11)
            return True
        gold, lumber = int(enc.costs[k][0]), int(enc.costs[k][1])  # (each it costs, at least 1: a damaged farm refused
        return (gold == 0 or int(me[2]) >= 1) and (lumber == 0 or int(me[3]) >= 1)  # with 1000 gold and no lumber, and
        # with 5 lumber and no gold; audit 11)

    def _home_map(self) -> bool:
        """Whether the game is played on the map features.MAP_BOUNDS is of: its player's start is one of the frame's two
        (features.STARTS; a --map-pool launch on another map is not, nor a game whose start is unknown)."""
        start = getattr(self.view, "start", None)
        return start is not None and any(abs(start[0] - sx) < 1.0 and abs(start[1] - sy) < 1.0 for sx, sy in fx.STARTS)

    @staticmethod
    def _within(a: np.ndarray, b: np.ndarray, reach: float) -> bool:
        """Rows a and b within `reach` of each other."""
        return (float(a[fx.C_X]) - float(b[fx.C_X])) ** 2 + (float(a[fx.C_Y]) - float(b[fx.C_Y])) ** 2 <= reach * reach

    def _end_buy(self, unit: int) -> None:
        """A unit's walk to buy over: an escape's or the policy's town portal cast, or the unit moved by more than it can
        walk (_release_buyers). Its commitment (buying_since: committed) and the purchase's bookkeeping go, so the policy's
        orders reach it again once the cast is over (casting_until); the harness forgets its pending purchase at an item's
        use (w3sim.j op 7). An escape during a buy walk had left the hero committed at home until BUY_COMMIT_STEPS after
        the buy order, 60 s: 23 of 209 point uses of an item in bursts 241-273's traces came within 60 s of the same hero's
        buy order (docs/proposals/items-analysis-2026-11-29.md, proposal 1)."""
        for k in ("buying_since", "buy_near", "buy_pos", "buying_at", "hiring"):
            got = self.__dict__.get(k)
            if got:
                got.pop(unit, None)

    def committed(self, unit: int) -> bool:
        """A worker busy with a building order (features.building) for less than BUILD_COMMIT_STEPS, or a unit
        on its way to buy at a neutral building for less than BUY_COMMIT_STEPS (another order every half second
        turned it back long before it reached the tavern: no tavern hero hired in thousands of games)."""
        since = self.building_since.get(unit)
        bought = getattr(self, "buying_since", {}).get(unit)
        picking = getattr(self, "picking_since", {}).get(unit)
        if self.__dict__.get("casting_until", {}).get(unit, 0) > self.t:  # (--shop-items: a town portal's cast)
            return True
        return ((since is not None and self.t - since < fx.BUILD_COMMIT_STEPS)
                or (bought is not None and self.t - bought[0] < BUY_COMMIT_STEPS)
                or (picking is not None and self.t - picking < PICKUP_COMMIT_STEPS))

    def _release_buyers(self, sel: np.ndarray) -> None:
        """Buyers free again once they have been in reach of their shop BUY_ARRIVED steps (the sale went through or
        will not: the harness keeps trying meanwhile), not the whole BUY_COMMIT_STEPS (a hero in reach stood still)."""
        buying = getattr(self, "buying_since", {})
        if not buying:
            return
        pos = {int(u): (float(x), float(y)) for u, x, y in sel[:, [fx.C_ID, fx.C_X, fx.C_Y]].tolist()}
        near = self.__dict__.setdefault("buy_near", {})
        hiring = getattr(self, "hiring", {})
        last = self.__dict__.setdefault("buy_pos", {})  # (unit -> the step and place it was seen at last: a jump)
        step_s = getattr(self.view, "step_seconds", 0.5)
        for unit, (t0, sx, sy) in list(buying.items()):
            p = pos.get(unit)
            was = last.get(unit)
            if p is not None and was is not None and (p[0] - was[1]) ** 2 + (p[1] - was[2]) ** 2 > (
                    BUY_JUMP + BUY_SPEED * step_s * (self.t - was[0])) ** 2:
                self._end_buy(unit)  # (moved farther than it walks: a town portal, a staff, the engine's own use; dead:
                continue  # not in `sel`, below)
            if p is not None:
                last[unit] = (self.t, p[0], p[1])
            if p is None or self.t - t0 >= BUY_COMMIT_STEPS:
                buying.pop(unit, None)
                near.pop(unit, None)
                hiring.pop(unit, None)
                last.pop(unit, None)
            elif (p[0] - sx) ** 2 + (p[1] - sy) ** 2 < BUY_REACH ** 2:
                near[unit] = near.get(unit, 0) + 1
                if near[unit] >= BUY_ARRIVED:
                    buying.pop(unit, None)
                    near.pop(unit, None)
                    hiring.pop(unit, None)
                    last.pop(unit, None)

    def act(self, obs: Observation, t: int) -> list[Command]:
        st = self.observe(obs, t)
        if st is None:
            return []
        n, n_own = st["n"], st["n_own"]
        dev = self.device
        with torch.no_grad():
            ent = torch.as_tensor(st["ent"], device=dev).unsqueeze(0).float()
            typ = torch.as_tensor(st["type"], device=dev).unsqueeze(0).long()
            cur = torch.as_tensor(st["cur"], device=dev).unsqueeze(0).long()
            mask = torch.ones(1, n, dtype=torch.bool, device=dev)
            glob = torch.as_tensor(st["glob"], device=dev).unsqueeze(0)
            g, u = self.net.encode(ent, typ, cur, mask, glob)
            g, self.h = self.net.context(g, self.h)
            O = min(n_own, fx.MAX_OWN)
            avail = torch.as_tensor(st["avail"], device=dev)[None] if st.get("avail") is not None else None
            logits = self.net.order_logits(g, u[:, :O], typ, torch.tensor([O], device=dev), avail=avail, ent=ent,
                                           emask=mask if self.net.omask else None)
            order = self._sample(logits)  # [1, O]
            if self.order_temperature != 1.0:  # whether a unit gets an order stays as learned; which one sharpens
                again = self._sample(logits[..., 1:] / self.order_temperature) + 1
                order = torch.where(order > 0, again, order)
            ptr, xl, z = self.net.target_logits(g, u, mask, order, ent, typ)
            tgt = self._sample(ptr)[0]
            bx_, by, _ = sample_points(self.net, z, xl, self._sample)  # (--fine-points: point indices)
        return self.commands(st, order[0].tolist(), tgt.tolist(), bx_[0].tolist(), by[0].tolist())


def matchup_setup(map_name: str, race: str, ai_race: str, difficulty: str, agent_side: int, handicap: int,
                  max_minutes: float, step_seconds: float, screen: tuple[int, int] = (320, 240)) -> GameSetup:
    agent = Agent(race, handicap=handicap)
    ai = BuiltinAI(ai_race, difficulty, handicap=handicap)
    slots = [agent, ai] if agent_side == 0 else [ai, agent]
    return GameSetup(map=map_name, slots=slots, step_seconds=step_seconds, max_game_seconds=max_minutes * 60,
                     victory="decisive", window=screen,  # a small screen: nothing looks at the pixels
                     d3d_thread=False, render_threads=0,  # (and drawn in the game's own thread)
                     record_ai_orders=True)  # (the AI's orders: shown in the videos' panel)


def play_game(g: GameInstance, obs: Observation, net, vocab: dict, device, agent_side: int,
              temperature: float, order_temperature: float = 1.0, values: dict | None = None, costs=None,
              left_ok: bool = False, steps=None) -> dict:
    """One game from its first observation `obs` (the game's setup: matchup_setup). `values`
    (unit type values, fullgame.trace.unit_values): also a trace for the video's panel ("trace"). `left_ok` (a
    person at the game's window, versus.py): the game closed before its end is outcome "LEFT", not an error."""
    from ..runtime.instance import GameCrashed
    from .trace import material, trace_step
    slots = g.setup.slots
    races = [fx.RACES.index(s.race) if s.race in fx.RACES else 0 for s in slots]
    bot = BCAgent(net, vocab, agent_side, device, temperature, order_temperature, costs=costs, steps=steps)
    t0 = time.time()
    order_names = {v: k for k, v in (obs.orders or {}).items()}
    bot.begin(obs, races)
    t = 0
    sent = failed = 0
    by_kind: dict[str, list[int]] = {}  # command kind -> [sent, failed]
    names = {v: k for k, v in (obs.orders or {}).items()}
    kinds = {0: fx.IMMEDIATE, 1: fx.POINT, 2: fx.UNIT, 3: fx.SKILL}
    trace: list[dict] = []
    left = False
    held = {0: [], 1: []}  # gold + lumber on hand each step (hoarding: gathered and not spent)
    food_1min: dict[int, int] = {}
    while not obs.game_over:
        for p in (0, 1):
            s_ = obs.players.get(p)
            if s_ is not None:
                held[p].append(s_.gold + s_.lumber)
                if obs.game_time >= 60 and p not in food_1min:
                    food_1min[p] = s_.food_used
        cmds = bot.act(obs, t)
        if values is not None:
            mine = Counter(fx.order_label(o, k, names) for o, k in getattr(bot, "last_sent", []))
            trace.append(trace_step(t, obs, material(obs, values), {agent_side: mine}))
        try:
            obs = g.step(cmds)
        except GameCrashed:
            if not left_ok:
                raise
            left = True  # (the person closed the game)
            break
        if values is not None and trace:
            owner = {u.id: u.owner for u in obs.units}
            ai = Counter(fx.order_label(o.order, kinds.get(o.kind, fx.IMMEDIATE), names) for o in obs.issued
                         if o.order not in fx.DROPPED_ORDERS and owner.get(o.unit) == 1 - agent_side)
            trace[-1]["orders"][str(1 - agent_side)] = dict(ai)
        bot.accepted(cmds, obs.command_results)
        for c, ok in zip(cmds, obs.command_results):  # the game refused the order
            order = getattr(c, "order", None) or getattr(c, "building", None) or 0  # (Build: the building's type)
            name = order_names.get(order, None) or rawcode_or(order)
            k = by_kind.setdefault(f"{type(c).__name__}:{name}", [0, 0])
            k[0] += 1
            k[1] += not ok
        sent += len(cmds)
        failed += sum(not ok for ok in obs.command_results[:len(cmds)])
        t += 1
    results = {p: s.result.name for p, s in obs.players.items()}
    sides = {("agent" if p == agent_side else "ai"): {"gold": s.gold_gathered, "lumber": s.lumber_gathered,
                                                        "food": f"{s.food_used}/{s.food_cap}",
                                                        "structures": s.structures,
                                                        "held": round(sum(held[p]) / max(len(held[p]), 1)),
                                                        "food_1min": food_1min.get(p)}
             for p, s in obs.players.items() if p in (0, 1)}
    outcome = "LEFT" if left else results.get(agent_side, "?")
    ai = slots[1 - agent_side]
    out = {"outcome": outcome, "minutes": round(obs.game_time / 60, 2), "orders": bot.issued, "steps": t,
            "failed": failed, "by_kind": by_kind, "sides": sides,
            "race": slots[agent_side].race, "ai_race": ai.race, "difficulty": ai.difficulty, "side": agent_side,
            "seconds": round(time.time() - t0, 1)}
    if values is not None:
        res = {s: 1.0 if r == "VICTORY" else -1.0 if r == "DEFEAT" else 0.0 for s, r in results.items() if s in (0, 1)}
        out["trace"] = {"steps": trace, "gamma": 0.997, "outcome": {str(s): v for s, v in res.items()},
                        "sides": [{"player": agent_side, "name": f"the clone ({slots[agent_side].race})", "kind": "agent"},
                                  {"player": 1 - agent_side, "name": f"built-in AI {ai.difficulty} ({ai.race})",
                                   "kind": "ai"}]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--map", default="duelrush")
    ap.add_argument("--race", default="human", help="the agent's race, or 'all' (random each game)")
    ap.add_argument("--ai-race", default="orc", help="the built-in AI's race, or 'all'")
    ap.add_argument("--difficulty", default="normal")
    ap.add_argument("--handicap", type=int, default=50)
    ap.add_argument("--max-minutes", type=float, default=4.0)
    ap.add_argument("--step-seconds", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--order-temperature", type=float, default=1.0,
                    help="sharpens which order a unit gets, not whether it gets one")
    ap.add_argument("--games-per-process", type=int, default=4,
                    help="games of one matchup in one running game (restarts reload the map in it)")
    ap.add_argument("--label", help="the evaluation's name on the dashboard")
    ap.add_argument("--videos", type=int, default=2, help="games to film (the first of a launch each)")
    ap.add_argument("--avail-mask", type=int, default=1, help="mask the orders the player can't pay for yet")
    ap.add_argument("--mirror", action="store_true", help="the AI plays the agent's race")
    ap.add_argument("--device", help="default: cuda if available")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="results (.jsonl; default: next to the checkpoint, play.jsonl)")
    ap.add_argument("--wine", default="", help="another Wine's bin folder (e.g. GE-Proton's files/bin, as the "
                    "self-play runs use; runtime.wine.use_wine)")
    ap.add_argument("--fsync", type=int, default=1, help="with --wine (a Proton build): futex-based synchronization")
    args = ap.parse_args(argv)
    if args.wine:  # (before any game: the games read the environment)
        from ..runtime import wine
        wine.use_wine(args.wine, bool(args.fsync))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net, ck = load(args.checkpoint, device)
    fx.set_z(net.config.get("z", 0))  # (a strategy-conditioned network reads a strategy block: none given, zeros)
    fx.set_fine(net.fine)  # (--fine-points: its point indices)
    from ..data.duelmap import parse_duel_name
    if parse_duel_name(args.map) is None:  # (another map's frame, as selfplay's: Echo Isles' starts and point bins)
        from ..data.mapbuild import stock_map_path
        fx.set_geometry(*fx.map_geometry(stock_map_path(args.map)))
    if net.bins != fx.BINS:
        raise SystemExit(f"{args.checkpoint} has {net.bins} point bins, {args.map}'s frame {fx.BINS}: another map's policy")
    vocab = ck["vocab"]
    rng = random.Random(args.seed)
    plans = [(i, rng.choice(fx.RACES) if args.race == "all" else args.race,
              rng.choice(fx.RACES) if args.ai_race == "all" else args.ai_race, i % 2) for i in range(args.games)]
    if args.mirror:
        plans = [(i, race, race, side) for i, race, _, side in plans]
    out = args.out or args.checkpoint.with_name("play.jsonl")
    eval_id = f"{args.checkpoint.stem}@{int(time.time())}"  # this launch's games (the dashboard groups by it)
    label = args.label or (f"{args.checkpoint.name} (epoch {ck.get('epoch')}) vs {args.difficulty} AI"
                           + (f", temperature {args.temperature:g}" if args.temperature != 1.0 else "")
                           + (f", order temperature {args.order_temperature:g}" if args.order_temperature != 1.0 else "")
                           + (", mirror matchups" if args.mirror else "") + ("" if args.avail_mask else ", no availability mask"))
    names = queue.Queue()
    for k in range(args.parallel):
        names.put(f"bcplay{k}")
    # games of one matchup run one after the other in one process (restarts reload the map)
    by_matchup: dict[tuple, list] = {}
    for p in plans:
        by_matchup.setdefault(p[1:], []).append(p)
    chunks = [ps[s:s + args.games_per_process] for ps in by_matchup.values()
              for s in range(0, len(ps), args.games_per_process)]
    chunks.sort(key=lambda c: c[0][0])
    results: list[dict] = []
    lock = threading.Lock()

    def run(chunk) -> None:
        _, race, ai_race, side = chunk[0]
        setup = matchup_setup(args.map, race, ai_race, args.difficulty, side, args.handicap, args.max_minutes,
                              args.step_seconds)

        def play(g, obs, k, fresh) -> None:
            i = chunk[k][0]
            film = fresh and films.due()
            r = play_game(g, obs, net, vocab, device, side, args.temperature, args.order_temperature,
                          values=values if film else None, costs=costs, steps=steps)
            trace = r.pop("trace", None)
            r.update({"game": i, "checkpoint": str(args.checkpoint), "time": time.time(), "map": args.map,
                      "eval": eval_id, "label": label, "epoch": ck.get("epoch"), "temperature": args.temperature,
                      "order_temperature": args.order_temperature})
            with lock:
                results.append(r)
                with open(out, "a") as f:
                    f.write(json.dumps(r) + "\n")
            if film:
                if trace is not None:
                    trace["title"] = f"{args.checkpoint.parent.name} · {label}"[:70]
                films.film(g, f"{eval_id.replace('@', '-')}-game{i:03d}", trace=trace, row={
                    "episode": i, "eval": eval_id, "label": label,
                    "title": f"game {i}: the clone ({race}) vs the built-in AI ({ai_race}, {args.difficulty})",
                    "outcome": {"VICTORY": 1.0, "DEFEAT": -1.0}.get(r["outcome"], 0.0),
                    "sub": f"{r['outcome'].lower()} after {r['minutes']:.1f} game minutes · {r['orders']} orders, "
                           f"{r['failed']} refused"})
            print(f"game {i}: {race} (side {side}) vs {ai_race} {args.difficulty}: {r['outcome']} after "
                  f"{r['minutes']} min ({r['orders']} orders, {r['failed']} refused {r['by_kind']}; {r['sides']})",
                  flush=True)

        name = names.get()
        try:
            series(setup, name, len(chunk), play)
        finally:
            names.put(name)

    from .costs import order_costs, research_steps
    costs = order_costs(vocab, args.map) if args.avail_mask else None  # (unaffordable orders masked)
    steps = research_steps(vocab, args.map) if args.avail_mask else None
    films = Films(out.parent, 0.0, args.videos, "bcplay_video")  # videos: the fit's Replays on the dashboard
    from .trace import unit_values
    values = unit_values() if args.videos > 0 else None
    with ThreadPoolExecutor(args.parallel) as ex:
        list(ex.map(run, chunks))
    if films.count:
        print(f"rendering {films.count} videos", flush=True)
    films.wait()
    wins = sum(r["outcome"] == "VICTORY" for r in results)
    ties = sum(r["outcome"] == "TIE" for r in results)
    print(f"{args.checkpoint}: {wins} wins, {ties} ties, {len(results) - wins - ties} losses in {len(results)} games "
          f"against the built-in AI ({args.difficulty})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
