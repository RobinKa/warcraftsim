"""Demonstration games (fullgame/collect.py) -> what one player saw and ordered, per step.

Pure numpy (no warcraftsim imports), so the torch trainer can load it by path like rl/.

For player p at step t:
* entities: p's own living units (buildings too) first, then the enemy's and neutral units
  (creeps, gold mines) that p could see (the units' visibility bits), at most MAX_ENT. Positions
  are mirrored so that p's own base is on the left (the duel maps are mirror-symmetric).
* entity features (F floats), each entity's unit type and current order (vocabulary indices).
* global features: resources, supply, game time, both races, p's upgrade levels.
* labels for each of the first MAX_OWN own entities: the order it got during the step (the last
  one if several; class 0: none), as a class of the order vocabulary, i.e. (order id, kind),
  and its target: another entity (a pointer), or a point (x / y bins over the map). Orders on
  trees become kind TREE with the tree's position (at play time the nearest tree there is used).
"""

from __future__ import annotations

from functools import lru_cache

import bisect
import json
import os
import math
import struct
from collections import Counter, deque
from pathlib import Path

import numpy as np

_LAZY: dict = {}  # (the sibling modules the actors' per-step code uses, imported on first use: an import statement in a
# function took ~5,000 instructions a call; this module imports none at its top, so it loads by path too)


def _mod(name: str):
    m = _LAZY.get(name)
    if m is None:
        import importlib
        import sys
        m = _LAZY[name] = sys.modules[__name__] if name == "" else importlib.import_module(f".{name}", __package__)
    return m

# The frame a player sees positions in: relative to its own start location, at the duel maps' scale (SCALE
# world units a unit of position), x mirrored for the player on the right, its start where the duel maps'
# left base is (ANCHOR_X, 0). On the duel maps (starts at (-2300, 0) and (2300, 0)) that is their frame of
# before: x / 3072, y / 3072. On a larger map the base area looks the same (Echo Isles' was first scaled to
# its size, and the duelfast policy's buildings landed 2.3 times as far out, in the trees: 5 of 67 barracks
# orders taken). Point targets are bins of 1/64 of a unit (48 world units) over [-BIN_RANGE, BIN_RANGE]:
# BINS = 128 on the duel maps; a larger map's need more (the network's config["bins"], scripts/grow_bins.py).
# set_geometry for another map (map_geometry: from its start locations and bounds); from the environment
# too (processes started anew).
SCALE = 3072.0
ANCHOR_X = -2300.0 / SCALE
DUEL_D = 4600.0  # the duel maps' distance between the bases
NEAR = 1500.0  # around either base the duel maps' scale; between them x is squeezed to DUEL_D (a larger map's
# enemy base where the duel maps' was: the duelfast policy's attacks went to its old place, mid-map, and 41 of
# its first 89 games on Echo Isles tied)
BINS_PER_UNIT = 64
STARTS: tuple[tuple[float, float], tuple[float, float]] = ((-2300.0, 0.0), (2300.0, 0.0))  # left, right
MAP_CX = 0.0  # the line between the bases (Encoder.side)
BIN_RANGE = 1.0
BINS = 128
# selfplay --fine-points S (odd): each bin cut into S x S sub-cells, a point's index per axis bin * S + its sub-cell
# (model.FullGameNet's fine head picks the sub-cell given both bins; a network without one the middle one: its bin's
# centre, as before). 1: the bins alone. The actions and the labels carry these indices (int16: up to 32767).
FINE = int(os.environ.get("WARCRAFTSIM_FINE_POINTS", "1") or 1)


def set_fine(s: int) -> None:
    """The point indices' sub-cells per bin and axis (0 or 1: none; else odd, so that a network without a fine head
    plays its bins' centres exactly)."""
    global FINE
    s = max(1, int(s or 1))
    if s > 1 and s % 2 == 0:
        raise ValueError(f"--fine-points {s}: an odd number (the middle sub-cell is the bin's centre)")
    FINE = s
    os.environ["WARCRAFTSIM_FINE_POINTS"] = str(FINE)


def set_geometry(starts, bin_range: float) -> None:
    """The map's two start locations ((x, y), (x, y); bases left and right: the view mirrors x only) and
    the reach of its point bins."""
    global STARTS, MAP_CX, BIN_RANGE, BINS
    (ax, ay), (bx, by) = sorted((float(x), float(y)) for x, y in starts)
    STARTS, MAP_CX = ((ax, ay), (bx, by)), (ax + bx) / 2
    BIN_RANGE = float(bin_range)
    BINS = int(round(2 * BINS_PER_UNIT * BIN_RANGE))
    os.environ["WARCRAFTSIM_MAP_GEOMETRY"] = f"{ax},{ay},{bx},{by},{BIN_RANGE}"


if os.environ.get("WARCRAFTSIM_MAP_GEOMETRY"):
    _g = [float(v) for v in os.environ["WARCRAFTSIM_MAP_GEOMETRY"].split(",")]
    set_geometry(((_g[0], _g[1]), (_g[2], _g[3])), _g[4])


def own_start(sign: float) -> tuple[float, float]:
    """The start location a player's view is anchored at (sign 1: the left base, -1: the right one)."""
    return STARTS[0] if sign > 0 else STARTS[1]


def _squeeze(d):
    """A distance in front of the own base -> the duel maps' (piecewise linear: as is within NEAR of either
    base, the stretch between them squeezed to the duel maps' length)."""
    d = np.asarray(d, dtype=np.float64)
    D = STARTS[1][0] - STARTS[0][0]
    if abs(D - DUEL_D) < 1e-6:
        return d
    k = (DUEL_D - 2 * NEAR) / (D - 2 * NEAR)
    return np.where(d <= NEAR, d, np.where(d >= D - NEAR, d - (D - DUEL_D), NEAR + (d - NEAR) * k))


def _unsqueeze(e):
    e = np.asarray(e, dtype=np.float64)
    D = STARTS[1][0] - STARTS[0][0]
    if abs(D - DUEL_D) < 1e-6:
        return e
    k = (DUEL_D - 2 * NEAR) / (D - 2 * NEAR)
    return np.where(e <= NEAR, e, np.where(e >= DUEL_D - NEAR, e + (D - DUEL_D), NEAR + (e - NEAR) / k))


def _frame_xy1(x: float, y: float, sign: float) -> tuple[float, float]:
    """frame_xy for one point, in plain floats (the same float64 arithmetic: numpy's calls on numbers had made the
    privileged block's two points ~a fifth of View.step)."""
    ox, oy = own_start(sign)
    d = sign * (x - ox)
    D = STARTS[1][0] - STARTS[0][0]
    if abs(D - DUEL_D) >= 1e-6:
        k = (DUEL_D - 2 * NEAR) / (D - 2 * NEAR)
        d = d if d <= NEAR else d - (D - DUEL_D) if d >= D - NEAR else NEAR + (d - NEAR) * k
    return d / SCALE + ANCHOR_X, (y - oy) / SCALE


def frame_xy(x, y, sign: float):
    """World positions -> a player's frame (arrays or numbers)."""
    ox, oy = own_start(sign)
    return _squeeze(sign * (np.asarray(x) - ox)) / SCALE + ANCHOR_X, (np.asarray(y) - oy) / SCALE


def map_geometry(path) -> tuple[tuple, float]:
    """A map's geometry for set_geometry: its first two start locations, and the bins' reach: the
    farthest its camera bounds lie from either player's frame's origin, rounded up to a quarter."""
    from ..data.mpq import MpqArchive
    from ..data.w3i import parse_w3i

    with MpqArchive(path) as m:
        info = parse_w3i(m.read("war3map.w3i"))
    starts = tuple(sorted((p.start_x, p.start_y) for p in info.players[:2]))
    xs, ys = info.camera_bounds[0::2], info.camera_bounds[1::2]
    saved = STARTS
    globals()["STARTS"] = starts  # (frame_xy with this map's bases)
    try:
        reach = 0.0
        for sign in (1.0, -1.0):
            for x in xs:
                for y in ys:
                    fx_, fy_ = frame_xy(x, y, sign)
                    reach = max(reach, abs(float(fx_)), abs(float(fy_)))
    finally:
        globals()["STARTS"] = saved
    return starts, max(1.0, math.ceil(reach * 4) / 4)


MAX_ENT, MAX_OWN = 160, 96
MOVE, AIMOVE = 851986, 851988  # the AI's own move order is played back as a move
# orders that are not decisions: internal ones the AI gives to most units (851974, 852660), and
# the engine's own: resumeharvesting (a worker going back after dropping off: 7.7% of recorded
# orders; a policy that learned it interrupted working harvesters, the game refused two thirds),
# returnresources, and autocasts (recharge: moon wells; ambush: archers at night)
DROPPED_ORDERS = {851974, 852660, 852017, 852020, 852157, 852131}
HARVEST, SMART = 852018, 851971
GOLD_MINES = (1852272492, 1969713004, 1701277548)  # ngol, ugol (haunted), egol (entangled): harvest targets
HARVESTING = {852018, 852017, 852020}  # current orders of a worker in its harvest cycle


def harvest_resource(order: int, kind: int, target_type: int | None) -> str | None:
    """What a harvest-like order sends a worker to: "lumber" (harvest or smart on a tree), "gold"
    (harvest on a unit, smart on a gold mine), None: no harvest (smart on anything else)."""
    if order not in (HARVEST, SMART):
        return None
    if kind == TREE:
        return "lumber"
    if kind == UNIT and (order == HARVEST or target_type in GOLD_MINES):
        return "gold"
    return None


def redundant(order: int, kind: int, current: int, resource: str | None = None, assigned: str | None = None,
              same_mine: bool = True) -> bool:
    """A harvest order for a worker already harvesting that resource: the AI re-issues these without
    effect; learned as decisions, a policy re-ordered its workers every few seconds to other trees
    and reset their work (240 gold from 27 peasants in 80 s). `resource`: what the order harvests
    (harvest_resource), `assigned`: what the worker harvests (View.assign; None: no order of the
    player's sent it, so the map's melee start or a rally point: gold). A miner sent to the trees is
    a decision: dropping those too (both show the same current order) left the clone with almost no
    lumber as human and orc, hoarding gold it could not spend on farms and barracks."""
    if current not in HARVESTING or order not in (HARVEST, SMART) or kind not in (UNIT, TREE):
        return False
    if resource == "gold" and not same_mine:  # (another mine: a transfer, an expansion's workers; the audit of 2026-10-22)
        return False
    return resource is None or resource == (assigned or "gold")


WORKER = 4  # UnitFlags.WORKER
BUILD_COMMIT_STEPS = 400  # (a worker's building order that lasts longer: let it be re-ordered. 60 until 2026-10-22:
# the walk to an expansion took ~30 s of it and the hall was left unbuilt; a real-game hall takes 150-180 s)
PASSIVE_IDS = np.array([int.from_bytes(c.encode(), "big") for c in (
    "hhou", "otrb", "uzig", "emow", "hwtw", "hgtw", "hctw", "hatw", "owtw", "uzg1", "uzg2", "etrp", "ugol", "egol")], np.int64)


_OWN_ALIVE: dict[tuple, tuple] = {}  # (id(rows), player) -> (a step's rows, their living units of the player's)
STEP_CACHE = 32  # (the per-rows caches' entries at most: a few steps' of an actor's game threads, which interleave)


def _cached(cache: dict, rows: np.ndarray, player: int):
    """A per-rows cache's entry for these rows and player, or None. (Keyed by the rows' id with the rows kept in the
    entry, so the id is not reused while it is there; an actor's game threads' steps each keep theirs.)"""
    hit = cache.get((id(rows), player))
    return hit[1] if hit is not None and hit[0] is rows else None


def _keep(cache: dict, rows: np.ndarray, player: int, out):
    if len(cache) >= STEP_CACHE:
        cache.clear()
    cache[(id(rows), player)] = (rows, out)
    return out


def own_alive(rows: np.ndarray, player: int, mask: np.ndarray | None = None) -> np.ndarray:
    """rows[(owner == player) & living] (`mask`: that mask, when the caller has it), copied once per rows object and
    player (play_one's rows: the trackers' at a step's end, the teacher's at the next step's start). Read only."""
    out = _cached(_OWN_ALIVE, rows, player)
    if out is not None:
        return out
    return _keep(_OWN_ALIVE, rows, player,
                 rows[(rows[:, C_OWNER] == player) & (rows[:, C_FLAGS] & DEAD == 0) if mask is None else mask])



def codes(values) -> np.ndarray:
    """A few int codes (unit types, orders) as isin's sorted array."""
    return np.unique(np.fromiter((int(v) for v in values), np.int64))


_MINING = codes(list(HARVESTING) + [SMART])  # (a worker's current orders at its mine: mine_workers)
HIDDEN_FLAG = 16  # (UnitFlags.HIDDEN: a worker inside a gold mine)


def isin(a: np.ndarray, sorted_codes: np.ndarray) -> np.ndarray:
    """np.isin(a, sorted_codes) for a 1-d int array and a few codes sorted (codes()): a binary search (np.isin's
    general path took ~60-100 us a call on a step's rows, ~30,000 calls a game in an actor)."""
    if not len(sorted_codes):
        return np.zeros(len(a), bool)
    return sorted_codes[np.minimum(np.searchsorted(sorted_codes, a), len(sorted_codes) - 1)] == a


def building(flags: int, current: int) -> bool:
    """A worker whose current order is a building: on its way to the site or constructing. The
    policy picks every unit's order every step; another order cancels the build, and the clone did
    that to 47% of its builds (the AI to almost none), so it built too few farms and hoarded."""
    return bool(flags & WORKER) and current >= TYPE_CODE
IMMEDIATE, POINT, UNIT, SKILL, TREE = range(5)
KIND_NAMES = ("immediate", "point", "unit", "skill", "tree")
RACES = ("human", "orc", "undead", "nightelf")
RESEARCH_FINISH = 9

# unit columns (collect.UNIT_COLS)
C_STEP, C_ID, C_TYPE, C_OWNER, C_X, C_Y, C_FACING, C_HP, C_MAXHP, C_MANA, C_MAXMANA, C_ORDER, C_FLAGS, \
    C_VIS, C_RESOURCE, C_HLEVEL, C_HXP, C_SKILLPTS = range(18)
# then (a live game's rows, play.unit_rows; a demonstration's from its "heroes", hero_rows) a hero's 6 items' types
# and per ability slot its level and cooldown left (0.1 s); rows with 18 columns have none
C_ITEM0, C_ABIL0 = 18, 24
ROW_COLS = 32


def own_heroes(rows: np.ndarray, player: int) -> list:
    """own_alive's heroes' rows as lists of Python's numbers (none when the rows have no item columns), once per rows
    object and player (the masks' item and slot checks: View.futile, View.item_slots). Read only."""
    out = _cached(_OWN_HEROES, rows, player)
    if out is not None:
        return out
    own = own_alive(rows, player)
    return _keep(_OWN_HEROES, rows, player, own[own[:, C_FLAGS] & HERO > 0].tolist() if own.shape[1] > C_ITEM0 + 5 else [])


_OWN_HEROES: dict[tuple, tuple] = {}  # (id(rows), player) -> (a step's rows, own_heroes)
# own_list's columns, and their places in its rows
OWN_COLS = (C_ID, C_TYPE, C_FLAGS, C_X, C_Y, C_HP, C_MAXHP, C_ORDER, C_MANA)
O_ID, O_TYPE, O_FL, O_X, O_Y, O_HP, O_MAXHP, O_ORDER, O_MANA = range(len(OWN_COLS))
_OWN_LIST: dict[tuple, tuple] = {}  # (id(rows), player) -> (a step's rows, own_list)


def own_list(rows: np.ndarray, player: int) -> list:
    """own_alive's rows' OWN_COLS as lists of Python's numbers, in their order, once per rows object and player (the
    masks' passes over a player's units: View.econ_allowed, View.chores; numpy's calls on a step's ~50 rows cost
    ~5-15k instructions each, a pass in Python a few hundred a unit). Read only."""
    out = _cached(_OWN_LIST, rows, player)
    if out is not None:
        return out
    return _keep(_OWN_LIST, rows, player, own_alive(rows, player)[:, OWN_COLS].tolist())


def _near_any(ux: float, uy: float, among: list, dd: float) -> bool:
    """View.chores' near for one unit: one of `among`'s (x, y) within sqrt(dd) of (ux, uy) (numpy's float64 arithmetic
    there: the squares as x * x, their sum, the comparison; the same doubles here)."""
    for ax, ay in among:
        dx, dy = ux - ax, uy - ay
        if dx * dx + dy * dy < dd:
            return True
    return False


_SPELL_SETS: tuple = (None, None)  # (the _kinds() they were made from, the sets)


def _spell_sets() -> tuple:
    """(undead, mechanical, ancient, spell immune) unit types as sets (spell_targets' codes, _kinds')."""
    global _SPELL_SETS
    k = _kinds()
    if _SPELL_SETS[0] is not k:
        _SPELL_SETS = (k, tuple(frozenset(k[n].tolist()) for n in ("undead", "mechanical", "ancient", "immune")))
    return _SPELL_SETS[1]


def spell_any(rows: np.ndarray, player: int, owner=None) -> dict:
    """FUTILE_MASK: per FUTILE_SPELLS order, whether any row is its target (spell_targets) other than one of the player's
    units of its caster's type: View.futile's test, in one pass over the rows for all of them (spell_targets' masks per
    spell had been ~0.3M instructions each a side-step). In C (featnative.spell_any) with `owner` (a view, to keep its
    arrays on) and the library; this pass in Python the same."""
    if owner is not None:
        got = _mod("featnative").spell_any(_mod(""), rows, player, owner)
        if got is not None:
            return got
    undead, mech, anc, immune = _spell_sets()
    spells = [(o, FUTILE_SPELLS[o] == "undead", SPELL_CASTERS[o]) for o in FUTILE_SPELLS]  # (the kind each heals; the
    found = dict.fromkeys(FUTILE_SPELLS, False)                                               # other kind it hurts)
    left = len(spells)
    for ty, ow, fl, hp, mhp, vis in rows[:, (C_TYPE, C_OWNER, C_FLAGS, C_HP, C_MAXHP, C_VIS)].tolist():
        if fl & (DEAD | STRUCTURE) or ty in mech or ty in anc:
            continue
        und = ty in undead
        if ow == player:  # (one of the player's of the kind it heals, below full health; not of its caster's type)
            if hp < mhp:
                for o, heals_undead, caster in spells:
                    if not found[o] and und == heals_undead and ty != caster:
                        found[o] = True
                        left -= 1
        elif (vis >> player) & 1 == 1 and ty not in immune:  # (another's of the other kind, seen)
            for o, heals_undead, _ in spells:
                if not found[o] and und != heals_undead:
                    found[o] = True
                    left -= 1
        if not left:
            break
    return found
DEAD, STRUCTURE, CONSTRUCTING = 1024, 2, 8
FOOD_MAX = 100  # (the game's food ceiling: a player's food cap counts farms past it)
SUMMONED = 256  # (UnitFlags.SUMMONED)
REVIVE_AFTER_STEPS = 16  # (a dead hero's revival is taken ~7 s after its death)
REVIVE_STEPS = 240  # (a revival the altar took: not offered again for 120 s, or until the hero stands; 60 s had reopened
# it while a real game's revival still ran, up to 110 s: ~17 refused a human real game; audit 9)
REVIVE_ALTAR_SET = frozenset(int.from_bytes(c.encode(), "big") for c in ("halt", "oalt", "uaod", "eate"))  # (a revival's)
NATURAL_EVERY = 4  # (steps between two looks at the natural expansion: free, taken, its camp standing)
FLAG_BITS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048)  # UnitFlags but DEAD
F0 = 3 + 2 + 4 + len(FLAG_BITS) + 3 + 2 + 1 + 2 + 1  # 29: ... production (queued, busy), and a worker on lumber
# then (2026-10-12; a checkpoint from before gets zero weights for them, model.load): the hit points' change since
# the view's last step (a unit being hit), and the position as sines and cosines at 5 frequencies (attention can
# then compare two units' positions: cos(k(x_i - x_j)) is a product of the two units' features)
A_HPD = F0
POS_FREQS = (1, 2, 4, 8, 16)  # x and y in [-1, 1]: wavelengths from the map's width down to ~380 world units
A_POS = A_HPD + 1
# then (features v3): an own unit's last order the player gave it (View.note_orders): its target relative to
# the unit (a point, or the target unit where it is now; / 1536, mirrored), whether that was a point or a unit,
# and how long ago (steps / 40, at most 1; 1 when it never got one). Where a unit is already sent: without it a
# group's units could not see that they head for one point (their point orders scattered, fgself-13)
A_LAST = A_POS + 4 * len(POS_FREQS)
LAST_SCALE, LAST_AGE = 1536.0, 40.0
LAST_PACK = struct.Struct("<qqddqq")  # (View.last_packed's records: unit, kind, x, y, target, step)
F_BASE = A_LAST + 5  # 55
# inputs v2 (selfplay --inputs 2, 2026-10-20; a checkpoint from before gets zero weights for them, model.load): a
# hero's state, as the harness reports it (protocol.Unit.abilities, items): per ability slot its level / 3, whether
# it can be cast now (learned, cooled down, the mana: 0 or 1), its cooldown left / 60 s and whether a skill point
# may go there now (0 or 1; an enemy hero's levels and items only: its cooldowns the game doesn't show); per
# inventory slot whether it holds an item, a usable one, one that heals, restores mana, a town portal
# (herodata.item_table). Then what a building makes now (one of: a worker, an army unit, a hero, research, its
# next tier): before, it saw only that it made something
A_HERO = F_BASE
HERO_ABIL_F, HERO_ITEM_F = 4, 5
HERO_F = 4 * HERO_ABIL_F + 6 * HERO_ITEM_F  # 46
A_PROD = A_HERO + HERO_F
PROD_F = 5
WORKER_TYPES = (1752196449, 1869636975, 1969316719, 1702327152)  # hpea, opeo, uaco, ewsp
COOLDOWN_SCALE = 60.0
# inputs v3 (--inputs 3): the enemy's units and buildings it saw and no longer sees, where it saw them last (View.ghosts:
# after the entities in sight; a building until its place is in sight again, a unit for MEMORY_SECONDS): whether an
# entity is such a memory, and how long ago it was seen / 60 s (at most 1). Their place counts as in sight within
# SIGHT of one of the player's units (most units see 800 at night and more by day)
A_MEM = A_PROD + PROD_F
MEM_F = 2
MAX_GHOSTS, MEMORY_SECONDS, SIGHT = 40, 60.0, 800.0
# and the global vector (between the strategy block and the privileged one: a network without them reads what it
# knows and its strategy block as before): the time of day (sin, cos of its angle; Units\MiscData.txt: a day of
# 480 s, dawn at 6, dusk at 18; melee games start at 8) and whether it is night (creeps sleep, night elves hide)
DAY_SECONDS, DAWN, DUSK, START_HOUR = 480.0, 6.0, 18.0, 8.0
INPUTS = 1
F = F_BASE
GX = 0
# selfplay --inputs-summary 1 (with inputs 2; docs/proposals/loss-analysis-2026-11-28.md, "Recommended order" 3, and
# weakness-analysis-2026-11-28.md, section 1, fix 2): SUM_F numbers more in the global vector, after the clock (before
# the privileged flag), what the rating's race-strategy table turns on and the policy saw only unit by unit: head to
# head our undead's fortress (ghouls behind 6-8 nerubian towers) beat our human, orc and night elf 0.94 / 0.75 / 0.72,
# nothing built siege, and undead won 0.016 of the long games where the AI had 4+ air; one gold mine gives ~500 gold a
# minute whatever its workers (human and orc stacked 7-12 on it). From what the player sees (View.summary: the rows'
# visibility bits; the enemy's towers and halls as last seen, inputs 3's rule for forgetting them):
#   the fortress: enemy towers known / 10, their hit points as last seen / 5000, those within SUM_NEAR_HALL of the enemy's
#     main hall (the one it knows nearest the enemy's start, else that start) / 10
#   the air: enemy air units seen in the last MEMORY_SECONDS / 10 and their cost (gold + lumber) / 3000; the player's own
#     units that hit air (no hero, no building) / 20 and their cost / 3000
#   the economy: gold workers per worked mine / 5, the mean over the player's mines and the max; workers on gold / 20,
#     on lumber / 20, idle / 10, building / 10; gold and lumber gathered in the last SUM_INCOME_SECONDS / 1000
# A network loaded without them reads them with zero weights (model.adapt_config, grow_glob): as before at first. 0: none
# (the global vector as before, bit for bit)
SUMMARY = int(os.environ.get("WARCRAFTSIM_INPUTS_SUMMARY", "0") or 0)
SUM_F = 15
SUM_NEAR_HALL, SUM_INCOME_SECONDS = 1500.0, 60.0
SUM_NAMES = ("enemy towers known / 10", "enemy towers' hit points (as last seen) / 5000",
             "enemy towers near its main hall / 10", "enemy air units seen (60 s) / 10", "enemy air seen: cost / 3000",
             "own units hitting air / 20", "own units hitting air: cost / 3000", "gold workers per worked mine / 5: mean",
             "gold workers per worked mine / 5: max", "workers on gold / 20", "workers on lumber / 20",
             "workers idle / 10", "workers building / 10", "gold gathered in the last 60 s / 1000",
             "lumber gathered in the last 60 s / 1000")
# selfplay --inputs-camps 1 (with inputs 2 or 3; docs/proposals/creeping-analysis-2026-11-29.md, finding 2 and proposal
# 1): the map's creep camps as a player knows them, CAMP_PER numbers for each of CAMP_SLOTS camps in the global vector
# after --inputs-summary's (before the privileged flag). The policy killed 0.7-0.9 creeps a game (people 17 by minute 10)
# and could see no camp: --inputs 2 keeps no memory of creeps, and the two nearest camps stand 2,200-2,300 from the start,
# out of sight (no camp in view in 60 player-games checked at 0, 30 and 60 s); its heroes were at level 1.2-1.45 at
# minute 6 against people's 2.6. The camps are herorules.CreepMemory's (the map's creeps at the first look, a player
# knows the map, then as it sees them; bug finder 14's fixes), run for these inputs whether or not --econ-masks bit 2048
# is on: each camp of the first look's creeps (teacher._camps' single link) one slot, the slots in the order of their
# distance from the player's own start (its own camps first), the right side's the mirror partners of the left side's in
# that order (herorules.slot_order: Echo Isles' creeps are not placed mirrored, and by distance alone two camps changed
# places between the sides), the nearest CAMP_SLOTS (Echo Isles has 16; a map with fewer leaves zeros). Each slot
# (herorules.CampSlots):
#   its place in the player's frame (the entities' x and y: _frame_xy1)
#   its strength as last seen over its strength at the first look (teacher._power: hit points x damage a second; 1
#     intact, 0 cleared) and sqrt(its strength as last seen / CAMP_POWER) (Lanchester's strength grows with the square
#     of a group's size: Echo Isles' gnolls ~25, the goblin merchant's guard ~105, the kobolds ~140, a level-1 hero
#     alone ~10, with five footmen ~135; 0.3-0.75 for its camps)
#   cleared: no creep of it known
#   the player's nearest living hero's group (it and the player's units within teacher.ESCORT that fight, as bit 2048's
#     test) over teacher.CREEP_MARGIN times the camp: log2 / 4 within -1..1 (0: bit 2048's margin; -1 with no hero alive,
#     0 for a cleared camp), and 1 when bit 2048's test would let that hero in (herorules.camp_blocked's, this camp's)
#   that hero's distance to it / 10000 (1 with no hero alive)
#   the seconds since a creep of it was last in view / 300 (1: never, or 300 s ago)
# A block of global numbers, not remembered rows among the entities (the proposal's sketch): the camps are a fixed,
# small set on a fixed map, so a fixed slot per camp lets the point head tie a slot's numbers to that camp's bins, which
# never move; rows would take 16 of MAX_ENT's 160 entity slots (games use up to ~130), go through the C view path
# (featnative.view_step builds the entities) and change the attention's sums for a network without weights for them
# (identical outputs would need a hiding bias and a fade, as inputs 3's ghosts). Here a network loaded without them
# reads them with zero weights (model.adapt_config, grow_glob): its outputs as before. 0: none (as before, bit for bit)
CAMPS = int(os.environ.get("WARCRAFTSIM_INPUTS_CAMPS", "0") or 0)
CAMP_SLOTS, CAMP_PER = 16, 9
CAMP_F = CAMP_SLOTS * CAMP_PER
CAMP_POWER, CAMP_FAR, CAMP_SEEN_S = 250.0, 10000.0, 300.0
CAMP_NAMES = ("x", "y", "strength left / at the first look", "sqrt(strength left / 250)", "cleared",
              "nearest hero's group over 2x it: log2 / 4", "the camp test lets that hero in",
              "that hero's distance / 10000", "seconds since seen / 300")


# privileged information (selfplay --opsd-coef, --opsd-share: self-distillation from the same network given what the
# player can't see, the user's idea): one more entity channel, an enemy out of sight (the privileged view has every
# enemy unit), and one more global number, whether the view is privileged (the policy then also reads the privileged
# block: model.FullGameNet "privileged"). A view that is not privileged has zeros there.
PRIVILEGED = os.environ.get("WARCRAFTSIM_PRIVILEGED", "0") == "1"
A_HID = -1  # (set_inputs: the last entity channel when PRIVILEGED)
# --obs-full 1 (fullgame/obsfull.py; docs/reference/observation-coverage.md): what a person playing sees that the inputs
# lacked, as OBS_F channels at the very end (after the privileged one: a network from before reads its own channels where
# they were, model.load gives it zero weights for these) and three entity kinds after the units (corpses, items on the
# ground, area spells in progress). 0: none (the features as before, bit for bit)
OBS_FULL = int(os.environ.get("WARCRAFTSIM_OBS_FULL", "0") or 0)
# (whether the process's setting is a decision: a run's flag or its config, set_obs_full, or the environment its parent
# set. Then a network trained with the block, loaded without it, reads the rows without the block: model.adapt_config;
# undecided, a network's config sets it, FullGameNet)
OBS_FULL_SET = "WARCRAFTSIM_OBS_FULL" in os.environ
OBS_F = 70  # (obsfull.OBS_F)
A_OBS = -1  # (set_inputs: the block's first channel with OBS_FULL)
UNIT_STATE_EVENTS = np.array([101, 102, 105])  # (obsfull's events the shim writes with the unit records: an observation's first)


def set_inputs(v: int, privileged: bool | None = None) -> None:
    """The run's inputs (selfplay --inputs): 1 as before, 2 the hero and production blocks and the clock, 3 and the
    enemies it saw before (View.ghosts); `privileged` (None: as it was) the privileged channels after them."""
    global INPUTS, F, GX, PRIVILEGED, A_HID
    INPUTS = int(v)
    if privileged is not None:
        PRIVILEGED = bool(privileged)
    F = F_BASE if INPUTS < 2 else A_PROD + PROD_F if INPUTS < 3 else A_MEM + MEM_F
    GX = 0 if INPUTS < 2 else 3 + (SUM_F if SUMMARY else 0) + (CAMP_F if CAMPS else 0)  # (the clock, then
    # --inputs-summary's, then --inputs-camps')
    if PRIVILEGED:
        A_HID, F, GX = F, F + 1, GX + 1
    globals()["A_OBS"] = -1
    if OBS_FULL:  # (--obs-full: its block last)
        globals()["A_OBS"], F = F, F + OBS_F
    os.environ["WARCRAFTSIM_INPUTS"] = str(INPUTS)  # (processes started anew)
    os.environ["WARCRAFTSIM_PRIVILEGED"] = str(int(PRIVILEGED))


set_inputs(int(os.environ.get("WARCRAFTSIM_INPUTS", 1)))
# the unit features in use (selfplay --features): channels from here up to F_BASE are zeros, so their weights get no
# gradient and the network is as one without them (29: as before 2026-10-12, 50: without the last order)
ACTIVE_F = int(os.environ.get("WARCRAFTSIM_FEATURES", F))  # (also from the environment: processes started anew)


def set_inputs_summary(v) -> None:
    """--inputs-summary: 1 the global vector's summary numbers (SUMMARY, View.summary) after the clock, with inputs 2 or
    3; 0 none. GX follows (set_inputs with the inputs as they are)."""
    global SUMMARY
    SUMMARY = 1 if int(v or 0) else 0
    os.environ["WARCRAFTSIM_INPUTS_SUMMARY"] = str(SUMMARY)  # (processes started anew)
    set_inputs(INPUTS)


def set_inputs_camps(v) -> None:
    """--inputs-camps: 1 the map's creep camps (CAMPS, herorules.CampSlots) after --inputs-summary's numbers, with
    inputs 2 or 3; 0 none. GX follows (set_inputs with the inputs as they are)."""
    global CAMPS
    CAMPS = 1 if int(v or 0) else 0
    os.environ["WARCRAFTSIM_INPUTS_CAMPS"] = str(CAMPS)  # (processes started anew)
    set_inputs(INPUTS)


def gx_parts(gx: int, privileged: bool) -> tuple[int, int, int, int]:
    """A network's GX numbers (its config's "gx") -> (the clock's, --inputs-summary's, --inputs-camps', the privileged
    flag's): the flag last when it has one (config "privileged"), the clock's 3 first when there are as many (inputs 2),
    the rest the summary's SUM_F and the camps' CAMP_F, either or both (they come with the clock only; told apart by
    their widths)."""
    flag = 1 if privileged and gx > 0 else 0
    clock = 3 if gx - flag >= 3 else 0
    rest = gx - flag - clock
    camps = CAMP_F if rest >= CAMP_F else 0
    if rest - camps not in (0, SUM_F):
        raise ValueError(f"a global vector's {gx} numbers after the strategy block: no layout of the clock (3), the "
                         f"summary ({SUM_F}), the camps ({CAMP_F}) and the privileged flag fits")
    return clock, rest - camps, camps, flag


# selfplay --tech-mask: orders the player lacks the tech for (techtree: a building, a tier, an altar; a research at
# its last level or under way; a hero past the limit or one it has) are masked with those it can't pay for
TECH_MASK = os.environ.get("WARCRAFTSIM_TECH_MASK", "0") == "1"
# selfplay --valid-mask: the network masks each hero's orders it can't carry out now (model.FullGameNet "valid":
# an ability not learned or cooling down, no skill point for it, an empty inventory slot); needs inputs 2
VALID_MASK = os.environ.get("WARCRAFTSIM_VALID_MASK", "0") == "1"


# selfplay --neutral: the neutral buildings' wares and the tavern heroes' orders in every network's vocabulary
# (fullgame/neutral.py; model.load extends a checkpoint's and grows its network); 2: no mercenaries (neutral.who_buys)
NEUTRAL = int(os.environ.get("WARCRAFTSIM_NEUTRAL", "0"))
SHOP_IDS = np.array([int.from_bytes(c.encode(), "big") for c in ("ntav", "ngme", "nmer", "nmrk")], np.int64)


CREEP_ARMY, CREEP_FROM = 6, 150.0  # --macros: creep the natural's camp with 6 army units or more, from second 150
EXPAND_PENDING_STEPS = 120  # --macros: an expand order under way this long (the walk, ~30 s): no other (refused: none)
# selfplay --macros: the agent's own orders for what the game spreads over many (fullgame/macros.py: expand)
MACROS = int(os.environ.get("WARCRAFTSIM_MACROS", "0") or 0)  # (its level: 2 adds pick up, macros.LEVELS)


def set_macros(level: int) -> None:
    global MACROS
    MACROS = int(level)
    os.environ["WARCRAFTSIM_MACROS"] = str(MACROS)


# selfplay --spells: the melee heroes' spells the demonstrations never gave (War Stomp, Hex, Banish, Far Sight, Scout:
# fullgame/spells.py) in every network's vocabulary (model.load extends a checkpoint's and grows its network)
SPELLS = int(os.environ.get("WARCRAFTSIM_SPELLS", "0") or 0)


def set_spells(v: int) -> None:
    global SPELLS
    SPELLS = int(v)
    os.environ["WARCRAFTSIM_SPELLS"] = str(SPELLS)


# --macros-off: macro orders the policy may not give (masked), so it learns their low-level orders itself from the lessons
# and rewards (the user, 2026-10-25: diverse play without the army-mix, creep and expand orders' help)
MACROS_OFF = frozenset(x for x in os.environ.get("WARCRAFTSIM_MACROS_OFF", "").split(",") if x)


def set_macros_off(names) -> None:
    global MACROS_OFF
    MACROS_OFF = frozenset(n for n in names if n)
    os.environ["WARCRAFTSIM_MACROS_OFF"] = ",".join(sorted(MACROS_OFF))


def set_neutral(v: int) -> None:
    global NEUTRAL
    NEUTRAL = int(v)
    os.environ["WARCRAFTSIM_NEUTRAL"] = str(NEUTRAL)


# selfplay --shop-items: the race shops' items and the item slots' uses as orders (fullgame/shopitems.py)
SHOP_ITEMS = int(os.environ.get("WARCRAFTSIM_SHOP_ITEMS", "0") or 0)


def set_shop_items(v: int) -> None:
    global SHOP_ITEMS
    SHOP_ITEMS = int(v)
    os.environ["WARCRAFTSIM_SHOP_ITEMS"] = str(SHOP_ITEMS)


# selfplay --full-vocab: every order a player can give (fullgame/fullvocab.py: the units, abilities, morphs, toggles, items
# and neutral wares the demonstrations never gave), after --shop-items' in every network's vocabulary
FULL_VOCAB = int(os.environ.get("WARCRAFTSIM_FULL_VOCAB", "0") or 0)


def set_full_vocab(v: int) -> None:
    global FULL_VOCAB
    FULL_VOCAB = int(v)
    os.environ["WARCRAFTSIM_FULL_VOCAB"] = str(FULL_VOCAB)


def set_obs_full(v: int) -> None:
    """--obs-full: the block at the features' end and the new entity kinds (obsfull.py); 0: the features as before. F
    and A_OBS follow (set_inputs with the inputs as they are)."""
    global OBS_FULL, ACTIVE_F, OBS_FULL_SET
    full = ACTIVE_F == F  # (a run's --features left as all: all again)
    OBS_FULL, OBS_FULL_SET = int(v or 0), True
    os.environ["WARCRAFTSIM_OBS_FULL"] = str(OBS_FULL)
    set_inputs(INPUTS)
    if full:
        ACTIVE_F = F


def set_masks(tech: bool, valid: bool) -> None:
    global TECH_MASK, VALID_MASK
    TECH_MASK, VALID_MASK = bool(tech), bool(valid)
    os.environ["WARCRAFTSIM_TECH_MASK"], os.environ["WARCRAFTSIM_VALID_MASK"] = str(int(TECH_MASK)), str(int(VALID_MASK))


# selfplay --econ-masks 1 (audit 12, fgself-153's real games: undead built a median 6 slaughterhouses in target games and
# 13-20 acolytes with 5 able to mine): (a) a tech building's build order (ECON_TECH: research, casters, siege and air,
# the altar, the shop; not the main barracks, the halls, supply, towers or the human and orc lumber drop-offs) while
# one the player has stands idle (finished with nothing training or researching, under construction, or a worker on
# its way to build one): one more only while every copy is at work; (b) the worker's train order once the player has
# as many as its mines need (worker_cap: alive and in training)
ECON_MASK = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 1 > 0
ECON_TECH = {"human": ("hars", "harm", "hgra", "hbla", "halt", "hvlt"),
             "orc": ("osld", "otto", "obea", "oalt", "ovln"),
             "undead": ("uslh", "ugrv", "utod", "usap", "ubon", "uaod", "utom"),
             "nightelf": ("eaoe", "eaow", "edos", "edob", "eate", "eden")}
# per race: its worker, the buildings that count as a worked mine (human and orc: a hall, built or building; undead: a
# haunted mine; night elves: an entangled mine), the workers per mine (5 fill a mine's gold) and the rest (lumber and
# building): at one base human 18, orc 17 (people's one-base economies: 15-18), night elf 20 (wisps also chop and are
# spent on each building), undead 8 (ghouls chop: 5 on gold and 3 to build)
ECON_WORKERS = {"human": ("hpea", ("htow", "hkee", "hcas"), 5, 13), "orc": ("opeo", ("ogre", "ostr", "ofrt"), 5, 12),
                "undead": ("uaco", ("ugol",), 5, 3), "nightelf": ("ewsp", ("egol",), 5, 15)}


REVIVE_RESERVE = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 2 > 0  # (--econ-masks bit 2: View.step)
# --econ-masks bit 4: night elf's allowance beside its mines' wisps lowered to LEAN_REST: ~8 choppers and 2 to build
# (wisps building are spent; 15 had floated lumber: audit 16, night elf's bank 1,184 on average to the other races'
# 301-509, a median of 24 wisps trained a game, 35 in losses)
NE_LEAN = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 4 > 0
LEAN_REST = {"nightelf": 10}
# --econ-masks bits 8, 16, 32 (View.chores; audit 16 of fgself-155/156's real games against insane):
#   8: a wisp's Detonate only while an enemy summoned unit it sees is within DETONATE_NEAR of one of the player's wisps
#      (it dispels and hurts summons; 3-8 wisps a game had blown up for little)
#  16: repair only while a finished building or machine of the player's is below REPAIR_BELOW of its hit points, or
#      damaged with an enemy unit it sees within UNDER_ATTACK_NEAR (View.repair_ids: play.BCAgent's targets too; human
#      and orc workers had flipped between repair and harvest, 499 flips in a trace, no-op repairs a median of 126 a
#      game). A frame is no target then (no helper builds: the power build)
#  32: human's call to arms (the town bell, a peasant's own) only while an enemy unit it sees is within MILITIA_NEAR of
#      one of its halls; the bell's end and a militia's back to work only while it has militia (the policy rang the
#      bell and its militia idled: in 175 of 207 human games, 2 of 60 won past 12 minutes with 100+ refused orders)
DETONATE_MASK = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 8 > 0
REPAIR_MASK = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 16 > 0
MILITIA_MASK = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 32 > 0
# 128: orc's burrows: battle stations only while an enemy unit it sees is within MILITIA_NEAR of a hall or burrow of its,
#      and play.BCAgent stands a burrow down with peons inside once no enemy it sees has been near it for BURROW_SAFE_STEPS
#      (fgself-163's orc: orders to peons inside burrows 14 -> 95 a game over its training, gold a minute 561 -> 516 with
#      more peons, against insane 88% -> 56%); a peon's own board onto a burrow likewise (audit 19: the mask on battle
#      stations alone left fgself-164's orc 35-42% without a target, its peons still boarding by themselves)
BURROW_MASK = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 128 > 0
BATTLESTATIONS, STANDDOWN, BOARD, BURROW_SAFE_STEPS = 852099, 852113, 852043, 20
ORC_HALLS = tuple(int.from_bytes(c.encode(), "big") for c in ("ogre", "ostr", "ofrt"))
BURROW_T, PEON_T, LOADED_FLAG = int.from_bytes(b"otrb", "big"), int.from_bytes(b"opeo", "big"), 32
DETONATE_NEAR, REPAIR_BELOW, UNDER_ATTACK_NEAR, MILITIA_NEAR = 800.0, 0.7, 900.0, 1500.0
DETONATE, REPAIR = 852145, 852024
# human's militia orders (tested 2026-10-26 in real games, scripts/militia_probe.py): a peasant's own call to arms
# "militia" (immediate) is taken and it walks to a hall and turns militia; "militiaconvert" (the vocabulary's, a target
# order) taken on a hall, refused immediate; the hall's "townbellon" taken; its "townbelloff" taken while the player has
# militia (all of them back, a peasant's own too), refused with none; a militia's "militiaoff" (immediate: its back to
# work button) taken near the hall, 3,500-4,700 away, while the hall trains or upgrades: it walks to the nearest hall and
# turns peasant, back to the harvest it had; "militiaunconvert" (the vocabulary's, a target order) taken on a hall,
# refused on a peasant and immediate; a militia's harvest (a mine) and right-click on a tree refused, on its hall taken
# and nothing done. A militia turns peasant by itself after 45 s, idle.
MILITIA_CONVERT, MILITIA_CALL, MILITIA_OFF, TOWNBELL_ON, TOWNBELL_OFF, MILITIA_UNCONVERT = (
    852071, 852072, 852073, 852082, 852083, 852651)
MILITIA_T, PEASANT_T = int.from_bytes(b"hmil", "big"), int.from_bytes(b"hpea", "big")
# (--econ-masks bit 512, View.gold_workers: a worker's call to arms and a militia's back to work, the agent's orders that
# clear its job in View.assign while the worker goes back to the harvest it had afterwards; a peon's board onto a burrow
# likewise, back at the stand down. Bug finder 13: such a lumber worker read as no job's, and the gold count took every
# unassigned harvester for a gold worker of the mine nearest it (the start's and the engine's are): choppers filled the
# mine's 5. In fgself-271's human games without a target the gold a minute was 269's where no militia went back to work
# (548 and 548), 9-13% under it with 21-80 or more a game (455 -> 412, 402 -> 351); orc's alike with burrows (373 -> 346
# against 553 -> 538), the masked gold orders a minute 3-6 times as many in those games)
BACK_TO_WORK_CALLS = frozenset((852072, 852073))  # (MILITIA_CALL, MILITIA_OFF)
# --econ-masks bit 64 (View.futile, play.BCAgent.commands; audit 17 of fgself-158's undead games against insane: refused
# orders 66 a game to its start's 35, games 17.9 min to 13.3): orders the game refuses, out of the masks, and not sent
# when the unit or its target can't take them (tested 2026-10-27, scripts/undead_probe.py: scripted games, and the
# policy's own real games against insane with each refusal's context):
#  * a harvest at the player's haunted or entangled mines while each has MINE_WORKERS workers on it, or refused a
#    harvest in the last MINE_FULL_STEPS (a haunted mine takes 5 acolytes, the 6th refused at once; damaged, with
#    acolytes restoring it or on their way to it, it takes one while it has 4. In a real game 5 miners went on mining
#    with their current order 0: counted by their orders the mine had room, and 111 harvests were refused in a game)
#  * Death Coil and Holy Light (FUTILE_SPELLS) only while a unit takes it: one of the player's of the kind it heals
#    below full health (undead for Death Coil, the living for Holy Light), not the caster itself, or another player's
#    unit of the other kind that it sees; never a building, a machine, an ancient or a spell immune unit (fgself-158's
#    refusal records: Death Coil on enemy undead 414, own undead at full health 94, the knight itself 39; Holy Light
#    on the paladin itself 166, own units at full health 121, the enemy's living 149)
#  * a burrowed crypt fiend's or a stone gargoyle's orders but its way back (MORPHED; model.prune_allowed: by type),
#    and that way back on the unmorphed form (moves and attacks on burrowed fiends: 635 records, on stone gargoyles 92)
#  * an item's immediate use from an inventory slot: the game refuses the slot's order ("useslot1" on, immediate) for
#    every item tried (dust of appearance, a healing salve; full health or hurt) and takes the item's use (UnitUseItem):
#    play.BCAgent sends that. Masked while no hero of the player's holds a usable item there that needs no target
#    (TARGETED_ITEMS: the town portal scrolls and wards the policy's heroes had tried, 2-11 a game)
FUTILE_MASK = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 64 > 0
DEATH_COIL, HOLY_LIGHT = 852222, 852092
FUTILE_SPELLS = {DEATH_COIL: "undead", HOLY_LIGHT: "living"}  # (the kind of own unit each heals: it hurts the other)
SPELL_CASTERS = {DEATH_COIL: int.from_bytes(b"Udea", "big"), HOLY_LIGHT: int.from_bytes(b"Hpal", "big")}
# heals the game refuses on a unit of the player's at full health (FUTILE_MASK: play.BCAgent._futile; bug finder 14):
# a priest's heal, 852063 (23 refused a human game in fgself-272's last 2,000 training games, 53% of the sampled ones
# on a unit at full health), a moon well's recharge, 852157 (24 a night elf game, 62% on full health: archers and wisps,
# no mana to give; the recharge gives mana too, so only with the mana full or none), a shadow hunter's healing wave,
# 852501 (bug finder 16: 9.1 refused an orc game in fgself-284's first 3,507 training games, 93% of the 3,103 sampled
# ones on a unit of its own at full health, two thirds of them on the shadow hunter itself). Order id -> whether mana
# counts
FULL_HEALTH_FUTILE = {852063: False, 852157: True, 852501: False}
# spells the game refuses on a unit with no mana to take (FUTILE_MASK: play.BCAgent._futile; bug finder 16): a demon
# hunter's mana burn, 852179 (11.1 refused a night elf game in fgself-284's first 3,507 training games, 65% of the 7,703
# sent; 99% of the 2,666 sampled refusals on a unit type without mana: peons 2,821, grunts, footmen, headhunters,
# archers, peasants, wisps, ghouls, militia; 29 on heroes, refused for the hunter's own mana or cooldown). Not sent at a
# unit whose maximum mana is 0 (the harness reads every unit's mana, the enemy's too: the spell lesson's targets)
NO_MANA_FUTILE = frozenset({852179})
# orders the game refuses in the forms the policy sends them (FUTILE_MASK; scripts/order_probe.py --only smart,
# docs/reference/engine-notes.md; bug finder 16): a right-click on a point by a unit (a building's sets its rally
# point; 3.1 refused a game in fgself-284, 6.1 a human game, 5.2 an orc one: idle peasants and peons, 6,395 of the
# sampled ones, none a building's or a hero's: a hero's is left as it was, the probe had a peasant and a footman), and
# the order 851973 in any form (in the vocabulary from the built-in AI's games,
# where units show it as their current order: refused on a point, a building, an own unit, and 6,247 sampled on units
# of every kind in fgself-284's games, ~2.4 a game). Not sent (the right-click on a point: play.BCAgent._futile)
REFUSED_ALWAYS = frozenset({851973})
# (order id, kind) -> {unit type id: the mana its ability costs} for the units' (not heroes') spells (mana_short)
_UNIT_MANA: dict[tuple[int, int], dict[int, float]] = {}


def mana_short(row, oid: int, kind: int) -> bool:
    """FUTILE_MASK (play.BCAgent._futile; bug finder 16): whether unit row `row`, a unit of the player's but no hero, has
    less mana than order `oid`'s ability costs it (fullvocab.entry: the game's AbilityData, a unit ability's one level),
    which the game refuses. --valid-mask checks a unit ability's mana only for --full-vocab's added orders (fullvocab.
    valid_needs; a hero's every spell by its slot, level and cooldown): the older vocabulary's unit spells went out with
    none: a priest's heal (5 mana; 1 s cooldown, not known here) refused 4.3 a human game in fgself-284, 95% of the
    5,294 sampled ones on a hurt unit of its own (its autocast, on from the start, spends the mana); a druid of the claw's
    roar (100) 6.2 a night elf game; a banshee's curse, a druid of the talon's faerie fire. False when not known."""
    if int(row[C_FLAGS]) & HERO:
        return False
    got = _UNIT_MANA.get((oid, kind))
    if got is None:
        got = {}
        try:  # (the game's tables: a cache file; none on a machine without it, then nothing is checked)
            e = _mod("fullvocab").entry(oid, kind)
            if e is not None and e.what in ("spell", "ability"):
                got = {int.from_bytes(t.encode("latin-1"), "big"): float(m) for t, m in e.mana.items() if m > 0}
        except Exception:  # noqa: BLE001
            got = {}
        _UNIT_MANA[(oid, kind)] = got
    need = got.get(int(row[C_TYPE]))
    return need is not None and row[C_MANA] < need
SPELL_IMMUNE = tuple(int.from_bytes(c.encode(), "big") for c in ("edry", "hspt", "efdr", "ubsp"))
MINE_WORKERS, MINE_NEAR = 5, 350.0  # (a haunted or entangled mine's workers at most; how near they work it)
MINE_FULL_STEPS = 60  # (a mine that refused a harvest: full for 30 s)
MINED_MINES = {"undead": int.from_bytes(b"ugol", "big"), "nightelf": int.from_bytes(b"egol", "big")}
# a morphed form whose orders the game refuses but its way back (immediate), and the unmorphed form refusing that one
MORPHED = {"ucrm": ("ucry", 852534), "ugrm": ("ugar", 852207)}  # (unburrow; unstoneform)
USESLOT = 852008
# items whose use needs a target (a unit or a point): town portal, staff of teleportation, sentry and other wards,
# sacrificial skull, the staffs and wands cast on something, the tiny buildings, ritual dagger
TARGETED_ITEMS = frozenset(int.from_bytes(c.encode(), "big") for c in (
    "stwp", "stel", "wswd", "wshs", "wlsd", "wcyc", "wneg", "wneu", "will", "skul", "ssil", "spre", "sneg", "infs",
    "ritd", "tgrh", "tcas", "tbak", "tbar", "tbsm", "tfar", "tlum", "tsct", "tsot", "woms"))
# (bug finder 13: an item that needs a target, used without one, is answered ok by the game and does nothing, and the
# policy used it again and again: the wand of mana stealing (Aste, a unit target: a creep drop) 20,613 uses in 1,146
# games of fgself-252..271 against 416 wands gone (2 charges), one held 900 steps and used every step; the healing salve
# (AIrl, a unit target, 500 range: SELF_TARGET_ITEMS) 204,733 uses in 1,772 games against 751 salves gone (3 charges),
# ~115 a game; every other item's uses are 0.8-2.7 its losses, its charges. The salve takes its holder: its immediate use
# goes out as its use on the hero itself)
SELF_TARGET_ITEMS = frozenset(int.from_bytes(c.encode(), "big") for c in ("hslv",))


# --econ-masks bit 256 (play.BCAgent.commands; 2026-11-23, the user saw undead's first ghoul flip between "move (point)"
# and "smart (tree)" every step in the replays: 40-67 moves in the first 240 steps of most undead target games against
# the built-in AI since fgself-236): a right-click on a tree ("smart (tree)", the tree order fgself-236's policy gives a
# free ghoul) by a unit that harvests lumber (LUMBER_TYPES) is sent as the harvest order. The game shows a right-clicked
# harvester's current order as "smart" for its whole first trip (a peasant, a peon and a ghoul 12-15 s, until the first
# load is in; a wisp for as long as it stays at the tree), and "harvest" at once after the harvest order (the same
# lumber either way: scripts/ghoul_probe.py --engine). "smart" is none of HARVESTING, so the unit was no harvester to
# `redundant` (its repeated tree orders went out, each to the tree nearest another sampled point), and the policy
# answers that state with a move: the ghoul sent to the trees and reading "smart" got "move (point)" with 0.86-0.93 in
# a target game (0.1-0.5 without one, beside "harvest (tree)"), which clears what the view says it harvests, and the
# ghoul then free got "smart (tree)" again with 0.92-0.97. Reading "harvest" the same policy mostly leaves it alone.
# In 3 target games of 240 steps (fgself-236's averaged weights against insane): 61-76 moves and 40-60 lumber without
# the bit, 23-27 moves and 100 lumber with it (2 games without a target: 0 and 8 moves, 160 and 120 lumber). What
# stays: in a target game's first ~80 s the policy also moves a ghoul away that reads "harvest" (0.1-0.8 a step from
# ~20 s on, none after ~80 s; with the strategy block zeroed 0.01), and sends it back at once
TREE_HARVEST = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 256 > 0
LUMBER_TYPES = frozenset(int.from_bytes(c.encode(), "big") for c in ("hpea", "opeo", "ugho", "ewsp"))


def tree_order(order: int, unit_type: int) -> int:
    """The order sent for an order class on a tree (kind TREE) given by a unit of `unit_type`: with TREE_HARVEST a
    lumber harvester's right-click as the harvest order; else `order` itself."""
    return HARVEST if TREE_HARVEST and order == SMART and unit_type in LUMBER_TYPES else order


def item_use_now(item: int, hero: np.ndarray) -> bool:
    """FUTILE_MASK: whether the item (its type id: 0 none) in a hero's slot has a use the game takes now without a
    target (play.BCAgent sends it as the item's use, protocol.UseItem): usable (herodata.item_table), not one of
    TARGETED_ITEMS. (--shop-items: as shopitems.use_ok, which knows what each of its items takes.)"""
    if SHOP_ITEMS:
        return _mod("shopitems").use_ok(item, IMMEDIATE, hero)
    if not item or item in TARGETED_ITEMS:
        return False
    return bool(_mod("herodata").item_table().get(item, (0, 0, 0, 0))[0])
HUMAN_HALLS = tuple(int.from_bytes(c.encode(), "big") for c in ("htow", "hkee", "hcas"))
REPAIR_MACHINES = frozenset(int.from_bytes(c.encode(), "big") for c in ("hgyr", "hmtt", "hrtt", "ocat", "ebal", "umtw"))
WISP_T = int.from_bytes(b"ewsp", "big")


# --econ-masks bit 512 (View.gold_workers, View.gold_full, play.BCAgent.commands; docs/proposals/weakness-analysis-
# 2026-11-28.md, section 1: human and orc stacked 7-12 workers on one gold mine, more than 5 on it in 77% / 87% of the
# captured no-target states, while one mine gives ~500 gold a minute whatever the workers and lumber got ~1 of them; the
# oversaturation lesson had cost 17.6 points, so a rule of the agent's, no labels): for human and orc, a gold harvest
# (the harvest order on a unit, or a worker's right-click on a gold mine) on a mine with GOLD_FULL gold workers already,
# GOLD_SATURATED while one of those walks to it from GOLD_WALK_FAR or farther (teacher.SATURATED: 5 mine, one walking),
# is not sent: the worker harvests the tree nearest that mine's hall instead (one on lumber already: nothing sent). The
# harvest order class is masked while every mine a hall of the player's works (GOLD_HALL_NEAR) is full. A mine's gold
# workers as the view sees them: a worker hidden in it, and one in a harvest cycle (harvest, resumeharvesting,
# returnresources; a right-click too once the agent sent it to gold) that the view has on gold (View.assign "gold", or
# nothing: the melee start's and the engine's, as features.redundant counts those) whose mine it is (View.mine_of, else
# the plain mine nearest it within GOLD_MINE_NEAR). The computer slot's engine puts idle and newly trained workers to
# work by itself (docs/reference/engine-notes.md, "What a computer slot does by itself": 92 new workers sent to the mine
# at once and 58 later in 18 games, none ordered by the policy): a worker with no assignment that starts a harvest or a
# right-click with no order of the agent's the step before is the engine's (View.auto_gold), and one past its mine's
# count goes to the trees too within AUTO_GOLD_STEPS (play.BCAgent._gold_guard; the newest first). Other races, and the
# bit off: as before
GOLD_CAP = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 512 > 0
# --econ-masks bits 1024 and 2048 (herorules.py; docs/proposals/weakness-analysis-2026-11-28.md, section 2: the policy's
# heroes died 1.6 times a game, 53% with a town portal unused, 38% far from their army, a quarter of those to creeps): 1024
# a hurt hero in a lost fight away from home reads its town portal to its nearest hall (HERO_ESCAPE: play.BCAgent.commands,
# herorules.escapes), 2048 a hero's attack into a creep camp its group is not teacher.CREEP_MARGIN times stronger than is
# not sent (CAMP_MASK: View.step's herorules.CreepMemory, play.BCAgent._into_camp). Rules of the agent's, no labels
HERO_ESCAPE = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 1024 > 0
CAMP_MASK = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 2048 > 0
# --econ-masks bit 4096 (with 1024): the escape later, below herorules.ESCAPE_HP_LATE of the hero's hit points instead of
# ESCAPE_HP (the user: the town portal's cast makes the hero immune, so it need only start before the death; 272's
# escapes: 9 deaths within 5.5 s of ~2,400)
ESCAPE_LATE = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 4096 > 0
# --econ-masks bit 8192 (shopitems.buy_masked; docs/proposals/items-analysis-2026-11-29.md, proposal 1: a purchase is a
# committed walk, a median 25 s to the merchant, and the hero died within 30 s after 16-24% of them): a hero's buy only
# with a shop that sells it within shopitems.BUY_NEAR, no dust before an enemy that can turn invisible is seen, no tome
# of retraining, no second town portal or dust held, and with 1024 no town portal sold (BUY_MASK: View.buy_masks in the
# network's mask, play.BCAgent for the hero given the order; fullvocab.Checks.mask and play.BCAgent._full the sale)
BUY_MASK = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 8192 > 0
# --econ-masks bit 16384 (with 2048; docs/proposals/creeping-analysis-2026-11-29.md, finding 7 and proposal 3): bit 2048's
# camp test also on a hero's move and right-click on a point or unit (one's own, a neutral one, a remembered enemy's
# place) and on its buy at a shop (play.BCAgent._into_camp): of 492 hero deaths to creeps without a target, 412 were to the
# goblin merchant's guard (berserkers, an ogre mauler), the hero alone ~7,800 from its hall: shopping trips, which the
# attack test never saw. Not sent, counted (hero_camp_masked_moves, hero_camp_masked_buys)
CAMP_MOVES = int(os.environ.get("WARCRAFTSIM_ECON_MASK", "0") or 0) & 18432 == 18432
GOLD_CAP_WORKERS = {"human": int.from_bytes(b"hpea", "big"), "orc": int.from_bytes(b"opeo", "big")}
GOLD_CAP_HALLS = {r: tuple(int.from_bytes(c.encode(), "big") for c in ECON_WORKERS[r][1]) for r in GOLD_CAP_WORKERS}
GOLD_FULL, GOLD_SATURATED = MINE_WORKERS, 6  # (the second: teacher.SATURATED's, tests/unit/test_gold_cap.py)
GOLD_WALK_FAR = 1000.0  # (a mine's gold worker this far from it walks there from elsewhere: the hall is ~780 from its mine
# on Echo Isles, and 95% of the captured human and orc gold workers were within 1,075 of theirs)
GOLD_MINE_NEAR = 1500.0  # (an unassigned harvester counts on the plain gold mine nearest it within this)
GOLD_HALL_NEAR = 1200.0  # (a hall of the player's, finished or a frame, this near a mine works it: its trees the lumber's)
AUTO_GOLD_STEPS = 6  # (an engine-sent worker past its mine's count: sent to the trees within 3 s of its start)
_GOLD_CYCLE = frozenset(HARVESTING)


def gold_full_at(n: int, n_far: int) -> bool:
    """--econ-masks bit 512: a mine with n gold workers (n_far of them GOLD_WALK_FAR or farther from it) takes no more."""
    return n >= GOLD_SATURATED or (n >= GOLD_FULL and not n_far)


class GoldCount:
    """--econ-masks bit 512: a step's gold workers at the plain gold mines (View.gold_workers). `mines`: mine id -> (x, y);
    `on`: mine -> its gold workers' ids; `far`: mine -> those GOLD_WALK_FAR or farther from it; `hall`: mine -> the
    position of the player's hall nearest it within GOLD_HALL_NEAR, or None; `of`: worker -> its mine; `hidden`: the
    workers inside a mine; `pos`: worker -> (x, y)."""
    __slots__ = ("rows", "mines", "on", "far", "hall", "of", "hidden", "pos")

    def __init__(self, rows, mines, on, far, hall, of, hidden, pos):
        self.rows, self.mines, self.on, self.far, self.hall = rows, mines, on, far, hall
        self.of, self.hidden, self.pos = of, hidden, pos

    def full(self, mine: int, unit: int | None = None, extra: int = 0) -> bool:
        """Whether `mine` takes no more gold workers: its own but `unit` (the one ordered there), and `extra` more sent
        this step. Not a plain mine of the step's rows (no count): False."""
        ws = self.on.get(mine)
        if ws is None:
            return False
        n = len(ws) - ws.count(unit) + extra if unit is not None else len(ws) + extra
        far = self.far[mine]
        return gold_full_at(n, len(far) - (unit in far))


def set_econ_masks(v) -> None:
    """--econ-masks: bit 1 the economy masks (ECON_MASK), bit 2 the revival's reserve (REVIVE_RESERVE: a dead hero the
    altar would take now keeps its revival's gold from the player's other paid orders, View.step), bit 4 night elf's
    lower worker allowance (NE_LEAN), bits 8, 16, 32 the Detonate, repair and call to arms masks (View.chores), bit 64
    the orders the game refuses (FUTILE_MASK: View.futile; model.prune_allowed's morphed forms), bit 256 a harvester's
    right-click on a tree sent as the harvest order (TREE_HARVEST: play.BCAgent.commands), bit 512 human's and orc's
    gold mines take 5 (GOLD_CAP: View.gold_full, play.BCAgent.commands), bit 1024 a town portal escape (HERO_ESCAPE: a
    hero below 35% of its hit points and falling, in a fight it is losing by the strength of what it sees within 900,
    away from its halls, reads its town portal to the nearest hall: herorules.escapes, play.BCAgent._escapes), bit 2048
    no lone hero into a stronger creep camp (CAMP_MASK: a hero's attack within 600 of a camp its group is not twice as
    strong as, or stronger than the hero alone, is not sent: herorules.camp_blocked, play.BCAgent._into_camp), bit 4096
    with 1024 the escape below 15% of the hero's hit points instead of 35% (ESCAPE_LATE: herorules.ESCAPE_HP_LATE; the
    portal's cast makes the hero immune), bit 8192 no detours, no futile buys (BUY_MASK: a hero's item bought only with a
    shop that sells it within shopitems.BUY_NEAR of it, no dust of appearance before the player has seen an enemy unit
    that can turn invisible, never the tome of retraining, no second town portal or dust held, and with bit 1024 no town
    portal sold: View.buy_masks, play.BCAgent.commands, fullvocab.Checks.mask), bit 16384 with 2048 the camp test also on
    a hero's moves, right-clicks and buys (CAMP_MOVES: play.BCAgent._into_camp). All races."""
    global ECON_MASK, REVIVE_RESERVE, NE_LEAN, DETONATE_MASK, REPAIR_MASK, MILITIA_MASK, FUTILE_MASK, BURROW_MASK
    global TREE_HARVEST, GOLD_CAP, HERO_ESCAPE, CAMP_MASK, ESCAPE_LATE, BUY_MASK, CAMP_MOVES
    v = int(v or 0)
    HERO_ESCAPE, CAMP_MASK, ESCAPE_LATE = bool(v & 1024), bool(v & 2048), bool(v & 4096)
    BUY_MASK = bool(v & 8192)
    CAMP_MOVES = CAMP_MASK and bool(v & 16384)
    GOLD_CAP = bool(v & 512)
    TREE_HARVEST = bool(v & 256)
    BURROW_MASK = bool(v & 128)  # (bit 128: orc's burrows, View.chores and play.BCAgent)
    ECON_MASK, REVIVE_RESERVE, NE_LEAN = bool(v & 1), bool(v & 2), bool(v & 4)
    DETONATE_MASK, REPAIR_MASK, MILITIA_MASK, FUTILE_MASK = bool(v & 8), bool(v & 16), bool(v & 32), bool(v & 64)
    os.environ["WARCRAFTSIM_ECON_MASK"] = str(v)


# selfplay --order-masks (fullgame/ordermasks.py; bug finder 10's refusals of fgself-224/225): orders the game
# refuses and nothing masked. Bit 1: a unit-target spell's or ability's pointer only on the entities its AbilityData
# targs1 lets it take (side, the caster itself, a building, air or ground, a hero, a machine, an ancient), and the
# order only while one in view does (model.FullGameNet "omask", from the entities' features: acting and the update
# alike). Bit 2: a toggle against its state (View.toggles: immolation, mana shield on while on, off while off, from
# obs-full's buff events; the robo-goblin's morph and its way back by form, model.load). Bit 4 (with --valid-mask): a
# skill learned only by a hero type that has it (herodata.order_needs: an unknown type, a hexed hero's critter, a
# summoned clockwerk goblin learned anything). 0: none, everything as before
# Bits 8 and 16 (bug finder 11, 2026-11-23; play.BCAgent.commands alone: no mask in the network, the order is not
# sent, "what it did" as the agent's other checks). Bit 8, REPEAT_ORDERS: an attack-move or a move for a unit that
# reads that order already, to within REPEAT_NEAR of the point its last order of that kind went to. The game starts a
# unit's swing over at every new attack-move: attack-moved again every step (0.5 s) at an enemy barracks, a footman,
# an archer and a crypt fiend dealt no damage at all in 30 s, a death knight 30% of what one attack-move deals, an
# archmage 49%, a grunt 73%, a mountain king 81%, a far seer 89%, a rifleman all of it; every second step 72-100%
# (scripts/order_probe.py --only balanced; docs/reference/engine-notes.md); a move given again every step walked
# ~10% slower.
# The policy picks every unit's order every step: in target games with an expansion the camp lesson's heroes are
# attack-moved at the natural's camp every step for 50-300 s (110-155 repeats a side-game in fgself-241/249/250's
# replays, 264 of a probe game's 532 attack-moves, 152 with a creep in reach; ~1 a game without a target). The
# --macros creep order had this guard ("not again to a unit attack-moving already"); --macros-off creep lost it.
# Bit 16, EDGE_ORDERS: a building aimed outside the map (MAP_BOUNDS and EDGE_MARGIN). The point bins were grown from
# the duel maps' 128 to Echo Isles' 352 (scripts/grow_bins.py) and the old range's top edge bin, where everything
# farther north was clamped, kept its share: y = the start's + 3048, 1,100 above Echo Isles' camera bound. A third
# of the base policy's ziggurats are aimed there (no blight within the harness's reach: refused, undead's second
# most refused order, 13-17 a game, after taking its cost from the step's budget and its kind's one build a step).
# (2-16% of every policy's attack-moves, moves and patrols go to that bin too, 22-240 a side-game: the unit walks
# ~1,700 north of its base to the map's edge and stands. Those the game takes and the policy has learned what they
# do: dropped, a probe game's policy asked 405 times for what it had sent ~50 times. Left as they are)
ORDER_MASKS = int(os.environ.get("WARCRAFTSIM_ORDER_MASKS", "0") or 0)
REPEAT_ORDERS, EDGE_ORDERS = 8, 16  # (ORDER_MASKS' bits)
# Bit 32, QUICK_CANCELS (bug finder 14, 2026-11-28; play.BCAgent.commands alone, off by default): a building's cancel
# within QUICK_CANCEL_STEPS of a train, research or tier of its the game took is not sent. The policy trains and cancels
# at one building in a loop, a cancel 1-3 steps after each train, so the unit never starts: 15 of 57 recorded games of
# fgself-267..272 (replays' commands) had such loops, most at undead's crypt (a crypt fiend trained and cancelled 305
# times in one of 270's games, 80 in one of 272's) and at the halls from the first step (an acolyte 26 times, a peon 15:
# no worker for the first 13-26 s). The agent's own tier path cancels the queue itself and is not held
QUICK_CANCELS, QUICK_CANCEL_STEPS = 32, 10
REPEAT_NEAR = 256.0  # (world units: ~5 point bins, the policy's own scatter around one place)
EDGE_MARGIN = 512.0  # (the playable area past the camera's bounds)
# the map's camera bounds (x0, y0, x1, y1; map_bounds), None: unknown, no order is outside
MAP_BOUNDS: tuple[float, float, float, float] | None = None


def set_order_masks(v) -> None:
    global ORDER_MASKS
    ORDER_MASKS = int(v or 0)
    os.environ["WARCRAFTSIM_ORDER_MASKS"] = str(ORDER_MASKS)


def map_bounds(path) -> tuple[float, float, float, float]:
    """A map's camera bounds as (x0, y0, x1, y1), for set_bounds."""
    from ..data.mpq import MpqArchive
    from ..data.w3i import parse_w3i

    with MpqArchive(path) as m:
        info = parse_w3i(m.read("war3map.w3i"))
    xs, ys = info.camera_bounds[0::2], info.camera_bounds[1::2]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def set_bounds(b) -> None:
    """The map's camera bounds (map_bounds; None: unknown), for --order-masks bit 16; from the environment too
    (processes started anew)."""
    global MAP_BOUNDS
    MAP_BOUNDS = tuple(float(v) for v in b) if b else None
    if MAP_BOUNDS is None:
        os.environ.pop("WARCRAFTSIM_MAP_BOUNDS", None)
    else:
        os.environ["WARCRAFTSIM_MAP_BOUNDS"] = ",".join(str(v) for v in MAP_BOUNDS)


if os.environ.get("WARCRAFTSIM_MAP_BOUNDS"):
    set_bounds([float(v) for v in os.environ["WARCRAFTSIM_MAP_BOUNDS"].split(",")])


def outside_map(x: float, y: float) -> bool:
    """Whether a point lies outside the map (its camera bounds and EDGE_MARGIN around them); False without bounds."""
    b = MAP_BOUNDS
    return b is not None and not (b[0] - EDGE_MARGIN <= x <= b[2] + EDGE_MARGIN and b[1] - EDGE_MARGIN <= y <= b[3] + EDGE_MARGIN)


_KINDS: dict | None = None


def _kinds() -> dict:
    """herodata.unit_kinds (undead, mechanical, ancient) and SPELL_IMMUNE as isin's sorted codes, once."""
    global _KINDS
    got = _KINDS
    if got is None:  # (made whole, then published: an actor's game threads share it, and one had been able to get it
        got = {k: codes(v) for k, v in _mod("herodata").unit_kinds().items()}  # without "immune" yet)
        got["immune"] = codes(SPELL_IMMUNE)
        _KINDS = got
    return got


def spell_targets(order: int, rows: np.ndarray, player: int) -> np.ndarray:
    """FUTILE_MASK: per row, whether `player`'s spell `order` (FUTILE_SPELLS: Death Coil, Holy Light) takes that unit
    as its target: a unit of the player's of the kind it heals below full health, or another player's unit of the other
    kind that the player sees; no building, machine, ancient, spell immune unit (Death Coil and Holy Light: "organic,
    nonancient" in AbilityData.slk) or dead one. The caster itself is one too here (a spell refuses it: the caller's)."""
    k = _kinds()
    typ, fl = rows[:, C_TYPE], rows[:, C_FLAGS]
    undead = isin(typ, k["undead"])
    healed = undead if FUTILE_SPELLS[order] == "undead" else ~undead
    own = rows[:, C_OWNER] == player
    ok = (fl & (DEAD | STRUCTURE) == 0) & ~isin(typ, k["mechanical"]) & ~isin(typ, k["ancient"])
    mine = own & healed & (rows[:, C_HP] < rows[:, C_MAXHP])
    other = ~own & ~healed & ((rows[:, C_VIS] >> player) & 1 == 1) & ~isin(typ, k["immune"])
    return ok & (mine | other)


def mine_workers(rows: np.ndarray, mine: np.ndarray) -> np.ndarray:
    """The rows of the workers (of `rows`, a player's living units) working the mine row `mine`: within MINE_NEAR of it,
    harvesting (or a right-click, as a wisp's shows) or inside it (play.BCAgent._miner_ids, View.futile)."""
    w = rows[rows[:, C_FLAGS] & WORKER > 0]
    near = np.hypot(w[:, C_X] - mine[C_X], w[:, C_Y] - mine[C_Y]) < MINE_NEAR
    working = isin(w[:, C_ORDER], _MINING) | (w[:, C_FLAGS] & HIDDEN_FLAG > 0)
    return w[near & working]


def worker_cap(race: str, mines: int) -> int:
    """The most workers --econ-masks lets `race` have with `mines` worked mines (ECON_WORKERS; bit 4: LEAN_REST)."""
    _, _, per, rest = ECON_WORKERS[race]
    if NE_LEAN:
        rest = LEAN_REST.get(race, rest)
    return per * max(int(mines), 0) + rest


# --inputs-summary (View.summary): the towers that defend, those that attack (heuristic.TOWERS_ATTACK without the orc
# burrow, a farm that shoots only with peons inside, and the neutral ones): human guard, cannon and arcane towers, orc
# watch towers, undead spirit and nerubian towers (the ziggurat's upgrades: a plain ziggurat is a farm that does not
# shoot, nor a human scout tower), night elf ancient protectors. And the halls (the enemy's main: the one it knows
# nearest the enemy's start); the ghoul, a lumber harvester without the worker flag (UNIT_TYPE_PEON: 0 of 28,569 ghoul
# rows of an undead demonstration had it)
SUM_TOWERS = frozenset(int.from_bytes(c.encode(), "big") for c in ("hgtw", "hctw", "hatw", "owtw", "uzg1", "uzg2", "etrp"))
SUM_HALLS = frozenset(int.from_bytes(c.encode(), "big") for c in (
    "htow", "hkee", "hcas", "ogre", "ostr", "ofrt", "unpl", "unp1", "unp2", "etol", "etoa", "etoe"))
SUM_FORT_SET, SUM_MINE_SET = SUM_TOWERS | SUM_HALLS, frozenset(GOLD_MINES)
SUM_PICK = codes(SUM_FORT_SET | SUM_MINE_SET)  # (the rows View.summary reads, with the flying units)
GHOUL_T = int.from_bytes(b"ugho", "big")
FLYING = 2048  # (UnitFlags.FLYING)
_SUM_TABLES: tuple | None = None


def summary_tables() -> tuple[dict, frozenset]:
    """--inputs-summary: each unit type's cost (gold + lumber; objects.unit_table, the game's own tables) and the types
    that hit air (objects.air_hitters, and teacher.ANTI_AIR's: the crypt fiend's web brings air down) -> (type id ->
    cost, those type ids). Read once a process."""
    global _SUM_TABLES
    if _SUM_TABLES is None:
        from ..data.objects import air_hitters, unit_table
        cost = {int.from_bytes(c.encode(), "big"): u.gold + u.lumber for c, u in unit_table().items() if len(c) == 4}
        anti = {u for us in _mod("teacher").ANTI_AIR.values() for u in us}
        _SUM_TABLES = (cost, frozenset(int.from_bytes(c.encode(), "big") for c in air_hitters() | anti))
    return _SUM_TABLES
# the global vector's strategy block (strategy conditioning, fullgame/strategy.py: the policy's target strategy,
# zeros for none), between what the player knows and the privileged block; 0: none (a run's networks all
# have it or none: set_z from the run's network)
ZDIM = int(os.environ.get("WARCRAFTSIM_Z", 0))


def set_z(n: int) -> None:
    global ZDIM
    ZDIM = int(n)
    os.environ["WARCRAFTSIM_Z"] = str(ZDIM)  # (processes started anew: videos)
# the global vector's privileged block (the value head alone reads it, model.FullGameNet.value; AlphaStar's
# value with the opponent's information was its largest RL ablation: 82% against 22%): the opponent's gold,
# lumber, food used and cap, upkeep; then for each side (own, enemy), all its units seen or not: workers,
# army units, buildings, heroes, the heroes' levels, the army's hit points and maximum, its centre (x mirrored, y)
PRIV = 5 + 2 * 9
# --belief (selfplay; the robotics note of 2026-12-01, idea 4: privileged labels, not privileged actions): an auxiliary
# head on the policy's context predicts the privileged block's hidden part, the opponent's gold, lumber, food used and
# cap, upkeep (0-4) and its side's units (14-22: workers, army, buildings, heroes, their levels, the army's hit points
# and maximum, its centre); the own side's (5-13) the player sees. The head's outputs: BELIEF (0: none). A run with it
# gives every network it loads the head (model.adapt_config: new weights); a network trained with it keeps it
BELIEF_SLICES = ((0, 5), (5 + 9, 5 + 18))
BELIEF_N = sum(b - a for a, b in BELIEF_SLICES)
BELIEF = 0


def set_belief(on) -> None:
    global BELIEF
    BELIEF = BELIEF_N if on else 0
# (selfplay --value-tax) and after it the game's taxes, for the value alone: the share of its income the opponent loses
# and the share it loses itself (View.tax; < 0 a bonus, 0 untaxed and in evaluation games); 0: none
VTAX = int(os.environ.get("WARCRAFTSIM_VALUE_TAX", 0))


def set_value_tax(mode: int) -> None:
    global VTAX
    VTAX = 2 if int(mode or 0) else 0
    os.environ["WARCRAFTSIM_VALUE_TAX"] = str(VTAX)  # (processes started anew)


HERO = 1
TYPE_CODE = 0x1000000  # order ids at or above this are unit / building / upgrade codes
# events: a building's production (a = the building)
TRAIN_START, TRAIN_FINISH, TRAIN_CANCEL = 5, 6, 7
PRODUCTION_START = {5, 8, 11}  # train, research, upgrade started
PRODUCTION_END = {6, 7, 9, 10, 12, 13}  # finished or cancelled


def load_game(path: str | Path) -> dict:
    z = np.load(path)
    out = {k: z[k] for k in z.files if k != "meta"}
    out["meta"] = json.loads(str(z["meta"]))
    return out


def _step_slices(col: np.ndarray, steps: int) -> np.ndarray:
    """[steps + 1] boundaries of each step's rows (rows are in step order)."""
    return np.searchsorted(col, np.arange(steps + 1), side="left")


def is_hero_code(code: str) -> bool:
    """A hero's unit code (an altar's or a tavern's: "Hpal", "Npbm"; not research, "Rhde")."""
    return len(code) == 4 and code[0].isupper() and code[0] != "R" and code[1:].islower()


def hero_classes(vocab: dict) -> np.ndarray:
    """The order classes that make a hero: trained at an altar (immediate) or hired at a tavern (unit target)."""
    return np.asarray([c for c, (o, k) in enumerate(vocab["orders"], start=1)
                       if o >= TYPE_CODE and k in (IMMEDIATE, UNIT) and is_hero_code(rawcode(o))], np.int64)


def first_hero_free(costs: np.ndarray, vocab: dict) -> np.ndarray:
    """`costs` with the heroes' gold and lumber 0: a player's first hero costs only its food (1.29: the hero token,
    bj_MELEE_STARTING_HERO_TOKENS; tested at the altar and the tavern, 2026-10-21. Before, the mask held a first
    hero back until 425 gold and 100 lumber)."""
    c = np.array(costs, copy=True)
    c[hero_classes(vocab), :2] = 0
    return c


REVIVE = (0.4, 0.1, 4.0, 700)  # MiscGame: ReviveBaseFactor, ReviveLevelFactor, ReviveMaxFactor, HeroMaxReviveCostGold


def revive_gold(gold: int, level: int) -> int:
    """A dead hero's revival's gold, from its own gold cost (the map's) and level: the cost times 0.4 + 0.1 per level
    past the first (at most 4 times it, and 700), whole gold, then to the nearest 5, as the game takes it (tested in
    the game, scripts/revive_probe.py, 2026-10-26: real game 170 / 210 / 255 / 340 at levels 1 / 2 / 3 / 5; echofast2,
    212 gold heroes, 85 / 105 / 125 / 170. The mask's 84 at level 1 had let the order through at 84 gold: 126 of 622
    refused revivals in fgself-155's refusals at exactly 84, ~20% at the mask's rounded-down prices)."""
    base, per, most, cap = REVIVE
    g = min(int(gold * (base + per * max(int(level) - 1, 0))), int(gold * most), cap)
    return 5 * ((g + 2) // 5)


def revive_costs(enc: "Encoder", rows: np.ndarray, player: int, dead: np.ndarray | None = None) -> np.ndarray:
    """The encoder's costs with each dead hero's order (an altar's, the one that trained it; a tavern hero's hire) at
    its revival's (revive_gold: its gold times 0.4 + 0.1 per level past the first, to the nearest 5), no lumber; the costs
    as they are when no hero of the player is dead (the mask had held a dead hero's revival back for good, the audit
    of 2026-10-22). `dead`: the player's dead heroes' rows, when the caller has them."""
    mine = (rows[(rows[:, C_OWNER] == player) & (rows[:, C_FLAGS] & HERO > 0) & (rows[:, C_FLAGS] & DEAD > 0)]
            if dead is None else dead)
    return _revive(enc, mine[:, [C_TYPE, C_HLEVEL]].tolist() if len(mine) else [])


def _revive(enc: "Encoder", dead: list) -> np.ndarray:
    """revive_costs from the dead heroes' [type, level]s (View.step's: featnative.side's, or their rows')."""
    if not dead:
        return enc.costs
    c = np.array(enc.costs, copy=True)
    for t, lvl in dead:
        k = enc.order_index.get((int(t), IMMEDIATE)) or enc.order_index.get((int(t), UNIT))
        if k is not None:
            c[k, 0] = revive_gold(int(enc.costs[k][0]), lvl)
            c[k, 1] = 0
    return c


def affordable(costs: np.ndarray, gold: int, lumber: int, fu: int, fc: int, reserve=None, also=None,
               more=()) -> np.ndarray:
    """[n_orders + 1] bool: the order classes the player can pay for (row 0, no order: always). `reserve`
    (order class, gold, lumber), --z-build: what the target's next item needs is kept from the others
    (the item itself as before; free orders stay). `also`: another one kept (a tavern hero's hire on its way); `more`:
    others (a dead hero's revival, --econ-masks bit 2)."""
    c = costs
    fc = min(fc, FOOD_MAX)  # (the game's ceiling: farms past it give nothing; at 100 every unit was refused; audit 4)
    avail = (c[:, 0] <= gold) & (c[:, 1] <= lumber) & ((c[:, 2] == 0) | (fu + c[:, 2] <= fc))
    kept = [r for r in (reserve, also, *more) if r is not None]
    if kept:
        rg, rl = sum(r[1] for r in kept), sum(r[2] for r in kept)
        keep = {r[0]: avail[r[0]] for r in kept}
        avail &= ((c[:, 0] <= max(0, gold - rg)) & (c[:, 1] <= max(0, lumber - rl))) | (c[:, :2].sum(1) == 0)
        for k, v in keep.items():
            avail[k] = v
    avail[0] = True
    return avail


def relabel(order: int, kind: int, target_known: bool, target_is_tree: bool) -> tuple[int, int] | None:
    """A recorded order as (order id, kind) of the vocabulary, None: not a decision to learn."""
    if order in DROPPED_ORDERS:
        return None
    if order == AIMOVE:
        order = MOVE
    if kind == 2:
        if target_known:
            return order, UNIT
        if target_is_tree:
            return order, TREE
        return None  # an item or a unit this player didn't see
    return order, {0: IMMEDIATE, 1: POINT, 3: SKILL}[kind]


def build_vocab(paths: list[str | Path], min_count: int = 5) -> dict:
    """Unit types, current orders, order classes and upgrades seen in the games."""
    types, cur, orders, upgrades = Counter(), Counter(), Counter(), Counter()
    names: dict[int, str] = {}
    for p in paths:
        g = load_game(p)
        if not names:  # the game's order ids by name (the same in every game)
            names = {int(v): k for k, v in (g["meta"].get("order_names") or {}).items()}
        u = g["units"]
        types.update(u[:, C_TYPE].tolist())
        cur.update(u[u[:, C_ORDER] != 0, C_ORDER].tolist())
        trees = set(g["trees"][:, 0].tolist())
        ids = set(u[:, C_ID].tolist())
        for r in g["orders"]:
            lab = relabel(int(r[2]), int(r[3]), int(r[6]) in ids, int(r[6]) in trees)
            if lab is not None:
                orders[lab] += 1
        ev = g["events"]
        upgrades.update(ev[ev[:, 1] == RESEARCH_FINISH, 3].tolist())
    keep = lambda c: [k for k, n in c.most_common() if n >= min_count]  # noqa: E731
    return {"types": keep(types), "current_orders": keep(cur)[:255],
            "orders": [list(k) for k in keep(orders)], "upgrades": keep(upgrades),
            "counts": {"orders": [orders[tuple(k)] for k in keep(orders)]},
            "order_names": {str(k): v for k, v in names.items()}}


@lru_cache(maxsize=8192)
def _rawcode(v: int) -> str:
    return v.to_bytes(4, "big").decode("latin-1")


def rawcode(v: int) -> str:  # (memoised: ~30 a step in the tech mask's key alone)
    return _rawcode(int(v))


def order_label(order: int, kind: int, names: dict[int, str]) -> str:
    """An order class for people: "attack (unit)", "train hpea", "build hbar (point)", ..."""
    if order >= TYPE_CODE:  # a unit, building or upgrade code: train / build / research / learn
        code = rawcode(order)
        verb = {IMMEDIATE: "research" if code.startswith("R") else "train", POINT: "build",
                SKILL: "learn"}.get(kind, "")  # (upgrade codes start with R)
        return f"{verb} {code}".strip()
    name = names.get(order, str(order))
    return name if kind == IMMEDIATE else f"{name} ({KIND_NAMES[kind]})"


def demo_order_names(runs_dir: str | Path) -> dict[int, str]:
    """The game's order names by id, from a recorded game's meta (runs/fullgame/*/game*.npz)."""
    for p in sorted(Path(runs_dir).glob("fullgame/*/game*.npz"))[:1]:
        try:
            with np.load(p) as z:
                return {int(v): k for k, v in (json.loads(str(z["meta"])).get("order_names") or {}).items()}
        except (OSError, ValueError, KeyError):
            pass
    return {}


def describe_spaces(vocab: dict, order_names: dict[int, str] | None = None, agents: str = "") -> dict:
    """The observation and action spaces for people, in the format the dashboard shows
    (puffer.tasks.describe_spaces): run.json "spaces" of a self-play run."""
    names = order_names or {int(k): v for k, v in (vocab.get("order_names") or {}).items()}
    enc = Encoder(vocab)
    ent = (["own", "enemy", "neutral", "x (mirrored: own base left)", "y", "hp / max hp", "max hp / 1000",
            "mana / max mana", "max mana / 1000"] + [f"flag {b}" for b in FLAG_BITS]
           + ["hero level / 10", "resource / 12500 (mines)", "skill points / 3", "sin facing", "cos facing (mirrored)",
              "has an order", "queued production / 5", "producing", "a worker on lumber",
              "hit points' change since the last step / max hp"]
           + [f"{f}({k}π{c})" for k in POS_FREQS for c in ("x", "y") for f in ("sin", "cos")]
           + ["last order's target: dx / 1536 (mirrored)", "last order's target: dy / 1536", "last order: a point",
              "last order: a unit", "last order: steps ago / 40"])
    if F > F_BASE:
        ent += ([f"hero ability {k + 1}: {w}" for k in range(4) for w in ("level / 3", "can be cast now",
                                                                           "cooldown left / 60 s", "can learn now")]
                + [f"hero item {k + 1}: {w}" for k in range(6) for w in ("held", "usable", "heals", "restores mana",
                                                                          "town portal")]
                + [f"making: {w}" for w in ("a worker", "an army unit", "a hero", "research", "its next tier")])
    if INPUTS >= 3:
        ent += ["an enemy it remembers (out of sight now)", "seen seconds ago / 60"]
    if PRIVILEGED:
        ent += ["privileged: an enemy out of sight"]
    if OBS_FULL:  # (--obs-full: its block, last)
        ent += _mod("obsfull").channel_names()
    glob = (["gold / 1000", "lumber / 1000", "food used / 100", "food cap / 100", "upkeep / 2", "time (steps / 1800)"]
            + [f"own race: {r}" for r in RACES] + [f"enemy race: {r}" for r in RACES]
            + [f"upgrade {rawcode(u)} (level / 3)" for u in vocab["upgrades"]]
            + [f"strategy: slot {k} {w}" for w in ("made", "time / horizon") for k in range(ZDIM // 2)]
            + (["time of day: sin", "time of day: cos", "night"] if GX else [])
            + ([f"summary: {k}" for k in SUM_NAMES] if enc.SUM else [])
            + ([f"camp {s}: {k}" for s in range(CAMP_SLOTS) for k in CAMP_NAMES] if enc.CAMPS else [])
            + [f"privileged (value only): opponent {k}" for k in ("gold / 1000", "lumber / 1000", "food used / 100",
                                                                   "food cap / 100", "upkeep / 2")]
            + [f"privileged (value only): {side} {k}" for side in ("own", "enemy")
               for k in ("workers / 20", "army units / 30", "buildings / 30", "heroes / 3", "hero levels / 20",
                         "army hp / 3000", "army max hp / 3000", "army centre x", "army centre y")]
            + [f"privileged (value only): tax on {who} income" for who in ("the opponent's", "its own")][:VTAX])
    orders = ["none"] + [order_label(int(o), int(k), names) for o, k in vocab["orders"]]
    return {"observation": {"size": f"{enc.G} + up to {MAX_ENT} × {F}", "blocks": [
                {"name": "global token", "rows": 1, "features": glob},
                {"name": f"entities: own units first (up to {MAX_OWN}), then the enemy's and neutral ones it sees",
                 "rows": MAX_ENT, "features": ent},
                {"name": f"each entity's unit type (one of {enc.n_types}, embedded)", "rows": MAX_ENT,
                 "features": ["type"]},
                {"name": f"each entity's current order (one of {enc.n_cur}, embedded)", "rows": MAX_ENT,
                 "features": ["current order"]}]},
            "actions": {"units": f"up to {MAX_OWN}", "sizes": [enc.n_orders, MAX_ENT, BINS, BINS],
                        "heads": [
                            {"name": "order", "size": enc.n_orders, "options": orders, "used_by": []},
                            {"name": "target unit (pointer)", "size": f"≤ {MAX_ENT}", "options": ["any entity it sees"],
                             "used_by": ["an order on a unit"]},
                            {"name": "point x", "size": BINS, "options": [f"{BINS} bins of {SCALE / BINS_PER_UNIT:.0f}"],
                             "used_by": ["an order at a point or on a tree (the nearest)"]},
                            {"name": "point y (given x)", "size": BINS, "options": [f"{BINS} bins"],
                             "used_by": ["an order at a point or on a tree"]}]
                        + ([{"name": "point offset in its bin (given x and y)", "size": FINE * FINE,
                             "options": [f"{FINE} x {FINE} sub-cells (--fine-points)"],
                             "used_by": ["an order at a point or on a tree"]}] if FINE > 1 else []),
                        "masks": "Orders: those the unit's type got in the demonstrations (none always); "
                                 "the pointer: the entities in view. Harvest orders to workers already harvesting "
                                 "are not sent (the demonstrations' AI re-issued them without effect)."
                                 + (" Orders the player lacks the tech for (--tech-mask)." if TECH_MASK else "")
                                 + (" A hero's orders it can't carry out now (--valid-mask)." if VALID_MASK else "")},
            "agents": agents, "reward": "+1 for a win, -1 for a loss, 0 for a tie (the time limit), at the end.",
            "reward_scale": 1}


_FLAG_BITS = np.array(FLAG_BITS, np.int64)


def _sorted_map(d: dict) -> tuple[np.ndarray, np.ndarray]:
    keys = np.fromiter(d.keys(), np.int64, len(d))
    vals = np.fromiter(d.values(), np.int64, len(d))
    order = np.argsort(keys)
    return keys[order], vals[order]


def _lookup(x: np.ndarray, keys: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """d.get(v, 0) for every v in x, with d as sorted (keys, vals)."""
    if len(keys) == 0:
        return np.zeros(len(x), np.int64)
    i = np.searchsorted(keys, x)
    i = np.minimum(i, len(keys) - 1)
    return np.where(keys[i] == x, vals[i], 0)


def _bin(v: np.ndarray) -> np.ndarray:
    """A position in a player's frame -> its bin (with FINE: its point index, bin * FINE + sub-cell: the bin as
    without, the sub-cell from what is left)."""
    if FINE <= 1:
        return np.clip(np.floor((np.asarray(v) + BIN_RANGE) * BINS_PER_UNIT).astype(np.int64), 0, BINS - 1)
    a = (np.asarray(v) + BIN_RANGE) * BINS_PER_UNIT
    b = np.clip(np.floor(a).astype(np.int64), 0, BINS - 1)
    return b * FINE + np.clip(np.floor((a - b) * FINE).astype(np.int64), 0, FINE - 1)


def bin_center(b: np.ndarray | int) -> np.ndarray | float:
    """A bin (with FINE: a point index) -> the position in a player's frame at its middle."""
    if FINE <= 1:
        return (np.asarray(b) + 0.5) / BINS_PER_UNIT - BIN_RANGE
    c, s = np.divmod(np.asarray(b), FINE)
    return (c + (s + 0.5) / FINE) / BINS_PER_UNIT - BIN_RANGE


def world_bins(x, y, sign: float) -> tuple[np.ndarray, np.ndarray]:
    """A point in the world -> its x and y bins in a player's (mirrored) view."""
    fx_, fy_ = frame_xy(x, y, sign)
    return _bin(fx_), _bin(fy_)


def bins_world(bx: int, by: int, sign: float) -> tuple[float, float]:
    """x and y bins in a player's view -> the point in the world (bin_center and _unsqueeze in Python's floats: the same
    float64 arithmetic, without numpy's calls on numbers, ~80k instructions an order)."""
    ox, oy = own_start(sign)
    if FINE > 1:  # (point indices: the sub-cell's middle; the middle sub-cell's is the bin's centre exactly, as
        (cx, sx), (cy, sy) = divmod(int(bx), FINE), divmod(int(by), FINE)  # (FINE // 2 + 0.5) / FINE is 0.5)
        px, py = cx + (sx + 0.5) / FINE, cy + (sy + 0.5) / FINE
    else:
        px, py = int(bx) + 0.5, int(by) + 0.5
    e = ((px / BINS_PER_UNIT - BIN_RANGE) - ANCHOR_X) * SCALE
    D = STARTS[1][0] - STARTS[0][0]
    if not abs(D - DUEL_D) < 1e-6:
        k = (DUEL_D - 2 * NEAR) / (D - 2 * NEAR)
        e = e if e <= NEAR else e + (D - DUEL_D) if e >= DUEL_D - NEAR else NEAR + (e - NEAR) / k
    return float(ox + sign * e), float(oy + (py / BINS_PER_UNIT - BIN_RANGE) * SCALE)


class Encoder:
    def __init__(self, vocab: dict, costs: np.ndarray | None = None, steps: np.ndarray | None = None):
        """`costs` (costs.order_costs: gold, lumber, food per order class): the views also give
        each step's availability mask ("avail": what the player can pay for). `steps` (costs.research_steps: what a
        research's next level costs more per level): its order at the level the player would research next."""
        self.vocab = vocab
        self.costs = costs
        self.steps = steps
        self.mine_full = 12500.0  # (a full gold mine of the game's map: the mine feature's 1; echofast2's are halved,
        # with its costs, so a fresh mine reads 1 there as in the real game: selfplay.play_one sets it per game)
        self.level_rows = ([(int(k), int(vocab["orders"][k - 1][0])) for k in np.flatnonzero(steps.any(1))]
                           if steps is not None else [])
        self._at_levels = None
        # the first hero is free (the game's hero token: only its food; at the altar or the tavern): the costs then
        self.costs_first = first_hero_free(costs, vocab) if costs is not None else None
        # --macros: the expand order's class, and per race the class whose cost and mask it takes (its hall's build;
        # undead: haunting a mine)
        ix = {tuple(k): i + 1 for i, k in enumerate(vocab["orders"])}
        self.expand_class = ix.get((990001, IMMEDIATE))
        self.creep_class = ix.get((990002, IMMEDIATE))
        self.mix_class = ix.get((990003, IMMEDIATE))
        self.pickup_class = ix.get((990004, IMMEDIATE))
        self.expand_via = {r: ix.get((int.from_bytes(h.encode(), "big"), UNIT if r == "undead" else POINT))
                           for r, h in (("human", "htow"), ("orc", "ogre"), ("undead", "ugol"), ("nightelf", "etol"))}
        self.type_index = {t: i + 1 for i, t in enumerate(vocab["types"])}  # 0: unknown
        self.cur_index = {o: i + 1 for i, o in enumerate(vocab["current_orders"])}
        self.order_index = {tuple(k): i + 1 for i, k in enumerate(vocab["orders"])}  # 0: no order
        self.upgrade_index = {u: i for i, u in enumerate(vocab["upgrades"])}
        self.n_types, self.n_cur = len(self.type_index) + 1, len(self.cur_index) + 1
        self.n_orders = len(self.order_index) + 1
        self.order_kind = np.array([IMMEDIATE] + [k[1] for k in vocab["orders"]], np.int64)
        self.G0 = 6 + 2 * len(RACES) + len(self.upgrade_index)  # what the player knows
        self.ZD = ZDIM  # the target strategy (strategy.vector; none: zeros)
        self.GX = GX  # the clock (inputs 2), --inputs-summary's numbers (SUM of them), --inputs-camps' (CAMPS of them)
        # and the privileged flag
        self.SUM = SUM_F if SUMMARY and INPUTS >= 2 else 0
        self.CAMPS = CAMP_F if CAMPS and INPUTS >= 2 else 0
        self.VT = VTAX  # (--value-tax: the game's taxes at the end, View.tax)
        # and what only the value reads (privileged: the whole game, View.priv; the taxes)
        self.G = self.G0 + self.ZD + self.GX + PRIV + self.VT
        self.tech = TECH_MASK
        # the lookups as sorted arrays (vectorized; per-entity dict lookups were most of a step's cost)
        self._type_keys, self._type_vals = _sorted_map(self.type_index)
        self._cur_keys, self._cur_vals = _sorted_map(self.cur_index)

    def at_levels(self, c: np.ndarray, levels: dict) -> np.ndarray:
        """The step's costs `c` with each research at the level the player would research next (`levels`: research
        id -> the level it has, View.levels; costs.at_levels) -> `c` itself while it has none of them past level 0.
        The last one made is kept (most steps: the same costs and levels)."""
        if not self.level_rows or c is None:
            return c
        key = tuple(levels.get(rid, 0) for _, rid in self.level_rows)
        got = self._at_levels
        if got is not None and got[0] is c and got[1] == key:
            return got[2]
        out = _mod("costs").at_levels(c, self.steps, self.level_rows, levels)
        self._at_levels = (c, key, out)
        return out

    @staticmethod
    def side(units_step0: np.ndarray, player: int) -> float:
        """-1 if the player's base is on the right (its view is mirrored), else 1."""
        own = units_step0[(units_step0[:, C_OWNER] == player) & (units_step0[:, C_FLAGS] & STRUCTURE > 0)]
        return -1.0 if len(own) and own[:, C_X].mean() > MAP_CX else 1.0

    def entities(self, rows: np.ndarray, player: int, sign: float, production=None,
                 lumber: set[int] | None = None, ghosts: tuple[np.ndarray, np.ndarray] | None = None,
                 omniscient: bool = False) -> tuple[np.ndarray, ...]:
        """One step's units -> (rows in entity order, n own, float features, types, current orders). `ghosts`
        (inputs 3, View.remembered): the enemies seen before and out of sight now, (their rows as last seen, seconds
        since), after those in sight (self.ghost0: the first). `omniscient` (the privileged view): every enemy unit,
        those out of sight after those in sight and marked (A_HID)."""
        if ghosts is None and not omniscient and A_HID < 0:  # (in C, featnative.py: the same features, ~10x faster)
            featnative = _mod("featnative")
            if featnative.lib() is not None:
                sel, n_own, f, types, cur = featnative.entities(self, _mod(""), rows, player, sign, production, lumber)
                if F > F_BASE:
                    self._hero_block(sel, n_own, f)
                    making = production[2] if production is not None and len(production) > 2 else None
                    if making:  # (inputs 2: what each own building makes, View.making)
                        k = _lookup(sel[:n_own, C_ID], *_sorted_map({b: m[0] + 1 for b, m in making.items()}))
                        hit = np.nonzero(k > 0)[0]
                        f[hit, A_PROD + k[hit] - 1] = 1.0
                return sel, n_own, f, types, cur
        alive = rows[:, C_FLAGS] & DEAD == 0
        vis = (rows[:, C_VIS] >> player) & 1 == 1
        own = rows[alive & (rows[:, C_OWNER] == player)]
        if len(own) > MAX_OWN:  # (past MAX_OWN: heroes, the army, buildings that make something, workers, then farms and
            fl = own[:, C_FLAGS]  # towers; the rows are in first-seen order, so the newest were cut: 12-17% of the games,
            rank = np.where(fl & HERO > 0, 0, np.where(fl & (STRUCTURE | WORKER) == 0, 1,  # won 2-5%; audit 2)
                            np.where(fl & STRUCTURE > 0, np.where(np.isin(own[:, C_TYPE], PASSIVE_IDS), 4, 2), 3)))
            own = own[np.argsort(rank, kind="stable")]
        own = own[:MAX_OWN]
        enemy = rows[alive & (rows[:, C_OWNER] == 1 - player) & vis]
        hidden = rows[alive & (rows[:, C_OWNER] == 1 - player) & ~vis] if omniscient else None
        if hidden is not None:
            enemy = np.concatenate([enemy, hidden])
        known = vis
        if NEUTRAL:  # (--neutral: the shops always, as the game's minimap shows the neutral buildings from the start)
            known = vis | np.isin(rows[:, C_TYPE], SHOP_IDS)
        neutral = rows[alive & (rows[:, C_OWNER] != player) & (rows[:, C_OWNER] != 1 - player) & known]
        parts = [own, enemy, neutral]
        if ghosts is not None and len(ghosts[0]):
            parts.append(ghosts[0].astype(rows.dtype, copy=False)[:, :rows.shape[1]])
        sel = np.concatenate(parts)[:MAX_ENT]
        n, n_own = len(sel), len(own)
        self.ghost0 = g0 = min(n, n_own + len(enemy) + len(neutral))
        f = np.zeros((n, F), np.float32)
        f[:n_own, 0] = 1
        f[n_own:n_own + len(enemy), 1] = 1
        f[n_own + len(enemy):g0, 2] = 1
        if hidden is not None and len(hidden):  # (the privileged view: the enemies out of sight)
            k0 = n_own + len(enemy) - len(hidden)
            f[k0:min(n, n_own + len(enemy)), A_HID] = 1.0
        if g0 < n:  # (inputs 3: the enemies it remembers; with --neutral the neutral buildings too)
            enemy_ghost = sel[g0:, C_OWNER] == 1 - player
            f[g0:, 1], f[g0:, 2] = enemy_ghost, ~enemy_ghost
            f[g0:, A_MEM] = 1
            f[g0:, A_MEM + 1] = np.minimum(ghosts[1][:n - g0] / 60.0, 1.0)
        f[:, 3], f[:, 4] = frame_xy(sel[:, C_X], sel[:, C_Y], sign)
        f[:, 5] = sel[:, C_HP] / np.maximum(sel[:, C_MAXHP], 1)
        f[:, 6] = sel[:, C_MAXHP] / 1000.0
        f[:, 7] = np.where(sel[:, C_MAXMANA] > 0, sel[:, C_MANA] / np.maximum(sel[:, C_MAXMANA], 1), 0)
        f[:, 8] = sel[:, C_MAXMANA] / 1000.0
        f[:, 9:9 + len(FLAG_BITS)] = (sel[:, C_FLAGS][:, None] & _FLAG_BITS) > 0
        f[n_own:, 9 + FLAG_BITS.index(512)] = 0.0  # (an enemy's illusion looks real: the game tells its owner only;
        # the flag had told a Blademaster's images apart; audit 4)
        a = 9 + len(FLAG_BITS)
        f[:, a] = sel[:, C_HLEVEL] / 10.0
        f[:, a + 1] = sel[:, C_RESOURCE] / self.mine_full
        f[:n_own, a + 2] = sel[:n_own, C_SKILLPTS] / 3.0  # (an enemy hero's unspent points: the game shows none)
        rad = np.radians(sel[:, C_FACING].astype(np.float32))
        f[:, a + 3] = np.sin(rad)
        f[:, a + 4] = sign * np.cos(rad)
        f[:, a + 5] = sel[:, C_ORDER] != 0
        for i, k in enumerate(POS_FREQS):
            px, py = math.pi * k * f[:, 3], math.pi * k * f[:, 4]
            f[:, A_POS + 4 * i:A_POS + 4 * i + 4] = np.stack([np.sin(px), np.cos(px), np.sin(py), np.cos(py)], 1)
        # production (buildings' current order stays 0 while they train): what the player queued, and
        # whether something is being made (View keeps both from its orders and the events)
        if production is not None:
            queued, busy = production[:2]
            ids = sel[:, C_ID]
            if queued:
                f[:, a + 6] = np.minimum(_lookup(ids, *_sorted_map(queued)), 5) / 5.0
        if lumber:  # own workers the player sent to the trees (their current order is the same as gold miners')
            f[:n_own, a + 8] = np.isin(sel[:n_own, C_ID], np.fromiter(lumber, np.int64, len(lumber)))
        if production is not None and busy:  # (it sat under `lumber`: a building's "making" read 0 while no worker
            f[:, a + 7] = np.isin(ids, np.fromiter(busy, np.int64, len(busy)))  # chopped; the audit of 2026-10-22)
        if F > F_BASE:
            self._hero_block(sel, n_own, f)
            making = production[2] if production is not None and len(production) > 2 else None
            if making:  # (inputs 2: what each own building makes, View.making)
                k = _lookup(sel[:n_own, C_ID], *_sorted_map({b: m[0] + 1 for b, m in making.items()}))
                hit = np.nonzero(k > 0)[0]
                f[hit, A_PROD + k[hit] - 1] = 1.0
        self.counts = (int((alive & (rows[:, C_OWNER] == player)).sum()), n_own + len(enemy) + len(neutral))
        types = _lookup(sel[:, C_TYPE], self._type_keys, self._type_vals)
        cur = _lookup(sel[:, C_ORDER], self._cur_keys, self._cur_vals)
        cur[n_own:][sel[n_own:, C_ORDER] >= TYPE_CODE] = 0  # (an enemy worker walking to build: what it will build
        return sel, n_own, f, types, cur                      # is not shown before the frame stands; audit 4)

    @staticmethod
    def _hero_block(sel: np.ndarray, n_own: int, f: np.ndarray) -> None:
        """The heroes' A_HERO features (inputs 2), from rows with their items and abilities (ROW_COLS)."""
        if sel.shape[1] < ROW_COLS:
            return
        heroes = np.nonzero(sel[:, C_FLAGS] & HERO)[0]
        if not len(heroes):
            return
        herodata = _mod("herodata")
        table, items = herodata.hero_table(), herodata.item_table()
        for i in heroes.tolist():
            r = sel[i].tolist()
            own = i < n_own  # (an enemy's: its levels and items, as the game shows them)
            slots = table.get(r[C_TYPE], ())
            for k in range(4):
                lvl, cd = r[C_ABIL0 + 2 * k], r[C_ABIL0 + 2 * k + 1]
                a = A_HERO + HERO_ABIL_F * k
                f[i, a] = lvl / 3.0
                ab = slots[k] if k < len(slots) else None
                if not own or ab is None:
                    continue
                f[i, a + 2] = min(cd / 10.0 / COOLDOWN_SCALE, 1.0)
                cost = ab.mana[min(lvl, len(ab.mana)) - 1] if ab.mana and lvl > 0 else 0.0
                f[i, a + 1] = float(bool(ab.order) and lvl > 0 and cd == 0 and r[C_MANA] >= cost)
                f[i, a + 3] = float(r[C_SKILLPTS] > 0 and lvl < ab.levels and r[C_HLEVEL] >= ab.hero_level_for(lvl + 1))
            for k in range(6):
                it = r[C_ITEM0 + k]
                if it:
                    b = A_HERO + 4 * HERO_ABIL_F + HERO_ITEM_F * k
                    f[i, b] = 1.0
                    f[i, b + 1:b + 5] = items.get(it, (0, 0, 0, 0))

    def view(self, player: int, sign: float, races: list[int]) -> "View":
        return View(self, player, sign, races)

    def encode(self, game: dict, player: int, z: np.ndarray | None = None) -> dict:
        """The whole game from `player`'s side: arrays over its steps (padded to MAX_ENT). With costs:
        orders the player couldn't pay for at the step are no labels and queue nothing (the AI retries
        its train orders until it can afford them: 61% of its train and research orders were attempts
        the game refused, and they left stale queues), nor are train / research orders that started
        nothing within 2 steps at a building that wasn't busy (refused for tech or the hero limit);
        and "avail" is each step's availability mask. The side a policy played with the built-in AI
        advising it (collect.py --shadow): the AI's orders are the labels, the policy's own orders
        ("policy_orders") what the features count (queues, workers on lumber). `z`: the strategy block's input
        (strategy.vector; none: zeros)."""
        meta = game["meta"]
        T = meta["steps"] + 1
        u, pl, ev, od = game["units"], game["players"], game["events"], game["orders"]
        if F > F_BASE and "heroes" in game:  # (inputs 2: the heroes' items and abilities)
            u = hero_rows(u, game["heroes"])
        us, ps, es, os_ = (_step_slices(a[:, 0], T) for a in (u, pl, ev, od))
        sh = meta.get("shadow")
        po = game.get("policy_orders") if sh and sh["player"] == player else None
        pos = _step_slices(po[:, 0], T) if po is not None else None
        sign = self.side(u[us[0]:us[1]], player)
        trees = {int(r[0]): (int(r[2]), int(r[3])) for r in game["trees"]}
        races = [RACES.index(r) if r in RACES else 0 for r in meta["races"]]
        out = {"ent": np.zeros((T, MAX_ENT, F), np.float16), "type": np.zeros((T, MAX_ENT), np.int16),
               "cur": np.zeros((T, MAX_ENT), np.int16), "mask": np.zeros((T, MAX_ENT), bool),
               "n_own": np.zeros(T, np.int16), "glob": np.zeros((T, self.G), np.float32),
               "y_order": np.zeros((T, MAX_OWN), np.int16), "y_ptr": np.full((T, MAX_OWN), -1, np.int16),
               "y_x": np.full((T, MAX_OWN), -1, np.int16), "y_y": np.full((T, MAX_OWN), -1, np.int16),
               "avail": np.ones((T, self.n_orders), bool)}
        view = self.view(player, sign, races)
        view.z = z  # (a strategy as the input: bc's hindsight targets)
        view.step_seconds = float(meta.get("step_seconds", 0.5))
        # --obs-full: a recorded game's events 101-109 and items lying on the ground (people's replays, replays.py
        # --obs-full: "obsfull", "ground"), given to the view as a live game gives them (play.BCAgent.observe): the units'
        # state first (the shim writes it with the unit records), then the step's other events, then the corpses' and
        # the spells' (the harness's); a game without them: none (the block's state channels, corpses, items and areas
        # stay empty, as before)
        xo = game.get("obsfull") if OBS_FULL else None
        xs = _step_slices(xo[:, 0], T) if xo is not None and len(xo) else None
        gr = game.get("ground") if OBS_FULL else None
        gs = _step_slices(gr[:, 0], T) if gr is not None else None
        for t in range(T):
            prow = pl[ps[t]:ps[t + 1]]
            me = prow[prow[:, 1] == player]
            opp = prow[prow[:, 1] == 1 - player]
            evt = ev[es[t]:es[t + 1]]
            if xs is not None and xs[t + 1] > xs[t]:
                x = xo[xs[t]:xs[t + 1]].astype(ev.dtype, copy=False)
                first = np.isin(x[:, 1], UNIT_STATE_EVENTS)
                evt = np.concatenate([x[first], evt, x[~first]])
            if gs is not None:
                view.ground = [tuple(r) for r in gr[gs[t]:gs[t + 1], 1:6].tolist()]
            st = view.step(u[us[t]:us[t + 1]], me[0] if len(me) else None, evt, t,
                           opp[0] if len(opp) else None)
            n = st["n"]
            out["ent"][t, :n], out["type"][t, :n], out["cur"][t, :n] = st["ent"], st["type"], st["cur"]
            out["mask"][t, :n] = True
            out["n_own"][t] = st["n_own"]
            out["glob"][t] = st["glob"]
            if st["avail"] is not None:
                out["avail"][t] = st["avail"]
            # labels: each own unit's last order in the step
            rows_t = od[os_[t]:os_[t + 1]]
            y, paid = self.step_labels(view, st, rows_t, me[0] if len(me) else None, ev[es[t]:es[min(t + 3, T)]], trees)
            for k in ("y_order", "y_ptr", "y_x", "y_y"):
                out[k][t] = y[k]
            if po is None:
                view.record_orders((int(r[1]), int(r[2]), int(r[3])) for r, ok in zip(rows_t, paid) if ok)
                view.note_orders((tuple(r[1:7]) for r, ok in zip(rows_t.tolist(), paid) if ok), t, trees)
            else:  # what the policy did (the game accepted it)
                view.record_orders((int(r[1]), int(r[2]), int(r[3])) for r in po[pos[t]:pos[t + 1]])
                view.note_orders((tuple(r[1:7]) for r in po[pos[t]:pos[t + 1]].tolist()), t, trees)
            view.track_harvest(rows_t if po is None else po[pos[t]:pos[t + 1]], st, trees)
        return out

    def step_labels(self, view: "View", st: dict, rows: np.ndarray, me, later: np.ndarray, trees: dict,
                    taught: bool = False) -> tuple[dict, list]:
        """One step's labels (y_order, y_ptr, y_x, y_y [MAX_OWN]) from the orders the AI gave in it
        (rows: step, unit, order, kind, x, y, target), in the state `st` (View.step; the view as it
        was then), and which of the orders count (paid for, and train / research orders that started
        something within `later`'s events: the step's and up to two after; a building busy already
        queues them). Self-play's distillation from the built-in AI advising (protocol.ShadowAI)
        labels its live steps with it, the demonstrations' encoder its recorded ones. `taught`: orders never carried
        out (the target builder's, the teacher's: they started nothing because they were not given; the filter
        dropped every train, research and hero label at an idle building, the audit of 2026-10-22)."""
        y = {"y_order": np.zeros(MAX_OWN, np.int16), "y_ptr": np.full(MAX_OWN, -1, np.int16),
             "y_x": np.full(MAX_OWN, -1, np.int16), "y_y": np.full(MAX_OWN, -1, np.int16)}
        index = st["index"]
        paid = self._paid(rows, st, me, trees)
        if self.costs is not None and not taught:  # train / research orders that started nothing: refused (tech, hero limit)
            started = {int(r[2]) for r in later.tolist() if r[1] in PRODUCTION_START}  # (a few events: np.isin cost more)
            paid = [ok and not (int(r[3]) == 0 and int(r[2]) >= TYPE_CODE and int(r[1]) in view.own_buildings
                                and int(r[1]) not in started and int(r[1]) not in view.busy)
                    for r, ok in zip(rows, paid)]
        for r, ok in zip(rows, paid):
            k = index.get(int(r[1]))
            if not ok or k is None or k >= min(st["n_own"], MAX_OWN):
                continue
            target = int(r[6])
            lab = relabel(int(r[2]), int(r[3]), target in index, target in trees)
            c = self.order_index.get(lab) if lab is not None else None
            ttype = int(st["sel"][index[target], C_TYPE]) if target in index else None
            res = harvest_resource(lab[0], lab[1], ttype) if lab is not None else None
            same = True  # (gold from another mine than the worker's: a transfer, kept)
            if res == "gold" and target in index:
                known = view.mine_of.get(int(r[1]))
                tx, ty = st["sel"][index[target], C_X], st["sel"][index[target], C_Y]
                same = (known == target if known is not None
                        else math.hypot(float(st["sel"][k, C_X] - tx), float(st["sel"][k, C_Y] - ty)) < 1500.0)
            if c is None or redundant(lab[0], lab[1], int(st["sel"][k, C_ORDER]), res, view.assign.get(int(r[1])), same):
                continue
            y["y_order"][k] = c
            y["y_ptr"][k] = -1
            y["y_x"][k] = y["y_y"][k] = -1
            if lab[1] == UNIT:
                y["y_ptr"][k] = index[target]
            elif lab[1] in (POINT, TREE):
                x, yy = (trees[target] if lab[1] == TREE else (int(r[4]), int(r[5])))
                y["y_x"][k], y["y_y"][k] = world_bins(x, yy, view.sign)
        return y, paid


def _paid_orders(enc: "Encoder", rows: np.ndarray, st: dict, me, trees: dict) -> list[bool]:
    """Which of a step's recorded orders the player could pay for (costs deducted in order); orders
    of other players' units and orders that cost nothing: True. All True without costs."""
    ok = [True] * len(rows)
    if enc.costs is None or me is None:
        return ok
    gold, lumber, fu, fc = int(me[2]), int(me[3]), int(me[4]), int(me[5])
    index, n_own = st["index"], st["n_own"]
    for j, r in enumerate(rows):
        k = index.get(int(r[1]))
        if k is None or k >= n_own:
            continue
        lab = relabel(int(r[2]), int(r[3]), int(r[6]) in index, int(r[6]) in trees)
        c = enc.order_index.get(lab) if lab is not None else None
        if c is None:
            continue
        step = st.get("costs")  # (the mask's: a first hero free, a dead hero's revival, a research's next level)
        if step is None:
            step = enc.costs_first if st.get("first_free") else enc.costs  # (a first hero: free)
        cg, cl, cf = (int(v) for v in step[c])
        if cg == cl == cf == 0:
            continue
        if cg <= gold and cl <= lumber and (cf == 0 or fu + cf <= min(fc, FOOD_MAX)):
            gold, lumber, fu = gold - cg, lumber - cl, fu + cf
        else:
            ok[j] = False
    return ok


Encoder._paid = lambda self, rows, st, me, trees: _paid_orders(self, rows, st, me, trees)


# what the tech tree's tables miss (audit 8: refused in the game): a unit an upgrade enables (troll berserkers: the
# berserker upgrade turns the headhunters, ~59 refused a game as orc), and abilities a research teaches (footmen's
# defend ~23 a game, crypt fiends' burrow ~31 and web ~9)
UNIT_RESEARCH = {"otbk": "Robk"}
# and the unit that upgrade replaces: once the berserker upgrade is done the barracks trains berserkers instead of
# headhunters, and the game refuses every headhunter order (bug finder 13: fgself-271's orc games with the upgrade sent
# ~148 refused "train ohun" a game, 29,732 in 205 games against ~2 a game in the others; fgself-267 and 269 alike, 82 and
# 95), so the barracks stood idle on them. Masked from the research's first level on
UNIT_REPLACED = {"ohun": "Robk"}
ABILITY_RESEARCH = {852055: "Rhde", 852056: "Rhde", 852533: "Rubu", 852534: "Rubu", 852211: "Ruwb", 852212: "Ruwb",
                    852213: "Ruwb"}  # (defend, undefend, burrow, unburrow, web, webon, weboff)


class TechMask:
    """--tech-mask: which order classes a player has the tech for (fullgame/techtree.py, the game's own
    tables): a unit or building whose requirements it has finished (a hall counts as each lower tier), a
    research's next level (not past its last, not one under way), a hero while it has fewer than 3 and none
    of that type, with what its place among them needs (an altar, then each tier). Orders without a unit,
    building or research code: always, but for those a research teaches (ABILITY_RESEARCH). Cached while what it
    has stays the same (most steps)."""

    def __init__(self, vocab: dict, race: str):
        from . import techtree as tt
        self.tt, self.race, self.tree, self.max_level = tt, race, tt.tree(), tt.research_levels()
        self.items = [(c, rawcode(o)) for c, (o, k) in enumerate(vocab["orders"], start=1)
                      if o >= TYPE_CODE and k in (IMMEDIATE, POINT, UNIT)]  # (UNIT: a neutral building's ware)
        self.wares = {c for c, (o, k) in enumerate(vocab["orders"], start=1) if o >= TYPE_CODE and k == UNIT}
        names = vocab.get("order_names") or {}  # (the game's ability tables, tt.ability_research; the hand list besides)
        table = tt.ability_research(race)
        self.abilities = [(c, table[names[str(o)]] if names.get(str(o)) in table else (ABILITY_RESEARCH[o], 1))
                          for c, (o, k) in enumerate(vocab["orders"], start=1)
                          if o < TYPE_CODE and (names.get(str(o)) in table or o in ABILITY_RESEARCH)]
        if self.wares:  # (in stock from this game second on: neutral.stock_times)
            from .neutral import stock_times
            self.stock = stock_times()
        self.shop_items = None  # (--shop-items: the items sold at a race shop, at the merchant too: shopitems.sold)
        if vocab.get("shop_items"):
            shops = _mod("shopitems")
            self.shop_items = {c for c, code in self.items if c in self.wares and code in shops.ITEM_NAMES}
            self.sold = shops.sold
        self.full_needs = None  # (--full-vocab: its new orders' research or building, fullvocab.tech_needs; the goblin
        if vocab.get("full_vocab"):  # laboratory's units in stock from their stockStart)
            fv = _mod("fullvocab")
            self.full_needs = fv.tech_needs(vocab, race)
            if self.wares:
                self.stock = {**self.stock, **fv.lab_stock()}
        self.n = len(vocab["orders"]) + 1
        self._key: tuple | None = None
        self._ok = np.ones(self.n, bool)
        self._stock_times = sorted(getattr(self, "stock", {}).values())

    def stocked(self, now: float) -> int:
        """How many wares are in stock by `now` (the mask changes with it)."""
        return bisect.bisect_right(self._stock_times, now)

    def allowed(self, done: frozenset, levels: dict[str, int], heroes: frozenset, researching: frozenset,
                now: float = 1e9, dead: frozenset = frozenset()) -> np.ndarray:
        """`done`: the player's finished buildings' types, `levels`: research -> level, `heroes`: its heroes'
        types (with one in training), `researching`: research under way, `now`: the game second (a neutral
        building's wares in stock)."""
        key = (done, tuple(sorted(levels.items())), heroes, researching, dead,
               tuple(sorted(c for c, v in getattr(self, "stock", {}).items() if v <= now)))
        if key == self._key:
            return self._ok
        tt = self.tt
        have = tt.counts_as(done, self.race) | {c for c, v in levels.items() if v > 0}
        needs = self.__dict__.get("_needs")  # (each item's needs per level, resolved for the race once: tt.missing's,
        if needs is None or needs[0] is not self.tree:  # which resolved them at every call; ~300 items a mask)
            needs = self._needs = (self.tree, {c: [tuple(tt.resolve(r, self.race) for r in per) for per in self.tree.needs[c]]
                                               for _, c in self.items if self.tree.needs.get(c)})
        needs = needs[1]

        def lacking(code: str, lvl: int) -> bool:  # (bool(tt.missing(code, self.race, have, lvl, self.tree)))
            per = needs.get(code)
            if not per:
                return False
            for r in per[min(lvl, len(per) - 1)]:
                if r not in have:
                    return True
            return False
        ok = np.ones(self.n, bool)
        for c, code in self.items:
            if self.shop_items is not None and c in self.shop_items:
                ok[c] = self.sold(code, self.race, have, now, self.stock)
            elif c in self.wares and self.stock.get(code, 0.0) > now:  # (not in stock yet)
                ok[c] = False
            elif code[0] == "R":  # research: its next level
                lvl = levels.get(code, 0)
                ok[c] = (lvl < self.max_level.get(code, 1) and code not in researching
                         and not lacking(code, lvl)
                         and not tt.short_levels(code, lvl, levels, self.tree))
            elif tt.is_hero(code) and code in dead:  # revived at an altar, with the order that trained it (`dead`: its
                ok[c] = not lacking(code, 0)  # dead heroes' types; a tavern's hero too, with
                # an altar: its hire's order is the altar's revival, play.BCAgent. A dead tavern hero was lost for good)
            elif tt.is_hero(code):
                ok[c] = len(heroes) < 3 and code not in heroes and not lacking(code, len(heroes))
            else:
                ok[c] = (not lacking(code, 0) and code not in researching
                         and (code not in UNIT_RESEARCH or levels.get(UNIT_RESEARCH[code], 0) > 0)
                         and (code not in UNIT_REPLACED or levels.get(UNIT_REPLACED[code], 0) == 0))
        for c, (r, a) in self.abilities:  # (at its level: inner fire, polymorph, bloodlust need level 2; audit 11)
            ok[c] = levels.get(r, 0) >= a
        if self.full_needs:  # (--full-vocab: a research at its level, a building finished; "-": another race's shop; "!":
            for c, needs in self.full_needs.items():  # not that research: the workshop's siege engine before the barrage)
                if c < self.n and ok[c]:
                    ok[c] = all(levels.get(r[1:], 0) < a if r[:1] == "!" else levels.get(r, 0) >= a if r[:1] == "R"
                                else r in have for r, a in needs)
        self._key, self._ok = key, ok
        return ok


def hero_rows(units: np.ndarray, heroes: np.ndarray) -> np.ndarray:
    """A demonstration's unit rows (UNIT_COLS) with its heroes' items and abilities (collect.HERO_COLS: step, id,
    6 items, 4 ability levels, 4 cooldowns in 0.1 s) in the columns past them (ROW_COLS, as a live game's)."""
    out = np.zeros((len(units), ROW_COLS), np.int64)
    out[:, :units.shape[1]] = units
    if len(heroes) and len(units):
        ku = units[:, C_STEP].astype(np.int64) * (1 << 32) + units[:, C_ID]
        kh = heroes[:, 0].astype(np.int64) * (1 << 32) + heroes[:, 1]
        order = np.argsort(kh)
        kh = kh[order]
        j = np.minimum(np.searchsorted(kh, ku), len(kh) - 1)
        hit = np.nonzero(kh[j] == ku)[0]
        h = heroes[order[j[hit]]]
        out[hit, C_ITEM0:C_ITEM0 + 6] = h[:, 2:8]
        out[hit, C_ABIL0:C_ABIL0 + 8:2] = h[:, 8:12]
        out[hit, C_ABIL0 + 1:C_ABIL0 + 8:2] = h[:, 12:16]
    return out


class View:
    """What one player sees, step by step (demonstrations, or a live game): the entities, the
    global features, and the upgrades it has researched so far."""

    def __init__(self, enc: Encoder, player: int, sign: float, races: list[int]):
        self.enc, self.player, self.sign, self.races = enc, player, sign, races
        self.active_f = ACTIVE_F  # (an evaluation game sets F: every checkpoint has zero weights past its own)
        self.z: np.ndarray | None = None  # the target strategy (strategy.vector; the encoder's ZD numbers)
        self.tax = None  # (--value-tax: the game's taxes, the opponent's and its own; None: zeros. selfplay.play_one)
        self.zmask: np.ndarray | None = None  # --z-enforce: the orders the target allows (strategy.allowed)
        self.zmask_until = 0  # ... until this step (the strategies' horizon)
        # the hero rule (policyspec.py: a policy spec's hero_picks, selfplay --hero-picks): the order classes allowed while
        # the player has no hero yet (False at every hero class but the table's first hero, policyspec.hero_mask); None: no rule
        self.hero_pick: np.ndarray | None = None
        # the build rule (policyspec.py: a policy spec's build_first): (the gate building's type id, the order classes
        # allowed until the player starts one, policyspec.build_mask); None: no rule. build_first_at: the step its
        # first row of the gate's type appeared (a frame placed or one there), from which on the rule is off for good
        self.build_first: tuple[int, np.ndarray] | None = None
        self.build_first_at: int | None = None
        # the hold probe (policyspec.py: a spec's hold_spending): before this step every order with a gold or lumber cost
        # masked; None: none
        self.hold_until: int | None = None
        self.forbid: tuple | None = None  # --z-forbid-mask: (the forbidden unit's train order class, its type code,
        # until this step, how many may live)
        # --z-build: the gold and lumber saved for the target's next item (its order class, its cost) that
        # the other orders may not spend (the policy spent all on units, and a next tier never came)
        self.reserve: tuple[int, int, int] | None = None
        self.revive_kept: tuple[int, int, int] | None = None  # (--econ-masks bit 2: a revival's kept money, View.step)
        self.upgrades = np.zeros(len(enc.upgrade_index), np.float32)
        self.own_buildings: set[int] = set()
        self.queued: dict[int, int] = {}  # building -> units / research ordered and not yet done
        self.busy: set[int] = set()  # buildings making something
        self.assign: dict[int, str] = {}  # own worker -> "gold" / "lumber": what its last orders sent it to
        self.mine_of: dict[int, int] = {}  # own worker -> the gold mine its last accepted gold order sent it to
        self.hp_last = (np.zeros(0, np.int64), np.zeros(0, np.int64))  # the units in view the last step (sorted ids)
        # and their hit points
        self.last_order: dict[int, tuple] = {}  # own unit -> (kind 0 none/1 point/2 unit, x, y, target, step)
        self.last_packed: dict[int, bytes] = {}  # (the same, each as LAST_PACK's record: featnative.last_features)
        # inputs 2 and --tech-mask: what each own building makes now (its kind, A_PROD's, and code), research levels
        self.making: dict[int, tuple[int, int]] = {}
        self.dead_heroes: dict[int, int] = {}  # own dead heroes: type -> unit id (BCAgent revives them)
        self.levels: dict[int, int] = {}  # upgrade id -> its level (all of the player's research, not only the vocabulary's)
        self.step_seconds = 0.5  # (the clock: game seconds of a step)
        self.t_now = 0  # (the step: the tech mask's wares in stock)
        # privileged information (PRIVILEGED): act on the privileged view (a teacher game), or give it beside the
        # player's (dual: the self-distillation's teacher sees it)
        self.privileged_act = self.dual = False
        self.techmask: TechMask | None = None
        self.invis_seen = False  # (--econ-masks bit 8192: an enemy unit that can turn invisible seen this game, buy_masks)
        self.buy_classes_masked = 0  # (... and the item buy classes the bit masked, summed over the game's steps)
        self.ghosts: dict[int, tuple[np.ndarray, int]] = {}  # (inputs 3) enemy unit -> its row when last seen, the step
        self.max_own = self.max_ent = 0  # the most own units and entities in view at a step (MAX_OWN, MAX_ENT: cut)

    def track_harvest(self, orders, st: dict, trees) -> None:
        """What each own worker harvests, from the step's recorded orders (step, unit, order, kind,
        x, y, target): a harvest order sets it, any other order (but the engine's own) clears it."""
        index, n_own = st["index"], st["n_own"]
        for r in orders:
            unit, order, kind, target = int(r[1]), int(r[2]), int(r[3]), int(r[6])
            k = index.get(unit)
            if k is None or k >= n_own or order in DROPPED_ORDERS:
                continue
            lab = relabel(order, kind, target in index, target in trees)
            ttype = int(st["sel"][index[target], C_TYPE]) if target in index else None
            res = harvest_resource(lab[0], lab[1], ttype) if lab is not None else None
            if res is None:
                self.assign.pop(unit, None)
            else:
                self.assign[unit] = res
                self.added(unit)

    def place_levels(self, levels: dict[int, int], enemy: dict[int, int] | None = None) -> None:
        """Research levels the player has without a research event (a late start's, set by SetResearch: late.levels;
        upgrade id -> level): View.levels (the costs, the tech mask, --obs-full's own units' upgrades) and the global
        features' upgrades, as step() sets both from an event. Until 2026-11-12 a late start set View.levels alone, and
        its upgrades read 0 in the input for the whole game but for a level researched after it (90% of the real-map
        states' sides hold research). `enemy`: the other player's (--obs-full: its units' upgrades, obsfull's
        enemy_levels, which only its research events set)."""
        self.levels.update({int(k): int(v) for k, v in levels.items()})
        for code, lv in levels.items():
            k = self.enc.upgrade_index.get(int(code))
            if k is not None:
                self.upgrades[k] = int(lv) / 3.0
        if enemy and OBS_FULL:
            _mod("obsfull").place_enemy_levels(self, enemy)

    def added(self, unit: int) -> None:
        """A unit's entry put in assign, mine_of or last_order: unless it is among the living units of the view's last
        step, the next step forgets those dicts' gone units by a full pass (step: by the units gone since otherwise)."""
        prev = self.__dict__.get("_units_prev")
        if prev is None or unit not in prev:
            self._keys_safe = False

    def note_orders(self, orders, t: int, trees: dict | None = None) -> None:
        """The player's accepted orders of step t, (unit, order id, recorded kind 0 immediate / 1 point /
        2 unit, x, y, target id): each unit's last one (the A_LAST features from step t + 1)."""
        for unit, order, kind, x, y, target in orders:
            if int(order) in DROPPED_ORDERS:
                continue
            if kind == 2 and trees and int(target) in trees:  # (a tree: the point it stands on)
                kind, (x, y) = 1, trees[int(target)]
            u = int(unit)
            v = self.last_order[u] = ((1, float(x), float(y), 0, t) if kind == 1 else
                                      (2, 0.0, 0.0, int(target), t) if kind == 2 else (0, 0.0, 0.0, 0, t))
            self.last_packed[u] = LAST_PACK.pack(u, *v)
            self.added(u)

    def record_orders(self, orders) -> None:
        """The player's orders of the last step (unit, order id, kind): train / research orders
        queue at their building (called after step(): they count from the next step on)."""
        for unit, order, kind in orders:
            if kind == 0 and order >= TYPE_CODE and unit in self.own_buildings:
                self.queued[unit] = self.queued.get(unit, 0) + 1
                if order >> 24 == 0x52:  # (a research queued behind units: under way until it starts or is cancelled, the
                    self.__dict__.setdefault("pending_research", {})[order] = (unit, getattr(self, "t_now", 0))
                    # mask had offered it again, the game refusing it; audit 11)

    def priv(self, rows: np.ndarray, opp: np.ndarray | None) -> np.ndarray:
        """The privileged block (PRIV): the opponent's player row (PLAYER_COLS) and every living unit."""
        out = np.zeros(PRIV, np.float32)
        if opp is not None:
            _, _, gold, lumber, fu, fc, upkeep = opp[:7].tolist()  # (Python's numbers: numpy's scalars' arithmetic
            # had cost more than the rest; the same quotients)
            out[:5] = gold / 1000.0, lumber / 1000.0, fu / 100.0, fc / 100.0, upkeep / 2.0
        featnative = _mod("featnative")
        if featnative.lib() is not None:  # (in C: the same numbers)
            featnative.priv_sides(_mod(""), rows, self.player, self.sign, out)
            return out
        live = rows[rows[:, C_FLAGS] & DEAD == 0]  # (the masks made once for both sides: ~5% of an actor's time before)
        fl, owner = live[:, C_FLAGS], live[:, C_OWNER]
        worker, struct, hero = fl & WORKER > 0, fl & STRUCTURE > 0, fl & HERO > 0
        army = ~worker & ~struct
        for i, who in enumerate((self.player, 1 - self.player)):
            m = owner == who
            am, hm = army & m, hero & m
            a = 5 + 9 * i
            n_army = np.count_nonzero(am)
            out[a:a + 7] = (np.count_nonzero(worker & m) / 20.0, n_army / 30.0, np.count_nonzero(struct & m) / 30.0,
                            np.count_nonzero(hm) / 3.0, live[hm, C_HLEVEL].sum() / 20.0, live[am, C_HP].sum() / 3000.0,
                            live[am, C_MAXHP].sum() / 3000.0)
            if n_army:
                out[a + 7], out[a + 8] = _frame_xy1(float(live[am, C_X].mean()), float(live[am, C_Y].mean()), self.sign)
        return out

    def remembered(self, rows: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
        """(inputs 3) The enemy units and buildings the player saw and doesn't see now: (their rows as last seen,
        seconds since), buildings first, then the most recently seen, at most MAX_GHOSTS. Each is forgotten when it is
        in sight again (then an entity as any), when its place is (within SIGHT of one of the player's units: it
        moved, or died there), a unit after MEMORY_SECONDS; one seen dying, at once."""
        p = self.player
        enemy = rows[(rows[:, C_OWNER] == 1 - p) | ((rows[:, C_OWNER] != p) & (rows[:, C_FLAGS] & STRUCTURE > 0)
                                                    if NEUTRAL else False)]  # (--neutral: the shops too)
        seen = enemy[(enemy[:, C_VIS] >> p) & 1 == 1]
        dead = seen[:, C_FLAGS] & DEAD > 0
        for i in seen[dead, C_ID].tolist():
            self.ghosts.pop(i, None)
        live = seen[~dead]
        for r in live:
            self.ghosts[int(r[C_ID])] = (r.copy(), t)
        if not self.ghosts:
            return np.zeros((0, rows.shape[1]), rows.dtype), np.zeros(0, np.float32)
        now = set(live[:, C_ID].tolist())
        mine = rows[(rows[:, C_OWNER] == p) & (rows[:, C_FLAGS] & DEAD == 0)][:, [C_X, C_Y]].astype(np.float64)
        keep, gone = [], []
        for i, (r, t0) in self.ghosts.items():
            if i in now:
                continue
            age = (t - t0) * self.step_seconds
            near = len(mine) and float(((mine - r[[C_X, C_Y]]) ** 2).sum(1).min()) < SIGHT * SIGHT
            if near or (not r[C_FLAGS] & STRUCTURE and age > MEMORY_SECONDS):
                gone.append(i)
            else:
                keep.append((not r[C_FLAGS] & STRUCTURE, age, r))
        for i in gone:
            del self.ghosts[i]
        keep.sort(key=lambda x: (x[0], x[1]))
        keep = keep[:MAX_GHOSTS]
        if not keep:
            return np.zeros((0, rows.shape[1]), rows.dtype), np.zeros(0, np.float32)
        return np.stack([r for _, _, r in keep]), np.asarray([a for _, a, _ in keep], np.float32)

    def summary(self, rows: np.ndarray, me: np.ndarray | None, t: int) -> np.ndarray:
        """--inputs-summary: the step's SUM_F summary numbers (SUMMARY's comment), from what the player sees: the enemy's
        towers and halls it saw (self.fort_known: id -> (a tower, x, y, hit points) as last seen; forgotten when seen
        dying, or when their place is in sight again without them, within SIGHT of one of the player's units, as inputs
        3's remembered buildings), the enemy's air units seen in the last MEMORY_SECONDS (self.air_seen: id -> (the step,
        type); one seen dying at once), the player's own units and the gold mines it sees or owns (the hidden plain mine
        under a haunted or entangled one is no mine), its gathered totals' last SUM_INCOME_SECONDS (self.gathered)."""
        p, e, out = self.player, 1 - self.player, np.zeros(SUM_F, np.float32)
        cost, hits_air = summary_tables()
        own = own_list(rows, p)  # (the masks' list of the player's living units: made once per rows)
        # the rows it reads beside its own (towers, halls, mines, flying units: ~10-30 of a step's ~130) picked at once,
        # read in Python's numbers (numpy's masks per kind and a mine search per worker had been ~150 us a call)
        fl = rows[:, C_FLAGS]
        pick = np.flatnonzero(isin(rows[:, C_TYPE], SUM_PICK) | (fl & FLYING > 0))
        known = self.__dict__.setdefault("fort_known", {})
        air = self.__dict__.setdefault("air_seen", {})
        now, mines = set(), []  # (mines: [id, x, y, owner] it sees or owns)
        for i, ty, o, x, y, hp, f, v in (rows[pick][:, [C_ID, C_TYPE, C_OWNER, C_X, C_Y, C_HP, C_FLAGS, C_VIS]].tolist()
                                         if len(pick) else ()):
            if o == e and (v >> p) & 1:  # (the enemy's, in sight)
                if f & FLYING and not f & STRUCTURE:
                    if f & DEAD:
                        air.pop(i, None)
                    else:
                        air[i] = (t, ty)
                elif ty in SUM_FORT_SET:
                    if f & DEAD:
                        known.pop(i, None)
                    else:
                        known[i] = (ty in SUM_TOWERS, float(x), float(y), max(hp, 0))
                        now.add(i)
            elif ty in SUM_MINE_SET and o != e and not f & (DEAD | HIDDEN_FLAG) and (o == p or (v >> p) & 1):
                mines.append((i, float(x), float(y), o))
        # the fortress
        out_of_sight = [i for i in known if i not in now]
        if out_of_sight and own:
            mine = own_alive(rows, p)[:, [C_X, C_Y]].astype(np.float64)  # (own_list's rows, kept with it)
            xy = np.array([known[i][1:3] for i in out_of_sight], np.float64)
            d = ((mine[None, :, :] - xy[:, None, :]) ** 2).sum(2).min(1)
            for i in np.asarray(out_of_sight)[d < SIGHT * SIGHT].tolist():
                del known[i]
        if known:
            ex, ey = own_start(-self.sign)  # (the enemy's start: its main hall where the game placed it)
            halls = [(x, y) for tw, x, y, _ in known.values() if not tw]
            hx, hy = min(halls, key=lambda h: (h[0] - ex) ** 2 + (h[1] - ey) ** 2) if halls else (ex, ey)
            n = hp = near = 0
            for tw, x, y, h in known.values():
                if tw:
                    n, hp = n + 1, hp + h
                    near += (x - hx) ** 2 + (y - hy) ** 2 <= SUM_NEAR_HALL ** 2
            out[0:3] = n / 10.0, hp / 5000.0, near / 10.0
        # the air
        if air:
            since = t - MEMORY_SECONDS / self.step_seconds
            for i in [i for i, (t0, _) in air.items() if t0 < since]:
                del air[i]
            out[3:5] = len(air) / 10.0, sum(cost.get(ty, 0) for _, ty in air.values()) / 3000.0
        # the player's units: those that hit air, its workers' jobs, its gold workers by mine
        mine_ids = {k[0] for k in mines}
        mine_of, assign = self.mine_of, self.assign
        n_air = v_air = lumber = idle = build = 0
        halls, gold = [], []  # (gold: (x, y, its mine or None, harvesting, within MINE_NEAR of a mine only))
        for u in own:
            ty, f, o = u[O_TYPE], u[O_FL], u[O_ORDER]
            if f & STRUCTURE:
                if ty in SUM_HALLS:
                    halls.append((u[O_X], u[O_Y]))
                continue
            if ty in hits_air and not f & (HERO | WORKER):
                n_air, v_air = n_air + 1, v_air + cost.get(ty, 0)
            worker = f & WORKER
            if (not worker and ty != GHOUL_T) or f & LOADED_FLAG:  # (a peon in a burrow gathers nothing)
                continue
            if worker and (o >= TYPE_CODE or o == REPAIR):  # (on its way to a site, constructing: features.building)
                build += 1
                continue
            uid = u[O_ID]
            job, cycle, smart = assign.get(uid), o in HARVESTING, o == SMART
            if (ty == GHOUL_T or job == "lumber") and (cycle or (smart and job is not None)):
                lumber += 1
                continue
            if ty == GHOUL_T:  # (a ghoul harvests lumber alone; otherwise it is army)
                continue
            if f & HIDDEN_FLAG or cycle or smart:  # (inside a mine; in a harvest cycle; a right-click: a wisp's at its
                k = mine_of.get(uid) if job == "gold" else None  # mine, else only one the agent sent to gold)
                gold.append((u[O_X], u[O_Y], k if k in mine_ids else None, cycle, smart and job is None))
            elif o == 0:
                idle += 1
        on = dict.fromkeys(mine_ids, 0)
        free = [k for k, w in enumerate(gold) if w[2] is None]
        if free and mines:  # (those of no known mine: the nearest mine it sees, within GOLD_MINE_NEAR, as
            mxy = np.array([m[1:3] for m in mines], np.float64)  # View.gold_workers; all at once)
            wxy = np.array([gold[k][:2] for k in free], np.float64)
            d = ((mxy[None, :, :] - wxy[:, None, :]) ** 2).sum(2)
            j = d.argmin(1)
            for k, jj, dd in zip(free, j.tolist(), d[np.arange(len(free)), j].tolist()):
                x, y, _, cycle, near_only = gold[k]
                if dd <= (MINE_NEAR if near_only else GOLD_MINE_NEAR) ** 2:
                    gold[k] = (x, y, mines[jj][0], cycle, near_only)
        for _, _, k, cycle, _ in gold:
            if k is not None:
                on[k] += 1
            elif cycle:  # (harvesting with no mine near: the trees)
                lumber += 1
        worked = [on[k] for k, x, y, owner in mines if on[k] or owner == p  # (its gold workers', its own haunted or
                  or any((x - hx) ** 2 + (y - hy) ** 2 <= GOLD_HALL_NEAR ** 2 for hx, hy in halls)]  # entangled, a hall's)
        if worked:
            out[7:9] = sum(worked) / len(worked) / MINE_WORKERS, max(worked) / MINE_WORKERS
        out[5:7] = n_air / 20.0, v_air / 3000.0
        out[9:13] = sum(on.values()) / 20.0, lumber / 20.0, idle / 10.0, build / 10.0
        # what it gathered in the last SUM_INCOME_SECONDS (the players' rows' totals: collect.PLAYER_COLS 7 and 8)
        if me is not None and len(me) > 8:
            got = self.__dict__.get("gathered")
            if got is None or (got and got[-1][0] > t):
                got = self.gathered = deque()
            g_now, l_now = int(me[7]), int(me[8])
            got.append((t, g_now, l_now))
            while got[0][0] < t - SUM_INCOME_SECONDS / self.step_seconds:
                got.popleft()
            out[13:15] = (g_now - got[0][1]) / 1000.0, (l_now - got[0][2]) / 1000.0
        return out

    def towers_seen(self) -> int:
        """--inputs-summary: the enemy towers the player knows now (View.summary's; the episode row's)."""
        return sum(1 for tw, *_ in self.__dict__.get("fort_known", {}).values() if tw)

    def creep_memory(self, rows: np.ndarray, t: int):
        """The creeps the agent knows (herorules.CreepMemory, looked at every few steps: CREEP_LOOK), made at the first
        call: --econ-masks bit 2048's camp test and --inputs-camps read the same one."""
        mem = self.__dict__.get("creeps_known")
        if mem is None:
            mem = self.creeps_known = _mod("herorules").CreepMemory()
        mem.update(rows, self.player, t)
        return mem

    def camps(self, rows: np.ndarray, events: np.ndarray, t: int) -> np.ndarray:
        """--inputs-camps: the step's CAMP_F numbers (CAMPS' comment; herorules.CampSlots, made once the memory has had
        its first look; zeros before) and the episode row's camps cleared by the player (CampSlots.deaths: the game's
        death events, logging only)."""
        mem = self.creep_memory(rows, t)
        slots = self.__dict__.get("camp_slots")
        if slots is None:
            if not mem.started:
                return np.zeros(CAMP_F, np.float32)
            slots = self.camp_slots = _mod("herorules").CampSlots(mem, self.sign)
        if len(events):
            slots.deaths(events, rows, self.player)
        return slots.values(mem, rows, self.player, t, self.step_seconds)

    def camps_cleared(self) -> list:
        """--inputs-camps: the game seconds at which the player cleared a camp (the episode row's camps_cleared_at)."""
        slots = self.__dict__.get("camp_slots")
        return list(slots.cleared_at) if slots is not None else []

    def has_hero(self, rows: np.ndarray, own_hero: np.ndarray | None = None, hero_types: list | None = None) -> bool:
        """Whether the player has had a hero (dead ones stay among the rows) or makes one now: its first is free.
        `own_hero`: the rows' mask of the player's heroes, when the caller has it (or `hero_types`: their types)."""
        if hero_types is not None:
            had = bool(hero_types)
        else:
            if own_hero is None:
                own_hero = (rows[:, C_OWNER] == self.player) & (rows[:, C_FLAGS] & HERO > 0)
            had = bool(own_hero.any())
        return (had or any(m[0] == 2 for m in self.making.values())
                or bool(getattr(self, "hiring_heroes", ())))  # (a tavern hire on its way: the first hero; audit 10)

    def revive_reserve(self, costs: np.ndarray, t: int, dead_pairs: list, done, fu: int, fc: int) -> tuple | None:
        """--econ-masks bit 2: the first dead hero (id, type) the player's altar would take now (a finished altar; its
        death REVIVE_AFTER_STEPS ago; no revival of it under way; its food free) as kept money (its order class, its
        revival's gold and lumber): the player's other paid orders masked until there is more (heroes stayed dead in
        48% of the deaths of 53 recorded training games, fgself-150..156, for a median 234 s to the game's end: in 94%
        of the steps with a hero dead the player had less gold than its revival). None: nothing to keep."""
        if not REVIVE_ALTAR_SET.intersection(int(x) for x in done):
            return None
        since, reviving = getattr(self, "dead_since", {}), getattr(self, "reviving", {})
        oix = self.enc.order_index
        for i, code in dead_pairs:
            if t - since.get(i, t) < REVIVE_AFTER_STEPS or t - reviving.get(i, -REVIVE_STEPS) < REVIVE_STEPS:
                continue
            k = oix.get((int(code), IMMEDIATE)) or oix.get((int(code), UNIT))
            if k is None or (costs[k][2] and fu + costs[k][2] > min(fc, FOOD_MAX)):  # (no food: no money held for
                continue                                                           # it, a farm may need it)
            return k, int(costs[k][0]), int(costs[k][1])
        return None

    def econ_allowed(self, rows: np.ndarray) -> np.ndarray:
        """--econ-masks: the order classes ECON_MASK leaves the player: a tech building's build order while a copy it has
        is idle (finished and making nothing: View.busy; under construction; or a worker on its way to build one),
        and its worker's train order once its workers, alive and in training, reach worker_cap for its mines."""
        enc = self.enc
        race = RACES[self.races[self.player]]
        cls = self.__dict__.get("_econ_cls")
        if cls is None or cls[0] is not enc:  # (the race's classes, once: [(type code, build class)], worker, mines)
            w, mines, _, _ = ECON_WORKERS[race]
            codes = [int.from_bytes(x.encode(), "big") for x in ECON_TECH[race]]
            tech = [(c, enc.order_index[(c, POINT)]) for c in codes if (c, POINT) in enc.order_index]
            wc = int.from_bytes(w.encode(), "big")
            cls = self._econ_cls = (enc, tech, wc, enc.order_index.get((wc, IMMEDIATE)),
                                    frozenset(int.from_bytes(m.encode(), "big") for m in mines))
        _, tech, wc, wk, mine_set = cls
        ok = np.ones(enc.n_orders, bool)
        # (one pass over the player's living units: a tech type's copies (id, flags), the build orders workers walk to,
        # the workers, the worked mines' buildings; the same counts as the masks' sums)
        copies: dict[int, list] = {}
        coming = set()
        n_workers = n_mines = 0
        for i, ty, fl, _, _, _, _, order, _ in own_list(rows, self.player):
            if ty == wc:
                n_workers += 1
            if fl & STRUCTURE:
                got = copies.get(ty)
                if got is None:
                    copies[ty] = [(i, fl)]
                else:
                    got.append((i, fl))
                if ty in mine_set:
                    n_mines += 1
            if fl & WORKER and order >= TYPE_CODE:  # (on their way to build)
                coming.add(order)
        busy = self.busy
        for c, k in tech:
            if c in coming or any(i not in busy or f & CONSTRUCTING for i, f in copies.get(c, ())):  # (a copy idle or
                ok[k] = False                                                                       # building)
        if wk is not None:
            n = n_workers + sum(1 for m in self.making.values() if m[0] == 0 and m[1] == wc)
            if n >= worker_cap(race, n_mines):
                ok[wk] = False
        return ok

    def chores(self, rows: np.ndarray, avail: np.ndarray) -> None:
        """--econ-masks bits 8, 16, 32 (DETONATE_MASK, REPAIR_MASK, MILITIA_MASK): the orders that can do nothing now out
        of `avail` (in place), from the player's units and the enemy units it sees; REPAIR_MASK also sets repair_ids,
        the ids of the buildings and machines worth a repair (play.BCAgent sends repairs to those only). (In Python's
        numbers over own_list's rows, the enemy's only when a test needs them: the same doubles as numpy's.)"""
        oix = self.enc.order_index
        race = RACES[self.races[self.player]]
        p = self.player
        own = own_list(rows, p)
        seen: list | None = None  # (the enemy's living units it sees, not buildings: (x, y, flags), when asked for)

        def enemy() -> list:
            nonlocal seen
            if seen is None:
                fl = rows[:, C_FLAGS]
                m = (fl & (DEAD | STRUCTURE) == 0) & (rows[:, C_OWNER] == 1 - p) & ((rows[:, C_VIS] >> p) & 1 == 1)
                seen = [(float(x), float(y), f) for x, y, f in rows[m][:, (C_X, C_Y, C_FLAGS)].tolist()]
            return seen

        def near(units: list, d: float, among: list | None = None) -> list:
            """Per unit (own_list's rows): an enemy unit (of `among`'s (x, y), else any it sees) within d of it."""
            if not units:
                return []
            pts = [(x, y) for x, y, _ in enemy()] if among is None else among
            if not pts:
                return [False] * len(units)
            dd = d * d
            return [_near_any(float(u[O_X]), float(u[O_Y]), pts, dd) for u in units]

        def mask(keys, ok: bool) -> None:
            if not ok:
                for k in keys:
                    c = oix.get(k)
                    if c is not None:
                        avail[c] = False
        if DETONATE_MASK and race == "nightelf":
            wisps = [u for u in own if u[O_TYPE] == WISP_T]
            summons = [(x, y) for x, y, f in enemy() if f & SUMMONED] if wisps else []
            mask(((DETONATE, POINT), (DETONATE, UNIT)), any(near(wisps, DETONATE_NEAR, summons)))
        if REPAIR_MASK:
            cand = [u for u in own if (u[O_FL] & STRUCTURE or u[O_TYPE] in REPAIR_MACHINES) and not u[O_FL] & CONSTRUCTING
                    and u[O_HP] < u[O_MAXHP]]
            low = [u[O_HP] < REPAIR_BELOW * u[O_MAXHP] for u in cand]
            hit = iter(near([u for u, lo in zip(cand, low) if not lo], UNDER_ATTACK_NEAR))  # (the rest: under attack?)
            need = [u[O_ID] for u, lo in zip(cand, low) if lo or next(hit)]
            self.repair_ids = set(need)
            mask(((REPAIR, UNIT), (REPAIR, POINT)), len(need) > 0)
        if MILITIA_MASK and race == "human":
            halls = [u for u in own if u[O_TYPE] in HUMAN_HALLS and not u[O_FL] & CONSTRUCTING]
            militia = any(u[O_TYPE] == MILITIA_T for u in own)
            mask(((TOWNBELL_ON, IMMEDIATE), (MILITIA_CONVERT, UNIT), (MILITIA_CALL, IMMEDIATE)), any(near(halls, MILITIA_NEAR)))
            mask(((TOWNBELL_OFF, IMMEDIATE), (MILITIA_UNCONVERT, UNIT), (MILITIA_OFF, IMMEDIATE)), militia)
        if BURROW_MASK and race == "orc":
            burrows = [u for u in own if u[O_TYPE] == BURROW_T and not u[O_FL] & CONSTRUCTING]
            halls = [u for u in own if u[O_TYPE] in ORC_HALLS and not u[O_FL] & CONSTRUCTING]
            mask(((BATTLESTATIONS, IMMEDIATE), (BOARD, UNIT)), any(near(burrows + halls, MILITIA_NEAR)))
            self.burrows_safe = {u[O_ID] for u, n in zip(burrows, near(burrows, MILITIA_NEAR)) if not n}

    def futile(self, rows: np.ndarray, avail: np.ndarray, t: int) -> None:
        """--econ-masks bit 64 (FUTILE_MASK): the orders no unit of the player's can give now with the game taking it,
        out of `avail` (in place) at step t: a harvest while its haunted or entangled mines are full, Death Coil and Holy
        Light with no unit it sees to take them, an item slot's immediate use with no hero holding an item there that it
        can use so (the per-unit and per-target checks: play.BCAgent). (The mines' workers picked once a step, the
        spells' targets in one pass (spell_any), the heroes as own_heroes' lists: the same answers.)"""
        oix = self.enc.order_index
        race = RACES[self.races[self.player]]
        p = self.player

        def off(keys) -> None:
            for k in keys:
                c = oix.get(k)
                if c is not None:
                    avail[c] = False
        mined = MINED_MINES.get(race)
        if mined is not None and avail[oix.get((HARVEST, UNIT), 0)]:
            full = self.__dict__.get("full_mines") or {}  # (play.BCAgent.accepted: a mine's refused harvest, its step)
            counts = _mod("featnative").mine_counts(rows, p, mined, _MINING, MINE_NEAR, self)  # (in C: (id, workers))
            if counts is not None:  # (a mine with room: fewer than MINE_WORKERS working it, not refused lately)
                room = any(k < MINE_WORKERS and not 0 <= t - full.get(i, -MINE_FULL_STEPS) < MINE_FULL_STEPS
                           for i, k in counts)
            else:
                mines = [u for u in own_list(rows, p) if u[O_TYPE] == mined and not u[O_FL] & CONSTRUCTING]
                room, wx = False, None
                for m in mines:
                    if 0 <= t - full.get(m[O_ID], -MINE_FULL_STEPS) < MINE_FULL_STEPS:
                        continue
                    if wx is None:  # (the player's workers at work in a mine: mine_workers' rows, once)
                        own = own_alive(rows, p)
                        w = own[own[:, C_FLAGS] & WORKER > 0]
                        working = isin(w[:, C_ORDER], _MINING) | (w[:, C_FLAGS] & HIDDEN_FLAG > 0)
                        wx, wy = w[working, C_X], w[working, C_Y]
                    if int((np.hypot(wx - m[O_X], wy - m[O_Y]) < MINE_NEAR).sum()) < MINE_WORKERS:
                        room = True
                        break
            if not room:
                off(((HARVEST, UNIT),))
        spells = None
        for o in FUTILE_SPELLS:
            c = oix.get((o, UNIT))
            if c is not None and avail[c]:
                if spells is None:
                    spells = spell_any(rows, p, self)
                if not spells[o]:
                    avail[c] = False  # (the caster itself no target: its kind's units of the player's left out)
        heroes = None
        for k in range(6):
            c = oix.get((USESLOT + k, IMMEDIATE))
            if c is not None and avail[c]:
                heroes = own_heroes(rows, p) if heroes is None else heroes
                if not any(item_use_now(h[C_ITEM0 + k], h) for h in heroes):
                    avail[c] = False

    def gold_workers(self, rows: np.ndarray, t: int) -> GoldCount | None:
        """--econ-masks bit 512 (GOLD_CAP): the step's gold workers of a human or orc player at the plain gold mines
        (GoldCount; made once per rows, kept as self.gold), and the engine's workers (self.auto_gold: worker -> the step
        it started); None for the other races. Called every step (View.step): a worker's start is a harvest or a
        right-click it did not have at the step before."""
        race = RACES[self.races[self.player]]
        wt = GOLD_CAP_WORKERS.get(race)
        if wt is None:
            return None
        g = self.__dict__.get("gold")
        if g is not None and g.rows is rows:
            return g
        m = rows[(rows[:, C_TYPE] == GOLD_MINES[0]) & (rows[:, C_FLAGS] & DEAD == 0)]
        ids, mxy = m[:, C_ID].tolist(), m[:, [C_X, C_Y]].astype(np.float64)
        mines = {i: (x, y) for i, (x, y) in zip(ids, mxy.tolist())}
        own = own_list(rows, self.player)
        hall_types = GOLD_CAP_HALLS[race]
        halls = [(float(u[O_X]), float(u[O_Y])) for u in own if u[O_TYPE] in hall_types]
        hall: dict[int, tuple | None] = {}
        for k, (mx, my) in mines.items():
            best = None
            for hx, hy in halls:
                d = (hx - mx) ** 2 + (hy - my) ** 2
                if d <= GOLD_HALL_NEAR ** 2 and (best is None or d < best[0]):
                    best = (d, (hx, hy))
            hall[k] = best[1] if best is not None else None
        assign, mine_of, last = self.assign, self.mine_of, self.last_order
        held = self.__dict__.get("held_jobs") or {}
        prev = self.__dict__.get("_gold_prev") or ()
        auto = self.__dict__.setdefault("auto_gold", {})
        on: dict[int, list] = {k: [] for k in mines}
        far: dict[int, list] = {k: [] for k in mines}
        of, hidden, pos, harvesting = {}, set(), {}, set()
        counted, nearest = [], []  # (the gold workers: (id, x, y, inside, its mine or None: the nearest's to find))
        for u in own:
            if u[O_TYPE] != wt or u[O_FL] & LOADED_FLAG:  # (a peon in a burrow gathers nothing: out of auto_gold below)
                continue
            uid, order, inside = u[O_ID], u[O_ORDER], u[O_FL] & HIDDEN_FLAG > 0
            cycle, a = order in _GOLD_CYCLE, assign.get(uid)
            if a is None and uid in held:  # (its job before a call to arms, a militia's back to work or a burrow
                if cycle or inside:        # (play.BCAgent.accepted: those orders clear it): back at the harvest it had
                    a = assign[uid] = held.pop(uid)  # by itself, it does that job again (BACK_TO_WORK_CALLS)
                    self.added(uid)
                elif order == 0:  # (idle: a militia's own end after 45 s; the engine's harvest then is its own)
                    del held[uid]
            busy = cycle or order == SMART or inside
            if busy:
                harvesting.add(uid)
            if a is not None or not busy:
                auto.pop(uid, None)  # (the agent's now, or out of the harvest)
            elif uid not in prev and not inside and (uid not in last or last[uid][4] < t - 1):
                auto[uid] = t  # (a harvest started with no order of the agent's: the engine's)
            if a == "lumber" or not (inside or (a == "gold" and (cycle or order == SMART))
                                     or (a is None and (cycle or uid in auto))):
                continue
            k = mine_of.get(uid) if a == "gold" else None
            w = (uid, float(u[O_X]), float(u[O_Y]), inside, k if k in mines else None)
            counted.append(w)
            if w[4] is None:
                nearest.append(len(counted) - 1)
        if nearest and ids:  # (the plain mine nearest each worker of no known mine, within GOLD_MINE_NEAR: the first
            wxy = np.array([counted[j][1:3] for j in nearest], np.float64)  # of the nearest, as argmin)
            d = ((mxy[None, :, :] - wxy[:, None, :]) ** 2).sum(2)
            best = d.argmin(1)
            for j, b, dd in zip(nearest, best.tolist(), d[np.arange(len(nearest)), best].tolist()):
                if dd <= GOLD_MINE_NEAR ** 2:
                    counted[j] = counted[j][:4] + (ids[b],)
        for uid, x, y, inside, k in counted:
            if k is None:
                continue
            on[k].append(uid)
            of[uid] = k
            pos[uid] = (x, y)
            if inside:
                hidden.add(uid)
            elif (mines[k][0] - x) ** 2 + (mines[k][1] - y) ** 2 >= GOLD_WALK_FAR ** 2:
                far[k].append(uid)
        for uid in [w for w in auto if w not in harvesting]:  # (gone, loaded or out of the harvest)
            del auto[uid]
        self._gold_prev = harvesting
        g = self.gold = GoldCount(rows, mines, on, far, hall, of, hidden, pos)
        return g

    def gold_full(self, avail: np.ndarray) -> None:
        """--econ-masks bit 512: the harvest order on a unit out of `avail` (in place) while every mine a hall of the
        player's works has its gold workers (this step's gold_workers; play.BCAgent checks each order's own mine)."""
        g = self.__dict__.get("gold")
        c = self.enc.order_index.get((HARVEST, UNIT))
        if g is None or c is None or not avail[c]:
            return
        worked = [k for k, h in g.hall.items() if h is not None]
        if worked and all(g.full(k) for k in worked):
            avail[c] = False
            self.gold_full_steps = getattr(self, "gold_full_steps", 0) + 1

    def item_slots(self, rows: np.ndarray, avail: np.ndarray) -> None:
        """--shop-items: each slot's use (immediate, on a unit, on a point) out of `avail` (in place) while no hero of the
        player's holds an item in that slot that takes it (shopitems.use_ok; the per-hero check: play.BCAgent)."""
        heroes = own_heroes(rows, self.player)  # (lists of Python's numbers: use_ok reads them as it read the rows)
        use_ok = _mod("shopitems").use_ok
        oix = self.enc.order_index
        for k in range(6):
            for kind in (IMMEDIATE, UNIT, POINT):
                c = oix.get((USESLOT + k, kind))
                if c is not None and avail[c] and not any(use_ok(h[C_ITEM0 + k], kind, h) for h in heroes):
                    avail[c] = False

    def buy_masks(self, rows: np.ndarray, avail: np.ndarray | None, t: int) -> None:
        """--econ-masks bit 8192 (shopitems.buy_masked): invis_seen (an enemy unit of shopitems.INVIS_TYPES the player
        sees, once this game), then each item's buy class out of `avail` (in place; None: that alone) while no hero of
        the player's may buy it now: no shop that sells it within shopitems.BUY_NEAR of the hero (its race's finished
        shop with what the item needs, the goblin merchant with the item in stock: shopitems.sold_near), dust before
        invis_seen, the tome of retraining, a second town portal or dust held. The network's mask, acting and the update
        alike; the hero given the order checked again by play.BCAgent.commands. buy_classes_masked: the classes taken out
        here, summed over the game's steps."""
        si, p = _mod("shopitems"), self.player
        if not self.invis_seen:
            other = rows[(rows[:, C_OWNER] == 1 - p) & ((rows[:, C_VIS] >> p) & 1 == 1)]
            self.invis_seen = bool(len(other)) and bool(isin(other[:, C_TYPE], si.INVIS_SORTED).any())
        if avail is None:
            return
        classes = self.enc.__dict__.get("buy_classes")
        if classes is None:
            classes = self.enc.buy_classes = si.buy_classes(self.enc.vocab)
        live = [x for x in classes if x[0] < len(avail) and avail[x[0]]]
        heroes = own_heroes(rows, p) if live else []
        if not heroes:  # (no hero: no unit type may give them, the allowed table)
            return
        race = RACES[self.races[p]]
        shop = int.from_bytes(si.RACE_SHOPS[race].encode(), "big")
        own = own_list(rows, p)
        shops = [(u[O_X], u[O_Y]) for u in own if u[O_TYPE] == shop and not u[O_FL] & CONSTRUCTING]
        m = rows[(rows[:, C_TYPE] == si.MERCHANT_T) & (rows[:, C_FLAGS] & DEAD == 0)]
        merchants = m[:, [C_X, C_Y]].tolist() if len(m) else []
        dd = si.BUY_NEAR * si.BUY_NEAR
        near = [(any((h[C_X] - x) ** 2 + (h[C_Y] - y) ** 2 <= dd for x, y in shops),
                 any((h[C_X] - x) ** 2 + (h[C_Y] - y) ** 2 <= dd for x, y in merchants)) for h in heroes]
        if not any(a or b for a, b in near):  # (no hero by a shop, most steps: heroes are within 1,500 of the merchant in
            for c, _, _ in live:              # 1% of the captured states, within 900 of their own shop in 8-14%)
                avail[c] = False
            self.buy_classes_masked += len(live)
            return
        now = t * self.step_seconds
        have: list = []

        def done() -> set:  # (the player's finished buildings as techtree.counts_as: only for an item's needs, once)
            if not have:
                have.append(_mod("techtree").counts_as({rawcode(u[O_TYPE]) for u in own
                                                        if u[O_FL] & STRUCTURE and not u[O_FL] & CONSTRUCTING}, race))
            return have[0]
        for c, item, name in live:
            if not any(si.buy_masked(item, h, self.invis_seen) is None and si.sold_near(name, race, a, b, now, done)
                       for h, (a, b) in zip(heroes, near)):
                avail[c] = False
                self.buy_classes_masked += 1

    def tech_allowed(self, rows: np.ndarray, built: np.ndarray | None = None, own_hero: np.ndarray | None = None,
                     dead_rows: np.ndarray | None = None, done_types: list | None = None, hero_types: list | None = None,
                     dead_pairs: list | None = None) -> np.ndarray:
        """--tech-mask: the order classes the player has the tech for (TechMask), from its finished buildings,
        research, heroes (dead ones too: they count) and what it makes now. `built`, `own_hero`, `dead_rows`: the
        rows' masks of the player's living buildings and of its heroes, its dead heroes' rows, when the caller has
        them (View.step: made once a step for this and the other masks; or `done_types`, `hero_types` and `dead_pairs`,
        its finished buildings' and heroes' types and its dead heroes' [id, type]s: featnative.side's)."""
        if self.techmask is None:
            self.techmask = TechMask(self.enc.vocab, RACES[self.races[self.player]])
        if done_types is not None:
            done, heroes = frozenset(done_types), frozenset(hero_types)
        else:
            if built is None:
                own, fl = rows[:, C_OWNER] == self.player, rows[:, C_FLAGS]
                built, own_hero = own & (fl & STRUCTURE > 0) & (fl & DEAD == 0), own & (fl & HERO > 0)
                dead_rows = rows[own_hero & (fl & DEAD > 0)]
            done = frozenset(rows[built & (rows[:, C_FLAGS] & CONSTRUCTING == 0), C_TYPE].tolist())
            heroes = frozenset(rows[own_hero, C_TYPE].tolist())
            dead_pairs = dead_rows[:, [C_ID, C_TYPE]].tolist() if len(dead_rows) else []
        making = frozenset(m[1] for m in self.making.values() if m[0] == 2) | frozenset(getattr(self, "hiring_heroes", ()))
        # (a tavern hire on its way counts as a hero: the altar's free hero had been trained during the walk, the tavern
        # hero then a second without tier 2; 0 of 1,630 targets with a tavern first hero got one first; audit 10)
        since = getattr(self, "dead_since", {})  # (a hero's revival: the game takes it ~7 s after its death; the mask
        reviving = getattr(self, "reviving", {})  # (a revival under way: an altar took its order; audit 6)
        dead = frozenset(c for i, c in dead_pairs
                         if self.t_now - since.get(i, self.t_now) >= REVIVE_AFTER_STEPS
                         and self.t_now - reviving.get(i, -REVIVE_STEPS) >= REVIVE_STEPS) - making if dead_pairs \
            else frozenset()  # had allowed it at once: ~30 refused a game; audit 5. None dead: most steps)
        pending = getattr(self, "pending_research", {})
        for code in [c for c, (b, t0) in pending.items() if b not in self.own_buildings or self.t_now - t0 > 240]:
            del pending[code]  # (its building gone, or two minutes on: given up)
        researching = frozenset(m[1] for m in self.making.values() if m[0] == 3) | frozenset(pending)
        if any(m[0] == 4 for m in self.making.values()):  # (a tier under way: its next type not again, as research;
            up = _mod("techtree").tree().upgrades  # refused ~400-580 a tier type in fgself-146; audit 10)
            researching |= frozenset(int.from_bytes(to.encode(), "big") for m in self.making.values() if m[0] == 4
                                     for to in up.get(rawcode(m[1]), ()))
        now = self.t_now * self.step_seconds
        key = (done, heroes | making, dead, researching, tuple(sorted(self.levels.items())), self.techmask.stocked(now))
        if key == getattr(self, "_tech_key", None):  # (the type codes as they are: their names only when it changed)
            return self._tech_ok
        self._tech_key = key
        self._tech_ok = self.techmask.allowed(frozenset(rawcode(c) for c in done),
                                              {rawcode(k): v for k, v in self.levels.items()},
                                              frozenset(rawcode(c) for c in heroes | making),
                                              frozenset(rawcode(c) for c in researching), now,
                                              frozenset(rawcode(c) for c in dead))
        return self._tech_ok

    def last_features(self, f: np.ndarray, sel: np.ndarray, ids: list, n_own: int, t: int) -> None:
        """The A_LAST features of the view's own units (the first n_own of `sel`, `ids` their ids) in `f`, in place:
        each one's last order (View.note_orders) relative to it, its kind and its age. In C (featnative.last_features)
        from last_packed's records, which note_orders and step's pruning keep with last_order (a writer of last_order
        that leaves them apart: the counts differ, and this Python runs); else in Python's floats, written a column at a
        time. (A unit at a time with numpy's scalars and np.clip had been ~1M instructions a side-step at ~30 own
        units; the same double arithmetic either way, clipped alike, and the same float32 roundings.)"""
        packed = self.__dict__.get("last_packed")
        if packed is not None and len(packed) == len(self.last_order) and _mod("featnative").last_features(
                f, sel, n_own, packed, t, self.sign, A_LAST, LAST_SCALE, LAST_AGE, self):
            return  # (in C: the same numbers)
        f[:n_own, A_LAST + 4] = 1.0  # (never ordered: long ago)
        get = self.last_order.get
        hits = [(k, lo) for k, lo in enumerate(map(get, ids[:n_own])) if lo is not None]
        if not hits:
            return
        index = {u: k for k, u in enumerate(ids)}
        xs, ys = sel[:, C_X].tolist(), sel[:, C_Y].tolist()
        sign = self.sign
        ages, aged = [], []
        pk, px, py = [], [], []
        kk, kc = [], []
        for k, (kind, x, y, target, t0) in hits:
            aged.append(k)
            ages.append(min(1.0, (t - t0) / LAST_AGE))
            j = index.get(target) if kind == 2 else None
            if j is not None:  # (a target out of sight: its kind only)
                x, y = float(xs[j]), float(ys[j])
            if kind == 1 or j is not None:
                vx = sign * (x - xs[k]) / LAST_SCALE
                vy = (y - ys[k]) / LAST_SCALE
                pk.append(k)
                px.append(-2.0 if vx < -2.0 else 2.0 if vx > 2.0 else vx)  # (np.clip's, no NaN here)
                py.append(-2.0 if vy < -2.0 else 2.0 if vy > 2.0 else vy)
            if kind:
                kk.append(k)
                kc.append(A_LAST + 1 + kind)
        f[aged, A_LAST + 4] = ages
        if pk:
            f[pk, A_LAST] = px
            f[pk, A_LAST + 1] = py
        if kk:
            f[kk, kc] = 1.0

    def step(self, rows: np.ndarray, me: np.ndarray | None, events: np.ndarray, t: int,
             opp: np.ndarray | None = None) -> dict:
        """rows: this step's units (UNIT_COLS), me: the player's row (PLAYER_COLS) or None, events:
        this step's (step, kind, a, b, c)."""
        enc, player = self.enc, self.player
        # (in C, featnative.view_step and side: the masks below and the entities in two calls, the same numbers; the
        # numpy code for the remembered enemies and the privileged view, or without the library)
        featnative = _mod("featnative")
        fast = A_HID < 0 and not PRIVILEGED and INPUTS < 3 and featnative.lib() is not None
        if fast:
            pk = featnative.side(rows, player, fresh=True, owner=self)
            n_built, n_alive, n_dead, n_heroes, n_done, army_n = pk[:6]
            o = 9
            built_ids, o = pk[o:o + n_built], o + n_built
            alive_ids, o = pk[o:o + n_alive], o + n_alive
            dead3, o = pk[o:o + 3 * n_dead], o + 3 * n_dead
            hero_types, o = pk[o:o + n_heroes], o + n_heroes
            done_types, o = pk[o:o + n_done], o + n_done
            mix_types = pk[o:o + pk[6]]
            own = fl = own_alive = built = own_hero = dead = None
        else:
            own, fl = rows[:, C_OWNER] == player, rows[:, C_FLAGS]
            own_alive = own & (fl & DEAD == 0)
            built = own_alive & (fl & STRUCTURE > 0)
        # the player's buildings standing now; what it knew of the others' production forgotten (a building that died
        # mid-research had kept that research masked for the game, and its id, given to an enemy unit later, that
        # unit's production; audit 3)
        self.own_buildings = set(built_ids) if fast else set(rows[built, C_ID].tolist())
        for d in (self.making, self.queued):  # (the keys gone by a set difference: the dicts as a loop leaves them)
            for k in d.keys() - self.own_buildings:
                del d[k]
        self.busy &= self.own_buildings
        units = set(alive_ids) if fast else set(rows[own_alive, C_ID].tolist())
        # (a unit gone: what it harvested, its mine and its last order forgotten, not given to the next unit with its id:
        # ~72 reuses a game; audit 4. Their keys are all among the last step's living units unless added() said
        # otherwise: then the units gone since are the keys to forget, the same as a pass over each dict)
        prev = self.__dict__.get("_units_prev")
        if prev is not None and self.__dict__.get("_keys_safe"):
            gone = prev - units
            if gone:
                for d in (self.assign, self.mine_of, self.last_order, self.last_packed, self.__dict__.get("held_jobs") or {}):
                    for k in gone:
                        d.pop(k, None)
        else:
            for d in (self.assign, self.mine_of, self.last_order, self.last_packed, self.__dict__.get("held_jobs") or {}):
                for k in d.keys() - units:
                    del d[k]
        self._units_prev, self._keys_safe = units, True
        events = events.tolist() if isinstance(events, np.ndarray) else events  # (Python's numbers for the loops below:
        # the same values)
        for r in events:  # production started / ended at a building of the player's (an enemy's: unseen)
            kind, a = int(r[1]), int(r[2])
            if a not in self.own_buildings:
                continue
            if kind in PRODUCTION_START:
                self.busy.add(a)
                if a in self.own_buildings:
                    code = int(r[3])
                    self.making[a] = (3 if kind == 8 else 4 if kind == 11 else 2 if code >> 24 < 0x61 else
                                      0 if code in WORKER_TYPES else 1, code)  # (a hero's id: upper case)
            elif kind in PRODUCTION_END:
                self.busy.discard(a)
                if self.queued.get(a, 0) > 0:
                    self.queued[a] -= 1
                m = self.making.get(a)  # (a unit's end: the one made, its type c; a cancel's: b. Research, a tier: any)
                if m is not None and (m[0] >= 3 or m[1] == int(r[4] if kind == TRAIN_FINISH else r[3])):
                    del self.making[a]
            if kind == RESEARCH_FINISH and a in self.own_buildings:
                self.levels[int(r[3])] = int(r[4])
            if kind in (8, 10):  # (research started or cancelled: no longer queued)
                getattr(self, "pending_research", {}).pop(int(r[3]), None)
        lumber = self.lumber_now = {u for u, r in self.assign.items() if r == "lumber"}  # (the step's choppers: the
        if fast:  # (its dead heroes: type, id, level)                              # teacher's too, play_one)
            dead_types, dead_ids = dead3[0::3], dead3[1::3]
            self.dead_heroes = dict(zip(dead_types, dead_ids))
            ids = set(dead_ids)
        else:
            own_hero = own & (fl & HERO > 0)  # (and the dead ones' rows: for the masks below too)
            dead = rows[own_hero & (fl & DEAD > 0)]
            self.dead_heroes = {int(t): int(i) for t, i in dead[:, [C_TYPE, C_ID]].tolist()}
            ids = set(dead[:, C_ID].tolist())
        since = self.__dict__.setdefault("dead_since", {})
        for i in ids:
            since.setdefault(i, t)
        for i in [i for i in since if i not in ids]:
            del since[i]
        for i in [i for i in getattr(self, "reviving", {}) if i not in ids]:
            del self.reviving[i]  # (alive again)
        priv = None  # (the privileged view: every enemy unit; acting on it, or beside the player's for distillation)
        if fast:
            sel, n_own, f, types, cur, vk, pv = featnative.view_step(enc, _mod(""), self, rows, player, self.sign,
                                                                     (self.queued, self.busy, self.making), lumber, True)
            n, _, n_enemy, n_neutral, own_all, nbw, nrw, nfr = vk[:8]
            enc.ghost0 = min(n, n_own + n_enemy + n_neutral)
            enc.counts = (own_all, n_own + n_enemy + n_neutral)
            self._marks = (vk[8:8 + nbw], vk[8 + nbw:8 + nbw + nrw], vk[8 + nbw + nrw:8 + nbw + nrw + nfr])
            self.max_own, self.max_ent = max(self.max_own, enc.counts[0]), max(self.max_ent, enc.counts[1])
            ids = sel[:, C_ID].tolist()
        else:
            if PRIVILEGED and (self.privileged_act or self.dual):
                priv = enc.entities(rows, player, self.sign, (self.queued, self.busy, self.making), lumber, omniscient=True)
            sel, n_own, f, types, cur = enc.entities(rows, player, self.sign, (self.queued, self.busy, self.making), lumber,
                                                     self.remembered(rows, t) if INPUTS >= 3 and not self.privileged_act else None)
            if priv is not None and self.privileged_act:
                sel, n_own, f, types, cur = priv
            self.max_own, self.max_ent = max(self.max_own, enc.counts[0]), max(self.max_ent, enc.counts[1])
            ids, hp = sel[:, C_ID].tolist(), sel[:, C_HP]
            was, was_hp = self.hp_last
            j = np.minimum(np.searchsorted(was, sel[:, C_ID]), max(len(was) - 1, 0))
            last = np.where(was[j] == sel[:, C_ID], was_hp[j], hp).astype(np.float32) if len(was) else hp.astype(np.float32)
            f[:, A_HPD] = np.minimum(np.maximum((hp - last) / np.maximum(sel[:, C_MAXHP], 1), -1.0), 1.0)  # (0: not in
            # view the last step; np.clip's own overhead was most of it)
            o = np.argsort(sel[:, C_ID], kind="stable")
            self.hp_last = (sel[o, C_ID], hp[o])
            self._marks = None
        if OBS_FULL:  # (--obs-full: the block for the entities in view, then corpses, items on the ground and area
            # spells in progress after them: obsfull.apply)
            sel, f, types, cur = _mod("obsfull").apply(self, rows, events, t, sel, n_own, f, types, cur)
            ids = sel[:, C_ID].tolist()
        if self.active_f > A_LAST:  # (a per-unit pass: skipped when the run does not use them, --features)
            self.last_features(f, sel, ids, n_own, t)
        for r in events:  # research done (by one of the player's buildings)
            if r[1] == RESEARCH_FINISH and int(r[2]) in self.own_buildings and int(r[3]) in enc.upgrade_index:
                self.upgrades[enc.upgrade_index[int(r[3])]] = r[4] / 3.0
        g = np.zeros(enc.G, np.float32)
        if me is not None:
            _, _, gold, lumber, fu, fc, upkeep = me[:7].tolist()  # (Python's numbers, as View.priv's)
            g[:6] = gold / 1000.0, lumber / 1000.0, fu / 100.0, fc / 100.0, upkeep / 2.0, t / 1800.0
        g[6 + self.races[player]] = 1
        g[6 + len(RACES) + self.races[1 - player]] = 1
        g[6 + 2 * len(RACES):enc.G0] = self.upgrades
        if self.z is not None and enc.ZD:
            g[enc.G0:enc.G0 + enc.ZD] = self.z
        if INPUTS >= 2:  # the clock (inputs 2)
            hour = (START_HOUR + t * self.step_seconds * 24.0 / DAY_SECONDS) % 24.0
            ang = 2.0 * math.pi * hour / 24.0
            x = enc.G0 + enc.ZD
            g[x:x + 3] = math.sin(ang), math.cos(ang), float(hour < DAWN or hour >= DUSK)
            if enc.SUM:  # (--inputs-summary: after the clock)
                g[x + 3:x + 3 + enc.SUM] = self.summary(rows, me, t)
            if enc.CAMPS:  # (--inputs-camps: after the summary's)
                g[x + 3 + enc.SUM:x + 3 + enc.SUM + enc.CAMPS] = self.camps(rows, events, t)
        at = enc.G0 + enc.ZD + enc.GX
        if fast:  # (View.priv's numbers: the per-side block made by view_step)
            if opp is not None:
                _, _, o_gold, o_lumber, o_fu, o_fc, o_upkeep = opp[:7].tolist()
                pv[:5] = o_gold / 1000.0, o_lumber / 1000.0, o_fu / 100.0, o_fc / 100.0, o_upkeep / 2.0
            g[at:at + PRIV] = pv
        else:
            g[at:at + PRIV] = self.priv(rows, opp)
        if enc.VT and self.tax is not None:  # (--value-tax: the game's taxes, the value's alone)
            g[at + PRIV:] = self.tax
        avail = self.costs_now = None
        free = enc.costs is not None and not (self.has_hero(rows, hero_types=hero_types) if fast
                                              else self.has_hero(rows, own_hero))
        self.free_hero = free  # (the agent's step budget: the same costs, play.BCAgent.commands)
        if enc.costs is not None:  # what the player can pay for now (orders beyond it are masked)
            c = (enc.costs_first if free else
                 _revive(enc, list(zip(dead_types, dead3[2::3]))) if fast else revive_costs(enc, rows, self.player, dead))
            c = enc.at_levels(c, self.levels)  # (a research's next level: costs.research_steps; the agent's budget too)
            self.costs_now = c
            gold, lumber, fu, fc = (int(me[2]), int(me[3]), int(me[4]), int(me[5])) if me is not None else (0, 0, 0, 0)
            # (an expand order on its way keeps no money: the game takes a building's cost at its order, and the hall's
            # cost kept again during the walk had masked every paid order for 25-60 s, a penalty on expanding; the
            # pending expand only blocks a second one, below; audit 8)
            k = getattr(self, "hire_class", None)  # (a tavern hero's hire on its way: paid at the sale, play.BCAgent; the
            hire = None if k is None or getattr(self, "hire_free", False) else (k, int(c[k][0]), int(c[k][1]))  # first free)
            rv = self.revive_kept = (None if not REVIVE_RESERVE or not (len(dead3) if fast else len(dead)) else
                                     self.revive_reserve(c, t, list(zip(dead_ids, dead_types)) if fast
                                                         else dead[:, [C_ID, C_TYPE]].tolist(),
                                                         done_types if fast else rows[built & (fl & CONSTRUCTING == 0), C_TYPE],
                                                         fu, fc))
            late = self.__dict__.get("late_kept")  # (the late second mine's hall while its army takes the camp,
            kept = [r for r in (self.reserve, hire, rv, late) if r is not None]  # lateexpand.LateExpand.step)
            avail = featnative.afford(c, gold, lumber, fu, fc, kept, self) if fast else None
            if avail is None:
                avail = affordable(c, gold, lumber, fu, fc, self.reserve, hire, (rv, late))
            if self.hold_until is not None and t < self.hold_until:  # (a spec's hold_spending: no paid order yet)
                avail &= (c[:, 0] <= 0) & (c[:, 1] <= 0)
            if enc.tech:  # (--tech-mask)
                self.t_now = t
                avail &= (self.tech_allowed(rows, done_types=done_types, hero_types=hero_types,
                                            dead_pairs=list(zip(dead_ids, dead_types))) if fast
                          else self.tech_allowed(rows, built, own_hero, dead))
        if avail is not None and ECON_MASK:  # (--econ-masks: no idle tech building's copy, no worker past the mines')
            avail &= self.econ_allowed(rows)
        if avail is not None and (DETONATE_MASK or REPAIR_MASK or MILITIA_MASK or BURROW_MASK):  # (bits 8-32, 128: chores)
            self.chores(rows, avail)
        if avail is not None and FUTILE_MASK:  # (--econ-masks bit 64: orders the game refuses)
            self.futile(rows, avail, t)
        if GOLD_CAP and RACES[self.races[player]] in GOLD_CAP_WORKERS:  # (--econ-masks bit 512: the human and orc mines'
            self.gold_workers(rows, t)                                   # gold workers every step; all full: no harvest)
            if avail is not None:
                self.gold_full(avail)
        if CAMP_MASK:  # (--econ-masks bit 2048: the creeps the agent knows, looked at every few steps; their camps are
            self.creep_memory(rows, t)  # read at a hero's attack order, play.BCAgent._into_camp; --inputs-camps' look
            # above, this step's already)
        if avail is not None and ORDER_MASKS & 2:  # (--order-masks 2: a toggle against its state, ordermasks.Toggles)
            tg = self.__dict__.get("toggles")
            if tg is None:
                tg = self.toggles = _mod("ordermasks").Toggles(enc)
            tg.step(rows, player, events, avail)
        if avail is not None and SHOP_ITEMS:  # (--shop-items: a slot's use only in a form an item held there takes)
            self.item_slots(rows, avail)
        if avail is not None and FULL_VOCAB and enc.vocab.get("full_vocab"):  # (--full-vocab: its orders only while a
            checks = enc.__dict__.get("full_checks")  # unit of the player's can give them: mana, cooldown, a partner,
            if checks is None:  # an item, a shop, the goblin laboratory; fullvocab.Checks)
                checks = enc.full_checks = _mod("fullvocab").Checks(enc.vocab)
            checks.mask(self, rows, avail, t)
        if BUY_MASK:  # (--econ-masks bit 8192: no detours, no futile buys; the enemy that can turn invisible, every step)
            self.buy_masks(rows, avail, t)
        if avail is not None and enc.expand_class is not None:  # (--macros: expand, while the natural is free and
            site = _mod("macros").site                            # its hall affordable; night elves' tree of life
            race = RACES[self.races[player]]                      # entangles its mine, play.BCAgent._entangle)
            if t - getattr(self, "_site_at", -NATURAL_EVERY) >= NATURAL_EVERY or t < getattr(self, "_site_at", 0):
                self.expand_site = site(rows, getattr(self, "start", None), True) if MACROS else None  # (every
                self._site_at = t  # NATURAL_EVERY steps: a natural is taken or freed over seconds; 4% of an actor's
                # time when every step)
            via = enc.expand_via.get(race)
            busy = getattr(self, "expanding", None) is not None and t < self.expanding[0]
            avail[enc.expand_class] = bool(self.expand_site is not None and via is not None and avail[via] and not busy
                                           and "expand" not in MACROS_OFF)
        if avail is not None and enc.creep_class is not None:  # (--macros: creep the natural, while its camp stands)
            camp = _mod("macros").camp
            army = army_n if fast else int((own_alive & (fl & (STRUCTURE | WORKER) == 0)).sum())
            strong = army >= CREEP_ARMY and t * self.step_seconds >= CREEP_FROM  # (the teacher's conditions: from minute 1,
            if not strong or t - getattr(self, "_camp_at", -NATURAL_EVERY) >= NATURAL_EVERY or t < getattr(self, "_camp_at", 0):
                self.creep_at = camp(rows, getattr(self, "start", None), True) if MACROS and strong else None  # any
                self._camp_at = t  # unit sent it:
            avail[enc.creep_class] = self.creep_at is not None and "creep" not in MACROS_OFF  # 436 attack-moves a game; audit 3)
        if avail is not None and enc.mix_class is not None:  # (--macros: train the target's mix, while it lacks a unit
            target = getattr(self, "mix_target", None) or {}  # the side can train now)
            if not fast:
                mix_types = rows[own & (fl & (DEAD | STRUCTURE | WORKER | HERO | SUMMONED) == 0), C_TYPE].tolist()
            n = max(len(mix_types), 1)  # (summons are no army it trained: they had lowered the trained units' shares)
            have: dict[str, float] = {}
            per: dict[int, int] = {}  # (each type's count, in the order first met: its share is 1 / n added that many
            for c in mix_types:       # times, as one unit at a time had added it)
                per[c] = per.get(c, 0) + 1
            inc = 1.0 / n
            for c, m in per.items():
                v = 0.0
                for _ in range(m):
                    v += inc
                have[rawcode(int(c))] = v
            self.mix_have = have
            idx = enc.order_index
            self.mix_can = lambda u: (k := idx.get((int.from_bytes(u.encode(), "big"), IMMEDIATE))) is not None and bool(avail[k])
            # (a unit no train order makes, a mercenary, a zeppelin: not one it can train; class 0, no order, had
            # read as one: the mix order available with only those lacking, and doing nothing; audit 3)
            cls = self.__dict__.get("_mix_cls")  # (each target unit's train order class, once per target: mix_can's)
            if cls is None or cls[0] is not target or cls[1] is not idx:
                cls = self._mix_cls = (target, idx, {u: idx.get((int.from_bytes(u.encode(), "big"), IMMEDIATE))
                                                     for u in target})
            cls = cls[2]
            avail[enc.mix_class] = bool(MACROS and "mix" not in MACROS_OFF
                                        and any(s > have.get(u, 0.0) and (k := cls[u]) is not None and bool(avail[k])
                                                for u, s in target.items()))
        if avail is not None and enc.pickup_class is not None:  # (--macros 2: pick up, while a hero has an item lying
            pickable = _mod("macros").pickable                    # near; the ground items: play.BCAgent.observe)
            self.pickers = pickable(rows, player, getattr(self, "ground", ())) if MACROS >= 2 else []
            avail[enc.pickup_class] = bool(self.pickers)
        fb = self.forbid  # (--z-forbid-mask: the forbidden unit's train order, while as many as allowed live)
        if fb is not None and avail is not None and t < fb[2] and (not fb[3] or int(
                ((rows[:, C_OWNER] == player) & (rows[:, C_TYPE] == fb[1]) & (rows[:, C_FLAGS] & DEAD == 0)).sum())
                >= fb[3]):
            avail[fb[0]] = False
        if self.hero_pick is not None and (free if enc.costs is not None else not (
                self.has_hero(rows, hero_types=hero_types) if fast else self.has_hero(rows, own_hero))):
            # (the hero rule, policyspec.py: before the player's first hero, trained, hired or on its way, only the
            # table's; this player's view alone)
            avail = self.hero_pick.copy() if avail is None else avail & self.hero_pick
        bf = self.build_first
        if bf is not None and self.build_first_at is None:  # (the build rule, policyspec.py: until the player has a row
            # of the gate's type, a frame placed or more, the other production buildings' build orders masked; this
            # player's view alone)
            if bool(((rows[:, C_OWNER] == player) & (rows[:, C_TYPE] == bf[0])).any()):
                self.build_first_at = t
            else:
                avail = bf[1].copy() if avail is None else avail & bf[1]
        if self.zmask is not None and t < self.zmask_until:  # (--z-enforce: only the target's items)
            avail = self.zmask.copy() if avail is None else avail & self.zmask
        if self.active_f < F_BASE and (not fast or self.active_f > A_LAST):  # (view_step's: zeroed there, unless the
            f[:, self.active_f:F_BASE] = 0.0                                   # last orders' loop above wrote some)
        out = {"n": len(sel), "sel": sel, "n_own": n_own, "ent": f, "type": types, "cur": cur, "glob": g,
               "first_free": free, "index": dict(zip(ids, range(len(ids)))), "avail": avail, "costs": self.costs_now,
               "ghost0": getattr(enc, "ghost0", len(sel)) if not self.privileged_act else len(sel)}
        if priv is not None:  # (the privileged view's global flag; its entities beside the player's: "p…")
            flag = enc.G0 + enc.ZD + enc.GX - 1
            pg = g.copy()
            pg[flag] = 1.0
            if self.privileged_act:
                out["glob"] = pg
            else:
                pf = priv[2]
                if self.active_f < F_BASE:
                    pf[:, self.active_f:F_BASE] = 0.0
                out.update(pent=pf, ptype=priv[3], pcur=priv[4], pn=len(priv[0]), pglob=pg)
        return out
