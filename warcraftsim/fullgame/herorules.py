"""Two hero rules of the agent's (selfplay --econ-masks bits 1024 and 2048; docs/proposals/weakness-analysis-2026-11-28.md,
section 2, "The hero fixes, from the records"). Rules as the masks are, no labels and nothing in the teacher: the agent
(play.BCAgent.commands) sends what the policy chose but where a rule says otherwise, in training and evaluation games alike.

fgself-271's training games' hero-death records (the rows' hero_deaths, 17,159 deaths): 1.6 hero deaths a game, 53% with
a town portal unused; 38% more than 1,500 from the player's army, about a quarter of those to creeps (forest troll
berserkers, ogre magi, ogre maulers, forest troll trappers) the policy never meant to fight. Of the deaths with a portal
held, 52% had first fallen below ESCAPE_HP 6 s or more before the death (time for its 5 s cast; 61% at 0.45).

Bit 1024, a town portal escape (escapes): a living hero of the player's holding a town portal reads it to the player's
nearest finished hall when all of these hold: its hit points below ESCAPE_HP of its maximum (ESCAPE_HP_LATE with bit 4096) and lower than ESCAPE_FALL_S
before; the fight around it lost, the strength (teacher._power: Lanchester's hit points x damage a second) of what the
player sees of the other player's and the creeps' units within ESCAPE_NEAR above ESCAPE_MARGIN times the player's own
there (the hero too; no workers, buildings only that attack: towers); no hall of the player's within ESCAPE_HOME (not
home already); no escape of that hero's in the last ESCAPE_GAP_S, and no portal cast under way. The use replaces the
policy's order to the hero that step, and the policy's orders wait out the cast (BCAgent.committed: shopitems.
PORTAL_STEPS, as a portal the policy reads). The game takes a point near a structure of the player's
(shopitems.PORTAL_NEAR; the jump measured in scripts/shop_items_probe.py): the hall's own place.

Bit 4096 (with 1024), the escape later: below ESCAPE_HP_LATE instead of ESCAPE_HP. The town portal's cast makes the
hero immune (the user, 2026-11-28; 272's escapes: 9 deaths within 5.5 s of ~2,400), so the escape need only start before
the death, and the hero fights on longer first.

Bit 2048, no lone hero into a stronger camp (CreepMemory, camp_blocked): a hero's attack (attack-move or patrol on a
point, an attack or a right-click on another player's or a creep's unit, an attack-move at a remembered enemy) whose
point is within CAMP_ORDER_NEAR of a creep camp's centre is not sent while the hero's group (it and the player's units
within teacher.ESCORT of it that fight) is not teacher.CREEP_MARGIN times the camp's strength, or while the hero is
alone (no army unit of the player's within ESCORT: teacher._army_of) and the camp is stronger than the hero itself. The
camps are the creeps the agent knows (CreepMemory): the map's at its first look (a player knows the map's camps, as the
heuristic player's camps_of), each as it last saw it; one it sees dead, or whose place a unit of the player's stands
near while it sees no creep there, is gone (as the heuristic player's "camps found empty"), and so is one the game's
setup removed (SETUP_STEPS: a scenario's cleared natural, a late start's camps its captured game had killed).

--inputs-camps (CampSlots; features.CAMPS): the same memory as the policy's inputs, the map's camps in fixed slots, each
as last seen, against the player's nearest hero's group as bit 2048 measures it. The memory runs for them with or
without bit 2048.
"""

from __future__ import annotations

import math

import numpy as np

from . import features as fx
from . import teacher as tc

CREEP_OWNER = 12  # (neutral hostile)
ILLUSION, LOADED, HIDDEN = 512, 32, 16  # (UnitFlags)
PORTAL = int.from_bytes(b"stwp", "big")
HALL_CODES = fx.codes(int.from_bytes(c.encode(), "big") for c in tc.HALLS_ALL)

# --econ-masks bit 1024 (escapes)
ESCAPE_HP = 0.35  # (its hit points' share below this)
ESCAPE_HP_LATE = 0.15  # (--econ-masks bit 4096: below this instead. The portal's cast makes the hero immune (the user;
# 272's escapes: 9 deaths within 5.5 s of ~2,400), so the escape need only start before the death. Of 271's 9,799 deaths
# with a portal held, below 0.10 two seconds or more before dying (the records' 2 s samples) 0.49, 0.15 0.71, 0.20 0.83,
# 0.35 0.96: 0.15 lets the hero fight on and still catches most)
ESCAPE_FALL_S = 2.0  # (and lower than this many seconds before)
ESCAPE_NEAR = 900.0  # (the fight: the units this near the hero; teacher.FIGHT_NEAR)
ESCAPE_MARGIN = 1.5  # (lost: the enemy's strength above this times its own side's, the weakness analysis' fix 2)
ESCAPE_HOME = 1200.0  # (a hall of the player's this near: home already; GOLD_HALL_NEAR's)
ESCAPE_GAP_S = 30.0  # (one escape of a hero's in so many seconds)
LAND_SLACK = 4  # (an escape landed: the hero within ESCAPE_HOME of its hall by PORTAL_STEPS and this many steps on)

# --econ-masks bit 2048 (CreepMemory, camp_blocked)
CAMP_ORDER_NEAR = 600.0  # (an attack's point this near a camp's centre goes into the camp)
CREEP_LOOK = 4  # (the creeps looked at every 4 steps, 2 s, and at a hero's attack order near a camp)
CREEP_GONE_LOOK = 4  # (and every 4th look, 8 s, or a forced one, whether those it does not see are gone)
CREEP_GONE_NEAR = 400.0  # (a unit of the player's this near a known creep's place and the creep not seen: gone)
CAMP_QUICK = CAMP_ORDER_NEAR + 300.0  # (an attack's point farther than this from every camp known: not looked again)
# DIED_UNSEEN (bug finder 14): the harness reports a dead unit but a hero in one observation's rows and drops it at the
# next (w3sim.j W3S_EnumAdd's prune), so with a look every CREEP_LOOK steps 3 of 4 creeps killed in view were never seen
# dead: kept at their last hit points until a unit of the player's stood within CREEP_GONE_NEAR of each one's place at a
# full look. A creep the player saw at the look before with no row now has died since: gone (one that vanished out of
# sight stays as it was last seen)
SETUP_STEPS = 2  # (the harness sets a game up with step 0's commands, after the first look: --scenarios' ClearCreeps at
# the naturals (natural, base2, dry) and a late start's RemoveUnit of the creeps its captured game had killed, ~8 of Echo
# Isles' ~70 in fgself-201's states, ~38 in the people's. A removed creep has no row, so no death of it is ever seen,
# and the memory had kept those camps at full strength until a unit of the player's stood within CREEP_GONE_NEAR of
# each creep's place (a lone hero's attack-moves there masked meanwhile; bug finder 14). At the first look from this
# step on, a creep known with no row at all (the rows hold every unit, seen or not) is gone)


def _towers_only(units: np.ndarray) -> np.ndarray:
    """The rows of `units` that fight: no worker, a building only one that attacks (a tower: the game's damage table)."""
    fl = units[:, fx.C_FLAGS]
    keep = fl & fx.WORKER == 0
    for j in np.flatnonzero(keep & (fl & fx.STRUCTURE > 0)).tolist():
        keep[j] = tc._dps(int(units[j, fx.C_TYPE]), 0) > 0
    return units[keep]


def local_fight(rows: np.ndarray, player: int, x: float, y: float, near: float = ESCAPE_NEAR) -> tuple[float, float]:
    """The player's strength within `near` of (x, y) and the enemy's there it sees (teacher._power): the player's units
    that fight (no illusion), the other player's and the creeps' that the player sees (illusions too: the player can't
    tell them). No worker, no unit inside a mine, a burrow or a transport, a building only a tower."""
    fl = rows[:, fx.C_FLAGS]
    d2 = (rows[:, fx.C_X] - x) ** 2 + (rows[:, fx.C_Y] - y) ** 2
    live = rows[(d2 <= near * near) & (fl & (fx.DEAD | fx.WORKER | HIDDEN | LOADED) == 0)]
    owner, lf = live[:, fx.C_OWNER], live[:, fx.C_FLAGS]
    own = live[(owner == player) & (lf & ILLUSION == 0)]
    seen = (live[:, fx.C_VIS] >> player) & 1 == 1
    enemy = live[((owner == 1 - player) | (owner == CREEP_OWNER)) & seen]
    return tc._power(_towers_only(own)), tc._power(_towers_only(enemy))


def hp_before(past, t: int, steps: int):
    """A hero's hit points at the latest of its rows `steps` steps or more before step t (`past`: its rows, oldest
    first: play.BCAgent._watch_heroes'), or None: none so old."""
    for r in reversed(past or ()):
        if r[fx.C_STEP] <= t - steps:
            return r[fx.C_HP]
    return None


def escapes(rows: np.ndarray, player: int, t: int, step_s: float, history: dict, escaped: dict,
            casting: dict) -> list[tuple[int, int, float, float]]:
    """--econ-masks bit 1024: the player's heroes that read their town portal this step (the module's docstring) ->
    [(hero id, its portal's slot, the hall's x, y)]. `history`: hero -> its rows of the last seconds (the hit points
    before); `escaped`: hero -> the step of its last escape; `casting`: hero -> the step its portal's cast ends. Only a
    hurt hero holding a portal costs more than a look at its row."""
    heroes = fx.own_heroes(rows, player)  # (living; none without item columns)
    if not heroes:
        return []
    fall = max(1, int(round(ESCAPE_FALL_S / max(step_s, 1e-3))))
    gap = int(round(ESCAPE_GAP_S / max(step_s, 1e-3)))
    out = []
    halls = None
    cut = ESCAPE_HP_LATE if fx.ESCAPE_LATE else ESCAPE_HP
    for h in heroes:
        if h[fx.C_HP] >= cut * h[fx.C_MAXHP] or h[fx.C_FLAGS] & (ILLUSION | LOADED | HIDDEN):
            continue
        items = h[fx.C_ITEM0:fx.C_ITEM0 + 6]
        if PORTAL not in items:
            continue
        hid = h[fx.C_ID]
        if t - escaped.get(hid, -gap) < gap or casting.get(hid, 0) > t:
            continue
        before = hp_before(history.get(hid), t, fall)
        if before is None or h[fx.C_HP] >= before:
            continue
        if halls is None:
            own = fx.own_alive(rows, player)
            halls = own[fx.isin(own[:, fx.C_TYPE], HALL_CODES)]
        if not len(halls):
            continue
        d = np.hypot(halls[:, fx.C_X] - h[fx.C_X], halls[:, fx.C_Y] - h[fx.C_Y])
        if d.min() <= ESCAPE_HOME:
            continue
        done = np.flatnonzero(halls[:, fx.C_FLAGS] & fx.CONSTRUCTING == 0)
        if not len(done):
            continue
        k = int(done[np.argmin(d[done])])
        mine, theirs = local_fight(rows, player, float(h[fx.C_X]), float(h[fx.C_Y]))
        if theirs <= ESCAPE_MARGIN * mine:
            continue
        out.append((hid, items.index(PORTAL), float(halls[k, fx.C_X]), float(halls[k, fx.C_Y])))
    return out


class CreepMemory:
    """--econ-masks bit 2048: the creeps the agent knows. `known`: creep id -> [x, y, type, hit points, damage a second]
    (x, y: where it was first known, its camp's place; hit points as last seen). The map's creeps at the first look with
    any (a player knows the map's camps); then each step of a look (every CREEP_LOOK steps, or forced): the creeps it
    sees update theirs (one dead: gone; one new: known), and (every CREEP_GONE_LOOK-th look, or forced) one it does not
    see while a unit of the player's stands within CREEP_GONE_NEAR of its place is gone. The first look from step
    SETUP_STEPS on forgets the creeps with no row (the game's setup removed them: `setup`, done), and every look the
    ones it saw at the look before (`in_view`) with no row now (died between the looks: DIED_UNSEEN)."""
    __slots__ = ("known", "at", "full_at", "looks", "started", "setup", "in_view", "_labels", "_camps", "first")

    def __init__(self):
        self.known: dict[int, list] = {}
        self.first: dict[int, list] = {}  # (the first look's, as they were then: --inputs-camps' slots, CampSlots)
        self.at, self.full_at, self.looks, self.started = -(10 ** 9), -(10 ** 9), 0, False
        self.setup, self.in_view = False, set()
        self._labels = self._camps = None

    @staticmethod
    def _entry(x, y, ty, hp) -> list:
        return [x, y, ty, hp, tc._dps(int(ty), 0)]

    def update(self, rows: np.ndarray, player: int, t: int, force: bool = False) -> None:
        if t == self.at and (not force or self.full_at == t):  # (a forced look after this step's plain one: its
            return                                                # gone check yet)
        if not force and 0 <= t - self.at < CREEP_LOOK:
            return
        self.looks += t != self.at
        self.at = t
        cr = rows[rows[:, fx.C_OWNER] == CREEP_OWNER]
        known = self.known
        if not self.started:
            live = cr[cr[:, fx.C_FLAGS] & (fx.DEAD | fx.STRUCTURE) == 0]
            if not len(live):
                return
            for i, x, y, ty, hp in live[:, [fx.C_ID, fx.C_X, fx.C_Y, fx.C_TYPE, fx.C_HP]].tolist():
                known[i] = self._entry(x, y, ty, hp)
            self.first = {i: list(e) for i, e in known.items()}
            self.started, self._camps, self.setup = True, None, t >= SETUP_STEPS
            return
        seen, changed = set(), False
        setup = not self.setup and t >= SETUP_STEPS  # (the creeps the game's setup removed: no row, SETUP_STEPS)
        self.setup |= setup
        if setup or self.in_view:  # (and one in view at the last look with no row now: died since, DIED_UNSEEN)
            have = set(cr[:, fx.C_ID].tolist())
            for i in [i for i in known if i not in have and (setup or i in self.in_view)]:
                del known[i]
                changed = True
        vis = cr[(cr[:, fx.C_VIS] >> player) & 1 == 1]
        for i, x, y, ty, hp, fl in vis[:, [fx.C_ID, fx.C_X, fx.C_Y, fx.C_TYPE, fx.C_HP, fx.C_FLAGS]].tolist():
            if fl & fx.DEAD:
                changed |= known.pop(i, None) is not None
            elif not fl & fx.STRUCTURE:
                seen.add(i)
                k = known.get(i)
                if k is None:
                    known[i], changed = self._entry(x, y, ty, hp), True
                elif k[3] != hp:
                    k[3], changed = hp, True
        self.in_view = seen
        full = force or self.looks % CREEP_GONE_LOOK == 0
        if full:
            self.full_at = t
        rest = [i for i in known if i not in seen] if full else ()
        if rest:
            own = fx.own_alive(rows, player)
            if len(own):
                at = np.asarray([known[i][:2] for i in rest], np.float64)
                eyes = own[:, [fx.C_X, fx.C_Y]].astype(np.float64)
                d2 = ((at[:, None, :] - eyes[None, :, :]) ** 2).sum(2).min(1)
                for j in np.flatnonzero(d2 < CREEP_GONE_NEAR ** 2).tolist():
                    del known[rest[j]]
                    changed = True
        if changed:
            self._camps = None

    def camps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The known creeps' camps (teacher._camps: single link at CAMP_JOIN, on their places) -> their centres' x, y
        and strengths (teacher._power's hit points x damage a second / 1000, as the teacher's camp table)."""
        if self._camps is not None:
            return self._camps
        ids = tuple(self.known)
        if not ids:
            e = np.zeros(0)
            self._camps = (e, e, e)
            return self._camps
        v = np.asarray([self.known[i] for i in ids], np.float64)
        if self._labels is None or self._labels[0] != ids:  # (the camps' members: only while the creeps known stay)
            xy = np.zeros((len(ids), fx.C_Y + 1))
            xy[:, fx.C_X], xy[:, fx.C_Y] = v[:, 0], v[:, 1]
            label = tc._camps(xy)
            self._labels = (ids, label)
        label = self._labels[1]
        n = int(label.max()) + 1
        size = np.maximum(np.bincount(label, minlength=n), 1)
        self._camps = (np.bincount(label, v[:, 0], n) / size, np.bincount(label, v[:, 1], n) / size,
                       np.bincount(label, np.maximum(v[:, 3], 0), n) * np.bincount(label, v[:, 4], n) / 1000.0)
        return self._camps

    def near(self, x: float, y: float, reach: float = CAMP_QUICK) -> bool:
        """Whether a camp known (as last looked) has its centre within `reach` of (x, y): the quick look first."""
        cx, cy, _ = self.camps()
        return bool(len(cx)) and bool(((cx - x) ** 2 + (cy - y) ** 2 <= reach * reach).any())


def hero_group(own: np.ndarray, hero) -> tuple[float, bool, float]:
    """A hero's group as bit 2048 measures it -> (its strength: teacher._power of the hero and the player's units within
    ESCORT of it that fight, no building, worker, illusion or unit inside; whether an army unit of the player's is within
    ESCORT, teacher._army_of; the hero's own strength). `own`: the player's living units (features.own_alive)."""
    hx, hy = float(hero[fx.C_X]), float(hero[fx.C_Y])
    close = own[(own[:, fx.C_X] - hx) ** 2 + (own[:, fx.C_Y] - hy) ** 2 < tc.ESCORT ** 2]
    fl = close[:, fx.C_FLAGS]
    group = close[(fl & (fx.STRUCTURE | fx.WORKER | ILLUSION | LOADED | HIDDEN) == 0)]
    return tc._power(group), bool(len(tc._army_of(close))), tc._power(np.asarray(hero).reshape(1, -1))


def camp_blocked(memory: CreepMemory, rows: np.ndarray, player: int, hero: np.ndarray, x: float, y: float) -> bool:
    """--econ-masks bit 2048: whether a hero's attack at (x, y) goes into a creep camp too strong for it. The camp: the
    strongest known with its centre within CAMP_ORDER_NEAR of the point. Too strong: the hero's group (it and the
    player's units within ESCORT of it that fight, no building or worker) under CREEP_MARGIN times the camp's strength,
    or no army unit of the player's within ESCORT (teacher._army_of) and the camp stronger than the hero itself."""
    cx, cy, power = memory.camps()
    if not len(cx):
        return False
    hit = (cx - x) ** 2 + (cy - y) ** 2 <= CAMP_ORDER_NEAR ** 2
    if not hit.any():
        return False
    camp = float(power[hit].max())
    group, army, alone = hero_group(fx.own_alive(rows, player), hero)
    if group < tc.CREEP_MARGIN * camp:
        return True
    return not army and alone < camp


DEATH = 1  # (protocol.EventKind.DEATH: a the dying unit, b its killer)


def slot_order(cx: np.ndarray, cy: np.ndarray, sign: float) -> np.ndarray:
    """--inputs-camps: the camps (centres cx, cy) in their slots' order for the side `sign` -> camp indices, at most
    features.CAMP_SLOTS. The left side's (sign 1): by distance from its start, then x, then y. The right side's: the
    mirror partner of each of the left side's camps in that order, so a slot holds the same camp of each side's own: each
    camp's place in the left side's frame paired with the nearest place in the right side's (features._frame_xy1, the
    closest pairs first, one partner each; the merchant's guard and the middle camps their own). Echo Isles' creeps are
    not placed mirrored: by distance from its own start each side had its far-corner camp (strength ~147) and its inner
    southern one (~53) the other way round (left 6,632 / 6,922, right 7,683 / 6,985), so slots 6 and 7 held different
    camps for the two sides of one network (fgself-276's late states, all 70 creeps)."""
    lx, ly = fx.own_start(1.0)
    left = np.lexsort((cy, cx, np.hypot(cx - lx, cy - ly)))
    n = len(cx)
    if sign > 0 or n < 2:
        return left[:fx.CAMP_SLOTS]
    a = np.asarray([fx._frame_xy1(float(x), float(y), 1.0) for x, y in zip(cx, cy)], np.float64)
    b = np.asarray([fx._frame_xy1(float(x), float(y), -1.0) for x, y in zip(cx, cy)], np.float64)
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(2)  # (left camp i's place against right camp j's, each side's frame)
    partner, taken = np.full(n, -1), np.zeros(n, bool)
    for flat in np.argsort(d, axis=None, kind="stable").tolist():
        i, j = divmod(flat, n)
        if partner[i] < 0 and not taken[j]:
            partner[i], taken[j] = j, True
    return partner[left][:fx.CAMP_SLOTS]


class CampSlots:
    """--inputs-camps (features.CAMPS' comment): the map's camps in fixed slots for one player, from a CreepMemory's first
    look: each camp of its creeps (teacher._camps, as CreepMemory.camps) one slot, the slots in slot_order's order (`sign`:
    its side; the left side's by distance from its start, the right side's the mirror partners of those), at most
    features.CAMP_SLOTS. values(): the step's numbers, the camps as the memory last saw them (made again after each of
    its looks) against the player's living heroes as they stand (every step). deaths(): the game's death events of the
    slots' creeps, for the episode row alone: cleared_at, the game seconds at which the memory found a camp cleared that
    the player's units had killed more of than anyone else (a late start's camps its captured game had killed are no
    one's)."""
    __slots__ = ("n", "slot_of", "cx", "cy", "frame", "power0", "power", "cleared", "seen_at", "key", "kills",
                 "cleared_at", "credited", "vec")

    def __init__(self, memory: CreepMemory, sign: float):
        first = memory.first
        ids = list(first)
        order = np.zeros(0, np.int64)
        cx = cy = power0 = np.zeros(0)
        label = np.zeros(0, np.int64)
        if ids:
            v = np.asarray([first[i] for i in ids], np.float64)
            xy = np.zeros((len(ids), fx.C_Y + 1))
            xy[:, fx.C_X], xy[:, fx.C_Y] = v[:, 0], v[:, 1]
            label = tc._camps(xy)
            k = int(label.max()) + 1
            size = np.maximum(np.bincount(label, minlength=k), 1)
            cx, cy = np.bincount(label, v[:, 0], k) / size, np.bincount(label, v[:, 1], k) / size
            power0 = np.bincount(label, np.maximum(v[:, 3], 0), k) * np.bincount(label, v[:, 4], k) / 1000.0
            order = slot_order(cx, cy, sign)
        slot = np.full(len(cx), -1)
        slot[order] = np.arange(len(order))
        self.slot_of = {i: int(slot[c]) for i, c in zip(ids, label.tolist()) if slot[c] >= 0}
        self.n = n = len(order)
        self.cx, self.cy, self.power0 = cx[order], cy[order], power0[order]
        self.frame = np.asarray([fx._frame_xy1(float(x), float(y), sign) for x, y in zip(self.cx, self.cy)],
                                np.float64).reshape(n, 2)
        self.power, self.cleared = self.power0.copy(), np.zeros(n, bool)
        self.seen_at = np.full(n, -10.0 ** 9)
        self.key = self.vec = None
        self.kills = np.zeros((n, 2), np.int64)  # (each camp's creeps killed: by the player's units, by anyone else's)
        self.cleared_at: list[float] = []
        self.credited = np.zeros(n, bool)

    def deaths(self, events: np.ndarray, rows: np.ndarray, player: int) -> None:
        """The step's death events (step, kind, a, b, c) of the slots' creeps -> kills (the killer's owner from the
        rows; none, or not the player's: anyone else's)."""
        ev = np.asarray(events, np.int64)  # (View.step hands its events on as lists of rows: fgself-275/276's actors
        if ev.ndim != 2 or not len(ev):    # failed on every game with "list indices must be integers or slices")
            return
        ev = ev[ev[:, 1] == DEATH]
        for a, b in (ev[:, [2, 3]].tolist() if len(ev) else ()):
            s = self.slot_of.get(int(a))
            if s is None:
                continue
            who = rows[rows[:, fx.C_ID] == b, fx.C_OWNER] if b else ()
            self.kills[s, 0 if len(who) and int(who[0]) == player else 1] += 1

    def values(self, memory: CreepMemory, rows: np.ndarray, player: int, t: int, step_s: float) -> np.ndarray:
        """The step's features.CAMP_F numbers (slot after slot, features.CAMP_NAMES each), made at each of the memory's
        looks (every CREEP_LOOK steps, 2 s, and the forced ones) and kept between them: the camps as it looked then, the
        heroes as they stood then (~120 us a make with 16 camps and two heroes, most of it their groups' strengths: ~30 us
        a step)."""
        key = (memory.at, memory.full_at, memory.looks)
        if key == self.key and self.vec is not None:
            return self.vec
        self.key = key
        out = np.zeros((fx.CAMP_SLOTS, fx.CAMP_PER), np.float32)
        n = self.n
        if not n:
            self.vec = out.reshape(-1)
            return self.vec
        hp, dps, cnt = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
        slot_of = self.slot_of
        for i, e in memory.known.items():
            k = slot_of.get(i)
            if k is not None:
                hp[k] += max(e[3], 0)
                dps[k] += e[4]
                cnt[k] += 1
        power, cleared, p0 = hp * dps / 1000.0, cnt == 0, self.power0
        self.power, self.cleared = power, cleared
        for i in memory.in_view:
            k = slot_of.get(i)
            if k is not None:
                self.seen_at[k] = memory.at
        for k in np.flatnonzero(cleared & ~self.credited).tolist():
            if self.kills[k, 0] > self.kills[k, 1]:
                self.credited[k] = True
                self.cleared_at.append(round(t * step_s, 1))
        out[:n, 0:2] = self.frame
        out[:n, 2] = np.where(cleared, 0.0, np.where(p0 > 0, np.minimum(power / np.maximum(p0, 1e-9), 1.0), 1.0))
        out[:n, 3] = np.sqrt(power / fx.CAMP_POWER)
        out[:n, 4] = cleared
        own = fx.own_alive(rows, player)
        fl = own[:, fx.C_FLAGS]
        heroes = own[(fl & fx.HERO > 0) & (fl & (ILLUSION | LOADED | HIDDEN) == 0)]
        live = np.flatnonzero(~cleared).tolist()
        if len(heroes):
            hx, hy = heroes[:, fx.C_X].astype(np.float64), heroes[:, fx.C_Y].astype(np.float64)
            d2 = (hx[:, None] - self.cx[None, :]) ** 2 + (hy[:, None] - self.cy[None, :]) ** 2
            near = d2.argmin(0).tolist()
            groups: dict[int, tuple] = {}  # (each hero's group once, only those nearest a camp left)
            margin = tc.CREEP_MARGIN
            for k in live:
                h = near[k]
                g = groups.get(h)
                if g is None:
                    g = groups[h] = hero_group(own, heroes[h])
                group, army, alone = g
                camp = float(power[k])
                out[k, 5] = min(max(math.log2(max(group, 1e-6) / max(margin * camp, 1e-6)) / 4.0, -1.0), 1.0)
                out[k, 6] = group >= margin * camp and (army or alone >= camp)  # (not camp_blocked)
            out[:n, 7] = np.minimum(np.sqrt(d2.min(0)) / fx.CAMP_FAR, 1.0)
        else:
            out[live, 5] = -1.0
            out[:n, 7] = 1.0
        out[:n, 8] = np.minimum((t - self.seen_at) * step_s / fx.CAMP_SEEN_S, 1.0)
        self.vec = out.reshape(-1)
        return self.vec
        key = (memory.at, memory.full_at, memory.looks)
        if key != self.key:  # (a look since: the camps as the memory has them now)
            self.key = key
            hp, dps, cnt = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
            slot_of = self.slot_of
            for i, e in memory.known.items():
                s = slot_of.get(i)
                if s is not None:
                    hp[s] += max(e[3], 0)
                    dps[s] += e[4]
                    cnt[s] += 1
            self.power, self.cleared = hp * dps / 1000.0, cnt == 0
            for i in memory.in_view:
                s = slot_of.get(i)
                if s is not None:
                    self.seen_at[s] = memory.at
            for s in np.flatnonzero(self.cleared & ~self.credited).tolist():
                if self.kills[s, 0] > self.kills[s, 1]:
                    self.credited[s] = True
                    self.cleared_at.append(round(t * step_s, 1))
        power, cleared, p0 = self.power, self.cleared, self.power0
        out[:n, 0:2] = self.frame
        out[:n, 2] = np.where(cleared, 0.0, np.where(p0 > 0, np.minimum(power / np.maximum(p0, 1e-9), 1.0), 1.0))
        out[:n, 3] = np.sqrt(power / fx.CAMP_POWER)
        out[:n, 4] = cleared
        own = fx.own_alive(rows, player)
        fl = own[:, fx.C_FLAGS]
        heroes = own[(fl & fx.HERO > 0) & (fl & (ILLUSION | LOADED | HIDDEN) == 0)]
        live = np.flatnonzero(~cleared)
        if len(heroes):
            hx, hy = heroes[:, fx.C_X].astype(np.float64), heroes[:, fx.C_Y].astype(np.float64)
            d2 = (hx[:, None] - self.cx[None, :]) ** 2 + (hy[:, None] - self.cy[None, :]) ** 2
            near = d2.argmin(0)
            groups: dict[int, tuple] = {}  # (each hero's group once, only those nearest a camp left)
            for s in live.tolist():
                h = int(near[s])
                g = groups.get(h)
                if g is None:
                    g = groups[h] = hero_group(own, heroes[h])
                group, army, alone = g
                camp = float(power[s])
                out[s, 5] = min(max(np.log2(max(group, 1e-6) / max(tc.CREEP_MARGIN * camp, 1e-6)) / 4.0, -1.0), 1.0)
                out[s, 6] = group >= tc.CREEP_MARGIN * camp and (army or alone >= camp)  # (not camp_blocked)
            out[:n, 7] = np.minimum(np.sqrt(d2.min(0)) / fx.CAMP_FAR, 1.0)
        else:
            out[live, 5] = -1.0
            out[:n, 7] = 1.0
        out[:n, 8] = np.minimum((t - self.seen_at) * step_s / fx.CAMP_SEEN_S, 1.0)
        return out.reshape(-1)
