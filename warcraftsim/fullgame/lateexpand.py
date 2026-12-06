"""The late second mine (2026-12-06; docs/proposals/fable-review-2026-12-05.md, part 2.3 and R1): a play-time rule of a
policy spec ("late_expand", policyspec.py) or of selfplay --late-expand. Head-to-head games are decided at minutes 4-8
and then played out on one mine, which is empty by minutes ~24-30; no side expands (24 of 15,268 sides) and the 8.9% ties
are stand-offs of two sides with no income and ~800 gold banked. The rule takes the side's natural once its main runs dry.

On its side alone, looked at every LOOK steps in the side's own view (its own units, the creeps, the enemy units it sees;
never the other side's view or state). It takes the army and the money only when it will go on to build:

* the trigger ("asked"): the side's main mine (the gold mine nearest its start, within macros.NATURAL_FROM_START, its own
  haunted or entangled one before the plain one hidden under it; gone counts as empty) holds under `below` of a full
  mine (the map's, features.Encoder.mine_full); its base is not under attack (teacher.Teacher._base_safe); its bank covers
  the hall (the race's hall, undead's haunted gold mine: the expand order class's cost); it has a worker for it (undead:
  an acolyte, the natural's mine a plain one to haunt); no hall stands or is going up at the natural (its own finished:
  the rule never fires, `had`; a frame of its own or the other side's: it waits). While the natural's camp stands
  (macros.camp) also: its heroes (every one above teacher.CREEP_HP of its hit points) and the army within teacher.ESCORT
  of one of them are CAMP_MARGIN times the camp's strength (teacher._power; scripts/expand_probe.py: 6 first units, 2.7-5.9
  times, clear it with 0-1 lost) and no enemy army unit it sees is within FIELD_SAFE of that group (not in a fight);
* the camp: that group, fixed when sent, attack-moves to the camp. Its units get none of the policy's orders meanwhile
  (`held`, play.BCAgent.commands, as the town portal escape's heroes) and the hall's cost is kept from the policy's paid
  orders (the step's budget, and the view's mask: features.View `late_kept`), so the hall can go up as the camp falls
  (the policy banks nothing: the bank that covered the hall at the ask was spent before the camp fell in burst-aa). Units
  that stopped are sent again, each at most every RESEND seconds. The try ends at the camp's fall, or is given up (the
  group free, the money free) when a hero of it is down to teacher.EARLY_FIGHT_HP, the group is weaker than what is left
  of the camp, the base or the group is attacked, the other side takes the natural, or CAMP_WINDOW seconds have passed;
  CAMP_TRIES tries a game, RETRY_AFTER seconds apart (the trigger's checks again, the bank too);
* the hall: once the natural is free (macros.site), the --macros expand order as play.BCAgent carries it out: the race's
  hall at people's spot (macros.EXPAND_SPOTS, macros.hall_spot), undead's acolyte haunting the mine; the hall's cost is
  taken from the step's budget before the policy's paid orders (the game takes it at the order). The builder: a worker
  without work or a chopper first (teacher.Teacher._spare_workers), else the free one nearest the spot; never one inside
  a mine, in a burrow, or on its way to build; held until its frame stands. The rule's hall is a hall of the race's type
  that was not there at its order, within HALL_NEAR of the spot (undead: a haunted mine on the natural's): a frame of the
  policy's own there is not it (burst-aa counted those, killed by the camp 2 s later, as the rule's); one of the policy's
  finished there after the ask and before the rule's order is served by the workers' step (`policy_hall`). Night elf's
  tree of life entangles the mine by play.BCAgent._entangle (with --macros; without, the rule calls it). At most
  HALL_TRIES orders a game (refused, or no frame HALL_WAIT seconds after a taken one);
* the workers: once the hall is done and the new mine can be mined (human, orc: the plain mine; undead: the haunted one;
  night elf: the entangled one; each before the plain one hidden under it, which burst-aa's rule had taken), the main's
  gold workers (--econ-masks bit 512's count, the view's assignments, workers in a gold harvest near the main, idle ones
  near either mine) harvest the new mine, MOVE_MAX at most, for MOVE_FOR seconds and again for MOVE_AFTER_DRY seconds
  once the main is gone (a night elf's wisps live in the entangled mine and come out only then). From then on a harvest
  the policy points at the main goes to the new mine while that has room (play.BCAgent.commands), until the new hall falls.

Nothing is labelled. The money is kept only from the army's send to the hall's order (CAMP_WINDOW at most a try), from a
bank that already covered the hall: never ahead of time to save it up. The episode row's "late_expand" (report).

Past forms, and how this differs: fgself-202 (expansion lessons from half a mine, uncapped) and 254/256 (a second base by
minute 11-16, a reserve kept for minutes, workers' lessons) taught the policy to expand early and starved the army in the
rush's minutes; 223 (the late capped lesson) ran ~2.5 uncapped camp lessons a game, an attack-move every unit gives. This
is a rule: no labels (no pull on the policy's other orders, nothing to fade), no saving up, the army sent only when it is
clearly stronger than the camp and the hall paid for, at most CAMP_TRIES times a game for CAMP_WINDOW each."""

from __future__ import annotations

import numpy as np

from ..protocol import Build, PointOrder, TargetOrder
from . import features as fx
from . import macros

LOOK = 4  # steps between two looks (2 s at 0.5 s a step)
LATE_LOOK = 20  # (after the workers' window: the hall's life and the second mine's gold, every 10 s)
CAMP_MARGIN = 3.0  # the group this many times the camp's strength when sent (teacher's lesson: 2.0; burst-aa's groups,
# re-measured on the way, were let go 7-130 times and cleared 6 camps in 58 asks)
FIGHT_MARGIN = 1.0  # (at least as strong as what is left of the camp, during the fight)
FIELD_SAFE = 1500.0  # no enemy army unit the side sees this near the group's units: not taken out of a fight
CAMP_WINDOW = 120.0  # game seconds a try (expand_probe: the camp dead 38-102 s after the order from home, the walk included)
CAMP_TRIES = 2  # tries at the camp a game
RETRY_AFTER = 60.0  # game seconds between a try given up and the next
RESEND = 10.0  # game seconds between two attack-moves to one unit of the group (a repeat restarts its swing)
HALL_HOLD = 30.0  # game seconds the money is kept after the camp's fall while the hall's order cannot go out
HALL_TRIES = 3  # the hall's build order at most so often a game (refused, a builder killed on its way)
HALL_WAIT = 75.0  # game seconds after a taken order with no frame: the order is given again (the walk: ~5,400 at ~190)
HALL_NEAR = 900.0  # (the rule's frame: this near the spot; the harness places a building up to 768 from it)
MOVE_FOR = 120.0  # game seconds after the hall is done (the new mine minable) in which the main's gold workers are sent
MOVE_AFTER_DRY = 60.0  # (and after the main is gone: its workers come out, a night elf's wisps from the entangled mine)
MOVE_MAX = fx.MINE_WORKERS  # workers to the new mine at most (a mine's five)
MAIN_NEAR = 1500.0  # (an idle worker of the main: this near its mine; the hall is ~780 from it on Echo Isles)
GOLD_NEAR = 900.0  # (a worker in a harvest cycle this near the main mine: one of its gold workers)
MINE_AT = 300.0  # (the natural's mine, haunted or entangled: within this of the plain mine's place)
HARVEST, ATTACK, REPAIR = 852018, 851983, 852024
HIDDEN = 16  # (UnitFlags.HIDDEN: a worker inside a gold mine; LOADED: in a burrow, a wisp in an entangled mine)
LOADED = 32
HALL = {"human": "htow", "orc": "ogre", "undead": "ugol", "nightelf": "etol"}  # (the expand order's build, play.py's)
HAUNT = int.from_bytes(b"ugol", "big")
NGOL, EGOL = int.from_bytes(b"ngol", "big"), int.from_bytes(b"egol", "big")
HELD_MINES = (HAUNT, EGOL)
WORKER = {"human": "hpea", "orc": "opeo", "undead": "uaco", "nightelf": "ewsp"}
# the halls' gold and lumber on the real game's rules, when the vocabulary has no class for them (an encoder's costs: the
# map's)
HALL_COST = {"human": (385, 205), "orc": (385, 185), "undead": (255, 220), "nightelf": (340, 185)}


def code(c: str) -> int:
    return int.from_bytes(c.encode(), "big")


def _mines(rows: np.ndarray) -> np.ndarray:
    return rows[fx.isin(rows[:, fx.C_TYPE], macros.MINE_CODES) & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)]


def _pick(m: np.ndarray, d: np.ndarray, near: float) -> np.ndarray | None:
    """The mine of `m` nearest (distances `d`) within `near`, a haunted or entangled one before the plain one at its place
    (a haunting or an entangling leaves the plain mine hidden under it, with its gold of then: engine-notes)."""
    if not len(m) or float(d.min()) >= near:
        return None
    i = int(np.argmin(d))
    same = np.flatnonzero(np.hypot(m[:, fx.C_X] - m[i, fx.C_X], m[:, fx.C_Y] - m[i, fx.C_Y]) < MINE_AT)
    held = [j for j in same.tolist() if int(m[j, fx.C_TYPE]) in HELD_MINES]
    return m[held[0]] if held else m[i]


def main_mine(rows: np.ndarray, start: tuple[float, float]) -> np.ndarray | None:
    """The gold mine nearest `start` within macros.NATURAL_FROM_START (its haunted or entangled one before the plain one
    under it), its row, or None (teacher.Teacher._main_low's mine)."""
    m = _mines(rows)
    return _pick(m, np.hypot(m[:, fx.C_X] - start[0], m[:, fx.C_Y] - start[1]), macros.NATURAL_FROM_START)


def mine_at(rows: np.ndarray, x: float, y: float) -> np.ndarray | None:
    """The living gold mine within MINE_AT of (x, y) (a haunted or entangled one before the plain one under it), its row,
    or None (mined out)."""
    m = _mines(rows)
    return _pick(m, np.hypot(m[:, fx.C_X] - x, m[:, fx.C_Y] - y), MINE_AT)


def mine_gold(rows: np.ndarray, x: float, y: float) -> float:
    """The gold of the mine at (x, y): the haunted or entangled one's, else (it reads none) the plain one's under it; 0
    when none is there (mined out)."""
    m = _mines(rows)
    m = m[np.hypot(m[:, fx.C_X] - x, m[:, fx.C_Y] - y) < MINE_AT]
    if not len(m):
        return 0.0
    held = m[fx.isin(m[:, fx.C_TYPE], fx.codes(list(HELD_MINES)))]
    for group in (held, m):
        got = group[group[:, fx.C_RESOURCE] > 0]
        if len(got):
            return float(got[0, fx.C_RESOURCE])
    return 0.0


def hall_at(rows: np.ndarray, owner: int, x: float, y: float, done: bool | None = None) -> np.ndarray | None:
    """A living hall of `owner`'s (any tier, a frame too) or its haunted or entangled mine within macros.TAKEN_NEAR of
    (x, y), the nearest's row, or None. `done`: True only finished ones, False only frames."""
    h = rows[(rows[:, fx.C_OWNER] == owner) & fx.isin(rows[:, fx.C_TYPE], macros.HOLD_CODES)
             & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)]
    if done is not None:
        h = h[(h[:, fx.C_FLAGS] & fx.CONSTRUCTING == 0) == done]
    if not len(h):
        return None
    d = np.hypot(h[:, fx.C_X] - x, h[:, fx.C_Y] - y)
    i = int(np.argmin(d))
    return h[i] if d[i] < macros.TAKEN_NEAR else None


def hall_cost(enc, race: str, costs=None) -> tuple[int, int]:
    """The race's hall (undead: haunting a mine) in gold and lumber: the expand order's class's cost in `costs` (the
    step's table, play.BCAgent.commands) or the encoder's, else HALL_COST."""
    c = (getattr(enc, "expand_via", None) or {}).get(race)
    tab = costs if costs is not None else getattr(enc, "costs", None)
    if c is not None and tab is not None:
        return int(tab[c][0]), int(tab[c][1])
    return HALL_COST[race]


def _strength(units: np.ndarray) -> float:
    from .teacher import _power
    return _power(units) if len(units) else 0.0


class LateExpand:
    """One side's late second mine in one game (the module's docstring). play.BCAgent.commands calls step() at each of
    the side's steps (its orders appended after the policy's, `held` keeps the policy's orders from those units, the
    hall's cost taken from the step's budget while kept) and results() with the game's answers; report() is the episode
    row's."""

    def __init__(self, side: int, race: str, below: float, mine_full: float = 12500.0):
        from random import Random

        from .teacher import Teacher
        self.side, self.race, self.below, self.mine_full = side, race, float(below), float(mine_full)
        # (the teacher's base-safety test; a teacher of its own: no lessons, nothing drawn that matters)
        self.tc = Teacher(side, race, Random(0), None)
        self.held: frozenset = frozenset()  # (the units the policy's orders are not sent to)
        self._look = self._last_now = None
        self._sent: dict = {}  # (id of a command of the step -> (its kind, it))
        self.low_at = self.asked = self.main_left = self.had = None
        self.main = self.nat = None  # ((id or None, x, y) of the main mine at the ask; (id, x, y) of the natural's)
        self.cost: tuple[int, int] | None = None
        self.keeping = False  # (the hall's cost kept from the policy's paid orders: from the army's send to the order)
        self.kept_s = 0.0
        self.camp: bool | None = None  # (its camp stood at the ask)
        self.group: set = set()  # (the try's units: heroes and army)
        self.camp_tries, self.camp_orders, self.camp_cleared = 0, 0, False
        self.camp_first = self.try_at = self.retry_at = self.camp_end = self.fell_at = None
        self.held_s = 0.0
        self._resent: dict = {}
        self.hall = None  # (the rule's hall's id)
        self.hall_orders = self.hall_refused = 0
        self.hall_sent_at = self.builder = None
        self._pre: set = set()  # (the side's halls at the natural when its order went out: not the rule's)
        self.hall_started = self.hall_done = self.hall_lost = None
        self.new_mine = self.move_from = self.main_gone = None  # (the new mine's id; when it could first be mined)
        self.moved_to: tuple | None = None  # ((the main's id, the new mine's id): play.BCAgent's harvest rewrite)
        self.moved: set = set()
        self.gold0 = None
        self.gold_second = 0.0
        self.held_orders = self.rewritten = 0  # (play.BCAgent's counts: the policy's orders not sent, harvests rewritten)
        self.done = False

    # ---- the step -----------------------------------------------------------------------------------------------

    def step(self, bot, budget: list | None = None, costs=None) -> list:
        """This step's orders of the rule for `bot` (play.BCAgent: its rows, money, view and step) -> [(command, what it
        harvests: "gold" or None)]. `budget`: the step's [gold, lumber] before the policy's paid orders (play.BCAgent.
        commands'; the hall's cost is taken from it, in place, when its order goes out, and while it is kept); `costs`:
        the step's cost table."""
        t = int(getattr(bot, "t", 0))
        out: list = []
        late = self.done or (self.move_from is not None and self.hall_done is not None and not self._moving(self._now(bot)))
        every = LATE_LOOK if late else LOOK
        if self._look is None or not 0 <= t - self._look < every:
            self._look = t
            self._sent = {}
            now = self._now(bot)
            if self._last_now is not None:
                dt = max(now - self._last_now, 0.0)
                self.kept_s += dt if self.keeping else 0.0
                self.held_s += dt if self.group and self.held else 0.0
            self._last_now = now
            out = self._looked(bot, budget, costs, t, now)
        if self.keeping and budget is not None and self.cost is not None:  # (each step, after the look: not twice)
            budget[0] -= self.cost[0]
            budget[1] -= self.cost[1]
        view = getattr(bot, "view", None)
        if view is not None:  # (the view's mask keeps it from the policy's paid orders too: features.View.step)
            k = (getattr(getattr(bot, "enc", None), "expand_via", None) or {}).get(self.race)
            view.late_kept = (int(k) if k is not None else 0, *self.cost) if self.keeping and self.cost else None
        return out

    def _looked(self, bot, budget, costs, t: int, now: float) -> list:
        rows, view = getattr(bot, "rows", None), getattr(bot, "view", None)
        start = getattr(view, "start", None)
        if rows is None or start is None or self.done or self.had is not None:
            self._free()
            return []
        if self.hall is None and self.asked is not None and self.hall_orders == 0 and self._adopt(rows):
            return self._after(bot, rows, now)
        if self.hall is None and self.group:
            return self._fight(bot, rows, start, now, t, budget, costs)
        if self.hall is None and self.hall_sent_at is None and not self.keeping:
            self.held = frozenset()
            if not self._trigger(bot, rows, start, now, t):
                return []
            if self.camp_now:
                return self._send(rows, now)
        if self.hall is None:
            return self._hall(bot, rows, start, now, t, budget, costs)
        return self._after(bot, rows, now)

    @staticmethod
    def _now(bot) -> float:
        now = getattr(bot, "now", None)
        if now is None:
            view = getattr(bot, "view", None)
            now = int(getattr(bot, "t", 0)) * float(getattr(view, "step_seconds", 0.5) or 0.5)
        return float(now)

    def _free(self) -> None:
        self.held, self.group, self.keeping = frozenset(), set(), False

    def _adopt(self, rows: np.ndarray) -> bool:
        """The side's own hall finished at the natural after the ask, before any order of the rule's (burst-aa: undead
        haunted the natural itself as the rule's army cleared its camp): the workers' step serves it (`policy_hall`)."""
        h = hall_at(rows, self.side, self.nat[1], self.nat[2], done=True)
        if h is None:
            return False
        self._free()
        self.hall, self.adopted = int(h[fx.C_ID]), True
        return True

    adopted = False

    # ---- the trigger ----------------------------------------------------------------------------------------------

    def _trigger(self, bot, rows: np.ndarray, start, now: float, t: int) -> bool:
        """Whether the rule acts now (the module's docstring: the main under `below`, the natural free, the bank, a
        worker, the base safe; with the camp standing a group clearly stronger than it, out of any fight)."""
        if self.retry_at is not None and now < self.retry_at:
            return False
        m = main_mine(rows, start)
        left = mine_gold(rows, float(m[fx.C_X]), float(m[fx.C_Y])) if m is not None else 0.0
        if left >= self.below * self.mine_full:
            return False
        if self.low_at is None:
            self.low_at = now
        nat = macros.natural(rows, start)
        if nat is None:
            return False
        mx, my = float(nat[fx.C_X]), float(nat[fx.C_Y])
        if hall_at(rows, self.side, mx, my, done=True) is not None:  # (the side took its natural itself: never fires)
            self.had = now
            return False
        if hall_at(rows, self.side, mx, my) is not None or hall_at(rows, 1 - self.side, mx, my) is not None:
            return False  # (a frame of its own going up, or the other side's: wait)
        nat_mine = mine_at(rows, mx, my)
        if self.race == "undead" and (nat_mine is None or int(nat_mine[fx.C_TYPE]) != NGOL):
            return False  # (only a plain mine is haunted)
        me = getattr(bot, "me", None)
        g, l = hall_cost(getattr(bot, "enc", None), self.race)
        if me is None or int(me[2]) < g or int(me[3]) < l:
            return False
        if not len(self._workers(rows)) or self._on_its_way(rows) or not self.tc._base_safe(rows, t):
            return False
        camp = self._camp(rows, mx, my)
        self.camp_now = bool(len(camp))
        if self.camp_now:
            if self.camp_tries >= CAMP_TRIES or self._group(rows, camp) is None:
                return False
        if self.asked is None:
            self.asked, self.main_left, self.camp = now, left, self.camp_now
            self.main = (int(m[fx.C_ID]) if m is not None else None, float(m[fx.C_X]) if m is not None else float(start[0]),
                         float(m[fx.C_Y]) if m is not None else float(start[1]))
            self.nat = (int(nat[fx.C_ID]), mx, my)
        self.cost = (g, l)
        return True

    camp_now = False

    def _workers(self, rows: np.ndarray) -> np.ndarray:
        """The side's living workers of its race that can be ordered: not inside a mine, not in a burrow."""
        alive = fx.own_alive(rows, self.side)
        return alive[(alive[:, fx.C_TYPE] == code(WORKER[self.race])) & (alive[:, fx.C_FLAGS] & (HIDDEN | LOADED) == 0)]

    def _on_its_way(self, rows: np.ndarray) -> bool:
        """A worker of the side's on its way to build a hall (its order the race's hall's type; undead: the haunt)."""
        alive = fx.own_alive(rows, self.side)
        return bool((alive[:, fx.C_ORDER] == code(HALL[self.race])).any())

    @staticmethod
    def _camp(rows: np.ndarray, mx: float, my: float) -> np.ndarray:
        """The natural's camp: the living creeps within macros.CAMP_NEAR of its mine (macros.camp's)."""
        c = rows[(rows[:, fx.C_OWNER] == 12) & (rows[:, fx.C_FLAGS] & (fx.DEAD | fx.STRUCTURE) == 0)]
        return c[np.hypot(c[:, fx.C_X] - mx, c[:, fx.C_Y] - my) < macros.CAMP_NEAR]

    def _enemy_near(self, rows: np.ndarray, units: np.ndarray) -> bool:
        """An enemy army unit the side sees within FIELD_SAFE of one of `units`."""
        fl = rows[:, fx.C_FLAGS]
        e = rows[(rows[:, fx.C_OWNER] == 1 - self.side) & (fl & (fx.DEAD | fx.STRUCTURE | fx.WORKER) == 0)
                 & ((rows[:, fx.C_VIS] >> self.side) & 1 > 0)]
        return bool(len(e) and len(units) and (np.hypot(e[:, None, fx.C_X] - units[None, :, fx.C_X],
                                                        e[:, None, fx.C_Y] - units[None, :, fx.C_Y]) < FIELD_SAFE).any())

    def _group(self, rows: np.ndarray, camp: np.ndarray) -> np.ndarray | None:
        """The side's heroes (every one above teacher.CREEP_HP) and its army within teacher.ESCORT of one of them, when
        CAMP_MARGIN times the camp's strength and out of any fight; else None."""
        from .teacher import CREEP_HP, ESCORT, _army_of
        alive = fx.own_alive(rows, self.side)
        alive = alive[alive[:, fx.C_FLAGS] & (HIDDEN | LOADED) == 0]
        heroes = alive[alive[:, fx.C_FLAGS] & fx.HERO > 0]
        if not len(heroes) or (heroes[:, fx.C_HP] <= CREEP_HP * np.maximum(heroes[:, fx.C_MAXHP], 1)).any():
            return None
        army = _army_of(alive)
        if len(army):
            army = army[(np.hypot(army[:, None, fx.C_X] - heroes[None, :, fx.C_X],
                                  army[:, None, fx.C_Y] - heroes[None, :, fx.C_Y]) < ESCORT).any(1)]
        group = np.concatenate([heroes, army])
        if _strength(group) < CAMP_MARGIN * _strength(camp) or self._enemy_near(rows, group):
            return None
        return group

    # ---- the camp -------------------------------------------------------------------------------------------------

    def _send(self, rows: np.ndarray, now: float) -> list:
        """A try at the camp: the group fixed, held, the hall's money kept; all of it attack-moves to the camp."""
        camp = self._camp(rows, self.nat[1], self.nat[2])
        group = self._group(rows, camp)
        if group is None:
            return []
        self.camp_tries += 1
        self.try_at = now
        if self.camp_first is None:
            self.camp_first = now
        self.group = set(group[:, fx.C_ID].tolist())
        self.held = frozenset(self.group)
        self.keeping = True
        self._resent = {}
        return self._attack(rows, camp, now)

    def _attack(self, rows: np.ndarray, camp: np.ndarray, now: float) -> list:
        """The group's units not attack-moving, to the camp's middle (each at most every RESEND seconds)."""
        cx, cy = float(camp[:, fx.C_X].mean()), float(camp[:, fx.C_Y].mean())
        out = []
        for r in rows[np.isin(rows[:, fx.C_ID], list(self.group)) & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)].tolist():
            u = int(r[fx.C_ID])
            last = self._resent.get(u)
            if last is not None and (int(r[fx.C_ORDER]) == ATTACK or now - last < RESEND):
                continue
            self._resent[u] = now
            o = PointOrder(u, ATTACK, cx, cy)
            self._sent[id(o)] = ("camp", o)
            out.append((o, None))
        self.camp_orders += len(out)
        return out

    def _fight(self, bot, rows: np.ndarray, start, now: float, t: int, budget, costs) -> list:
        """A try under way: the camp fallen (on to the hall, this look), given up, or the group's stopped units again."""
        from .teacher import EARLY_FIGHT_HP
        mx, my = self.nat[1], self.nat[2]
        camp = self._camp(rows, mx, my)
        if not len(camp):
            self.camp_cleared, self.camp_end, self.fell_at = True, "cleared", now
            self.held, self.group = frozenset(), set()
            return self._hall(bot, rows, start, now, t, budget, costs)
        g = rows[np.isin(rows[:, fx.C_ID], list(self.group)) & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)]
        heroes = g[g[:, fx.C_FLAGS] & fx.HERO > 0]
        why = ("taken" if hall_at(rows, 1 - self.side, mx, my) is not None else
               "time" if now - self.try_at > CAMP_WINDOW else
               "base" if not self.tc._base_safe(rows, t) else
               "hero" if not len(heroes) or (heroes[:, fx.C_HP] <= EARLY_FIGHT_HP * np.maximum(heroes[:, fx.C_MAXHP], 1)).any()
               else "weak" if _strength(g) < FIGHT_MARGIN * _strength(camp) else
               "enemy" if self._enemy_near(rows, g) else None)
        if why is not None:  # (given up: the group and the money free; another try later, the trigger's checks again)
            self.camp_end = why
            self._free()
            self.retry_at = now + RETRY_AFTER
            return []
        self.held = frozenset(int(u) for u in g[:, fx.C_ID].tolist())
        return self._attack(rows, camp, now)

    # ---- the hall -------------------------------------------------------------------------------------------------

    def _halls(self, rows: np.ndarray) -> np.ndarray:
        """The side's living halls of the rule's type near the natural: near the spot (undead: its haunted mine on the
        natural's mine)."""
        alive = fx.own_alive(rows, self.side)
        h = alive[alive[:, fx.C_TYPE] == code(HALL[self.race])]
        if self.race == "undead":
            return h[np.hypot(h[:, fx.C_X] - self.nat[1], h[:, fx.C_Y] - self.nat[2]) < MINE_AT]
        hx, hy = macros.hall_spot(self.nat[1], self.nat[2], *self._start)
        return h[np.hypot(h[:, fx.C_X] - hx, h[:, fx.C_Y] - hy) < HALL_NEAR]

    _start = (0.0, 0.0)

    def _hall(self, bot, rows: np.ndarray, start, now: float, t: int, budget, costs) -> list:
        """The hall's order (once the natural is free), or its frame looked for; the money kept meanwhile for HALL_HOLD
        seconds after the camp's fall at most."""
        self._start = (float(start[0]), float(start[1]))
        mx, my = self.nat[1], self.nat[2]
        if self.hall_sent_at is not None:
            new = self._halls(rows)
            new = new[~np.isin(new[:, fx.C_ID], list(self._pre))]
            if len(new):  # (its own frame, there since its order)
                self.hall, self.hall_started = int(new[0, fx.C_ID]), now
                self._free()
                return self._after(bot, rows, now)
            if now - self.hall_sent_at < HALL_WAIT:
                return []  # (a builder on its way)
            self.hall_sent_at, self.held = None, frozenset()
        if self.hall_orders >= HALL_TRIES:
            self.done = True
            self._free()
            return []
        hold_over = self.fell_at is not None and now - self.fell_at > HALL_HOLD
        site = macros.site(rows, start)
        if site is None or self._on_its_way(rows) or not self.tc._base_safe(rows, t):
            if hold_over or site is None and hall_at(rows, 1 - self.side, mx, my) is not None:
                self.keeping = False
            return []
        g, l = hall_cost(getattr(bot, "enc", None), self.race, costs)
        me = getattr(bot, "me", None)
        money = budget if budget is not None else ([int(me[2]), int(me[3])] if me is not None else None)
        mine, _, _, hx, hy = site
        builder = self._builder(bot, rows, hx, hy) if money is not None and money[0] >= g and money[1] >= l else None
        if builder is None:
            if hold_over:
                self.keeping = False
            return []
        if budget is not None:  # (the step's money: the policy's paid orders after this get what is left)
            budget[0] -= g
            budget[1] -= l
        cmd = TargetOrder(builder, HAUNT, int(mine)) if self.race == "undead" else Build(builder, code(HALL[self.race]), hx, hy)
        self.hall_orders += 1
        self.hall_sent_at, self.builder, self.keeping = now, builder, False
        self._pre = set(self._halls(rows)[:, fx.C_ID].tolist())
        self.held = frozenset({builder})
        self._sent[id(cmd)] = ("hall", cmd)
        return [(cmd, None)]

    def _builder(self, bot, rows: np.ndarray, x: float, y: float) -> int | None:
        """The hall's builder: a worker of the side's without work or a chopper (Teacher._spare_workers: the view's
        choppers), else the free one nearest (x, y); none inside a mine or a burrow, on its way to build, or that the
        agent keeps (play.BCAgent.committed)."""
        from .teacher import _free
        alive = fx.own_alive(rows, self.side)
        wk = code(WORKER[self.race])
        view = getattr(bot, "view", None)
        self.tc.economy = (False, getattr(view, "lumber_now", None) or set(), getattr(bot, "trees", {}))
        committed = getattr(bot, "committed", None)
        for pool in (self.tc._spare_workers(alive),
                     alive[(alive[:, fx.C_FLAGS] & (HIDDEN | LOADED) == 0) & _free(alive)]):
            pool = pool[pool[:, fx.C_TYPE] == wk]
            if committed is not None and len(pool):
                pool = pool[[not committed(int(u)) for u in pool[:, fx.C_ID].tolist()]]
            if len(pool):
                return int(pool[int(np.argmin(np.hypot(pool[:, fx.C_X] - x, pool[:, fx.C_Y] - y))), fx.C_ID])
        return None

    # ---- the hall's life, the workers ------------------------------------------------------------------------------

    def _moving(self, now: float) -> bool:
        """Within the workers' window: MOVE_FOR after the new mine could be mined, MOVE_AFTER_DRY after the main's end."""
        return (self.move_from is not None and len(self.moved) < MOVE_MAX
                and (now - self.move_from <= MOVE_FOR or self.main_gone is not None and now - self.main_gone <= MOVE_AFTER_DRY))

    def _after(self, bot, rows: np.ndarray, now: float) -> list:
        """The rule's hall: started, done, lost; then the new mine's workers and its gold."""
        self.held = frozenset()
        mx, my = self.nat[1], self.nat[2]
        h = rows[(rows[:, fx.C_ID] == self.hall) & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)]
        if not len(h):  # (destroyed, or a frame cancelled)
            if self.hall_lost is None:
                self.hall_lost = now
            self.moved_to, self.done = None, True
            self._gold(rows, mx, my)
            return []
        if self.hall_done is None:
            if int(h[0, fx.C_FLAGS]) & fx.CONSTRUCTING:
                return []
            self.hall_done = now
        out: list = []
        if self.new_mine is None:
            m = mine_at(rows, mx, my)
            want = {"undead": HAUNT, "nightelf": EGOL}.get(self.race, NGOL)
            if m is not None and int(m[fx.C_TYPE]) == want and (want == NGOL or (
                    int(m[fx.C_OWNER]) == self.side and not int(m[fx.C_FLAGS]) & fx.CONSTRUCTING)):
                self.new_mine, self.move_from = int(m[fx.C_ID]), now
                self.gold0 = mine_gold(rows, mx, my)
                self.moved_to = (self.main[0], self.new_mine)  # (night elf: from the entangling, after the tree)
            elif self.race == "nightelf" and not fx.MACROS and hasattr(bot, "_entangle"):
                return [(c, None) for c in bot._entangle(rows)]  # (--macros does it at every step: play.BCAgent)
            else:
                return out
        self._gold(rows, mx, my)
        if self.main_gone is None and self.main is not None and self.main[0] is not None and not (
                (rows[:, fx.C_ID] == self.main[0]) & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)).any():
            self.main_gone = now
        if self._moving(now):
            out += self._move(bot, rows)
        return out

    def _gold(self, rows: np.ndarray, mx: float, my: float) -> None:
        if self.gold0 is not None:
            self.gold_second = max(self.gold_second, self.gold0 - mine_gold(rows, mx, my))

    def _move(self, bot, rows: np.ndarray) -> list:
        """The main's gold workers to the new mine: those of the main first (bit 512's count, the view's assignments),
        then the workers in a gold harvest near it, then idle ones near it or near the new mine (its builder, a night
        elf's wisps out of the main once it is gone); not inside a mine or a burrow, on their way to build, kept by the
        agent, on lumber, or sent before."""
        from .teacher import _free
        view = getattr(bot, "view", None)
        assign = getattr(view, "assign", None) or {}
        mine_of = getattr(view, "mine_of", None) or {}
        lumber = getattr(view, "lumber_now", None) or set()
        gold = getattr(view, "__dict__", {}).get("gold") if view is not None else None
        gold_of = getattr(gold, "of", None) or {}
        committed = getattr(bot, "committed", None)
        alive = fx.own_alive(rows, self.side)
        w = alive[(alive[:, fx.C_TYPE] == code(WORKER[self.race])) & (alive[:, fx.C_FLAGS] & (HIDDEN | LOADED) == 0)
                  & _free(alive)]
        main_id, x0, y0 = self.main
        d = np.hypot(w[:, fx.C_X] - x0, w[:, fx.C_Y] - y0)
        dn = np.hypot(w[:, fx.C_X] - self.nat[1], w[:, fx.C_Y] - self.nat[2])
        ranked = []
        for r, dist, dnew in zip(w.tolist(), d.tolist(), dn.tolist()):
            u, order = int(r[fx.C_ID]), int(r[fx.C_ORDER])
            if u in self.moved or (committed is not None and committed(u)) or assign.get(u) == "lumber" or u in lumber:
                continue
            if mine_of.get(u) == self.new_mine or gold_of.get(u) == self.new_mine:
                continue
            if main_id is not None and (gold_of.get(u) == main_id or mine_of.get(u) == main_id):
                rank = 0
            elif dist < GOLD_NEAR and order in fx.HARVESTING:
                rank = 1
            elif order == 0 and (dist < MAIN_NEAR or dnew < MAIN_NEAR):
                rank = 2
            else:
                continue
            ranked.append((rank, dist, u))
        out = []
        for _, _, u in sorted(ranked)[:MOVE_MAX - len(self.moved)]:
            cmd = TargetOrder(u, HARVEST, self.new_mine)
            self._sent[id(cmd)] = ("move", cmd)
            out.append((cmd, "gold"))
        self.held = frozenset(c.unit for c, _ in out)
        return out

    # ---- the game's answers, the harvest rewrite, the row ---------------------------------------------------------

    def results(self, cmds, oks) -> None:
        """The game's answers to the step's commands (play.BCAgent.accepted): a refused hall is tried again at the next
        look (HALL_TRIES a game; its money kept meanwhile, as after the camp), a taken harvest counts its worker as
        moved."""
        if not self._sent:
            return
        for c, ok in zip(cmds, oks):
            got = self._sent.get(id(c))
            if got is None or got[1] is not c:
                continue
            if got[0] == "hall" and not ok:
                self.hall_refused += 1
                self.hall_sent_at, self.held = None, frozenset()
                self.keeping = self.hall_orders < HALL_TRIES  # (the game gave the money back: kept HALL_HOLD at most)
                if self.keeping:
                    self.fell_at = self._last_now
            elif got[0] == "move" and ok:
                self.moved.add(int(c.unit))
        self._sent = {}

    def room(self, bot, sel: np.ndarray, gold, added: dict, unit: int) -> bool:
        """Whether the new mine takes `unit` (a harvest the policy points at the dry main goes there instead): bit 512's
        count when it has one for the mine (human, orc), else a haunted or entangled mine's workers
        (play.BCAgent._mine_cands), else the units the view has on it, under MOVE_MAX."""
        new = self.new_mine
        if gold is not None and new in getattr(gold, "on", {}):
            return not gold.full(new, unit, added.get(new, 0))
        if self.race in ("undead", "nightelf") and hasattr(bot, "_mine_cands"):
            want = HAUNT if self.race == "undead" else EGOL
            for c in bot._mine_cands(sel, want, True):
                if c[1] == new:
                    return len(c[4]) - c[4].count(unit) + added.get(new, 0) < fx.MINE_WORKERS
            return False
        mine_of = getattr(getattr(bot, "view", None), "mine_of", None) or {}
        ids = set(sel[:, fx.C_ID].tolist())
        n = sum(1 for u, m in mine_of.items() if m == new and u != unit and u in ids)
        return n + added.get(new, 0) < MOVE_MAX

    def report(self) -> dict:
        """The episode row's: game seconds (None: not happened), counts; `gold_second` the second mine's gold gathered
        from the hall done on (its mine's gold then, less at the looks since); `held_s` the game seconds the army was
        held, `kept_s` those the hall's money was kept; `camp_end` how the last try ended (cleared, time, base, hero, weak,
        enemy, taken); `policy_hall` when a hall of the policy's own at the natural was done (the workers' step served
        it; `hall_started` and `hall_done` are the rule's hall's alone)."""
        r = lambda v: None if v is None else round(float(v), 1)  # noqa: E731
        out = {"below": self.below, "low_at": r(self.low_at), "asked": r(self.asked),
               "main_left": None if self.main_left is None else int(self.main_left),
               "camp": self.camp, "camp_tries": self.camp_tries, "camp_cleared": self.camp_cleared,
               "camp_orders": self.camp_orders, "held_s": r(self.held_s), "kept_s": r(self.kept_s),
               "hall_orders": self.hall_orders, "hall_started": r(self.hall_started), "hall_done": r(self.hall_done),
               "workers_moved": len(self.moved), "gold_second": int(max(self.gold_second, 0.0))}
        if self.adopted:  # (the policy's own hall: its finish, not the rule's)
            out["hall_done"], out["policy_hall"] = None, r(self.hall_done)
        for k in ("had", "hall_lost"):
            if getattr(self, k) is not None:
                out[k] = r(getattr(self, k))
        for k in ("camp_end", "hall_refused", "held_orders", "rewritten"):
            if getattr(self, k):
                out[k] = getattr(self, k)
        return out
