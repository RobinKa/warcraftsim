"""The late second mine (2026-12-06; docs/proposals/fable-review-2026-12-05.md, part 2.3 and R1): a play-time rule of a
policy spec ("late_expand", policyspec.py) or of selfplay --late-expand. Head-to-head games are decided at minutes 4-8
and then played out on one mine, which is empty by minutes ~24-30; no side expands (24 of 15,268 sides) and the 8.9% ties
are stand-offs of two sides with no income and ~800 gold banked. The rule takes the side's natural once its main runs dry.

Once a game, on its side alone, looked at every LOOK steps in the side's own view (its own units, the creeps, the enemy
units it sees; never the other side's view or state):

* the trigger: the side's main mine (the gold mine nearest its start, within macros.NATURAL_FROM_START; gone counts as
  empty) holds under `below` of a full mine (the map's, features.Encoder.mine_full); its base is not under attack (no
  enemy army unit it sees within teacher.BASE_SAFE of one of its finished halls, teacher.Teacher._base_safe); its bank
  covers the hall (the race's hall, undead's haunted gold mine: the order class's cost, as the --macros expand order
  pays, play.BCAgent.commands); it has a worker for it (undead: an acolyte, the natural's mine a plain one to haunt);
  and no hall stands or is going up at the natural (its own: the rule never fires, `had`; the other side's: it waits);
* the camp: while the natural's camp stands (macros.camp), the side's heroes and the army within teacher.ESCORT of them
  attack-move to it, under teacher.Teacher._early_camp's own checks (every hero above CREEP_HP of its hit points on the
  way, EARLY_FIGHT_HP at the camp; the group EARLY_MARGIN times the camp's strength on the way, as strong at it). While
  the checks hold, the policy's own orders to the group are not sent (`held`, play.BCAgent.commands: as the town portal
  escape's heroes); when they fail, or the base is attacked, the group is the policy's again and the rule waits. The army
  is sent for CAMP_WINDOW game seconds at most from its first order, then never again: the camp must then fall otherwise;
* the hall: once the natural is free (macros.site: its camp gone, no hall there) and the base safe and the step's money
  (what the policy's paid orders of the step left) covers it, the --macros expand order as play.BCAgent carries it out:
  the race's hall at people's spot (macros.EXPAND_SPOTS, macros.hall_spot), undead's acolyte haunting the mine; the hall's
  cost is taken from the step's budget before the policy's paid orders. The builder: a worker without work or a chopper
  first (teacher.Teacher._spare_workers), else the free one nearest the spot; never one inside a mine, in a burrow, or on
  its way to build. Night elf's tree of life entangles the mine by play.BCAgent._entangle (with --macros; without, the
  rule calls it). At most HALL_TRIES orders a game (refused, or no frame HALL_WAIT seconds after a taken one);
* the workers: once the hall is done and the new mine can be mined (human, orc: the plain mine; undead: the haunted one;
  night elf: the entangled one), the dry main's gold workers (by --econ-masks bit 512's count, the view's assignments,
  undead's harvesting acolytes, idle ones near the main) harvest the new mine, MOVE_MAX at most, for MOVE_FOR seconds
  (those inside the mine come out meanwhile). From then on a harvest the policy points at the main goes to the new mine
  while the new one has room (play.BCAgent.commands, as bit 512 rewrites a harvest's mine), until the new hall falls.

Nothing is labelled and nothing is kept back ahead of time: the hall's money is taken on the step its order goes out, from
a bank that covers it. The episode row's "late_expand" (report): when it was asked, the camp cleared by the army, the
hall's orders, start and finish, the workers moved, the gold gathered from the second mine.

Past forms, and how this differs: fgself-202 (expansion lessons from half a mine, uncapped) and 254/256 (a second base by
minute 11-16, a reserve kept for minutes, workers' lessons) taught the policy to expand early and starved the army in the
rush's minutes; 223 (the late capped lesson) ran ~2.5 uncapped camp lessons a game, an attack-move every unit gives. This
is a rule: no labels (no pull on the policy's other orders, nothing to fade), no reserve, one firing a game from a main
under `below` (minute ~17-19 at the races' rates), the army sent under the camp's checks for CAMP_WINDOW at most."""

from __future__ import annotations

import numpy as np

from ..protocol import Build, TargetOrder
from . import features as fx
from . import macros

LOOK = 4  # steps between two looks (2 s at 0.5 s a step)
LATE_LOOK = 20  # (after the workers' window: the hall's life and the second mine's gold, every 10 s)
CAMP_WINDOW = 150.0  # game seconds from the army's first camp order in which it may be sent (expand_probe: the camp dead
# ~95-100 s after the order, the walk included)
HALL_TRIES = 3  # the hall's build order at most so often a game (refused, a builder killed on its way)
HALL_WAIT = 90.0  # game seconds after a taken order with no frame at the natural: the order is given again
MOVE_FOR = 60.0  # game seconds after the hall is done (the new mine minable) in which the main's gold workers are sent
MOVE_MAX = fx.MINE_WORKERS  # workers to the new mine at most (a mine's five)
MAIN_NEAR = 1500.0  # (a gold worker of the main: this near its mine; the hall is ~780 from it on Echo Isles)
MINE_AT = 300.0  # (the natural's mine, haunted or entangled: within this of the plain mine's place)
HARVEST, ATTACK, REPAIR = 852018, 851983, 852024
HIDDEN = 16  # (UnitFlags.HIDDEN: a worker inside a gold mine; LOADED: in a burrow, a wisp in an entangled mine)
LOADED = 32
HALL = {"human": "htow", "orc": "ogre", "undead": "ugol", "nightelf": "etol"}  # (the expand order's build, play.py's)
HAUNT = int.from_bytes(b"ugol", "big")
NGOL, EGOL = int.from_bytes(b"ngol", "big"), int.from_bytes(b"egol", "big")
WORKER = {"human": "hpea", "orc": "opeo", "undead": "uaco", "nightelf": "ewsp"}
# the halls' gold and lumber on the real game's rules, when the vocabulary has no class for them (an encoder's costs: the
# map's)
HALL_COST = {"human": (385, 205), "orc": (385, 185), "undead": (255, 220), "nightelf": (340, 185)}


def code(c: str) -> int:
    return int.from_bytes(c.encode(), "big")


def main_mine(rows: np.ndarray, start: tuple[float, float]) -> np.ndarray | None:
    """The gold mine (plain, haunted, entangled) nearest `start` within macros.NATURAL_FROM_START, its row, or None
    (teacher.Teacher._main_low's mine)."""
    m = rows[fx.isin(rows[:, fx.C_TYPE], macros.MINE_CODES) & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)]
    if not len(m):
        return None
    d = np.hypot(m[:, fx.C_X] - start[0], m[:, fx.C_Y] - start[1])
    i = int(np.argmin(d))
    return m[i] if d[i] < macros.NATURAL_FROM_START else None


def hall_at(rows: np.ndarray, owner: int, x: float, y: float) -> np.ndarray | None:
    """A living hall of `owner`'s (any tier, a frame too) or its haunted or entangled mine within macros.TAKEN_NEAR of
    (x, y), the nearest's row, or None."""
    h = rows[(rows[:, fx.C_OWNER] == owner) & fx.isin(rows[:, fx.C_TYPE], macros.HOLD_CODES)
             & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)]
    if not len(h):
        return None
    d = np.hypot(h[:, fx.C_X] - x, h[:, fx.C_Y] - y)
    i = int(np.argmin(d))
    return h[i] if d[i] < macros.TAKEN_NEAR else None


def mine_at(rows: np.ndarray, x: float, y: float) -> np.ndarray | None:
    """The living gold mine (plain, haunted, entangled) within MINE_AT of (x, y), its row, or None (mined out)."""
    m = rows[fx.isin(rows[:, fx.C_TYPE], macros.MINE_CODES) & (rows[:, fx.C_FLAGS] & fx.DEAD == 0)]
    if not len(m):
        return None
    d = np.hypot(m[:, fx.C_X] - x, m[:, fx.C_Y] - y)
    i = int(np.argmin(d))
    return m[i] if d[i] < MINE_AT else None


def hall_cost(enc, race: str, costs=None) -> tuple[int, int]:
    """The race's hall (undead: haunting a mine) in gold and lumber: the expand order's class's cost in `costs` (the
    step's table, play.BCAgent.commands) or the encoder's, else HALL_COST."""
    c = (getattr(enc, "expand_via", None) or {}).get(race)
    tab = costs if costs is not None else getattr(enc, "costs", None)
    if c is not None and tab is not None:
        return int(tab[c][0]), int(tab[c][1])
    return HALL_COST[race]


def hero_facts(rows: np.ndarray, side: int) -> list:
    """The side's living heroes as teacher's facts (rulesnative.HF fields each: the row's index in `rows`, its id, hit
    points, maximum, 6 items), Teacher._early_camp's `live`."""
    from .rulesnative import HF
    fl = rows[:, fx.C_FLAGS]
    out: list = []
    for i in np.flatnonzero((rows[:, fx.C_OWNER] == side) & (fl & fx.HERO > 0) & (fl & fx.DEAD == 0)).tolist():
        r = rows[i]
        items = [int(v) for v in r[fx.C_ITEM0:fx.C_ITEM0 + 6]] if rows.shape[1] >= fx.C_ITEM0 + 6 else [0] * 6
        out += [i, int(r[fx.C_ID]), int(r[fx.C_HP]), int(r[fx.C_MAXHP]), *items][:HF]
    return out


class LateExpand:
    """One side's late second mine in one game (the module's docstring). play.BCAgent.commands calls step() at each of
    the side's steps (its orders appended after the policy's, `held` keeps the policy's orders from those units) and
    results() with the game's answers; report() is the episode row's."""

    def __init__(self, side: int, race: str, below: float, mine_full: float = 12500.0):
        from random import Random

        from .teacher import Teacher
        self.side, self.race, self.below, self.mine_full = side, race, float(below), float(mine_full)
        # (the teacher's base-safety and camp tests; a teacher of its own: no lessons, nothing drawn that matters)
        self.tc = Teacher(side, race, Random(0), None)
        self.held: frozenset = frozenset()  # (this look's units the policy's orders are not sent to)
        self._look = None
        self._sent: dict = {}  # (id of a command of the step -> (its kind, it))
        self.asked = self.main_left = self.had = None
        self.main = self.nat = None  # ((id or None, x, y) of the main mine at the ask; (id, x, y) of the natural's)
        self.camp: bool | None = None  # (its camp stood at the ask)
        self.camp_first = None
        self.camp_orders, self.camp_cleared, self.camp_over = 0, False, False
        self._fighting: set = set()
        self.hall = None  # (the hall's id at the natural)
        self.hall_orders = self.hall_refused = 0
        self.hall_sent_at = None
        self.hall_started = self.hall_done = self.hall_lost = None
        self.new_mine = self.move_from = None  # (the new mine's id; when it could first be mined)
        self.moved_to: tuple | None = None  # ((the main's id, the new mine's id): play.BCAgent's harvest rewrite)
        self.moved: set = set()
        self.gold0 = self.gold_left = None
        self.held_orders = self.rewritten = 0  # (play.BCAgent's counts: the policy's orders not sent, harvests rewritten)
        self.done = False

    # ---- the step -----------------------------------------------------------------------------------------------

    def step(self, bot, budget: list | None = None, costs=None) -> list:
        """This step's orders of the rule for `bot` (play.BCAgent: its rows, money, view and step) -> [(command, what it
        harvests: "gold" or None)]. `budget`: the step's [gold, lumber] before the policy's paid orders (play.BCAgent.
        commands'; the hall's cost is taken from it, in place, when its order goes out); `costs`: the step's cost table."""
        t = int(getattr(bot, "t", 0))
        every = LATE_LOOK if self.done or (self.move_from is not None and self._now(bot) - self.move_from > MOVE_FOR) else LOOK
        if self._look is not None and 0 <= t - self._look < every:
            return []
        self._look = t
        self._sent = {}
        rows, view = getattr(bot, "rows", None), getattr(bot, "view", None)
        start = getattr(view, "start", None)
        if rows is None or start is None or self.done or self.had is not None:
            self.held = frozenset()
            return []
        now = self._now(bot)
        if self.asked is None:
            self.held = frozenset()
            if not self._trigger(bot, rows, start, now, t):
                return []
        if self.hall is None:
            h = hall_at(rows, self.side, self.nat[1], self.nat[2])
            if h is not None:
                self.hall, self.hall_started = int(h[fx.C_ID]), now
                self._camp_end()
            else:
                return self._camp_and_hall(bot, rows, start, now, t, budget, costs)
        return self._after(bot, rows, now)

    @staticmethod
    def _now(bot) -> float:
        now = getattr(bot, "now", None)
        if now is None:
            view = getattr(bot, "view", None)
            now = int(getattr(bot, "t", 0)) * float(getattr(view, "step_seconds", 0.5) or 0.5)
        return float(now)

    def _trigger(self, bot, rows: np.ndarray, start, now: float, t: int) -> bool:
        """Whether the rule fires now (the module's docstring: the main under `below`, the base safe, the bank, a worker,
        the natural free of halls); fired: asked, the main's and the natural's places, whether the camp stands."""
        m = main_mine(rows, start)
        left = float(m[fx.C_RESOURCE]) if m is not None else 0.0
        if left >= self.below * self.mine_full:
            return False
        nat = macros.natural(rows, start)
        if nat is None:
            return False
        mx, my = float(nat[fx.C_X]), float(nat[fx.C_Y])
        if hall_at(rows, self.side, mx, my) is not None:  # (the side took its natural by itself: the rule never fires)
            self.had = now
            return False
        if hall_at(rows, 1 - self.side, mx, my) is not None:  # (the other side's: wait)
            return False
        if self.race == "undead" and int(nat[fx.C_TYPE]) != NGOL:  # (only a plain mine is haunted)
            return False
        me = getattr(bot, "me", None)
        g, l = hall_cost(getattr(bot, "enc", None), self.race)
        if me is None or int(me[2]) < g or int(me[3]) < l:
            return False
        if not len(self._workers(rows)) or self._on_its_way(rows):
            return False
        if not self.tc._base_safe(rows, t):
            return False
        self.asked, self.main_left = now, left
        self.main = (int(m[fx.C_ID]) if m is not None else None, float(m[fx.C_X]) if m is not None else float(start[0]),
                     float(m[fx.C_Y]) if m is not None else float(start[1]))
        self.nat = (int(nat[fx.C_ID]), mx, my)
        self.camp = macros.camp(rows, start) is not None
        return True

    def _workers(self, rows: np.ndarray) -> np.ndarray:
        """The side's living workers of its race that can be ordered: not inside a mine, not in a burrow."""
        alive = fx.own_alive(rows, self.side)
        return alive[(alive[:, fx.C_TYPE] == code(WORKER[self.race])) & (alive[:, fx.C_FLAGS] & (HIDDEN | LOADED) == 0)]

    def _on_its_way(self, rows: np.ndarray) -> bool:
        """A worker of the side's on its way to build a hall (its order the race's hall's type; undead: the haunt)."""
        alive = fx.own_alive(rows, self.side)
        return bool((alive[:, fx.C_ORDER] == code(HALL[self.race])).any())

    def _camp_end(self) -> None:
        if self.camp_first is not None and not self.camp_over:
            self.camp_over = True
        self.held, self._fighting = frozenset(), set()

    def _camp_and_hall(self, bot, rows: np.ndarray, start, now: float, t: int, budget, costs) -> list:
        mx, my = self.nat[1], self.nat[2]
        if macros.camp(rows, start) is not None:
            return self._fight(rows, now, t, mx, my)
        if self.camp_first is not None and not self.camp_over and hall_at(rows, 1 - self.side, mx, my) is None:
            self.camp_cleared = True  # (the camp fell while the army was sent)
        self._camp_end()
        site = macros.site(rows, start)
        if site is None or self.hall_orders >= HALL_TRIES:  # (taken by the other side, or tried out)
            return []
        if self.hall_sent_at is not None and now - self.hall_sent_at < HALL_WAIT:
            return []  # (a builder on its way, or its frame not yet in the rows)
        if self._on_its_way(rows) or not self.tc._base_safe(rows, t):
            return []
        g, l = hall_cost(getattr(bot, "enc", None), self.race, costs)
        me = getattr(bot, "me", None)
        money = budget if budget is not None else ([int(me[2]), int(me[3])] if me is not None else None)
        if money is None or money[0] < g or money[1] < l:
            return []
        mine, _, _, hx, hy = site
        builder = self._builder(bot, rows, hx, hy)
        if builder is None:
            return []
        if budget is not None:  # (the step's money: the policy's paid orders after this get what is left)
            budget[0] -= g
            budget[1] -= l
        cmd = TargetOrder(builder, HAUNT, int(mine)) if self.race == "undead" else Build(builder, code(HALL[self.race]), hx, hy)
        self.hall_orders += 1
        self.hall_sent_at = now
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

    def _fight(self, rows: np.ndarray, now: float, t: int, mx: float, my: float) -> list:
        """The natural's camp standing: the heroes and the army near them to it, under Teacher._early_camp's checks."""
        if self.camp_over or (self.camp_first is not None and now - self.camp_first > CAMP_WINDOW):
            self._camp_end()
            return []
        if not self.tc._base_safe(rows, t):
            self.held, self._fighting = frozenset(), set()
            return []
        self.tc.last.pop("expansion: its camp", None)  # (its checks alone decide, at every look)
        orders = self.tc._early_camp(rows, hero_facts(rows, self.side), mx, my, t)
        if not orders:
            self.held, self._fighting = frozenset(), set()
            return []
        if self.camp_first is None:
            self.camp_first = now
        self.held = frozenset(int(o.unit) for o in orders)
        cur = dict(zip(rows[:, fx.C_ID].tolist(), rows[:, fx.C_ORDER].tolist()))
        # (again only to a unit not attack-moving there already: a repeat restarts its swing, --order-masks bit 8)
        send = [o for o in orders if int(o.unit) not in self._fighting or cur.get(int(o.unit)) != ATTACK]
        self._fighting = set(self.held)
        self.camp_orders += len(send)
        for o in send:
            self._sent[id(o)] = ("camp", o)
        return [(o, None) for o in send]

    def _after(self, bot, rows: np.ndarray, now: float) -> list:
        """The hall at the natural: started, done, lost; then the new mine's workers and its gold."""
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
                self.new_mine, self.gold0, self.move_from = int(m[fx.C_ID]), float(m[fx.C_RESOURCE]), now
                self.moved_to = (self.main[0], self.new_mine)  # (night elf: from the entangling, after the tree)
            elif self.race == "nightelf" and not fx.MACROS and hasattr(bot, "_entangle"):
                out += [(c, None) for c in bot._entangle(rows)]  # (--macros does it at every step: play.BCAgent)
                return out
            else:
                return out
        self._gold(rows, mx, my)
        if now - self.move_from <= MOVE_FOR and len(self.moved) < MOVE_MAX:
            out += self._move(bot, rows)
        return out

    def _gold(self, rows: np.ndarray, mx: float, my: float) -> None:
        if self.gold0 is None:
            return
        m = mine_at(rows, mx, my)
        self.gold_left = float(m[fx.C_RESOURCE]) if m is not None else 0.0

    def _move(self, bot, rows: np.ndarray) -> list:
        """The dry main's gold workers to the new mine: those of the main first (bit 512's count, the view's
        assignments), then the other gold workers near it (undead: harvesting acolytes), then idle ones near it or
        near the new mine (its builder); not inside a mine or a burrow, on their way to build, kept by the agent, or
        sent before."""
        from .teacher import _free
        view = getattr(bot, "view", None)
        assign = getattr(view, "assign", None) or {}
        mine_of = getattr(view, "mine_of", None) or {}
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
            if u in self.moved or (committed is not None and committed(u)) or assign.get(u) == "lumber":
                continue
            if main_id is not None and (gold_of.get(u) == main_id or mine_of.get(u) == main_id):
                rank = 0
            elif dist < MAIN_NEAR and (assign.get(u) == "gold" or (self.race == "undead" and order in fx.HARVESTING)):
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
        look (HALL_TRIES a game), a taken harvest counts its worker as moved."""
        if not self._sent:
            return
        for c, ok in zip(cmds, oks):
            got = self._sent.get(id(c))
            if got is None or got[1] is not c:
                continue
            if got[0] == "hall" and not ok:
                self.hall_refused += 1
                self.hall_sent_at = None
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
        from the hall done on (its mine's gold then, less at the last look)."""
        r = lambda v: None if v is None else round(float(v), 1)  # noqa: E731
        out = {"below": self.below, "asked": r(self.asked), "main_left": None if self.main_left is None else int(self.main_left),
               "camp": self.camp, "camp_cleared": self.camp_cleared, "camp_orders": self.camp_orders,
               "hall_orders": self.hall_orders, "hall_started": r(self.hall_started), "hall_done": r(self.hall_done),
               "workers_moved": len(self.moved),
               "gold_second": (int(max(self.gold0 - self.gold_left, 0.0))
                               if self.gold0 is not None and self.gold_left is not None else 0)}
        for k in ("had", "hall_lost"):
            if getattr(self, k) is not None:
                out[k] = r(getattr(self, k))
        for k in ("hall_refused", "held_orders", "rewritten"):
            if getattr(self, k):
                out[k] = getattr(self, k)
        return out
