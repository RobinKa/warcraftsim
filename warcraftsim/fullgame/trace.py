"""The per-step trace a whole-game player writes for its video's panel (fullgame.overlay); no
imaging here, so the players can import it without Pillow."""

from __future__ import annotations

import functools

from ..protocol import Observation

DEAD_FLAG = 1024  # the unit flags' dead bit (an int test, not an enum operation: per unit per step)
HERO_FLAG = 1  # (protocol.UnitFlags.HERO)
_FX = None  # (fullgame.features, once imported: _features())


def _features():
    """fullgame.features, imported on first use (an import statement in a function had cost ~5k instructions a call)."""
    global _FX
    if _FX is None:
        from . import features
        _FX = features
    return _FX


def heroes(obs: Observation) -> dict[str, list]:
    """Each player's heroes: [type, level, alive, [each ability slot's level (data.abilities order)], [its items' types]]."""
    from .features import rawcode
    out: dict[str, list] = {"0": [], "1": []}
    ua = getattr(obs, "unit_array", None)
    if ua is not None:  # (native observations: columns of native.py; the 6 items at 17-22, the abilities' levels at
        for r in ua[(ua[:, 11] & HERO_FLAG) > 0].tolist():  # 23, 25, 27, 29)
            if r[2] in (0, 1):
                out[str(r[2])].append([rawcode(r[1]), r[14], int(not r[11] & DEAD_FLAG), r[23:31:2],
                                       [rawcode(v) for v in r[17:23] if v]])
        return out
    for u in obs.units:
        if u.is_hero and u.owner in (0, 1):
            out[str(u.owner)].append([u.type, u.hero_level, int(u.alive), [lv for lv, _ in u.abilities],
                                      [rawcode(v) if isinstance(v, int) else v for v in u.items if v]])
    return out


def trace_step(t: int, obs: Observation, material: dict, orders: dict, upgrades: dict | None = None,
               making: dict | None = None, **policy) -> dict:
    """One step's row: `material` {player: value}, `orders` {player: Counter of order labels}, `upgrades` {player: {research
    code: level}} so far (the video's panel), `policy`: value / reward / entropy, each {player: float} (the players a
    policy controls)."""
    res = {str(p): [s.gold, s.lumber, s.food_used, s.food_cap] for p, s in obs.players.items() if p in (0, 1)}
    row = {"t": t, "game_time": round(obs.game_time, 2), "material": {str(p): round(v) for p, v in material.items()},
           "res": res, "orders": {str(p): dict(c) for p, c in orders.items()}, "heroes": heroes(obs)}
    if upgrades is not None:
        row["upgrades"] = {str(p): dict(v) for p, v in upgrades.items()}
    if making is not None:  # (Production.making_now: what each side has under way, the video's panel)
        row["making"] = making
    for k, v in policy.items():
        row[k] = {str(p): round(float(x), 4) for p, x in v.items()}
    return row


WORKER_IDS = {int.from_bytes(c.encode(), "big") for c in ("hpea", "opeo", "uaco", "ewsp")}  # (type ids)
_VALUES: dict[int, tuple] = {}  # id(values) -> (values, its size, the type ids seen (sorted), their values, and
# w3obs_material's description of them: an int64 array and its address)
_NATIVE = None  # (_native()'s, made on first use)
_UA: tuple = (None, 0)  # (the last unit table given to the C helpers and its address: a step's material, Production and
# unit_rows share it. One tuple, replaced whole: an actor's game threads share it)


def _native():
    """The C helpers for native observations (warcraftsim.native's library: material, Production's scan, play's
    unit_rows) as a namespace, or False without them (no compiler: the numpy code). Imported on first use: the
    players import this module without them."""
    global _NATIVE
    if _NATIVE is None:
        import ctypes
        import subprocess
        from types import SimpleNamespace

        import numpy as np
        try:
            from .. import native
            L = native.lib()
        except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError):
            _NATIVE = False
            return _NATIVE
        workers = np.array(sorted(WORKER_IDS), np.int64)
        hired = np.array(sorted(HIRED), np.int64)
        _NATIVE = SimpleNamespace(lib=L, addr=native.addr, ucols=native.UCOLS, i32=np.dtype(np.int32), np=np,
                                  workers=workers, workers_at=native.addr(workers), hired=hired,
                                  hired_at=native.addr(hired), doubles=ctypes.c_double * 2, int32s=ctypes.c_int32,
                                  addressof=ctypes.addressof, from_buffer=ctypes.c_char.from_buffer)
    return _NATIVE


def _table_at(ua) -> int:
    """A unit table's address for the C helpers, or 0: not native.py's kind (int32, its columns, C order, writable),
    empty, or no library."""
    global _UA
    got = _UA
    if got[0] is ua:
        return got[1]
    nat = _NATIVE if _NATIVE is not None else _native()
    at = 0
    if nat and ua.dtype is nat.i32 and ua.ndim == 2 and ua.shape[1] == nat.ucols:
        try:  # (a ctypes char over its buffer: C order and writable, else an error)
            at = nat.addressof(nat.from_buffer(ua))
        except (TypeError, ValueError, BufferError):
            at = 0
    _UA = (ua, at)
    return at


def fill_rows(ua, t: int, out, cols: int) -> bool:
    """play.unit_rows' rows of a native unit table in C (w3obs_unit_rows): `out` [len(ua), cols] int64 (contiguous)
    gets the step t, then the table's first cols - 1 columns; False when the C helpers cannot (the numpy code then)."""
    at = _table_at(ua) if type(t) is int and len(ua) else 0
    if not at or cols > _NATIVE.ucols + 1:
        return False
    _NATIVE.lib.w3obs_unit_rows(at, len(ua), t, _NATIVE.addr(out), cols)
    return True


def _type_values(values: dict, types):
    """Each unit's value by its type id (values[str(id)], 0 for none), as float64: a sorted table of the types seen
    so far, made again when one is new (np.unique with its inverse, each step, had been ~85 us of an actor's step).
    The table is replaced whole: an actor's game threads share it (keys and values set apart, a thread had read new
    keys with old values: wrong values or an IndexError; audit 7)."""
    import numpy as np
    tab = _VALUES.get(id(values))
    if tab is None or tab[0] is not values or tab[1] != len(values):
        tab = (values, len(values), np.zeros(0, np.int64), np.zeros(0, np.float64))
    keys, vals = tab[2], tab[3]
    j = np.searchsorted(keys, types)
    if not len(keys) or not (keys[np.minimum(j, len(keys) - 1)] == types).all():
        keys = np.union1d(keys, types).astype(np.int64)
        vals = np.array([values.get(str(t), 0) for t in keys.tolist()], float)
        nat = _NATIVE if _NATIVE is not None else _native()
        desc = (np.array([nat.addr(keys), nat.addr(vals), len(keys), nat.workers_at, len(nat.workers), 0], np.int64)
                if nat and len(keys) else None)
        _VALUES[id(values)] = (values, len(values), keys, vals, desc, {})
        j = np.searchsorted(keys, types)
    return vals[j]


def _material_desc(tab: tuple, settings: tuple) -> tuple:
    """w3obs_material's description of a values' table (tab[4]) with the settings (hero level, worker cap): (its
    array, the settings' array, its address)."""
    nat = _NATIVE
    setting = nat.np.array(settings, nat.np.float64)
    desc = tab[4].copy()
    desc[5] = nat.addr(setting)
    return desc, setting, nat.addr(desc)


def _material_c(ua, values: dict, hero_level, worker_cap):
    """material() of a native unit table in C (w3obs_material: the same numbers; numpy's ~10 calls had been ~190k
    instructions a step), or None: no library, another table, a type new to the values' table (the numpy code adds
    it), a hero level not a float (an int's products are int32 in numpy)."""
    if hero_level and type(hero_level) is not float:
        return None
    at = _table_at(ua)
    tab = _VALUES.get(id(values))
    if not at or tab is None or tab[0] is not values or tab[1] != len(values) or tab[4] is None:
        return None
    settings = (hero_level or 0.0, worker_cap or 0.0)  # (kept with the table: a ctypes array made with them each
    d = tab[5].get(settings)                           # step had cost ~3k instructions)
    if d is None:
        d = tab[5].setdefault(settings, _material_desc(tab, settings))
    out = _NATIVE.doubles()
    if _NATIVE.lib.w3obs_material(at, len(ua), d[2], out):
        return None
    return {0: out[0], 1: out[1]}


def material(obs, values: dict, hero_level: float = 0.0, worker_cap: int = 0, mana_value: float = 0.0) -> dict[int, float]:
    """material_units() and, with `mana_value` (--mana-value), each living unit's mana at that much a point: a spell then
    spends material at its cast and earns it back only by what it destroys, so a wasted cast is no longer free (the
    shaping is a potential's difference: what is best stays the same, the feedback comes at the cast; 2026-11-11, the
    heroes spammed their spells once taught them)."""
    out = material_units(obs, values, hero_level, worker_cap)
    if not mana_value:
        return out
    ua = getattr(obs, "unit_array", None)
    if ua is not None:  # (native observations: column 8 the mana, 9 the max mana, 11 the flags, 2 the owner)
        if len(ua):
            live = ((ua[:, 11] & DEAD_FLAG) == 0) & ((ua[:, 2] == 0) | (ua[:, 2] == 1)) & (ua[:, 9] > 0)
            a = ua[live]
            for pl in (0, 1):
                out[pl] += mana_value * float(a[a[:, 2] == pl, 8].sum())
        return out
    for u in obs.units:
        if u.owner in (0, 1) and not int(u.flags) & DEAD_FLAG and getattr(u, "max_mana", 0) > 0:
            out[u.owner] += mana_value * float(u.mana)
    return out


def material_units(obs, values: dict, hero_level: float = 0.0, worker_cap: int = 0) -> dict[int, float]:
    """What each player's living units and buildings cost, times their hit points left: {0: .., 1: ..}.
    `hero_level`: a hero also counts this much for each level above the first (its cost alone does not
    grow as it levels; a dead hero counts nothing until it is revived). `worker_cap`: a player's workers
    count only as much as that many of them (their value times cap / their number when more): in long
    losses the learner made ~33 workers to the AI's ~19, and every one raised the shaping's potential."""
    out = {0: 0.0, 1: 0.0}
    ua = getattr(obs, "unit_array", None)
    if ua is not None and len(ua):  # native observations: in C, else vectorized
        fast = _material_c(ua, values, hero_level, worker_cap)
        if fast is not None:
            return fast
        import numpy as np
        live = ((ua[:, 11] & DEAD_FLAG) == 0) & ((ua[:, 2] == 0) | (ua[:, 2] == 1))
        a = ua[live]
        v = _type_values(values, a[:, 1])
        if hero_level:  # (column 14: the hero's level, 0 for other units)
            v = v + hero_level * np.maximum(a[:, 14] - 1, 0)
        hp = np.where(a[:, 7] > 0, a[:, 6] / np.maximum(a[:, 7], 1), 1.0)
        if worker_cap:
            work = np.isin(a[:, 1], list(WORKER_IDS))
            for p in (0, 1):
                n = int((work & (a[:, 2] == p)).sum())
                if n > worker_cap:
                    v = np.where(work & (a[:, 2] == p), v * worker_cap / n, v)
        vh = v * hp
        for p in (0, 1):
            out[p] = float(vh[a[:, 2] == p].sum())
        return out
    live = [u for u in obs.units if u.owner in (0, 1) and not int(u.flags) & DEAD_FLAG]
    n = {p: sum(u.type_id in WORKER_IDS for u in live if u.owner == p) for p in (0, 1)}
    for u in live:
        v = values.get(str(u.type_id), 0) + hero_level * max(int(getattr(u, "hero_level", 0) or 0) - 1, 0)
        if worker_cap and u.type_id in WORKER_IDS and n[u.owner] > worker_cap:
            v *= worker_cap / n[u.owner]
        out[u.owner] += v * (u.hp / u.max_hp if u.max_hp > 0 else 1.0)
    return out


# units a player's unit turns into for nothing, which the tables price at 0: the source's value (an acolyte sacrificed
# at the sacrificial pit becomes a shade; at 0 the shaping's material had read each shade as 75 lost, and an enemy's
# as nothing to kill: 1,407 shades in fgself-200's first 3,780 undead games)
MADE_FROM = {"ushd": "uaco"}


STRUCTURE_FLAG, CONSTRUCTING_FLAG = 2, 8  # (protocol.UnitFlags.STRUCTURE, CONSTRUCTING; checked in the tests)


def shaped_extras(obs, values: dict, mat: dict, hero_xp: float = 0.0, building_hp: float = 1.0,
                  unit_hp: float = 1.0) -> dict:
    """The shaping's material `mat` with terms that change what pays at once (the user, 2026-11-21: a death knight
    harassing buildings instead of creeping, and units left alive at low hit points; the learner killed ~1 creep a game
    where the insane AI killed 3-8):
    `hero_xp` (--hero-xp-value V): each living hero's experience counts V a point, so creeping pays as it happens (a
    creep is neither side's material, and a level counted nothing);
    `building_hp` (--building-hp-value W, 1 as before): a finished building's missing hit points count only W of their
    share of its cost, so at 0 a building is worth its cost while it stands and chipping it pays nothing until it falls
    (damage had paid cost x the hit points taken, at once);
    `unit_hp` (--unit-hp-value W, 1 as before): the same for units and heroes: at 0 a unit is worth its cost until it
    dies, so the kill pays, not the damage (a unit at a tenth of its hit points had only a tenth of its cost left to win).
    All are part of the potential: what is best stays the same, the feedback moves."""
    if not hero_xp and building_hp == 1.0 and unit_hp == 1.0:
        return mat
    out = dict(mat)
    ua = getattr(obs, "unit_array", None)
    if ua is not None:
        if not len(ua):
            return out
        import numpy as np
        live = ((ua[:, 11] & DEAD_FLAG) == 0) & ((ua[:, 2] == 0) | (ua[:, 2] == 1))
        if hero_xp:
            h = ua[live & ((ua[:, 11] & HERO_FLAG) > 0)]
            for p in (0, 1):
                out[p] += hero_xp * float(h[h[:, 2] == p, 15].sum())  # (column 15: the hero's experience)
        if building_hp != 1.0 or unit_hp != 1.0:
            b = ua[live & (ua[:, 6] < ua[:, 7])]  # (the damaged ones)
            if len(b):
                struct = (b[:, 11] & STRUCTURE_FLAG) > 0
                w = np.where(struct, np.where((b[:, 11] & CONSTRUCTING_FLAG) > 0, 0.0, 1.0 - building_hp), 1.0 - unit_hp)
                gone = w * _type_values(values, b[:, 1]) * (1.0 - b[:, 6] / np.maximum(b[:, 7], 1))
                for p in (0, 1):
                    out[p] += float(gone[b[:, 2] == p].sum())
        return out
    for u in obs.units:
        f = int(u.flags)
        if u.owner not in (0, 1) or f & DEAD_FLAG:
            continue
        if hero_xp and f & HERO_FLAG:
            out[u.owner] += hero_xp * float(getattr(u, "hero_xp", 0) or 0)
        if 0 < u.max_hp and u.hp < u.max_hp:
            w = (0.0 if f & CONSTRUCTING_FLAG else 1.0 - building_hp) if f & STRUCTURE_FLAG else 1.0 - unit_hp
            if w:
                out[u.owner] += w * values.get(str(u.type_id), 0) * (1.0 - u.hp / u.max_hp)
    return out


_WORKER_VALUED: dict[tuple, dict] = {}  # ((id of a values' table, w) -> the table with workers at w times: one object
# a table and weight, so the native material code's table (_VALUES, by id) is made once, not each game)


def worker_valued(values: dict, w: float) -> dict:
    """--worker-value W: the shaping's values' table with each worker type's value W times (both sides': killing the
    enemy's workers pays more, losing its own costs more; audit 20: long games were won where the AI's economy broke,
    27 workers trained to rebuild against 14 in long losses); W 1: the table itself."""
    if not w or float(w) == 1.0:
        return values
    key = (id(values), float(w))
    got = _WORKER_VALUED.get(key)
    if got is None or got[0] is not values:
        got = _WORKER_VALUED[key] = (values, {k: (v * float(w) if int(k) in WORKER_IDS else v) for k, v in values.items()})
    return got[1]


def unit_values() -> dict[str, int]:
    """What each unit type costs (gold + lumber, the game's own tables; MADE_FROM's at their source's): {type id: value}."""
    from ..data.mpq import GameArchives
    from ..data.objects import parse_slk
    with GameArchives() as g:
        rows = parse_slk(g.read("Units\\UnitBalance.slk").decode("latin-1"))
    out, by_code = {}, {}
    for r in rows:
        oid = r.get("unitBalanceID", "")
        if len(oid) != 4:
            continue
        try:
            v = int(float(r.get("goldcost") or 0)) + int(float(r.get("lumbercost") or 0))
        except ValueError:
            continue
        if v > 0:
            out[str(int.from_bytes(oid.encode("latin-1"), "big"))] = by_code[oid] = v
    for made, src in MADE_FROM.items():
        if src in by_code and str(int.from_bytes(made.encode("latin-1"), "big")) not in out:
            out[str(int.from_bytes(made.encode("latin-1"), "big"))] = by_code[src]
    return out


@functools.lru_cache(maxsize=1)
def research_values() -> dict[str, tuple[int, int]]:
    """Each research's cost (gold + lumber, the game's own tables, unscaled as unit_values): {code: (its first level's,
    the step each further level adds)}; level n costs first + (n - 1) * step (iron forged swords 150, 350, 550)."""
    from ..data.mpq import GameArchives
    from ..data.objects import parse_slk
    with GameArchives() as g:
        rows = parse_slk(g.read("Units\\UpgradeData.slk").decode("latin-1"))

    def num(r: dict, k: str) -> int:
        try:
            return int(float(r.get(k) or 0))
        except ValueError:
            return 0
    return {r["upgradeid"]: (num(r, "goldbase") + num(r, "lumberbase"), num(r, "goldmod") + num(r, "lumbermod"))
            for r in rows if len(r.get("upgradeid") or "") == 4}


def research_material(research: dict, table: dict) -> float:
    """What a player's finished research cost ({code: level}, trace.Production's): each level up to the one it has."""
    out = 0.0
    for code, level in research.items():
        first, step = table.get(code, (0, 0))
        n = max(int(level), 0)
        out += n * first + step * n * (n - 1) / 2
    return out


def material_steps(units, steps: int, values: dict) -> "np.ndarray":
    """A demonstration's material (as material()) at each step: [steps, 2]. `units`: its unit rows
    (fullgame.features.load_game: step, id, type, owner, x, y, facing, hp, max hp, ..., flags)."""
    import numpy as np
    live = ((units[:, 12] & DEAD_FLAG) == 0) & ((units[:, 3] == 0) | (units[:, 3] == 1))
    a = units[live]
    types, inv = np.unique(a[:, 2], return_inverse=True)
    v = np.array([values.get(str(t), 0) for t in types.tolist()], float)[inv]
    hp = np.where(a[:, 8] > 0, a[:, 7] / np.maximum(a[:, 8], 1), 1.0)
    return np.bincount(a[:, 0] * 2 + a[:, 3], weights=v * hp, minlength=2 * steps)[:2 * steps].reshape(steps, 2)


WORKERS = {"hpea", "opeo", "uaco", "ewsp"}
HALLS = {"htow", "ogre", "unpl", "etol"}  # (a race's first-tier hall: one more is an expansion if at another mine)
MINES = {"ngol", "ugol", "egol"}  # (a gold mine, haunted or entangled)
EXPANSION_FROM_START = 1500.0  # a hall this far from its player's start, and
EXPANSION_AT_MINE = 1000.0  # this near a gold mine: an expansion (a second hall at home is none)


HIRED = {int.from_bytes(c.encode(), "big") for c in
         ("Nalc", "Ntin", "Nfir", "Nngs", "Nbrn", "Npbm", "Nplh", "Nbst", "nftb", "nfsp", "nogm", "ngrk")}


class _Scan:
    """Production's look at a native unit table in C (w3obs_prod_scan): the hired units' rows, and the (id, owner) pairs
    new or changed since its last look with the owners (it mirrors what it handed Python: Production.owners took each
    pair; the whole table's ids and owners as lists, zipped into the dict, had been ~100k instructions a step). A copy
    starts empty (it then hands every pair again: the same dict)."""

    def __init__(self, nat):
        self.nat, self.cap = nat, 0
        self.p = nat.lib.w3obs_owners_new(nat.hired_at, len(nat.hired))
        if not self.p:
            raise MemoryError("w3obs_owners_new")

    def __del__(self):
        p, self.p = getattr(self, "p", None), None
        if p:
            self.nat.lib.w3obs_owners_free(p)

    def __reduce__(self):
        return _new_scan, ()

    def clear(self) -> None:
        self.nat.lib.w3obs_owners_clear(self.p)

    def scan(self, ua, at: int, owners: bool) -> tuple[list, list]:
        """(the hired units' ids, types and owners, flat; the pairs' ids and owners, flat). `at`: ua's address."""
        n = len(ua)
        if 2 + 5 * n > self.cap:  # (this game's own buffer: a game's thread steps its Production)
            nat = self.nat
            self.cap = max(2 + 5 * n, 2 * self.cap, 1024)
            self.buf = (nat.int32s * self.cap)()
            nat.lib.w3obs_owners_out(self.p, nat.addressof(self.buf))
            self.ints = memoryview(self.buf).cast("B").cast("i")
        if self.nat.lib.w3obs_prod_scan(self.p, at, n, owners):
            raise MemoryError("w3obs_prod_scan")
        ints = self.ints
        h, q = 3 * ints[0], 2 * ints[1]
        if not h and not q:
            return [], []
        v = ints[2:2 + h + q].tolist()
        return v[:h], v[h:]


def _new_scan() -> _Scan:
    return _Scan(_native())


ORDER_N = 16  # (Production's "order": the first completions kept in order)


class Production:
    """What each player makes, loses and holds over a game, from the observations' events: units
    trained and buildings finished by type, research, kills and losses, food at one minute,
    resources on hand. The episode rows' "prod" / "opp_prod" (the dashboard's Production tab)."""

    def __init__(self):
        from collections import Counter
        self.trained = {0: Counter(), 1: Counter()}
        self.built = {0: Counter(), 1: Counter()}
        self.research: dict[int, dict[str, int]] = {0: {}, 1: {}}
        self.kills, self.lost = {0: 0, 1: 0}, {0: 0, 1: 0}
        self.held, self.food_1min, self.max_food = {0: 0.0, 1: 0.0}, {}, {0: 0, 1: 0}
        self.steps = 0
        # gathered so far at the game's start: a scripted reset (games without the built-in AI) keeps
        # the game's counters, so without this they added up over a launch's games (185k gold)
        self.base: dict[int, tuple[int, int]] = {}
        self.hired: set[int] = set()  # (tavern heroes and mercenaries seen: hired, no training event)
        self.mines: list[tuple[float, float]] | None = None  # the gold mines (their first step's)
        self.expansions: dict[int, list[float]] = {0: [], 1: []}  # each expansion's game second
        self.halls_home = {0: 0, 1: 0}  # more halls that are no expansion (at home, or at no mine)
        self.creeps = {0: 0, 1: 0}  # neutral units killed (creeping)
        # (the episode row's "first" and "order": each unit type, building and research's first completion, in game
        # seconds, and the first ORDER_N completions in order: the early decisions with their timing, so the rows can
        # be mined for choices that decide games as the first hero did; scripts/levers, rating-levers 2026-12-01)
        self.first: dict[int, dict[str, int]] = {0: {}, 1: {}}
        self.order: dict[int, list[list]] = {0: [], 1: []}
        self._t = 0.0  # (the step's game second)
        # what is under way now (the videos' "making now", making_now): a building -> [(kind, type or tech)] from the
        # events' starts to their ends (train 5-7, research 8-10, a tier 11-13), a frame -> its type (2-4)
        self.now: dict[int, list[tuple[str, int]]] = {}
        self.frames: dict[int, int] = {}
        # each unit's owner as last seen (kept after it is gone: a dead unit is mostly removed from the step that
        # reports its death, and the step's own table had missed ~half of the deaths, kills and creeps; audit 8)
        self.owners: dict[int, int] = {}
        from .features import codes
        self._hired_codes = codes(HIRED)  # (features.isin's)
        self._scan: _Scan | None = None  # (a native table's look in C: made on the first)

    def _hires(self, obs, rows=None) -> None:
        """A tavern hero or a mercenary of a player's seen for the first time: trained (bought, protocol.Buy).
        `rows`: their (id, type, owner), when the caller has them (_Scan's)."""
        rawcode = (_FX or _features()).rawcode
        if rows is None:
            isin = _FX.isin
            ua = getattr(obs, "unit_array", None)  # (their rows by a mask: each row in Python had been ~2% of a step)
            rows = ([(int(i), int(t), int(o)) for i, t, o in ua[isin(ua[:, 1], self._hired_codes), :3].tolist()]
                    if ua is not None else [(u.id, u.type_id, u.owner) for u in obs.units if u.type_id in HIRED])
        for i, t, o in rows:
            if i not in self.hired and o in (0, 1):
                self.hired.add(i)
                if self.steps > 1:  # (not one the map had at its start)
                    self.trained[o][rawcode(t)] += 1
                    self._first(o, rawcode(t), self._t)

    def _scanned(self, ua, owners: bool):
        """_Scan.scan of a native unit table, or None (no library, another table: the numpy code)."""
        at = _table_at(ua)
        if not at:
            return None
        if self._scan is None:
            self._scan = _Scan(_NATIVE)
        return self._scan.scan(ua, at, owners)

    def _first(self, p: int, code: str, t: float) -> None:
        """The first completion of `code` by player p (a unit trained or hired, a building finished or upgraded, a
        research level done): its game second, and among the first ORDER_N in order."""
        f = self.first[p]
        if code not in f:
            f[code] = round(t)
            if len(self.order[p]) < ORDER_N:
                self.order[p].append([code, round(t)])

    def step(self, obs) -> None:
        rawcode = (_FX or _features()).rawcode
        self.steps += 1
        self._t = float(getattr(obs, "game_time", 0.0) or 0.0)
        for p in (0, 1):
            s = obs.players.get(p)
            if s is None:
                continue
            self.base.setdefault(p, (s.gold_gathered, s.lumber_gathered))
            self.held[p] += s.gold + s.lumber
            self.max_food[p] = max(self.max_food[p], s.food_used)
            if obs.game_time >= 60 and p not in self.food_1min:
                self.food_1min[p] = s.food_used
        # (the owners every 4 steps and on any step with events: a summon's is event 17; audit 10)
        owners = bool(obs.events) or self.steps % 4 == 1
        ua = getattr(obs, "unit_array", None)
        scan = self._scanned(ua, owners) if ua is not None else None  # (in C: the hires' rows, the owners changed)
        if scan is None:
            self._hires(obs)
        else:
            it = iter(scan[0])
            self._hires(obs, zip(it, it, it))
        if self.mines is None:
            self.mines = [(u.x, u.y) for u in obs.units if rawcode(u.type_id) in MINES]
        events = [e for e in obs.events if int(e.kind) in (1, 3, 6, 9, 12)]
        if not owners:
            return
        owner = self.owners
        if scan is not None:  # (only the pairs new or changed: the same dict)
            it = iter(scan[1])
            owner.update(zip(it, it))
        else:
            owner.update(zip(ua[:, 0].tolist(), ua[:, 2].tolist()) if ua is not None and len(ua)
                         else ((u.id, u.owner) for u in obs.units))
            if self._scan is not None:  # (its mirror is no longer the dict's: it hands every pair again)
                self._scan.clear()
        self._under_way(obs.events)
        for e in events:
            k = int(e.kind)
            if k == 6:  # a unit trained: a=building, b=the unit, c=its type
                p = owner.get(e.a)
                if p in (0, 1):
                    self.trained[p][rawcode(e.c)] += 1
                    self._first(p, rawcode(e.c), self._t)
            elif k in (3, 12):  # a building finished (b=type), or upgraded (b=the new type)
                p = owner.get(e.a)
                if p in (0, 1):
                    self.built[p][rawcode(e.b)] += 1
                    self._first(p, rawcode(e.b), self._t)
                    if k == 3 and (rawcode(e.b) in HALLS or rawcode(e.b) == "ugol"):  # (undead's: a haunted mine)
                        self._hall(p, e.a, obs)
            elif k == 9:  # research done: b=tech, c=level
                p = owner.get(e.a)
                if p in (0, 1):
                    code = rawcode(e.b)
                    self.research[p][code] = max(self.research[p].get(code, 0), e.c)
                    self._first(p, code, self._t)
            elif k == 1:  # a death: a=the unit, b=its killer
                dead, killer = owner.get(e.a), owner.get(e.b)
                if dead in (0, 1):
                    self.lost[dead] += 1
                    if killer in (0, 1) and killer != dead:
                        self.kills[killer] += 1
                elif dead is not None and killer in (0, 1):  # (a neutral unit: a creep)
                    self.creeps[killer] += 1

    _STARTS = {5: "train", 8: "research", 11: "upgrade"}
    _ENDS = {6: "train", 7: "train", 9: "research", 10: "research", 12: "upgrade", 13: "upgrade"}
    # (an upgrade's start names the type it upgrades from, w3sim.j W3S_OnUpgradeStart's GetUnitTypeId: each of
    # fgself-276's 8 traces had shown a tier or a tower by its old type, "to Necropolis" for the 280 steps a necropolis
    # took to become halls of the dead. A hall's next tier is known; a ziggurat's or a scout tower's is one of two or
    # three and no event or row tells which before it is done (no tier, tower or trained unit's type is among the 155
    # current orders of fgself-276's vocabulary: a building at work shows none), so those show as "upgrading" their old
    # type)
    _NEXT_TIER = {int.from_bytes(a.encode(), "big"): int.from_bytes(b.encode(), "big") for a, b in (
        ("htow", "hkee"), ("hkee", "hcas"), ("ogre", "ostr"), ("ostr", "ofrt"), ("unpl", "unp1"), ("unp1", "unp2"),
        ("etol", "etoa"), ("etoa", "etoe"))}

    def _under_way(self, events) -> None:
        """The step's production and construction events -> self.now and self.frames (making_now)."""
        for e in events:
            k = int(e.kind)
            if k in self._STARTS:
                what, code = self._STARTS[k], int(e.b)
                if k == 11:  # (a hall: its next tier; another upgrade: the type it upgrades from, "upgrading")
                    new = self._NEXT_TIER.get(code)
                    what, code = ("upgrade", new) if new is not None else ("upgrading", code)
                self.now.setdefault(e.a, []).append((what, code))
            elif k in self._ENDS:
                got = self.now.get(e.a)
                if got:
                    what = self._ENDS[k]
                    kinds = ("upgrade", "upgrading") if what == "upgrade" else (what,)
                    code = int(e.c) if k == 6 else int(e.b)  # (a unit trained: c its type; the others: b)
                    i = next((j for j, (w, c) in enumerate(got) if w in kinds and (c == code or k in (12, 13))),
                             next((j for j, (w, _) in enumerate(got) if w in kinds), None))
                    if i is not None:
                        del got[i]
                    if not got:
                        del self.now[e.a]
            elif k == 2:  # a frame placed: a=structure, b=type
                self.frames[e.a] = int(e.b)
            elif k in (3, 4):
                self.frames.pop(e.a, None)
            elif k == 1:  # (a building or frame destroyed: what it made with it)
                self.now.pop(e.a, None)
                self.frames.pop(e.a, None)

    def making_now(self) -> dict[str, dict]:
        """What each player has under way (the videos' panel): {"train": {type: n}, "research": [techs], "upgrade":
        [the tiers' new types], "upgrading": [the old types of upgrades whose new one is not known: towers], "build":
        {frame type: n}}, rawcodes; players without any left out."""
        rawcode = (_FX or _features()).rawcode
        out: dict[str, dict] = {}
        for b, items in self.now.items():
            p = self.owners.get(b)
            if p not in (0, 1):
                continue
            m = out.setdefault(str(p), {})
            for what, code in items:
                if what == "train":
                    t = m.setdefault("train", {})
                    t[rawcode(code)] = t.get(rawcode(code), 0) + 1
                else:
                    m.setdefault(what, []).append(rawcode(code))
        for f, code in self.frames.items():
            p = self.owners.get(f)
            if p in (0, 1):
                b = out.setdefault(str(p), {}).setdefault("build", {})
                b[rawcode(code)] = b.get(rawcode(code), 0) + 1
        return out

    def _hall(self, p: int, unit: int, obs) -> None:
        """A hall of player p finished: an expansion when far from its start and at a gold mine."""
        u = next((x for x in obs.units if x.id == unit), None)
        s = obs.players.get(p)
        if u is None or s is None:
            return
        home = ((u.x - s.start_x) ** 2 + (u.y - s.start_y) ** 2) ** 0.5
        mine = min((((u.x - x) ** 2 + (u.y - y) ** 2) ** 0.5 for x, y in self.mines or ()), default=1e9)
        if home > EXPANSION_FROM_START and mine < EXPANSION_AT_MINE:
            self.expansions[p].append(round(obs.game_time))
        else:
            self.halls_home[p] += 1

    def row(self, p: int, obs) -> dict:
        s = obs.players.get(p)
        t = self.trained[p]
        return {"trained": dict(t), "built": dict(self.built[p]), "research": self.research[p],
                "workers": sum(v for k, v in t.items() if k in WORKERS),
                "heroes": sum(v for k, v in t.items() if k[:1].isupper()),
                "army": sum(v for k, v in t.items() if k not in WORKERS and not k[:1].isupper()),
                "kills": self.kills[p], "lost": self.lost[p], "food_1min": self.food_1min.get(p),
                "max_food": self.max_food[p], "held": round(self.held[p] / max(self.steps, 1)),
                "gold": s.gold_gathered - self.base.get(p, (0, 0))[0] if s else 0,
                "lumber": s.lumber_gathered - self.base.get(p, (0, 0))[1] if s else 0,
                "expansions": len(self.expansions[p]), **({"expansion_t": self.expansions[p][0]} if self.expansions[p] else {}),
                "halls_home": self.halls_home[p], "creeps": self.creeps[p],
                "first": dict(self.first[p]), "order": [list(x) for x in self.order[p]]}
