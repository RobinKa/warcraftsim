"""A policy spec (2026-12-01; docs/proposals/rating-levers-2026-12-01.md, "Deeper breakdowns"): a policy made of rules
around one or more checkpoints, played wherever a burst takes a checkpoint path (scripts/burst_prep.py's current and
evals, the evaluation worker, scripts/ops.py burst; the ratings' player "spec avg <the file's stem>", as a model soup's).
A JSON file, by convention under runs/fullgame/specs/ (its head-to-head games' tag is "vs fullgame/<file>", as a soup's):

    {"base": "runs/fgself-269/averaged/ema-0000000026967686.pt",
     "hero_picks": "best-2026-12-01",
     "bias": {"tier": 0.5}}

* "base": the checkpoint every side of the spec plays; or "router": {"human": path, "orc": path, "undead": path,
  "nightelf": path}, the side's network chosen by its own race at the game's start. One of the two. Paths relative to
  the repository, as the evaluation checkpoints'. The networks may differ in architecture (5 and 10 layers): each is a
  network of its own in the inference (selfplay.Nets, Inference), as a burst's evaluation checkpoints are.
* "hero_picks" (the hero rule): per own race a hero code, or {opponent race: hero code}; or a preset's name (PRESETS) for
  the whole table. On its side, until that side's first hero is trained or hired (features.View.has_hero: a hero row,
  dead ones too, a hero in training, a tavern hire on its way), every other hero class is masked (altar trains and tavern
  hires alike, features.hero_classes), so the only first hero it can make is the table's. Afterwards every hero as
  before. In features.View.step (View.hero_pick, the side's own view): the other side of a game never sees it. A race or
  matchup the table leaves out: no rule.
* "bias": {explore.GROUPS' group: logit}, fixed for the game on its side's order logits, through --explore-bias's path
  (explore.encode in the rows' avail numbers, decoded by an Inference(explore=True): the evaluation worker makes one when
  a spec has a bias; the altar heroes' trains unbiased before the side's first hero, a dead hero's revival unbiased,
  explore.step_bias). Never the other side's.
* "classes" (2026-12-03; plateau-note-2026-12-03.md, "First mining results"): {rawcode: logit}, or per own race {race:
  {rawcode: logit}} (a race left out: none), a fixed bias on single order classes, e.g. {"human": {"Rhde": 2.0}} (the
  footman's Defend research at the barracks). A code's classes are its orders given as an immediate order (a unit's
  train, a research, a hall's next tier) or at a point (a worker's build): explore.code_classes, as explore.TABLE's codes
  resolve; never its unit-target forms (a tavern hire, an item's buy). Added to "bias"'s group vector, the same path
  (bias_pair, explore.encode / decode, Inference(explore=True)), on the side all game from its first step (the altar
  heroes' trains too: unlike the hero group's bias, a class named here is meant; a dead hero's revival unbiased, as
  explore.step_bias leaves it). A code with no such class in the run's vocabulary: a problem (problems).
* "build_first" (the build rule, 2026-12-03): per own race a building's code, e.g. {"human": "halt"} (no barracks before
  the altar). On its side, until a building of that type of the side's own is started (its row among the side's: a frame
  placed, building, done, or since destroyed; a worker on its way to build it is no start), the build orders (the point
  classes, explore.code_classes) of the race's other PRODUCTION buildings are masked; from the first step it is started
  on, for the rest of the game, none (View.build_first, lifted once at View.build_first_at). PRODUCTION: what trains
  units or heroes in the game's data (techtree "Trains"; not the halls, the farms, the towers, the research buildings,
  the shops): human hbar halt hars harm hgra, orc obar oalt osld obea otto, undead usep uaod utod uslh ubon, night elf
  eaom eate eaoe eaow edos. So {"human": "halt"} masks the build classes of hbar, hars, harm and hgra (the halls, farms,
  towers, lumber mill, blacksmith and arcane vault stay as they are). In features.View.step, the side's own view, as the
  hero rule; never the other side's. A code that is no building of that race (by its first letter) fails to load; one
  with no build class in the vocabulary is a problem.
* "late_expand" (the late second mine, 2026-12-06; docs/proposals/fable-review-2026-12-05.md, R1): {"below": share}, the
  rule on every race's side, or per own race {race: {"below": share}} (a race left out: no rule), e.g. {"below": 0.3}.
  On its side, a rule of the harness's (lateexpand.py; no labels, nothing saved up ahead of time): once the side's main
  gold mine holds under `share` of a full one (0 < share < 1), its base is not under attack, its bank covers the hall
  (undead: the haunted mine, with an acolyte for it) and no hall stands or is going up at its natural, the harness takes
  the natural. With its camp standing only when its heroes and the army near them are clearly stronger than the camp
  (lateexpand.CAMP_MARGIN) and out of a fight: that group, held from the policy, clears the camp while the hall's cost is
  kept from the policy's paid orders (two tries a game, CAMP_WINDOW each); then the --macros expand order as the agent
  carries it out (the race's hall at people's spot, macros.EXPAND_SPOTS; undead's acolyte haunts the mine; night elf's
  tree entangles it); once the hall is done, the dry main's gold workers to the new mine. In the side's own view and
  agent (play.BCAgent: View.late_expand, its step's orders after the policy's); never the other side's. The episode
  row's "late_expand" by side (lateexpand.LateExpand.report): asked (game s), the camp's tries and how they ended, the
  army's held seconds, the camp cleared by the army, the rule's hall started and done, the workers moved, the gold
  gathered from the second mine. A race whose hall has no order class in the vocabulary (its cost): a problem.
* "hold_spending" (the hold probe, 2026-12-07; docs/proposals/fable-ideas-2026-12-07.md, I1 step 0): seconds, the same
  for every race, or per own race {race: seconds} (a race left out: none), e.g. 45. On its side, before that game time,
  every order with a gold or lumber cost (a train, a build, a research, a buy; the side's free first hero aside) is
  masked; harvests, moves and the rest go through (View.hold_until, features.View.step, the side's own view; never the
  other side's). A probe of what a later start costs, not a rule to keep.
* "note": free text (ignored).

selfplay --hero-picks PRESET_OR_JSON: the hero rule alone on every agent side of the training games (the learner's
current network, its past snapshots and exploiters; never the built-in AI). selfplay --late-expand SHARE_OR_JSON: the late
second mine the same way (off by default; side_late). Nothing here is used without a spec or a flag: the games play as
before.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from .. import paths

RACES = ("human", "orc", "undead", "nightelf")  # (features.RACES)
# the first heroes that won most per matchup (the residuals by first hero, rating-levers-2026-12-01.md: orc's Far Seer,
# human's Archmage, night elf's Demon Hunter against human and orc and Priestess of the Moon against night elf and
# undead, undead's Dreadlord against human and undead and Death Knight against orc and night elf)
PRESETS = {"best-2026-12-01": {
    "orc": "Ofar", "human": "Hamg",
    "nightelf": {"human": "Edem", "orc": "Edem", "nightelf": "Emoo", "undead": "Emoo"},
    "undead": {"human": "Udre", "orc": "Udea", "nightelf": "Udea", "undead": "Udre"}}}
# (burst-levers, 2,341 games: the rule lifted human +38, night elf +102, orc +72 by own race but cost undead -80, whose
# table came from the weakest residuals; best-2026-12-02 leaves undead free)
PRESETS["best-2026-12-02"] = {k: v for k, v in PRESETS["best-2026-12-01"].items() if k != "undead"}
ALTAR_RACE = {"H": "human", "O": "orc", "U": "undead", "E": "nightelf"}  # (an altar hero's code's first letter)
RACE_LETTER = {"human": "h", "orc": "o", "undead": "u", "nightelf": "e"}  # (a race's own units' and buildings' codes)
# the build rule's production buildings per race: what trains units or heroes (the game's data, techtree.tree()'s
# "Trains" makers: the barracks, the altar and the tech buildings that train), less the halls (they train workers) and
# the towers (they upgrade); the farms, research buildings and shops train nothing
PRODUCTION = {"human": ("hbar", "halt", "hars", "harm", "hgra"),
              "orc": ("obar", "oalt", "osld", "obea", "otto"),
              "undead": ("usep", "uaod", "utod", "uslh", "ubon"),
              "nightelf": ("eaom", "eate", "eaoe", "eaow", "edos")}
KEYS = ("base", "router", "hero_picks", "bias", "classes", "build_first", "late_expand", "hold_spending", "note")
LATE_KEYS = ("below",)  # (a "late_expand" setting's keys)
# the expand order's class per race (features.Encoder.expand_via: its hall's build at a point; undead: haunting a mine)
LATE_HALLS = {"human": ("htow", 1), "orc": ("ogre", 1), "undead": ("ugol", 2), "nightelf": ("etol", 1)}
CODE = re.compile(r"[A-Za-z0-9]{4}")  # (a rawcode)
STEM = re.compile(r"[\w.-]+")  # (the ratings' name: "spec avg <stem>", dashboard.ratings._SPEC)
_CACHE: dict[str, dict] = {}


def is_spec(path) -> bool:
    """Whether a policy's path is a spec (a .json file) rather than a checkpoint."""
    return str(path or "").endswith(".json")


def _resolve(path: str, root: Path) -> str:
    p = Path(path).expanduser()
    return str(p if p.is_absolute() else root / p)


def _hero_code(code, race: str, where: str) -> str:
    from .explore import ALTAR_HEROES, TAVERN_HEROES
    if not isinstance(code, str) or code not in ALTAR_HEROES + TAVERN_HEROES:
        raise ValueError(f"{where}: {code!r} is no hero (an altar's, explore.ALTAR_HEROES, or a tavern's)")
    if code in ALTAR_HEROES and ALTAR_RACE[code[0]] != race:
        raise ValueError(f"{where}: {code} is {ALTAR_RACE[code[0]]}'s altar hero, not {race}'s")
    return code


def hero_picks(value) -> dict[str, dict[str, str]] | None:
    """The hero rule's table: a preset's name (PRESETS), a JSON object's text, a JSON file's path, or a dict -> {own race:
    {opponent race: hero code}} (a race given one code: that hero against every race); empty or None: None. Raises
    ValueError on an unknown race, a code that is no hero, or another race's altar hero."""
    if value is None or value == "" or value == {}:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text in PRESETS:
            value = PRESETS[text]
        elif text.startswith("{"):
            value = json.loads(text)
        elif Path(text).expanduser().is_file():
            value = json.loads(Path(text).expanduser().read_text())
        else:
            raise ValueError(f"hero picks {value!r}: a preset ({', '.join(PRESETS)}), a JSON object or a JSON file")
    if not isinstance(value, dict):
        raise ValueError(f"hero picks: an object by own race, not {type(value).__name__}")
    out: dict[str, dict[str, str]] = {}
    for race, v in value.items():
        if race not in RACES:
            raise ValueError(f"hero picks: unknown race {race!r} (one of {', '.join(RACES)})")
        if isinstance(v, dict):
            for opp in v:
                if opp not in RACES:
                    raise ValueError(f"hero picks {race}: unknown opponent race {opp!r}")
            out[race] = {opp: _hero_code(c, race, f"hero picks {race} vs {opp}") for opp, c in v.items()}
        else:
            c = _hero_code(v, race, f"hero picks {race}")
            out[race] = {opp: c for opp in RACES}
    return out or None


def pick(table: dict | None, race: str, opp: str) -> str | None:
    """The table's first hero for `race` against `opp` (None: no rule)."""
    return ((table or {}).get(race) or {}).get(opp)


def class_table(value, where: str = "classes") -> dict[str, dict[str, float]] | None:
    """A spec's "classes": {rawcode: logit} (every race the same) or {own race: {rawcode: logit}} -> {race: {code: logit}}
    (logits of 0 left out; empty: None). Raises ValueError on a key that is neither a race nor a rawcode, the two forms
    mixed, a logit that is not finite or past +-explore.LIMIT."""
    from .explore import LIMIT
    if value is None or value == {}:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{where}: {{code: logit}} or {{own race: {{code: logit}}}}, not {type(value).__name__}")
    races = [k for k in value if k in RACES]
    if races and len(races) != len(value):
        raise ValueError(f"{where}: races and codes mixed ({sorted(value)}): one form or the other")
    per = value if races else {r: value for r in RACES}
    out: dict[str, dict[str, float]] = {}
    for race, b in per.items():
        if not isinstance(b, dict):
            raise ValueError(f"{where} {race}: {{code: logit}}")
        got = {}
        for c, v in b.items():
            if not isinstance(c, str) or not CODE.fullmatch(c):
                raise ValueError(f"{where}: {c!r} is no rawcode (4 letters or digits, e.g. Rhde) nor a race")
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{where} {c}: the logit is a number, not {v!r}") from None
            if not (math.isfinite(v) and abs(v) <= LIMIT):
                raise ValueError(f"{where} {c}: a logit within +-{LIMIT:g}")
            if v:
                got[c] = v
        if got:
            out[race] = got
    return out or None


def build_table(value, where: str = "build_first") -> dict[str, str] | None:
    """A spec's "build_first": {own race: a building's rawcode} -> the same (empty: None). Raises ValueError on an unknown
    race or a code that is not one of that race's (its first letter, RACE_LETTER)."""
    if value is None or value == {}:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{where}: {{own race: building code}}, not {type(value).__name__}")
    out = {}
    for race, c in value.items():
        if race not in RACES:
            raise ValueError(f"{where}: unknown race {race!r} (one of {', '.join(RACES)})")
        if not isinstance(c, str) or not CODE.fullmatch(c) or c[0] != RACE_LETTER[race]:
            raise ValueError(f"{where} {race}: {c!r} is no {race} building's code (e.g. "
                             f"{PRODUCTION[race][1]})")
        out[race] = c
    return out or None


def hold_table(value, where: str = "hold_spending") -> dict[str, float] | None:
    """A spec's "hold_spending": seconds (every race) or {own race: seconds} -> {race: seconds} (empty, 0: None). Raises
    ValueError on an unknown race or seconds that are not a number in (0, 600]."""
    if value is None or value == {} or value == 0:
        return None
    per = value if isinstance(value, dict) else {r: value for r in RACES}
    out = {}
    for race, v in per.items():
        if race not in RACES:
            raise ValueError(f"{where}: unknown race {race!r} (one of {', '.join(RACES)})")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 600:
            raise ValueError(f"{where} {race}: seconds in (0, 600], not {v!r}")
        out[race] = float(v)
    return out or None


def side_hold(spec: dict, race: str) -> float | None:
    """A spec's hold on paid orders for a side of race `race`, in seconds (None: none)."""
    return (spec.get("hold_spending") or {}).get(race)


def late_table(value, where: str = "late_expand") -> dict[str, dict] | None:
    """A spec's "late_expand" (or selfplay --late-expand's text): {"below": share} (every race the same) or {own race:
    {"below": share}}; for the flag also a number (the share), a JSON object's text or a JSON file's path -> {race:
    {"below": share}} (empty, None, 0: None). Raises ValueError on a key that is neither a race nor a setting, the two
    forms mixed, a missing or unknown setting, a share not strictly between 0 and 1."""
    form = '{"below": share} or {own race: {"below": share}}'
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "0", "None"):
            return None
        try:
            value = float(text)
        except ValueError:
            if text.startswith("{"):
                value = json.loads(text)
            elif Path(text).expanduser().is_file():
                value = json.loads(Path(text).expanduser().read_text())
            else:
                raise ValueError(f"{where} {value!r}: a share (0.3), a JSON object or a JSON file") from None
    if value is None or value == {} or (isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = {"below": value}
    if not isinstance(value, dict):
        raise ValueError(f"{where}: {form}, not {type(value).__name__}")
    races = [k for k in value if k in RACES]
    if races and len(races) != len(value):
        raise ValueError(f"{where}: races and settings mixed ({sorted(value)}): one form or the other")
    per = value if races else {r: value for r in RACES}
    out: dict[str, dict] = {}
    for race, v in per.items():
        if not isinstance(v, dict):
            raise ValueError(f"{where} {race}: {form}")
        bad = sorted(set(v) - set(LATE_KEYS))
        if bad:
            raise ValueError(f"{where}: unknown keys {bad} (settings: {', '.join(LATE_KEYS)}; races: {', '.join(RACES)})")
        if "below" not in v:
            raise ValueError(f"{where} {race}: 'below' (the main mine's share of a full one) is needed")
        try:
            b = float(v["below"])
        except (TypeError, ValueError):
            raise ValueError(f"{where} {race}: 'below' is a number, not {v['below']!r}") from None
        if isinstance(v["below"], bool) or not (math.isfinite(b) and 0.0 < b < 1.0):
            raise ValueError(f"{where} {race}: 'below' strictly between 0 and 1, not {v['below']!r}")
        out[race] = {"below": b}
    return out or None


def side_late(cfg: dict, specs: dict, keys: dict, side: int, train: bool):
    """The late second mine's table for a side of play_one's game, as side_rule's hero rule: its spec's (a spec without
    one: none); else the run's --late-expand (cfg) on an agent side of a training game, or on the current policy's side
    of an evaluation game (a run trained with the rule plays its evaluation games and bursts with it); else None."""
    if side in specs:
        return specs[side].get("late_expand")
    if cfg.get("late_expand") and (train or keys.get(side) == "current"):
        return cfg["late_expand"]
    return None


def late_problems(table: dict | None, vocab: dict) -> list[str]:
    """The late second mine's races whose hall (undead: the haunt) has no order class in the vocabulary: its cost on the
    run's map unknown (lateexpand.hall_cost would take the real game's)."""
    have = {(int(o), int(k)) for o, k in vocab["orders"]}
    out = []
    for race in sorted(table or {}):
        c, kind = LATE_HALLS[race]
        if (int.from_bytes(c.encode("latin-1"), "big"), kind) not in have:
            out.append(f"late_expand {race}: no {c} order class in the vocabulary (the hall's cost)")
    return out


def side_classes(spec: dict, race: str) -> dict[str, float] | None:
    """A spec's class bias for a side of race `race` ({code: logit}; None: none)."""
    return (spec.get("classes") or {}).get(race)


def side_build(spec: dict, race: str) -> str | None:
    """A spec's build rule's building for a side of race `race` (None: no rule)."""
    return (spec.get("build_first") or {}).get(race)


def load(path, root: Path | None = None) -> dict:
    """A spec file (`path` as given: relative to the working directory) -> {"path", "name" (its stem), "base" or
    "router" (its checkpoints' paths resolved against `root`, default the repository), "hero_picks" (hero_picks' table or
    None), "bias" ({group: logit} or None), "classes" (class_table's {race: {code: logit}} or None), "build_first"
    ({race: building code} or None), "late_expand" (late_table's {race: {"below": share}} or None)}. Raises ValueError on a spec that does not parse or fit (whether the checkpoints
    are there and its codes in the vocabulary: problems)."""
    from .explore import GROUPS, LIMIT
    root = Path(root) if root is not None else paths.REPO_ROOT
    p = Path(path)
    if not STEM.fullmatch(p.stem):
        raise ValueError(f"{path}: a spec's file name is its ratings name: letters, digits, '_', '.' and '-' only")
    try:
        raw = json.loads(p.expanduser().read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: {type(e).__name__}: {e}") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: a JSON object")
    extra = set(raw) - set(KEYS)
    if extra:
        raise ValueError(f"{path}: unknown keys {sorted(extra)} (only {', '.join(KEYS)})")
    if ("base" in raw) == ("router" in raw):
        raise ValueError(f"{path}: \"base\" (a checkpoint) or \"router\" (a checkpoint by race), one of them")
    out = {"path": str(path), "name": p.stem, "base": None, "router": None,
           "hero_picks": hero_picks(raw.get("hero_picks")), "bias": None,
           "classes": class_table(raw.get("classes"), f"{path}: classes"),
           "build_first": build_table(raw.get("build_first"), f"{path}: build_first"),
           "late_expand": late_table(raw.get("late_expand"), f"{path}: late_expand"),
           "hold_spending": hold_table(raw.get("hold_spending"), f"{path}: hold_spending")}
    if "base" in raw:
        if not isinstance(raw["base"], str) or not raw["base"]:
            raise ValueError(f"{path}: \"base\" is a checkpoint's path")
        out["base"] = _resolve(raw["base"], root)
    else:
        r = raw["router"]
        if not isinstance(r, dict) or set(r) != set(RACES) or not all(isinstance(v, str) and v for v in r.values()):
            raise ValueError(f"{path}: \"router\" names a checkpoint for each race ({', '.join(RACES)})")
        out["router"] = {race: _resolve(r[race], root) for race in RACES}
    b = raw.get("bias")
    if b:
        if not isinstance(b, dict):
            raise ValueError(f"{path}: \"bias\" is {{group: logit}}")
        bad = sorted(set(b) - set(GROUPS))
        if bad:
            raise ValueError(f"{path}: bias groups {bad} unknown (explore.GROUPS: {', '.join(GROUPS)})")
        vals = {g: float(v) for g, v in b.items()}
        if not all(math.isfinite(v) and abs(v) <= LIMIT for v in vals.values()):
            raise ValueError(f"{path}: a bias's logit within +-{LIMIT:g}")
        out["bias"] = {g: v for g, v in vals.items() if v} or None
    return out


def get(path) -> dict:
    """load(path), once per process (a burst's specs do not change while it plays)."""
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = load(path)
    return _CACHE[key]


def network(spec: dict, race: str) -> str:
    """The checkpoint a side of the spec plays, by the side's own race."""
    return spec["base"] if spec.get("base") else spec["router"][race]


def networks(spec: dict) -> list[str]:
    """Every checkpoint the spec plays (each once, in RACES' order for a router)."""
    if spec.get("base"):
        return [spec["base"]]
    return list(dict.fromkeys(spec["router"][r] for r in RACES))


def hero_mask(vocab: dict, code: str | None) -> np.ndarray | None:
    """The hero rule's mask over a vocabulary's order classes [len(vocab["orders"]) + 1] (bool): False at every hero class
    (features.hero_classes: an altar's train, a tavern's hire) but `code`'s own; None: no code, or a code with no class in
    the vocabulary (the rule would leave the side no first hero)."""
    if not code:
        return None
    from . import features as fx
    oid = int.from_bytes(code.encode("latin-1"), "big")
    heroes = fx.hero_classes(vocab)
    keep = [int(c) for c in heroes if int(vocab["orders"][int(c) - 1][0]) == oid]
    if not keep:
        return None
    out = np.ones(len(vocab["orders"]) + 1, bool)
    out[heroes] = False
    out[keep] = True
    return out


def pick_problems(table: dict | None, vocab: dict) -> list[str]:
    """The table's heroes with no class in the vocabulary (the run's): their sides would have no first hero at all."""
    codes = sorted({c for per in (table or {}).values() for c in per.values()})
    return [f"hero {c}: no order class in the vocabulary" for c in codes if hero_mask(vocab, c) is None]


def build_classes(vocab: dict, code: str) -> list[int]:
    """A building's build order classes (at a point) in the vocabulary."""
    from . import features as fx
    oid = int.from_bytes(code.encode("latin-1"), "big")
    return [i for i, (o, kind) in enumerate(vocab["orders"], start=1) if int(o) == oid and int(kind) == fx.POINT]


def build_masked(race: str, code: str) -> tuple[str, ...]:
    """The buildings the build rule masks for `race` until `code` is started: its other PRODUCTION buildings."""
    return tuple(c for c in PRODUCTION.get(race, ()) if c != code)


def build_mask(vocab: dict, race: str, code: str | None) -> np.ndarray | None:
    """The build rule's mask over a vocabulary's order classes [len(vocab["orders"]) + 1] (bool): False at the build
    classes of build_masked(race, code); None: no code, or none of them with a class in the vocabulary (nothing to mask)."""
    if not code:
        return None
    off = [k for c in build_masked(race, code) for k in build_classes(vocab, c)]
    if not off:
        return None
    out = np.ones(len(vocab["orders"]) + 1, bool)
    out[off] = False
    return out


def class_problems(table: dict | None, vocab: dict) -> list[str]:
    """The class bias's codes with no immediate or point class in the vocabulary (explore.code_classes): a bias on
    nothing."""
    from .explore import code_classes
    codes = sorted({c for per in (table or {}).values() for c in per})
    return [f"class {c}: no immediate or point order class in the vocabulary" for c in codes
            if not code_classes(vocab, c)]


def build_problems(table: dict | None, vocab: dict) -> list[str]:
    """The build rule's buildings with no build class in the vocabulary (the side could never lift its rule), or with
    nothing to mask."""
    out = []
    for race, c in sorted((table or {}).items()):
        if not build_classes(vocab, c):
            out.append(f"build_first {race} {c}: no build order class in the vocabulary")
        elif build_mask(vocab, race, c) is None:
            out.append(f"build_first {race} {c}: none of {', '.join(build_masked(race, c))} in the vocabulary")
    return out


def problems(spec: dict, vocab: dict | None = None) -> list[str]:
    """What keeps a loaded spec from playing here: its checkpoints missing, its heroes, class-bias codes or build rule's
    buildings not in the vocabulary, a late second mine's hall without an order class there."""
    out = [f"{spec['name']}: checkpoint {p} missing" for p in networks(spec) if not Path(p).is_file()]
    if vocab is not None:
        out += [f"{spec['name']}: {x}" for x in pick_problems(spec.get("hero_picks"), vocab)
                + class_problems(spec.get("classes"), vocab) + build_problems(spec.get("build_first"), vocab)
                + late_problems(spec.get("late_expand"), vocab)]
    return out


def bias_pair(vocab: dict, bias: dict | None, classes: dict | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """A spec's fixed bias as play_one's explore pair (explore.step_bias): (before the side's first hero, the altar heroes'
    trains left at 0 in the group bias; after); `classes` (side_classes: the side's {code: logit}) added to both, the
    altar heroes' too (explore.code_bias); None without either. Without `classes` the pair as before."""
    if not bias and not classes:
        return None
    from . import explore as xplore
    if bias:
        groups = xplore.class_groups(vocab)
        pair = (xplore.class_bias(groups, bias, xplore.altar_hero_classes(vocab)), xplore.class_bias(groups, bias))
    else:
        n = len(vocab["orders"]) + 1
        pair = (np.zeros(n, np.float32), np.zeros(n, np.float32))
    if not classes:
        return pair
    cb = xplore.code_bias(vocab, classes)
    return pair[0] + cb, pair[1] + cb


def teacher_weights(weights: dict, code: str | None, race: str) -> dict:
    """The teacher's first-hero draw (--first-hero-weights' weights) under the hero rule: only `code`, when it is one of
    the race's teacher heroes (teacher.FIRST_HEROES), so its first hero lesson is never a masked class; else `weights` as
    they are (the same object)."""
    from .teacher import FIRST_HEROES
    firsts = FIRST_HEROES.get(race, ())
    if not code or code not in firsts:
        return weights
    return {c: (1.0 if c == code else 0.0) for c in firsts}


def rel(path: str) -> str:
    """A checkpoint's path for the episode rows: relative to the repository when under it."""
    p = Path(path)
    try:
        return str(p.relative_to(paths.REPO_ROOT)) if p.is_absolute() else str(p)
    except ValueError:
        return str(p)


def side_rule(cfg: dict, specs: dict, keys: dict, side: int, train: bool):
    """The hero rule's table for a side of play_one's game: its spec's; else the run's --hero-picks (cfg) on an agent side
    of a training game, or on the current policy's side of an evaluation game (a run trained with the rule plays its
    evaluation games and bursts with it: the masked heroes' logits got no gradient, so without the rule it would pick them
    as often as before); else None (another policy's side in an evaluation game: none)."""
    if side in specs:
        return specs[side]["hero_picks"]
    if cfg.get("hero_picks") and (train or keys.get(side) == "current"):
        return cfg["hero_picks"]
    return None


def side_specs(cfg: dict, keys: dict, train: bool) -> dict[int, dict]:
    """play_one's sides played by a spec: a side whose network key is a spec's path (an evaluation checkpoint's game, a
    head-to-head opponent), and in evaluation games a side of the current policy when the burst's current policy is a
    spec (cfg["current_spec"], scripts/burst_prep.py) -> {side: the spec}."""
    out = {}
    for s, k in keys.items():
        if is_spec(k):
            out[s] = get(k)
        elif k == "current" and not train and cfg.get("current_spec"):
            out[s] = get(cfg["current_spec"])
    return out
