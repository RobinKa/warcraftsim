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
* "note": free text (ignored).

selfplay --hero-picks PRESET_OR_JSON: the hero rule alone on every agent side of the training games (the learner's
current network, its past snapshots and exploiters; never the built-in AI). Nothing here is used without a spec or the
flag: the games play as before.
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
KEYS = ("base", "router", "hero_picks", "bias", "note")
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


def load(path, root: Path | None = None) -> dict:
    """A spec file (`path` as given: relative to the working directory) -> {"path", "name" (its stem), "base" or
    "router" (its checkpoints' paths resolved against `root`, default the repository), "hero_picks" (hero_picks' table or
    None), "bias" ({group: logit} or None)}. Raises ValueError on a spec that does not parse or fit (whether the
    checkpoints are there: problems)."""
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
           "hero_picks": hero_picks(raw.get("hero_picks")), "bias": None}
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


def problems(spec: dict, vocab: dict | None = None) -> list[str]:
    """What keeps a loaded spec from playing here: its checkpoints missing, its heroes not in the vocabulary."""
    out = [f"{spec['name']}: checkpoint {p} missing" for p in networks(spec) if not Path(p).is_file()]
    if vocab is not None:
        out += [f"{spec['name']}: {x}" for x in pick_problems(spec.get("hero_picks"), vocab)]
    return out


def bias_pair(vocab: dict, bias: dict | None) -> tuple[np.ndarray, np.ndarray] | None:
    """A spec's fixed bias as play_one's explore pair (explore.step_bias): (before the side's first hero, the altar heroes'
    trains left at 0; after); None without a bias."""
    if not bias:
        return None
    from . import explore as xplore
    groups = xplore.class_groups(vocab)
    return (xplore.class_bias(groups, bias, xplore.altar_hero_classes(vocab)), xplore.class_bias(groups, bias))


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
