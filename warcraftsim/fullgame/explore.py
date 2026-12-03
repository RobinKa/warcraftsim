"""Exploration held for a whole game (selfplay --explore-bias P,SIGMA; docs/proposals/robotics-literature-2026-12-01.md,
idea 2).

Sampling at temperature 1 explores each link of a development chain on its own (the keep, then a workshop, then 5-8
mortars; a second hall, its workers, holding it), and a chain's chance is the product of its links'. Here a share P of the
learner's no-target training games draws, for the learner's side, one number per order group, b_g ~ N(0, SIGMA^2), fixed
for the game, and adds it to the order head's logits of the group's classes after the masks (model.act's order_bias):
the whole game leans towards (or away from) its tiers, research, expansions, tech buildings, siege and air units, heroes
and shop buys, as parameter noise and gSDE explore (Plappert et al. 2018, Raffin et al. 2021).

  * Which games (eligible): training games only, the learner's side only (play_one's `side`, its "current" network,
    trained), never one with a strategy target, never a GRPO branch, never a --real-share launch (the training's
    yardstick against the AI), never an evaluation game. The opponent side, the current network too in self-play, is
    never biased.
  * The groups (GROUPS, the table below; class_groups maps a vocabulary's order classes to them; class 0, no order,
    none). The altar heroes' train orders count only once the side has a hero (a second hero; play.View.free_hero: the
    first one free), so the bias never moves the first hero's timing; the tavern's heroes count from the first.
  * Acting: a step's bias over the order classes travels in the packed input's avail columns, no column added (every
    architecture's packed width, its CUDA graphs and the C++ loop's rows as they were): an available class with a bias
    holds AT + its bias instead of 1 (encode; class 0, whose number carries the row's flags, never). The inference calls
    of a process with the flag (Inference(explore=True): the current network's, in the Python server, the native C++ loop's
    graphs and an actor's own) decode it (decode) and add it to the order logits after the masks; > 0.5 still reads as
    available. The rows of an unbiased side, a past snapshot's, an evaluation game's hold 0 and 1 as before.
  * Learning: the behaviour log-probability the games record includes the bias (PPO's ratio is pi_theta / pi_biased);
    model.evaluate adds none. The trajectory's steps carry "xb" (1: a biased game's step) in a run with the flag, and the
    update logs the share of the biased units outside the clip range (train.jsonl: explore/clipfrac, explore/clip_low,
    explore/unit_share); the episode rows of eligible games carry "explore_bias" (the drawn vector by group, None: an
    eligible game left unbiased, the comparison's other half).
"""

from __future__ import annotations

import numpy as np
import torch

from . import features as fx

# the order groups, in the order of a game's drawn vector
GROUPS = ("tier", "research", "expand", "tech", "siege_air", "hero", "shop")
IMM, POINT, UNIT = fx.IMMEDIATE, fx.POINT, fx.UNIT
# Each group's order classes as (unit, building or research code, order kind); "research" is every research code (R...)
# given as an immediate order (weapon and armor upgrades and the abilities' research alike), and "shop" every item's buy
# (shop_codes). What is in no group: the workers, the tier-1 army and its barracks, farms, altars, towers, spells, moves.
TABLE = {
    # a hall's next tier
    "tier": [(c, IMM) for c in ("hkee", "hcas", "ostr", "ofrt", "unp1", "unp2", "etoa", "etoe")],
    # a second hall: a town hall, great hall or tree of life built at a point, a haunted gold mine on a mine (undead
    # expand by it; a necropolis anywhere is no expansion)
    "expand": [(c, POINT) for c in ("htow", "ogre", "etol")] + [("ugol", UNIT)],
    # the tech buildings past the first barracks: what the higher units, their research and the race's shop need
    "tech": [(c, POINT) for c in ("hbla", "hlum", "harm", "hars", "hgra", "hvlt",  # human
                                  "ofor", "obea", "osld", "otto", "ovln",  # orc
                                  "ugrv", "utod", "uslh", "ubon", "usap", "utom",  # undead
                                  "edob", "eaoe", "eaow", "edos", "eden")],  # night elf
    # siege and air units' train orders
    "siege_air": [(c, IMM) for c in ("hmtm", "hmtt", "hrtt", "hgyr", "hgry", "hdhw",  # human
                                     "ocat", "owyv", "otbr",  # orc
                                     "umtw", "ugar", "ufro",  # undead
                                     "ebal", "ehip", "echm", "efdr")],  # night elf
}
ALTAR_HEROES = ("Hpal", "Hamg", "Hmkg", "Hblm", "Obla", "Ofar", "Otch", "Oshd",
                "Udea", "Ulic", "Udre", "Ucrl", "Ekee", "Emoo", "Edem", "Ewar")
TAVERN_HEROES = ("Nalc", "Ntin", "Nfir", "Nngs", "Nbrn", "Npbm", "Nplh", "Nbst")  # (hired on the tavern: a unit target)
TABLE["hero"] = [(c, IMM) for c in ALTAR_HEROES] + [(c, UNIT) for c in TAVERN_HEROES]
AT = 100.0  # (encode: an available class with a bias holds AT + its bias; decode reads any number above AT / 2 so)
LIMIT = 30.0  # (a bias past it is cut: AT + bias stays above AT / 2, and no logit moves by more)


def shop_codes() -> frozenset[str]:
    """The items a hero buys (shopitems' race shops' and the goblin merchant's, --full-vocab's extras): their buy orders on
    a shop (kind UNIT) and the shop's own immediate form the demonstrations gave."""
    from .fullvocab import EXTRA_ITEMS
    from .neutral import MERCHANT_ITEMS
    from .shopitems import ITEM_NAMES
    return frozenset(ITEM_NAMES) | frozenset(MERCHANT_ITEMS) | {c for items in EXTRA_ITEMS.values() for c in items}


def spec(text) -> tuple[float, float] | None:
    """--explore-bias "P,SIGMA" (or a pair) -> (P, SIGMA); empty or P 0: None (off)."""
    if text is None or text == "" or text == ():
        return None
    parts = [float(x) for x in text.split(",")] if isinstance(text, str) else [float(x) for x in text]
    if len(parts) != 2:
        raise ValueError(f"--explore-bias {text!r}: P,SIGMA (the share of eligible games, the bias's spread in logits)")
    p, sigma = parts
    if not 0.0 <= p <= 1.0 or not sigma > 0.0:
        raise ValueError(f"--explore-bias {text!r}: P from 0 to 1, SIGMA above 0")
    return (p, sigma) if p > 0 else None


def class_groups(vocab: dict) -> np.ndarray:
    """Each order class's group (its index in GROUPS; -1: none) [len(vocab["orders"]) + 1], class 0 (no order) none."""
    forms: dict[tuple[int, int], int] = {}
    for g, name in enumerate(GROUPS):
        for c, kind in TABLE.get(name, ()):
            forms[(int.from_bytes(c.encode("latin-1"), "big"), int(kind))] = g
    research, shop = GROUPS.index("research"), GROUPS.index("shop")
    items = shop_codes()
    out = np.full(len(vocab["orders"]) + 1, -1, np.int8)
    for i, (oid, kind) in enumerate(vocab["orders"], start=1):
        oid, kind = int(oid), int(kind)
        g = forms.get((oid, kind), -1)
        if g < 0 and oid >= fx.TYPE_CODE:
            code = fx.rawcode(oid)
            if kind == IMM and code[:1] == "R":
                g = research
            elif kind in (IMM, UNIT) and code in items:
                g = shop
        out[i] = g
    return out


def altar_hero_classes(vocab: dict) -> np.ndarray:
    """The altar heroes' train classes [len(vocab["orders"]) + 1] (bool): off in the hero group while the side has none."""
    codes = {int.from_bytes(c.encode("latin-1"), "big") for c in ALTAR_HEROES}
    out = np.zeros(len(vocab["orders"]) + 1, bool)
    for i, (oid, kind) in enumerate(vocab["orders"], start=1):
        out[i] = int(kind) == IMM and int(oid) in codes
    return out


def hero_classes(vocab: dict) -> dict[int, list[int]]:
    """Each hero type's (its type id) classes in the hero group: an altar hero's train (immediate) and a tavern hero's
    hire (a unit target). While the hero lies dead play.BCAgent sends either as its revival at an altar
    (View.dead_heroes), which step_bias leaves unbiased."""
    codes = {int.from_bytes(c.encode("latin-1"), "big"): kind for c, kind in TABLE["hero"]}
    out: dict[int, list[int]] = {}
    for i, (oid, kind) in enumerate(vocab["orders"], start=1):
        oid, kind = int(oid), int(kind)
        if codes.get(oid) == kind:
            out.setdefault(oid, []).append(i)
    return out


def step_bias(pair: tuple, free_hero: bool, dead=(), heroes: dict | None = None) -> np.ndarray:
    """A biased side's bias over the order classes for a step: `pair` (class_bias without the altar heroes, with them)
    as View.free_hero says (before the side's first hero: the first), and a dead hero's own classes (`dead`: View.
    dead_heroes' type ids; `heroes`: hero_classes) at 0, as its revival is no second hero (bug finder 17: the hero
    draw had leaned every revival, and with --econ-masks bit 2 the revival's money stays kept while it waits). A copy
    only when a hero is dead."""
    b = pair[0 if free_hero else 1]
    ks = [k for t in dead for k in (heroes or {}).get(int(t), ())] if dead else []
    if not ks:
        return b
    b = b.copy()
    b[[k for k in ks if k < len(b)]] = 0.0
    return b


def draw(sigma: float, rng) -> dict[str, float]:
    """A game's bias by group: b_g ~ N(0, sigma^2), each drawn from `rng` (random.Random's gauss) in GROUPS' order."""
    return {g: float(rng.gauss(0.0, sigma)) for g in GROUPS}


def class_bias(groups: np.ndarray, b: dict[str, float], off: np.ndarray | None = None) -> np.ndarray:
    """The bias over order classes [C] (float32): each class its group's b, 0 for none; `off` (bool [C]): classes left at 0
    (the altar heroes before the first)."""
    per = np.asarray([b.get(g, 0.0) for g in GROUPS] + [0.0], np.float32)  # (index -1: no group, 0)
    out = per[groups.astype(np.int64)]
    if off is not None:
        out[off] = 0.0
    return out


def code_classes(vocab: dict, code: str) -> list[int]:
    """A rawcode's order classes in a vocabulary [1..]: the unit's, building's or research's orders given as an immediate
    order (a train, a research, a hall's next tier) or at a point (a worker's build), as TABLE's own (code, kind) forms
    resolve; its unit-target forms (a tavern hire, an item's buy on a shop, a haunted mine, an altar hero's revival form)
    not. Empty: no such class (policyspec.class_problems)."""
    oid = int.from_bytes(code.encode("latin-1"), "big")
    return [i for i, (o, kind) in enumerate(vocab["orders"], start=1) if int(o) == oid and int(kind) in (IMM, POINT)]


def code_bias(vocab: dict, b: dict[str, float]) -> np.ndarray:
    """A fixed bias on single order classes (a policy spec's "classes": {rawcode: logit}) over the vocabulary's order
    classes [C] (float32): each code's classes (code_classes) its logit, the rest 0; class 0 (no order) never. Added to
    class_bias's vector (policyspec.bias_pair), it travels the same AT + bias path (encode, decode)."""
    out = np.zeros(len(vocab["orders"]) + 1, np.float32)
    for c, v in b.items():
        ks = code_classes(vocab, c)
        if ks:
            out[ks] += np.float32(v)
    return out


def eligible(cfg: dict, opp: dict, train: bool, key: str | None, trained: bool, has_target: bool,
             branch: bool) -> bool:
    """Whether a game's learner side may draw a bias: --explore-bias on, a training game (`train`), the side played by
    the learner's current network (`key`) with its steps trained (`trained`), no strategy target (`has_target`), not a GRPO
    branch (`branch`, replayed or recorded), not a --real-share launch (opp's name ends with "(real)": the training's
    yardstick against the AI), not a league exploiter's game (its side is the exploiter's)."""
    return bool(cfg.get("explore_bias") and train and key == "current" and trained and not has_target and not branch
                and opp.get("kind") != "lexploit" and "(real)" not in str(opp.get("name")))


def encode(avail: np.ndarray, bias: np.ndarray | None) -> None:
    """A row's avail numbers (float32 [C], > 0.5 available, class 0 the row's flags) with a bias over order classes, in
    place: each available class past 0 with a nonzero bias at AT + its bias (cut at +-LIMIT). None: as it is."""
    if bias is None:
        return
    k = min(len(avail), len(bias))
    b = np.asarray(bias[:k], np.float32)
    on = (b != 0) & (avail[:k] > 0.5)
    on[0] = False
    avail[:k][on] = AT + np.clip(b[on], -LIMIT, LIMIT)


def decode(raw: torch.Tensor) -> torch.Tensor:
    """The packed rows' avail columns [B, C] -> the bias over order classes [B, C]: AT less, where a number is above
    AT / 2; 0 elsewhere and in class 0 (its flags: a guidance weight reaches 10 x 10 w)."""
    rest = raw[:, 1:]
    b = torch.where(rest > AT / 2, rest - AT, torch.zeros_like(rest))
    return torch.cat([torch.zeros_like(raw[:, :1]), b], 1)


def episode_value(b: dict[str, float] | None) -> dict | None:
    """An eligible game's episode row value: the drawn vector by group (3 decimals), None when left unbiased."""
    return None if b is None else {g: round(float(v), 3) for g, v in b.items()}
