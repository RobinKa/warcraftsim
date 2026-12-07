"""An evaluation burst's run dir (2026-11-13): runs/NAME with SOURCE_RUN's vocab.json and run.json, CURRENT as its one
checkpoint (the policy "current") and the EVAL checkpoints as its opponents and fellow policies against insane, with
eval_vs 0.4 and no targets, heuristic or human games. Then, the learner and the box's service stopped:

    python scripts/burst_prep.py burst-220 fgself-220 runs/fgself-220/checkpoints/0000000025981195.pt \\
        runs/fgself-212/checkpoints/<the control's>.pt runs/fgself-212/checkpoints/0000000118808740.pt
    setsid nohup .venv/bin/python -m warcraftsim.fullgame.evalworker --run burst-220 --games 64 --processes 16 \\
        --host tora-burst --hours 0.75 > runs/burst-220.log 2>&1 < /dev/null &
    python scripts/head_to_head.py burst-220 --vs <an eval checkpoint>

--probe-plans (the fortress probe, fullgame/probe.py; docs/proposals/loss-analysis-2026-11-28.md, "Recommended order" 1):
a probe burst instead, no EVAL needed: every game one of the cells, the current policy's side the plan's race against
undead played by the same policy (or --probe-vs's checkpoint), half of each cell's games with the plan as its target and
half without (the control); no head-to-head, AI or handicap games. Read it with scripts/ops.py probe NAME.

    python scripts/burst_prep.py burst-probe fgself-276 runs/fgself-276/averaged/ema-0000000026968815.pt \\
        --probe-plans human:human-siege,orc:orc-siege,nightelf:nightelf-glaives

--probe-drills (the fortress drills' probe, fullgame/drills.py; docs/proposals/robotics-literature-2026-12-01.md idea 1:
with the siege already on the field, does the policy break the fortress?): cells RACE:STAGE, every game from a fortress
state (--drill-states, scripts/fortress_states.py) at that stage, the current policy's side the attacker (no target),
the undead the same policy (or --probe-vs's); of a launch's two games one with the stage's siege units placed and one
without (the control). With --probe-plans or alone; ops.py probe reads both (its bar: S1 with the siege above its control
by 2 SE in a race, else no training).

    python scripts/burst_prep.py burst-drills fgself-286 runs/fgself-269/averaged/ema-0000000026967686.pt \\
        --probe-drills human:S0,human:S1,orc:S0,orc:S1,nightelf:S0,nightelf:S1

Policy specs (fullgame/policyspec.py: a .json in place of a checkpoint, by convention under runs/fullgame/specs/): an
EVAL, or CURRENT, may be a spec, a checkpoint with a hero rule, a race router (a network by race), a fixed bias (by
group or by order class), a build rule. Each is checked here (its checkpoints there, its heroes, class-bias codes and
build rule's buildings in SOURCE_RUN's vocabulary); a spec as CURRENT copies its base (a router:
its human network) as the burst's checkpoint, which only starts the worker, and run.json's current_spec makes the
current policy's sides play the spec. Its ratings name: "spec avg <the file's stem>".

    python scripts/burst_prep.py burst-levers fgself-288 runs/fgself-269/averaged/ema-0000000026967686.pt \\
        runs/fullgame/specs/269ema-heropick.json runs/fullgame/specs/router-1201.json \\
        runs/fullgame/specs/router-1201-heropick.json

(docs/specs/ holds these three.)

The hero rule (selfplay --hero-picks; the worker gives run.json's to the current policy's sides): a CURRENT checkpoint of
another run than SOURCE_RUN plays its own run's rule, not SOURCE_RUN's (current_rule; a spec its own). The late second
mine (selfplay --late-expand) the same way.

--runs DIR: the runs folder (default runs; a dry run into a temporary folder holding a copy of SOURCE_RUN's files).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def probe_check(spec: str, config: dict, runs: Path) -> list[str]:
    """The probe's cells (probe.parse_cells: raises on an unknown plan or race) and what is wrong with their targets for
    this run (probe.problems: the tech tree, the run's strategy pool's item slots, which the policy reads) -> the
    problems (none: [])."""
    from warcraftsim.fullgame import probe
    cells = probe.parse_cells(spec)
    if not cells:
        return ["--probe-plans names no cell"]
    pool_path = config.get("eval_z_pool") or config.get("z_pool") or ""
    pool = None
    for p in (Path(pool_path), runs.parent / pool_path):
        if pool_path and p.exists():
            pool = json.loads(p.read_text())
            break
    out = [] if pool is not None else [f"the run's strategy pool {pool_path!r} not found: the targets' item slots"]
    for c in cells:
        st = probe.target(c["plan"])
        out += [f"{c['cell']}: {x}" for x in probe.problems(st, pool["items"][c["race"]] if pool else None)]
    return out


def drill_check(spec: str, config: dict, states: Path) -> list[str]:
    """The drill cells (probe.parse_drills: raises on an unknown race or stage) and whether the fortress states hold some
    of each cell's attacker race on the burst's map (its games are the run's evaluation map's) -> the problems."""
    from warcraftsim.fullgame import drills, probe
    cells = probe.parse_drills(spec)
    if not cells:
        return ["--probe-drills names no cell"]
    if not states.exists():
        return [f"no fortress states at {states} (scripts/fortress_states.py)"]
    map_name = config.get("eval_map") or config.get("map") or ""
    got = drills.count(states, map_name)
    return [f"{c['cell']}: no {c['race']} state of {map_name} in {states}" for c in cells if not got.get(c["race"])]


def spec_check(policies: list[str], vocab: dict) -> list[str]:
    """The policy specs among the burst's policies (policyspec.is_spec): each parsed, its checkpoints there, its heroes,
    class-bias codes and build rule's buildings in the vocabulary (policyspec.problems) -> the problems (none: [])."""
    from warcraftsim.fullgame import policyspec
    out = []
    for p in policies:
        if not policyspec.is_spec(p):
            continue
        try:
            out += policyspec.problems(policyspec.load(p, root=Path.cwd()), vocab)
        except ValueError as e:
            out.append(str(e))
    return out


def _rule(v):
    """A run.json config's hero_picks as given (None: none; runs from before the flag lack the key, others hold "")."""
    return None if v in (None, "", "None", {}) else v


def current_rule(cur: str, src: str, config: dict, runs: Path, key: str = "hero_picks",
                 what: str = "hero rule") -> tuple[object, str | None]:
    """The hero rule (selfplay --hero-picks) the burst's current policy is to play its sides with. The evaluation worker
    gives the copied config's rule to the sides of "current" (policyspec.side_rule), so a checkpoint from another run
    than SOURCE_RUN played SOURCE_RUN's rule, under the checkpoint's own ratings name: 269's EMA as the current of a burst
    of fgself-29x's config (burst-levers', burst-drills' and burst-probe's pattern, their sources then without a rule)
    would have played with the rule it was never trained with, and 291's EMA in a burst of a run without one without the
    rule it was trained with, its games rated alike. A checkpoint under RUNS/<run>/ plays its own run's rule (its
    run.json); a spec its own (policyspec.side_specs, before the config's); anything else SOURCE_RUN's, said.
    `key`, `what`: the config's key and its name in the notes (the late second mine: "late_expand", policyspec.side_late
    the same way). -> (config[key]'s value, None to leave it out; a note to print, or None)."""
    from warcraftsim.fullgame import policyspec
    have = _rule(config.get(key))
    if policyspec.is_spec(cur):
        return have, None
    try:
        rel = Path(cur).resolve().relative_to(Path(runs).resolve())
    except ValueError:
        rel = None
    run = rel.parts[0] if rel is not None and len(rel.parts) > 1 else None
    if run == src:
        return have, None
    meta = Path(runs) / run / "run.json" if run else None
    if meta is None or not meta.exists():
        return have, (f"{what}: the current is no run's checkpoint: it plays {src}'s rule ({have})" if have else None)
    own = _rule((json.loads(meta.read_text()).get("config") or {}).get(key))
    if own == have:
        return have, None
    return own, (f"{what}: the current plays its own run's ({run}: {own}), not {src}'s ({have})")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("name", help="the burst's folder (runs/NAME, must not exist)")
    ap.add_argument("src", help="the run whose run.json and vocab.json it copies")
    ap.add_argument("current", help="the checkpoint the burst plays as its current policy")
    ap.add_argument("evals", nargs="*", help="the evaluation checkpoints (at least one, unless --probe-plans)")
    ap.add_argument("--probe-plans", default="", help="a probe burst's cells, RACE:PLAN[:OPPONENT] comma-separated "
                    "(fullgame/probe.py: PLANS or heuristic.STRATEGIES' names; OPPONENT a race, default undead, or ai-RACE)")
    ap.add_argument("--probe-drills", default="", help="a probe burst's drill cells, RACE:STAGE comma-separated "
                    "(fullgame/drills.py: human, orc, nightelf; S0-S4), against undead")
    ap.add_argument("--drill-states", type=Path, default=None, help="--probe-drills: the fortress states (default: "
                    "<runs>/fullgame/fortress-states.jsonl)")
    ap.add_argument("--probe-vs", default="", help="the probe's undead: this checkpoint (default: the current policy)")
    ap.add_argument("--runs", type=Path, default=Path("runs"), help="the runs folder (default: runs)")
    ap.add_argument("--vs-share", type=float, default=0.4,
                    help="the share of launches the current policy plays head to head against an eval checkpoint (each "
                         "both ways round: 0.4 makes ~57%% of the games head to head, 0.6 ~75%%; the most informative "
                         "games for a verdict against a control, as they sit near 0.5)")
    ap.add_argument("--current-races", default="",
                    help="the current policy's race in every evaluation launch, comma-separated (e.g. orc: a race "
                         "specialist's burst; with a router spec as the current, each head-to-head pair's other game, "
                         "races swapped, is the base against the control, its own baseline); default: any race")
    a = ap.parse_args(argv)
    from warcraftsim.fullgame import features as fx
    bad_races = [r for r in a.current_races.split(",") if r and r not in fx.RACES]
    if bad_races:
        ap.error(f"--current-races: unknown {bad_races} (one of {', '.join(fx.RACES)})")
    probing = bool(a.probe_plans or a.probe_drills)
    if not a.evals and not probing:
        ap.error("at least one evaluation checkpoint (or --probe-plans, --probe-drills)")
    if a.probe_vs and not probing:
        ap.error("--probe-vs needs --probe-plans or --probe-drills")
    r = json.load(open(a.runs / a.src / "run.json"))
    c = r["config"]
    states = a.drill_states or a.runs / "fullgame" / "fortress-states.jsonl"
    # (before anything is made: a wrong plan, a missing pool or states stop here, not in the worker's games)
    bad = (probe_check(a.probe_plans, c, a.runs) if a.probe_plans else []) + \
        (drill_check(a.probe_drills, c, states) if a.probe_drills else [])
    if bad:
        print("probe: " + "\n  ".join(["the cells do not fit:", *bad]))
        return 1
    bad = spec_check([a.current, *a.evals, a.probe_vs], json.loads((a.runs / a.src / "vocab.json").read_text()))
    if bad:
        print("policy specs: " + "\n  ".join(["they do not fit:", *bad]))
        return 1
    d = a.runs / a.name
    (d / "checkpoints").mkdir(parents=True, exist_ok=False)
    shutil.copy(a.runs / a.src / "vocab.json", d / "vocab.json")
    cur = a.current
    ck = cur
    c.pop("current_spec", None)
    from warcraftsim.fullgame import policyspec
    if policyspec.is_spec(cur):  # (its base, or its router's human network, starts the worker: "current" plays the spec)
        ck = policyspec.networks(policyspec.load(cur, root=Path.cwd()))[0]
        c["current_spec"] = cur
    dest = Path(ck).name if Path(ck).stem.isdigit() else f"{0:015d}1.pt"  # (the worker reads <steps>.pt only)
    shutil.copy(ck, d / "checkpoints" / dest)
    for key, what in (("hero_picks", "hero rule"), ("late_expand", "late expand")):  # (a checkpoint of another run: its
        rule, note = current_rule(cur, a.src, c, a.runs, key, what)                  # own run's rules)
        if rule is None:
            c.pop(key, None)
        else:
            c[key] = rule
        if note:
            print(note)
    c["eval_checkpoints"] = "[" + ", ".join(f"PosixPath('{e}')" for e in a.evals) + "]"
    c.update(eval_vs=f"{a.vs_share:g}", eval_z="0", eval_heuristic="0", eval_human="0",
             eval_handicap="0.25", eval_handicap_share="0.4", eval_replay_every="1.5")  # (the handicap ladder: 40% of the AI
    # matchups; since 2026-12-07 only the -25% rung, twice its games: the second yardstick beside head to head, which
    # the -50% rung, lost ~95%, never was; fable-ideas-2026-12-07.md I3)
    for k in ("probe_plans", "probe_vs", "probe_drills", "drill_states", "eval_current_races"):
        c.pop(k, None)
    if a.current_races:  # (evalworker's eval_current_races: selfplay's launch draw, evaluation launches only)
        c["eval_current_races"] = a.current_races
    if probing:  # (every game the probe's: no head to head, no handicap rungs; replays kept, to watch the siege)
        c.update(eval_vs="0", eval_handicap="", eval_handicap_share="0",
                 **({"probe_plans": a.probe_plans} if a.probe_plans else {}),
                 **({"probe_drills": a.probe_drills, "drill_states": str(states)} if a.probe_drills else {}),
                 **({"probe_vs": a.probe_vs} if a.probe_vs else {}))
    (d / "run.json").write_text(json.dumps(r, indent=1))
    (d / "burst.json").write_text(json.dumps({"current": cur, "evals": a.evals,  # (the ratings' name for "current": the
                                              # checkpoint it is, dashboard/ratings.BURST)
                                              **({"current_races": a.current_races} if a.current_races else {}),
                                              **({"probe": {"plans": a.probe_plans, "vs": a.probe_vs or "current",
                                                            **({"drills": a.probe_drills} if a.probe_drills else {})}}
                                                 if probing else {})}, indent=1))
    print(a.name, "ready:", cur, "as", dest, c["eval_checkpoints"],
          (f"PROBE {' '.join(x for x in (a.probe_plans, a.probe_drills) if x)} against {a.probe_vs or 'itself'}"
           + (f" (drill states {states})" if a.probe_drills else "")) if probing else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
