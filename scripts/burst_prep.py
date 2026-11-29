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


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("name", help="the burst's folder (runs/NAME, must not exist)")
    ap.add_argument("src", help="the run whose run.json and vocab.json it copies")
    ap.add_argument("current", help="the checkpoint the burst plays as its current policy")
    ap.add_argument("evals", nargs="*", help="the evaluation checkpoints (at least one, unless --probe-plans)")
    ap.add_argument("--probe-plans", default="", help="a probe burst's cells, RACE:PLAN[:OPPONENT] comma-separated "
                    "(fullgame/probe.py: PLANS or heuristic.STRATEGIES' names; OPPONENT a race, default undead, or ai-RACE)")
    ap.add_argument("--probe-vs", default="", help="the probe's undead: this checkpoint (default: the current policy)")
    ap.add_argument("--runs", type=Path, default=Path("runs"), help="the runs folder (default: runs)")
    a = ap.parse_args(argv)
    if not a.evals and not a.probe_plans:
        ap.error("at least one evaluation checkpoint (or --probe-plans)")
    if a.probe_vs and not a.probe_plans:
        ap.error("--probe-vs needs --probe-plans")
    r = json.load(open(a.runs / a.src / "run.json"))
    c = r["config"]
    if a.probe_plans:  # (before anything is made: a wrong plan or a missing pool stops here, not in the worker's games)
        bad = probe_check(a.probe_plans, c, a.runs)
        if bad:
            print("probe: " + "\n  ".join(["the plans do not fit:", *bad]))
            return 1
    d = a.runs / a.name
    (d / "checkpoints").mkdir(parents=True, exist_ok=False)
    shutil.copy(a.runs / a.src / "vocab.json", d / "vocab.json")
    cur = a.current
    dest = Path(cur).name if Path(cur).stem.isdigit() else f"{0:015d}1.pt"  # (the worker reads <steps>.pt only)
    shutil.copy(cur, d / "checkpoints" / dest)
    c["eval_checkpoints"] = "[" + ", ".join(f"PosixPath('{e}')" for e in a.evals) + "]"
    c.update(eval_vs="0.4", eval_z="0", eval_heuristic="0", eval_human="0",
             eval_handicap="0.25,0.5", eval_handicap_share="0.4", eval_replay_every="1.5")  # (the handicap ladder: 40% of the AI matchups)
    c.pop("probe_plans", None)
    c.pop("probe_vs", None)
    if a.probe_plans:  # (every game the probe's: no head to head, no handicap rungs; replays kept, to watch the siege)
        c.update(eval_vs="0", eval_handicap="", eval_handicap_share="0", probe_plans=a.probe_plans,
                 **({"probe_vs": a.probe_vs} if a.probe_vs else {}))
    (d / "run.json").write_text(json.dumps(r, indent=1))
    (d / "burst.json").write_text(json.dumps({"current": cur, "evals": a.evals,  # (the ratings' name for "current": the
                                              # checkpoint it is, dashboard/ratings.BURST)
                                              **({"probe": {"plans": a.probe_plans, "vs": a.probe_vs or "current"}}
                                                 if a.probe_plans else {})}, indent=1))
    print(a.name, "ready:", cur, "as", dest, c["eval_checkpoints"],
          f"PROBE {a.probe_plans} against {a.probe_vs or 'itself'}" if a.probe_plans else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
