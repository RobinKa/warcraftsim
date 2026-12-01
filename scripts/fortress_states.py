"""The fortress drills' source states (fullgame/drills.py; docs/proposals/robotics-literature-2026-12-01.md, idea 1):
the captured late states (late.py, --late-capture; people's from scripts/late_from_demos.py) of game minutes 10-16 where
one side is undead with 4+ nerubian towers within 1,500 of its main hall and the other human, orc or night elf, each as
captured with "fortress" (drills.select's: the undead's side, its nerubian and spirit towers, the attacker's race) and
"src" (its file), one line each in runs/fullgame/fortress-states.jsonl.

    python scripts/fortress_states.py                      # every runs/fgself-2*/late-states.jsonl and people's
    python scripts/fortress_states.py --map ""             # every map's (the default: the runs' map, (2)EchoIsles)

The files are read a line at a time (fgself-201's is 35 MB); a line that is no state (fgself-201's has one of NULs from
the disk-full incident) is skipped, a state captured twice (the same run, time and minute) kept once. Prints the states
per attacker race and source."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from warcraftsim.fullgame import drills  # noqa: E402

PEOPLE = "fullgame/late-states-human-129-z.jsonl"  # (people's states: Echo Isles replays played back, late_from_demos.py)
MAP = "(2)EchoIsles"  # (the runs' map since fgself-201/212: training and evaluation games alike)


def sources(runs: Path) -> list[Path]:
    """The captured states' files: every runs/fgself-2*/late-states.jsonl (fgself-201's among them), then people's."""
    got = sorted(runs.glob("fgself-2*/late-states.jsonl"))
    return got + [p for p in (runs / PEOPLE,) if p.exists()]


def scan(files: list[Path], out, map_name: str = MAP, minutes=drills.MINUTES, least: int = drills.FORTRESS_TOWERS,
         reach: float = drills.FORTRESS_REACH) -> Counter:
    """The fortress states of `files` written to `out` (a text file) -> Counter of (attacker race, source, map)."""
    n: Counter = Counter()
    seen: set = set()
    for f in files:
        src = f.parent.name if f.name == "late-states.jsonl" else f.stem
        with open(f, "rb") as fh:
            for line in fh:
                try:
                    st = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(st, dict) or (map_name and st.get("map") != map_name):
                    continue
                got = drills.select(st, minutes, least, reach)
                if got is None:
                    continue
                key = (st.get("run"), st.get("time"), st.get("minute"), st.get("replay"))
                if key[1] is not None or key[3] is not None:  # (a state without these: its own)
                    if key in seen:
                        continue
                    seen.add(key)
                st["fortress"] = got
                st["src"] = src
                out.write(json.dumps(st, separators=(",", ":")) + "\n")
                n[(got["attacker"], src, st["map"])] += 1
    return n


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", type=Path, help="state files (default: every runs/fgself-2*/late-states.jsonl "
                    "and people's, runs/" + PEOPLE + ")")
    ap.add_argument("--runs", type=Path, default=Path("runs"), help="the runs folder (default: runs)")
    ap.add_argument("--out", type=Path, default=None, help="default: <runs>/fullgame/fortress-states.jsonl")
    ap.add_argument("--map", default=MAP, help="only this map's states (\"\": every map's)")
    ap.add_argument("--minutes", default=f"{drills.MINUTES[0]:g},{drills.MINUTES[1]:g}", help="the game minutes, from,to")
    ap.add_argument("--towers", type=int, default=drills.FORTRESS_TOWERS, help="the nerubian towers near the hall, at least")
    ap.add_argument("--reach", type=float, default=drills.FORTRESS_REACH, help="a tower this near the undead's main hall")
    a = ap.parse_args(argv)
    files = a.files or sources(a.runs)
    out = a.out or a.runs / "fullgame" / "fortress-states.jsonl"
    lo, hi = (float(x) for x in a.minutes.split(","))
    with open(out, "w") as fh:
        n = scan(files, fh, a.map, (lo, hi), a.towers, a.reach)
    total = sum(n.values())
    print(f"{total} fortress states ({a.towers}+ nerubian towers within {a.reach:g} of the undead's hall, minutes "
          f"{lo:g}-{hi:g}, map {a.map or 'any'}) from {len(files)} files -> {out}")
    for race in drills.ATTACKERS:
        per = {k[1]: v for k, v in n.items() if k[0] == race}
        print(f"  {race:9} {sum(per.values()):6}  " + ", ".join(f"{s} {v}" for s, v in sorted(per.items(), key=lambda kv: -kv[1])[:8])
              + (" ..." if len(per) > 8 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
