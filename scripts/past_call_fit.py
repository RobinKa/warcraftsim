"""What the league's past-snapshot calls cost a run's GPU, from its records alone (no GPU, read-only).

    python3 scripts/past_call_fit.py fgself-288 [fgself-289 ...]

Per run: (1) least squares over inference.jsonl's records of a round's GPU time (gpu_idle, gpu_update: the learner idle
or in its update) against the current network's tokens, the past calls and the weight swaps a round; (2) 10-minute
windows of train.jsonl's steps a second against inference.jsonl's past calls a second (the first 20 minutes left out),
the line through them and its correlation. A change that makes past calls cheaper lowers (1)'s per-call ms and raises
(2)'s steps a second at the same past calls a second (docs/reference/optimization-log.md, 2026-12-01)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def records(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def fit(run: Path) -> None:
    inf = [r for r in records(run / "inference.jsonl") if r.get("rounds_per_s", 0) > 20][5:]
    if len(inf) < 10:
        print(f"{run.name}: too few inference records")
        return
    col = lambda f: np.array([f(r) for r in inf], float)  # noqa: E731
    R = col(lambda r: r["rounds_per_s"])
    cur_tok = col(lambda r: (r["rows_per_s"] - r["past_rows_per_s"]) * r["entities"]) / R / 1000
    past = col(lambda r: r["past_calls_per_s"]) / R
    swaps = col(lambda r: r["past_swaps_per_s"]) / R
    X = np.c_[np.ones_like(R), cur_tok, past, swaps]
    print(f"{run.name}: {len(inf)} records; a round: {cur_tok.mean():.2f}k current tokens, {past.mean():.2f} past calls, "
          f"{swaps.mean():.2f} swaps, {R.mean():.0f} rounds a second")
    for y in ("gpu_idle", "gpu_update"):
        Y = col(lambda r, y=y: r[y])
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        r2 = 1 - ((Y - X @ b) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
        print(f"  {y:10s} mean {Y.mean():5.2f} ms = {b[0]:+.2f} {b[1]:+.2f}/1k tokens {b[2]:+.3f}/past call "
              f"{b[3]:+.3f}/swap (R2 {r2:.2f})")
    tr = records(run / "train.jsonl")
    if not tr:
        return
    t, t1, rows = tr[0]["time"] + 1200, tr[-1]["time"], []
    while t + 600 <= t1:
        a = [r for r in tr if t <= r["time"] < t + 600]
        b = [r for r in inf if t <= r["time"] < t + 600]
        if len(a) > 5 and len(b) > 5 and a[-1]["time"] > a[0]["time"]:
            sps = (a[-1]["agent_steps"] - a[0]["agent_steps"]) / (a[-1]["time"] - a[0]["time"])
            if sps > 500:
                rows.append((sps, np.mean([r["past_calls_per_s"] for r in b])))
        t += 600
    if len(rows) >= 3:
        O = np.array(rows)
        b = np.polyfit(O[:, 1], O[:, 0], 1)
        print(f"  {len(O)} windows: steps/s {O[:, 0].mean():.0f} (min {O[:, 0].min():.0f}, max {O[:, 0].max():.0f}) "
              f"= {b[1]:.0f} {b[0]:+.2f} x past calls/s ({O[:, 1].min():.0f}-{O[:, 1].max():.0f}), "
              f"r {np.corrcoef(O[:, 0], O[:, 1])[0, 1]:+.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run names (under --root) or paths")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    a = ap.parse_args()
    for name in a.runs:
        p = Path(name)
        fit(p if p.is_dir() else a.root / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
