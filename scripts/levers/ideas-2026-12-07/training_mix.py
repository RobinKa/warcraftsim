"""A fork's training games by opponent kind: share of the steps, the learner's score, targets, starts; the judged
mode's share; the learner's score against its exploiters by quarter of the run.

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/training_mix.py [RUN]     (default fgself-302)
"""
import collections, json, sys
import numpy as np


def kind(r):
    o = r['opponent'] or ''
    return 'ai' if o.startswith('script') else 'exploiter' if 'exploit' in o else 'self' if 'self' in o else 'past/fixed'


def score(v):
    return float(np.mean([1 if r['outcome'] > 0 else 0 if r['outcome'] < 0 else .5 for r in v]))


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else 'fgself-302'
    rows = []
    with open(f'runs/{run}/episodes.jsonl') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get('eval'):
                rows.append({k: r.get(k) for k in ('opponent', 'outcome', 'length', 'z', 'scenario', 'time')})
    tot = sum(r['length'] for r in rows)
    c = collections.defaultdict(list)
    for r in rows:
        c[kind(r)].append(r)
    print(len(rows), 'training games')
    print('opponent | games | share of steps | learner\'s score | with a target | starts')
    for k, v in c.items():
        print(f"  {k:10s} | {len(v):5d} | {sum(r['length'] for r in v) / tot:.3f} | {score(v):.3f} | {np.mean([bool(r.get('z')) for r in v]):.2f} | "
              f"{collections.Counter(r.get('scenario') or 'real' for r in v).most_common(4)}")
    jm = [r for r in rows if not r.get('z') and not r.get('scenario') and kind(r) != 'ai']
    print(f"judged mode (real start, no target, against agents): {len(jm)} games, {sum(r['length'] for r in jm) / tot:.3f} of the steps")
    ex = sorted(c['exploiter'], key=lambda r: r['time'])
    n = len(ex) // 4
    print('the learner against its exploiters by quarter of the run:', [round(score(ex[i * n:(i + 1) * n]), 3) for i in range(4)], f'({n} games each)')


if __name__ == '__main__':
    main()
