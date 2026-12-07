"""The handicap rung by week: is the "no transfer" reading (rungs.py) an artifact of when each policy's AI games were
played (the harness's rules changed between November and December)? From the ratings cache (READ ONLY).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/rungs_time.py
"""
import collections, datetime, json
import numpy as np

SEL = ('fgself-236 avg swa-43-53', 'fgself-252 avg swa-17-27', 'fgself-250 avg', 'soup', 'fgself-267 avg ema',
       'fgself-269 avg ema', 'spec avg 291ema-heropick2', 'fgself-291 avg ema', 'spec avg 269ema-heropick')


def week(bucket):  # the cache's bucket is the hour since 1970
    d = datetime.datetime.fromtimestamp(int(bucket) * 3600)
    return (d - datetime.timedelta(days=d.weekday())).strftime('%m-%d')


def main():
    c = json.load(open('runs/.ratings-cache-v11.json'))
    rec = collections.defaultdict(lambda: np.zeros(3))
    for k, w in c['pairs'].items():
        a, b, bu = k.split('\t')
        for x, y, ww in ((a, b, w), (b, a, (w[1], w[0], w[2]))):
            if y in ('insane AI', 'insane AI vs -25%') and 'insane' not in x:
                rec[(x, y, week(bu))] += np.array(ww, float)
    weeks = sorted({k[2] for k in rec}, key=lambda s: (s[:2] != '10', s))
    for rung in ('insane AI vs -25%', 'insane AI'):
        print(rung + ': policy | by week (Monday): score (games)')
        for n in sorted({k[0] for k in rec}):
            if not any(n.startswith(s) for s in SEL) or sum(rec[(n, rung, w)].sum() for w in weeks) < 150:
                continue
            parts = [f'{w}: {(v[0] + v[2] / 2) / v.sum():.3f} ({int(v.sum())})' for w in weeks for v in [rec[(n, rung, w)]] if v.sum() >= 25]
            print(f'  {n[:40]:40s} | ' + ' | '.join(parts))


if __name__ == '__main__':
    main()
