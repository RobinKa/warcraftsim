"""Stream the bursts' episode rows into one compact pickle (one pass, line by line; read-only on runs/).

    nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/load.py

Every later script of this folder reads the cache it writes (CACHE below: a scratch folder, not in the repo).
"""
import glob, json, os, pickle, sys

CACHE = os.environ.get('IDEAS_CACHE', '/tmp/claude-1000/s/187541336891/scratchpad/ideas')
OUT = CACHE + '/rows.pkl'
# bursts since 269's EMA became the base (10 layers); the sharp ones (control only) are marked in common.py
BURSTS = ['269', '271', '272', '273', '274', '276', '277', '281', '284', '285', '286', '287', '288', '290', 'levers',
          '291', '292', '293', '294', '295', '296', 'mined', '299', '296s', 'temp', '294s', '300', '301', '302', 'aa',
          'r1s', '299b', '303']
DROP = {'refused_ctx', 'wall_seconds', 'step_game_ms', 'step_wall_ms', 'worker', 'host', 'version', 'episode',
        'slot_difficulty', 'buy_classes_masked', 'toggles_masked'}


def main():
    rows = []
    for b in BURSTS:
        d = f'runs/burst-{b}'
        if not os.path.isdir(d):
            continue
        meta = json.load(open(d + '/burst.json'))
        cur = meta.get('current', '?')
        for f in sorted(glob.glob(d + '/episodes*.jsonl')):
            with open(f) as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    c = {k: v for k, v in r.items() if k not in DROP}
                    c['burst'] = b
                    c['current'] = cur
                    rows.append(c)
        print(b, len(rows), file=sys.stderr)
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump(rows, open(OUT, 'wb'))
    print(len(rows), 'rows', round(os.path.getsize(OUT) / 1e6), 'MB ->', OUT)


if __name__ == '__main__':
    main()
