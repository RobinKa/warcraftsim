"""Stream burst rows into a compact pickle (one pass, line by line)."""
import json, glob, os, pickle, sys
OUT = '/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl'
BURSTS = ['269','271','272','273','274','276','277','281','284','285','286','287','288','290','levers','291','292','293','294','295','296','mined','299','296s','temp','294s','300','soup269']
KEEP = ['opponent','outcome','game_time','length','races','side','race','opponent_race','gold','opponent_gold','orders','prod','opp_prod',
        'eval_key','handicap','hero_pick','shop_bought','merchant_bought','item_uses','hero_deaths','attacks','tp_escapes','left','refused_share',
        'material_lead','spec','time','max_own','spells','buys']
rows = []
for b in BURSTS:
    d = f'runs/burst-{b}'
    cur = json.load(open(d + '/burst.json')).get('current', '?')
    for f in sorted(glob.glob(d + '/episodes*.jsonl')):
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                c = {k: r[k] for k in KEEP if k in r}
                c['burst'] = b
                c['current'] = cur
                rows.append(c)
pickle.dump(rows, open(OUT, 'wb'))
print(len(rows), os.path.getsize(OUT) / 1e6, 'MB')
