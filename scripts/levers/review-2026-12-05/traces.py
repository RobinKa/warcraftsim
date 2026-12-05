import json, glob, pickle, sys, os
BURSTS = ['291','292','293','294','295','296','mined','299','296s','temp','294s','300']
MIN = [1,2,3,4,5,6,7,8,9,10,12,15,18,20]
out=[]
for b in BURSTS:
    for f in sorted(glob.glob(f'runs/burst-{b}/replays/*.trace.json')):
        try:
            t=json.load(open(f))
        except Exception: continue
        steps=t['steps']
        if not steps: continue
        ai = 'built-in AI' in t.get('title','') or 'script:' in t.get('title','')
        names=[s['name'] for s in t['sides']]; players=[str(s['player']) for s in t['sides']]
        rec=dict(burst=b, f=os.path.basename(f), ai=ai, title=t.get('title',''), names=names, players=players, outcome=t.get('outcome'), end=steps[-1]['game_time']/60, snaps={})
        mi=0
        last_equal={} # last time each side had >= other's material
        series=[]
        for s in steps:
            gt=s['game_time']/60
            m=s.get('material',{})
            if len(m)==2:
                series.append((gt, m.get('0',0), m.get('1',0)))
            while mi<len(MIN) and gt>=MIN[mi]:
                rec['snaps'][MIN[mi]]=dict(material=s.get('material'), res=s.get('res'), heroes={k:[(h[0],h[1],h[2]) for h in v] for k,v in s.get('heroes',{}).items()},
                                           value=s.get('value'), upgrades={k:sum(v.values()) for k,v in s.get('upgrades',{}).items()})
                mi+=1
        rec['series']=series[::20]  # every 10 s
        out.append(rec)
        del t, steps
pickle.dump(out, open('/tmp/claude-1000/s/187541336891/scratchpad/fable/traces.pkl','wb'))
print(len(out), sum(1 for r in out if not r['ai']))
