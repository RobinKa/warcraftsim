import json, collections, math, glob
HALLS={'human':('htow',),'orc':('ogre',),'undead':('unpl','ugol'),'nightelf':('etol','egol')}
def exp_time(race,p):
    fi=p.get('first',{}) or {}
    t=[fi[k] for k in HALLS[race] if k in fi]
    return min(t)/60 if t else None
by=collections.defaultdict(list)
runs=['fgself-293','fgself-294','fgself-295','fgself-296','fgself-299','fgself-300']
n=0
for run in runs:
    for fn in (f'runs/{run}/episodes.jsonl',):
        try: fh=open(fn)
        except Exception: continue
        for l in fh:
            r=json.loads(l)
            if r.get('eval') or r.get('scenario'): continue   # real starts only
            o=r['opponent']
            kind='AI' if o.startswith('script') else 'agent'
            m=r['game_time']/60
            if m<22: continue
            s=1.0 if r['outcome']>0 else 0.0 if r['outcome']<0 else 0.5
            p=r.get('prod') or {}
            if 'first' not in p: continue
            n+=1
            t=exp_time(r['race'],p)
            ex=p.get('expansions',0)
            b='no expansion' if (t is None and not ex) else ('hall done <12 min' if t is not None and t<12 else 'hall done 12-17' if t is not None and t<17 else 'hall done 17+' if t is not None else 'expansion, time unknown')
            z='target' if r.get('z') else 'free'
            by[(kind,z,b)].append(s)
            # opponent side in agent games
            q=r.get('opp_prod') or {}
            if kind=='agent' and 'first' in q:
                t2=exp_time(r['opponent_race'],q); ex2=q.get('expansions',0)
                b2='no expansion' if (t2 is None and not ex2) else ('hall done <12 min' if t2 is not None and t2<12 else 'hall done 12-17' if t2 is not None and t2<17 else 'hall done 17+' if t2 is not None else 'expansion, time unknown')
                by[(kind,'opp side',b2)].append(1-s)
print('training rows, real starts, games of 22+ min:', n)
for k in sorted(by):
    L=by[k]; mu=sum(L)/len(L)
    print(f'  {k[0]:5s} {k[1]:8s} {k[2]:24s} n {len(L):5d} score {mu:.3f} +- {math.sqrt(max(mu*(1-mu),1e-9)/len(L)):.3f}')
