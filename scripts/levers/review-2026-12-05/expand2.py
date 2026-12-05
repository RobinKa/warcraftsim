import json, collections, math, pickle
HALLS={'human':('htow',),'orc':('ogre',),'undead':('unpl','ugol'),'nightelf':('etol','egol')}
def exp_time(race,p):
    fi=p.get('first',{}) or {}
    t=[fi[k] for k in HALLS[race] if k in fi]
    return min(t)/60 if t else None
c=collections.Counter(); sc=collections.defaultdict(list)
for run in ['fgself-296','fgself-299','fgself-300']:
    for l in open(f'runs/{run}/episodes.jsonl'):
        r=json.loads(l)
        if r.get('eval') or r.get('scenario') or r['opponent'].startswith('script'): continue
        if r['game_time']/60<22: continue
        p=r.get('prod') or {}
        if 'first' not in p: continue
        t=exp_time(r['race'],p)
        z='target' if r.get('z') else 'free'
        key=(z, 'expansions>0' if p.get('expansions',0)>0 else 'expansions=0', 'hall in first' if t is not None else 'no hall in first', 'halls_home=%d'%p.get('halls_home',0))
        c[key]+=1; sc[key].append(1.0 if r['outcome']>0 else 0.0 if r['outcome']<0 else 0.5)
print('training (real start, agent games >=22 min), learner side:')
for k,v in sorted(c.items()): print('  ',k,v,'score %.2f'%(sum(sc[k])/len(sc[k])))
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
c=collections.Counter(); sc=collections.defaultdict(list)
for r in rows:
    if r['burst'] not in ('299','296s','temp','294s','300','mined') or not r.get('eval_key','').startswith('vs '): continue
    if r['game_time']/60<22: continue
    for race,p,s in ((r['race'],r['prod'],r['outcome']),(r['opponent_race'],r['opp_prod'],-r['outcome'])):
        t=exp_time(race,p)
        key=('expansions>0' if p.get('expansions',0)>0 else 'expansions=0', 'hall in first' if t is not None else 'no hall in first', 'halls_home=%d'%p.get('halls_home',0))
        c[key]+=1; sc[key].append((s+1)/2)
print('judged h2h games >=22 min, both sides:')
for k,v in sorted(c.items()): print('  ',k,v,'score %.2f'%(sum(sc[k])/len(sc[k])))
