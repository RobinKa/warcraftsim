import pickle, collections, math
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
SH = ('299','296s','temp','294s','300','mined','291','292','293','294','295','296')
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
def sides():
    for r in rows:
        if r['burst'] not in SH or not r.get('eval_key','').startswith('vs '): continue
        m=r['game_time']/60
        if r['race']=='orc': yield r['prod'], r['opponent_race'], sc(r['outcome']), m
        if r['opponent_race']=='orc': yield r['opp_prod'], r['race'], 1-sc(r['outcome']), m
MINLEN=10
by=collections.defaultdict(list); cnt=collections.defaultdict(list)
for p,opp,s,m in sides():
    if m<MINLEN: continue
    fi=p.get('first',{}); tr=p.get('trained',{})
    h=fi.get('ohun'); g=fi.get('ogru')
    b='never' if h is None else '<3.5' if h<210 else '3.5-5' if h<300 else '5-7' if h<420 else '7-10' if h<600 else '10+'
    by[(opp,b)].append(s); cnt[(opp,b)].append(tr.get('ogru',0))
    ng=tr.get('ogru',0)
    by[(opp,'grunts@',('0-2' if ng<=2 else '3-5' if ng<=5 else '6-9' if ng<=9 else '10+'))].append(s)
print('orc sides in h2h games of >=%d min: first headhunter (min) -> score, mean grunts trained'%MINLEN)
for opp in ('human','orc','undead','nightelf'):
    for b in ('<3.5','3.5-5','5-7','7-10','10+','never'):
        L=by.get((opp,b),[])
        if not L: continue
        mu=sum(L)/len(L); print(f'  vs {opp:8s} first hh {b:6s} n {len(L):4d} score {mu:.3f} +- {math.sqrt(max(mu*(1-mu),1e-9)/len(L)):.3f}  grunts {sum(cnt[(opp,b)])/len(L):.1f}')
    for b in ('0-2','3-5','6-9','10+'):
        L=by.get((opp,'grunts@',b),[])
        if not L: continue
        mu=sum(L)/len(L); print(f'  vs {opp:8s} grunts {b:5s} n {len(L):4d} score {mu:.3f} +- {math.sqrt(max(mu*(1-mu),1e-9)/len(L)):.3f}')
