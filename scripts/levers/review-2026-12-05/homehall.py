import pickle, collections, statistics as st
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
HALLS={'human':('htow',),'orc':('ogre',),'undead':('unpl',),'nightelf':('etol',)}
tot=collections.Counter(); hh=collections.Counter(); times=collections.defaultdict(list); bylen=collections.defaultdict(lambda:[0,0]); sc=collections.defaultdict(list)
for r in rows:
    if r['burst'] not in ('299','296s','temp','294s','300','mined') or not r.get('eval_key','').startswith('vs '): continue
    m=r['game_time']/60
    for race,p,s in ((r['race'],r['prod'],r['outcome']),(r['opponent_race'],r['opp_prod'],-r['outcome'])):
        tot[race]+=1
        b='<15' if m<15 else '15-22' if m<22 else '22-30' if m<30 else '30+'
        bylen[b][1]+=1
        if p.get('halls_home',0)>=1:
            hh[race]+=1; bylen[b][0]+=1
            fi=p.get('first',{})
            t=[fi[k] for k in HALLS[race] if k in fi]
            if t: times[race].append(min(t)/60)
            sc[b+' home hall'].append((s+1)/2)
        else: sc[b+' none'].append((s+1)/2)
for race in tot:
    L=sorted(times[race])
    print(race, 'sides', tot[race], 'with a second hall at home %.3f'%(hh[race]/tot[race]), 'completed at median min %.1f (quartiles %.1f-%.1f)'%(st.median(L), L[len(L)//4], L[3*len(L)//4]) if L else '')
for b,(a,n) in bylen.items(): print(b, 'share with a home hall %.3f (n %d)'%(a/n, n), 'score with %.2f / without %.2f'%(sum(sc[b+' home hall'])/max(1,len(sc[b+' home hall'])), sum(sc[b+' none'])/max(1,len(sc[b+' none']))))
