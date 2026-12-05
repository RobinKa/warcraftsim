import pickle, collections, math, statistics as st
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
SH = ('299','296s','temp','294s','300','mined')
R = {'human':'hu','orc':'or','undead':'un','nightelf':'ne'}
T2 = {'human':('hkee','hcas'),'orc':('ostr','ofrt'),'undead':('unp1','unp2'),'nightelf':('etoa','etoe')}
T3 = {'human':'hcas','orc':'ofrt','undead':'unp2','nightelf':'etoe'}
WORK = {'hpea','opeo','uaco','ewsp'}
HALL = {'htow','hkee','hcas','ogre','ostr','ofrt','unpl','unp1','unp2','etol','etoa','etoe'}
TOWER = {'hwtw','hgtw','hatw','hctw','owtw','uzg1','uzg2','etrp'}
def side_feats(race, p, minutes, won):
    tr=p.get('trained',{}); bu=p.get('built',{}); fi=p.get('first',{}); rs=p.get('research',{})
    army={k:v for k,v in tr.items() if k not in WORK and not k[0].isupper()}
    na=sum(army.values())
    top=max(army.items(), key=lambda x:x[1]) if army else ('-',0)
    t2=[fi[k] for k in T2[race] if k in fi]
    heroes=[k for k in tr if k[0].isupper()]
    fh=[fi[k] for k in heroes if k in fi]
    return dict(race=race, won=won, minutes=minutes, workers=p.get('workers',0), heroes=p.get('heroes',0), army=na, kinds=sum(1 for v in army.values() if v>=3),
                top=top[0], topshare=(top[1]/na if na else 0), tier2=bool(t2), t2time=(min(t2)/60 if t2 else None), tier3=T3[race] in fi,
                research=sum(rs.values()), creeps=p.get('creeps',0), exp=p.get('expansions',0), towers=sum(v for k,v in bu.items() if k in TOWER),
                gold=p.get('gold',0), lumber=p.get('lumber',0), maxfood=p.get('max_food',0), fhero=(min(fh) if fh else None), kills=p.get('kills',0), lost=p.get('lost',0),
                held=p.get('held',0))
S=[]
for r in rows:
    if r['burst'] not in SH or not r.get('eval_key','').startswith('vs '): continue
    m=r['game_time']/60; o=r['outcome']
    a=side_feats(r['race'], r['prod'], m, o); a['opp']=r['opponent_race']
    b=side_feats(r['opponent_race'], r['opp_prod'], m, -o); b['opp']=r['race']
    a['o']=b; b['o']=a
    S+= [a,b]
pickle.dump(S, open('/tmp/claude-1000/s/187541336891/scratchpad/fable/sides.pkl','wb'))
def med(L): 
    L=[x for x in L if x is not None]
    return st.median(L) if L else float('nan')
def mean(L):
    L=[x for x in L if x is not None]
    return sum(L)/len(L) if L else float('nan')
print('per race (all h2h sides): n | tier2 % | tier3 % | 2+ heroes % | army kinds>=3units | top unit, share | research | workers | creeps | exp>0 % | towers | gold/min | lumber/min | first hero s | t2 time min')
for race in R:
    L=[s for s in S if s['race']==race]
    tops=collections.Counter(s['top'] for s in L)
    print(R[race], len(L), '| %.0f'%(100*mean([s['tier2'] for s in L])), '| %.0f'%(100*mean([s['tier3'] for s in L])), '| %.0f'%(100*mean([s['heroes']>=2 for s in L])),
          '| %.2f'%mean([s['kinds'] for s in L]), '|', tops.most_common(2), '%.2f'%mean([s['topshare'] for s in L]), '| %.2f'%mean([s['research'] for s in L]),
          '| %.1f'%mean([s['workers'] for s in L]), '| %.2f'%mean([s['creeps'] for s in L]), '| %.1f'%(100*mean([s['exp']>0 for s in L])), '| %.1f'%mean([s['towers'] for s in L]),
          '| %.0f'%mean([s['gold']/s['minutes'] for s in L]), '| %.0f'%mean([s['lumber']/s['minutes'] for s in L]), '| %.0f'%med([s['fhero'] for s in L]), '| %.1f'%med([s['t2time'] for s in L]))
print()
print('decided games, winner vs loser by matchup: n | minutes | tier2 W/L | heroes>=2 W/L | research W/L | workers W/L | creeps W/L | kinds W/L | towers W/L | gold/min W/L | lumber/min W/L | maxfood W/L')
for a in R:
    for b in R:
        W=[s for s in S if s['race']==a and s['opp']==b and s['won']>0]
        Lo=[s for s in S if s['race']==a and s['opp']==b and s['won']<0]
        if len(W)<15 or len(Lo)<15: 
            print(R[a],'vs',R[b],'W',len(W),'L',len(Lo)); continue
        f=lambda key,fn=mean: '%.2f/%.2f'%(fn([s[key] for s in W]), fn([s[key] for s in Lo]))
        g=lambda key: '%.0f/%.0f'%(mean([s[key]/s['minutes'] for s in W]), mean([s[key]/s['minutes'] for s in Lo]))
        print(R[a],'vs',R[b],'W',len(W),'L',len(Lo),'| min %.1f/%.1f'%(med([s['minutes'] for s in W]),med([s['minutes'] for s in Lo])),'|',f('tier2'),'|', '%.2f/%.2f'%(mean([s['heroes']>=2 for s in W]),mean([s['heroes']>=2 for s in Lo])),'|',f('research'),'|',f('workers'),'|',f('creeps'),'|',f('kinds'),'|',f('towers'),'|',g('gold'),'|',g('lumber'),'|',f('maxfood'))
