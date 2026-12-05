import pickle, collections, math, json
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
SH = ('299','296s','temp','294s','300','mined')
R = {'human':'hu','orc':'or','undead':'un','nightelf':'ne'}
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
ties=[r for r in rows if r['burst'] in SH and r.get('eval_key','').startswith('vs ') and r['outcome']==0]
print('ties', len(ties))
print('example left:', json.dumps(ties[0].get('left'))[:600])
ml=[abs(r.get('material_lead',0)) for r in ties]
ml.sort(); print('abs material_lead in ties: quartiles', ml[len(ml)//4], ml[len(ml)//2], ml[3*len(ml)//4])
# who is ahead in ties: undead side?
c=collections.Counter(); lead=[]
for r in ties:
    a,b=r['race'],r['opponent_race']
    p,q=r['prod'],r['opp_prod']
    c[(R[a],R[b])]+=1
    # material lead sign relative to undead side when exactly one undead
    if (a=='undead')!=(b=='undead'):
        l=r.get('material_lead',0); lead.append(l if a=='undead' else -l)
print(c.most_common(12))
print('ties with one undead side: n %d, undead ahead in material in %.2f, mean lead (undead view) %.2f'%(len(lead), sum(1 for x in lead if x>0)/len(lead), sum(lead)/len(lead)))
# tied-game profile vs decided long games for un-or and un-ne
def prof(L, who):
    out=collections.defaultdict(list)
    for r in L:
        for race,p in ((r['race'],r['prod']),(r['opponent_race'],r['opp_prod'])):
            tr=p.get('trained',{}); bu=p.get('built',{})
            out[race+':towers'].append(sum(bu.get(k,0) for k in ('uzg2','uzg1','owtw','etrp','hwtw','hgtw','hatw','hctw')))
            out[race+':siege'].append(sum(tr.get(k,0) for k in ('umtw','ocat','ebal','hmtm','hmtt','ufro','echm','otbr','hgyr','hgry','ewsp' if 0 else 'edry')))
            out[race+':maxfood'].append(p.get('max_food',0))
            out[race+':exp'].append(1 if p.get('expansions',0)>0 else 0)
            out[race+':gold'].append(p.get('gold',0))
    print(who, {k: round(sum(v)/len(v),2) for k,v in sorted(out.items())})
prof([r for r in ties if {r['race'],r['opponent_race']}=={'undead','orc'}], 'ties un-or')
prof([r for r in ties if {r['race'],r['opponent_race']}=={'undead','nightelf'}], 'ties un-ne')
prof([r for r in ties if r['race']==r['opponent_race']=='undead'], 'ties un-un')
# vs insane
print()
ai=[r for r in rows if r['burst'] in SH and r['opponent']=='script:ai-insane (real)']
print('vs untaxed insane (control + forks, sharp bursts):', len(ai), 'score %.3f'%(sum(sc(r['outcome']) for r in ai)/len(ai)))
print('by own race x length: score (n)')
for race in R:
    out=[]
    for lo,hi in ((0,12),(12,15),(15,20),(20,25),(25,99)):
        L=[sc(r['outcome']) for r in ai if r['race']==race and lo<=r['game_time']/60<hi]
        out.append(f'{lo}-{hi}: {sum(L)/max(1,len(L)):.2f} ({len(L)})')
    L=[sc(r['outcome']) for r in ai if r['race']==race]
    print(' ', R[race], f'all {sum(L)/len(L):.3f} ({len(L)})', ' | '.join(out))
print('by AI race:')
for race in R:
    L=[sc(r['outcome']) for r in ai if r['opponent_race']==race]
    Lg=[r['game_time']/60 for r in ai if r['opponent_race']==race]
    print(' ', R[race], f'{sum(L)/len(L):.3f} ({len(L)}) share>=15min {sum(1 for x in Lg if x>=15)/len(Lg):.2f}')
print('own race x AI race:')
for a in R:
    print(' ', R[a], ' '.join(f'{R[b]} {sum(sc(r["outcome"]) for r in ai if r["race"]==a and r["opponent_race"]==b)/max(1,sum(1 for r in ai if r["race"]==a and r["opponent_race"]==b)):.2f}({sum(1 for r in ai if r["race"]==a and r["opponent_race"]==b)})' for b in R))
for h in (25,50):
    L=[r for r in rows if r['burst'] in SH and r.get('handicap')==h]
    print(f'rung -{h}%:', len(L), 'score %.3f'%(sum(sc(r['outcome']) for r in L)/max(1,len(L))), {R[a]: round(sum(sc(r['outcome']) for r in L if r['race']==a)/max(1,sum(1 for r in L if r['race']==a)),2) for a in R})
# win/loss profile vs insane
W=[r for r in ai if r['outcome']>0]; Lo=[r for r in ai if r['outcome']<0]
def mm(L,f): return sum(f(r) for r in L)/max(1,len(L))
print('wins',len(W),'losses',len(Lo),'ties',len(ai)-len(W)-len(Lo))
for nm,f in (('minutes',lambda r:r['game_time']/60),('own research',lambda r:sum(r['prod'].get('research',{}).values())),('AI research',lambda r:sum(r['opp_prod'].get('research',{}).values())),
             ('own heroes',lambda r:r['prod'].get('heroes',0)),('AI heroes',lambda r:r['opp_prod'].get('heroes',0)),('own creeps',lambda r:r['prod'].get('creeps',0)),('AI creeps',lambda r:r['opp_prod'].get('creeps',0)),
             ('own gold/min',lambda r:r['prod'].get('gold',0)/(r['game_time']/60)),('AI gold/min',lambda r:r['opp_prod'].get('gold',0)/(r['game_time']/60)),('own exp',lambda r:r['prod'].get('expansions',0)),('AI exp',lambda r:r['opp_prod'].get('expansions',0)),
             ('own workers trained',lambda r:r['prod'].get('workers',0)),('own maxfood',lambda r:r['prod'].get('max_food',0)),('AI maxfood',lambda r:r['opp_prod'].get('max_food',0))):
    print(f'  {nm:20s} wins {mm(W,f):8.2f}  losses {mm(Lo,f):8.2f}')
