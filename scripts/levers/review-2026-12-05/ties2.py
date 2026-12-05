import pickle, collections, statistics as st
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
SH = ('299','296s','temp','294s','300','mined')
ties=[r for r in rows if r['burst'] in SH and r.get('eval_key','').startswith('vs ') and r['outcome']==0 and r.get('left')]
print('ties with left:', len(ties))
A=[];W=[];seen=[];tw=[];both_dry=0;noworkers=0;gold=[];held=[]
cls=collections.Counter()
for r in ties:
    l=r['left']; s=[l.get('0'),l.get('1')]
    if None in s: continue
    a=[x.get('army',0) for x in s]; w=[x.get('workers',0) for x in s]; se=[x.get('seen',0) for x in s]
    A+=a; W+=w; seen+=se
    g=[r['prod'].get('gold',0), r['opp_prod'].get('gold',0)]; gold+=g
    held+=[r['prod'].get('held',0), r['opp_prod'].get('held',0)]
    if min(g)>=11500: both_dry+=1
    c=('both see nothing' if max(se)==0 else 'one sees' if min(se)==0 else 'both see')
    cls[c]+=1
    cls['army: both<=5' if max(a)<=5 else 'army: one side >=10, other <=5' if (max(a)>=10 and min(a)<=5) else 'army: other']+=1
    cls['workers: both 0' if max(w)==0 else 'workers: one side 0' if min(w)==0 else 'workers: both >0']+=1
n=len(A)//2
print('per side: army median', st.median(A), 'workers median', st.median(W), 'enemy buildings seen median', st.median(seen))
print('gold gathered per side median', st.median(gold), '| both sides >= 11,500 gathered (main mine near empty) in %.2f of ties'%(both_dry/n), '| bank held median', st.median(held))
for k,v in sorted(cls.items()): print(f'  {k}: {v/n:.2f}')
