import pickle, collections, math
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
SH = ('299','296s','temp','294s','300','mined')
R = {'human':'hu','orc':'or','undead':'un','nightelf':'ne'}
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
cell=collections.defaultdict(list)
for r in rows:
    if r['burst'] in SH and r.get('eval_key','').startswith('vs '):
        cell[(r['race'],r['opponent_race'])].append((sc(r['outcome']), r['game_time']/60))
tot_min=sum(m for L in cell.values() for _,m in L); tot_n=sum(len(L) for L in cell.values())
print('ordered cell (current race vs control race): n, mean score, var of score, mean minutes, share of minutes, variance share')
vs=0; out=[]
for k,L in cell.items():
    n=len(L); mu=sum(s for s,_ in L)/n; var=sum((s-mu)**2 for s,_ in L)/n; mm=sum(m for _,m in L)/n
    out.append((k,n,mu,var,mm)); vs+=var*n
for k,n,mu,var,mm in sorted(out, key=lambda x:-x[4]):
    print(f'  {R[k[0]]}-{R[k[1]]}: n {n:4d} score {mu:.3f} var {var:.3f} minutes {mm:5.1f} share of minutes {n*mm/tot_min:.3f} share of variance {var*n/vs:.3f}')
und=[x for x in out if 'undead' in x[0] and set(x[0])!={'undead','human'}]
print('cells un-or, un-ne, un-un (both orders): share of games %.3f, share of minutes %.3f'%(sum(x[1] for x in und)/tot_n, sum(x[1]*x[4] for x in und)/tot_min))
print('mean minutes per h2h game %.1f'%(tot_min/tot_n))
