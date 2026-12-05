import pickle, collections, math, sys
import numpy as np
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
def short(s): return s.replace('runs/','').replace('/home/tora/warcraftsim/','').replace('fullgame/','').replace('averaged/','').replace('specs/','').replace('.pt','').replace('.json','')
ERA = sys.argv[1].split(',')
def name(cur, burst):
    n = short(cur)
    # a run's current plays with its run's hero rule from burst-291 on (bde9df2)
    if n == 'fgself-291/ema-0000000026968463' : n = '291ema-heropick2'
    return n
games=[]
for r in rows:
    k=r.get('eval_key','')
    if not k.startswith('vs ') or r['burst'] not in ERA: continue
    a=name(r['current'], r['burst']); b=short(k[3:])
    games.append((a,b,sc(r['outcome'])))
players=sorted({g[0] for g in games}|{g[1] for g in games})
idx={p:i for i,p in enumerate(players)}
n=len(players); 
# logistic BT by Newton with small ridge; reference = 291ema-heropick2
ref=idx[sys.argv[2]]
th=np.zeros(n)
for it in range(200):
    g=np.zeros(n); H=np.zeros((n,n))
    for a,b,s in games:
        i,j=idx[a],idx[b]; p=1/(1+math.exp(-(th[i]-th[j])))
        g[i]+=s-p; g[j]-=s-p; w=p*(1-p)
        H[i,i]+=w; H[j,j]+=w; H[i,j]-=w; H[j,i]-=w
    H+=1e-6*np.eye(n)
    # fix ref
    keep=[k for k in range(n) if k!=ref]
    step=np.linalg.solve(H[np.ix_(keep,keep)], g[keep])
    th[keep]+=step
    if np.abs(step).max()<1e-8: break
cov=np.linalg.inv(H[np.ix_(keep,keep)])
cnt=collections.Counter()
for a,b,s in games: cnt[a]+=1; cnt[b]+=1
print('h2h-only Bradley-Terry, Elo relative to', sys.argv[2], '(ties = half), games', len(games))
for k,p in sorted(enumerate(players), key=lambda x:-th[x[0]]):
    se = 0 if k==ref else math.sqrt(cov[keep.index(k),keep.index(k)])
    print(f'{p:48s} {th[k]*173.7:+7.1f} +- {se*173.7:5.1f}  ({cnt[p]} games)')
