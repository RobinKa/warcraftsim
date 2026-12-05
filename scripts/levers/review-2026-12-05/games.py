import pickle, collections, math
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
SH = ('299','296s','temp','294s','300','mined')
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
R = {'human':'hu','orc':'or','undead':'un','nightelf':'ne'}
h2h = [r for r in rows if r['burst'] in SH and r.get('eval_key','').startswith('vs ')]
print('h2h games in sharp bursts + mined:', len(h2h))
# matchup table from both seats
cell = collections.defaultdict(list); tie=collections.Counter(); mins=collections.defaultdict(list)
for r in h2h:
    s = sc(r['outcome'])
    cell[(r['race'], r['opponent_race'])].append(s)
    cell[(r['opponent_race'], r['race'])].append(1-s)
    if s==0.5: tie[frozenset((r['race'], r['opponent_race']))]+=1
    mins[frozenset((r['race'], r['opponent_race']))].append(r['game_time']/60)
print('score of row race vs column race (both seats pooled), n per cell')
print('      ' + ' '.join(f'{R[c]:>12s}' for c in R))
for a in R:
    out=[]
    for b in R:
        L=cell[(a,b)]; out.append(f'{sum(L)/len(L):.3f} ({len(L):4d})')
    nm=[x for b in R if b!=a for x in cell[(a,b)]]
    print(f'{R[a]:5s} ' + ' '.join(f'{o:>12s}' for o in out) + f'   non-mirror {sum(nm)/len(nm):.3f}')
print('ties and length by pairing:')
for k,L in sorted(mins.items(), key=lambda x:-len(x[1])):
    L2=sorted(L); print(' ', '-'.join(R[x] for x in k), 'n',len(L),'ties %.3f'%(tie[k]/len(L)), 'median min %.1f'%L2[len(L2)//2], 'share>=15: %.2f'%(sum(1 for x in L if x>=15)/len(L)), 'share>=25: %.2f'%(sum(1 for x in L if x>=25)/len(L)))
print('overall ties %.3f'%(sum(tie.values())/len(h2h)))
# length distribution and decisiveness
bins=[(0,8),(8,12),(12,15),(15,20),(20,25),(25,30),(30,39.5),(39.5,99)]
print('length bin: share of games, ties')
for lo,hi in bins:
    L=[r for r in h2h if lo<=r['game_time']/60<hi]
    print(f'  {lo}-{hi} min: {len(L)/len(h2h):.3f}  ties {sum(1 for r in L if r["outcome"]==0)/max(1,len(L)):.2f}')
