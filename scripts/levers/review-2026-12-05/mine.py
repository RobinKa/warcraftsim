import pickle, collections, math
S=pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/sides.pkl','rb'))
print('sides', len(S))
g=sorted(s['gold'] for s in S)
print('gold gathered: max', g[-1], 'p99', g[int(.99*len(g))], 'p95', g[int(.95*len(g))])
for lo,hi in ((0,15),(15,20),(20,25),(25,30),(30,39.5),(39.5,99)):
    L=[s for s in S if lo<=s['minutes']<hi]
    if not L: continue
    ex=sum(1 for s in L if s['gold']>=12000)/len(L)
    print(f'{lo}-{hi} min: sides {len(L)} gold mean {sum(s["gold"] for s in L)/len(L):.0f} share>=12000 {ex:.2f} share>=11000 {sum(1 for s in L if s["gold"]>=11000)/len(L):.2f} expanded {sum(1 for s in L if s["exp"]>0)/len(L):.4f} held(bank) mean {sum(s["held"] for s in L)/len(L):.0f}')
# decided games >=25 min: does the side with more gold gathered win? and sides that expanded
L=[s for s in S if s['minutes']>=25 and s['won']!=0]
more=[s for s in L if s['gold']>s['o']['gold']*1.05]
print('decided games >=25 min: sides with >5%% more gold gathered: n %d won %.2f'%(len(more), sum(1 for s in more if s['won']>0)/max(1,len(more))))
E=[s for s in S if s['exp']>0]
print('sides that expanded:', len(E), 'score', sum((s['won']+1)/2 for s in E)/max(1,len(E)), collections.Counter(s['race'] for s in E), 'median min', sorted(s['minutes'] for s in E)[len(E)//2] if E else None)
# by race: minute at which 12,000 would be reached at the observed gold rate (games >= 15 min)
for race in ('human','orc','undead','nightelf'):
    L=[s for s in S if s['race']==race and 15<=s['minutes']<24]
    r=sum(s['gold']/s['minutes'] for s in L)/len(L)
    print(race, 'gold/min in 15-24 min games %.0f -> 12,500 mined at minute %.1f'%(r, 12500/r))
# long-game outcome by race pairing: share of ties among games reaching 30 min
