import json, collections, sys
def kind(o):
    if o.startswith('script:ai'): return 'AI'
    if o=='self': return 'self'
    if o.startswith('exploiter'): return 'exploiter'
    if o.startswith('past'): return 'past'
    if o.startswith('league') or o.startswith('fixed') or o.startswith('add'): return 'fixed'
    return o.split(':')[0]
for run in sys.argv[1:]:
    c=collections.Counter(); steps=collections.Counter(); wins=collections.defaultdict(list); tot=0; totsteps=0
    judged=0; judged_steps=0; gt=collections.defaultdict(list)
    for l in open(f'runs/{run}/episodes.jsonl'):
        r=json.loads(l)
        if r.get('eval'): continue
        k=kind(r['opponent']); sc=r.get('scenario') or 'real start'
        if k=='AI' and '(real' in r['opponent']: k='AI real-map'
        z='target' if r.get('z') else 'free'
        key=(k,sc,z)
        c[key]+=1; steps[key]+=r['length']; tot+=1; totsteps+=r['length']
        wins[key].append(1.0 if r['outcome']>0 else 0.0 if r['outcome']<0 else 0.5)
        gt[key].append(r['game_time']/60)
    print(run,'training rows',tot,'steps',totsteps)
    print(f'{"opponent":12s} {"scenario":11s} {"z":7s} rows% steps%  score  mean game-min(row)')
    for key,n in sorted(c.items(), key=lambda x:-steps[x[0]]):
        if n<30: continue
        w=wins[key]; print(f'{key[0]:12s} {key[1]:11s} {key[2]:7s} {100*n/tot:5.1f} {100*steps[key]/totsteps:5.1f}  {sum(w)/len(w):.2f}  {sum(gt[key])/len(gt[key]):.1f}')
    # marginals
    for dim,name in ((0,'opponent'),(1,'scenario'),(2,'target')):
        m=collections.Counter()
        for key,n in steps.items(): m[key[dim]]+=n
        print(name, {k: round(100*v/totsteps,1) for k,v in m.most_common()})
    j=sum(v for k,v in steps.items() if k[1]=='real start' and k[2]=='free')
    ja=sum(v for k,v in steps.items() if k[1]=='real start' and k[2]=='free' and k[0]!='AI' and k[0]!='AI real-map')
    print('judged-mode share of steps (real start, no target): %.1f%%; of which vs agents %.1f%%' % (100*j/totsteps, 100*ja/totsteps))
