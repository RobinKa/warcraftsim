import json, collections, math, sys
R = {'human':'hu','orc':'or','undead':'un','nightelf':'ne'}
by=collections.defaultdict(list); tx=collections.defaultdict(list); n=0; notax=0; kinds=collections.Counter()
free=collections.defaultdict(list)
for run in ('fgself-299','fgself-300','fgself-296'):
    for l in open(f'runs/{run}/episodes.jsonl'):
        r=json.loads(l)
        if r.get('eval'): continue
        o=r['opponent']
        if o.startswith('script'): continue
        k=o.split(':')[0]
        n+=1
        t=r.get('balance_tax')
        if t is None: notax+=1; kinds[k+' untaxed']+=1
        else: kinds[k+' taxed']+=1
        s=1.0 if r['outcome']>0 else 0.0 if r['outcome']<0 else 0.5
        key=(r['race'],r['opponent_race'])
        if t is not None:
            by[key].append(s); tx[key].append(t)
        else:
            free[key].append(s)
print('agent-game rows', n, 'without balance_tax', notax, dict(kinds))
print('training agent games WITH a tax: row race vs opp race: n, mean tax in the row, score of the row side | untaxed training rows: n, score')
for a in R:
    for b in R:
        L=by[(a,b)]; T=tx[(a,b)]; F=free[(a,b)]
        if not L: continue
        print(f'  {R[a]} vs {R[b]}: n {len(L):4d} tax {sum(T)/len(T):+.3f} (abs {sum(abs(x) for x in T)/len(T):.3f}) score {sum(L)/len(L):.3f} | untaxed n {len(F):4d} score {sum(F)/max(1,len(F)):.3f}')
