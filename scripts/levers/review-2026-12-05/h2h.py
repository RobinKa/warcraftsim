import pickle, collections, math
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
def short(s): return s.replace('runs/','').replace('/home/tora/warcraftsim/','').replace('fullgame/','').replace('averaged/','').replace('specs/','')
by = collections.defaultdict(list)
for r in rows:
    k = r.get('eval_key','')
    if not k.startswith('vs '): continue
    by[(r['burst'], short(r['current']), short(k[3:]))].append(r)
print('burst | current | vs | n | score | naive SE | stratified SE | ties')
for (b,cur,vs),L in by.items():
    n=len(L); s=[sc(r['outcome']) for r in L]; m=sum(s)/n
    naive = math.sqrt(sum((x-m)**2 for x in s)/(n-1)/n) if n>1 else 0
    # stratified by (race, opp race)
    cells = collections.defaultdict(list)
    for r,x in zip(L,s): cells[(r['race'],r['opponent_race'])].append(x)
    var=0
    for c,xs in cells.items():
        k=len(xs)
        if k>1:
            mu=sum(xs)/k; v=sum((x-mu)**2 for x in xs)/(k-1)
            var += (k/n)**2 * v/k
    ties=sum(1 for x in s if x==0.5)/n
    print(f'{b:8s} | {cur[:42]:42s} | {vs[:40]:40s} | {n:5d} | {m:.3f} | {naive:.3f} | {math.sqrt(var):.3f} | {ties:.3f}')
