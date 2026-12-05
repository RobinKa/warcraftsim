import pickle, collections, math
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
# side distribution in vs rows
c=collections.Counter(); s=collections.defaultdict(list)
for r in rows:
    if not r.get('eval_key','').startswith('vs '): continue
    c[(r['burst'] in ('299','296s','temp','294s','300','mined'), r['side'])]+=1
    s[(r['burst'], r['side'])].append(sc(r['outcome']))
print(c)
for k in sorted(s):
    if k[0] in ('299','296s','temp','294s','300','mined','levers'):
        L=s[k]; m=sum(L)/len(L); print(k, len(L), round(m,3), '+-', round(math.sqrt(m*(1-m)/len(L)),3))
# pooled by side over all vs rows
t=collections.defaultdict(list)
for k,L in s.items(): t[k[1]]+=L
for k,L in t.items(): m=sum(L)/len(L); print('all vs rows side',k,len(L),round(m,4),'+-',round(math.sqrt(.25/len(L)),4))
