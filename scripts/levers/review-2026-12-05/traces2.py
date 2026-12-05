import pickle, math, statistics as st, collections
T=pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/traces.pkl','rb'))
H=[r for r in T if not r['ai'] and r['outcome']]
dec=[r for r in H if abs(r['outcome'].get('0',0))==1]
print('h2h traces', len(H), 'decided', len(dec), 'ties', len(H)-len(dec))
def auc(pairs):
    # pairs: (score, label)
    pos=[s for s,l in pairs if l]; neg=[s for s,l in pairs if not l]
    if not pos or not neg: return float('nan')
    c=0
    for p in pos:
        for n in neg:
            c+= 1 if p>n else 0.5 if p==n else 0
    return c/(len(pos)*len(neg))
print('minute | n (games still running) | AUC material diff | AUC value diff | AUC hero-level diff | side ahead in material wins | side ahead in value wins')
for m in (2,3,4,5,6,7,8,10,12,15):
    pm=[];pv=[];ph=[]; am=[];av=[]
    for r in dec:
        s=r['snaps'].get(m)
        if not s or not s.get('material') or len(s['material'])<2: continue
        w0 = r['outcome']['0']>0
        md=s['material']['0']-s['material']['1']; pm.append((md,w0))
        if md!=0: am.append((md>0)==w0)
        v=s.get('value') or {}
        if '0' in v and '1' in v:
            vd=v['0']-v['1']; pv.append((vd,w0)); av.append((vd>0)==w0)
        h=s.get('heroes',{})
        hd=sum(x[1] for x in h.get('0',[]))-sum(x[1] for x in h.get('1',[])); ph.append((hd,w0))
    print(f'{m:3d} | {len(pm):3d} | {auc(pm):.3f} | {auc(pv):.3f} ({len(pv)}) | {auc(ph):.3f} | {sum(am)/max(1,len(am)):.2f} | {sum(av)/max(1,len(av)):.2f}')
# lead taken for good
lt=[]
for r in dec:
    w='0' if r['outcome']['0']>0 else '1'
    last=0
    for gt,m0,m1 in r['series']:
        mw,ml=(m0,m1) if w=='0' else (m1,m0)
        if ml>=mw: last=gt
    lt.append((last, r['end']))
L=sorted(x[0] for x in lt); E=sorted(x[1] for x in lt)
q=lambda L,p: L[int(p*(len(L)-1))]
print('lead taken for good (min): quartiles', round(q(L,.25),1), round(q(L,.5),1), round(q(L,.75),1), '| game end quartiles', round(q(E,.25),1), round(q(E,.5),1), round(q(E,.75),1))
print('share with lead taken before minute 6: %.2f, 8: %.2f, 10: %.2f'%(sum(1 for x in L if x<6)/len(L), sum(1 for x in L if x<8)/len(L), sum(1 for x in L if x<10)/len(L)))
# first big material loss: which side first loses >=300 material within 30 s, and does it lose the game?
fl=[]
for r in dec:
    ser=r['series']
    done=False
    for i in range(3,len(ser)):
        d0=ser[i-3][1]-ser[i][1]; d1=ser[i-3][2]-ser[i][2]
        if max(d0,d1)>=300 and ser[i][0]>2:
            first='0' if d0>d1 else '1'
            fl.append((ser[i][0], (r['outcome'][first]<0)))
            break
if fl:
    t=sorted(x[0] for x in fl)
    print('first 300+ material loss in 30 s: median minute %.1f; the side taking it loses the game in %.2f of %d'%(t[len(t)//2], sum(1 for x in fl if x[1])/len(fl), len(fl)))
# value calibration: mean value of eventual winners/losers by minute (h2h)
print('value by minute: winners mean, losers mean')
for m in (1,2,4,6,8,10,12):
    w=[];l=[]
    for r in dec:
        s=r['snaps'].get(m)
        if not s: continue
        v=s.get('value') or {}
        for k in ('0','1'):
            if k in v: (w if r['outcome'][k]>0 else l).append(v[k])
    if w and l: print(f'  {m:2d}: {sum(w)/len(w):+.3f} (n {len(w)}) / {sum(l)/len(l):+.3f}')
