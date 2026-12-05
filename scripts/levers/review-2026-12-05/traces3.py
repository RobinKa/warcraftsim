import pickle, math, re
T=pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/traces.pkl','rb'))
H=[r for r in T if not r['ai'] and r['outcome'] and abs(r['outcome'].get('0',0))==1]
def race(n):
    m=re.search(r'\((\w+)\)\s*$', n); return m.group(1) if m else '?'
def auc(pairs):
    pos=[s for s,l in pairs if l]; neg=[s for s,l in pairs if not l]
    if not pos or not neg: return float('nan')
    c=0
    for p in pos:
        for n in neg: c+= 1 if p>n else 0.5 if p==n else 0
    return c/(len(pos)*len(neg))
for r in H:
    # map player id -> race
    r['races']={p:race(n) for p,n in zip(r['players'], r['names'])}
mir=[r for r in H if r['races'].get('0')==r['races'].get('1')]
bal=[r for r in H if {r['races'].get('0'),r['races'].get('1')} in ({'human','nightelf'},{'human','orc'})]
print('decided h2h traces', len(H), 'mirrors', len(mir), 'hu-ne/hu-or', len(bal))
for name,S in (('mirrors',mir),('mirrors + hu-ne + hu-or',mir+bal)):
    print(name)
    for m in (3,4,5,6,7,8,10,12,15):
        pm=[];pv=[];pc=[]
        for r in S:
            s=r['snaps'].get(m)
            if not s or not s.get('material') or len(s['material'])<2: continue
            w0=r['outcome']['0']>0; v=s.get('value') or {}
            md=s['material']['0']-s['material']['1']
            pm.append((md,w0))
            if '0' in v and '1' in v:
                pv.append((v['0']-v['1'],w0)); pc.append((v['0']-v['1']+md/2000.0,w0))
        print(f'  min {m:2d} n {len(pm):3d} AUC material {auc(pm):.3f} value {auc(pv):.3f} value+potential {auc(pc):.3f}')
