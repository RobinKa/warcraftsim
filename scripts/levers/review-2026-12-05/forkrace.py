import pickle, collections, math
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
R = {'human':'hu','orc':'or','undead':'un','nightelf':'ne'}
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
F=('299','296s','294s','300')
L=[r for r in rows if r['burst'] in F and r.get('eval_key','').startswith('vs ')]
# baseline for each ordered cell from symmetric table (control vs itself-like): use pooled both-seat table of these games
cell=collections.defaultdict(list)
for r in L: cell[(r['race'],r['opponent_race'])].append(sc(r['outcome']))
print('four sharp forks pooled (fork as row race vs control as column race): fork score, and fork minus the mirrored cell (control as that race vs fork)')
tot=0;totn=0
for a in R:
    out=[]
    for b in R:
        x=cell[(a,b)]; y=cell[(b,a)]
        fs=sum(x)/len(x); cs=1-sum(y)/len(y)   # control's score as race a vs fork's race b
        d=fs-cs if a!=b else fs-0.5
        se=math.sqrt(fs*(1-fs)/len(x)+ (cs*(1-cs)/len(y) if a!=b else 0))
        out.append(f'{R[b]} {fs:.3f} ({d:+.3f}±{se:.3f})')
    xs=[s for b in R for s in cell[(a,b)]]
    ys=[1-s for b in R for s in cell[(b,a)]]
    print(f'  fork as {R[a]}: '+' | '.join(out)+f' || as {R[a]} overall fork {sum(xs)/len(xs):.3f} vs control {sum(ys)/len(ys):.3f} (n {len(xs)})')
by=collections.defaultdict(list)
for r in L:
    m=r['game_time']/60
    by['<12' if m<12 else '12-15' if m<15 else '15-20' if m<20 else '20-30' if m<30 else '30+'].append(sc(r['outcome']))
print('fork score by game length:', {k:(round(sum(v)/len(v),3),len(v)) for k,v in by.items()})
