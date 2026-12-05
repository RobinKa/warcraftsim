import json, collections, statistics as st, math
WORK={'hpea','opeo','uaco','ewsp'}
HALL={'human':'htow','orc':'ogre','undead':'unpl','nightelf':'etol'}
T2={'hkee','ostr','unp1','etoa'}; T3={'hcas','ofrt','unp2','etoe'}
SUPPLY={'hhou','otrb','uzig','emow','ovln','hvlt','uzg1','uzg2','hwtw','hgtw','hatw','hctw','owtw','etrp'}
def med(L):
    L=[x for x in L if x is not None]; return st.median(L) if L else float('nan')
def run(filter_map):
    P=collections.defaultdict(list); lens=[]
    for line in open('runs/fullgame/human-replays-129/stats.jsonl'):
        g=json.loads(line)
        if g.get('type')!='1v1' or not g.get('build_orders') or len(g['build_orders'])!=2: continue
        if filter_map and filter_map not in g.get('map',''): continue
        L=g['length_ms']/60000
        if L<6: continue
        lens.append(L)
        for bo in g['build_orders']:
            race=bo.get('race_played') or bo.get('race')
            if race not in HALL: continue
            b=bo['build']
            heroes=[]; seen=set()
            for ms,kind,code,*_ in b:
                if kind=='hero' and code not in seen: seen.add(code); heroes.append(ms/60000)
            t2=[ms/60000 for ms,kind,code,*_ in b if kind=='upgrade' and code in T2]
            t3=[ms/60000 for ms,kind,code,*_ in b if kind=='upgrade' and code in T3]
            halls=[(ms/60000,x,y) for ms,kind,code,x,y in b if kind=='build' and code==HALL[race]]
            # undead: haunted mine at an expansion = build 'ugol' beyond the first
            if race=='undead':
                hg=[(ms/60000,x,y) for ms,kind,code,x,y in b if kind=='build' and code=='ugol']
                halls=[h for h in hg[1:]] + halls
            if race=='nightelf':
                eg=[(ms/60000,x,y) for ms,kind,code,x,y in b if kind=='build' and code=='egol']
                halls=halls
            exp=min([h[0] for h in halls]) if halls else None
            army=collections.Counter()
            for ms,kind,code,*_ in b:
                if kind=='train' and code not in WORK: army[code]+=1
            n=sum(army.values()); top=max(army.values())/n if n else None
            kinds=sum(1 for v in army.values() if v>=3)
            items=sum(1 for ms,kind,*_ in b if kind=='item')
            research=sum(1 for ms,kind,*_ in b if kind=='research')
            workers10=sum(1 for ms,kind,code,*_ in b if kind=='train' and code in WORK and ms<600000)
            P[race].append(dict(L=L,h1=heroes[0] if heroes else None,h2=heroes[1] if len(heroes)>1 else None,nh=len(heroes),t2=min(t2) if t2 else None,t3=min(t3) if t3 else None,
                                exp=exp,top=top,kinds=kinds,items=items,research=research,workers10=workers10,
                                exp_by={m:(exp is not None and exp<=m) for m in (8,12,16,20)}))
    print('map filter', repr(filter_map), 'games', len(lens), 'length median %.1f min; share >=15: %.2f, >=20: %.2f, >=25: %.2f'%(med(lens), sum(1 for x in lens if x>=15)/len(lens), sum(1 for x in lens if x>=20)/len(lens), sum(1 for x in lens if x>=25)/len(lens)))
    for race,L in P.items():
        L12=[p for p in L if p['L']>=12]
        L16=[p for p in L if p['L']>=16]
        print(f' {race:8s} n {len(L)} | first hero {med([p["h1"] for p in L]):.1f} min | games>=12min ({len(L12)}): 2nd hero by 12 min {sum(1 for p in L12 if p["h2"] and p["h2"]<=12)/len(L12):.2f}, tier2 by 12 {sum(1 for p in L12 if p["t2"] and p["t2"]<=12)/len(L12):.2f} (median t2 {med([p["t2"] for p in L12]):.1f}), expansion by 12 {sum(1 for p in L12 if p["exp_by"][12])/len(L12):.2f} | games>=16 ({len(L16)}): expansion by 16 {sum(1 for p in L16 if p["exp_by"][16])/len(L16):.2f}, tier3 ever {sum(1 for p in L16 if p["t3"])/len(L16):.2f}, heroes {sum(p["nh"] for p in L16)/len(L16):.2f}, army kinds>=3 {sum(p["kinds"] for p in L16)/len(L16):.2f}, top unit share {sum(p["top"] or 0 for p in L16)/len(L16):.2f}, items bought {sum(p["items"] for p in L16)/len(L16):.1f}, research clicks {sum(p["research"] for p in L16)/len(L16):.1f}')
run('EchoIsles')
run('')
