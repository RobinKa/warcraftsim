import pickle, collections, math
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
SH = ('299','296s','temp','294s','300','mined','291','292','293','294','295','296')
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
def orc_sides(rows, pred):
    for r in rows:
        if not pred(r): continue
        if r['race']=='orc': yield r['prod'], r['opponent_race'], sc(r['outcome']), r['game_time']/60, 'row'
        if r['opponent_race']=='orc' and r.get('eval_key','').startswith('vs '): yield r['opp_prod'], r['race'], 1-sc(r['outcome']), r['game_time']/60, 'opp'
def report(name, it):
    by=collections.defaultdict(list)
    for p,opp,s,m,_ in it:
        fi=p.get('first',{}); tr=p.get('trained',{})
        g=fi.get('ogru'); h=fi.get('ohun')
        if g is None and h is None: continue
        first='grunt-first' if (h is None or (g is not None and g<h)) else 'hh-first'
        ng=tr.get('ogru',0); nh=tr.get('ohun',0)
        share=ng/max(1,ng+nh)
        b='grunts>=50%' if share>=0.5 else ('grunts 15-50%' if share>=0.15 else 'grunts<15%')
        by[(opp,'first',first)].append(s); by[(opp,'mix',b)].append(s)
        by[(opp,'ngrunt', '0' if ng==0 else '1-2' if ng<=2 else '3-5' if ng<=5 else '6+')].append(s)
    print(name)
    for k in sorted(by):
        L=by[k]; m=sum(L)/len(L); print('  ',k, len(L), '%.3f +- %.3f'%(m, math.sqrt(max(m*(1-m),1e-9)/len(L))))
report('h2h (hero-rule era bursts), orc sides', orc_sides(rows, lambda r: r['burst'] in SH and r.get('eval_key','').startswith('vs ')))
report('vs insane untaxed, orc', orc_sides(rows, lambda r: r['burst'] in SH and r['opponent']=='script:ai-insane (real)'))
