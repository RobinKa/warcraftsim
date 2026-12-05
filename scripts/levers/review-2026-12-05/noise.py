import pickle, collections, math, json
rows = pickle.load(open('/tmp/claude-1000/s/187541336891/scratchpad/fable/rows.pkl','rb'))
def sc(o): return 1.0 if o>0 else (0.0 if o<0 else 0.5)
# bursts: need shared_noise, re-read quickly from files for the era
import glob
by=collections.defaultdict(list)
for b in ['291','292','293','294','295','296','mined','299','296s','temp','294s','300','levers','290','288','287','286','285','284','281']:
    for f in glob.glob(f'runs/burst-{b}/episodes*.jsonl'):
        for l in open(f):
            r=json.loads(l)
            if 'shared_noise' not in r: continue
            o=r['opponent']
            if o.startswith('script:ai-insane'):
                k='insane untaxed' if r.get('handicap') is None else f"rung -{r['handicap']}%"
                by[(k, r['shared_noise'])].append(sc(r['outcome']))
            elif r.get('eval_key','').startswith('vs '):
                by[('h2h ties', r['shared_noise'])].append(1.0 if r['outcome']==0 else 0.0)
                by[('h2h minutes', r['shared_noise'])].append(r['game_time']/60)
print('bursts (269-line policies): score by shared noise')
for k in sorted(by):
    L=by[k]; mu=sum(L)/len(L); sd=math.sqrt(sum((x-mu)**2 for x in L)/len(L)/len(L))
    print(f'  {k[0]:16s} shared={k[1]!s:5s} n {len(L):5d} mean {mu:.3f} +- {sd:.3f}')
by=collections.defaultdict(list)
for run in ['fgself-293','fgself-294','fgself-295','fgself-296','fgself-299','fgself-300']:
    for l in open(f'runs/{run}/episodes.jsonl'):
        r=json.loads(l)
        if r.get('eval') or 'shared_noise' not in r or r.get('scenario'): continue
        o=r['opponent']
        if not o.startswith('script'): continue
        z='target' if r.get('z') else 'free'
        by[(('AI real ' if '(real' in o else 'AI taxed ')+z, r['shared_noise'])].append(sc(r['outcome']))
print('training rows vs the AI (real starts): score by shared noise')
for k in sorted(by):
    L=by[k]; mu=sum(L)/len(L)
    print(f'  {k[0]:16s} shared={k[1]!s:5s} n {len(L):5d} score {mu:.3f} +- {math.sqrt(mu*(1-mu)/len(L)):.3f}')
