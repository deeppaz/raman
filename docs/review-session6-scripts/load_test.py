import json, glob, sys, collections, time
sys.path.insert(0, "/home/claude/review"); sys.path.insert(0, "/home/claude/review/sandbox")
from referee import verdict
ts=[json.load(open(p)) for p in sorted(glob.glob('/home/claude/review/tasks/frozen/validation/*.json'))]
for w in (int(sys.argv[1]),):
    t0=time.time()
    v=verdict.judge_many([(t, t['canonical']+'<|end|>') for t in ts], workers=w)
    print(w, round(time.time()-t0), collections.Counter(x['verdict']+':'+str(x.get('reason')) for x in v), flush=True)
