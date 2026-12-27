import json, glob, sys, collections
sys.path.insert(0, "/home/claude/review"); sys.path.insert(0, "/home/claude/review/sandbox")
from referee import verdict
val={json.load(open(p))['task_id']:json.load(open(p)) for p in glob.glob('/home/claude/review/tasks/frozen/validation/*.json')}
outs=[json.loads(l) for l in open('/home/claude/raman-runs/20261227-0300-base/gate_validation_outputs.jsonl')]
ps=[(val[o['task_id']], o['output']) for o in outs if o['verdict']=='pass']
h=verdict.judge_many(ps, workers=1, which="hidden")
a=verdict.judge_many(ps, workers=1, which="audit")
print("rejudge hidden", collections.Counter(x['verdict'] for x in h), "audit", collections.Counter(x['verdict'] for x in a))
for (t,o),x in zip(ps,a):
    if x['verdict']!='pass': print(t['task_id'], t['level'], x)
# also: were all non-pass verdicts real? re-judge the 'wrong' ones with reasons
w=[(val[o['task_id']], o['output']) for o in outs if o['verdict']=='wrong']
r=verdict.judge_many(w, workers=1)
print("wrong rejudged", collections.Counter(x['verdict']+':'+str(x.get('reason')) for x in r))
