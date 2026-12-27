import gzip, json, random, sys, collections, time, torch
sys.path.insert(0, "/home/claude/review"); sys.path.insert(0, "/home/claude/review/sandbox")
from base import tokenizer
from base.generate import generate
from base.model import GPT
from referee.verdict import judge_many
torch.set_num_threads(2)
tok=tokenizer.load('/home/claude/r0/tokenizer.json'); sp=tokenizer.ids(tok)
ck=torch.load('/home/claude/r0/raman0_l1.pt', map_location='cpu')
m=GPT(**ck['config']).eval(); m.load_state_dict(ck['model'])
pool=[json.loads(l) for l in gzip.open('/home/claude/review/tasks/train_pool.jsonl.gz','rt')]
rng=random.Random(5); ts=[]
for lv in ('L2','L3','L4'):
    c=[t for t in pool if t['level']==lv]; ts+=rng.sample(c, 12)
t0=time.time(); outs=[]
ps=[tokenizer.encode_prompt(tok,t) for t in ts]
for i in range(0,len(ts),12):
    b=ps[i:i+12]; room=min(512, 1024-max(len(p) for p in b))
    outs+=[tok.decode(g) for g in generate(m,b,room,sp['<|end|>'],sp['<|pad|>'])]
v=judge_many(list(zip(ts,outs)), workers=2)
by=collections.defaultdict(collections.Counter)
for t,o,x in zip(ts,outs,v):
    exact = o.strip()==t['canonical'].strip()
    by[t['level']][x['verdict']+(':canonical' if exact else '')]+=1
print(round(time.time()-t0), {k:dict(c) for k,c in sorted(by.items())})
