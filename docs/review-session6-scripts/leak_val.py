import gzip, json, glob, re, collections, io, tokenize, os
pool=[json.loads(l) for l in gzip.open('/home/claude/review/tasks/train_pool.jsonl.gz','rt')]
val={json.load(open(p))['task_id']:json.load(open(p)) for p in glob.glob('/home/claude/review/tasks/frozen/validation/*.json')}
outs=[json.loads(l) for l in open('/home/claude/raman-runs/20261227-0300-base/gate_validation_outputs.jsonl')]
def toks(s):
    r=[]
    try:
        for t in tokenize.generate_tokens(io.StringIO(s).readline):
            if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING): r.append(t.string)
    except Exception: pass
    return r
def tri(s):
    t=toks(s); return set(zip(t,t[1:],t[2:]))
canon={}
for t in pool: canon.setdefault(t['seed_id'], t['canonical'])
ctri={s:tri(c) for s,c in canon.items()}
def best(src):
    a=tri(src); bs=(0,None)
    for s,b in ctri.items():
        if not a or not b: continue
        j=len(a&b)/len(a|b)
        if j>bs[0]: bs=(j,s)
    return bs
# 1) validation seed canonicals vs train canonicals
vseeds={}
for t in val.values(): vseeds.setdefault(t['seed_id'], t)
rows=[]
for s,t in vseeds.items():
    j,b=best(t['canonical']); rows.append((round(j,3), s, b))
rows.sort(reverse=True)
print("validation seeds: nearest train canonical by token-trigram Jaccard (top 15)")
for r in rows[:15]: print(r)
print("hist", collections.Counter(round(r[0],1) for r in rows))
# 2) passing outputs
print("\npassing outputs vs nearest train canonical")
for o in outs:
    if o['verdict']!='pass': continue
    t=val[o['task_id']]
    j,b=best(o['output'].split('<|end|>')[0])
    if j>=0.5: print(round(j,3), t['level'], t['seed_id'], '->', b)
json.dump(rows, open('val_nearest.json','w'))
