import numpy as np, json, glob, re, io, tokenize, ast, collections, sys
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/home/claude/r0/tokenizer.json')
DOC=tok.token_to_id('<|doc|>')
data=np.memmap('/home/claude/r0/train.bin', dtype=np.uint16, mode='r')
val={}
for p in glob.glob('/home/claude/review/tasks/frozen/validation/*.json'):
    t=json.load(open(p)); val.setdefault(t['seed_id'], t)
def toks(s):
    r=[]
    try:
        for t in tokenize.generate_tokens(io.StringIO(s).readline):
            if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER): r.append(t.string)
    except Exception: pass
    return r
def tri(s): t=toks(s); return set(zip(t,t[1:],t[2:]))
nn=lambda n: re.sub(r'[^a-z]','',n.lower())
V=[]
for s,t in val.items():
    fn=[n for n in ast.parse(t['canonical']).body if isinstance(n, ast.FunctionDef) and n.name==t['entry']][0]
    V.append((s, nn(t['entry']), t['entry'], tri(ast.unparse(fn)), ast.unparse(fn)))
names={v[2] for v in V}
pat=re.compile(r'def (' + '|'.join(map(re.escape, names)) + r')\s*\(')
best={}
N=len(data); step=4_000_000; i=0; docs=0
while i < N:
    j=min(N, i+step)
    arr=np.asarray(data[i:j])
    if j<N:
        last=np.where(arr==DOC)[0]
        if len(last): j=i+int(last[-1])+1; arr=arr[:int(last[-1])+1]
    cuts=np.where(arr==DOC)[0]
    start=0
    texts=[]
    for c in cuts:
        texts.append(arr[start:c].tolist()); start=c+1
    if start < len(arr): texts.append(arr[start:].tolist())
    for d in tok.decode_batch(texts):
        docs+=1
        if not pat.search(d): continue
        try: tree=ast.parse(d)
        except Exception: continue
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name in names:
                try: src=ast.unparse(n)
                except Exception: continue
                a=tri(src)
                for s,_,e,b,vs in V:
                    if e!=n.name or not a or not b: continue
                    jj=len(a&b)/len(a|b)
                    if jj>best.get(s,(0,))[0]: best[s]=(jj, src[:400])
    i=j
    print(f"{i/N:.2f} docs={docs}", file=sys.stderr, flush=True)
out=sorted(((round(v[0],3),s,v[1]) for s,v in best.items()), reverse=True)
json.dump(out, open('corpus_scan.json','w'), indent=1)
for o in out[:12]: print(o[0], o[1]); print(o[2][:300]); print('---')
