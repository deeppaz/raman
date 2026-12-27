import json, glob, sys, collections, time
sys.path.insert(0, "/home/claude/review"); sys.path.insert(0, "/home/claude/review/sandbox")
from referee import verdict
ts=[json.load(open(p)) for p in sorted(glob.glob('/home/claude/review/tasks/frozen/validation/*.json'))]
ts=[t for t in ts if len(t['hidden_inputs'])==40][:24]
def slow(t):
    import ast
    tree=ast.parse(t['canonical'])
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name==t['entry']:
            n.body.insert(0, ast.parse("__import__('time').sleep(0.21)").body[0])
    return ast.unparse(tree)+"\n<|end|>"
for w in (1, 12):
    v=verdict.judge_many([(t, slow(t)) for t in ts], workers=w)
    print("workers", w, collections.Counter(x['verdict']+':'+str(x.get('reason')) for x in v), flush=True)
