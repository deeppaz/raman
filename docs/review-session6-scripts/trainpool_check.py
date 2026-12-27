import gzip, json, random, sys, collections
sys.path.insert(0, "/home/claude/review"); sys.path.insert(0, "/home/claude/review/sandbox")
from referee import verdict
pool=[json.loads(l) for l in gzip.open('/home/claude/review/tasks/train_pool.jsonl.gz','rt')]
to=[t for t in pool if ' timed out, expected' in t['error']]
rest=[t for t in pool if t not in to]
random.Random(0).shuffle(rest)
smp=rest[:400]
out={}
for name, ts in (("timedout", to), ("random", smp)):
    bh = verdict.judge_many([(t, t["buggy"]+"<|end|>") for t in ts], workers=2)
    ch = verdict.judge_many([(t, t["canonical"]+"<|end|>") for t in ts], workers=2)
    out[name] = {"n": len(ts),
        "buggy_verdicts": dict(collections.Counter(v["verdict"]+":"+str(v.get("reason")) for v in bh)),
        "canonical_verdicts": dict(collections.Counter(v["verdict"]+":"+str(v.get("reason")) for v in ch)),
        "buggy_pass_ids": [t["task_id"] for t, v in zip(ts, bh) if v["verdict"]=="pass"],
        "canon_fail_ids": [t["task_id"] for t, v in zip(ts, ch) if v["verdict"]!="pass"]}
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open("trainpool_check.json","w"), indent=1)
