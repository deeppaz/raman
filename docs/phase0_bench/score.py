"""Score generations in the sandbox. Usage: score.py TASKS.jsonl GEN.jsonl..."""
import json
import math
import re
import sys

from sandbox import run_batch

tasks = {t["id"]: t for t in map(json.loads, open(sys.argv[1], encoding="utf8"))}


def extract(txt):
    m = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", txt, re.S)
    return m[0] if m else txt


def wilson(k, n, z=1.96):
    c = k / n + z * z / 2 / n
    h = z * math.sqrt(k / n * (1 - k / n) / n + z * z / 4 / n / n)
    d = 1 + z * z / n
    return f"[{100 * (c - h) / d:.1f}, {100 * (c + h) / d:.1f}]"


for path in sys.argv[2:]:
    gens = [json.loads(x) for x in open(path, encoding="utf8")]
    jobs = []
    for g in gens:
        t = tasks[g["id"]]
        # Keep the original imports so a fix is not failed for omitting them.
        imports = "\n".join(x for x in t["header"].splitlines() if x.startswith(("import ", "from ")))
        jobs += [{"id": f"{g['id']}#{i}", "code": "\n".join([t["setup"], imports, extract(s), t["test"]])}
                 for i, s in enumerate(g["texts"])]
    res = run_batch(jobs)
    for label, sel in (("smoke50", lambda i: tasks[i]["smoke"]), ("all", lambda i: True)):
        v = [[res[f"{g['id']}#{i}"]["ok"] for i in range(len(g["texts"]))] for g in gens if sel(g["id"])]
        n, tot = len(v), sum(map(len, v))
        ok, solved = sum(map(sum, v)), sum(map(any, v))
        ci = f" CI95={wilson(ok, n)}" if tot == n else ""
        print(f"{path} {label}: tasks={n} pass/attempt={100 * ok / tot:.1f}% ({ok}/{tot}) "
              f"any-of-k={100 * solved / n:.1f}%{ci}")
