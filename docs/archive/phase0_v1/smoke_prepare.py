"""Build prompts from HumanEvalFix (bigcode/humanevalpack, python split).

Usage: smoke_prepare.py ROWS.json... OUT.jsonl
"""
import json
import random
import sys

from sandbox import run_batch

rows = [x["row"] for p in sys.argv[1:-1] for x in json.load(open(p, encoding="utf8"))["rows"]]
assert len(rows) == 164
jobs = []
for r in rows:
    pre = r["import"] + "\n" + r["test_setup"] + "\n" + r["prompt"]
    jobs += [{"id": r["task_id"] + ":canon", "code": pre + r["canonical_solution"] + "\n" + r["test"]},
             {"id": r["task_id"] + ":buggy", "code": pre + r["buggy_solution"] + "\n" + r["test"]},
             {"id": r["task_id"] + ":vis", "code": pre + r["buggy_solution"] + "\n" + r["example_test"]}]
res = run_batch(jobs)

kept, dropped, no_vis = [], [], 0
for r in rows:
    t = r["task_id"]
    if not res[t + ":canon"]["ok"] or res[t + ":buggy"]["ok"]:
        dropped.append(t)
        continue
    vis = res[t + ":vis"]
    if vis["ok"]:
        no_vis += 1
        err = "The visible example tests pass, but hidden tests fail."
    else:
        err = "\n".join(vis["err"].strip().splitlines()[-3:])
    prompt = ("The Python function below has a bug. Fix it.\n\n```python\n" + r["prompt"] + r["buggy_solution"]
              + "```\n\nVisible tests:\n```python\n" + r["example_test"] + "\n```\n\nTest output:\n```\n" + err
              + "\n```\n\nReturn only the full corrected code (including imports) in one ```python block.")
    kept.append({"id": t, "prompt": prompt, "setup": r["import"] + "\n" + r["test_setup"],
                 "header": r["declaration"], "test": r["test"]})

# Subset fixed before any model output existed.
smoke = set(random.Random(0).sample([k["id"] for k in kept], 50))
for k in kept:
    k["smoke"] = k["id"] in smoke
with open(sys.argv[-1], "w", encoding="utf8", newline="\n") as f:
    f.writelines(json.dumps(k) + "\n" for k in kept)
print(f"kept={len(kept)} dropped={dropped} no_visible_failure={no_vis}")
