"""Split the train seeds into two halves (review finding M4).

T: seeds whose L1 pairs teach Raman-0 the format (their canonicals get memorised).
R: seeds the self-training rounds draw tasks from (never taught, so a round
   cannot pass by recalling a memorised canonical).

Whole clusters go to one half. Clusters use the Phase 1 rules (tasks/split.py:
name, helper hash, token trigrams, behaviour) plus one more: seeds from the same
source file are merged, so sibling functions never straddle the halves (M5).
Clusters are assigned greedily to balance tasks per level. Deterministic.

    python -m tasks.halves      # writes tasks/seed_halves.json
"""
import gzip
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

from tasks import split

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "seed_halves.json")
LEVELS = ["L1", "L2", "L3", "L4"]


def source_file(seed_id):
    src, _, rest = seed_id.partition(":")
    return f"{src}:{rest.rsplit(':', 1)[0]}" if src == "thealgorithms" else None


def main():
    pool = [json.loads(l) for l in gzip.open(os.path.join(ROOT, "train_pool.jsonl.gz"), "rt")]
    seeds = {}
    for t in sorted(pool, key=lambda t: (t["seed_id"], t["level"], t["task_id"])):
        if t["seed_id"] not in seeds:  # one representative task per seed
            seeds[t["seed_id"]] = {k: t[k] for k in ("seed_id", "entry", "arity", "canonical",
                                                    "hidden_inputs", "hidden_expected")}
    log = {}
    clusters = split.cluster(list(seeds.values()), log)
    # merge clusters that share a source file
    owner = {}
    for ci, c in enumerate(clusters):
        for s in c:
            owner[s] = ci
    parent = list(range(len(clusters)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_file = defaultdict(list)
    for s in seeds:
        f = source_file(s)
        if f:
            by_file[f].append(owner[s])
    file_merges = 0
    for cs in by_file.values():
        for c in cs[1:]:
            a, b = find(cs[0]), find(c)
            if a != b:
                parent[b] = a
                file_merges += 1
    merged = defaultdict(list)
    for ci, c in enumerate(clusters):
        merged[find(ci)] += c
    groups = sorted(sorted(g) for g in merged.values())

    tasks_of = defaultdict(Counter)
    for t in pool:
        tasks_of[t["seed_id"]][t["level"]] += 1
    gcount = [sum((tasks_of[s] for s in g), Counter()) for g in groups]
    total = sum(gcount, Counter())
    # largest groups first, each to the half that is furthest below half of every level
    order = sorted(range(len(groups)), key=lambda i: (-sum(gcount[i].values()), groups[i][0]))
    rng = random.Random(20261227)
    half = {"T": Counter(), "R": Counter()}
    assign = {}
    for i in order:
        def need(h):
            return sum(max(0.0, total[lv] / 2 - half[h][lv]) * (gcount[i][lv] > 0) for lv in LEVELS) \
                   / max(1, sum(gcount[i].values())) + rng.random() * 1e-9
        h = max(("T", "R"), key=need)
        half[h] += gcount[i]
        for s in groups[i]:
            assign[s] = h
    out = {"seed_half": dict(sorted(assign.items())),
           "tasks_per_level": {h: dict(sorted(c.items())) for h, c in half.items()},
           "seeds": {h: sum(v == h for v in assign.values()) for h in half},
           "groups": len(groups), "phase1_merges": log.get("cluster_merges"), "file_merges": file_merges}
    body = json.dumps(out["seed_half"], sort_keys=True).encode()
    out["sha256"] = hashlib.sha256(body).hexdigest()
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "seed_half"}, indent=1))


if __name__ == "__main__":
    main()
