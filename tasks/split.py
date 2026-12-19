"""Seed clustering, cluster-level splits and freezing.

Seeds that may be the same problem are merged into one cluster by any of:
  1. same normalized entry name,
  2. token-trigram Jaccard similarity of canonical units >= JACCARD,
  3. a shared helper with identical normalized source,
  4. behaviour: one seed's canonical reproduces the other's hidden outputs on
     >= BEHAVIOUR of its hidden inputs (checked for same-arity pairs that are
     loosely similar by name or tokens).
Whole clusters go to one split. Evaluation sets keep at most 3 tasks per
(seed, level). Frozen sets are hashed into tasks/frozen/MANIFEST.sha256.
"""
import ast
import hashlib
import io
import json
import os
import random
import re
import sys
import tokenize
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
import typed  # noqa: E402

from referee import sandbox  # noqa: E402

JACCARD, LOOSE, BEHAVIOUR = 0.7, 0.35, 0.9
SPLIT_SEED = 20261219
PER_SEED_LEVEL = 3
PER_CLUSTER_LEVEL = 9  # spread evaluation sets over many clusters
GENERIC_NAMES = {"solution", "main", "solve", "compute", "run", "calculate", "split", "sum",
                 "convert", "func", "function", "check", "test", "result", "answer"}
QUOTA = {
    "heldout": {"L1": 150, "L2": 150, "L3": 150, "L4": 150},
    "heldout_ops": {"HO1": 80, "HO2": 80, "HO4": 40},
    "validation": {"L1": 100, "L2": 100, "L3": 100, "L4": 100},
}
# L4-capable clusters are scarce: cap the share each evaluation split may take.
L4_SHARE = {"heldout": 0.30, "heldout_ops": 0.10, "validation": 0.15}


class DSU:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _norm_name(n):
    return re.sub(r"[^a-z]", "", n.lower())


def _trigrams(src):
    toks = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER):
                toks.append(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return frozenset(zip(toks, toks[1:], toks[2:]))


def _helper_hashes(seed):
    out = set()
    tree = ast.parse(seed["canonical"])
    for st in tree.body:
        if isinstance(st, ast.FunctionDef) and st.name != seed["entry"]:
            out.add(hashlib.sha256(ast.unparse(st).encode()).hexdigest())
    return out


def cluster(seeds, log):
    ids = [s["seed_id"] for s in seeds]
    by = {s["seed_id"]: s for s in seeds}
    dsu = DSU(ids)
    reasons = defaultdict(int)
    names = defaultdict(list)
    for s in seeds:
        names[_norm_name(s["entry"])].append(s["seed_id"])
    for key, group in names.items():
        if key in GENERIC_NAMES or len(key) < 4:
            continue
        for x in group[1:]:
            dsu.union(group[0], x)
            reasons["name"] += 1
    helpers = defaultdict(list)
    for s in seeds:
        for h in _helper_hashes(s):
            helpers[h].append(s["seed_id"])
    for group in helpers.values():
        for x in group[1:]:
            dsu.union(group[0], x)
            reasons["helper"] += 1
    tri = {i: _trigrams(by[i]["canonical"]) for i in ids}
    loose = []
    for a_i, a in enumerate(ids):
        ta = tri[a]
        for b in ids[a_i + 1:]:
            tb = tri[b]
            if not ta or not tb:
                continue
            j = len(ta & tb) / len(ta | tb)
            if j >= JACCARD:
                dsu.union(a, b)
                reasons["tokens"] += 1
            elif j >= LOOSE and by[a]["arity"] == by[b]["arity"]:
                loose.append((a, b))
    # behaviour: run a's canonical on b's hidden inputs (and vice versa)
    jobs, pairs = [], []
    for a, b in loose:
        if dsu.find(a) == dsu.find(b):
            continue
        for x, y in ((a, b), (b, a)):
            jobs.append((by[x]["canonical"], by[x]["entry"], by[y]["hidden_inputs"]))
            pairs.append((x, y))
    for k in range(0, len(jobs), 200):
        res = sandbox.run_batch(jobs[k:k + 200], per_input_timeout=0.05)
        for (x, y), r in zip(pairs[k:k + 200], res):
            if isinstance(r, dict):
                continue
            exp = by[y]["hidden_expected"]
            same = sum(typed.outcome_equal(o, e) for o, e in zip(r, exp) if o[0] != "error")
            if same >= BEHAVIOUR * len(exp):
                dsu.union(x, y)
                reasons["behaviour"] += 1
    log["cluster_merges"] = dict(reasons)
    log["behaviour_checks"] = len(jobs)
    clusters = defaultdict(list)
    for i in ids:
        clusters[dsu.find(i)].append(i)
    return [sorted(c) for c in clusters.values()]


def split(seeds, tasks, log):
    clusters = cluster(seeds, log)
    rng = random.Random(SPLIT_SEED)
    clusters.sort()
    rng.shuffle(clusters)
    by_seed_level = defaultdict(list)
    for t in tasks:
        by_seed_level[(t["seed_id"], t["level"])].append(t)
    for v in by_seed_level.values():
        v.sort(key=lambda t: t["task_id"])

    def levels_of(c):
        return {lv for sid in c for (s, lv) in by_seed_level if s == sid}

    seed_levels = defaultdict(set)
    for (s, lv) in by_seed_level:
        seed_levels[s].add(lv)
    l4_clusters = [c for c in clusters if any("L4" in seed_levels[s] for s in c)]
    other = [c for c in clusters if c not in l4_clusters]
    assign = {}
    n_l4 = len(l4_clusters)
    cuts, start = {}, 0
    for name in ("heldout", "heldout_ops", "validation"):
        k = int(L4_SHARE[name] * n_l4)
        for c in l4_clusters[start:start + k]:
            assign[tuple(c)] = name
        start += k
    count = {name: defaultdict(int) for name in QUOTA}

    def contribution(c, name):
        add = defaultdict(int)
        for lv in QUOTA[name]:
            n = sum(min(PER_SEED_LEVEL, len(by_seed_level.get((s, lv), []))) for s in c)
            add[lv] = min(PER_CLUSTER_LEVEL, n)
        return add

    for c, name in list(assign.items()):
        for lv, n in contribution(c, name).items():
            count[name][lv] += n
    for c in other:
        for name in ("heldout", "heldout_ops", "validation"):
            add = contribution(c, name)
            need = [lv for lv in QUOTA[name] if lv != "L4" and count[name][lv] < QUOTA[name][lv]]
            if any(add[lv] for lv in need):
                assign[tuple(c)] = name
                for lv, n in add.items():
                    count[name][lv] += n
                break
    sets = {"heldout": [], "heldout_ops": [], "validation": [], "train": []}
    for c in clusters:
        name = assign.get(tuple(c), "train")
        per_level = defaultdict(int)
        for s in c:
            for lv in sorted(seed_levels[s]):
                ts = by_seed_level[(s, lv)]
                if name == "train":
                    if not lv.startswith("HO"):
                        sets["train"] += ts
                elif lv in QUOTA[name]:
                    take = ts[:min(PER_SEED_LEVEL, PER_CLUSTER_LEVEL - per_level[lv])]
                    per_level[lv] += len(take)
                    sets[name] += take
    # trim evaluation sets to quota, deterministically
    for name in QUOTA:
        out = []
        for lv, q in QUOTA[name].items():
            lv_t = sorted((t for t in sets[name] if t["level"] == lv), key=lambda t: t["task_id"])
            out += lv_t[:q]
        sets[name] = out
    for name, ts in sets.items():
        for t in ts:
            t["split"] = name
    log["clusters"] = len(clusters)
    log["l4_clusters"] = n_l4
    log["split_clusters"] = {n: sum(1 for v in assign.values() if v == n) for n in QUOTA}
    log["split_clusters"]["train"] = len(clusters) - len(assign)
    log["tasks_per_split_level"] = {
        n: {lv: sum(1 for t in ts if t["level"] == lv) for lv in sorted({t["level"] for t in ts})}
        for n, ts in sets.items()}
    seed_split = {s: assign.get(tuple(c), "train") for c in clusters for s in c}
    return sets, seed_split


def freeze(sets, out_dir):
    """Write evaluation sets one file per task and a SHA-256 manifest with a root hash."""
    os.makedirs(out_dir, exist_ok=True)
    lines = []
    for name in ("heldout", "heldout_ops", "validation"):
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        for t in sorted(sets[name], key=lambda t: t["task_id"]):
            data = json.dumps(t, sort_keys=True, separators=(",", ":")).encode()
            p = os.path.join(d, t["task_id"] + ".json")
            with open(p, "wb") as f:
                f.write(data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}/{t['task_id']}.json")
    lines.sort(key=lambda l: l.split("  ")[1])
    body = "\n".join(lines) + "\n"
    root = hashlib.sha256(body.encode()).hexdigest()
    with open(os.path.join(out_dir, "MANIFEST.sha256"), "w") as f:
        f.write(body)
    with open(os.path.join(out_dir, "ROOT"), "w") as f:
        f.write(root + "\n")
    return root


def verify(out_dir):
    """Recompute the manifest; raise if any frozen file changed."""
    body = open(os.path.join(out_dir, "MANIFEST.sha256")).read()
    root = open(os.path.join(out_dir, "ROOT")).read().strip()
    if hashlib.sha256(body.encode()).hexdigest() != root:
        raise RuntimeError("manifest does not match ROOT")
    for line in body.splitlines():
        h, rel = line.split("  ")
        if hashlib.sha256(open(os.path.join(out_dir, rel), "rb").read()).hexdigest() != h:
            raise RuntimeError(f"frozen task changed: {rel}")
    return root
