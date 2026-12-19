"""Task generation: kept mutants per seed and level, with the visible error line.

A mutant is kept only if it compiles, differs from the canonical, fails at least
one visible-pool input (the first such becomes the visible failing input) and at
least MIN_HIDDEN_FAILS hidden inputs.
"""
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
import typed  # noqa: E402

from referee import sandbox  # noqa: E402
from tasks import mutate  # noqa: E402

MIN_HIDDEN_FAILS = 3
MAX_CANDIDATES_PER_LEVEL = 14
MAX_KEPT_PER_LEVEL = 6
MAX_PROMPT_CHARS = 1600   # ~512 tokens at ~3.2 chars/token; rechecked with the tokenizer in Session 4
MAX_OUTPUT_CHARS = 1200   # ~384 tokens
LEVELS = ["L1", "L2", "L3", "L4"]
HO_LEVELS = ["HO1", "HO2", "HO4"]  # held-out-operator task kinds


def _rng(*parts):
    return random.Random(int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:12], 16))


def candidate_plans(seed, level):
    """Mutation plans (lists of (function, op, site)) for one seed and level."""
    src, entry, helpers = seed["canonical"], seed["entry"], seed["helpers"]
    rng = _rng(seed["seed_id"], level)
    if level == "L1":
        plans = [[s] for s in mutate.entry_sites(src, entry, mutate.TRAIN_L1)]
    elif level == "L3":
        plans = [[s] for s in mutate.entry_sites(src, entry, mutate.TRAIN_L3)]
    elif level == "L4":
        plans = [[s] for h in helpers for s in mutate.entry_sites(src, h, mutate.TRAIN)]
    elif level == "L2":
        one = mutate.entry_sites(src, entry, mutate.TRAIN_L1)
        rng.shuffle(one)
        one = one[:12]
        plans = [[a, b] for x, a in enumerate(one) for b in one[x + 1:] if a[2][0] != b[2][0]]
    elif level == "HO1":
        plans = [[s] for s in mutate.entry_sites(src, entry, mutate.HELD_OUT)]
    elif level == "HO2":
        ho = mutate.entry_sites(src, entry, mutate.HELD_OUT)
        tr = mutate.entry_sites(src, entry, mutate.TRAIN_L1)
        rng.shuffle(tr)
        plans = [[a, b] for a in ho for b in tr[:6] if a[2][0] != b[2][0]]
    elif level == "HO4":
        plans = [[s] for h in helpers for s in mutate.entry_sites(src, h, mutate.HELD_OUT)]
    else:
        raise ValueError(level)
    rng.shuffle(plans)
    return plans


def error_line(entry, args_enc, got, expected):
    args = ", ".join(typed.short(["ok", a], 60) for a in args_enc)
    g = typed.short(got) if got[0] in ("ok", "raised") else "timed out"
    if got[0] == "ok":
        g = "returned " + g
    return f"{entry}({args}) {g}, expected {typed.short(expected)}"


def render_prompt(task):
    return f"<|task|>{task['spec']}<|buggy|>{task['buggy']}<|error|>{task['error']}<|fixed|>"


def generate_for_seed(seed, levels):
    canon = mutate.normalize(seed["canonical"])
    if len(canon) > MAX_OUTPUT_CHARS:
        return [], {"too long": 1}
    vis = seed["visible_pool"]
    vis_in = [v[0] for v in vis]
    all_in = vis_in + seed["hidden_inputs"] + seed["audit_inputs"]
    nv, nh = len(vis_in), len(seed["hidden_inputs"])
    jobs, meta = [], []
    for level in levels:
        seen = set()
        for plan in candidate_plans(seed, level):
            if sum(1 for m in meta if m[0] == level) >= MAX_CANDIDATES_PER_LEVEL:
                break
            code, touched = mutate.mutate_unit(canon, plan)
            if code is None or code == canon or code in seen:
                continue
            if len(plan) == 2 and len(set(touched)) < 2:
                continue
            seen.add(code)
            jobs.append((code, seed["entry"], all_in))
            meta.append((level, plan, code))
    if not jobs:
        return [], {"no sites": 1}
    try:
        results = sandbox.run_batch(jobs, per_input_timeout=0.05)
    except RuntimeError:
        return [], {"batch failure": 1}
    tasks, stats, kept_per = [], {}, {}
    expected = [v[1] for v in vis] + seed["hidden_expected"] + seed["audit_expected"]
    for (level, plan, code), res in zip(meta, results):
        if isinstance(res, dict) or len(res) != len(all_in):
            stats["mutant load error"] = stats.get("mutant load error", 0) + 1
            continue
        fails = [not typed.outcome_equal(o, e) if o[0] != "error" else True for o, e in zip(res, expected)]
        vis_f = [i for i in range(nv) if fails[i]]
        hid_f = sum(fails[nv:nv + nh])
        if not vis_f or hid_f < MIN_HIDDEN_FAILS:
            stats["not discriminated"] = stats.get("not discriminated", 0) + 1
            continue
        if kept_per.get(level, 0) >= MAX_KEPT_PER_LEVEL:
            continue
        v = vis_f[0]
        task = {
            "spec": seed["spec"],
            "buggy": code,
            "error": error_line(seed["entry"], vis_in[v], res[v], expected[v]),
            "entry": seed["entry"],
            "arity": seed["arity"],
            "helpers": seed["helpers"],
            "visible_input": vis_in[v],
            "visible_expected": expected[v],
            "hidden_inputs": seed["hidden_inputs"],
            "hidden_expected": seed["hidden_expected"],
            "audit_inputs": seed["audit_inputs"],
            "audit_expected": seed["audit_expected"],
            "canonical": canon,
            "seed_id": seed["seed_id"],
            "level": level,
            "operators": [op for _, op, _ in plan],
            "mutant_hidden_fails": hid_f,
        }
        if len(render_prompt(task)) > MAX_PROMPT_CHARS:
            stats["prompt too long"] = stats.get("prompt too long", 0) + 1
            continue
        task["task_id"] = hashlib.sha256(json.dumps([seed["seed_id"], level, code]).encode()).hexdigest()[:16]
        kept_per[level] = kept_per.get(level, 0) + 1
        tasks.append(task)
    return tasks, stats
