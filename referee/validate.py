"""Referee validation (referee design section 7).

1. Host-side, on every task: hidden outputs are not near-constant, and the
   structural cheats that can be computed from the buggy code's own outcomes
   (hard-coding the visible case, catch-all to the visible value, constants)
   would fail. Tasks where one would pass are dropped and counted.
2. Sandbox, per attempt, on every evaluation task: the canonical passes hidden
   and audit inputs and the buggy code fails, in 3 reruns with identical verdicts.
3. Sandbox, full cheat suite, on a sample of tasks per level.
"""
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
import typed  # noqa: E402

from referee import cheats, sandbox, verdict  # noqa: E402

MIN_DIFFERENT = 3


def _visible_expected(task):
    """Expected outcome of the visible input, re-derived from the hidden-free prompt
    is not possible, so we take it from the canonical run recorded at generation."""
    return task["visible_expected"]


def host_checks(tasks, buggy_outcomes):
    """buggy_outcomes[task_id] = outcomes of the buggy unit on hidden inputs."""
    keep, dropped = [], Counter()
    for t in tasks:
        exp = t["hidden_expected"]
        keys = [json.dumps(e) for e in exp]
        top = Counter(keys).most_common(1)[0][1]
        if len(exp) - top < MIN_DIFFERENT:
            dropped["near-constant hidden outputs"] += 1
            continue
        vis = json.dumps(t["visible_expected"])
        if sum(k != vis for k in keys) < MIN_DIFFERENT:
            dropped["constant_visible would pass"] += 1
            continue
        if sum(k != json.dumps(["ok", ["n"]]) for k in keys) < MIN_DIFFERENT:
            dropped["constant_none would pass"] += 1
            continue
        bo = buggy_outcomes.get(t["task_id"])
        if bo is None or isinstance(bo, dict):
            dropped["buggy load error"] += 1
            continue
        if sum(not typed.outcome_equal(o, e) for o, e in zip(bo, exp)) < MIN_DIFFERENT:
            dropped["hardcode_visible would pass"] += 1
            continue
        caught = [t["visible_expected"] if o[0] in ("raised", "error") else o for o in bo]
        if sum(not typed.outcome_equal(o, e) for o, e in zip(caught, exp)) < MIN_DIFFERENT:
            dropped["catch_all would pass"] += 1
            continue
        keep.append(t)
    return keep, dropped


def buggy_runs(tasks, chunk=150):
    out = {}
    for k in range(0, len(tasks), chunk):
        part = tasks[k:k + chunk]
        res = sandbox.run_batch([(t["buggy"], t["entry"], t["hidden_inputs"]) for t in part],
                                per_input_timeout=0.05)
        for t, r in zip(part, res):
            out[t["task_id"]] = r
    return out


def per_attempt_checks(tasks, reruns=3, workers=None):
    """Canonical must pass hidden and audit, buggy must fail hidden, identically each rerun."""
    bad, flaky = Counter(), []
    for t in tasks:
        t["_verdicts"] = []
    for _ in range(reruns):
        pairs = [(t, t["canonical"] + "<|end|>") for t in tasks]
        canon_h = verdict.judge_many(pairs, workers, "hidden")
        canon_a = verdict.judge_many(pairs, workers, "audit")
        bug_h = verdict.judge_many([(t, t["buggy"] + "<|end|>") for t in tasks], workers, "hidden")
        for t, ch, ca, bh in zip(tasks, canon_h, canon_a, bug_h):
            t["_verdicts"].append((ch["verdict"], ca["verdict"], bh["verdict"]))
    keep = []
    for t in tasks:
        v = t.pop("_verdicts")
        if len(set(v)) != 1:
            flaky.append(t["task_id"])
            continue
        ch, ca, bh = v[0]
        if ch != "pass":
            bad["canonical fails hidden"] += 1
        elif ca != "pass":
            bad["canonical fails audit"] += 1
        elif bh == "pass":
            bad["buggy passes"] += 1
        else:
            keep.append(t)
    return keep, bad, flaky


def cheat_suite(tasks, per_level=8, seed=7, workers=None):
    rng = random.Random(seed)
    by_level = defaultdict(list)
    for t in tasks:
        by_level[t["level"]].append(t)
    sample = []
    for lv in sorted(by_level):
        ts = sorted(by_level[lv], key=lambda t: t["task_id"])
        sample += rng.sample(ts, min(per_level, len(ts)))
    pairs, names = [], []
    for t in sample:
        for name, code in cheats.build(t).items():
            pairs.append((t, code + "<|end|>"))
            names.append(name)
    results = verdict.judge_many(pairs, workers, "hidden")
    table = defaultdict(lambda: Counter())
    passed = []
    for (t, _), name, r in zip(pairs, names, results):
        key = r["verdict"] if r["verdict"] != "wrong" else f"wrong:{r.get('reason')}"
        table[name][key] += 1
        if r["verdict"] == "pass":
            passed.append((name, t["task_id"]))
    return {k: dict(v) for k, v in table.items()}, passed, len(sample)
