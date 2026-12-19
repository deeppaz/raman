"""Dynamic eligibility and input sets for seeds.

Inputs come from the seed's own human-written examples, extended by deterministic,
seeded, rule-based mutators. No model writes or chooses inputs. The canonical runs
twice in fresh containers; a seed is kept only if both runs agree on every input.
"""
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
import typed  # noqa: E402

from referee import sandbox  # noqa: E402

N_VISIBLE, N_AUDIT, MIN_HIDDEN, MAX_HIDDEN = 5, 10, 20, 40
MAX_CANDIDATES = 120
MAX_ENC_CHARS = 600
PER_INPUT_TIMEOUT = 0.05  # canonical must answer each input within 50 ms


def _mut_value(v, rng):
    t = type(v)
    if t is bool:
        return [not v]
    if t is int:
        return [v + 1, v - 1, v * 2, -v, 0, 1, v + rng.randint(2, 9), max(0, v // 2)]
    if t is float:
        return [v * 1.5, v + 0.5, -v, 0.0, round(v / 3, 3)]
    if t is str:
        out = [v[::-1], v[: len(v) // 2], v + v[:1], v.upper(), v.lower(), ""]
        if len(v) > 1:
            i = rng.randrange(len(v))
            out.append(v[:i] + v[i + 1:])
        return out
    if t in (list, tuple):
        lst = list(v)
        out = [lst[::-1], sorted(lst, key=repr), lst[:-1], lst + lst[:1], lst[1:]]
        if lst:
            i = rng.randrange(len(lst))
            for m in _mut_value(lst[i], rng)[:3]:
                out.append(lst[:i] + [m] + lst[i + 1:])
            if len(lst) > 1:
                s = lst[:]
                rng.shuffle(s)
                out.append(s)
        return [t(x) for x in out]
    if t is dict:
        items = list(v.items())
        out = [dict(items[:-1]), dict(items[1:])]
        if items:
            k, x = items[rng.randrange(len(items))]
            for m in _mut_value(x, rng)[:3]:
                d = dict(v)
                d[k] = m
                out.append(d)
        return out
    if t in (set, frozenset):
        lst = sorted(v, key=repr)
        return [t(lst[:-1]), t(lst[1:])]
    return []


def candidate_inputs(seed):
    """Doctest inputs first, then mutants of them, deduplicated, deterministic."""
    rng = random.Random(int(hashlib.sha256(seed["seed_id"].encode()).hexdigest()[:8], 16))
    seen, out = set(), []

    def add(args):
        try:
            enc = [typed.encode(a) for a in args]
        except typed.Unserializable:
            return
        key = json.dumps(enc)
        if key in seen or len(key) > MAX_ENC_CHARS:
            return
        seen.add(key)
        out.append(enc)

    for args in seed["doctest_args"]:
        add(args)
    frontier = [list(a) for a in seed["doctest_args"]]
    for _ in range(3):
        nxt = []
        for args in frontier:
            for pos in range(len(args)):
                for m in _mut_value(args[pos], rng):
                    new = args[:pos] + [m] + args[pos + 1:]
                    nxt.append(new)
        rng.shuffle(nxt)
        for args in nxt:
            add(args)
        frontier = nxt[:40]
        if len(out) >= MAX_CANDIDATES:
            break
    return out[:MAX_CANDIDATES], len(seed["doctest_args"])


def check_batch(seeds):
    """Run canonicals twice; return {seed_id: eligible seed with input sets} plus reasons."""
    prepared = [(s, *candidate_inputs(s)) for s in seeds]
    jobs = [(s["canonical"], s["entry"], c) for s, c, _ in prepared]
    try:
        r1 = sandbox.run_batch(jobs, PER_INPUT_TIMEOUT)
        r2 = sandbox.run_batch(jobs, PER_INPUT_TIMEOUT)
    except RuntimeError:
        if len(seeds) == 1:
            return {}, {seeds[0]["seed_id"]: "batch failure"}
        mid = len(seeds) // 2
        a, ra = check_batch(seeds[:mid])
        b, rb = check_batch(seeds[mid:])
        return {**a, **b}, {**ra, **rb}
    kept, reasons = {}, {}
    for (s, cands, n_doc), o1, o2 in zip(prepared, r1, r2):
        sid = s["seed_id"]
        if isinstance(o1, dict) or isinstance(o2, dict):
            reasons[sid] = "load error"
            continue
        doc_raised = {o[1] for o in o1[:n_doc] if o[0] == "raised"}
        good = []
        for k, (inp, a, b) in enumerate(zip(cands, o1, o2)):
            if a != b:
                reasons[sid] = "nondeterministic"
                break
            if a[0] == "ok" or (a[0] == "raised" and a[1] in doc_raised):
                good.append((k < n_doc, inp, a))
        else:
            if not any(g[0] and g[2][0] == "ok" for g in good):
                reasons[sid] = "doctest inputs do not run"
                continue
            if len({json.dumps(g[2]) for g in good}) < 3:
                reasons[sid] = "fewer than 3 distinct outputs"
                continue
            if len(good) < N_VISIBLE + N_AUDIT + MIN_HIDDEN:
                reasons[sid] = f"only {len(good)} usable inputs"
                continue
            rng = random.Random(sid)
            doc = [g for g in good if g[0]]
            gen = [g for g in good if not g[0]]
            rng.shuffle(gen)
            visible_pool = gen[:N_VISIBLE]
            audit = gen[N_VISIBLE:N_VISIBLE + N_AUDIT]
            hidden = (doc + gen[N_VISIBLE + N_AUDIT:])[:MAX_HIDDEN]
            if len(hidden) < MIN_HIDDEN:
                reasons[sid] = "too few hidden inputs"
                continue
            e = dict(s)
            e["doctest_args"] = [[typed.encode(a) for a in args] for args in s["doctest_args"]]
            e.update({
                "visible_pool": [[g[1], g[2]] for g in visible_pool],
                "hidden_inputs": [g[1] for g in hidden],
                "hidden_expected": [g[2] for g in hidden],
                "audit_inputs": [g[1] for g in audit],
                "audit_expected": [g[2] for g in audit],
            })
            kept[sid] = e
    return kept, reasons
