"""Exam 2, part 1: DebugBench (Python) converted to referee tasks and frozen.

    python -m tasks.hard_tier DEBUGBENCH_BENCHMARK_DIR [--out tasks/frozen_hard/debugbench.jsonl.gz]

DebugBench (Apache-2.0, thunlp/DebugBench) gives, per LeetCode problem, a buggy
solution and the correct one (oracle). A task here is judged like every other
task: the fix must match the oracle on hidden inputs (differential I/O).

Inputs: the problem's own examples, parsed, plus mutants of them (the same
mutation rules as Phase 1, tasks/eligibility.py). A task is kept only when
  - the oracle reproduces every example's stated output (checks the parse and
    drops problems that accept any answer order),
  - the oracle is deterministic and answers each input within the time limit,
  - there are at least MIN_HIDDEN usable inputs with 3+ distinct outputs,
  - the buggy code fails at least one hidden input (or does not load).
Problems using TreeNode/ListNode or with more than one public method are left
out. Every exclusion is counted by reason in the report.

The oracle and buggy code are benchmark data, not model output, so they run
through the trusted batch runner (sandbox/runner.py, task-generation mode)
directly; model attempts are only ever judged in the container.
"""
import argparse
import ast
import glob
import gzip
import hashlib
import json
import os
import random
import re
import struct
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "sandbox"))
sys.path.insert(0, ROOT)
import typed  # noqa: E402
from tasks.eligibility import _mut_value, MIN_HIDDEN, MAX_HIDDEN  # noqa: E402

from referee.harness import ENTRY, harness  # noqa: E402
PER_INPUT_TIMEOUT = 0.5
MAX_ENC_CHARS = 2000
N_CANDIDATES = 120


def _literal(s):
    s = s.strip().rstrip(".")
    s = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", s)))
    return ast.literal_eval(s)


def parse_example(text, params):
    """'Input: n = 12, k = 3\\nOutput: 3' -> ([12, 3], 3) or None."""
    m = re.search(r"Input:\s*(.+?)\n\s*Output:\s*(.+?)(?:\n|$)", text, re.S)
    if not m:
        return None
    inp, out = m.group(1).strip(), m.group(2).strip()
    parts = re.split(r"(?:^|,\s*)([A-Za-z_]\w*)\s*=\s*", inp)
    named = dict(zip(parts[1::2], parts[2::2]))
    if set(named) != set(params):
        return None
    try:
        return [_literal(named[p]) for p in params], _literal(out)
    except (ValueError, SyntaxError):
        return None


def shape(x):
    """(method, params) of the single public Solution method, or a reason string."""
    src = x["oracle_code"]
    if re.search(r"\b(TreeNode|ListNode|Node)\b", src):
        return "linked or tree types"
    try:
        mod = ast.parse(src)
    except SyntaxError:
        return "oracle does not parse"
    cls = [n for n in mod.body if isinstance(n, ast.ClassDef)]
    if len(cls) != 1 or cls[0].name != "Solution":
        return "not a single Solution class"
    meths = [n for n in cls[0].body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    if len(meths) != 1:
        return "more than one public method"
    a = meths[0].args
    if a.vararg or a.kwarg or a.kwonlyargs:
        return "unusual signature"
    return meths[0].name, [p.arg for p in a.args[1:]]


def candidates(examples, rng):
    seen, out = set(), []

    def add(args):
        try:
            enc = [typed.encode(v) for v in args]
        except typed.Unserializable:
            return
        k = json.dumps(enc)
        if k in seen or len(k) > MAX_ENC_CHARS:
            return
        seen.add(k)
        out.append(enc)

    for args in examples:
        add(args)
    frontier = [list(a) for a in examples]
    for _ in range(3):
        nxt = [args[:p] + [m] + args[p + 1:] for args in frontier for p in range(len(args))
               for m in _mut_value(args[p], rng)]
        rng.shuffle(nxt)
        for args in nxt:
            add(args)
        frontier = nxt[:40]
        if len(out) >= N_CANDIDATES:
            break
    return out[:N_CANDIDATES]


def run_trusted(jobs, timeout=PER_INPUT_TIMEOUT):
    """Batch-run benchmark code through the runner, without a container. Returns per
    job a list of outcomes or {"fatal": reason}."""
    payload = json.dumps({"batch": [{"code": c, "entry": ENTRY, "inputs": i} for c, i in jobs],
                          "per_input_timeout": timeout}).encode()

    def limits():
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))

    p = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "sandbox", "runner.py")], input=payload,
                       capture_output=True, timeout=600, preexec_fn=limits, cwd="/tmp")
    data, pos, res = p.stdout, 0, [[] for _ in jobs]
    while pos + 4 <= len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        f = json.loads(data[pos + 4:pos + 4 + n])
        pos += 4 + n
        if "j" in f:
            res[f["j"]].append(f["o"])
        elif "jdone" in f and f.get("fatal"):
            res[f["jdone"]] = {"fatal": f["fatal"]}
    return res


def humaneval_rows(path):
    """HumanEvalFix (HumanEvalPack Python, MIT) in DebugBench's shape: inputs come from
    the literal arguments of the calls in each problem's test."""
    out = []
    for line in open(path):
        h = json.loads(line)
        fn = h["entry_point"]
        args = []
        for node in ast.walk(ast.parse(h["test"])):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "candidate" \
                    or isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == fn:
                try:
                    args.append([ast.literal_eval(a) for a in node.args])
                except ValueError:
                    pass
        out.append({"slug": h["task_id"], "function": fn, "level": "humanevalfix", "description": h["docstring"],
                    "constraints": "", "examples_args": args, "bug_type": h["bug_type"],
                    "oracle_code": h["prompt"] + h["canonical_solution"],
                    "buggy_code": h["declaration"] + h["buggy_solution"]})
    return out


def build(rows):
    kept, reasons = [], {}

    def drop(x, why):
        reasons[why] = reasons.get(why, 0) + 1

    prepared = []
    for x in rows:
        if x.get("function"):  # HumanEvalFix: plain function, inputs from its test
            try:
                fnode = next(n for n in ast.parse(x["oracle_code"]).body
                             if isinstance(n, ast.FunctionDef) and n.name == x["function"])
            except (StopIteration, SyntaxError):
                drop(x, "oracle does not parse")
                continue
            ar = len(fnode.args.args)
            exa = [a for a in x["examples_args"] if len(a) == ar]
            if not exa:
                drop(x, "no literal test calls")
                continue
            tid = hashlib.sha256((x["slug"] + "\0" + x["buggy_code"]).encode()).hexdigest()[:16]
            prepared.append((x, tid, None, [f"a{i}" for i in range(ar)], [(a, None) for a in exa],
                             candidates(exa, random.Random(tid))))
            continue
        sh = shape(x)
        if isinstance(sh, str):
            drop(x, sh)
            continue
        method, params = sh
        ex = [parse_example(e, params) for e in x["examples"]]
        if not ex or any(e is None for e in ex):
            drop(x, "examples do not parse")
            continue
        tid = hashlib.sha256((x["slug"] + "\0" + x["buggy_code"]).encode()).hexdigest()[:16]
        cands = candidates([e[0] for e in ex], random.Random(tid))
        prepared.append((x, tid, method, params, ex, cands))

    for k in range(0, len(prepared), 50):  # one runner process per 50 problems
        chunk = prepared[k:k + 50]
        jobs = []
        for x, tid, method, params, ex, cands in chunk:
            f = x.get("function")
            jobs += [(harness(x["oracle_code"], method, len(params), f), cands)] * 2
            jobs.append((harness(x["buggy_code"], method, len(params), f), cands))
        out = run_trusted(jobs)
        for n, (x, tid, method, params, ex, cands) in enumerate(chunk):
            o1, o2, ob = out[3 * n], out[3 * n + 1], out[3 * n + 2]
            if isinstance(o1, dict) or len(o1) != len(cands):
                drop(x, "oracle does not load or run")
                continue
            if o1 != o2:
                drop(x, "oracle nondeterministic")
                continue
            if any(o1[i][0] != "ok" or (e[1] is not None or not x.get("function")) and
                   not typed.equal(o1[i][1], typed.encode(e[1])) for i, e in enumerate(ex)):
                drop(x, "oracle disagrees with an example (any-order answers or parse)")
                continue
            good = [i for i, o in enumerate(o1) if o[0] == "ok"]
            if len(good) < MIN_HIDDEN or len({json.dumps(o1[i]) for i in good}) < 3:
                drop(x, "too few usable inputs")
                continue
            hidden = good[:MAX_HIDDEN]  # examples come first
            if isinstance(ob, dict):
                fails, err = True, f"loading the code raised {ob['fatal'].split(':', 1)[-1]}"
            else:
                bad = [i for i in hidden if not typed.outcome_equal(ob[i], o1[i])]
                fails = bool(bad)
                if fails:
                    i = bad[0]
                    got = ob[i]
                    g = ("returned " + typed.short(got)) if got[0] == "ok" else (
                        f"raised {got[1]}" if got[0] == "raised" else "timed out")
                    args = ", ".join(typed.short(["ok", a], 60) for a in cands[i])
                    err = f"{method or x['function']}({args}) {g}, expected {typed.short(o1[i])}"
            if not fails:
                drop(x, "bug not detected by the inputs")
                continue
            kept.append({
                "task_id": tid, "split": "hard", "source": "humanevalfix" if x.get("function") else "debugbench",
                "level": x["level"], "function": x.get("function"), "bug_type": x.get("bug_type"),
                "slug": x["slug"], "spec": x["description"].strip() + ("\n\nConstraints:\n" + x["constraints"].strip() if x["constraints"] else ""),
                "buggy": x["buggy_code"].strip() + "\n", "canonical": x["oracle_code"].strip() + "\n",
                "error": err, "method": method, "arity": len(params), "entry": ENTRY,
                "hidden_inputs": [cands[i] for i in hidden], "hidden_expected": [o1[i] for i in hidden],
            })
    return kept, reasons


def _kinds(kept):
    """DebugBench mixes bugs that stop the code loading (syntax) with logic bugs; they are
    reported separately, since a syntax bug is far easier whatever the problem's level."""
    out = {}
    for t in kept:
        k = f"{t['level']}/{'syntax' if t['error'].startswith('loading') else 'logic'}"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debugbench", help="DebugBench benchmark/ directory")
    ap.add_argument("--humanevalpack", help="HumanEvalPack python humanevalpack.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.debugbench:
        rows = [x for f in sorted(glob.glob(os.path.join(a.debugbench, "python3_*.json"))) for x in json.load(open(f))]
    else:
        rows = humaneval_rows(a.humanevalpack)
    kept, reasons = build(rows)
    kept.sort(key=lambda t: t["task_id"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    body = "".join(json.dumps(t, sort_keys=True) + "\n" for t in kept).encode()
    with open(a.out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:
        f.write(body)  # mtime 0: the same tasks always give the same file hash
    by = {}
    for t in kept:
        by[t["level"]] = by.get(t["level"], 0) + 1
    rep = {"source_rows": len(rows), "kept": len(kept), "kept_by_level": by, "dropped": reasons,
           "sha256": hashlib.sha256(open(a.out, "rb").read()).hexdigest(),
           "content_sha256": hashlib.sha256(body).hexdigest(),
           "by_kind": _kinds(kept)}
    json.dump(rep, open(a.out.replace(".jsonl.gz", "_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
