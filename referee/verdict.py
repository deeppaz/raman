"""Verdict logic: differential I/O against expected outcomes held on the host."""
import ast
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
import typed  # noqa: E402

from . import harness, sandbox  # noqa: E402

PASS, FAIL, INVALID, EMPTY = "pass", "wrong", "invalid", "empty"


def check_output(text, entry, arity, required_helpers=()):
    """Static checks on the model's output. Returns (category or None, parsed source)."""
    body = text.split("<|end|>", 1)[0]
    if not body.strip():
        return EMPTY, None
    try:
        mod = ast.parse(body)
    except (SyntaxError, ValueError):
        return INVALID, None
    funcs = {n.name: n for n in mod.body if isinstance(n, ast.FunctionDef)}
    fn = funcs.get(entry)
    if fn is None:
        return INVALID, None
    a = fn.args
    if a.vararg or a.kwarg or len(a.posonlyargs) + len(a.args) != arity:
        return INVALID, None
    if any(h not in funcs for h in required_helpers):
        return INVALID, None
    if all(isinstance(s, (ast.Pass, ast.Expr)) for s in fn.body):
        return EMPTY, None
    return None, body


def check_hard_output(text, task):
    """Static checks for a hard-tier task: a Solution class with the named method
    (DebugBench) or the named function (HumanEvalFix), same arity; then wrapped."""
    body = text.split("<|end|>", 1)[0]
    if not body.strip():
        return EMPTY, None
    try:
        mod = ast.parse(body)
    except (SyntaxError, ValueError):
        return INVALID, None
    if task.get("function"):
        fns = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == task["function"]]
        want = task["arity"]
    else:
        cls = [n for n in mod.body if isinstance(n, ast.ClassDef) and n.name == "Solution"]
        fns = [n for c in cls[:1] for n in c.body if isinstance(n, ast.FunctionDef) and n.name == task["method"]]
        want = task["arity"] + 1  # self
    if not fns:
        return INVALID, None
    a = fns[0].args
    if a.vararg or a.kwarg or len(a.posonlyargs) + len(a.args) != want:
        return INVALID, None
    if all(isinstance(s, (ast.Pass, ast.Expr)) for s in fns[0].body):
        return EMPTY, None
    return None, harness.harness(body, task.get("method"), task["arity"], task.get("function"))


def judge(task, output_text, which="hidden"):
    """Full verdict for one attempt. `task` is a task dict (referee design section 1)."""
    if task.get("split") == "hard":
        cat, code = check_hard_output(output_text, task)
    else:
        cat, code = check_output(output_text, task["entry"], task["arity"], task.get("helpers", ()))
    if cat:
        return {"verdict": cat}
    inputs = task[f"{which}_inputs"]
    expected = task[f"{which}_expected"]
    res = sandbox.run(code, task["entry"], inputs)
    if res["status"] != "ok":
        return {"verdict": FAIL, "reason": res["status"], "detail": res.get("detail")}
    try:
        bad = [i for i, (o, e) in enumerate(zip(res["outcomes"], expected)) if not typed.outcome_equal(o, e)]
    except Exception as e:  # noqa: BLE001  forged values that survive validation still cannot crash the host
        return {"verdict": FAIL, "reason": "protocol", "detail": f"compare: {type(e).__name__}"}
    if bad:
        return {"verdict": FAIL, "reason": "mismatch", "failed": len(bad)}
    return {"verdict": PASS}


def judge_many(pairs, workers=None, which="hidden"):
    """pairs: list of (task, output_text). Runs in parallel, one container each."""
    workers = workers or os.cpu_count() or 2
    sandbox.ensure_available()
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: judge(p[0], p[1], which), pairs))
