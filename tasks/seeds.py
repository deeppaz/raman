"""Seed extraction: pure, doctested, human-written Python functions.

A seed is a task unit (entry function + same-module helpers, constants and allowed
imports), a spec (docstring prose, examples removed) and seed inputs taken from
the function's own doctests. Purity is enforced statically here and dynamically in
eligibility.py (determinism across fresh containers).
"""
import ast
import doctest
import hashlib
import os

ALLOWED_MODULES = {
    "math", "itertools", "functools", "collections", "heapq", "bisect", "string",
    "re", "operator", "typing", "fractions", "statistics", "copy", "decimal",
    "cmath", "numbers", "string", "enum",
}
FORBIDDEN_NAMES = {
    "print", "input", "open", "exec", "eval", "compile", "__import__", "globals",
    "locals", "vars", "breakpoint", "exit", "quit", "help", "id", "memoryview",
    "object", "type", "super", "classmethod", "staticmethod", "property",
}
FORBIDDEN_ATTR_ROOTS = {"os", "sys", "random", "time", "datetime", "socket", "subprocess",
                        "requests", "urllib", "threading", "multiprocessing", "numpy", "np"}
MAX_SPEC_CHARS = 600
MAX_ARG_CHARS = 600


def _doctest_calls(fn_name, docstring):
    """Literal positional-argument calls of fn_name in the docstring's examples."""
    calls = []
    try:
        examples = doctest.DocTestParser().get_examples(docstring)
    except ValueError:
        return calls
    for ex in examples:
        try:
            node = ast.parse(ex.source.strip(), mode="eval").body
        except SyntaxError:
            continue
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == fn_name and not node.keywords):
            continue
        try:
            args = [ast.literal_eval(a) for a in node.args]
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if len(repr(args)) <= MAX_ARG_CHARS:
            calls.append(args)
    return calls


def _spec(docstring):
    lines = []
    for line in docstring.splitlines():
        if line.strip().startswith(">>>"):
            break
        lines.append(line.rstrip())
    text = "\n".join(lines).strip()
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text[:MAX_SPEC_CHARS]


def _strip_docstrings(node):
    node = ast.parse(ast.unparse(node)).body[0]  # deep copy
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) \
                    and isinstance(n.body[0].value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
    return node


class _Refs(ast.NodeVisitor):
    """Free names a function uses, plus purity violations."""

    def __init__(self):
        self.loaded, self.bad = set(), []

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Load):
            self.loaded.add(n.id)
            if n.id in FORBIDDEN_NAMES:
                self.bad.append(f"name {n.id}")

    def visit_Attribute(self, n):
        root = n
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and root.id in FORBIDDEN_ATTR_ROOTS:
            self.bad.append(f"attr {root.id}")
        if n.attr.startswith("__") and n.attr.endswith("__"):
            self.bad.append(f"dunder {n.attr}")
        self.generic_visit(n)

    def _no(self, n, what):
        self.bad.append(what)
        self.generic_visit(n)

    def visit_Global(self, n): self._no(n, "global")
    def visit_Nonlocal(self, n): self._no(n, "nonlocal")
    def visit_Yield(self, n): self._no(n, "yield")
    def visit_YieldFrom(self, n): self._no(n, "yield")
    def visit_Await(self, n): self._no(n, "await")
    def visit_Import(self, n): self._no(n, "inner import")
    def visit_ImportFrom(self, n): self._no(n, "inner import")
    def visit_ClassDef(self, n): self._no(n, "class")
    def visit_AsyncFunctionDef(self, n): self._no(n, "async")


def _local_names(fn):
    names = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not fn:
            if isinstance(n, ast.FunctionDef):
                names.add(n.name)
            names |= {a.arg for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs}
            if n.args.vararg:
                names.add(n.args.vararg.arg)
            if n.args.kwarg:
                names.add(n.args.kwarg.arg)
        elif isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
        elif isinstance(n, (ast.alias,)):
            names.add((n.asname or n.name).split(".")[0])
    for a in (fn.args.vararg, fn.args.kwarg):
        if a:
            names.add(a.arg)
    return names


BUILTINS = set(dir(__builtins__)) if isinstance(__builtins__, dict) is False else set(__builtins__)


def extract_file(path, source_tag, rel):
    try:
        text = open(path, encoding="utf-8").read()
    except (UnicodeDecodeError, OSError):
        return []
    return extract_text(text, source_tag, rel)


def extract_text(text, source_tag, rel, external=None):
    """external: {function name: (spec, [args, ...])} for sources whose examples
    live outside the docstring (MBPP's test asserts)."""
    try:
        mod = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    funcs, consts, imports = {}, {}, {}
    for st in mod.body:
        if isinstance(st, ast.FunctionDef):
            funcs[st.name] = st
        elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            try:
                ast.literal_eval(st.value)
                consts[st.targets[0].id] = st
            except (ValueError, SyntaxError, TypeError):
                pass
        elif isinstance(st, ast.Import):
            for a in st.names:
                if a.name.split(".")[0] in ALLOWED_MODULES:
                    imports[(a.asname or a.name).split(".")[0]] = ast.Import(names=[a])
        elif isinstance(st, ast.ImportFrom) and st.module and st.level == 0:
            if st.module.split(".")[0] in ALLOWED_MODULES:
                for a in st.names:
                    if a.name != "*":
                        imports[a.asname or a.name] = ast.ImportFrom(module=st.module, names=[a], level=0)

    def closure(name, seen):
        """Helpers, constants and imports needed by function `name`; None if impure."""
        fn = funcs[name]
        if fn.decorator_list or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
            return None
        r = _Refs()
        r.visit(fn)
        if r.bad:
            return None
        free = r.loaded - _local_names(fn)
        need = {"funcs": [name], "consts": [], "imports": []}
        for f in sorted(free):
            if f == name:
                continue
            if f in funcs:
                if f in seen:
                    continue
                sub = closure(f, seen | {f})
                if sub is None:
                    return None
                for k in need:
                    need[k] += [x for x in sub[k] if x not in need[k]]
            elif f in consts:
                need["consts"].append(f)
            elif f in imports:
                need["imports"].append(f)
            elif f in BUILTINS:
                continue
            else:
                return None
        return need

    seeds = []
    for name, fn in funcs.items():
        if external is not None:
            if name not in external:
                continue
            spec, calls = external[name]
        else:
            doc = ast.get_docstring(fn)
            if not doc or name.startswith("_") or name.startswith("test"):
                continue
            calls, spec = _doctest_calls(name, doc), _spec(doc)
        if not calls:
            continue
        need = closure(name, {name})
        if need is None:
            continue
        order = [st for st in mod.body if (isinstance(st, ast.FunctionDef) and st.name in need["funcs"])
                 or (isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name)
                     and st.targets[0].id in need["consts"])]
        body = [imports[i] for i in sorted(set(need["imports"]))]
        body += [_strip_docstrings(st) if isinstance(st, ast.FunctionDef) else st for st in order]
        unit = ast.unparse(ast.Module(body=body, type_ignores=[]))
        helpers = sorted(set(need["funcs"]) - {name})
        arity = len(fn.args.posonlyargs) + len(fn.args.args)
        n_defaults = len(fn.args.defaults)
        calls = [c for c in calls if arity - n_defaults <= len(c) <= arity]
        if not calls:
            continue
        sid = f"{source_tag}:{rel}:{name}"
        seeds.append({
            "seed_id": sid,
            "source": source_tag,
            "file": rel,
            "entry": name,
            "arity": arity,
            "helpers": helpers,
            "spec": spec,
            "canonical": unit + "\n",
            "doctest_args": calls,
            "sha": hashlib.sha256(unit.encode()).hexdigest()[:16],
        })
    return seeds


def extract_tree(root, source_tag, skip_dirs=("test", "tests", "docs", "scripts", ".git")):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not d.startswith("."))
        for f in sorted(filenames):
            if f.endswith(".py") and not f.startswith("test_"):
                p = os.path.join(dirpath, f)
                out += extract_file(p, source_tag, os.path.relpath(p, root))
    return out


def extract_mbpp(jsonl_path):
    import json
    out = []
    for line in open(jsonl_path, encoding="utf-8"):
        row = json.loads(line)
        calls = {}
        for t in row["test_list"]:
            try:
                node = ast.parse(t.strip()).body[0]
            except SyntaxError:
                continue
            if not isinstance(node, ast.Assert):
                continue
            test = node.test
            call = test.left if isinstance(test, ast.Compare) else test
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.keywords):
                continue
            try:
                args = [ast.literal_eval(a) for a in call.args]
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                continue
            calls.setdefault(call.func.id, []).append(args)
        if len(calls) != 1:
            continue
        name, args = next(iter(calls.items()))
        code = row["code"].replace("\r\n", "\n").replace("\t", "    ")
        out += extract_text(code, "mbpp", f"task_{row['task_id']}", {name: (row["text"][:MAX_SPEC_CHARS], args)})
    return out
