"""Deterministic mutation operators.

Every operator enumerates its sites in a target function and returns mutated
copies of the whole unit. Train operators and held-out operators are disjoint by
construction: train operators never touch the node types held-out operators
touch (slices, augmented assignment, min/max/any/all calls, break/continue).
"""
import ast
import copy

TRAIN_L1 = ["arith_swap", "cmp_swap", "const_off_by_one", "wrong_const", "negate_cond", "boolop_swap"]
TRAIN_L3 = ["delete_stmt", "wrong_var", "swap_args", "loop_bound"]
TRAIN = TRAIN_L1 + TRAIN_L3
HELD_OUT = ["slice_shift", "augassign_swap", "minmax_swap", "break_continue"]

ARITH = {ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.Add, ast.FloorDiv],
         ast.FloorDiv: [ast.Mult, ast.Mod], ast.Mod: [ast.FloorDiv], ast.Div: [ast.Mult],
         ast.Pow: [ast.Mult]}
CMP = {ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt, ast.GtE], ast.Gt: [ast.GtE, ast.Lt],
       ast.GtE: [ast.Gt, ast.LtE], ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq],
       ast.In: [ast.NotIn], ast.NotIn: [ast.In], ast.Is: [ast.IsNot], ast.IsNot: [ast.Is]}
AUG = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult}
SWAP_CALL = {"min": "max", "max": "min", "any": "all", "all": "any"}


def _parents(fn):
    par = {}
    for p in ast.walk(fn):
        for c in ast.iter_child_nodes(p):
            par[c] = p
    return par


def _in_slice(node, par):
    while node in par:
        node = par[node]
        if isinstance(node, ast.Slice):
            return True
    return False


def _is_docstring(node, par):
    p = par.get(node)
    return isinstance(node, ast.Constant) and isinstance(p, ast.Expr)


def _locals(fn):
    names = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in names:
            names.append(n.id)
    return names


def sites(fn, op):
    """List of (node_index, variant) pairs for operator `op` in function `fn`."""
    nodes = list(ast.walk(fn))
    par = _parents(fn)
    out = []
    for i, n in enumerate(nodes):
        if op == "arith_swap" and isinstance(n, ast.BinOp) and type(n.op) in ARITH:
            out += [(i, k) for k in range(len(ARITH[type(n.op)]))]
        elif op == "cmp_swap" and isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in CMP:
            out += [(i, k) for k in range(len(CMP[type(n.ops[0])]))]
        elif op in ("const_off_by_one", "wrong_const") and isinstance(n, ast.Constant) \
                and type(n.value) is int and not _in_slice(n, par) and not _is_docstring(n, par):
            out += [(i, 0), (i, 1)] if op == "const_off_by_one" else [(i, 0)]
        elif op == "negate_cond" and isinstance(n, (ast.If, ast.While, ast.IfExp)):
            out.append((i, 0))
        elif op == "boolop_swap" and isinstance(n, ast.BoolOp):
            out.append((i, 0))
        elif op == "delete_stmt" and isinstance(n, ast.stmt) and n is not fn \
                and not isinstance(n, (ast.FunctionDef, ast.Break, ast.Continue)):
            body = next((getattr(par[n], f) for f in ("body", "orelse", "finalbody")
                         if n in getattr(par[n], f, [])), None)
            if body is not None and len(body) > 1:
                out.append((i, 0))
        elif op == "wrong_var" and isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            loc = _locals(fn)
            if n.id in loc:
                out += [(i, k) for k, name in enumerate(loc) if name != n.id][:3]
        elif op == "swap_args" and isinstance(n, ast.Call) and len(n.args) >= 2 \
                and not any(isinstance(a, ast.Starred) for a in n.args):
            out += [(i, k) for k in range(len(n.args) - 1)]
        elif op == "loop_bound" and isinstance(n, ast.For) and isinstance(n.iter, ast.Call) \
                and isinstance(n.iter.func, ast.Name) and n.iter.func.id == "range" and n.iter.args:
            out += [(i, 0), (i, 1)]
        elif op == "slice_shift" and isinstance(n, ast.Slice):
            for k, part in enumerate(("lower", "upper")):
                if getattr(n, part) is not None:
                    out += [(i, 2 * k), (i, 2 * k + 1)]
        elif op == "augassign_swap" and isinstance(n, ast.AugAssign) and type(n.op) in AUG:
            out.append((i, 0))
        elif op == "minmax_swap" and isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                and n.func.id in SWAP_CALL:
            out.append((i, 0))
        elif op == "break_continue" and isinstance(n, (ast.Break, ast.Continue)):
            out.append((i, 0))
    return out


def _plus(expr, d):
    return ast.BinOp(left=expr, op=ast.Add() if d > 0 else ast.Sub(), right=ast.Constant(abs(d)))


def apply(fn, op, site):
    """Mutate fn in place at site = (node_index, variant). Returns the statement
    index path touched, used to keep L2 mutations on different statements."""
    i, k = site
    nodes = list(ast.walk(fn))
    par = _parents(fn)
    n = nodes[i]
    if op == "arith_swap":
        n.op = ARITH[type(n.op)][k]()
    elif op == "cmp_swap":
        n.ops = [CMP[type(n.ops[0])][k]()]
    elif op == "const_off_by_one":
        n.value = n.value + (1 if k == 0 else -1)
    elif op == "wrong_const":
        n.value = 0 if n.value != 0 else 2
    elif op == "negate_cond":
        n.test = ast.UnaryOp(op=ast.Not(), operand=n.test)
    elif op == "boolop_swap":
        n.op = ast.Or() if isinstance(n.op, ast.And) else ast.And()
    elif op == "delete_stmt":
        p = par[n]
        for f in ("body", "orelse", "finalbody"):
            lst = getattr(p, f, None)
            if lst is not None and n in lst:
                lst.remove(n)
                break
    elif op == "wrong_var":
        loc = [x for x in _locals(fn) if x != n.id]
        n.id = loc[k]
    elif op == "swap_args":
        n.args[k], n.args[k + 1] = n.args[k + 1], n.args[k]
    elif op == "loop_bound":
        a = n.iter.args
        j = 0 if len(a) == 1 else 1
        a[j] = _plus(a[j], 1 if k == 0 else -1)
    elif op == "slice_shift":
        part = "lower" if k < 2 else "upper"
        setattr(n, part, _plus(getattr(n, part), 1 if k % 2 == 0 else -1))
    elif op == "augassign_swap":
        n.op = AUG[type(n.op)]()
    elif op == "minmax_swap":
        n.func.id = SWAP_CALL[n.func.id]
    elif op == "break_continue":
        new = ast.Continue() if isinstance(n, ast.Break) else ast.Break()
        p = par[n]
        for f in ("body", "orelse", "finalbody"):
            lst = getattr(p, f, None)
            if lst is not None and n in lst:
                lst[lst.index(n)] = new
                break
    return _stmt_of(n, par, fn)


def _stmt_of(n, par, fn):
    while n in par and not (isinstance(n, ast.stmt) and par[n] is fn):
        n = par[n]
    return id(n)


def find_function(unit_tree, name):
    for st in unit_tree.body:
        if isinstance(st, ast.FunctionDef) and st.name == name:
            return st
    raise KeyError(name)


def mutate_unit(source, plan):
    """plan: list of (function_name, op, site). Applied in order on a fresh parse.
    Sites refer to the canonical's node order, so multi-mutation plans are applied
    to distinct statements; returns (mutant_source, touched_statement_ids)."""
    tree = ast.parse(source)
    snapshot = {name: list(ast.walk(find_function(tree, name))) for name, _, _ in plan}
    touched = []
    for name, op, (i, k) in plan:
        fn = find_function(tree, name)
        node = snapshot[name][i]
        cur = list(ast.walk(fn))
        if node not in cur:
            return None, None
        try:
            touched.append(apply(fn, op, (cur.index(node), k)))
        except (IndexError, KeyError, ValueError, AttributeError):
            return None, None
    ast.fix_missing_locations(tree)
    try:
        out = ast.unparse(tree)
        compile(out, "<mutant>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return None, None
    return out + "\n", touched


def normalize(source):
    return ast.unparse(ast.parse(source)) + "\n"


def entry_sites(source, name, ops):
    fn = find_function(ast.parse(source), name)
    return [(name, op, s) for op in ops for s in sites(fn, op)]
