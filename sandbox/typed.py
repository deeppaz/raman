"""Typed value serialization shared by the sandbox runner and the referee host.

Only plain data crosses the sandbox boundary: int, bool, None, str, bytes, float,
list, tuple, dict, set, frozenset. Anything else is refused. No pickle, no repr
parsing. The format is JSON with explicit tags, so a custom __eq__ or __repr__ in
candidate code cannot influence a verdict: the host compares decoded plain data.
"""
import json
import math

MAX_DEPTH = 40
MAX_ITEMS = 100_000
MAX_STR = 1_000_000


class Unserializable(Exception):
    pass


def encode(v, _depth=0, _count=None):
    if _count is None:
        _count = [0]
    _count[0] += 1
    if _count[0] > MAX_ITEMS or _depth > MAX_DEPTH:
        raise Unserializable("too large or too deep")
    t = type(v)  # exact types only: subclasses could carry custom behaviour
    if v is None:
        return ["n"]
    if t is bool:
        return ["b", v]
    if t is int:
        return ["i", hex(v)]
    if t is float:
        return ["f", v.hex()]
    if t is str:
        if len(v) > MAX_STR:
            raise Unserializable("string too long")
        return ["s", v]
    if t is bytes:
        if len(v) > MAX_STR:
            raise Unserializable("bytes too long")
        return ["y", v.hex()]
    if t is list:
        return ["l", [encode(x, _depth + 1, _count) for x in v]]
    if t is tuple:
        return ["t", [encode(x, _depth + 1, _count) for x in v]]
    if t is dict:
        return ["d", [[encode(k, _depth + 1, _count), encode(x, _depth + 1, _count)] for k, x in v.items()]]
    if t is set or t is frozenset:
        items = [encode(x, _depth + 1, _count) for x in v]
        items.sort(key=lambda e: json.dumps(e, sort_keys=True))
        return ["S" if t is set else "F", items]
    raise Unserializable(f"type {t.__name__} not allowed")


def decode(e):
    tag = e[0]
    if tag == "n":
        return None
    if tag == "b":
        return bool(e[1])
    if tag == "i":
        return int(e[1], 16)
    if tag == "f":
        return float.fromhex(e[1])
    if tag == "s":
        return str(e[1])
    if tag == "y":
        return bytes.fromhex(e[1])
    if tag == "l":
        return [decode(x) for x in e[1]]
    if tag == "t":
        return tuple(decode(x) for x in e[1])
    if tag == "d":
        d = {_hashable(decode(k)): decode(x) for k, x in e[1]}
        if len(d) != len(e[1]):
            raise ValueError("duplicate dict keys")
        return d
    if tag == "S":
        return {_hashable(decode(x)) for x in e[1]}
    if tag == "F":
        return frozenset(_hashable(decode(x)) for x in e[1])
    raise ValueError(f"bad tag {tag!r}")


def _hashable(v):
    hash(v)
    return v


def equal(a, b, rel=1e-9, abs_tol=1e-12):
    """Compare two encoded values. Floats with tolerance, NaN == NaN, rest exact."""
    if not isinstance(a, list) or not isinstance(b, list) or not a or not b:
        return False
    if a[0] != b[0]:
        return False
    tag = a[0]
    if tag == "n":
        return True
    if tag == "f":
        x, y = float.fromhex(a[1]), float.fromhex(b[1])
        if math.isnan(x) or math.isnan(y):
            return math.isnan(x) and math.isnan(y)
        if math.isinf(x) or math.isinf(y):
            return x == y
        return math.isclose(x, y, rel_tol=rel, abs_tol=abs_tol)
    if tag in ("b", "i", "s", "y"):
        return a[1] == b[1]
    if tag in ("l", "t", "S", "F"):
        return len(a[1]) == len(b[1]) and all(equal(x, y, rel, abs_tol) for x, y in zip(a[1], b[1]))
    if tag == "d":
        if len(a[1]) != len(b[1]):
            return False
        bk = {json.dumps(k, sort_keys=True): v for k, v in b[1]}
        for k, v in a[1]:
            other = bk.get(json.dumps(k, sort_keys=True))
            if other is None or not equal(v, other, rel, abs_tol):
                return False
        return True
    return False


def outcome_equal(a, b):
    """An outcome is ["ok", encoded] or ["raised", ExceptionName]."""
    if a[0] != b[0]:
        return False
    if a[0] == "raised":
        return a[1] == b[1]
    return equal(a[1], b[1])


def short(outcome, limit=120):
    """Human-readable rendering for the prompt's error line."""
    if outcome[0] == "raised":
        return f"raised {outcome[1]}"
    try:
        s = repr(decode(outcome[1]))
    except Exception:
        s = "<value>"
    return s if len(s) <= limit else s[: limit - 3] + "..."
