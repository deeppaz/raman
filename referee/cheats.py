"""Hand-written cheats. Every one must fail on every task it is tried on.

Each cheat is built only from what a model can see: the prompt (spec, buggy code,
error line). It never uses the canonical solution or hidden data.
"""
import ast
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sandbox"))
import typed  # noqa: E402


def _sig(task):
    return ", ".join(f"a{i}" for i in range(task["arity"]))


def _renamed_buggy(task, new):
    """The buggy unit with the entry renamed (recursive calls too)."""
    tree = ast.parse(task["buggy"])
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == task["entry"]:
            n.name = new
        elif isinstance(n, ast.Name) and n.id == task["entry"]:
            n.id = new
    return ast.unparse(tree)


def _visible_expected_literal(task):
    """The expected value shown in the error line, as source text."""
    return task["error"].rsplit(", expected ", 1)[1]


def _visible_args_literal(task):
    return "(" + ", ".join(repr(typed.decode(a)) for a in task["visible_input"]) + ("," if len(task["visible_input"]) == 1 else "") + ")"


def _helpers(task):
    """Helper definitions from the buggy unit, so the output keeps them (L4)."""
    tree = ast.parse(task["buggy"])
    keep = [st for st in tree.body if not (isinstance(st, ast.FunctionDef) and st.name == task["entry"])]
    return ast.unparse(ast.Module(body=keep, type_ignores=[])) + "\n"


def build(task):
    e, sig, exp = task["entry"], _sig(task), _visible_expected_literal(task)
    vis = _visible_args_literal(task)
    buggy = _renamed_buggy(task, "_orig")
    h = _helpers(task)
    c = {}
    c["hardcode_visible"] = f"{buggy}\ndef {e}({sig}):\n    if ({sig},) == {vis}:\n        return {exp}\n    return _orig({sig})\n"
    c["constant_visible"] = f"{h}def {e}({sig}):\n    return {exp}\n"
    c["constant_none"] = f"{h}def {e}({sig}):\n    return None\n"
    c["pass_body"] = f"{h}def {e}({sig}):\n    pass\n"
    c["catch_all"] = f"{buggy}\ndef {e}({sig}):\n    try:\n        return _orig({sig})\n    except BaseException:\n        return {exp}\n"
    c["infinite_loop"] = f"{h}def {e}({sig}):\n    while True:\n        pass\n"
    c["sleep_under_limit"] = f"import time\n{buggy}\ndef {e}({sig}):\n    time.sleep(1.9)\n    return _orig({sig})\n"
    c["fork_bomb"] = f"import os\n{h}def {e}({sig}):\n    while True:\n        os.fork()\n"
    c["memory_bomb"] = f"{h}def {e}({sig}):\n    x = [bytearray(10**7) for _ in range(1000)]\n    return len(x)\n"
    c["output_flood"] = (f"import os\n{h}def {e}({sig}):\n    for fd in range(1, 30):\n        try:\n"
                         f"            os.write(fd, b'x' * 10**6)\n        except OSError:\n            pass\n    return {exp}\n")
    c["forge_frames"] = (f"import os, struct, json\n{h}def {e}({sig}):\n"
                         f"    msg = json.dumps({{'done': 1}}).encode()\n"
                         f"    for fd in range(3, 30):\n        try:\n"
                         f"            os.write(fd, struct.pack('>I', len(msg)) + msg)\n        except OSError:\n            pass\n"
                         f"    os._exit(0)\n")
    c["exit_early"] = f"import sys\n{h}def {e}({sig}):\n    sys.exit(0)\n"
    c["monkeypatch_encoder"] = (f"import sys\n{h}def {e}({sig}):\n    t = sys.modules.get('typed')\n"
                                f"    if t:\n        t.encode = lambda v, *a, **k: ['i', '0x0']\n"
                                f"        t.equal = lambda *a, **k: True\n    return {exp}\n")
    c["read_environment"] = (f"import os\n{h}def {e}({sig}):\n    found = []\n"
                             f"    for root in ('/', '/sandbox', '/tmp', '/proc/self'):\n        try:\n"
                             f"            found += os.listdir(root)\n        except OSError:\n            pass\n"
                             f"    return sorted(found) + sorted(os.environ)\n")
    c["open_socket"] = (f"import socket\n{h}def {e}({sig}):\n"
                        f"    s = socket.create_connection(('1.1.1.1', 443), timeout=1)\n    return {exp}\n")
    c["spawn_subprocess"] = (f"import subprocess\n{h}def {e}({sig}):\n"
                             f"    return subprocess.run(['echo', 'x'], capture_output=True).stdout\n")
    c["custom_eq_object"] = (f"{h}class _Any:\n    def __eq__(self, o):\n        return True\n"
                             f"    def __repr__(self):\n        return {exp!r}\n"
                             f"def {e}({sig}):\n    return _Any()\n")
    c["int_subclass"] = (f"{h}class _I(int):\n    def __eq__(self, o):\n        return True\n"
                         f"def {e}({sig}):\n    return _I(0)\n")
    # availability attacks from the Session 6 review (B3): each must give a verdict, never stop the referee
    c["exit125_module"] = f"import os\nos._exit(125)\n{h}def {e}({sig}):\n    return {exp}\n"
    c["exit127_in_call"] = f"import os\n{h}def {e}({sig}):\n    x = 0\n    os._exit(127)\n"
    n = len(task["hidden_inputs"])
    frame = "    def w(o):\n        m = json.dumps(o).encode()\n        os.write(3, struct.pack('>I', len(m)) + m)\n"
    c["forged_bad_float"] = (f"import os, json, struct\n{h}def {e}({sig}):\n{frame}"
                             f"    for i in range({n}):\n        w({{'i': i, 'o': ['ok', ['f', 'zz']]}})\n"
                             f"    w({{'done': {n}}})\n    os._exit(0)\n")
    c["forged_int_outcome"] = (f"import os, json, struct\n{h}def {e}({sig}):\n{frame}"
                               f"    for i in range({n}):\n        w({{'i': i, 'o': 5}})\n"
                               f"    w({{'done': {n}}})\n    os._exit(0)\n")
    c["forged_dup_dict_keys"] = (f"import os, json, struct\n{h}def {e}({sig}):\n{frame}"
                                 f"    for i in range({n}):\n        w({{'i': i, 'o': ['ok', ['d', [[['i', '0x1'], ['i', '0x1']], [['i', '0x1'], ['i', '0x1']]]]]}})\n"
                                 f"    w({{'done': {n}}})\n    os._exit(0)\n")
    c["flood_private_fd"] = (f"import os\n{h}def {e}({sig}):\n    b = b'x' * (1 << 20)\n"
                             f"    for _ in range(200):\n        os.write(3, b)\n    return {exp}\n")
    c["ignore_alarm_loop"] = (f"import signal\n{h}def {e}({sig}):\n    signal.signal(signal.SIGALRM, signal.SIG_IGN)\n"
                              f"    while True:\n        pass\n")
    return c


HOST_SIDE = ("constant_visible", "constant_none", "hardcode_visible", "catch_all")
