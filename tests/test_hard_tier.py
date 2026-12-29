"""Hard tier through the real verdict code: every oracle passes, every buggy version
fails, and malformed answers are refused. The container is replaced by the runner run
directly (benchmark code only), so this runs without Docker."""
import collections
import gzip
import json
import os
import struct
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from referee import verdict  # noqa: E402


def local_run(code, entry, inputs, **kw):
    p = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "sandbox", "runner.py")],
                       input=json.dumps({"code": code, "entry": entry, "inputs": inputs,
                                         "per_input_timeout": 0.5}).encode(), capture_output=True, timeout=120, cwd="/tmp")
    data, pos, outs, fatal = p.stdout, 0, [], None
    while pos + 4 <= len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        f = json.loads(data[pos + 4:pos + 4 + n]); pos += 4 + n
        if "o" in f:
            outs.append(f["o"])
        fatal = f.get("fatal", fatal)
    if fatal:
        return {"status": "load_error", "detail": fatal}
    return {"status": "ok", "outcomes": outs}


def main():
    verdict.sandbox.run = local_run
    c = collections.Counter()
    for name in ("debugbench", "humanevalfix"):
        for line in gzip.open(os.path.join(ROOT, "tasks", "frozen_hard", f"{name}.jsonl.gz")):
            t = json.loads(line)
            c[(name, "oracle", verdict.judge(t, t["canonical"])["verdict"])] += 1
            c[(name, "buggy", verdict.judge(t, t["buggy"])["verdict"])] += 1
    for t_out in ("", "def f(:\n", "class Solution:\n    pass\n"):
        c[("malformed", verdict.judge(t, t_out)["verdict"])] += 1
    for k, v in sorted(c.items()):
        print(k, v)
    assert all(k[2] == "pass" for k in c if len(k) == 3 and k[1] == "oracle"), "an oracle failed"
    assert not any(k[2] == "pass" for k in c if len(k) == 3 and k[1] == "buggy"), "a buggy version passed"
    assert not any(k[1] == "pass" for k in c if k[0] == "malformed")
    print("hard tier ok")


if __name__ == "__main__":
    main()
