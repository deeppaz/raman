"""Runs INSIDE the sandbox container. Jobs (JSONL) on stdin, verdicts (JSONL) on stdout.

Phase 0 smoke only. This is not the Phase 1 referee: it has no cheat suite.
"""
import json
import os
import resource
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

TIMEOUT = 10


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT, TIMEOUT))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))


def run(job):
    nonce = secrets.token_hex(16)  # exit code alone would let os._exit(0) pass
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        path = os.path.join(d, "t.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(job["code"] + f"\nprint('{nonce}')\n")
        try:
            p = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True,
                               errors="replace", timeout=TIMEOUT, preexec_fn=limits,
                               stdin=subprocess.DEVNULL)
            ok = p.returncode == 0 and p.stdout.strip().endswith(nonce)
            err = p.stderr[-1500:]
        except subprocess.TimeoutExpired:
            ok, err = False, "TimeoutExpired"
    return {"id": job["id"], "ok": ok, "err": err}


jobs = [json.loads(line) for line in sys.stdin if line.strip()]
with ThreadPoolExecutor(6) as ex:
    for r in ex.map(run, jobs):
        print(json.dumps(r), flush=True)
