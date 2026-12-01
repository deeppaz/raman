"""Host side of the Phase 0 smoke sandbox: one locked-down, disposable container per batch."""
import json
import pathlib
import subprocess

IMAGE = "python:3.12-slim"
WORKER = pathlib.Path(__file__).with_name("sandbox_worker.py").read_text(encoding="utf-8")


def run_batch(jobs):
    cmd = ["docker", "run", "--rm", "-i", "--pull", "never", "--network", "none", "--read-only",
           "--tmpfs", "/tmp:size=64m,mode=1777", "--user", "65534:65534", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--memory", "2g", "--memory-swap", "2g",
           "--cpus", "6", "--pids-limit", "128", IMAGE, "python", "-c", WORKER]
    data = "".join(json.dumps(j) + "\n" for j in jobs)
    p = subprocess.run(cmd, input=data, capture_output=True, text=True, encoding="utf-8", timeout=1800)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    out = {r["id"]: r for r in map(json.loads, p.stdout.splitlines())}
    assert len(out) == len(jobs), (len(out), len(jobs))
    return out
