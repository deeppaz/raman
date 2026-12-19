"""Re-run referee validation on frozen sets, e.g. on the instance before a run.

    python -m referee.run_validation            # verify hashes, 3 reruns, cheat suite
Exits non-zero on any failure. Uses RAMAN_SANDBOX_IMAGE (default raman-sandbox:local).
"""
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from referee import validate  # noqa: E402
from tasks import split  # noqa: E402


def main():
    frozen = os.path.join(ROOT, "tasks", "frozen")
    root = split.verify(frozen)
    tasks = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(frozen, "*", "*.json")))]
    kept, bad, flaky = validate.per_attempt_checks(tasks, 3)
    table, passed, n = validate.cheat_suite(tasks, 8, 7)
    report = {"root": root, "tasks": len(tasks), "failed": dict(bad), "flaky": flaky,
              "cheat_tasks": n, "cheats_passed": passed}
    print(json.dumps(report, indent=1))
    ok = len(kept) == len(tasks) and not passed
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
