"""Rebuild a rounds run's saved state on a fresh machine from raman-runs, so
`run.sh rounds --resume` continues it there instead of starting over.

    python3 ops/restore_run.py RESULTS_RUN_DIR RUNS RUN_ID

Copies the synced round files, downloads Raman-0_T and the round models from
the run's release, checks Raman-0_T's sha256 against the held-out ledger, and
recreates a step's .done marker only where that step's outputs are present.
The ledger is restored too, so later held-out looks append to the full record.
Only the standard library: it runs before the venv exists.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ("A2", "B", "C", "D")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    src, runs, run_id = sys.argv[1:4]
    if os.path.exists(os.path.join(runs, "rounds", "loop_config.json")):
        raise SystemExit("restore: this machine already has the run's state; nothing to do")
    for sub in ("rounds", "teach_T"):
        if os.path.isdir(os.path.join(src, sub)):
            shutil.copytree(os.path.join(src, sub), os.path.join(runs, sub), dirs_exist_ok=True)
    rd = os.path.join(runs, "rounds")

    # models from the run's release
    rounds = sorted(int(d.split("_")[-1]) for d in os.listdir(rd) if d.startswith("round_"))
    want = {"raman0_T.pt": os.path.join(runs, "teach_T", "raman0_T.pt")}
    for r in rounds:
        for a in ARMS:
            if os.path.exists(os.path.join(rd, f"round_{r}", a, "train_log.jsonl")):
                want[f"round_{r}_{a}_model.pt"] = os.path.join(rd, f"round_{r}", a, "model.pt")
    tmp = os.path.join(runs, ".restore")
    subprocess.run([sys.executable, os.path.join(HERE, "fetch_release.py"), run_id, tmp, *want], check=True)
    for n, dest in want.items():
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.replace(os.path.join(tmp, n), dest)

    # the Raman-0 that arm A was judged with must be byte-identical
    ledger = os.path.join(src, "heldout_ledger.jsonl")
    looks = [json.loads(l) for l in open(ledger)] if os.path.exists(ledger) else []
    a_sha = {e["ckpt_sha256"] for e in looks if e.get("run_id") == run_id and e.get("reason", "").endswith("arm A")}
    got = sha(want["raman0_T.pt"])
    if a_sha and got not in a_sha:
        raise SystemExit(f"restore: raman0_T.pt sha {got[:12]} differs from the ledger's {sorted(a_sha)}")
    print(f"restore: raman0_T.pt sha256 {got[:12]} matches the ledger", flush=True)

    # .done markers, only where the outputs exist
    marks = []
    for r in rounds:
        d = os.path.join(rd, f"round_{r}")
        has = lambda *p: os.path.exists(os.path.join(d, *p))
        steps = [("probe", has("probe.json")), ("tasks", has("tasks.json")),
                 ("B/attempts", has("B", "attempts.jsonl.gz") and has("B", "audit.json")),
                 ("C/attempts", has("C", "attempts.jsonl.gz")), ("B/greedy", has("B", "greedy.json"))]
        steps += [(f"{a}/data", has(a, "data.jsonl")) for a in ("B", "C", "D")]
        steps += [(f"{a}/train", has(a, "model.pt") and has(a, "train_log.jsonl")) for a in ARMS]
        for f in glob.glob(os.path.join(d, "*", "eval_*.json")):
            a, s = f.split(os.sep)[-2], os.path.basename(f)[:-5]
            steps.append((f"{a}/{s}", os.path.exists(f[:-5] + "_outputs.jsonl.gz")))
        steps.append(("round", has("report.json")))
        for name, ok in steps:
            if ok:
                open(os.path.join(d, name + ".done"), "w").write("restored")
                marks.append(f"round_{r}/{name}")
    print("restore: marked " + ", ".join(marks), flush=True)

    # the ledger: the run's copy holds the repo's entries plus this run's looks
    mine = os.path.join(HERE, "..", "runs", "heldout_ledger.jsonl")
    old = open(mine).read() if os.path.exists(mine) else ""
    new = open(ledger).read() if os.path.exists(ledger) else ""
    if new.startswith(old):
        shutil.copy(ledger, mine)
    else:
        raise SystemExit("restore: the run's ledger does not extend the repo's; not overwriting it")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
