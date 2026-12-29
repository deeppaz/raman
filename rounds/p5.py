"""Phase 5 steps around the loop (docs/phase5-design.md).

    python -m rounds.p5 teach --base QWEN_DIR --out RAMAN_P0_DIR [--epochs 3]
    python -m rounds.p5 eval  --model DIR --name NAME --splits validation,heldout,... --out DIR

teach: Raman-P0 = the pretrained model after L1 teaching on seed half T, the same
pairs Phase 3 taught Raman-0 (base/teach.py --seed-half T), full fine-tune.
eval: greedy evaluation of any model on frozen splits (used for the untaught base
and for the 7B reference). Every non-validation split is a held-out look and is
written to the ledger before it happens, like the loop's evaluations.
"""
import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from base import hf  # noqa: E402
from base.gate import wilson  # noqa: E402
from base.teach import load_pool  # noqa: E402
from referee.verdict import judge_many  # noqa: E402
from rounds.loop import Run, load_split  # noqa: E402


def run_hf(*args):
    p = subprocess.run([sys.executable, "-m", "base.hf", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"base.hf {args[0]} failed:\n{p.stderr[-3000:]}")


def ledger(entry):
    path = os.environ.get("RAMAN_LEDGER", os.path.join(ROOT, "runs", "heldout_ledger.jsonl"))
    with open(path, "a") as fh:
        fh.write(json.dumps({"time": time.time(), **entry}) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def teach(a):
    rows = [{"task": t, "code": t["canonical"], "weight": 1.0} for t in load_pool({"L1"}, "T")]
    steps = math.ceil(a.epochs * len(rows) / a.bsz)
    with tempfile.TemporaryDirectory() as d:
        data = os.path.join(d, "l1_T.jsonl")
        with open(data, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        run_hf("train", "--init", a.base, "--data", data, "--steps", steps, "--out", a.out, "--bsz", a.bsz,
               "--lr", a.lr, "--seed", a.seed, "--log", a.out + ".train_log.jsonl", "--lora", a.lora)
    json.dump({"pairs": len(rows), "steps": steps, "epochs": a.epochs, "lr": a.lr, "bsz": a.bsz, "lora": a.lora,
               "sha256": Run.ckpt_sha(a.out)}, open(a.out + ".teach.json", "w"), indent=1)
    print(f"Raman-P0: {len(rows)} L1 pairs (half T), {steps} steps -> {a.out}")


def evaluate(a):
    splits = a.splits.split(",")
    sets = {sp: load_split(sp) for sp in splits}
    sha = Run.ckpt_sha(a.model)
    for sp in splits:
        if sp != "validation":
            ledger({"run_id": a.run_id, "reason": f"phase 5 {a.name}", "split": sp, "ckpt_sha256": sha,
                    "n": len(sets[sp]), "event": "start"})
    allt = [t for sp in splits for t in sets[sp]]
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "t.jsonl"), "w") as f:
            for t in allt:
                f.write(json.dumps(t) + "\n")
        run_hf("sample", "--model", a.model, "--tasks", os.path.join(d, "t.jsonl"), "--out", os.path.join(d, "o.jsonl"),
               "--k", 1, "--temperature", 0.0, "--seed", 0, "--max-new", a.max_new)
        outs = [hf.extract_code(json.loads(l)[0]) for l in open(os.path.join(d, "o.jsonl"))]
    v = judge_many(list(zip(allt, outs)), workers=a.judge_workers)
    os.makedirs(a.out, exist_ok=True)
    i, summary = 0, {}
    for sp in splits:
        n = len(sets[sp])
        ts, os_, vs = sets[sp], outs[i:i + n], v[i:i + n]
        i += n
        with gzip.open(os.path.join(a.out, f"eval_{sp}_outputs.jsonl.gz"), "wt") as fh:
            for t, o, x in zip(ts, os_, vs):
                fh.write(json.dumps({"task_id": t["task_id"], "output": o, **x}) + "\n")
        by = {}
        for t, x in zip(ts, vs):
            dd = by.setdefault(t["level"], {"n": 0, "pass": 0})
            dd["n"] += 1
            dd["pass"] += x["verdict"] == "pass"
        for dd in by.values():
            dd["rate"] = round(dd["pass"] / dd["n"], 4)
            dd["ci95"] = wilson(dd["pass"], dd["n"])
        k = sum(x["verdict"] == "pass" for x in vs)
        res = {"model": a.name, "split": sp, "n": n, "pass": k, "rate": round(k / n, 4), "by_level": by,
               "valid_rate": round(sum(x["verdict"] not in ("invalid", "empty") for x in vs) / n, 4),
               "per_task": {t["task_id"]: x["verdict"] for t, x in zip(ts, vs)}}
        json.dump(res, open(os.path.join(a.out, f"eval_{sp}.json"), "w"), indent=1)
        if sp != "validation":
            ledger({"run_id": a.run_id, "reason": f"phase 5 {a.name}", "split": sp, "ckpt_sha256": sha,
                    "n": n, "event": "result", "pass": k, "rate": res["rate"]})
        summary[sp] = {"rate": res["rate"], "valid_rate": res["valid_rate"]}
    print(json.dumps({a.name: summary}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--base", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=float, default=3.0)
    t.add_argument("--bsz", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--lora", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--splits", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--run-id", default="")
    e.add_argument("--max-new", type=int, default=768)
    e.add_argument("--judge-workers", type=int)
    a = ap.parse_args()
    teach(a) if a.cmd == "teach" else evaluate(a)


if __name__ == "__main__":
    main()
