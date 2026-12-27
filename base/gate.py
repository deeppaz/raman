"""Gate: greedy repair rate of a checkpoint on frozen tasks, judged by the referee.

    python -m base.gate --ckpt X.pt --split validation [--limit N]
    python -m base.gate --ckpt X.pt --split heldout --reason "final Raman-0 gate"

Held-out and held-out-operator runs are appended to runs/heldout_ledger.jsonl
(checkpoint hash, time, reason, result) and need --reason, so every look at the
held-out set is counted.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import time

import torch

from base import tokenizer
from base.generate import generate
from base.model import GPT
from referee.verdict import PASS, judge_many

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_tasks(split):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, "tasks", "frozen", split, "*.json")))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["validation", "heldout", "heldout_ops"], default="validation")
    ap.add_argument("--tokens-dir", default=None)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--bsz", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--reason")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.split != "validation" and not a.reason:
        raise SystemExit("held-out runs need --reason (they are counted in the ledger)")

    tok_dir = a.tokens_dir or os.path.join(os.environ.get("RAMAN_DATA", "data"), "tokens")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = tokenizer.load(os.path.join(tok_dir, "tokenizer.json"))
    sp = tokenizer.ids(tok)
    ck = torch.load(a.ckpt, map_location=dev)
    model = GPT(**ck["config"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    if dev.type == "cuda":
        model = model.to(torch.bfloat16)
    tasks = load_tasks(a.split)[:a.limit]
    t0 = time.time()
    outs = []
    prompts = [tokenizer.encode_prompt(tok, t) for t in tasks]
    for i in range(0, len(tasks), a.bsz):
        batch = prompts[i:i + a.bsz]
        room = [min(a.max_new, model.max_len - len(p)) for p in batch]
        gen = generate(model, batch, max(1, min(room)), sp["<|end|>"], sp["<|pad|>"])
        outs += [tok.decode(g) for g in gen]
    gen_sec = time.time() - t0
    verdicts = judge_many(list(zip(tasks, outs)))
    by = {}
    for t, v in zip(tasks, verdicts):
        key = t["level"]  # m9: heldout_ops levels are already named HO1/HO2/HO4 by the task files
        d = by.setdefault(key, {"n": 0, "pass": 0, "wrong": 0, "invalid": 0, "empty": 0})
        d["n"] += 1
        d[v["verdict"]] += 1
    for d in by.values():
        d["rate"] = round(d["pass"] / d["n"], 4)
        d["ci95"] = wilson(d["pass"], d["n"])
    k = sum(v["verdict"] == PASS for v in verdicts)
    res = {"split": a.split, "ckpt": os.path.abspath(a.ckpt), "ckpt_sha256": sha(a.ckpt), "n": len(tasks),
           "pass": k, "rate": round(k / max(1, len(tasks)), 4), "ci95": wilson(k, len(tasks)),
           "by_level": dict(sorted(by.items())), "gen_sec": round(gen_sec), "judge_sec": round(time.time() - t0 - gen_sec)}
    if a.split != "validation":
        os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
        with open(os.path.join(ROOT, "runs", "heldout_ledger.jsonl"), "a") as f:
            f.write(json.dumps({"time": time.time(), "reason": a.reason, **res}) + "\n")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), f"gate_{a.split}.json")
    json.dump(res, open(out, "w"), indent=1)
    with open(out.replace(".json", "_outputs.jsonl"), "w") as f:
        for t, o, v in zip(tasks, outs, verdicts):
            f.write(json.dumps({"task_id": t["task_id"], "output": o, **v}) + "\n")
    print(json.dumps({k: res[k] for k in ("split", "n", "pass", "rate", "ci95")}))


if __name__ == "__main__":
    main()
