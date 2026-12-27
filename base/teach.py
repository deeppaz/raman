"""Teach Raman-0 the task format on train-pool repair pairs (L1 by default).

Each example is <prompt><|fixed|> canonical <|end|>; loss only on the fix and the
end token. 15% of batches are plain corpus batches so the base does not drift.
LR is 0.1x pretraining. Order is a pure function of (seed, step).

    python -m base.teach --run RUN_DIR --init RUN_DIR/raman0_pretrained.pt [--levels L1]
"""
import argparse
import gzip
import json
import os
import random
import time

import torch

from base import tokenizer
from base.model import GPT, optimizers
from base.pretrain import CTX, Stream, lr_scale

POOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tasks", "train_pool.jsonl.gz")


HALVES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tasks", "seed_halves.json")


def load_pool(levels, half=None):
    """Train-pool tasks at these levels; half "T" or "R" keeps only that half's seeds (M4)."""
    keep = None
    if half:
        keep = {s for s, h in json.load(open(HALVES))["seed_half"].items() if h == half}
    with gzip.open(POOL, "rt") as f:
        return [t for t in map(json.loads, f) if t["level"] in levels and (keep is None or t["seed_id"] in keep)]


def pair(tok, task):
    sp = tokenizer.ids(tok)
    p = tokenizer.encode_prompt(tok, task)
    y = tok.encode(task["canonical"].rstrip() + "\n").ids + [sp["<|end|>"]]
    return p, y


def build_pairs(tok, tasks, ctx=CTX):
    out, dropped = [], 0
    for t in tasks:
        p, y = pair(tok, t)
        if len(p) + len(y) > ctx + 1:
            dropped += 1
            continue
        out.append((p, y))
    return out, dropped


def collate(pairs, pad):
    L = max(len(p) + len(y) for p, y in pairs) - 1
    x = torch.full((len(pairs), L), pad, dtype=torch.long)
    t = torch.full((len(pairs), L), pad, dtype=torch.long)
    m = torch.zeros(len(pairs), L, dtype=torch.bool)
    for i, (p, y) in enumerate(pairs):
        s = torch.tensor(p + y)
        x[i, :len(s) - 1] = s[:-1]
        t[i, :len(s) - 1] = s[1:]
        m[i, len(p) - 1:len(s) - 1] = True
    return x, t, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--tokens-dir", default=None)
    ap.add_argument("--levels", default="L1")
    ap.add_argument("--seed-half", choices=["T", "R"], help="teach only on this half of the seeds")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bsz", type=int, default=16)
    ap.add_argument("--corpus-share", type=float, default=0.15)
    ap.add_argument("--lr-muon", type=float, default=0.002)
    ap.add_argument("--lr-adam", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out", default="raman0_l1.pt")
    a = ap.parse_args()

    tok_dir = a.tokens_dir or os.path.join(os.environ.get("RAMAN_DATA", "data"), "tokens")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    tok = tokenizer.load(os.path.join(tok_dir, "tokenizer.json"))
    pad = tok.token_to_id("<|pad|>")
    pairs, dropped = build_pairs(tok, load_pool(set(a.levels.split(",")), a.seed_half))
    corpus = Stream(os.path.join(tok_dir, "train.bin"), a.seed + 7)
    ck = torch.load(a.init, map_location=dev)
    model = GPT(**ck["config"]).to(dev)
    model.load_state_dict(ck["model"])
    opts = optimizers(model, a.lr_muon, a.lr_adam)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]
    task_steps = int(a.epochs * len(pairs) / a.bsz)
    total = int(task_steps / (1 - a.corpus_share))
    stop = min(total, a.max_steps) if a.max_steps else total
    os.makedirs(a.run, exist_ok=True)
    json.dump({"pairs": len(pairs), "dropped_too_long": dropped, "levels": a.levels, "seed_half": a.seed_half, "steps": total,
               "bsz": a.bsz, "epochs": a.epochs, "corpus_share": a.corpus_share, "init": a.init},
              open(os.path.join(a.run, "teach_meta.json"), "w"), indent=1)
    log = open(os.path.join(a.run, "teach_log.jsonl"), "a")
    rng = random.Random(a.seed)
    order, cursor, corpus_i, t0 = [], 0, 0, time.time()
    for step in range(stop):
        s = lr_scale(step, total, warmup=min(200, total // 10))
        for o, lrs in zip(opts, base_lr):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * s
        is_corpus = random.Random(a.seed * 1_000_003 + step).random() < a.corpus_share
        if is_corpus:
            x, y = corpus.batch(corpus_i, a.bsz)
            corpus_i += 1
            m = None
        else:
            if cursor + a.bsz > len(order):
                order = list(range(len(pairs)))
                rng.shuffle(order)
                cursor = 0
            x, y, m = collate([pairs[i] for i in order[cursor:cursor + a.bsz]], pad)
            cursor += a.bsz
            m = m.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = model(x.to(dev), y.to(dev), loss_mask=m)
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0 or step + 1 == stop:
            log.write(json.dumps({"step": step + 1, "loss": round(loss.item(), 4), "corpus": is_corpus,
                                  "sec": round(time.time() - t0)}) + "\n")
            log.flush()
    torch.save({"model": model.state_dict(), "config": model.config(), "step": stop},
               os.path.join(a.run, a.out))


if __name__ == "__main__":
    main()
