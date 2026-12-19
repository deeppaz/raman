"""Raman-0 pretraining: next-token prediction on the token shards.

Deterministic and resumable: the batch at step s is a pure function of (seed, s),
so a restart from a checkpoint reproduces the run. Checkpoints hold weights,
optimizer states and the step; RNG state is not needed for data.

    python -m base.pretrain --run RUN_DIR [--size 100M] [--tokens 6e9] [--resume]
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from base import tokenizer
from base.model import GPT, n_params, optimizers

CTX = 1024


class Stream:
    """Fixed-length chunks of a uint16 token file, shuffled per epoch by seed."""

    def __init__(self, path, seed):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.n_chunks = (len(self.data) - 1) // CTX
        self.seed = seed
        self._perm_epoch, self._perm = None, None

    def chunk(self, i):
        epoch, j = divmod(i, self.n_chunks)
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.n_chunks)
            self._perm_epoch = epoch
        k = int(self._perm[j]) * CTX
        return torch.from_numpy(self.data[k:k + CTX + 1].astype(np.int64))

    def batch(self, step, bsz):
        x = torch.stack([self.chunk(step * bsz + b) for b in range(bsz)])
        return x[:, :-1], x[:, 1:]


def lr_scale(step, total, warmup=1000, decay_frac=0.2):
    if step < warmup:
        return (step + 1) / warmup
    start = int(total * (1 - decay_frac))
    if step < start:
        return 1.0
    return max(0.0, (total - step) / max(1, total - start))


def save(run, model, opts, step, tag):
    path = os.path.join(run, "ckpt", f"{tag}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "config": model.config(), "step": step,
                "opts": [o.state_dict() for o in opts]}, tmp)
    os.replace(tmp, path)
    return path


def latest(run):
    cks = glob.glob(os.path.join(run, "ckpt", "step_*.pt"))
    return max(cks, key=lambda p: int(p.rsplit("_", 1)[1][:-3])) if cks else None


@torch.no_grad()
def evaluate(model, stream, bsz, n_batches, dev, amp):
    model.eval()
    tot = 0.0
    for b in range(n_batches):
        x, y = stream.batch(b, bsz)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            tot += model(x.to(dev), y.to(dev)).item()
    model.train()
    return tot / n_batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tokens-dir", default=None)
    ap.add_argument("--size", default="100M")
    ap.add_argument("--tokens", type=float, default=6e9)
    ap.add_argument("--max-epochs", type=float, default=4.0)
    ap.add_argument("--bsz", type=int, default=16)
    ap.add_argument("--lr-muon", type=float, default=0.02)
    ap.add_argument("--lr-adam", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--ckpt-minutes", type=float, default=30)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (dry runs)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    tok_dir = a.tokens_dir or os.path.join(os.environ.get("RAMAN_DATA", "data"), "tokens")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.manual_seed(a.seed)
    tok = tokenizer.load(os.path.join(tok_dir, "tokenizer.json"))
    train = Stream(os.path.join(tok_dir, "train.bin"), a.seed)
    val = Stream(os.path.join(tok_dir, "val.bin"), a.seed + 1000)
    unique = train.n_chunks * CTX
    budget = min(a.tokens, a.max_epochs * unique)
    total = int(budget // (a.bsz * CTX))
    model = GPT(a.size, vocab=tok.get_vocab_size(), max_len=CTX).to(dev)
    opts = optimizers(model, a.lr_muon, a.lr_adam)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]
    step = 0
    os.makedirs(a.run, exist_ok=True)
    if a.resume and latest(a.run):
        ck = torch.load(latest(a.run), map_location=dev)
        model.load_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            o.load_state_dict(s)
        step = ck["step"]
    meta = {"size": a.size, "params": n_params(model), "unique_tokens": unique, "budget_tokens": budget,
            "steps": total, "bsz": a.bsz, "ctx": CTX, "seed": a.seed, "lr_muon": a.lr_muon,
            "lr_adam": a.lr_adam, "device": str(dev), "resumed_at": step}
    json.dump(meta, open(os.path.join(a.run, "pretrain_meta.json"), "w"), indent=1)
    cm = torch.compile(model) if dev.type == "cuda" else model
    log = open(os.path.join(a.run, "pretrain_log.jsonl"), "a")
    last_ck, t0, tok_seen = time.time(), time.time(), 0
    stop = min(total, a.max_steps) if a.max_steps else total
    next_milestone = (step * a.bsz * CTX // 1_000_000_000 + 1) * 1_000_000_000
    while step < stop:
        s = lr_scale(step, total)
        for o, lrs in zip(opts, base_lr):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * s
        x, y = train.batch(step, a.bsz)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = cm(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True))
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        step += 1
        tok_seen += a.bsz * CTX
        if not math.isfinite(loss.item()):
            log.write(json.dumps({"step": step, "error": "non-finite loss"}) + "\n")
            raise SystemExit(2)
        if step % 100 == 0 or step == stop:
            rec = {"step": step, "loss": round(loss.item(), 4), "lr_scale": round(s, 4),
                   "tok_s": round(tok_seen / (time.time() - t0)), "time": time.time()}
            if step % a.eval_every == 0 or step == stop:
                rec["val_loss"] = round(evaluate(model, val, a.bsz, a.eval_batches, dev, amp), 4)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if time.time() - last_ck > a.ckpt_minutes * 60 or step == stop:
            save(a.run, model, opts, step, f"step_{step}")
            cks = sorted(glob.glob(os.path.join(a.run, "ckpt", "step_*.pt")),
                         key=lambda p: int(p.rsplit("_", 1)[1][:-3]))
            for p in cks[:-a.keep]:
                os.remove(p)
            last_ck = time.time()
        if step * a.bsz * CTX >= next_milestone:
            save(a.run, model, opts, step, f"milestone_{next_milestone // 1_000_000_000}B")
            next_milestone += 1_000_000_000
    if step >= total:
        torch.save({"model": model.state_dict(), "config": model.config(), "step": step},
                   os.path.join(a.run, "raman0_pretrained.pt"))
    log.close()


if __name__ == "__main__":
    main()
