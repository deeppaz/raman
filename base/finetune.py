"""Fine-tune from a checkpoint on weighted (prompt, fix) pairs plus corpus batches.

Shared by every arm of the loop so arms differ only in their pairs. The order is
a pure function of (seed, step): pairs are drawn with replacement in proportion
to their weights, and a fixed share of steps are plain corpus batches.
"""
import os
import random

import numpy as np
import torch

from base.model import GPT, optimizers
from base.pretrain import lr_scale
from base.teach import collate


def finetune(init, pairs, weights, steps, corpus, pad, out, bsz=16, corpus_share=0.15,
             lr_muon=0.002, lr_adam=3e-4, seed=1, log=None):
    """pairs: list of (prompt_ids, fix_ids incl. end token); weights: same length.
    corpus: a pretrain.Stream. Writes a weights-only checkpoint to `out`."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.manual_seed(seed)
    ck = torch.load(init, map_location=dev)
    model = GPT(**ck["config"]).to(dev)
    model.load_state_dict(ck["model"])
    model.train()
    opts = optimizers(model, lr_muon, lr_adam)
    base_lr = [[g["lr"] for g in o.param_groups] for o in opts]
    p = np.asarray(weights, dtype=np.float64)
    p = p / p.sum()
    rng = np.random.default_rng(seed)
    corpus_i = 0
    for step in range(steps):
        s = lr_scale(step, steps, warmup=min(200, max(1, steps // 10)))
        for o, lrs in zip(opts, base_lr):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * s
        if random.Random(seed * 1_000_003 + step).random() < corpus_share:
            x, y = corpus.batch(corpus_i, bsz)
            corpus_i += 1
            m = None
        else:
            idx = rng.choice(len(pairs), size=bsz, p=p)
            x, y, m = collate([pairs[i] for i in idx], pad)
            m = m.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = model(x.to(dev), y.to(dev), loss_mask=m)
        if not torch.isfinite(loss):  # m6
            raise SystemExit(f"finetune: non-finite loss at step {step}")
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if log and ((step + 1) % 100 == 0 or step + 1 == steps):
            log({"step": step + 1, "loss": round(loss.item(), 4), "corpus": m is None})
    torch.save({"model": model.state_dict(), "config": model.config(), "step": steps}, out + ".tmp")
    os.replace(out + ".tmp", out)  # M6: a crash never leaves a half-written model.pt
    return out
