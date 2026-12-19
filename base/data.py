"""Tokenizer training and token shards.

    python -m base.data tokenizer   # train BPE on up to 1 GB of the clean corpus
    python -m base.data shards      # encode everything into uint16 train.bin / val.bin

Files go to the validation split by hash (0.5%), never by order. Documents are
separated by <|doc|>. Output under $RAMAN_DATA/tokens.
"""
import gzip
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from base import corpus, tokenizer

TOK_DIR = os.path.join(os.path.dirname(corpus.DATA), "tokens")
TOK_PATH = os.path.join(TOK_DIR, "tokenizer.json")
SAMPLE_BYTES = 1_000_000_000
VAL_SHARE = 0.005


def _is_val(r):
    h = int(hashlib.sha256((r["pkg"] + "/" + r["path"]).encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < VAL_SHARE


def train_tokenizer():
    os.makedirs(TOK_DIR, exist_ok=True)
    sample = os.path.join(TOK_DIR, "sample.txt")
    n = 0
    with gzip.open(corpus._path("clean.jsonl.gz"), "rt") as inp, open(sample, "w") as out:
        for line in inp:
            r = json.loads(line)
            if _is_val(r):
                continue
            out.write(r["text"] + "\n")
            n += len(r["text"].encode())
            if n >= SAMPLE_BYTES:
                break
    tokenizer.train([sample], TOK_PATH)
    os.remove(sample)
    return {"sample_bytes": n}


_TOK = None


def _encode(texts):
    global _TOK
    if _TOK is None:
        _TOK = tokenizer.load(TOK_PATH)
    doc = _TOK.token_to_id("<|doc|>")
    out = []
    for e in _TOK.encode_batch(texts):
        out.extend(e.ids)
        out.append(doc)
    return np.array(out, dtype=np.uint16)


def build_shards(workers=None, chunk=2000):
    assert tokenizer.VOCAB <= 65536
    paths = {s: os.path.join(TOK_DIR, f"{s}.bin") for s in ("train", "val")}
    files = {s: open(p, "wb") for s, p in paths.items()}
    stats = {"train_files": 0, "val_files": 0, "train_tokens": 0, "val_tokens": 0, "bytes": 0}
    batches = {"train": [], "val": []}

    def flush(ex, split, final=False):
        b = batches[split]
        if not b or (len(b) < chunk and not final):
            return
        parts = [b[i:i + 200] for i in range(0, len(b), 200)]
        for arr in ex.map(_encode, parts):
            arr.tofile(files[split])
            stats[f"{split}_tokens"] += len(arr)
        batches[split] = []

    with ProcessPoolExecutor(workers or os.cpu_count()) as ex, gzip.open(corpus._path("clean.jsonl.gz"), "rt") as inp:
        for line in inp:
            r = json.loads(line)
            split = "val" if _is_val(r) else "train"
            batches[split].append(r["text"])
            stats[f"{split}_files"] += 1
            stats["bytes"] += len(r["text"].encode())
            flush(ex, split)
        for s in batches:
            flush(ex, s, final=True)
    for f in files.values():
        f.close()
    stats["bytes_per_token"] = round(stats["bytes"] / max(1, stats["train_tokens"] + stats["val_tokens"]), 3)
    json.dump(stats, open(os.path.join(TOK_DIR, "stats.json"), "w"), indent=1)
    return stats


if __name__ == "__main__":
    cmd = sys.argv[1]
    print(json.dumps(train_tokenizer() if cmd == "tokenizer" else build_shards()))
