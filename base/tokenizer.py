"""Byte-level BPE, 16,384 entries, trained on the cleaned corpus only."""
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL = ["<|doc|>", "<|task|>", "<|buggy|>", "<|error|>", "<|fixed|>", "<|end|>", "<|pad|>"]
VOCAB = 16384


def train(files, out_path, vocab=VOCAB):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIAL, min_frequency=2,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train(files, tr)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok.save(out_path)
    return tok


def load(path):
    return Tokenizer.from_file(path)


def ids(tok):
    return {s: tok.token_to_id(s) for s in SPECIAL}


def encode_prompt(tok, task):
    """Prompt tokens for a task, built from parts so special tokens are exact."""
    sp = ids(tok)
    return ([sp["<|task|>"]] + tok.encode(task["spec"]).ids + [sp["<|buggy|>"]] + tok.encode(task["buggy"]).ids
            + [sp["<|error|>"]] + tok.encode(task["error"]).ids + [sp["<|fixed|>"]])
