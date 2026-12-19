"""Batched generation with a static KV cache and left padding.

Used by the gate (greedy) and by the self-training loop (sampling). Padding keys
are masked; RoPE is relative, so left-padding offsets do not change attention.
"""
import torch
import torch.nn.functional as F


@torch.inference_mode()
def generate(model, prompts, max_new, end_id, pad_id, temperature=0.0, generator=None):
    """prompts: list of token-id lists. Returns list of generated id lists (without
    the end token). Stops each sequence at end_id."""
    dev = next(model.parameters()).device
    B = len(prompts)
    P = max(len(p) for p in prompts)
    T = min(P + max_new, model.max_len)
    ids = torch.full((B, P), pad_id, dtype=torch.long, device=dev)
    keep = torch.zeros(B, T, dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts):
        ids[i, P - len(p):] = torch.tensor(p, device=dev)
        keep[i, P - len(p):] = True
    keep[:, P:] = True
    hd = model.d // model.n_head
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    caches = [tuple(torch.zeros(B, model.n_head, T, hd, device=dev, dtype=dt) for _ in range(2))
              for _ in range(model.n_layer)]
    causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()

    def mask(rows):
        return (causal[rows][None, None] & keep[:, None, None, :])

    def pick(logits):
        lg = logits[:, -1].float()
        if temperature == 0:
            return lg.argmax(-1, keepdim=True)
        return torch.multinomial(F.softmax(lg / temperature, dim=-1), 1, generator=generator)

    pos = torch.arange(P, device=dev)
    tok = pick(model(ids, caches=caches, pos=pos, mask=mask(slice(0, P))))
    out = [tok]
    done = tok.squeeze(1) == end_id
    for i in range(P, T - 1):
        if bool(done.all()):
            break
        tok = pick(model(tok, caches=caches, pos=torch.tensor([i], device=dev), mask=mask(slice(i, i + 1))))
        tok = torch.where(done[:, None], torch.full_like(tok, end_id), tok)
        out.append(tok)
        done |= tok.squeeze(1) == end_id
    seqs = torch.cat(out, 1).tolist()
    res = []
    for s in seqs:
        res.append(s[:s.index(end_id)] if end_id in s else s)
    return res
