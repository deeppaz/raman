"""Raman-0 model: the Phase 0 architecture, with configurable size and vocabulary.

Pre-norm decoder, RMSNorm (no params), RoPE, QK-norm, ReLU^2 MLP, no biases, tied
embeddings, SDPA. "100M" is the Session 2 choice (97,517,568 parameters at
vocab 16,384). "tiny" exists only for CPU dry runs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"tiny": (64, 2, 2), "50M": (512, 14, 8), "100M": (768, 12, 12), "150M": (896, 14, 14)}


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def forward(self, x, cos, sin, cache=None, pos=None, mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(norm(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = norm(rope(q, cos, sin)), norm(rope(k, cos, sin))
        if cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            ck, cv = cache
            ck.index_copy_(2, pos, k.to(ck.dtype))
            cv.index_copy_(2, pos, v.to(cv.dtype))
            y = F.scaled_dot_product_attention(q.to(ck.dtype), ck, cv, attn_mask=mask)
        x = x + self.out(y.to(x.dtype).transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.relu(self.up(norm(x))).square())


class GPT(nn.Module):
    def __init__(self, size="100M", vocab=16384, max_len=1024):
        super().__init__()
        self.size, self.vocab, self.max_len = size, vocab, max_len
        self.d, self.n_layer, self.n_head = SIZES[size]
        self.emb = nn.Embedding(vocab, self.d)
        self.blocks = nn.ModuleList(Block(self.d, self.n_head) for _ in range(self.n_layer))
        nn.init.normal_(self.emb.weight, std=0.02)
        for b in self.blocks:
            nn.init.zeros_(b.out.weight)
            nn.init.zeros_(b.down.weight)
        hd = self.d // self.n_head
        f = 1.0 / (10000 ** (torch.arange(0, hd, 2) / hd))
        t = torch.outer(torch.arange(max_len), f)
        self.register_buffer("cos", t.cos(), persistent=False)
        self.register_buffer("sin", t.sin(), persistent=False)

    def config(self):
        return {"size": self.size, "vocab": self.vocab, "max_len": self.max_len}

    def forward(self, idx, targets=None, caches=None, pos=None, mask=None, loss_mask=None):
        if pos is None:
            cos, sin = self.cos[:idx.size(1)], self.sin[:idx.size(1)]
        else:
            cos, sin = self.cos[pos], self.sin[pos]
        x = norm(self.emb(idx))
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, None if caches is None else caches[i], pos, mask)
        x = norm(x)
        if caches is not None:
            x = x[:, -1:]
        logits = F.linear(x, self.emb.weight)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, self.vocab), targets.reshape(-1), reduction="none")
        if loss_mask is None:
            return loss.mean()
        m = loss_mask.reshape(-1).float()
        return (loss * m).sum() / m.sum().clamp(min=1)


def optimizers(model, lr_muon, lr_adam, weight_decay=0.0):
    """Muon for 2D block matrices, AdamW for the (tied) embedding, as in Phase 0."""
    blocks = [p for p in model.blocks.parameters() if p.ndim == 2]
    fused = next(model.parameters()).is_cuda
    return [torch.optim.Muon(blocks, lr=lr_muon, weight_decay=weight_decay),
            torch.optim.AdamW(model.emb.parameters(), lr=lr_adam, fused=fused)]


def n_params(model):
    return sum(p.numel() for p in model.parameters())
