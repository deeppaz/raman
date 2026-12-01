"""Benchmark transformer (Phase 0 only; the real model is designed in Session 2).

Pre-norm decoder, RMSNorm (no params), RoPE, QK-norm, ReLU^2 MLP, no biases, tied embeddings, SDPA.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> (d_model, n_layer, n_head); vocab 16384, so ~52M / ~97M / ~150M parameters
SIZES = {"50M": (512, 14, 8), "100M": (768, 12, 12), "150M": (896, 14, 14)}
VOCAB = 16384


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
        x = x + self.out(y.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.relu(self.up(norm(x))).square())


class GPT(nn.Module):
    def __init__(self, size, max_len=2048):
        super().__init__()
        self.d, self.n_layer, self.n_head = SIZES[size]
        self.emb = nn.Embedding(VOCAB, self.d)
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

    def forward(self, idx, targets=None, caches=None, pos=None, mask=None):
        cos, sin = (self.cos[:idx.size(1)], self.sin[:idx.size(1)]) if pos is None else (self.cos[pos], self.sin[pos])
        x = norm(self.emb(idx))
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, None if caches is None else caches[i], pos, mask)
        x = norm(x)
        if caches is not None:
            x = x[:, -1:]
        logits = F.linear(x, self.emb.weight)
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, VOCAB), targets.reshape(-1))
