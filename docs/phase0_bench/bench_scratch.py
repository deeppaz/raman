"""Phase 0 v2 benchmark. One measurement per process. Runs in the PyTorch container.

train: random tokens, bf16 autocast, torch.compile, Muon (2D block weights) + fused AdamW (embedding).
gen:   static KV cache, compiled decode step, fixed prompt/new lengths, temperature sampling.
check: overfit one batch; cached greedy decoding must match uncached forward.
"""
import argparse
import json
import subprocess
import time

import torch
import torch.nn.functional as F

from model import GPT, SIZES, VOCAB

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["train", "gen", "check"])
p.add_argument("--size", choices=list(SIZES), default="50M")
p.add_argument("--bs", type=int, default=16)
p.add_argument("--ctx", type=int, default=1024)
p.add_argument("--steps", type=int, default=40)
p.add_argument("--opt", choices=["muon", "adamw"], default="muon")
p.add_argument("--prompt", type=int, default=512)
p.add_argument("--new", type=int, default=256)
p.add_argument("--cap", type=float, default=0.78, help="fraction of 16 GB; WDDM would otherwise spill to RAM silently")
a = p.parse_args()

torch.manual_seed(0)
torch.set_float32_matmul_precision("high")
torch.cuda.set_per_process_memory_fraction(a.cap)
dev = "cuda"


def smi():
    q = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(q).split()[0])


def optimizers(m, kind):
    blk = [x for b in m.blocks for x in b.parameters()]
    if kind == "adamw":
        return [torch.optim.AdamW(m.parameters(), lr=3e-4, fused=True)]
    return [torch.optim.Muon(blk, lr=1e-3, weight_decay=0.0), torch.optim.AdamW(m.emb.parameters(), lr=3e-4, fused=True)]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def train():
    base = smi()
    m = GPT(a.size, a.ctx).to(dev)
    n = sum(x.numel() for x in m.parameters())
    opts = optimizers(m, a.opt)
    cm = torch.compile(m)
    data = torch.randint(0, VOCAB, (8, a.bs, a.ctx + 1), device=dev)
    res = {"size": a.size, "params_m": round(n / 1e6, 1), "bs": a.bs, "ctx": a.ctx, "opt": a.opt}
    ts = []
    try:
        for i in range(a.steps):
            t = sync()
            d = data[i % 8]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = cm(d[:, :-1], d[:, 1:])
            loss.backward()
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            ts.append(sync() - t)
        s = sorted(ts[10:])
        med = s[len(s) // 2]
        res.update(step_ms=round(med * 1e3, 1), tok_s=round(a.bs * a.ctx / med), first_step_s=round(ts[0], 1),
                   alloc_mib=torch.cuda.max_memory_allocated() >> 20, reserved_mib=torch.cuda.max_memory_reserved() >> 20,
                   smi_before=base, smi_after=smi(), finite=bool(loss.isfinite()))
    except torch.OutOfMemoryError:
        res["oom"] = True
    print("RESULT", json.dumps(res), flush=True)


def make_caches(m, B, T):
    hd = m.d // m.n_head
    return [tuple(torch.zeros(B, m.n_head, T, hd, device=dev, dtype=torch.bfloat16) for _ in range(2))
            for _ in range(m.n_layer)]


def sample(logits, temp):
    lg = logits[:, -1].float()
    if temp == 0:
        return lg.argmax(-1, keepdim=True)
    return torch.multinomial(F.softmax(lg / temp, dim=-1), 1)


@torch.inference_mode()
def generate(m, step, prompt, new, temp):
    B, P = prompt.shape
    T = P + new
    caches = make_caches(m, B, T)
    causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
    t0 = sync()
    pos = torch.arange(P, device=dev)
    tok = sample(m(prompt, caches=caches, pos=pos, mask=causal[:P]), temp)
    t1 = sync()
    out = [tok]
    for i in range(P, T - 1):
        pos = torch.tensor([i], device=dev)
        tok = sample(step(tok, caches=caches, pos=pos, mask=causal[i:i + 1]), temp).clone()
        out.append(tok)
    t2 = sync()
    return torch.cat(out, 1), t1 - t0, t2 - t1


def gen():
    base = smi()
    m = GPT(a.size, a.prompt + a.new).to(dev).to(torch.bfloat16).eval()
    step = torch.compile(m)
    prompt = torch.randint(0, VOCAB, (a.bs, a.prompt), device=dev)
    res = {"size": a.size, "bs": a.bs, "prompt": a.prompt, "new": a.new}
    try:
        generate(m, step, prompt, 24, 0.8)  # warm-up, short
        generate(m, step, prompt, a.new, 0.8)  # warm-up at the measured cache shape
        torch.cuda.reset_peak_memory_stats()
        runs = [generate(m, step, prompt, a.new, 0.8)[1:] for _ in range(3)]
        pre, dec = sorted(runs, key=sum)[1]
        res.update(prefill_s=round(pre, 3), decode_s=round(dec, 2), decode_tok_s=round(a.bs * (a.new - 1) / dec),
                   total_out_tok_s=round(a.bs * a.new / (pre + dec)), attempts_s=round(a.bs / (pre + dec), 1),
                   alloc_mib=torch.cuda.max_memory_allocated() >> 20, reserved_mib=torch.cuda.max_memory_reserved() >> 20,
                   smi_before=base, smi_after=smi())
    except torch.OutOfMemoryError:
        res["oom"] = True
    print("RESULT", json.dumps(res), flush=True)


def check():
    m = GPT(a.size, 256).to(dev)
    opts = optimizers(m, "muon")
    d = torch.randint(0, VOCAB, (4, 129), device=dev)
    losses = []
    for _ in range(150):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(d[:, :-1], d[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        losses.append(loss.item())
    # Cached decode must reproduce the memorized continuation and the uncached argmax path.
    m.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        got, _, _ = generate(m, m, d[:, :64], 32, 0)
        seq = d[:, :64]
        for _ in range(32):
            seq = torch.cat([seq, m(seq)[:, -1:].argmax(-1)], 1)
    print("RESULT", json.dumps({"size": a.size, "loss_first": round(losses[0], 3), "loss_last": round(losses[-1], 4),
          "cached_eq_uncached": round((got == seq[:, 64:]).float().mean().item(), 4),
          "cached_eq_memorized": round((got == d[:, 64:96]).float().mean().item(), 4)}), flush=True)


{"train": train, "gen": gen, "check": check}[a.mode]()
