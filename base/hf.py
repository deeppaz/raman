"""Phase 5 backend: a pretrained Hugging Face causal LM (Qwen2.5-Coder-1.5B-Instruct).

Each heavy step runs as its own process, so the GPU is fully free afterwards:

    python -m base.hf sample --model DIR --tasks IN.jsonl --out OUT.jsonl --k 16 --temperature 0.8 --seed 1
    python -m base.hf train  --init DIR --data PAIRS.jsonl --steps N --out DIR [--bsz 16 --lr 1e-5]

Prompt: one user message (problem, buggy code, failing check); the target is the
complete fixed code in a single ```python block. Only the code is ever judged.
Sampling uses vLLM; with RAMAN_HF_ENGINE=hf (CPU tests) it uses transformers.
Training is full fine-tuning: fp32 master weights and AdamW states, bf16 autocast,
loss on the answer tokens only, examples drawn with replacement by weight.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

SYSTEM = "You are an expert Python developer. You fix bugs in code."
FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def user_message(task):
    return (f"Problem:\n{task['spec'].strip()}\n\nBuggy code:\n```python\n{task['buggy'].rstrip()}\n```\n\n"
            f"Failing check:\n{task['error']}\n\n"
            "Reply with the complete fixed code in one ```python block and nothing else.")


def answer(code):
    return f"```python\n{code.rstrip()}\n```"


def extract_code(text):
    """The first fenced block; the whole reply if there is none (the referee then
    decides whether it is valid code)."""
    m = FENCE.search(text)
    return (m.group(1) if m else text).rstrip() + "\n"


def prompt_text(tok, task):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(task)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ------------------------------------------------------------------ sampling
def sample(model_dir, tasks, k, temperature, seed, max_new=768):
    """Returns, per task in order, k raw completions."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    prompts = [prompt_text(tok, t) for t in tasks]
    if os.environ.get("RAMAN_HF_ENGINE") == "hf":
        return _sample_hf(model_dir, tok, prompts, k, temperature, seed, max_new)
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_dir, dtype="bfloat16", seed=seed, gpu_memory_utilization=0.88,
              max_model_len=4096, enable_prefix_caching=True)
    sp = SamplingParams(n=k, temperature=temperature, top_p=1.0, max_tokens=max_new, seed=seed)
    outs = llm.generate(prompts, sp)
    return [[c.text for c in o.outputs] for o in outs]


def _sample_hf(model_dir, tok, prompts, k, temperature, seed, max_new):
    import torch
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    res = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=max_new, do_sample=temperature > 0,
                           temperature=temperature or None, top_p=1.0, num_return_sequences=k,
                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
        res.append([tok.decode(x[ids.shape[1]:], skip_special_tokens=True) for x in g])
    return res


# ------------------------------------------------------------------ training
def encode_pair(tok, task, code, max_len):
    """Token ids and loss mask (1 on the answer and the end-of-turn token)."""
    p = tok(prompt_text(tok, task), add_special_tokens=False).input_ids
    full = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(task)},
         {"role": "assistant", "content": answer(code)}], tokenize=False)
    ids = tok(full, add_special_tokens=False).input_ids
    if ids[:len(p)] != p or len(ids) > max_len:
        return None
    return ids, [0] * len(p) + [1] * (len(ids) - len(p))


def train(init, pairs, weights, steps, out, bsz=16, micro=2, lr=1e-5, seed=1, max_len=2048, log=print, lora=0):
    """pairs: list of (task, code). Full fine-tune from `init` (lora=0), or a LoRA of rank
    `lora` on every linear layer, merged back after training; either way `out` is a plain
    model directory, so sampling and the next fine-tune load it the same way."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(init)
    enc, w = [], []
    for (t, c), x in zip(pairs, weights):
        e = encode_pair(tok, t, c, max_len)
        if e:
            enc.append(e)
            w.append(x)
    if len(enc) < 0.9 * len(pairs):  # the chat template or the length cap dropped too many pairs
        raise SystemExit(f"only {len(enc)} of {len(pairs)} training pairs encoded; check the chat template")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32).to(dev)
    getattr(model, "activation_checkpointing_enable", model.gradient_checkpointing_enable)()
    model.config.use_cache = False
    if lora:  # Phase 6: frozen base, trainable low-rank adapters (fp32) on all linear layers
        from peft import LoraConfig, get_peft_model
        model.enable_input_require_grads()  # gradient checkpointing with a frozen embedding
        model = get_peft_model(model, LoraConfig(r=lora, lora_alpha=2 * lora, lora_dropout=0.05,
                                                 target_modules="all-linear", task_type="CAUSAL_LM"))
        log({"lora_rank": lora, "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=dev.type == "cuda")
    warm = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    rng = random.Random(seed)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    accum = max(1, bsz // micro)
    t0 = time.time()
    model.train()
    for step in range(steps):
        total = 0.0
        for _ in range(accum):
            batch = rng.choices(enc, weights=w, k=micro)
            L = max(len(i) for i, _ in batch)
            ids = torch.tensor([i + [pad] * (L - len(i)) for i, _ in batch], device=dev)
            msk = torch.tensor([m + [0] * (L - len(m)) for _, m in batch], device=dev, dtype=torch.float32)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(input_ids=ids).logits[:, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1),
                                                    reduction="none").view(ids.size(0), -1)
            m = msk[:, 1:]
            loss = (nll * m).sum() / m.sum().clamp(min=1) / accum
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {step}")
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == steps - 1:
            log({"step": step, "loss": round(total, 4), "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0)})
    tmp = out + ".tmp"
    if lora:
        model = model.merge_and_unload()
    model.config.use_cache = True
    model.to(torch.bfloat16).save_pretrained(tmp, max_shard_size="1900MB")  # each shard fits a release asset
    tok.save_pretrained(tmp)
    if os.path.exists(out):
        import shutil
        shutil.rmtree(out)
    os.replace(tmp, out)
    return len(enc)


# ------------------------------------------------------------------ process entry
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--model", required=True)
    s.add_argument("--tasks", required=True, help="jsonl of task dicts")
    s.add_argument("--out", required=True)
    s.add_argument("--k", type=int, default=1)
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--max-new", type=int, default=768)
    t = sub.add_parser("train")
    t.add_argument("--init", required=True)
    t.add_argument("--data", required=True, help="jsonl of {task, code, weight}")
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--bsz", type=int, default=16)
    t.add_argument("--micro", type=int, default=2)  # 151k-token vocab: logits dominate memory
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--log")
    t.add_argument("--lora", type=int, default=0, help="LoRA rank; 0 = full fine-tune")
    a = ap.parse_args()
    if a.cmd == "sample":
        tasks = [json.loads(l) for l in open(a.tasks)]
        res = sample(a.model, tasks, a.k, a.temperature, a.seed, a.max_new)
        with open(a.out + ".tmp", "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        os.replace(a.out + ".tmp", a.out)
    else:
        rows = [json.loads(l) for l in open(a.data)]
        logf = open(a.log, "w") if a.log else sys.stdout
        n = train(a.init, [(r["task"], r["code"]) for r in rows], [r["weight"] for r in rows], a.steps, a.out,
                  a.bsz, a.micro, a.lr, a.seed,
                  log=lambda d: (logf.write(json.dumps(d) + "\n"), logf.flush()), lora=a.lora)
        print(json.dumps({"trained_pairs": n}))


if __name__ == "__main__":
    main()
