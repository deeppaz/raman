# Phase 0 (SPEC v2, Session 1)

Date: 2026-12-01. Status: waiting for approval.

## Result

- **Stack:** plain PyTorch 2.15.0 in Docker, our own nanoGPT-style code, Muon + AdamW, bf16,
  `torch.compile`, SDPA.
- **All three sizes fit.** Measured throughput allows 11.1 B, 7.4 B and 4.7 B training tokens per day at
  50M, 100M and 150M parameters (Muon, batch 16).
- **One full self-training sampling pass** (2000 tasks x k=16 = 32,000 attempts) takes roughly 8, 10 and
  14 minutes of GPU time. Generation is not the bottleneck at any size.
- **Suggestion, not a decision (Session 2 decides):** 100M. 150M trains but at batch 16 it leaves little VRAM margin.

## Environment

| Item | Found |
|---|---|
| OS / CPU / RAM | Windows 11 Pro 26300 / 9800X3D, 8C/16T / 31.2 GB |
| GPU | RTX 5070 Ti, 16303 MiB, driver 621.40 (CUDA UMD 13.5), 300 W |
| Free VRAM | 13.5 to 14.4 GB; the Windows desktop holds 1.9 to 3.2 GB and this varies |
| WSL2 | 2.6.3, kernel 6.6.87; no Linux distro, only `docker-desktop` (default; none needed) |
| Docker | 29.4.0 (Linux engine), VM limited to 15.2 GB RAM; GPU passthrough verified |
| Disk | 202 GB free at start, ~124 GB free at the end (see Docker note) |
| Host CUDA toolkit | none, not needed |

Nothing was installed on the host. Docker Desktop was stopped at the start and was started for this work;
other projects' containers with `unless-stopped` came up with it and were left alone. They use about 0.35 GB RAM and
no GPU.

## Stack choice

| Option | Decision | Reason |
|---|---|---|
| Plain PyTorch, own code | **chosen** | Smallest code to audit; every weight and data path ours |
| nanoGPT repo | rejected | README: "now very old and deprecated", points to nanochat |
| nanochat | idea source only | MIT, active, but a full chat pipeline around one recipe; its Flash Attention 3 path and extras (value embeddings, smear, sliding windows) are more than a 100M model needs |
| modded-nanogpt | idea source only | Tuned and timed for 8x H100, patched FA3 kernels, pinned torch 2.10 |

Taken from current practice (nanochat `gpt.py`, modded-nanogpt README): RMSNorm without parameters, RoPE, QK-norm,
ReLU^2, no biases, Muon for 2D block matrices and AdamW for embeddings. `torch.optim.Muon` is documented in 2.15
and restricted to 2D hidden-layer weights, so no third-party optimizer is needed. The benchmark ties embeddings
(nanochat unties them); at a 16k vocabulary untying costs 8 to 15 M parameters.

Image: `pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime`
(`sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5`). `sm_120` kernels and bf16 confirmed.

## Measurements

Scripts and raw data: `docs/phase0_bench/` (`sweep.sh`, `results.jsonl`, `adamw_extra.jsonl`, `sustained.jsonl`).
Context 1024, vocab 16384, random tokens, no padding, one process per measurement. Peak VRAM is PyTorch
**reserved** memory; add the desktop's 2 to 3 GB for the total on the card. The process was capped at 78% of VRAM
so that overflow fails as OOM instead of silently spilling to system RAM under WDDM; "OOM" means over that cap.

Training (median step after 10 warm-up steps):

| Size | Batch | Optimizer | tok/s | Peak VRAM (MiB) |
|---|---|---|---|---|
| 52.4M | 8 | Muon | 108,861 | 3,778 |
| 52.4M | 16 | Muon | 128,856 | 7,128 |
| 52.4M | 16 | AdamW | 161,918 | 7,142 |
| 97.5M | 8 | Muon | 74,051 | 5,400 |
| 97.5M | 16 | Muon | 86,631 | 9,178 |
| 97.5M | 8 | AdamW | 97,683 | 5,812 |
| 97.5M | 16 | AdamW | 98,484 | 9,506 |
| 149.6M | 8 | Muon | 49,859 | 7,170 |
| 149.6M | 16 | Muon | 53,935 | 12,392 |
| 149.6M | 8 | AdamW | 62,021 | 7,736 |
| 149.6M | 16 | AdamW | OOM | - |

Batch 32 and 64 are OOM at every size. Muon costs a fixed amount per optimizer step, so gradient accumulation
should recover part of the AdamW gap (not measured).

Sustained (1000 steps, Muon): 97.5M batch 16 at 85,114 tok/s (1.8% below the short run), 149.6M batch 8 at
49,403 tok/s (0.9% below). The GPU peaked near 64 C, 248 W, 2.84 GHz during the 97.5M run. No throttling in about
3 minutes; multi-hour behaviour is not measured.

Batched generation (512-token prompt + 256 new tokens, temperature sampling, static KV cache, bf16, median of 3):

| Size | Batch | Output tok/s (incl. prefill) | Attempts/s | Peak VRAM (MiB) | 32k attempts |
|---|---|---|---|---|---|
| 52.4M | 64 | 11,465 | 44.8 | 3,148 | 11.9 min |
| 52.4M | 128 | 16,466 | 64.3 | 6,148 | 8.3 min |
| 52.4M | 256 | 18,860 | 73.7 | 12,060 | 7.2 min |
| 97.5M | 64 | 11,219 | 43.8 | 4,396 | 12.2 min |
| 97.5M | 128 | 13,308 | 52.0 | 8,356 | 10.3 min |
| 97.5M | 256 | 15,470 | 60.4 | 11,322 | 8.8 min |
| 149.6M | 64 | 8,305 | 32.4 | 5,836 | 16.5 min |
| 149.6M | 128 | 9,827 | 38.4 | 10,986 | 13.9 min |

Batch 512 is OOM at every size, and 256 at 149.6M. Every sequence decodes all 256 tokens: there is no early stop.
Real fixes may be shorter or longer, and sandbox time is not included.

Correctness check, run at all three sizes: overfitting one batch reaches loss 0.002 to 0.016, and cached greedy
decoding matches uncached decoding token for token (32 tokens, 4 sequences).

Not measured: data loading, contexts other than 1024, gradient accumulation, checkpointing.

## Carried over from v1

| Item | Status under v2 |
|---|---|
| Environment checks, GPU passthrough | useful |
| `docs/phase0_bench/sandbox.py`, `sandbox_worker.py` | useful as a prototype for Session 3 (gaps below) |
| `docs/phase0_bench/score.py` | partly: batching and Wilson CI yes; answer extraction assumes chat-style fences |
| Referee spot check | useful evidence, not validation: 164/164 canonical pass, 164/164 buggy fail, one run, no cheats |
| Base-model / vLLM / Unsloth research | obsolete (may be revisited for Phase 5) |
| `bench_gen.py`, `train_dry.py`, `smoke_prepare.py` | obsolete, moved to `docs/archive/phase0_v1/` |

No pretrained weights were downloaded and no model was run on anything in v1.

## Notes for Session 2

**Benchmark touched: HumanEvalFix** (`bigcode/humanevalpack`, Python split, MIT, revision
`9a41762f73a8cb23bb5811b73d5aab164efcf378`, 164 problems). It was used only for the referee spot check and to
build prompts that were never given to a model. Its rows were downloaded to a temporary directory outside the repo,
and Python/0 was displayed during the session. No benchmark content is stored in this repo. Consequences:

- Treat every HumanEval-derived problem (HumanEval, HumanEval+, HumanEvalPack in all languages, MultiPL-E) as
  evaluation data: exclude from the corpus, the tokenizer corpus, and train seeds, including near-duplicates.
- If HumanEvalFix becomes the external benchmark of section 9, HumanEval problems cannot also be Phase 1 seeds.
- In 20 of 164 tasks the visible examples do not fail on the buggy code. Our generator must guarantee a failing
  visible test.

**Sandbox prototype gaps:** jobs in a batch run concurrently under the same UID and share `/tmp`, so an attempt could
read another job's test file; model code and hidden tests share one process and one file, so the code can read the
tests and the pass nonce. Both must be closed by design. The nonce only stops exit-code tricks such as `os._exit(0)`.

## Docker cleanup

The vLLM image (36.3 GB) was removed; the Unsloth pull was cancelled before an image existed. No obsolete
containers existed. Docker's image total went from 71.43 to 35.15 GB, **36.3 GB freed inside Docker**. Windows free
space did not increase, because Docker's virtual disk (92.4 GB) does not shrink by itself; compacting it needs
Docker shut down, so it was not done. In use: PyTorch image 9.7 GB, `python:3.12-slim` 0.2 GB.

## Sources

- https://github.com/karpathy/nanoGPT, https://github.com/karpathy/nanochat, https://github.com/KellerJordan/modded-nanogpt
- https://docs.pytorch.org/docs/2.15/generated/torch.optim.Muon.html
- https://huggingface.co/datasets/bigcode/humanevalpack
