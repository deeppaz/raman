# Phase 2 launch: owner steps

Everything below is done by the owner. Claude never creates, stops or destroys
paid resources and never sees the token.

## Once

1. **Results repo.** On GitHub create `deeppaz/raman-runs`, private, with a
   README (so `main` exists).
2. **SSH key.** Vast.ai > Account > SSH Keys: add your public key. It must be
   there before an instance is created.

## Per rental

3. **Run token.** GitHub > Settings > Developer settings > Fine-grained tokens:
   repositories `raman` (Contents: read) and `raman-runs` (Contents: read and
   write), expiry 7 days. Keep it in your password manager only.
4. **Rent a VM.** Vast search: instance type **VM**, GPU ≥ 16 GB (RTX 4090,
   5090 or 5070 Ti), **≥ 16 vCPU**, ≥ 32 GB RAM, host reliability ≥ 99%,
   template Ubuntu 22.04 VM. Disk: **40 GB for the trial, 200 GB for the real
   run** (fixed at creation).
5. **SSH in and paste** (replace `<token>` and the stage):

```
export GH_TOKEN=<token>
git -c credential.helper='!f(){ echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' \
    clone --depth 1 -b session-4a https://github.com/deeppaz/raman && cd raman && ./ops/run.sh trial
```

## Trial (first rental, about 15 minutes, under $0.10)

`./ops/run.sh trial` checks GPU, Docker, a network-less container, builds the
sandbox image (pins its base digest in `raman-runs`), runs 40 canonical fixes
through the referee and a matmul speed test, then pushes the result to
`raman-runs/<run-id>/`. When it prints "trial done", **Destroy** the instance
and tell Claude. Claude reads the result from `raman-runs`.

## Real run (second rental)

Same paste with `./ops/run.sh base`. Preflight takes ~10 minutes (packages,
sandbox, full referee validation), then the stages start in `tmux` and **you
can close SSH**:

| Stage | Where the time goes | Estimate |
|---|---|---|
| corpus | 4,000 PyPI sdists, filters, dedup, leakage removal, tokenizer, shards | 2–5 h (CPU) |
| pretrain | Raman-0 100M, up to 6 B tokens (capped at 4 passes over the corpus) | ~22 h |
| teach-l1 | 3 passes over ~3,500 L1 repair pairs | < 1 h |
| gate | 329 validation tasks, greedy, judged in the sandbox | < 15 min |

Total about one day, roughly $6–8 at $0.25–0.30/h. Progress is pushed to
`raman-runs` every 30 minutes; Claude watches it there. When `DONE` or
`FAILED` appears, **Destroy** the instance and revoke the token.

## If something breaks

- Instance still alive, run stopped: SSH in, `export GH_TOKEN=<token>`, then
  `cd raman && ./ops/run.sh pretrain --resume` (or the stage that stopped).
  Resume reproduces the uninterrupted run exactly (tested on CPU).
- Instance gone: milestone checkpoints (every 1 B tokens) are release assets in
  `raman-runs`; Claude will add a restore step if this ever happens.
- Never use **Stop** to pause for long: storage keeps billing and the GPU may
  not come back. Destroy and rent again.

## What is not on the instance

No Claude or Anthropic key, no Vast key, no passwords. The token sits only in
the shell environment (git reads it through the helper), never on disk.

## Phase 3 (Session 7)

Same paste, other stages:

1. `./ops/run.sh rounds-preflight`: teaches the rounds' Raman-0 on half T,
   then one short round (200 tasks, k=16, 50 fine-tune steps) to measure the
   time per round and check self-stop. Report in `raman-runs`.
2. `./ops/run.sh rounds`: the 5 rounds. Resume with `./ops/run.sh rounds --resume`
   (continues the same run). Self-stop is still unverified on Vast VMs until
   the preflight shows it worked.
