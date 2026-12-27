# Phase 2 result: Raman-0 (Session 4b)

Run `20261227-0300-base` on one Vast VM (RTX 4090, 15 vCPU, 49 GB RAM), 2026-12-27
03:00 to 06:34 UTC. Results in `deeppaz/raman-runs/20261227-0300-base/`.

## Result

Raman-0 after L1 teaching repairs **62 of 329 validation tasks (18.8%, 95% CI
15.0 to 23.4%)**, greedy, judged by the referee in the sandbox.

| Level | Pass | n | Rate | 95% CI | Invalid |
|---|---|---|---|---|---|
| L1 | 33 | 100 | 33% | 24.6 to 42.7% | 8 |
| L2 | 28 | 100 | 28% | 20.1 to 37.5% | 9 |
| L3 | 0 | 100 | 0% | 0 to 3.7% | 12 |
| L4 | 1 | 29 | 3% | 0.6 to 17.2% | 10 |

**Gate (SPEC 6.4) passes on held-out** (519 tasks, greedy, CPU fp32, one look):

| Level | Pass | n | Rate | Invalid |
|---|---|---|---|---|
| L1 | 43 | 150 | **28.7%** (need ≥ 10%) | 17 |
| L2 | 24 | 150 | 16.0% | 18 |
| L3 | 2 | 150 | 1.3% | 18 |
| L4 | 7 | 69 | 10.1% | 19 |
| All | 76 | 519 | 14.6% (CI 11.9 to 17.9%) | 72 |

Syntactically valid output: 447 of 519 = **86.1%** (need ≥ 80%). The first
judging of these outputs scored 0/519 because the session's Docker daemon had
died (every run returned docker exit 1, recorded as `crash`). The saved outputs
were re-judged without regenerating; both entries are in
`runs/heldout_ledger.jsonl`. The referee now raises `SandboxUnavailable` on any
Docker failure and checks the image before judging, so an infrastructure
failure can no longer be scored as a wrong answer. Details:
`docs/gates/raman0_heldout.json`.

On validation, L2 was never taught (L1 pairs only) and is close to L1. L3 (structural) and L4
(bug in a helper) are not solved. 
Of the 62 passes, 52 reproduce the canonical function exactly and 10 are
different correct fixes; none is the unchanged buggy code. Of the 228 wrong
answers, 61 return the buggy code unchanged: copying the input is the main
failure mode.

## Referee validation on the instance

1,014 frozen tasks, root hash verified, 3 reruns each: 0 failures, 0 flaky.
Cheat suite: 54 tasks, 0 cheats passed. 5.5 minutes on 15 cores.

## Corpus

| Stage | Count |
|---|---|
| Packages with a pre-2021 sdist | 3,331 |
| Licence accepted | 2,789 (MIT 1,625, Apache 831, BSD 817, other 58) |
| Licence rejected | 542 |
| `.py` files kept after filters | 141,556 |
| Exact duplicates removed | 4,904 |
| Near duplicates removed (MinHash 0.85) | 10,736 |
| Leakage removed | 0 (444 reference functions: eval seeds, HumanEval, QuixBugs) |
| Final | 125,916 files, 1.10 GB |
| Tokens (BPE 16,384, 3.46 bytes/token) | 316 M train, 1.6 M validation |

Zero leakage matches is expected: evaluation seeds come from TheAlgorithms and
MBPP, not from PyPI packages. It should still be checked by hand in Session 6
(a sample of near misses below the 0.7 threshold).

## Pretraining

97.5 M parameters, context 1024, batch 16. **Deviation:** the plan was 6 B
tokens; the owner chose 2 B to fit the budget, and the corpus has only 316 M
unique tokens, so the run stopped at the 4-epoch cap: **1.26 B tokens, 77,142
steps**, 143 k tokens/s, about 2.5 hours. Validation loss 1.87 (step 2 k), 1.35
(18 k), 1.23 (50 k), **1.124 final**; no divergence, no restarts.

## Teaching (L1)

3,486 L1 pairs (6 dropped as too long), 3 epochs, 15% corpus batches, 768
steps, 93 seconds. Task loss fell to about 0.01, so the pairs are memorised;
validation seeds are disjoint from training seeds, so the gate is not affected
by that.

## Problems found

1. **Checkpoints were not uploaded.** The release step in `ops/sync.sh` failed
   silently and its output was not logged. The owner copied the weights and the
   tokenizer to his PC with `scp` before the instance was destroyed. Fixed:
   `ops/upload.py` verifies every asset and fails loudly; preflight and trial
   now upload a test asset first; a failed upload writes `UPLOAD_FAILED`.
2. **The instance idled for about 5.5 hours after `DONE`** (about $3). Added
   `ops/selfstop.sh`, called only after all checkpoints are verified on the
   release. Not yet verified on a Vast VM.
3. Python `SyntaxWarning`s from old corpus files filled `run.log`. Stages now
   run with warnings off.
4. The VM reports 15 vCPU and about 49 GB RAM for a 16 vCPU / 64 GB listing;
   minimums lowered to 12 vCPU and 100 GB disk.

## Cost

About $5 in total: about $2 for the run itself, about $3 idle after `DONE`.

## What this means for Phase 3

A starting repair rate of 19% overall and about 30% on L1/L2 is enough for
self-training to have verified solutions to learn from. L3 and L4 start at
zero, so any gain there must come from the rounds. A larger corpus (more than
the top 4,000 packages) is the first lever if the base turns out to be the
limit.
