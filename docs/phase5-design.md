# Phase 5 design: a pretrained 1.5B specialist (written 2026-12-29)

Phase 3 answered the from-scratch question: a 97.5M model trained from
scratch learns its practice set (16% → 53%) but does not move on unseen bugs,
and even canonical fixes (arm D) do not help it there (docs/phase3-results.md).
Phase 5 asks the owner's product question:

> Can a small, locally runnable, pretrained code model become a better
> bug-fixing specialist by training on its own referee-verified attempts, and
> how close does that bring it to a model several times its size?

Everything that worked in Phase 3 is reused unchanged: the referee and
sandbox, the task generator, the frozen L1 to L4 sets, seed halves T and R,
the five arms, the ledger and the analysis. What changes is the base model and
a second, harder exam.

## 1. Base model

- **Qwen2.5-Coder-1.5B-Instruct** (Apache-2.0), bf16, about 3 GB; about
  1 GB quantised, which runs on a laptop CPU.
- **Raman-P0** = this model after the same L1 teaching on seed half T as Phase 3
  (`base/teach.py --seed-half T`), so arm A means the same thing as before:
  a model taught L1 only.
- Contamination: TheAlgorithms and MBPP are probably in Qwen's pretraining
  data. Every arm shares that, so it inflates absolute rates, not the B vs A
  difference. The hard tier below is the check on that.

## 2. Arms (same as Phase 3)

A (Raman-P0), A2 (L1 only, same steps), **B (own verified attempts)**,
C (own unverified, matched), D (canonical fixes). Every fine-tune restarts
from Raman-P0 with B's step budget. Full fine-tuning, no LoRA, so "it did not
work" cannot be blamed on adapters.

## 3. Two exams

**Exam 1, growth (the claim).** The frozen L1 to L4 sets: validation 329,
held-out 519, held-out-ops 166, plus the sibling-free subsets. Primary
endpoint unchanged: B vs A on held-out L2 to L4, at least +10 points with the
95% CI above 0.

**Exam 2, real-world hard tier (is it any use?).** Frozen before any round:

- **DebugBench, Python** (Apache-2.0): 1,414 LeetCode bugs, easy 355,
  medium 590, hard 469, each with the buggy and the correct (oracle) solution.
  Judged by our referee: the fix must match the oracle on generated inputs,
  same differential rule as Exam 1. Only problems whose inputs our typed
  generator can produce are kept; the kept count per level is reported.
- **HumanEvalFix, Python** (from HumanEvalPack, MIT): 164 bugs in HumanEval
  functions, judged by their own unit tests run in the same sandbox.

Exam 2 is evaluated at round 0 (Raman-P0) and after the last round, for every
arm. Secondary endpoint: B vs A on Exam 2, reported per level, same bootstrap.

**Reference.** Qwen2.5-Coder-7B-Instruct, untrained, on both exams, greedy.
This answers "how far is the 1.5B specialist from a 5x larger generalist".

## 4. Compute and cost

- One RTX 4090 48 GB VM on Vast, disk 120 GB (no A100 is offered with the VM
  template the sandbox needs; the 48 GB card fits a full fine-tune of 1.5B).
- Sampling with vLLM; training with the model unloaded from vLLM first.
- Design: 3 rounds, 2,000 tasks × 16 attempts per round (no trimming).
- Estimate: trial 0.5 h, rounds 8 to 10 h, Exam 2 and reference 1 h; at
  $0.74/h about $7.5 to $9. Budget $15.

## 5. Order of work

1. Exam 2 conversion and freezing (no GPU).
2. Pretrained-model backend: prompt format, vLLM sampling, full fine-tune;
   tested here on a tiny random Qwen2 model.
3. Pre-registration for Phase 5, written before the trial.
4. `ops/run.sh p5-trial`: Raman-P0 teaching, gate on validation, Exam 2
   round 0, 7B reference. About 1 hour.
5. `ops/run.sh p5-rounds`: 3 rounds, all arms, both exams.
6. Analysis and report.
