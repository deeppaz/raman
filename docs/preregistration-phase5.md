# Pre-registration, Phase 5 (written 2026-12-29, before any Phase 5 model has been run)

Design: `docs/phase5-design.md`. Everything not listed here is as in
`docs/preregistration.md` and SPEC section 9. No Phase 5 model output of any
kind has been produced when this is written; the smoke stage (`p5-smoke`) only
checks that the pipeline runs, writes to its own ledger, and its numbers are
not reported.

## 1. What is fixed

- **Models.** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (the specialist's base) and
  `Qwen/Qwen2.5-Coder-7B-Instruct` (reference). The revision first downloaded
  is recorded in `p5/models.json` and used for the whole run.
- **Raman-P0.** The 1.5B model fully fine-tuned on the 1,746 L1 pairs of seed
  half T, 3 epochs, batch 16, lr 1e-5 (cosine, 3% warm-up), fp32 master weights.
- **Loop.** 3 rounds; 2,000 tasks × 16 attempts per round from half R;
  temperature 0.8; cap 4 verified attempts per task; weight 2.0 on tasks the
  current model fails greedily; every arm restarts from Raman-P0 with B's step
  budget (3 epochs over L1 + B's data); lr 1e-5; max 768 new tokens.
- **Exam 1.** Frozen validation 329, held-out 519, held-out-ops 166 (Phase 1
  sets, unchanged).
- **Exam 2.** `tasks/frozen_hard/debugbench.jsonl.gz` (sha256 `f665ad4f...`,
  811 tasks from 135 problems: easy 192, medium 336, hard 283; logic 316,
  syntax 495) and `tasks/frozen_hard/humanevalfix.jsonl.gz` (sha256
  `1e461bc3...`, 124 tasks). Evaluated once for every arm after round 3; arm A
  there is Raman-P0.
- **Decoding for every evaluation.** Greedy, one attempt (pass@1).

## 2. Gate (same as Phase 3, no waiver)

Arm A's round-1 held-out evaluation: the run stops if held-out L1 < 10% or
valid output < 80%. There will be no waiver in this phase; if the gate fails,
the result is reported as a failed gate.

## 3. Endpoints

**Primary (the claim).** Held-out L2 to L4 (n = 369) after round 3: B − A
at least +10 points with the paired-bootstrap 95% CI above 0.

**Secondary, all reported whatever they show:**

1. B − A2, B − C (does the referee matter), D − B, sibling-free B − A,
   held-out-ops B − A: as Phase 3.
2. Exam 2, DebugBench: B − A overall, and per kind (easy/medium/hard ×
   logic/syntax), with the bootstrap resampling whole problems (135 clusters).
   HumanEvalFix: B − A, per-task bootstrap.
3. References: the untaught 1.5B and the 7B, greedy, on every Exam 1 and
   Exam 2 set. Reported: their rates, and B − 7B with the same bootstrap.
4. **Specialist claim** (the product question): B *matches* the 7B on
   Exam 2 logic bugs if the lower CI bound of B − 7B is above −5 points
   (non-inferiority margin 5 points). Reported as holds / does not hold.

Stop rule unchanged: more than 2% of B's verified attempts failing the audit
inputs stops the run.

## 4. Held-out looks

All in `runs/heldout_ledger.jsonl`, each logged before it happens:
the untaught 1.5B and the 7B (held-out, held-out-ops, both Exam 2 sets);
arm A in round 1; every trained arm in every round (held-out, held-out-ops);
every arm once on Exam 2 after round 3. Nothing else.

## 5. Interpretation, fixed now

- Primary holds → "with an exact referee, a pretrained 1.5B model improves
  itself at bug fixing beyond its taught level" (for this model, this task).
- Primary fails with D − A also near zero → the training signal, not the
  referee, is the limit at this size.
- Primary fails but D − A is clearly positive → the model can learn from
  correct fixes but not from its own attempts.
- Exam 2 is reported separately; a gain on Exam 1 with none on Exam 2 is
  reported as not transferring to real-world bugs.
