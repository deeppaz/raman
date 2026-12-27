# Pre-registered analyses for Phase 3 (written before any round runs)

Date: 2026-12-27, after the Session 6 review, before Session 7b. Nothing
here changes SPEC sections 2 or 9; these are additions, fixed now so they
cannot be chosen after seeing results.

## 1. Seed halves (review finding M4)

Raman-0's L1 teaching memorises the canonical of every seed it is taught. Most
L2 to L4 train tasks come from those seeds, so a round could "solve" them by
recall. Therefore:

- Train seeds are split into halves T and R (`tasks/seed_halves.json`,
  sha256 `48a9c67c...`), whole clusters per half, with sibling functions from
  the same source file kept together. Tasks per level: T 1,746 / 1,153 /
  2,240 / 124, R 1,746 / 1,153 / 2,241 / 126.
- The Raman-0 used by the rounds is the same pretrained base taught L1 pairs
  from **T only** (`raman0_T.pt`, made at the start of the rounds stage).
- Rounds sample tasks **only from R**. Fine-tuning keeps the T L1 pairs as the
  anchor, as SPEC section 7 step 6 requires.
- The SPEC 6.4 gate is re-checked on this Raman-0 by arm A's round-1 held-out
  evaluation (that evaluation is the look; no extra one). The run stops if
  held-out L1 < 10% or valid output < 80%.

The Session 4b numbers (`raman0_l1.pt`, taught on all seeds) stay in
`docs/phase2.md` as the record of that model; they are not the baseline for
Phase 3.

## 2. Sibling-free analysis (review finding M5)

Some evaluation seeds share a source file with a train seed
(`tasks/eval_siblings.json`, sha256 `22ddc391...`): validation 84 of 329 tasks
(15 seeds), held-out 129 of 519 (17 seeds), held-out operators 13 of 166
(4 seeds). MBPP seeds have no file siblings.

- **Primary:** SPEC section 9 on the full held-out sets, unchanged.
- **Secondary, reported every round for every arm:** the same rates on the
  sibling-free subsets (held-out 390 tasks, held-out operators 153).
- If claim 2 (B beats A) holds on the full set but not on the sibling-free
  subset, the final report says the gain may come from sibling functions and
  does not count claim 2 as clean.

## 3. Extra-steps control (A2)

Claim 2 is reported against A (SPEC section 9) and against A2. If B beats A
but not A2, the report says claim 2 is not supported in spirit.

## 4. Referee audit

Every round, each verified attempt of B is re-run on the task's audit inputs.
Attempts that fail the audit are dropped from B's data. If more than 2% of
verified attempts fail the audit, the run stops (referee design).
