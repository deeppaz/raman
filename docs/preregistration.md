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

## Deviation 1: Raman-0 gate waived (written 2026-12-28, before any round result was seen)

Run `20261228-0922-rounds` stopped at the round-1 gate (section 1). Arm A
(`raman0_T.pt`, sha256 `82fbfc28...`) on held-out: L1 20/150 = 13.3% (needs
≥ 10%, passed), valid output 397/519 = 76.5% (needs ≥ 80%, **failed**).
Validation for the same checkpoint: valid 84.8%, all 15.2%.

What had been seen when this was decided: the gate numbers above, arm A's
validation and held-out evaluations, and round 1's attempt counts (B: 3,876
verified of 24,416, audit failures 8 = 0.21%). **No evaluation of arms A2, B,
C or D had been run**; no comparison in SPEC section 9 had been looked at.

Decision (owner, 2026-12-28): continue the same run with the gate waived. The
gate exists to stop a run whose Raman-0 cannot produce usable attempts. Round 1
already shows it can (3,876 verified attempts, audit well under 2%). The
shortfall (76.5% vs 80%) comes from teaching on half the seeds (M4), and
raising it would mean a new Raman-0 and a second held-out look at it.

Consequences, fixed now:

- Nothing else changes: same run, same round-1 data, same arms, step budget,
  analyses and thresholds of sections 2 and 3 and of SPEC section 9.
- The run resumes from its saved state (on another machine, `ops/restore_run.py`
  first rebuilds it from raman-runs and checks Raman-0_T's sha256 against the
  ledger; tested 2026-12-28: no step re-run, no held-out look) (`ops/run.sh rounds --resume` with
  `LOOP_EXTRA='--gate-waiver docs/preregistration.md#deviation-1'`). Arm A's
  held-out evaluation is reused, not repeated: no extra held-out look.
- `report.json` of round 1 records the gate numbers and `waived_by`.
- Every result from this run is reported with this deviation stated next to
  it. Because arm A and every trained arm start from the same Raman-0, the
  waiver does not favour any arm; it does limit how far results transfer to
  a stronger base.
