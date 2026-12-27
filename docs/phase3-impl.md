# Phase 3 implementation (Session 5)

Code: `rounds/loop.py` (the loop), `base/finetune.py` (shared fine-tune),
`tests/test_loop_select.py` (selection rules). Smoke results at the end.

## One round

1. **Probe.** B's current model samples `probe_k` attempts on `probe_tasks`
   random train tasks per level; the referee scores them. This replaces
   greedy pass@1 for level weighting, so a level at 0% greedy that succeeds
   under sampling is not frozen (referee-design 11.5).
2. **Pick tasks.** N tasks from the train pool (held-out operators are not in
   it). Every level gets a fixed exploration share (`explore`, 10%); the rest
   is split evenly across levels whose sampled success is 5 to 80%.
   The same tasks are used by every arm.
3. **Attempts.** B and C each sample k attempts per task (temperature 0.8)
   with their own current model. Only B's attempts are judged.
4. **Greedy check.** B's current model, greedy, on the round's tasks; tasks it
   fails get weight `fail_weight` (2.0) in B's data.
5. **New data.**
   - B: verified attempts, deduplicated per task after stripping comments and
     whitespace, at most `cap` (4) per task.
   - C: unjudged attempts, deduplicated, sampled uniformly **per level** to
     match B's new count at that level. C never sees a verdict, and does not
     learn which tasks B solved (11.4).
   - D: the canonical fix for every task of the round, all levels.
6. **Fine-tune.** Every trained arm restarts from Raman-0 (`raman0_l1.pt`) on
   L1 pairs + its cumulative data, 15% corpus batches. One step budget per
   round for all arms, set by B: `ceil(3 epochs × (L1 pairs + B data) / bsz /
   0.85)`.
7. **Evaluate.** Greedy on validation every round; held-out and held-out
   operators when `--heldout` is given (each look is written to the ledger).
   A is evaluated once and reused.
8. **Report.** `round_N/report.json`: probe, task count, steps, data sizes,
   B's attempt pass rate, per-arm per-split per-level rates with Wilson CIs
   and the wrong / invalid / empty breakdown. Per-task verdicts are kept for
   bootstrap and for inspecting newly solved tasks.

## Arms

| Arm | Trained on | Purpose |
|---|---|---|
| A | nothing | SPEC section 9 baseline |
| A2 | L1 pairs only, same steps | controls for extra gradient steps (referee-design 11.1); **added with owner approval, 2026-12-27** |
| B | L1 + verified own attempts | the claim |
| C | L1 + unverified own attempts, matched per level | isolates the referee |
| D | L1 + canonical fixes, same tasks | taught ceiling |

SPEC section 9 is unchanged: claim 2 is still B vs A. A2 is reported next to
it; if B beats A but not A2, the report says claim 2 is not supported in
spirit.

## Resume

Every step writes `<step>.done` after its output is complete. A restart skips
finished steps. Attempt files are written whole and then marked, so a partial
attempt set is never reused.

## Not done here (Session 7a)

- `ops/run.sh` stage `rounds` (download Raman-0 and tokens from release
  `raman0-v1`, run the loop, sync round reports).
- Referee time per round at real parallelism, measured in the 7a preflight.
- Seeds: retraining the round-5 datasets with 3 seeds per arm (11.2).
- "No validation gain for 3 rounds" stop rule; reported, not enforced.

## Smoke tests

1. Tiny random model, 1 round, 50 tasks, k=2, all arms: runs end to end in
   24 s; nothing passes, so data selection is not exercised.
2. `tests/test_loop_select.py`: B dedups, caps per task and weights greedy
   failures; C matches B's per-level counts without verdicts; a finished
   step is read back on resume.
3. Real Raman-0 (`raman0-v1`, sha256 46b84272...) on CPU, 1 round, 20 tasks,
   k=2, 4 fine-tune steps, batch 1, 10 validation tasks: 302 s.
   - Probe (2 tasks x 2 samples per level): L1 1.00, L2 0.50, L3 0.00, L4 0.75.
   - B: 17 of 40 attempts verified (42.5%), 9 kept after dedup and cap
     (L1 5, L2 4); C matched with 9 unjudged attempts (L1 5, L2 4); D 20.
   - All arms trained with the same 4 steps; validation 0/10 for every arm.
     Raman-0's gate also failed these 10 tasks, so this matches.
   - The first try was killed for memory (7 GB here) while fine-tuning with a
     generation model still cached; the loop now frees it before training.
     Rerunning the same command resumed at training: attempts and data were
     read back, not regenerated.

## Session 7a changes

See `docs/review-response.md` for every review finding and `docs/preregistration.md`
for the analyses fixed before 7b. In short: seed halves (rounds use half R,
the rounds' Raman-0 is taught on half T at the start of the rounds stage),
audit stop rule, saved eval outputs, sibling-free rates, ledger start/result
entries with checkpoint hashes, resume checks, and a hardened referee.

Re-checks after the changes:
- Referee validation: 1,014 frozen tasks, 3 reruns, 0 failures, 0 flaky; cheat
  suite (now 25 cheats incl. the review's availability attacks) on 54 tasks:
  0 passed.
- Tiny model, 2 rounds, killed after round 2's B attempts and resumed: B's
  attempts read back, C's regenerated, D cumulative 60 = 30 + 30, all eval
  outputs written; smoke ledger kept apart.
- Real `raman0_l1.pt` (taught on all seeds, so it remembers R too), 1 round,
  20 tasks: B 55% of attempts verified, 22 re-run on audit inputs, 0 failed.
