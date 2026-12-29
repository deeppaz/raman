# Pre-registration, Phase 6: the last experiment (written 2026-12-30, before any Phase 6 run)

**This is the final experiment of the Raman project.** Whatever it shows, no
further experiment follows it; the report states the result and the decision
below, and stops.

## Question

Phase 5 (`docs/phase5-results.md`): with full fine-tuning, the 1.5B model
gained +11.4 points on unseen tasks of the trained bug families, but became
worse than the untaught model on real bugs (DebugBench 41.9% → 14.0%,
HumanEvalFix 58.1% → 40.3%). Was that loss forgetting caused by full
fine-tuning? Phase 6 changes exactly one thing: **LoRA instead of full
fine-tuning**, for Raman-P0 and for every arm.

Not added: mixing in general code data. A clean source would need GitHub code,
which may contain DebugBench's LeetCode solutions and contaminate Exam 2.

## What is fixed

Everything as in `docs/preregistration-phase5.md` except:

- LoRA rank 16, alpha 32, dropout 0.05, on every linear layer of the model;
  merged into the weights after each training run. Learning rate 2e-4 (cosine,
  3% warm-up), batch 16; same epochs and step rule as Phase 5.
- Raman-P0 is the LoRA-taught model (L1, half T, 3 epochs).
- **2 rounds** (Phase 5: validation peaked after round 1 for B and D).
- References are not re-run: the untaught 1.5B and the 7B evaluations of
  Phase 5 (run `20261229-1048-p5`, same model revisions, same frozen sets).

## Outcomes, decided now and computed by `rounds/analyze.py --phase6`

- **Gain holds:** B − A on held-out L2 to L4 ≥ +10 points with the 95% CI above 0
  (the Phase 5 primary claim, unchanged).
- **No loss:** on DebugBench and on HumanEvalFix, B − untaught 1.5B has a 95%
  CI lower bound above −5 points (non-inferiority, problem-clustered
  bootstrap on DebugBench).

| Outcome | Condition | Meaning and decision |
|---|---|---|
| 1 | gain holds and no loss | The Phase 5 loss was forgetting. A local self-improving specialist is possible; the next step (not part of this project) is training on real tasks. |
| 2 | loss (either set) | The synthetic training data itself narrows the model. This route does not give a useful specialist. |
| 3 | no loss, gain does not hold | LoRA prevents the forgetting but also the learning: with this recipe one cannot gain without losing. |

All other Phase 5 endpoints are reported as secondary. The project ends with
this result.
