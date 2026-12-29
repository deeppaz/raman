# Phase 3 results: Session 7b (run `20261228-0922-rounds`)

Five rounds, arms A, A2, B, C, D, 4090 (round 1 in Texas, rounds 2 to 5 in
Romania after `ops/restore_run.py`). **Deviation 1** applies to every number
here: the Raman-0 gate (held-out valid output 76.5% < 80%) was waived by the
owner before any arm comparison was seen (`docs/preregistration.md`).
Analysis: `python -m rounds.analyze` (paired bootstrap, 10,000 resamples),
output in `docs/gates/phase3_analysis.json`. Held-out looks: all in the
ledger, all pre-registered (every round, every arm).

## Verdict

**SPEC 9 claim 2 fails, and the interval rules out the claimed effect.**
Held-out L2 to L4 (n = 369) at round 5: B 13.3% vs A 13.0%, difference
+0.3 points, 95% CI [-2.4, +3.0]. The claim needed at least +10 points with
CI above 0; the whole interval is below +3. The sibling-free subset agrees
(+0.7, CI [-2.5, +4.0], n = 276).

| comparison (held-out L2-L4, round 5) | diff | 95% CI |
|---|---|---|
| B vs A (claim 2) | +0.3 | [-2.4, +3.0] |
| B vs A2 (same steps, L1 only) | -0.5 | [-3.5, +2.4] |
| B vs C (referee vs no referee) | +1.6 | [-1.6, +4.9] |
| D vs B (canonical fixes vs own verified) | +2.2 | [-1.6, +6.0] |
| B vs A, sibling-free | +0.7 | [-2.5, +4.0] |
| B vs A, held-out ops (n = 166) | +0.6 | [-3.0, +4.2] |

## What did change

- On its own training pool (seed half R) B improved fast: verified share of
  its attempts 15.9%, 37.3%, 43.7%, 49.4%, 53.3% over rounds 1 to 5, with
  the audit failure rate at 0.2% or below every round (stop rule never hit).
- Validation (all levels) B 15.2% → 20.4%, D 15.2% → 24.0%, C 17.6%, A2 12.5%.
- Held-out (all levels) did not follow: B 15.8% at round 1, then 14.1, 15.6,
  14.8, 13.1%; D peaked at 17.9% (round 3) and ended at 14.3%.

## Reading

1. The loop works mechanically: the referee holds (audit ≈ 0), verified data
   grows ~8x, and the model gets much better at the bugs it practises on.
2. That skill does not transfer to unseen code at this scale. Even arm D,
   trained on correct canonical fixes, is not clearly above B on held-out.
   So the limit is the ~100M from-scratch base, not the quality of the
   self-generated data: verified own attempts were about as useful as the
   ground truth, and neither moved held-out.
3. The referee's value (B vs C) is not shown on held-out either.

Limits: one seed, one base size, a base below the pre-registered gate
(Deviation 1). The result says "not at this scale with this recipe", not
"self-verified training cannot work".
