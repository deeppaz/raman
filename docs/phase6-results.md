# Phase 6 results, the final experiment (run `20261229-2212-p6`)

Phase 5 with one change: LoRA (rank 16, merged) instead of full fine-tuning,
for Raman-P0 and every arm; 2 rounds. Pre-registration:
`docs/preregistration-phase6.md`. Numbers: `docs/gates/phase6_analysis.json`.

## Pre-registered outcome: **2**

Computed by `rounds/analyze.py --phase6`:

- **Gain holds.** Held-out L2 to L4: B − A = **+16.8** points, 95% CI
  [+12.5, +21.1] (Phase 5, full fine-tuning: +11.4).
- **No loss: fails.** DebugBench, B − untaught 1.5B = **−9.9** [−14.3, −5.5]
  (lower bound below −5). HumanEvalFix, B − untaught = +0.8 [−8.1, +9.7]
  (point estimate even, but the interval is too wide to show non-inferiority).

Outcome 2, as fixed before the run: the synthetic training data narrows the
model; this route does not give a useful specialist. The project ends here.

## Secondary results

| | Phase 5 (full FT) | Phase 6 (LoRA) |
|---|---|---|
| B − A, held-out L2 to L4 | +11.4 [6.5, 16.3] | **+16.8 [12.5, 21.1]** |
| B − A, held-out-ops (unseen operators) | −9.6 [−16.9, −2.4] | −0.6 [−6.0, +4.8] |
| B − 7B, held-out L2 to L4 | −7.3 [−12.7, −1.6] | **+0.3 [−5.2, +6.0]** |
| B − C (referee) | +24.9 | +21.1 [17.1, 25.5] |
| D − B (canonical vs own verified) | −3.3 | +0.8 [−2.7, +4.6] |
| DebugBench: untaught / A / B / 7B | 41.9 / 22.0 / 14.0 / 71.2% | 41.9 / 26.5 / **32.0** / 71.2% |
| DebugBench B − A | −8.0 [−11.6, −4.9] | **+5.5 [+1.6, +9.5]** |
| HumanEvalFix: untaught / A / B / 7B | 58.1 / 50.8 / 40.3 / 86.3% | 58.1 / 56.5 / 58.9 / 86.3% |

## Reading

1. LoRA removed most of the forgetting. The self-trained 1.5B model now
   matches the 7B on held-out bugs of the trained families (66.9% vs 66.7%),
   no longer loses on unseen mutation operators, and holds its HumanEvalFix
   level.
2. On DebugBench the self-training loop itself helped (B − A = +5.5): the loss
   against the untaught model comes from the L1 teaching step that made
   Raman-P0 (41.9% → 26.5%), which the loop then partly recovered (32.0%).
3. Self-generated, referee-verified data was as good as the correct answers in
   both phases (D − B ≈ 0), and far better than unverified attempts (B − C
   ≈ +21 to +25): the referee is what makes the loop work.

## What the whole project showed

- From scratch (98M): self-training memorises its practice set and does not
  generalise.
- Pretrained 1.5B: self-training with an exact referee works, strongly
  (+11 to +17 points on unseen tasks of its domain, level with a 5x larger
  model under LoRA).
- What it improves is the distribution it trains on. Narrow synthetic
  training data costs real-world skill; parameter-efficient training reduces
  that cost but did not remove it here.

The next step, written down and not taken: start the loop from the untaught
model (no synthetic teaching step), train on real-world tasks (real
repositories and bugs, decontaminated against the exams), keep LoRA, and judge
on Exam 2.
