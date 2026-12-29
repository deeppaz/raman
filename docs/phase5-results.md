# Phase 5 results (run `20261229-1048-p5`)

Qwen2.5-Coder-1.5B-Instruct (revision `2e1fd397`), Raman-P0 = L1 teaching on
half T; 3 rounds, arms A, A2, B, C, D; RTX 4090 48 GB; about $6.90. The gate
passed without a waiver. Pre-registration: `docs/preregistration-phase5.md`.
Full numbers: `docs/gates/phase5_analysis.json`.

## Verdict

**The primary claim holds. The specialist claim fails. Real-world bug fixing
got worse.**

| Exam 1, held-out L2 to L4 (n = 369), round 3 | diff (pts) | 95% CI |
|---|---|---|
| **B vs A (claim 2: ≥ +10, CI > 0)** | **+11.4** | **[+6.5, +16.3]** |
| B vs A, sibling-free (n = 276) | +10.9 | [+5.4, +16.3] |
| B vs A2 (same steps, L1 only) | +26.3 | [+21.1, +31.7] |
| B vs C (does the referee matter?) | +24.9 | [+19.8, +30.1] |
| D vs B (canonical fixes vs own verified) | −3.3 | [−7.9, +1.1] |
| B vs untaught 1.5B | +16.0 | [+10.3, +21.7] |
| B vs 7B | −7.3 | [−12.7, −1.6] |
| B vs A, held-out-ops (unseen operators, n = 166) | **−9.6** | **[−16.9, −2.4]** |

| Exam 2 (pass@1) | untaught 1.5B | A (P0) | B | D | 7B |
|---|---|---|---|---|---|
| DebugBench (778 unique tasks, 135 problems) | 41.9% | 22.0% | 14.0% | 16.7% | 71.2% |
| HumanEvalFix (124) | 58.1% | 50.8% | 40.3% | 47.6% | 86.3% |

B vs A on DebugBench: −8.0 [−11.6, −4.9] (problem-clustered bootstrap); on
HumanEvalFix: −10.5 [−17.7, −3.2]. Specialist claim (B within 5 points of the
7B on DebugBench logic bugs): B 22.9% vs 7B 77.8%, −54.9 [−62.5, −47.1]:
**does not hold**.

## Reading

1. With a pretrained base, the loop does what Phase 3 could not: training on
   its own referee-verified attempts lifts the model by 11 points on unseen
   tasks from the same bug families, as much as training on the correct fixes
   (D), and far more than unverified attempts (C) or plain extra training (A2).
   The referee is what makes the self-generated data useful.
2. The gain is narrow. On bug types it never practised (held-out-ops) and on
   real bugs (DebugBench, HumanEvalFix) the trained models are worse than
   where they started, and far worse than the untaught model: L1 teaching
   alone (A) cost 20 points on DebugBench, and every further round of
   fine-tuning cost more. Training on synthetic mutations specialised the
   model to those mutations and eroded general debugging skill.
3. Validation peaked in round 1 for B and D and declined afterwards; more
   rounds of this recipe did not help.

So self-improvement with an exact referee is real at 1.5B, but what it
improves is the distribution it is trained on. A useful local specialist
needs training tasks that look like real work (real repositories and real
bugs) and a guard against forgetting (for example mixing general data, or
low-rank updates), and it must be judged on real bugs, as Exam 2 was here.
