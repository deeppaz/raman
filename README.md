# Raman

**Can a small model teach itself to fix bugs if an exact referee checks every attempt?**

Raman (Kurdish: "thought") is a series of pre-registered experiments on that question.

| Phase | Base | Result |
|---|---|---|
| 3 | 98M, trained from scratch | Learns its practice set (16% → 53%), **no gain** on unseen bugs (+0.3, CI [−2.4, +3.0]) |
| 5 | Qwen2.5-Coder-1.5B, full fine-tune | **+11.4** on unseen bugs [6.5, 16.3]; but worse than the untaught model on real-world bugs |
| 6 | same, LoRA | **+16.8** [12.5, 21.1], level with a 7B model on its domain; real-world loss shrinks but remains (DebugBench −9.9 vs untaught) |

In short: with a pretrained base, self-training on referee-verified attempts works, and works as well as training on the correct answers. What it improves is the distribution it trains on; narrow synthetic training data costs real-world skill. Reports: [Phase 3](docs/phase3-results.md), [Phase 5](docs/phase5-results.md), [Phase 6](docs/phase6-results.md). The sections below describe Phase 3 in detail; Phases 5 and 6 reuse its referee, tasks and analysis and add a real-world exam (DebugBench, HumanEvalFix).

Everything here is open: design, code, the referee, the frozen benchmark, every held-out look and the analysis.

## The question

Two claims ([SPEC.md](SPEC.md), section 1):

1. **A narrow base is enough to start.** A ~100M model trained from scratch, only on human-written Python and rule-generated data, with no pretrained model anywhere in its lineage, reaches basic competence at one job: fixing a buggy Python function.
2. **With an exact referee it levels up by itself.** Taught only the easiest bugs (L1), the model reaches harder levels (L2 to L4) by training on its own attempts that an automatic referee verified. No human, and no other model's output, in the loop.

## How it was tested

**The task.** A function's docstring, its buggy code and one failing example go in; the fixed function comes out. About 10,500 train tasks and frozen evaluation sets (validation 329, held-out 519, held-out-ops 166) built from TheAlgorithms/Python and MBPP by rule-based mutation:

| Level | Bug |
|---|---|
| L1 | one small mutation (operator swap, off-by-one, wrong constant) |
| L2 | two independent mutations |
| L3 | structural (deleted statement, wrong variable, swapped arguments) |
| L4 | multi-function, the bug is in a helper |

**The referee** ([docs/referee-design.md](docs/referee-design.md)). Differential testing against the original function on hidden inputs, in a locked-down Docker sandbox: no network, read-only, all capabilities dropped, pid, memory and CPU limits, typed and validated I/O. A cheat suite of 54 adversarial programs (forged results, fd floods, alarm-ignoring loops, exit-code tricks) all fail. Re-run checks show 0 flaky verdicts over 1,014 tasks.

**The base, Raman-0** ([docs/phase2.md](docs/phase2.md)). 97.5M-parameter GPT, BPE 16k, pretrained on 1.26B tokens of permissively licensed PyPI code (deduplicated, decontaminated against every evaluation seed), then taught L1 fix pairs only.

**The loop** ([docs/phase3-impl.md](docs/phase3-impl.md)). Five rounds. Each round: sample 16 attempts on 2,000 train tasks, judge them, fine-tune. Five arms, each restarting from Raman-0 with the same step budget:

| Arm | Trains on |
|---|---|
| A | nothing (Raman-0 itself) |
| A2 | L1 pairs only, same number of steps (controls for "just more training") |
| **B** | **its own attempts that the referee verified (the claim)** |
| C | its own attempts, unverified, matched in count (does the referee matter?) |
| D | the correct canonical fixes (an upper bound with perfect data) |

**Pre-registration** ([docs/preregistration.md](docs/preregistration.md)). Thresholds, analyses, seed halves (so the loop cannot win by recalling taught seeds) and a sibling-free subset were fixed before any round ran. Every look at held-out data is logged in [runs/heldout_ledger.jsonl](runs/heldout_ledger.jsonl), with the checkpoint's sha256, before it happens.

**One deviation.** Raman-0 as used for the rounds missed one entry gate: valid code on held-out was 76.5% against a required 80%. The owner waived the gate before any arm comparison had been seen. The waiver is written down in [docs/preregistration.md](docs/preregistration.md#deviation-1-raman-0-gate-waived-written-2026-12-28-before-any-round-result-was-seen) and applies to every number below.

## Results

Full report: [docs/phase3-results.md](docs/phase3-results.md). Raw analysis: [docs/gates/phase3_analysis.json](docs/gates/phase3_analysis.json).

Held-out L2 to L4 (n = 369), after round 5, paired bootstrap with 10,000 resamples:

| Comparison | Difference (pts) | 95% CI |
|---|---|---|
| **B vs A (claim 2, needed ≥ +10 with CI > 0)** | **+0.3** | **[-2.4, +3.0]** |
| B vs A2 | -0.5 | [-3.5, +2.4] |
| B vs C (does the referee matter?) | +1.6 | [-1.6, +4.9] |
| D vs B (perfect data vs own verified data) | +2.2 | [-1.6, +6.0] |
| B vs A, sibling-free subset (n = 276) | +0.7 | [-2.5, +4.0] |

Practice vs. generalisation, arm B:

| Round | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Its own attempts verified on train tasks | 15.9% | 37.3% | 43.7% | 49.4% | 53.3% |
| Held-out, all levels | 15.8% | 14.1% | 15.6% | 14.8% | 13.1% |

The referee held throughout: audit failures stayed at 0.2% or lower in every round, and the pre-registered stop rule never fired.

**Claim 1:** partly. Raman-0 fixes about 13 to 19% of unseen bugs. That is real competence, but it sits at the edge of the gate.
**Claim 2:** rejected for this setup. The whole confidence interval lies below the claimed effect.

## What it means

- Verified self-training makes a small model very good at its own practice set (16% → 53%) without moving it on unseen code. That is memorisation, not skill.
- Arm D shows the bottleneck: ground-truth fixes did not clearly beat the model's own verified attempts, and neither moved held-out. A ~100M model trained from scratch does not have the capacity to generalise from this data.
- Self-improvement with code execution as the verifier has been reported to work on pretrained 3B to 7B code models (for example Absolute Zero, NeurIPS 2025). The natural next test is this same loop and referee on such a base.

Limits: one seed, one base size, a base below one pre-registered gate.

## Reproduce

The long runs need a rented GPU VM (an RTX 4090 with 12+ vCPUs was used). Each stage is one command; see [docs/phase2-launch.md](docs/phase2-launch.md).

```
./ops/run.sh trial        # GPU, Docker, sandbox, referee smoke test
./ops/run.sh base         # corpus → tokenizer → pretrain → L1 teaching → gate
./ops/run.sh rounds       # 5 rounds × 5 arms, held-out evaluation, self-stops
python -m rounds.analyze RUN_DIR/rounds
```

## Layout

```
SPEC.md          the plan and the claims
base/            tokenizer, model, pretraining, L1 teaching, fine-tuning, gate
referee/         verdicts, sandbox driver, cheat suite, validation
sandbox/         Docker image and the in-sandbox runner
tasks/           mutation operators, task generation, frozen eval sets, seed halves
rounds/          the self-training loop and the pre-registered analysis
ops/             one-command VM runs, sync, release upload, restore, self-stop
docs/            design docs, phase reports, review, pre-registration, results
runs/            held-out ledger
```

## How it was built

Designed by [deeppaz](https://github.com/deeppaz). The code, runs and reports were written with Claude (Anthropic) as the engineer, including an independent review session that found 3 blockers before the main run ([docs/review-session6.md](docs/review-session6.md)). No Claude output was ever used as training data or as a verdict.

Third-party data: see [NOTICE.md](NOTICE.md).
