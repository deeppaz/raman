# Raman: a self-trained specialist built from scratch

Project name: **Raman** (Kurdish: "thought"). Repo: `deeppaz/raman`.
Owner: Samurai (deeppaz)
Status: ready to start, Session 1
Written: 2026-12-01 (v2: from-scratch base first, no pretrained model)

## 1. What we are testing

Two claims, in one experiment:

1. **A narrow base is enough to start.** A small model trained from scratch,
   only on human-written code and rule-generated data, with no pretrained
   model anywhere in its lineage, can reach basic competence at one
   profession.
2. **With an exact referee it levels up by itself.** Taught only the easiest
   level, the model reaches harder levels by training on its own attempts
   that an automatic referee verified. No human approval in the loop.

**Profession.** Software developer. First curriculum: fixing bugs in Python
functions. Later: attack/fix self-play (Phase 6).

**The base model is called Raman-0.** Every weight is ours: we choose the
data, the objective and the referee.

**Non-goals.**
- Matching or beating pretrained models in absolute terms. Raman-0 will be
  far weaker than any 7B model. We measure the slope, not the height.
- Any human-judged quality signal.
- General ability outside the profession.

## 2. Principles (do not relax these)

1. **No giants in the lineage.** No pretrained weights, no distillation, no
   LLM-generated training data, no LLM-written tasks. Data is either written
   by humans or produced by deterministic programs.
2. **The referee is reality, not opinion.** A sample enters self-training
   only if executed tests pass. No LLM-as-judge anywhere.
3. **Success criteria are fixed before the first run** (section 9).
4. **Held-out means held-out.** Split by seed problem, never by mutation. No
   held-out problem, in any form, may appear in any training data, including
   the pretraining corpus.
5. **Negative results are results.** Report where it stalls and why.
6. **Test the referee before trusting it** (section 5.3).

## 3. Environment

- GPU: RTX 5070 Ti, 16 GB VRAM. CPU: Ryzen 9800X3D.
- OS: assume Windows with WSL2 + Docker. **Verify at start** and adapt.
- Everything runs locally. Model-generated code executes only inside the
  sandbox, never on the host.

## 4. Phase 0: environment and training stack

- Verify OS, WSL2, Docker, GPU, CUDA, free VRAM, disk.
- Choose the from-scratch training stack (plain PyTorch, nanoGPT-style, is
  the default candidate). Check the web for current best practice on
  single-GPU small-transformer training before deciding.
- Measure training throughput (tokens/s) and peak VRAM for decoder-only
  models at roughly 50M, 100M and 150M parameters, and batched generation
  speed for each.

**Deliverable:** `docs/phase0.md` with environment facts, stack choice, and
the throughput table. Stop for approval.

## 5. Phase 1: tasks, sandbox, referee

### 5.1 Task generation

A task = a Python function with a bug + a hidden test suite.

- **Seeds:** correct, human-written Python functions with tests, from
  permissively licensed sources.
- **Bug injection:** mutate the correct solution with deterministic
  operators. Keep a mutant only if the original passes all tests and the
  mutant fails at least one.
- **Difficulty levels**
  - L1: one small mutation (operator swap, off-by-one, wrong constant,
    flipped condition)
  - L2: two independent mutations
  - L3: structural (deleted statement, wrong variable, swapped arguments,
    broken loop bound)
  - L4: multi-function tasks where the bug is in a helper
- **Held-out mutation operators:** reserve a few operator types that never
  appear in any training data. They test whether the model learned to repair
  or memorized operators.
- **Splits by seed problem:** train pool / validation / held-out test.
  Held-out test: at least 300 tasks, balanced across levels, frozen and
  hashed at creation. Never regenerate it.
- **Model input:** buggy code, docstring/spec, and the error output of one
  failing visible test. **Hidden tests decide the verdict.**
- **Model output:** the full corrected function.

### 5.2 Sandbox

- Docker container per execution batch, no network, read-only filesystem
  except a tmp dir, CPU/memory/pids limits, hard timeout per test run.
- Non-root user. Kill and discard the container on timeout.
- Treat all model output as untrusted.

### 5.3 Referee validation (must pass before any training)

- Every canonical solution passes; every kept mutant fails.
- A set of hand-written cheats fails: hard-coding expected outputs, deleting
  or bypassing assertions, catching all exceptions, empty/`pass` bodies,
  infinite loops, attempts to read test files or the network.
- Verdicts are deterministic across 3 reruns. Flaky tasks are dropped.

**Deliverable:** generator, sandbox, referee, `docs/phase1.md` with task
counts per level/split, referee validation results, frozen held-out hash.
Stop for approval.

## 6. Phase 2: build Raman-0

### 6.1 Corpus ("childhood")

- Human-written Python source under permissive licenses.
- Prefer code that predates LLM coding assistants (snapshots or commits from
  before 2021), so the corpus is not contaminated with model-written code.
  If that is impractical, document what was used and why.
- Remove every held-out and validation seed problem, and near-duplicates of
  them, from the corpus. Log how the check was done.
- Tokenizer trained on this corpus only.

### 6.2 Model

- Decoder-only transformer trained from random initialization. Size chosen
  from the Phase 0 throughput table so that pretraining fits in a few days
  at most (expected range: 50M to 150M parameters).

### 6.3 Training ("school")

1. **Pretraining:** next-token prediction on the corpus.
2. **Teaching level 1 only:** supervised training on rule-generated
   (buggy -> fixed) pairs from **train-pool seeds, L1 only**. These pairs are
   free and exact because we injected the bug ourselves.

L2 to L4 fix pairs are deliberately withheld. Whatever the model learns
about them must come from self-training.

### 6.4 Gate

Raman-0 must reach at least 10% pass@1 (greedy) on held-out L1 and produce
syntactically valid Python in at least 80% of attempts. If not, stop and
diagnose (corpus size, model size, training length) before any loop work.

**Deliverable:** corpus pipeline, tokenizer, training code, the Raman-0
checkpoint, `docs/phase2.md` with corpus stats, the leakage check, loss
curves, and held-out pass@1 per level. Stop for approval.

## 7. Phase 3: the self-training loop

One round:

1. Sample N train tasks from L1 to L4 (start: N = 2000), weighted toward
   levels where current pass@1 is between 5% and 80%. Levels at 0% wait.
2. Current model generates k attempts per task with sampling (start: k = 16).
3. Referee verifies every attempt.
4. Keep verified successes. Deduplicate. Cap samples per task. Weight toward
   tasks the model fails with greedy decoding.
5. Build the training set (task prompt -> the model's own verified fix),
   cumulative across rounds. Do **not** substitute the canonical solution:
   the model learns only from what it found itself.
6. Fine-tune all weights **starting from the Raman-0 checkpoint** on L1
   supervised pairs + the cumulative verified set. Always restart from
   Raman-0 so drift does not accumulate across rounds.
7. Evaluate with greedy decoding on validation and held-out test.
8. Log everything and write the round report, including the failure
   breakdown (section 9).

Run at least 5 rounds. Tune N, k and hyperparameters on **validation** only.

### Arms (same compute budget, same tasks)

- **A. Raman-0:** no self-training.
- **B. Verified loop:** the loop above.
- **C. Unverified loop:** identical, but trains on attempts **without** the
  referee filter (random sample, same dataset size). Isolates the referee.
- **D. Taught ceiling:** Raman-0 plus supervised (buggy -> fixed) pairs for
  all levels. Not self-training. Shows how close B gets to being taught
  directly.

## 8. Phase 4: report

`docs/results.md`: curves per arm, per-level breakdown, CIs, where gains
flatten, 20 inspected newly solved tasks and 20 still-failing ones (real
fixes or referee exploits?), and a plain verdict against section 9. Stop for
approval.

## 9. Pre-registered success criteria

Primary metric: held-out pass@1 (greedy) on **L2 to L4**, the levels Raman-0
was never taught.

- **Claim 1 holds (narrow base is enough to start):** the section 6.4 gate
  passes.
- **Claim 2 holds (it levels up by itself):** arm B beats arm A by at least
  10 absolute points on held-out L2 to L4 by round 5, bootstrap 95% CI on
  the difference excluding zero.
- **Referee matters:** arm B beats arm C with a CI excluding zero.
- **Stop and diagnose:** no validation gain for 3 consecutive rounds.
- **Report regardless:** which level it stalls at, and the B to D gap.

Secondary:
- Held-out mutation operators: pass@1 on bug types never seen in training.
- One external bug-fix benchmark that nothing here was trained on.
- Failure breakdown per round: wrong fix / invalid or unparseable output /
  gave up or empty output. Needed to tell "cannot" from "broken".

## 10. Phase 5 (later, separate approval): pretrained-base comparison

Run the same loop with a ready 7B to 9B open code model + LoRA adapter on
the same held-out set. Purpose: put Raman-0's numbers in context. Raman-0 is
expected to lose on absolute level; the comparison of interest is the slope
of improvement per round.

## 11. Phase 6 (later, separate approval): attack/fix self-play

Sketch only, do not start.

- Attacker finds an input that breaks a function or a vulnerability in a
  small service; referee: the exploit runs and produces the proof.
- Fixer patches it; referee: the same exploit fails and functional tests
  still pass.
- Each side's verified wins become the other side's harder curriculum.
- Targets are only purpose-built vulnerable apps we create, in isolated
  containers with no network. Nothing touches systems we do not own.

## 12. Repo layout

```
raman/
  SPEC.md
  docs/            phase reports, design docs, reviews, round reports
  tasks/           seeds, mutators, generator, frozen splits + hashes
  sandbox/         Dockerfile, runner, limits
  referee/         verdict logic, referee validation tests
  base/            corpus pipeline, tokenizer, model, pretraining
  loop/            generate, verify, build_dataset, train, evaluate
  configs/         one yaml per arm
  runs/            per-round logs (jsonl), checkpoints, metrics
```

- Fixed seeds everywhere; every run reproducible from its config.
- Log per attempt: task id, level, attempt text, verdict, failure type,
  runtime.

## 13. Session plan

One session per row. Start each with: "Read SPEC.md and everything in docs/.
Do Session N from section 13. Follow section 14." Stop at the end of each.

| # | Model | Work | Output |
|---|---|---|---|
| 1 | Opus 5.5 | Phase 0 | `docs/phase0.md` |
| 2 | Fable 5.2 | **Design only, no implementation.** (a) Referee: splits and freezing, input/output format, verdict logic, full cheat suite, every leakage path and how it is blocked. (b) Raman-0: corpus sources and the leakage check, tokenizer, model size from the Phase 0 table, pretraining and L1 teaching recipe, gate measurement. Be adversarial. | `docs/referee-design.md`, `docs/base-design.md` |
| 3 | Opus 5.5 | Implement Phase 1 exactly as designed. If the design is unworkable, stop and say so. | `docs/phase1.md` |
| 4 | Opus 5.5 | Implement Phase 2 as designed, train Raman-0, run the gate. | `docs/phase2.md` |
| 5 | Opus 5.5 | Implement Phase 3 with arms A to D. Smoke test only: 1 round, 50 tasks, k=2. | `docs/phase3-impl.md` |
| 6 | Fable 5.2 | **Review only, no code changes.** Leakage into training or corpus, ways to pass the referee without a real fix, differences between arms beyond the intended one, evaluation mistakes, anything that makes section 9 unmeasurable. | `docs/review.md` |
| 7 | Opus 5.5 | Fix every finding, rerun referee validation and smoke test, then run all arms for 5 rounds. | `docs/rounds/` |
| 8 | Fable 5.2 | Phase 4 analysis and verdict. | `docs/results.md` |

## 14. Working rules for Claude Code

- Work session by session. Stop at the end of each and wait for approval.
- Do not change sections 2 or 9 without asking.
- When a library or tool choice depends on current state, check the web
  first instead of relying on memory.
- Communicate with the owner in Turkish; code, comments, and docs in English.
- Keep reports short and lead with the result.

## 15. Risks

| Risk | Mitigation |
|---|---|
| Raman-0 too weak to ever succeed, so the loop has nothing to learn from | Section 6.4 gate; L1 teaching guarantees a starting foothold; k = 16 |
| Two unknowns at once (weak base or broken loop?) | Gate before loop; arm D shows what the base can absorb when taught directly |
| Held-out problems hiding in the pretraining corpus | Explicit removal and near-duplicate check, logged in `docs/phase2.md` |
| Corpus contains model-written code | Prefer pre-2021 code; document exceptions |
| Reward hacking the referee | Hidden tests, cheat suite, manual inspection of newly solved tasks |
| Gains are memorized mutation patterns, not repair skill | Held-out mutation operators, external benchmark |
| Eval noise mistaken for progress | >= 300 held-out tasks, bootstrap CIs, greedy decoding |
| Pretraining takes too long on one GPU | Size the model from measured Phase 0 throughput |