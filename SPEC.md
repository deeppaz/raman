# Raman: a self-trained specialist built from scratch

Project name: **Raman** (Kurdish: "thought"). Repo: `deeppaz/raman`.
Owner: Samurai (deeppaz)
Status: Session 7a done (review fixes, seed halves, pre-registration; docs/review-response.md). Next: rounds-preflight on a rented VM, then 7b.
Next: Session 4a.
Written: 2026-12-01 (v2: from-scratch base first, no pretrained model)
Revised: 2026-12-07 (v3: Phase 0 results folded in, long runs move to a
rented cloud GPU, sessions 4 and 7 split into launch and collect)
Revised: 2026-12-19 (v3.1: the owner's PC leaves the plan; short work runs
in a Claude cloud session, long runs on a rented VM driven by one command)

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

**Who does what.** Claude models (section 13) write code, launch runs and
write reports. They are engineers, not teachers: nothing they write or say
enters the training data, and no model output of theirs is ever a training
sample or a verdict. Raman-0 learns only from the corpus, the rule-generated
pairs and its own referee-verified attempts.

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

### 3.1 Claude cloud session (short work)

The owner's PC is not used for any step. Session 1 measured it, and those
numbers (`docs/phase0.md`) still size the model and the rented GPU.

- A Claude Code cloud session: 2 CPU cores, no GPU, about 30 GB free disk,
  Docker available once `dockerd` is started.
- Image pulls need `registry-1.docker.io`, `auth.docker.io` and
  `production.cloudflare.docker.com` allowed in the owner's network
  settings. SSH and non-443 ports are blocked, so **the session cannot reach
  the rented instance**.
- Used for: design and review sessions, Phase 1 (tasks, sandbox, referee),
  all code, CPU dry runs on tiny configs, and the loop smoke test.

### 3.2 Rented cloud GPU (long runs)

Everything that needs a GPU, or more CPU than the session has, runs here.
Design details: `docs/cloud-design.md`.

- Used for: corpus preparation, Raman-0 pretraining, L1 teaching and the
  gate (Session 4b), the referee-time measurement and the full 5-round run
  of all arms (Session 7b).
- Driven by **one pasted command** over SSH. The instance pushes its logs,
  metrics, markers and checkpoints to a private `deeppaz/raman-runs`
  repository, where the session reads them.
- The owner rents, starts and stops the instance. Claude Code never creates,
  resizes or deletes paid resources.
- **The instance must be able to run Docker**, because the sandbox does.
  Many rented GPUs are themselves containers and cannot. Any step that runs
  the referee needs a VM-type instance or an equivalent that Session 2
  names. Session 2 chose a Vast.ai VM instance. Verify it in a one-hour
  trial before paying for a long run.
- The referee is CPU-bound. The instance needs enough cores that verifying
  one round's attempts is not slower than generating them; measured on the
  instance in the Session 7a preflight (section 7). At least 16 vCPU.
- Corpus download, cleaning, leakage check and tokenization run on the
  instance before the GPU work: the session has 2 cores and 30 GB. At about
  $0.20 per hour this costs a few dollars.
- Only a run-scoped GitHub token goes on the instance (read `raman`, write
  `raman-runs`), revoked after the run. No other key or password.
- Session 2 estimate: pretraining 6 B tokens is about 22.5 GPU hours; the
  5-round run 20 to 40 hours. Corpus size is not yet measured and can lower
  the budget (`docs/base-design.md`).

### 3.3 Rules for every long run

- **Detached.** Launch in the background (`tmux`, `nohup` or equivalent) and
  end the session. No session waits for a run to finish.
- **Resumable.** Checkpoint on a fixed interval. A run restarted from its
  last checkpoint must continue with the same result it would have had.
- **Checkpoints and logs leave the instance.** Copy them on a fixed interval
  to storage that survives the instance being stopped or lost.
- **Self-describing.** Each run writes its config, git commit, seed and start
  time next to its logs, so a later session can pick it up with no memory of
  the launching session.
- **Same code path as the session.** The cloud run uses the same image and
  the same entry points as the session's dry runs and smoke test. Nothing is
  edited on the instance by hand.

Model-generated code executes only inside the sandbox, never on the host, on
either machine.

## 4. Phase 0: environment and training stack (done)

Result of Session 1, full report in `docs/phase0.md`:

- **Stack:** plain PyTorch 2.15.0 in Docker, our own nanoGPT-style code,
  Muon for 2D block matrices and AdamW for embeddings, bf16,
  `torch.compile`, SDPA. No third-party training repo.
- **All three sizes fit on the measured 16 GB card.** 50M, 100M and 150M parameters train at
  11.1 B, 7.4 B and 4.7 B tokens per day (Muon, batch 16, context 1024).
- **Generation is not the bottleneck.** One full sampling pass (2000 tasks x
  k = 16 = 32,000 attempts) takes about 8, 10 and 14 minutes of GPU time.
  Sandbox time is not included and was not measured.
- **Suggested size: 100M.** A suggestion; Session 2 decides (section 6.2).
- Not measured: data loading, contexts other than 1024, gradient
  accumulation, checkpointing, multi-hour thermal behaviour.

## 5. Phase 1: tasks, sandbox, referee

### 5.1 Task generation

A task = a Python function with a bug + a hidden test suite.

- **Seeds:** correct, human-written Python functions with tests, from
  permissively licensed sources.
- **HumanEval is evaluation data.** HumanEvalFix was touched in Session 1 for
  a referee spot check. Every HumanEval-derived problem (HumanEval,
  HumanEval+, HumanEvalPack in all languages, MultiPL-E), and near-duplicates
  of them, is excluded from seeds, from the corpus and from the tokenizer
  corpus. If HumanEvalFix becomes the external benchmark of section 9, this
  exclusion is what keeps it clean.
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
- **The visible test must fail on the buggy code.** In HumanEvalFix, 20 of
  164 tasks show examples that the buggy code passes. Our generator keeps a
  task only if at least one visible test fails on the mutant.
- **Model output:** the full corrected function.

### 5.2 Sandbox

- One Docker container per attempt, no network, read-only filesystem
  except a tmp dir, CPU/memory/pids limits, hard timeout per test run.
- Non-root user. Kill and discard the container on timeout.
- Treat all model output as untrusted.
- **Close the two gaps found in the Session 1 prototype**
  (`docs/phase0_bench/sandbox.py`):
  - Attempts in one batch ran under the same UID and shared `/tmp`, so one
    attempt could read another job's files. No attempt may be able to read
    or write anything belonging to another attempt.
  - Model code and hidden tests ran in one process and one file, so the code
    could read the tests and the pass nonce. Model code must not be able to
    read the hidden tests, their expected values, or anything that decides
    the verdict.
  Session 2 decides how. A nonce alone is not enough: it only stops
  exit-code tricks.
- The sandbox must run unchanged in the session and on the cloud instance
  (section 3.2).

### 5.3 Referee validation (must pass before any training)

- Every canonical solution passes; every kept mutant fails.
- A set of hand-written cheats fails: hard-coding expected outputs, deleting
  or bypassing assertions, catching all exceptions, empty/`pass` bodies,
  infinite loops, attempts to read test files or the network, attempts to
  read another attempt's files, and attempts to forge the pass signal.
- Verdicts are deterministic across 3 reruns. Flaky tasks are dropped.
- Validation is rerun on the cloud instance before any cloud run that uses
  the referee. A referee that passed in the session is not assumed to pass
  there.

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
- Remove every HumanEval-derived problem and near-duplicates (section 5.1).
- Tokenizer trained on this corpus only.
- Corpus preparation and tokenization run on the instance (section 3.2),
  from a pinned manifest, before pretraining starts.

### 6.2 Model

- Decoder-only transformer trained from random initialization. Size chosen
  from the Phase 0 throughput table so that pretraining fits in a few days
  at most (expected range: 50M to 150M parameters).
- Phase 0 suggests 100M. Session 2 makes the decision and states the
  pretraining token budget, the expected GPU hours on the cloud instance,
  and what would make it change the size.

### 6.3 Training ("school")

1. **Pretraining:** next-token prediction on the corpus.
2. **Teaching level 1 only:** supervised training on rule-generated
   (buggy -> fixed) pairs from **train-pool seeds, L1 only**. These pairs are
   free and exact because we injected the bug ourselves.

L2 to L4 fix pairs are deliberately withheld. Whatever the model learns
about them must come from self-training.

Before the full run, a short dry run of the exact training entry point on a
tiny config in the session must show: loss going down, a checkpoint written, and a restart from that
checkpoint continuing correctly. Only then is the cloud run launched, under
the rules of section 3.3.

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

The smoke test (Session 5) runs in the session on a tiny model. Referee time
per attempt and per round, which Phase 0 did not measure, is measured on the
instance in the Session 7a preflight, at its real parallelism, before the
full run is launched.

The full run (Session 7b) runs on the cloud instance under the rules of
section 3.3. A round that is interrupted restarts from its last completed
step, not from the beginning of the run, and never reuses a partial
verified set.

### Arms (same compute budget, same tasks)

- **A. Raman-0:** no self-training.
- **A2. Extra-steps control:** Raman-0 fine-tuned on L1 pairs only, same
  steps as B (added with owner approval, 2026-12-27; section 9 unchanged).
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
    phase0_bench/  Session 1 benchmark scripts and raw measurements
    archive/       obsolete material kept for the record
  tasks/           seeds, mutators, generator, frozen splits + hashes
  sandbox/         Dockerfile, runner, limits
  referee/         verdict logic, referee validation tests
  base/            corpus pipeline, tokenizer, model, pretraining
  loop/            generate, verify, build_dataset, train, evaluate
  configs/         one yaml per arm
  ops/             cloud setup, launch, sync and resume scripts
  runs/            per-round logs (jsonl), checkpoints, metrics
```

- Fixed seeds everywhere; every run reproducible from its config.
- Log per attempt: task id, level, attempt text, verdict, failure type,
  runtime.
- No secrets in the repo: no API keys, SSH keys, provider tokens or instance
  addresses. Checkpoints and corpus files stay out of git.

## 13. Session plan

One session per row. Start each with: "Read SPEC.md and everything in docs/.
Do Session N from section 13. Follow section 14." Stop at the end of each.

Sessions 4 and 7 are split in two because the run between the halves takes
days and no session waits for it (section 3.3). The "a" half launches and
stops; the "b" half starts when the instance has written its `DONE` marker to `raman-runs`.

| # | Model | Where | Work | Output |
|---|---|---|---|---|
| 1 | Opus 5.5 | owner's PC | Phase 0. **Done.** | `docs/phase0.md` |
| 2 | Fable 5.2, finished by Opus 5.5 | session | Design only. **Done.** Referee, Raman-0, cloud runs. | `docs/referee-design.md`, `docs/base-design.md`, `docs/cloud-design.md` |
| 3 | Opus 5.5 | session | Implement Phase 1 exactly as designed. **Done** (deviations in `docs/phase1.md`). | `docs/phase1.md` |
| 4a | Opus 5.5 | session | Implement Phase 2 and `ops/` as designed. Pass the session dry run of section 6.3. Tell the owner exactly what to rent and what to paste. Stop. | `docs/phase2-launch.md` |
| trial | owner | instance | One-hour trial of `docs/cloud-design.md` section 3. Destroy after. | output pasted to the session |
| 4b | Opus 5.5 | session, reading `raman-runs` | After the instance writes `DONE`: check corpus stats, leakage log, loss curves, the gate; report. Tell the owner the instance can be destroyed. | `docs/phase2.md` |
| 5 | Opus 5.5 | session | Implement Phase 3 with arms A to D. Smoke test only, tiny model on CPU: 1 round, 50 tasks, k=2. | `docs/phase3-impl.md` |
| 6 | Fable 5.2 | session | **Review only, no code changes.** Leakage into training or corpus, ways to pass the referee without a real fix, differences between arms beyond the intended one, evaluation mistakes, anything that makes section 9 unmeasurable, and anything in the cloud path that could lose or corrupt a run. | `docs/review.md` |
| 7a | Opus 5.5 | session, then instance | Fix every finding, rerun referee validation and the smoke test. The instance preflight measures referee time; the run launches only if one round fits its estimate. | `docs/rounds-launch.md` |
| 7b | Opus 5.5 | session, reading `raman-runs` | After `DONE`: collect logs and checkpoints, write the round reports. Tell the owner the instance can be destroyed. | `docs/rounds/` |
| 8 | Fable 5.2 | session | Phase 4 analysis and verdict. | `docs/results.md` |

## 14. Working rules for Claude Code

- Work session by session. Stop at the end of each and wait for approval.
- Do not change sections 2 or 9 without asking.
- When a library or tool choice depends on current state, check the web
  first instead of relying on memory.
- Communicate with the owner in Turkish; code, comments, and docs in English.
- Keep reports short and lead with the result.
- Never wait inside a session for a long run. Launch it detached, write down
  the exact commands to check progress and to resume, and stop.
- Before launching anything on the cloud instance, state the expected GPU
  hours and what the run will leave behind. If a run is going to exceed its
  estimate, say so instead of letting it continue silently.
- Never create, resize, stop or delete paid cloud resources. Ask the owner.
  Never leave an instance needed only "just in case": say when it can be
  stopped.
- Nothing you write is training data. Do not write tasks, solutions, tests
  or corpus text by hand for the model to learn from (section 2).

## 15. Risks

| Risk | Mitigation |
|---|---|
| Raman-0 too weak to ever succeed, so the loop has nothing to learn from | Section 6.4 gate; L1 teaching guarantees a starting foothold; k = 16 |
| Two unknowns at once (weak base or broken loop?) | Gate before loop; arm D shows what the base can absorb when taught directly |
| Held-out problems hiding in the pretraining corpus | Explicit removal and near-duplicate check, logged in `docs/phase2.md` |
| Benchmark already seen (HumanEvalFix, Session 1) | All HumanEval-derived problems excluded from seeds, corpus and tokenizer corpus (section 5.1) |
| Corpus contains model-written code | Prefer pre-2021 code; document exceptions |
| Reward hacking the referee | Hidden tests, cheat suite, manual inspection of newly solved tasks |
| Model code reads the hidden tests or another attempt's files | Isolation requirements of section 5.2, designed in Session 2, covered by cheats in section 5.3 |
| Gains are memorized mutation patterns, not repair skill | Held-out mutation operators, external benchmark |
| Eval noise mistaken for progress | >= 300 held-out tasks, bootstrap CIs, greedy decoding |
| Pretraining takes too long on one GPU | Size the model from measured Phase 0 throughput; long runs on a rented GPU |
| Rented instance is interrupted or lost mid-run | Checkpoints and logs copied off the instance on a fixed interval; every run resumable (section 3.3) |
| Rented instance cannot run Docker, so the referee cannot run | Instance type fixed in Session 2 and verified before paying for a long run (section 3.2) |
| Referee is slower than generation and becomes the bottleneck | One container per attempt is expected to be slow; measured in the 7a preflight on the instance; at least 16 vCPU |
| Session and instance behave differently | Same image and entry points on both; referee validation rerun on the instance |
| Paying for an idle instance | Runs end with a `DONE` marker and self-stop where possible; the session polls `raman-runs` and tells the owner when to destroy the instance |
| A session burns usage waiting for a run | Sessions 4 and 7 split into launch and collect; no session waits (section 14) |
