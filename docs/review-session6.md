# Session 6 review

Date: 2026-12-27. Reviewer: Opus 5.5, independent of the code's authors. Branch
reviewed: `session-4a` at `73f1dff`. No code was changed and nothing was run on
`tasks/frozen/heldout` or `tasks/frozen/heldout_ops` (the held-out ledger is
unchanged). The experiments below used validation tasks, the train pool, the
`raman0-v1` checkpoint on CPU and the local sandbox image.

## Result

- **3 blockers.** (1) Every round checkpoint is uploaded under the same asset
  name `model.pt`, so only one survives, and the final sync still reports
  success and self-stops the instance. (2) The documented resume for `rounds`
  starts a new run from round 1 in a new directory. (3) A single model output can
  abort the referee host (OOM through stdout, malformed frames, or exit code
  125/126/127 read as "Docker unavailable"). The same output is generated again
  after a restart, so the run cannot get past it.
- **6 major findings.** The loop does not monitor the audit false-positive
  rate. Evaluation outputs are not saved and attempt logs are not synced.
  Infrastructure failures can still be scored as `wrong`. The L2 to L4 train
  tasks are buggy copies of functions memorised in L1 teaching. Sibling
  functions from the same source file sit on both sides of the split. A
  restart can reuse stale data, because the config is not checked and
  `model.pt` is not written atomically.
- **The referee itself held.** No cheat beyond `referee/cheats.py` produced a
  `pass`. The train pool, teaching data and round data are disjoint from the
  evaluation seeds. Arm C gets no verdicts.
- **Verdict:** Session 7 can start once the 3 blockers and majors M1 to M3 are
  fixed and the referee validation and smoke test have been rerun. M4 and M5 are
  design threats for the owner to decide on before 7b. Fixing them is not a
  precondition.

Scripts used: `docs/review-session6-scripts/` (they expect the clone at /home/claude/review and Raman-0 in /home/claude/r0).

Legend: **[ran]** = confirmed by running something here; **[read]** = found by
reading the code.

## Blockers

### B1. All round checkpoints share the release asset name `model.pt`; only one survives [ran]

`ops/sync.sh:23` globs `rounds/round_*/*/model.pt`. `ops/upload.py:55` names
each asset `os.path.basename(f)`, which is `model.pt` for all 20 round
checkpoints (4 arms × 5 rounds). The checkpoints are the same size, because
the architecture is the same.

What happens, simulated against a fake GitHub API (`docs/review-session6-scripts/sim_upload.py`,
6 fake checkpoints):

- First sync: the first `model.pt` uploads. The other five get HTTP 422
  `already_exists`. Exit 1, which the periodic sync loop ignores.
- Every later sync, including the final one: every `model.pt` "already exists
  with the same size" and is skipped. **Exit 0.**
- `run.sh:58-61` then sets `uploaded=1` and calls `selfstop.sh`. The release
  holds one round-1 checkpoint. The owner is told to destroy the instance, and
  19 of the 20 checkpoints are lost. Round r+1 starts from them, and Session 8
  needs them.

**Fix:** name assets by path, for example `round_3-B-model.pt`. Make upload.py
refuse two inputs with the same basename. After uploading, verify the asset
list against the full expected set, not per file.

### B2. `./ops/run.sh rounds --resume` does not resume [read]

`run.sh:19` makes a new `RUN_ID` from the clock unless one is exported, and
`run.sh:45` runs the loop in `$RUNS/rounds`. `--resume` only reaches
`pretrain`. Pretrain resumes because it uses a fixed directory
(`$RAMAN_DATA/runs/pretrain`). The rounds directory is not fixed. The recovery
steps in `docs/phase2-launch.md` ("`./ops/run.sh <stage> --resume`") therefore
start a fresh 5-round run from round 1 in a new directory, with no warning.

Consequences:

- The paid compute is repeated.
- Every held-out look made before the interruption is made again: new ledger
  entries for the same checkpoints and seeds.
- SPEC 3.3 and 7 ("restarts from its last completed step") are not met.
- The resume path described in `docs/cloud-design.md` section 6 (fetch the
  latest checkpoint from the release when the local one is missing) does not
  exist for rounds.

**Fix:** use a fixed rounds directory (`$RAMAN_DATA/runs/rounds`), or require
`RUN_ID` with `--resume` and refuse to start otherwise. Write the loop's config
hash next to the markers (see M6). Document how to resume on a new instance once
B1 is fixed: download the round checkpoints and the `.done`, `data.jsonl` and
`attempts.jsonl` files.

### B3. Untrusted model output can abort or OOM the referee host, permanently [ran]

All of the following were run on validation tasks (`docs/review-session6-scripts/cheats2.py`,
`cheats3.py`, `orphan.py`):

| Output | Result on the host |
|---|---|
| `os._exit(125)` at module level | `SandboxUnavailable` raised (stderr empty). `judge_many` re-raises and the loop dies |
| `x = 0; os._exit(127)` in the entry function (first input) | `SandboxUnavailable` (stdout empty, rc 127). The same happens for 126 |
| writes frames `{"i":k,"o":["ok",["f","zz"]]}` to fd 3 | `ValueError` from `float.fromhex` in `typed.equal` (host). Loop dies on float-valued tasks |
| writes frames `{"i":k,"o":5}` to fd 3 | `TypeError` in `typed.outcome_equal` (host). Loop dies on every task |
| writes 100 MB to fd 3 per input | **host OOM-killed** (7 GB machine, peak 6.8 GB). 400 MB once took 1.4 s and 837 MB of host RSS (2× the output) before the `too_large` verdict |
| `signal.signal(SIGALRM, SIG_IGN)` then an infinite loop, with the host process killed meanwhile | the container keeps running, 1 CPU pinned, indefinitely |

Causes:

- `referee/sandbox.py:59` treats rc 125, 126 or 127 with empty stdout as a
  Docker failure. A candidate can produce exactly that. The runner sends the
  container's stderr to `/dev/null` before any candidate code runs
  (`runner.py:79-82`), so a candidate can never write to stderr. Docker errors
  always do.
- `sandbox.py:80` uses `subprocess.run(capture_output=True)`. It buffers
  everything before the 256 KB check at line 86, and the container's memory
  limit does not bound the pipe.
- `verdict.judge` does not catch exceptions from comparing forged outcomes.
- The container has no deadline of its own. The host enforces the only one, so
  if the host dies the containers are orphaned.

`os._exit(127)` after a failed exec is a common idiom in PyPI code, the corpus.
The other outputs are adversarial. Each needs only one occurrence among about
65k judged attempts per round. A restart regenerates the same attempts from the
same seed, so the run fails at the same point every time and the instance
self-stops (or idles) on `FAILED`.

**Fix:**

- Treat a run as infrastructure-failed only if docker's stderr is non-empty
  (or, better, see the hello frame in M3).
- Read stdout with `Popen` and a bounded reader: kill at `MAX_OUTPUT + 1` bytes.
- Validate every frame's shape and the tags of encoded values before comparing
  them. Any malformed frame is `protocol`.
- Wrap `judge()` so that any non-`SandboxUnavailable` exception becomes
  `wrong:protocol`.
- Give each container its own deadline: `--ulimit cpu=15`, plus a `timeout`
  wrapper or `--stop-timeout`. Remove stale `raman-*` containers in
  `ensure_available()`.
- Add all of the above to the cheat suite.

## Major

### M1. The loop does not measure the audit false-positive rate [read]

`referee-design.md` section 9 says the audit false-positive rate (passing
attempts that fail the audit set) is measured every round, and that above 2% in
any level the run stops. `rounds/loop.py` never judges `audit_inputs`; no code
under `rounds/`, `base/` or `ops/` refers to it. Self-training is exactly where a
weak hidden set gets exploited, and this was the run-time defence against it.
SPEC 15 lists "manual inspection of newly solved tasks" as the other defence,
and M2 makes that impossible too.

Baseline measured here [ran]: Raman-0's 62 validation passes re-judged on the
audit inputs gave **0 audit failures**, and 62/62 still pass on hidden inputs.

**Fix:** in `attempts()`, judge every B `pass` on the audit set as well. Store
`audit` per row and write the per-level false-positive rate to the report. Stop
at more than 2%. The cost is one extra container per passing attempt.

### M2. Evaluation outputs are not saved and attempt logs are not synced [read]

- `loop.py:276-278` stores only `per_task` verdicts. The generated text of every
  validation and held-out evaluation is thrown away. SPEC 8 needs "20
  inspected newly solved tasks and 20 still-failing ones (real fixes or referee
  exploits?)". That cannot be done without regenerating, which would mean new
  held-out looks.
- `ops/sync.sh:13` excludes `attempts.jsonl`. These files are the per-attempt
  log that SPEC 12 requires and the only record of what C trained on besides
  `data.jsonl`. They are lost when the instance is destroyed.

**Fix:** write `eval_<split>_outputs.jsonl` (task_id, output, verdict, reason),
as `base/gate.py` already does. Gzip and sync `attempts.jsonl`, or upload it as
a release asset after each round.

### M3. Infrastructure problems can still be scored as `wrong` [ran + read]

The 2026-12-27 fix handles a dead daemon that answers with a recognisable
error. Several cases are still turned into model verdicts:

- **Load-dependent timeouts [ran].** The 10 s wall clock (`sandbox.py:81`)
  includes container start and host contention. 24 validation canonicals with
  `sleep(0.21)` per call (correct, about 8.5 s of work): 22 pass with 1 worker,
  **15** pass with 12 workers on 2 cores. Plain canonicals were fine even at 6×
  oversubscription (329/329 pass). So the risk is limited to slow-but-correct
  outputs, but those verdicts are not deterministic, and SPEC 5.3 says verdicts
  must be.
- **Hung (not dead) daemon [read].** Every attempt hits `TimeoutExpired`, so
  every verdict is `timeout` → `wrong`. Then `_kill()` (`sandbox.py:30-32`) runs
  `docker kill` with no timeout and can hang the loop forever while the
  instance bills.
- **Wrong or broken image [read].** `ensure_available()` only checks that the
  image exists. If `/sandbox/runner.py` is missing or Python fails to start
  (rc 1 or 2, stderr not in `INFRA_ERRORS`), every attempt is `crash` →
  `wrong`. This is the same class as the bug fixed on 2026-12-27.
- **Mid-attempt daemon loss** after the first frame gives `protocol` →
  `wrong`, because `check_infra` returns as soon as stdout is non-empty.
- **Host OOM** (exit 137 from the host OOM killer, not the container's limit)
  gives `crash` → `wrong`.

**Fix (one mechanism for most of these):** the runner writes a `hello` frame
before reading or executing anything. The host:

1. raises `SandboxUnavailable` for any failure without a `hello` frame,
   including a timeout (use the partial stdout in `TimeoutExpired`);
2. starts the per-attempt wall clock at `hello`, not at `docker run`;
3. treats non-empty stderr as infrastructure.

Also: give `_kill` a timeout. Add a canary to `ensure_available()` (one known
canonical must pass, one known mutant must fail). Run the canary every few
hundred attempts, and abort the round if it fails.

### M4. L2 to L4 train tasks are buggy copies of functions already memorised in L1 teaching [ran]

2,304 of 2,306 train-pool L2 tasks, 3,685 of 4,481 L3 and 187 of 250 L4 come
from seeds whose exact canonical is the target of an L1 teaching pair. L1
teaching drove task loss to about 0.01 (`docs/phase2.md`). Greedy Raman-0 on 12
random train tasks per level (`docs/review-session6-scripts/train_probe.py`):

| Level | Train pool (12 tasks) | Validation (gate) |
|---|---|---|
| L2 | 8 pass, 7 of them the exact canonical | 28% |
| L3 | 0 pass | 0% |
| L4 | **6 pass, all exact canonicals** | **3%** |

So on the train side the model "fixes" L2 and L4 largely by recalling the seed
function. This has three effects:

- B's verified L2 to L4 data will be mostly memorised canonicals, much like D's.
- The probe that weights levels (`loop.py:112-127`) measures recall on train
  seeds, not repair. For example, L4 looks live on train while it sits at 3% on
  validation.
- Claim 2 can come out negative for this reason and not because self-training
  fails.

This is not leakage: held-out seeds are disjoint, so the measurement stays
valid. It is a design threat.

**Suggested (owner decision, before 7b):** split train-pool seeds into
L1-teaching seeds and self-training seeds, disjoint. This changes neither the
frozen sets nor SPEC 9. Alternatively, pick round tasks only from seeds that
have no L1 pair. At least report the train-vs-validation gap per level.

### M5. Sibling functions from the same source file are on both sides of the split [ran]

Clustering (`tasks/split.py:82-141`) merges by name, token trigrams at 0.7 or
more, a shared helper, or behaviour. It does not merge by source file.

| Split | TheAlgorithms seeds | ...with a train-pool seed from the same file |
|---|---|---|
| validation | 28 | **15** |
| heldout | 49 | **21** |
| heldout_ops | 31 | 11 |

Example: `reaumur_to_celsius` and `reaumur_to_kelvin` are in validation,
`reaumur_to_fahrenheit` is in train, and they share one template (trigram
Jaccard 0.60 to 0.64). **14 of Raman-0's 62 validation passes** have trigram
Jaccard ≥ 0.5 to a train canonical, all from such pairs (`docs/review-session6-scripts/leak_val.py`).

Under SPEC 2.4 these are different problems, so this is not a violation. But
B self-trains on the train siblings, and the held-out siblings then become
easier by template recall. Part of a B − A gain could be recall, not repair.

The frozen sets must not be regenerated. **Suggested:** pre-register now, before
any loop held-out look, a secondary analysis of the B − A difference on held-out
tasks without a same-file train sibling. In a future split, cluster by file.

### M6. A restart can reuse stale data [read]

- `loop.py:350` overwrites `loop_config.json` on every start and compares
  nothing. A restart with different `--tasks`, `--k`, `--cap` or a changed
  `ROUNDS`/`LOOP_EXTRA` silently mixes old marked steps with new settings.
  **Fix:** store a hash of the config and the git commit in the run directory,
  and refuse to resume on a mismatch.
- `base/finetune.py:55` writes `model.pt` with `torch.save` directly. The
  30-minute background sync (`run.sh:33`) can upload a half-written file. The
  loop itself is safe, because the `train.done` marker comes later. **Fix:** write
  to a temporary file, then `os.replace`, as `pretrain.save` does.
- `cumulative()` (`loop.py:219-225`) reads every `data.jsonl` that exists
  without checking its `.done` marker. It is safe today only because
  `new_data` runs first in the same round. **Fix:** check the marker.

## Minor

| # | Where | Finding | Fix | How |
|---|---|---|---|---|
| m1 | `tasks/build_all.py:67` | Per-attempt checks (canonical passes, buggy fails, 3 reruns) run only on evaluation sets, never on the 10,529 train-pool tasks. Generation used `per_input_timeout=0.05` against the referee's 2 s, so a slow but correct mutant could pass as "buggy". **I checked:** all 269 train tasks with a "timed out" error line and 400 random others: buggy fails 669/669, canonical passes 669/669. | Run the same check on the whole pool once (about 20 minutes on 16 cores) and drop failures. | ran |
| m2 | `rounds/loop.py:262`, `base/gate.py:45` | The frozen manifest and ROOT hash are not verified before evaluation (referee-design 6.4 says evaluation code refuses to run on a mismatch). Only `run_validation` checks it. | Call `split.verify()` in `evaluate()` and `gate.main()`. | read |
| m3 | `loop.py:279-283` | Loop ledger entries lack the checkpoint sha256, run id and seed. They are written after judging, so a crash mid-judge leaves an unrecorded look. Sync is every 30 minutes, so up to 30 minutes of looks can be lost with the instance. The repository ledger is never merged from `raman-runs`. | Record sha, run id and "started" before generating. Run sync right after each held-out evaluation. Merge in 7b. | read |
| m4 | `loop.py:192-209` | B and C differ in more than the filter. B rows have weight 2.0 on greedy failures and a cap of 4 per task. C rows have weight 1.0 and no cap. B therefore gets a larger sampling share of self-data. The bias works against B (C's noisy data gets less exposure), so it does not inflate "referee matters". Duplicates across rounds are not removed for either arm. | Match C's total weight per level to B's (B's mean weight per level), and apply the same per-task cap. Deduplicate cumulatively. | read |
| m5 | `tasks/split.py`, frozen task JSON | Cluster ids are not stored (no `cluster_id` field; `seed_split.json` maps seed to split only). Phase 1 asks for bootstrap over clusters. | Persist the clusters (recompute deterministically with `split.cluster`). Until then, bootstrap over `seed_id`. | read |
| m6 | `base/finetune.py:34-54` | No check for a non-finite loss. A diverged arm would produce garbage and be scored as `invalid`, as if it were a model result. | Raise on a non-finite loss, as `pretrain.py:146` does. | read |
| m7 | `tasks/mutate.py:61-66` | The docstring says train operators never touch held-out node types. In fact `arith_swap` and `wrong_var` do edit slice bounds. 105 train tasks change a slice (24 by `arith_swap`, e.g. `a[:n//2]` to `a[:n*2]`). This partly overlaps `slice_shift`, a held-out operator. | Exclude nodes inside `ast.Slice` for all train operators, or report the HO slice result with this caveat. | ran |
| m8 | `tasks/seeds.py` | HumanEval near-duplicates are not excluded from seeds (SPEC 5.1), only from the corpus. Train seeds include HumanEval/13 (gcd: `euclidean_gcd` trigram Jaccard 0.59, and 5 `greatest_common_divisor` seeds), /31 `is_prime`, /53 `add`. | Exclude these problems when HumanEvalFix is built (Phase 4), or drop the seeds. | ran |
| m9 | `base/gate.py:85` | For `heldout_ops` the level key becomes `"HO" + "HO1"[1:]`, i.e. `HOO1`. Cosmetic. | Use `t["level"]`. | read |
| m10 | `loop.py:79-84`, `gate.py` | The loop evaluates in bf16 on GPU, batched by length (64). The gate used CPU fp32 in file order (32). Arm A's numbers in the loop will not equal the gate's 14.6%. The difference is the same for every arm. | Note it in the 7b report, and quote arm A from the loop. | read |
| m11 | `ops/fetch_release.py` | Only sizes are checked. `raman0_l1.pt` is not compared with its known sha256 (`46b84272...`). | Check sha256 for the three files. | read |
| m12 | `ops/run.sh:56` | `kill $SYNC` kills the loop subshell but not a `sync.sh` already running. Two concurrent `upload.py` processes can race (422), and then the instance stays up and keeps billing. | `wait` for the running sync, or use `flock`. | read |
| m13 | `ops/selfstop.sh` | Still unverified on Vast VMs (already acknowledged). `docs/phase2-launch.md:62` says never to use Stop, but self-stop does exactly that. Disk keeps billing until the owner destroys the instance. | Verify in the 7a preflight. Say in the launch doc that the owner still has to destroy. | read |
| m14 | `sandbox/runner.py` | referee-design section 3 says the runner drops `os`, `subprocess`, `socket` and `ctypes` from `sys.modules`. Not implemented. It is only a second layer, and the container is the boundary. | Update the design doc or implement it. | read |
| m15 | `typed.py:108-116` | Dict equality does not reject duplicate keys in a forged frame, so `[[k1,v1],[k1,v1]]` equals `[[k1,v1],[k2,v2]]`. This is exploitable only with partial knowledge of the expected output. | Reject duplicate keys and enforce sorted set encodings when frames are validated (B3). | read |

## Checked and found sound

- **Referee cheats.** Beyond `cheats.py` I tried: early exits with Docker's
  exit codes; forged and malformed frames on the real output fd; output floods;
  reading the inputs through frame introspection; ignoring SIGALRM. None of them
  produced a `pass`. The differential design holds: the expected values never
  enter the container. All the damage was to availability (B3).
- **Leakage.**
  - All 10,529 train-pool tasks come from seeds whose split is `train`.
  - No train task id appears in `tasks/frozen`.
  - No held-out operator appears in the pool.
  - Round data, probe and greedy check use only the train pool.
  - Evaluation outputs are never trained on.
  - The tokenizer is trained on the cleaned corpus only.
  - The corpus contains no function named like a validation seed with trigram
    Jaccard above 0.13 (decoded the whole `train.bin`, 125,294 documents,
    `docs/review-session6-scripts/corpus_scan.py`).
  - The held-out sets were not scanned, to keep them unlooked. The same script
    can do it without a model.
- **Arms.**
  - All arms use the same tasks, the same step count (`loop.py:305`) and the
    same fine-tune seed.
  - `Stream.batch` is a pure function of (seed, step), so every arm sees the
    same corpus batches even though they share one `Stream`.
  - C never receives a verdict. Its only referee-derived inputs are B's count
    per level and the shared task choice, both intended (referee-design 11.4).
  - In round 1, C's attempts are identical to B's (same checkpoint and seed);
    this is fine.
  - A2 trains on L1 pairs only, with B's steps.
  - `tests/test_loop_select` passes.
- **Measurement.** The Wilson interval is correct. Per-level counts come from
  each task's own level. Of the 62 Raman-0 validation passes, 62 pass again on
  hidden inputs and 62 pass on audit inputs. Of the wrong answers, 221 are
  mismatches, 5 load errors and 2 out-of-memory crashes, all genuine model
  failures.
- **Token.**
  - The token lives only in the environment. It is not in `RUN.json` or the
    logs, and containers get no host environment (`-e PYTHONHASHSEED` only).
  - The clone credential helper is not persisted.
  - `upload.py` never prints the token.

## Verdict

**Session 7 can start once B1 to B3 are fixed**, together with M1 (audit
false-positive monitor), M2 (save evaluation outputs, keep attempt logs) and
M3 (hello frame: infrastructure failure is never a verdict). M6 is a few lines
and should go in at the same time. After the fixes, 7a must rerun
`referee.run_validation` with the new cheats from B3 added, rerun the smoke
test, and in the preflight run one resume test: kill the loop mid-round,
restart it with the documented command, check that it continues at the right
step, and check that all round checkpoints appear on the release under distinct
names.

M4 and M5 do not stop the run, and they do not invalidate the SPEC 9
comparison. They can make claim 2 fail (M4) or overstate it (M5). The owner
should decide on them before 7b. For M5 that means pre-registering the
sibling-free held-out subset analysis before the first loop held-out look.
