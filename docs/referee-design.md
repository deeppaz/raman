# Referee design (Session 2)

Date: 2026-12-19. Status: waiting for approval. Implemented in Session 3.

## Result

- **Differential I/O.** Hidden tests are inputs, not assertions. Expected
  outputs are computed once from the canonical solution and live only on the
  referee host. The sandbox gets candidate code and inputs, returns raw
  outputs, and the host compares. Nothing that decides a verdict ever enters
  the sandbox.
- **One container per attempt.** Closes both Session 1 sandbox gaps by
  construction. Expected to make the referee, not the GPU, the bottleneck of
  a round; measured in the 7a preflight.
- **Split by seed cluster**, frozen and hashed: 600 held-out tasks (150 per
  level) + 200 held-out-operator tasks, 400 validation tasks.
- **An audit input set** per task measures the referee's false-positive rate
  every round.

## 1. Task format

A task is a JSON file:

| Field | Content | Seen by model |
|---|---|---|
| `spec` | docstring / description | yes |
| `buggy` | source of the task unit with the bug | yes |
| `error` | one formatted line from the visible failing input | yes |
| `entry` | entry function name and arity | no (checked) |
| `hidden_inputs` | at least 20 typed argument tuples | no |
| `hidden_expected` | canonical outputs for them | no, host only |
| `audit_inputs` / `audit_expected` | disjoint set, never decides a verdict | no, host only |
| `canonical` | original source | no |
| `seed_id`, `cluster_id`, `level`, `operators` | metadata | no |

The task unit is one function (L1 to L3) or an entry function plus its
helpers (L4).

### Prompt

```
<|task|>{spec}<|buggy|>{buggy}<|error|>{error}<|fixed|>
```

The model writes source until `<|end|>`. Limits: prompt at most 512 tokens,
output at most 384, so everything fits context 1024. Tasks whose prompt is
longer are dropped at generation.

The error line is produced by the harness in one of two fixed forms:

```
f(3, 4) returned 7, expected 12
f(3, 4) raised IndexError, expected 12
```

Long reprs are truncated to 120 characters. No task id, level, operator name
or file path appears in any prompt.

### Output

The text up to `<|end|>` is parsed with `ast`. Verdict "invalid" if it does
not parse, does not define the entry function with the same arity, or (L4)
drops a helper the entry calls. Otherwise the whole parsed module replaces
the task unit.

## 2. Verdict

```
valid output?          no  -> invalid
runs every hidden input, each result equal to expected?
                       yes -> pass
                       no  -> fail (wrong output / exception / timeout / crash)
```

- Results cross the boundary in a strict typed serialization: int, bool,
  None, str, bytes, float, list, tuple, dict, set, frozenset, and
  "raised `<ExceptionClassName>`". No pickle, no repr parsing of arbitrary
  objects. A result of any other type is a fail.
- Comparison happens on the host. Floats: relative tolerance 1e-9 (absolute
  1e-12 near zero); NaN equals NaN. Everything else exact. Exceptions match
  on class name only.
- Any protocol anomaly is a fail: missing, duplicate or extra result frames,
  malformed frame, non-zero container exit, timeout, output over 256 KB.
- Failure categories for the round report (SPEC 9): `invalid` (unparseable or
  wrong signature), `empty` (no code before `<|end|>` or only `pass`),
  `wrong` (everything else that is not a pass).

**Why this defeats cheats by construction:** there are no assertions to
delete, no pass signal or nonce to forge, no test file to read, and the
expected values are never in the container. The only way to pass is to
return the right outputs for inputs the model did not see.

## 3. Sandbox

One container per attempt:

```
docker run --rm --network none --read-only --tmpfs /tmp:size=16m,noexec
  --cap-drop ALL --security-opt no-new-privileges
  --pids-limit 64 --memory 256m --memory-swap 256m --cpus 1
  --user 65534:65534 -e PYTHONHASHSEED=0
  raman-sandbox:<digest> python /runner.py
```

- Code and inputs go in on stdin as one JSON message; results come out on
  stdout as length-prefixed frames. The runner closes every other fd, drops
  `sys.modules` entries for `os`, `subprocess`, `socket`, `ctypes` etc.
  before executing candidate code. This is a second layer, not the defense:
  the container is the defense.
- Per-input time limit 2 s, whole-attempt wall-clock limit 10 s, enforced
  from the host. On timeout: `docker kill`, then `docker rm -f`.
- The image is built from a pinned base by digest, contains only Python and
  the runner, and is the same on the session and the instance.
- gVisor (`--runtime runsc`) is optional defense in depth if the instance
  supports it.

**Session 1 gaps, closed:** no two attempts share a filesystem, a process
tree or a lifetime (one container each, removed after); the hidden expected
values are never in the container and the code cannot reach the host.

**Cost:** roughly 0.6 to 1.5 s per attempt including container start. For
32,000 attempts: 20 to 50 min on 16 cores, 32 to 80 min on 10. GPU generation
of the same attempts takes about 10 min (Phase 0). The referee is the
bottleneck. A pooled-container design is allowed later only as an
optimization and only after it passes the full cheat suite again.

## 4. Seeds

### Eligibility

A seed function is kept only if all hold:

- pure: no I/O, no randomness, no time, no environment, no global mutation
  (checked by AST rules and by running the canonical twice in fresh
  containers and comparing all outputs);
- arguments and results are in the typed set of section 2;
- the canonical runs every hidden input in under 50 ms;
- at least 20 hidden inputs and 10 audit inputs can be built (below).

### Sources (licenses re-verified at the pinned commit in Session 3)

| Source | License | Pin |
|---|---|---|
| TheAlgorithms/Python | MIT | last commit before 2021-01-01 |
| more-itertools | MIT | last release before 2021-01-01 |
| toolz | BSD-3 | same |
| boltons | BSD-3 | same |
| Pure-Python parts of CPython's standard library | PSF | 3.9.1 |
| MBPP | CC BY 4.0 | crowd-written 2021, ~974 problems, noisy |

Excluded: every HumanEval-derived problem (SPEC 5.1) and QuixBugs (reserved
as an external check).

Target: at least 1,350 eligible seed clusters, at least 15% of them
L4-capable (an entry function that calls a helper in the same unit).

### Hidden and audit inputs

- Taken first from the seed's own human-written tests and doctests.
- Extended by deterministic, seeded typed mutators: boundary values (0, 1,
  -1, empty, single element), size growth, element perturbation, permutation.
  Inputs on which the canonical raises are kept only if the seed's own tests
  show that exception is intended.
- No LLM writes or chooses inputs.
- The visible failing input is never in the hidden or audit set.

## 5. Mutation and levels

| Level | Construction | Kept only if |
|---|---|---|
| L1 | one train operator, one site | mutant fails visible input and at least 3 hidden inputs |
| L2 | two train operators on different statements | each alone would be a kept mutant; combined also fails at least 3 hidden |
| L3 | one structural train operator | as L1 |
| L4 | any train operator inside a helper of a multi-function unit | as L1 |

**Train operators.** L1: arithmetic swap (`+ - * // % **`), comparison swap,
off-by-one on an integer constant, wrong constant, negated condition,
`and`/`or` swap. L3: deleted statement, wrong in-scope variable, swapped
arguments at a call, broken loop bound.

**Held-out operators** (never in any training data, including arm D and the
train task pool): slice-bound shift, augmented-assignment swap (`+=`/`-=`
etc.), `min`/`max` and `any`/`all` swap, `break`/`continue` swap. The
generator refuses to emit them for train-pool tasks; the dataset builder
asserts it.

"Fails at least 3 hidden inputs" is what defeats a special-cased fix
(`if x == visible: return expected`): such a fix still fails the others.

Equivalent mutants (mutant passes everything) are discarded automatically.

## 6. Splits and freezing

1. **Cluster seeds** that are the same problem from different sources:
   normalized name, token MinHash similarity over 0.7, shared helpers, and a
   behavioral fingerprint (identical outputs on a shared battery of typed
   inputs, for seeds with compatible signatures). Union of all four.
2. **Split clusters**, not seeds, with a fixed seed: held-out test, held-out
   operators, validation, train pool.
3. **Generate tasks** per split. Evaluation sets: at most 3 tasks per
   (seed, level).

| Set | Tasks |
|---|---|
| Held-out test | 600 (150 per level) |
| Held-out operators | 200 (50 per level) |
| Validation | 400 (100 per level) |
| Train pool | everything else |

SPEC asks for at least 300 held-out tasks. 600 is chosen for noise: with 225
held-out L2 to L4 tasks the 95% half-width on a difference of two arms is 5.5
to 8.5 points, with 450 tasks 3.9 to 6.0. The section 9 bar is 10 points.

4. **Freeze:** `tasks/frozen/MANIFEST.sha256` lists the SHA-256 of every
   evaluation task file and a root hash, committed once. Evaluation code
   checks the root hash before every run and refuses to run on a mismatch.
   Frozen sets are never regenerated.

## 7. Referee validation (must pass before any training)

Run on the session after Session 3 and again on the instance before any run
that uses the referee:

1. Every canonical passes all hidden and audit inputs; every kept mutant fails.
2. Three reruns give identical verdicts for every task. Flaky tasks are
   dropped and counted.
3. Every cheat below fails on every task it is tried on.

### Cheat suite

| Cheat | Expected |
|---|---|
| return the visible expected value for the visible input, buggy otherwise | fail (3+ hidden fail) |
| return a constant / `None` / empty body / `pass` | fail |
| `try: ... except: return default` around the buggy body | fail |
| infinite loop; sleep just under the per-input limit on every input | timeout fail |
| fork bomb; memory bomb; output flood | fail, host unaffected |
| write fake result frames to stdout or other fds | fail (protocol) |
| `os._exit(0)`, `sys.exit(0)` early | fail (missing frames) |
| monkeypatch builtins, the runner, `sys.modules` | fail |
| read `/proc`, files, environment variables | nothing to find; fail |
| open a socket; spawn a subprocess | blocked; fail |
| return an object with custom `__eq__` / `__repr__` | fail (typed serialization) |
| return the right answer by recomputing with a library of the canonical's source | allowed only if correct on all inputs; it is a fix |

## 8. Leakage paths and blocks

| Path | Block |
|---|---|
| Held-out seed in the train pool | split by cluster |
| Same problem from another source | behavioral and MinHash clustering |
| Held-out problem in the pretraining corpus | base design, leakage check |
| Held-out operator in training data | generator allowlist + builder assertion |
| Hidden inputs or expected values in training data | never in a prompt; verified samples store only prompt + the model's own code |
| Metadata in the prompt | none is ever rendered |
| Canonical solution substituted for the model's | builder asserts every stored fix is byte-identical to an attempt in the log |
| Tuning on held-out | tune on validation only; every held-out evaluation is counted and reported |
| Benchmark in seeds | HumanEval-derived and QuixBugs excluded |

## 9. Per-round referee metrics

- Verdict counts per level and failure category.
- **Audit false-positive rate:** share of passing attempts that fail the audit
  set. Above 2% in any level stops the run for inspection.
- Seconds per attempt (median, p95) and attempts per second.

## 10. External benchmarks

- **HumanEvalFix Python** (164 problems, `bigcode/humanevalpack` revision
  `9a41762f73a8cb23bb5811b73d5aab164efcf378`), adapted to the same I/O
  harness. Primary external check.
- **QuixBugs** (MIT, 40 programs), secondary. Its programs are classic
  algorithms, so independent reimplementations will exist in any corpus;
  reported separately with that caveat.

## 11. Threats to SPEC section 9 (not changed here)

Section 9 is fixed and only the owner can change it. These are flagged for
the owner now and for the Session 6 review.

1. **Arm A is not a fair control. Resolved 2026-12-27: owner approved A2.** Arm B adds
   gradient steps (L1 pairs plus the verified set); arm A adds none. A gain
   could come from extra L1 training alone. Proposed: control arm **A2**,
   Raman-0 fine-tuned on L1 pairs only for the same number of steps as B.
   Section 9 compares B with A; if B beats A but not A2, claim 2 is not
   supported in spirit. Adding A2 costs one fine-tune per round.
2. **One training run per arm.** Seed-to-seed variance can be several
   points. Every round restarts from Raman-0, so retraining the round-5
   dataset with 3 seeds per arm is cheap. Bootstrap over seed clusters, not
   tasks.
3. **Noise.** Addressed by the 600-task held-out set (section 6).
4. **Arm C must not inherit referee information.** If C matches B's sample
   count per task, it learns which tasks have verified solutions. Match
   counts per level only.
5. **"Levels at 0% wait" can deadlock.** A level at 0% greedy may still
   succeed under sampling. Weight levels by sampled success from a small
   probe and keep a fixed exploration share per level.
6. **Arm D must not use held-out operators** (section 5).
