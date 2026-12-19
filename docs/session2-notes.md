# Session 2 working notes (handoff)

Date: 2026-12-19. Status: **Session 2 not finished.** Research and decisions are
done; the three design documents are not written yet. This file holds
everything needed to write them. Whoever continues: read SPEC.md,
docs/phase0.md and this file, then write `docs/referee-design.md`,
`docs/base-design.md`, `docs/cloud-design.md` and delete this file.

Nothing here changes SPEC sections 2 or 9.

## 0. What changed since SPEC v3 was written

- The owner does not want his PC involved at all. Design and code run in a
  Claude cloud session (2 CPU cores, no GPU, ~30 GB free disk). Docker works
  there once `dockerd` is started; image pulls need `registry-1.docker.io`,
  `auth.docker.io` and `production.cloudflare.docker.com` allowed in the
  owner's network settings (not allowed as of today).
- The cloud session cannot reach the rented instance (non-443 ports and SSH
  are blocked). So the instance must be driven by **one pasted command**, and
  must **push its own results** to GitHub where the session can read them.
- Owner's goal, stated today: a single-purpose, small, fast local model for
  his own use; a product later if it works. Raman-0 from scratch stays the
  plan. The pretrained-base comparison stays Phase 5 (owner did not move it).
- SPEC amendments still to make: section 3.1 ("local machine") becomes
  "Claude cloud session"; the Where column of section 13; corpus preparation
  moves to the instance (section 3.2 and 6.1 say "locally first"); the
  referee-time measurement moves from Session 5 to the 7a preflight on the
  instance, because the 2-core session is not representative.

## 1. Referee design: decisions

**Core idea: differential I/O. Expected values never enter the sandbox.**

- A hidden test is an *input*, not an assertion. Expected outputs are
  computed once from the canonical solution at task creation and stored only
  on the referee host. The sandbox receives the candidate code and the hidden
  inputs, returns raw outputs, and the host compares.
- This removes whole cheat classes by construction: deleting or bypassing
  assertions, forging a pass signal or nonce, reading the tests. There is
  nothing in the sandbox to read or forge. The only way to pass is to return
  the right outputs for inputs the model never saw when it wrote the code.
- Outputs cross the boundary in a strict typed serialization (int, bool,
  None, str, bytes, float, list, tuple, dict, set, plus "raised <ExcType>").
  No pickle. Anything else makes the seed ineligible. Floats compare with
  relative tolerance 1e-9; everything else exactly. Sets are order-normalized.
- Any protocol anomaly is a fail: missing result, duplicate result, extra
  frames, non-zero exit, timeout, output over the size cap.

**Sandbox: one container per attempt.**

- `docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL
  --security-opt no-new-privileges --pids-limit --memory --cpus --user
  <non-root>`, hard wall-clock timeout enforced from the host, container
  killed and removed on timeout.
- Per-attempt containers close both Session 1 gaps without clever code: no
  two attempts share a filesystem, a UID namespace or a process tree, and no
  process survives into the next attempt. SPEC 5.2 says "container per
  execution batch"; this is batch size 1 and should be stated as such.
- Cost, not yet measured: at 0.6 to 1.5 s per attempt, 32,000 attempts take
  20 to 50 min on 16 cores and 32 to 80 min on 10 cores (GPU generation is
  about 10 min). The referee will be the bottleneck. Measure on the instance
  in the 7a preflight. A pooled design is allowed only as a later
  optimization and only after it passes the full cheat suite again.
- gVisor (`runsc`) is optional defense in depth if the instance supports it.

**Tasks.**

- Seed eligibility: pure function(s), deterministic, arguments and results in
  the typed set above, canonical runs every hidden input in under 50 ms, no
  I/O, no randomness, no time, no globals mutated. `PYTHONHASHSEED=0`.
- Hidden inputs: inputs taken from the seed's own human-written tests and
  doctests, plus deterministic typed input mutators (rule-based, seeded).
  No LLM writes inputs. Target at least 20 hidden inputs per task.
- A mutant is kept only if the canonical passes everything, the mutant fails
  the visible input **and at least 3 hidden inputs**. That last condition is
  what defeats `if x == visible: return expected`.
- The visible failing input is never in the hidden set.
- **Audit set:** a second, disjoint input set per task that never decides a
  verdict. The share of verified attempts that fail the audit set is the
  referee's measured false-positive rate. Report it every round.
- Prompt format (plain text, no chat, special tokens):
  `<|task|> docstring/spec <|buggy|> code <|error|> one line <|fixed|>` and
  the model writes code until `<|end|>`. Error line is produced by the
  harness in a fixed format (`f(3, 4) returned 7, expected 12` or
  `f(3, 4) raised IndexError, expected 12`). No task id, level or operator
  name ever appears in the prompt.
- Output = full corrected source of the task unit (one function for L1 to
  L3, entry function plus helpers for L4). Extracted with `ast`; unparseable
  or wrong entry name/arity is the verdict category "invalid".
- Length limits so everything fits context 1024: prompt at most 512 tokens,
  output at most 384.

**Mutation operators.**

- Train operators. L1: arithmetic operator swap, comparison swap, off-by-one
  on a constant, wrong constant, negated condition, `and`/`or` swap. L3:
  deleted statement, wrong in-scope variable, swapped arguments, broken loop
  bound. L2: two train operators on different statements, each of which
  alone is a kept mutant. L4: any train operator applied inside a helper.
- Held-out operators (never in any training data, including arm D and the
  train task pool): slice-bound shift, augmented-assignment swap
  (`+=`/`-=`), `min`/`max` and `any`/`all` swap, `break`/`continue` swap.
- Train-pool tasks must never use a held-out operator, otherwise the loop
  would generate verified fixes for them and leak the operator.

**Splits.**

- Split by **seed cluster**, not by seed. Cluster seeds that are the same
  problem from different sources using: normalized name, token MinHash
  similarity, shared helpers (call graph), and a behavioral fingerprint
  (identical outputs on a shared typed input battery).
- Sizes: held-out 600 tasks (150 per level) plus 200 held-out-operator tasks;
  validation 400 (100 per level); everything else is the train pool. At most
  3 tasks per (seed, level) in the evaluation sets. SPEC asks for at least
  300; 600 halves the noise (see section 4).
- Frozen at creation: a manifest with the SHA-256 of every task file and one
  root hash, committed. Never regenerated.

**Seed sources (licenses to be re-verified at the pinned commit in Session 3).**

- TheAlgorithms/Python (MIT), pinned to a commit before 2021-01-01.
- more-itertools (MIT), toolz (BSD-3), boltons (BSD-3), pinned pre-2021.
- Pure-Python parts of the standard library (PSF).
- MBPP (CC BY 4.0, crowd-written in 2021, about 974 problems). Human-written,
  so allowed by principle 1, but noisy: every seed must pass eligibility.
- Excluded: everything HumanEval-derived (SPEC 5.1).
- External benchmark for section 9: HumanEvalFix Python (164 problems,
  revision `9a41762f73a8cb23bb5811b73d5aab164efcf378`), adapted to the same
  I/O harness. QuixBugs (MIT, 40 programs) as a second, weaker check: its
  programs are classic algorithms, so independent reimplementations will be
  in any corpus. Report it separately and say so.
- Target: at least 1,350 eligible seed clusters, of which at least 15% are
  L4-capable (multi-function).

**Cheat suite (all must fail, on the session and again on the instance).**

Hard-coding the visible case; returning a constant; empty or `pass` body;
catch-all `except` returning a default; infinite loop; fork bomb; memory
bomb; huge output; writing to stdout/stderr/other fds to forge frames;
exiting early with code 0; monkeypatching builtins or the harness; reading
`/proc`, the filesystem, environment variables; opening sockets; spawning
subprocesses; sleeping just under the timeout; returning objects with a
custom `__eq__`/`__repr__` (defeated by host-side typed comparison).

**Leakage paths and blocks.** Held-out seed in the train pool (cluster
split); same problem from another source (behavioral clustering); held-out
problem in the corpus (base design); held-out operator in training (operator
allowlist enforced by the generator and asserted by the dataset builder);
hidden inputs or expected values reaching training data (they never enter a
prompt; verified samples store only prompt and the model's code); metadata
in the prompt (none); tuning on held-out (tune on validation only; count and
report every held-out evaluation); canonical solutions substituted for the
model's own (dataset builder asserts the stored fix is byte-identical to an
attempt in the log).

## 2. Raman-0 design: decisions

- **Size: 100M** (97,517,568 parameters: d_model 768, 12 layers, 12 heads,
  vocab 16,384, tied embeddings, as in `docs/phase0_bench/model.py`).
  Reasons: the loop restarts fine-tuning from Raman-0 every round, generation
  and fine-tune cost scale with size, and the corpus is the likely limit.
  Change to 150M only if both train and validation loss plateau high
  (underfitting). If validation loss rises while train loss falls, get more
  data instead.
- **Corpus: PyPI source distributions uploaded before 2021-01-01** with a
  permissive license (MIT, BSD, Apache-2.0, ISC, PSF, Unlicense, 0BSD).
  Latest pre-cutoff sdist per project. Upload time comes from the PyPI JSON
  simple API (`upload-time`), license from the sdist's own `PKG-INFO`.
  Candidate names: the hugovk/top-pypi-packages release 2021.01 (published
  2021-01-01) plus the PyTorrent package list (218,814 packages collected
  through December 2020).
- Why pre-2021: GitHub Copilot's technical preview was June 2021, and
  HumanEval and MBPP were both published in 2021, so a pre-2021 cutoff keeps
  model-written code and both benchmarks' texts out by construction.
- Filters: `.py` only, parses under Python 3 `ast`, size and line-length
  caps, drop generated files, exact and near-duplicate removal (MinHash).
- Size check, not yet measured: PyTorrent reports 4,058,349 Python files,
  about 30 GB, across all licenses. A permissive, deduplicated, py3-only
  subset of a few GB is plausible but must be measured in Session 4a.
- Fallback if the unique corpus is too small: CodeSearchNet Python (2019,
  about 1.7 GB, licenses per repository, license field not included).
- **Token budget: 6 B tokens, at most 4 epochs.** That needs at least 1.5 B
  unique tokens (about 5.2 GB of source at 3.5 bytes per token). If the
  corpus is smaller, the budget drops to 4 times its size and that is
  reported. At the measured 85,114 tok/s: 19.6 GPU hours, about 22.5 with
  overhead, 366,211 steps at 16 x 1024. Cost at $0.20 to $0.26 per hour:
  about $5 to $6.
- **Leakage check:** remove from the corpus every function whose normalized
  name matches a validation or held-out seed, or whose token MinHash
  similarity to one is above the threshold. Also remove all HumanEval and
  QuixBugs texts by the same method. Log counts. Then a loss-based audit:
  Raman-0's per-token loss on held-out canonical solutions must not be
  lower than on matched unseen functions. Honest limit: independent
  reimplementations of classic algorithms cannot all be found; report
  held-out results separately for "classic" and "library-specific" seeds.
- **Tokenizer:** byte-level BPE, 16,384 entries, trained on the corpus only,
  plus the special tokens of the prompt format and a document separator.
- **Pretraining:** next-token prediction, context 1024, documents packed with
  separators, file-level shuffle with a fixed seed, Muon for 2D block
  matrices and AdamW for embeddings, bf16, `torch.compile`. Learning rate
  chosen by at most 3 short runs of 100 M tokens each. Validation loss on
  held-out corpus files. Checkpoint every 30 minutes, keep the last 3 and
  one per 1 B tokens.
- **L1 teaching:** train-pool seeds, L1, train operators only. About 20,000
  pairs, 3 epochs, 42 M tokens, about 8 minutes. Loss on the fix only. Mix
  in 10 to 20% corpus batches to limit forgetting.
- **Gate (SPEC 6.4):** greedy decoding. Tune on validation. Run the held-out
  gate only once validation L1 reaches 10%, and report how many times the
  held-out gate was run. With 150 held-out L1 tasks an observed 10% has a
  Wilson 95% interval of 6.2% to 15.8%: the gate is a point-estimate rule,
  say so.

## 3. Cloud design: decisions and verified facts

Verified from Vast.ai documentation (2026-12-19):

- Docker instances cannot run Docker. VM instances (KVM) can, and exist only
  for consumer GPUs. VMs are beta, fail to launch more often, start slowly,
  and have no Cloud Sync.
- VMs are reached by **SSH only**. SSH keys must be added to the account
  **before** the VM is created.
- The Ubuntu 22.04 VM template lists CUDA and Docker as provided. The NVIDIA
  container runtime is not mentioned.
- Stop ends GPU charges, storage keeps billing; only Destroy ends all
  charges. Disk size is fixed at creation. A stopped instance may not get
  its GPU back.
- An instance can stop itself with the Vast CLI and a per-instance key
  (documented for Docker instances; **not verified for VMs**).
- RunPod GPU pods cannot run Docker.

Not verified, to test in a one-hour trial before any long run: Docker works
in the VM; GPU is visible in the VM; whether training should run in Docker
with `--gpus all` or in a pinned virtualenv; whether self-stop works in a VM.

Market on 2026-12-07 (will have moved): RTX 5070 Ti at $0.165 to $0.212 per
hour for Docker instances; the only VM-capable RTX 5070 Ti offer was $0.262
with 4 CPU cores, too few for the referee. Check RTX 4090 and 5090 VM offers.

Decisions:

- Instance: Vast VM, GPU with at least 16 GB, at least 16 vCPU, 32 GB RAM,
  200 GB disk, verified host, not in a region that blocks GitHub or PyPI.
- Training does not need Docker; only the sandbox does. Sandbox containers
  need no GPU. So GPU-inside-nested-Docker is not required.
- Launch is one pasted block: export a token, clone, `./ops/run.sh <stage>`.
  The script runs a preflight (GPU, Docker, referee validation), then starts
  the stage detached, and ends by stopping the instance if self-stop works.
- Credentials on the instance: one fine-grained GitHub token, read on
  `deeppaz/raman`, write on a separate `deeppaz/raman-runs` repository. The
  host is a stranger's machine: no API keys, no account passwords, token
  revoked after each run.
- Results leave the instance on a fixed interval: logs and metrics as commits
  to `raman-runs`, checkpoints as release assets there (a fp32 checkpoint is
  about 390 MB, about 1.2 GB with optimizer state; the per-file limit is
  2 GB). A `DONE` or `FAILED` marker file ends every run.
- Corpus preparation runs on the instance (16 cores, fast network), from a
  pinned manifest, before the GPU work. At $0.20 per hour the meter is not
  the concern it was; reproducibility is.
- The owner does not watch: a scheduled check from the Claude session polls
  `raman-runs` for the marker and notifies him.

## 4. Threats to SPEC section 9, for the owner and for Session 6

None of these is changed here. They need a decision or a later review.

1. **Arm A is not a fair control.** Arm B adds gradient steps on L1 pairs
   plus the verified set; arm A adds none. A gain could come from extra L1
   training alone. Add a control "A2": Raman-0 fine-tuned on L1 pairs only,
   same number of steps as B. Section 9 compares B with A; if B beats A but
   not A2, claim 2 is not supported in spirit. **Owner decision needed.**
2. **One training run per arm.** Seed-to-seed variance can be several points.
   Because every round restarts from Raman-0, retraining the round-5 dataset
   with 3 seeds per arm is cheap. Bootstrap over seed clusters, not tasks.
3. **Noise.** With 225 held-out L2 to L4 tasks, the unpaired 95% half-width
   on a difference is 5.5 to 8.5 points; with 450 tasks, 3.9 to 6.0. Hence
   the 600-task held-out set.
4. **Arm C must not inherit referee information.** If C matches B's sample
   count per task, it learns which tasks have verified solutions. Match
   counts per level only.
5. **"Levels at 0% wait" can deadlock.** A level at 0% greedy may still
   succeed under sampling. Weight by sampled success from a small probe and
   keep a fixed exploration share per level.
6. **Arm D must not use held-out operators.**
