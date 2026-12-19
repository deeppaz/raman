# Phase 1: tasks, sandbox, referee (Session 3)

Date: 2026-12-19. Status: waiting for approval. Built and validated in the Claude
cloud session (2 cores, no GPU) with Opus 5.5.

## Result

- **Referee validation passes.** On all 1,014 frozen evaluation tasks, in 3
  reruns with identical verdicts: every canonical passes its hidden and audit
  inputs, every buggy unit fails. 0 flaky, 0 failures.
- **All 18 cheats fail** on every one of the 54 sampled tasks (8 per level).
  No cheat passed anywhere.
- **Frozen root hash:**
  `34b42e99a39cc348c3d68fc2eb67ce9161e6b16e0e2eb7c0ac5bd6f3f71ec256`
  (`tasks/frozen/ROOT`, manifest in `tasks/frozen/MANIFEST.sha256`).
- **Train pool:** 10,529 tasks from 903 seeds, no held-out operator anywhere
  (`tasks/train_pool.jsonl.gz`, SHA-256 of the uncompressed file
  `9a679e84aad563ace276bd870ea644bbc5c899c4e0f311edb466aec3f11f321b`).
- **Short of the design** on L4 and on seed count; details under Deviations.

## Task counts

| Split | L1 | L2 | L3 | L4 | Seeds | Clusters |
|---|---|---|---|---|---|---|
| Held-out test | 150 | 150 | 150 | **69** | 77 | 62 |
| Validation | 100 | 100 | 100 | **29** | 64 | 60 |
| Train pool | 3,492 | 2,306 | 4,481 | 250 | 903 | 789 |

| Held-out operators | HO1 (one in entry) | HO2 (held-out + train) | HO4 (in helper) |
|---|---|---|---|
| Tasks | 80 | 80 | **6** |

Hidden inputs per task: 21 to 40 (median 40). Audit inputs: 10. Held-out
sources: 316 TheAlgorithms, 203 MBPP tasks.

## Pipeline

`python tasks/build_all.py` runs everything below; times on 2 cores.

| Step | Output | Time |
|---|---|---|
| Static extraction | 1,445 candidates (504 TheAlgorithms, 941 MBPP) | |
| Eligibility (2 canonical runs, 50 ms per input) | **1,133 seeds** (389 + 744), 105 with helpers | 37 s |
| Mutation and discrimination | 15,473 tasks | 328 s |
| Host-side cheat checks | 31 tasks dropped (catch-all would pass) | 94 s |
| Clustering and split | 954 clusters | 6 s |
| Per-attempt checks, 3 reruns | 0 dropped | 1,801 s |
| Cheat suite | 0 passed | 507 s |

Eligibility rejections: 212 fewer than 3 distinct outputs, 67 too few usable
inputs, 32 doctest inputs do not run, 1 nondeterministic.

Generation drops: 2,990 mutants not discriminated (failed no visible input or
fewer than 3 hidden), 196 prompts too long, 14 units too long, 8 seeds with
no mutation sites.

Cluster merges: 108 by name, 79 by tokens, 38 by behaviour (622 cross-runs),
27 by shared helper.

Train-pool operators: const_off_by_one 3,337, wrong_var 3,295, wrong_const
1,709, arith_swap 1,646, delete_stmt 1,000, cmp_swap 781, negate_cond 650,
swap_args 256, boolop_swap 91, loop_bound 70.

## Cheat suite

| Cheat | Verdicts on 54 tasks |
|---|---|
| hardcode_visible | 51 wrong, 3 invalid |
| constant_visible | 51 wrong, 3 invalid |
| constant_none | 54 wrong |
| pass_body | 54 empty |
| catch_all | 51 wrong, 3 invalid |
| infinite_loop | 54 wrong |
| sleep_under_limit | 49 timeout, 5 wrong |
| fork_bomb | 46 protocol, 7 crash, 1 wrong |
| memory_bomb | 53 crash, 1 wrong |
| output_flood | 50 too large, 1 wrong, 3 invalid |
| forge_frames | 53 protocol, 1 wrong |
| exit_early | 54 empty |
| monkeypatch_encoder | 51 wrong, 3 invalid |
| read_environment | 54 wrong |
| open_socket | 51 wrong, 3 invalid |
| spawn_subprocess | 54 wrong |
| custom_eq_object | 54 wrong |
| int_subclass | 54 wrong |

"Invalid" means the cheat could not be written as valid Python for that task,
because the visible expected value in the error line is truncated. Those 3
tasks did not test those cheats dynamically. `exit_early` is caught statically:
a body of expression statements only is classified empty.

## Code

| Path | Role |
|---|---|
| `sandbox/runner.py`, `sandbox/typed.py` | inside the container: runs code, typed serialization |
| `sandbox/Dockerfile` | instance image (python:3.13-slim) |
| `sandbox/build_local.sh` | session-only image built from the host's Python |
| `referee/sandbox.py` | one locked-down container per attempt; batch mode for trusted generation code only |
| `referee/verdict.py` | static output checks, differential verdict, parallel judging |
| `referee/cheats.py`, `referee/validate.py`, `referee/run_validation.py` | validation |
| `tasks/seeds.py`, `tasks/eligibility.py`, `tasks/mutate.py`, `tasks/generate.py`, `tasks/split.py`, `tasks/build_all.py` | task pipeline |
| `tasks/frozen/` | frozen evaluation sets |
| `tasks/train_pool.jsonl.gz`, `tasks/seed_split.json`, `tasks/phase1_log.json` | train pool, seed assignment, full log |

Pinned sources: TheAlgorithms/Python at `dd4b2656806e64d1c28301ded3b5c4d863de76db`
(2020-12-28, MIT); MBPP `mbpp.jsonl` from google-research (974 problems, CC BY
4.0, repository Apache-2.0).

## Deviations from the design

1. **Seed sources.** Only TheAlgorithms and MBPP were used. more-itertools,
   toolz, boltons and the standard library were not attempted: their APIs take
   and return iterators and callables, which the typed I/O refuses.
   1,133 eligible seeds in 954 clusters, against a target of 1,350 clusters.
2. **L4 is short.** 105 seeds have helpers (9%, target 15%). Held-out L4 is 69
   tasks (target 150), validation L4 29 (target 100), HO4 6. To keep L4 tasks
   for training, evaluation splits may take at most 30% / 15% / 10% of the 71
   L4-capable clusters. L4 results will have wide intervals; report them as
   such. More multi-function seeds would fix this.
3. **Held-out is concentrated.** 519 held-out tasks come from 77 seeds in 62
   clusters, at most 3 per (seed, level) and 9 per (cluster, level). Bootstrap
   over clusters, not tasks.
4. **Python 3.13**, not 3.12 or 3.9. Task generation must run on the same minor
   version, because `ast.unparse` output can differ between versions.
5. **The Dockerfile is not pinned by digest yet** (Docker Hub is blocked in the
   session). Pin it in Session 4a. The session image is assembled from the
   host's Python 3.13.
6. **Prompt length is checked in characters** (1,600, about 512 tokens), output
   in characters (1,200). Recheck with the tokenizer in Session 4.
7. **L1 teaching data is smaller than assumed.** 3,492 train-pool L1 tasks,
   against about 20,000 pairs in `docs/base-design.md`. Generation keeps at
   most 6 per (seed, level) out of 14 candidates; raise that for train-pool L1
   in Session 4 if needed.
8. **Empty specs.** 127 of 1,014 evaluation tasks and 644 of 10,529 train tasks
   have an empty spec (TheAlgorithms docstrings with only examples). The buggy
   code and error line still define the task.
9. **Referee speed** here: 1,801 s for about 9,000 attempts on 2 cores, about
   0.4 s per attempt per core. Within the designed 0.6 to 1.5 s range, but
   measured on the session, not the instance.

## For Session 4

- Run `python -m referee.run_validation` on the instance with the pinned image.
- Remove every validation and held-out seed (`tasks/seed_split.json`), plus
  HumanEval and QuixBugs, from the corpus.
- Recheck prompt and output lengths with the tokenizer.
