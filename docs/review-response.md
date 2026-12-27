# Response to the Session 6 review (Session 7a)

Review: branch `session-6-review`, `docs/review-session6.md`. Each finding,
what was done, and how it was checked.

## Blockers

| # | Finding | Fix | Check |
|---|---|---|---|
| B1 | All round models upload as `model.pt`; 19 of 20 lost | `ops/sync.sh` names them `round_N_ARM_model.pt`; `ops/upload.py` refuses duplicate names and fails loudly | Fake-API simulation: 8 round models, 8 assets, repeat sync idempotent, duplicate names rejected |
| B2 | `--resume` starts a new run | `ops/run.sh` reuses the latest run id of the stage when `--resume` is given and `RUN_ID` is unset | Read; loop resume tested below |
| B3 | One output can stop or OOM the referee | Runner sends a `hello` frame before any candidate code; only a missing hello is infrastructure. Output read with `select` and a 256 KB cap; client detached and container killed at the cap. Frames and encoded values validated; comparison errors are `protocol`. `--ulimit cpu=20` gives each container its own deadline. Stale `raman-*` containers removed before judging. `docker kill` bounded | Review's scripts: `os._exit(125/127)` → `wrong:crash`; forged frames → `wrong:protocol`; 400 MB flood → `too_large` in 0.3 s, host RSS 36 MB; SIGALRM-ignoring loop → `timeout`, no container left. All seven added to `referee/cheats.py` |

## Major

| # | Finding | Fix | Check |
|---|---|---|---|
| M1 | Audit false-positive rate not measured | Every verified B attempt is re-run on the audit inputs; failures are dropped from B's data; run stops above 2% (`audit.json`, report) | Smoke run |
| M2 | Eval outputs not saved, attempts not synced | `eval_SPLIT_outputs.jsonl.gz` per arm and round; attempts written as `attempts.jsonl.gz`; both synced | Smoke run: files present |
| M3 | Infrastructure scored as `wrong` (load, hung daemon, broken image) | Wall clock starts at hello; 60 s startup allowance, one retry, then `SandboxUnavailable` | Review's slow test: 22/24 with 1 and with 12 workers (was 22 vs 15) |
| M4 | L2-L4 train tasks are recall of memorised L1 canonicals | Seed halves T/R (`tasks/halves.py`, `tasks/seed_halves.json`); rounds' Raman-0 taught on T only, rounds draw from R. Gate re-checked on that model at round 1 | Halves balanced per level; `docs/preregistration.md` |
| M5 | Sibling functions across the split | Held-out unchanged; sibling-free rates reported every round (`tasks/eval_siblings.json`), interpretation pre-registered | `docs/preregistration.md` |
| M6 | Stale data on restart | `loop_config.json` compared on resume; `model.pt` written atomically; `cumulative()` reads only finished data | Kill-and-resume smoke test |

## Minor

| # | Status |
|---|---|
| m1 train pool never had the 3-rerun check | Not fixed: the reviewer's 669-task sample was clean, and the audit stop rule now catches weak hidden tests in the rounds |
| m2 frozen hash not verified before evaluation | Fixed: the loop verifies the manifest at start |
| m3 ledger lacks checkpoint hash and run id, written after judging | Fixed: `start` entry before the look and `result` after, both with run id and checkpoint sha256, fsynced; ledger synced; smoke tests use a separate ledger (`RAMAN_LEDGER`) |
| m4 B and C get different weights and caps | Kept as designed; the bias works against B, so a B win is conservative. Documented |
| m5 cluster ids not stored | Partly: seed halves store the merged groups' assignment |
| m6 no non-finite check in fine-tuning | Fixed |
| m7 train operators also edit slice bounds | Not fixed; held-out operator `slice_shift` overlaps a little with train edits. Noted for the final report |
| m8 HumanEval near-duplicates among seeds | Not fixed; HumanEval is not an evaluation set here. Noted |
| m9 gate labels `HOO1` | Fixed |
| m10 loop eval bf16 on GPU vs gate fp32 on CPU | Accepted; the rounds' Raman-0 is evaluated inside the loop on the same GPU path as every arm |
| m11 release download checks size only | Not fixed; GitHub serves the assets over TLS and sizes are checked |
| m12 periodic sync can race the final sync | Fixed: `flock` in `sync.sh`, and the stage waits for the periodic sync |
| m13 self-stop unverified on Vast VMs | Open: tested in the next preflight; the launch doc says so |
| m14 runner keeps `os`/`subprocess` | Not fixed: the container is the boundary (no network, no capabilities, read-only) |
| m15 duplicate dict keys accepted | Fixed: decoding rejects them; added to the cheat suite |
