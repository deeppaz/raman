# Cloud design (Session 2)

Date: 2026-12-19. Status: waiting for approval. Implemented in Session 4a.

## Result

- **Two machines, no owner PC.** Design and code run in a Claude cloud
  session (2 CPU cores, no GPU, Docker). GPU runs go on a rented Vast.ai
  **VM** instance, because only VMs can run the Docker sandbox.
- **The session cannot reach the instance.** So the instance is driven by
  one pasted command and pushes its own results to GitHub, where the session
  reads them.
- **One-hour trial first**, before any long run, to verify what the docs do
  not promise.

## 1. Facts this design rests on

Verified in Vast.ai documentation on 2026-12-19:

- Docker-based instances cannot run Docker inside. VM (KVM) instances can,
  and exist only on consumer GPUs (RTX 4090, 5090 class).
- VMs are beta: more failed launches, slow starts, no Cloud Sync.
- VMs are reached by **SSH only**. SSH keys must be on the account **before**
  the VM is created; they cannot be edited on a running VM.
- The Ubuntu 22.04 VM template lists CUDA and Docker as provided. The NVIDIA
  container runtime is not mentioned.
- **Stop** ends GPU charges; storage keeps billing. Only **Destroy** ends all
  charges. A stopped instance may not get its GPU back. Disk size is fixed at
  creation.
- An instance can stop itself with the Vast CLI and a per-instance key
  (documented for Docker instances; not verified for VMs).
- RunPod GPU pods cannot run Docker.

Verified in the Claude session on 2026-12-19: Docker runs once `dockerd` is
started; image pulls need `registry-1.docker.io`, `auth.docker.io` and
`production.cloudflare.docker.com` allowed by the owner; SSH and non-443
ports are blocked.

## 2. Instance requirements

| Item | Requirement | Why |
|---|---|---|
| Type | Vast VM (Ubuntu 22.04 VM template) | Docker for the sandbox |
| GPU | ≥ 16 GB, Blackwell or Ada | Phase 0 numbers are for 16 GB |
| CPU | ≥ 16 vCPU | referee is the bottleneck |
| RAM | ≥ 32 GB | corpus processing |
| Disk | 200 GB, set at creation | corpus, images, checkpoints |
| Host | verified, reliability ≥ 99% | multi-hour runs |
| Region | not one that blocks GitHub or PyPI | everything comes from there |

Market on 2026-12-07 (will have moved): RTX 5070 Ti Docker instances at $0.165
to $0.212 per hour; the only RTX 5070 Ti VM offer was $0.262 with 4 cores,
too few. Look at RTX 4090 and 5090 VM offers at rental time.

## 3. One-hour trial (owner, before Session 4b)

1. Add an SSH public key to the Vast account.
2. Rent a VM offer matching section 2 with a 40 GB disk.
3. SSH in and paste:

```
nvidia-smi && docker run --rm hello-world && \
docker run --rm --network none python:3.12-slim python -c "print('sandbox ok')" && \
python3 -c "import sys; print(sys.version)" && nproc && df -h /
```

4. Send the output to the session, then **Destroy** the instance.

Pass = GPU visible, Docker runs, a network-less container runs. If Docker
fails in the VM, try the next provider (TensorDock, Hyperstack) the same way.

## 4. Repositories and credentials

- `deeppaz/raman` (private): code. The instance only reads it.
- `deeppaz/raman-runs` (private, new): results. The instance writes logs,
  metrics and markers as commits, and checkpoints as release assets.
- **One fine-grained GitHub token per run**: contents read on `raman`,
  contents write on `raman-runs`, 7-day expiry. Pasted at launch, kept only
  in the shell environment, never written to disk or logs. Revoked after the
  run.
- **Nothing else goes on the instance**: no Claude or Anthropic key, no Vast
  account key, no passwords. The host is a stranger's machine.

## 5. Launch

The owner pastes one block over SSH:

```
export GH_TOKEN=<token>
git -c credential.helper='!f(){ echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' \
    clone --depth 1 https://github.com/deeppaz/raman && cd raman && ./ops/run.sh <stage>
```

`ops/run.sh` does, in order:

1. **Preflight:** GPU visible, Docker runs a network-less container, free
   disk ≥ 150 GB, `nproc` ≥ 16. Build the sandbox image from its pinned
   digest (pinned on first pull, recorded in `raman-runs`; Docker Hub is not
   reachable from the Claude session). Run referee validation (referee design section 7). Any failure
   writes `FAILED` with the reason and stops.
2. **Write `RUN.json`** next to the logs: stage, config, git commit, seeds,
   start time, host GPU/CPU/RAM.
3. **Start the stage detached** in `tmux` and print the commands to check
   progress. The owner can close SSH.
4. **Sync loop** (separate `tmux` window): every 30 min, commit logs and
   metrics to `raman-runs/<run-id>/`; after every checkpoint, upload it as a
   release asset.
5. **End:** final sync, then `DONE` or `FAILED` marker, then self-stop if it
   works on VMs (trial), otherwise the owner destroys the instance.

Stages: `corpus` (download, filter, dedup, leakage removal, tokenize),
`pretrain`, `teach-l1`, `gate`, `rounds`. `corpus` and `pretrain` can run in
one rental.

## 6. Checkpoints and resume

| Item | Value |
|---|---|
| Interval | every 30 min of training |
| Content | weights, optimizer state, scheduler, data-loader position, RNG states |
| Size | ~390 MB weights, ~1.2 GB with optimizer state (fp32) |
| Kept on the instance | last 3 + one per 1 B tokens |
| Uploaded | every checkpoint, as a `raman-runs` release asset (2 GB limit per file) |

Resume: `./ops/run.sh <stage> --resume` downloads the latest checkpoint from
`raman-runs` if the local one is missing, restores everything above, and
continues. **Determinism rule:** resuming must give the same losses as not
stopping, to within bf16 noise; tested in the local dry run.

Rounds (Session 7b): each round writes a completed-step marker after
generation, verification, dataset build, fine-tune and evaluation. Resume
starts at the first incomplete step of the current round. A partial verified
set is discarded, never reused.

## 7. Watching without the owner

- The Claude session reads `raman-runs` through GitHub, not the instance.
- A scheduled check from the session polls for `DONE` / `FAILED` every few
  hours and notifies the owner when it appears, with the headline numbers.
- Overruns: if a stage exceeds its estimate by 50%, the run writes a
  `SLOW` note with the measured rate; the session reports it.

## 8. Cost

| Stage | GPU hours | At $0.20 to $0.26 |
|---|---|---|
| Trial | 1 | < $0.30 |
| Corpus (mostly CPU) | 2 to 6 | $0.40 to $1.60 |
| Pretraining, 6 B tokens | ~22.5 | $4.50 to $5.90 |
| L1 teaching + gate | ~1 | < $0.30 |
| 5 rounds, arms A to D | 20 to 40 | $4 to $10.40 |

Plus storage and bandwidth. Prices are from 2026-12-07; a VM with 16+ cores
may cost more.

## 9. What runs where

| Session | Where | Owner does |
|---|---|---|
| 2 design, 6 review, 8 analysis | Claude session | read, approve |
| 3 referee | Claude session (needs Docker Hub allowed) | approve |
| 4a code + dry run | Claude session | approve |
| trial | instance | rent, paste, destroy |
| 4b corpus, pretrain, teach, gate | instance | rent, paste, destroy when `DONE` |
| 5 loop code + smoke test | Claude session (tiny model on CPU) | approve |
| 7a fixes + preflight measurement | Claude session, then instance | rent, paste |
| 7b rounds | instance | destroy when `DONE` |
