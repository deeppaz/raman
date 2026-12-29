#!/usr/bin/env bash
# Run one Raman stage on a rented VM. The owner pastes (docs/phase2-launch.md):
#
#   export GH_TOKEN=<run token>
#   git -c credential.helper='!f(){ echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' \
#       clone --depth 1 -b session-4a https://github.com/deeppaz/raman && cd raman && ./ops/run.sh base
#
# Stages: trial | corpus | pretrain | teach-l1 | gate | base (= corpus, pretrain, teach-l1, gate)
#         rounds-preflight | rounds (Phase 3) | p5-smoke | p5 (Phase 5, docs/phase5-design.md)
# Add --resume to continue a stage from its last checkpoint.
#
# The token lives only in this shell's environment (git reads it through the
# helper above); it is never written to disk, logs or the results repo.
set -euo pipefail

STAGE="${1:?stage}"; shift || true
RESUME=""; [[ "${1:-}" == "--resume" ]] && RESUME="--resume"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export RAMAN_DATA="${RAMAN_DATA:-$HOME/raman-data}"
if [[ -z "${RUN_ID:-}" && -n "$RESUME" ]]; then  # --resume continues the latest run of this stage
  RUN_ID=$(ls -1t "$RAMAN_DATA/runs" 2>/dev/null | grep -E -- "-$STAGE\$" | head -1)
  [[ -n "$RUN_ID" ]] || { echo "no earlier run of stage $STAGE to resume"; exit 2; }
fi
RUN_ID="${RUN_ID:-$(date -u +%Y%m%d-%H%M)-$STAGE}"
RUNS="$RAMAN_DATA/runs/$RUN_ID"
RESULTS="$HOME/raman-runs"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=credential.helper \
       GIT_CONFIG_VALUE_0='!f(){ echo username=x-access-token; echo "password=$GH_TOKEN"; }; f'
mkdir -p "$RUNS"
LOG="$RUNS/run.log"

say()  { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
fail() { say "FAILED: $*"; echo "$*" > "$RUNS/FAILED"; "$HERE/ops/sync.sh" "$RUNS" "$RESULTS" final || true; exit 1; }

# ---------------------------------------------------------------- internal: the detached stage
if [[ "$STAGE" == _run ]]; then
  STAGE="$RUN_STAGE"; cd "$HERE"; export PYTHONWARNINGS=ignore
  rm -f "$RUNS/FAILED" "$RUNS/DONE" "$RESULTS/$RUN_ID/FAILED" "$RESULTS/$RUN_ID/DONE"  # a resumed run starts unmarked
  ( while sleep 1800; do "$HERE/ops/sync.sh" "$RUNS" "$RESULTS" >>"$LOG" 2>&1 || true; done ) &
  SYNC=$!
  PT="$RAMAN_DATA/runs/pretrain"; mkdir -p "$PT"; ln -sfn "$PT" "$RUNS/pretrain"
  run_corpus()   { python3 -m base.corpus all >>"$LOG" 2>&1 && python3 -m base.data tokenizer >>"$LOG" 2>&1 \
                   && python3 -m base.data shards >>"$LOG" 2>&1 \
                   && cp "$RAMAN_DATA/corpus/report.json" "$RAMAN_DATA/tokens/stats.json" "$RUNS/"; }
  run_pretrain() { python3 -m base.pretrain --run "$PT" --tokens "${PRETRAIN_TOKENS:-6e9}" $RESUME >>"$LOG" 2>&1; }
  run_teach()    { python3 -m base.teach --run "$PT" --init "$PT/raman0_pretrained.pt" >>"$LOG" 2>&1; }
  run_gate()     { python3 -m base.gate --ckpt "$PT/raman0_l1.pt" --split validation >>"$LOG" 2>&1; }
  R0="$RAMAN_DATA/raman0"
  fetch_raman0() { mkdir -p "$R0"; [[ -f "$R0/raman0_pretrained.pt" && -f "$R0/tokenizer.json" && -f "$R0/train.bin" ]] && return 0
                   python3 "$HERE/ops/fetch_release.py" "${RAMAN0_RELEASE:-raman0-v1}" "$R0" raman0_pretrained.pt tokenizer.json train.bin >>"$LOG" 2>&1; }
  # M4: the rounds' Raman-0 is taught L1 pairs from seed half T only; the rounds use half R
  teach_T()      { [[ -f "$RUNS/teach_T/raman0_T.pt" ]] && return 0
                   python3 -m base.teach --run "$RUNS/teach_T" --init "$R0/raman0_pretrained.pt" --tokens-dir "$R0" \
                   --seed-half T --out raman0_T.pt >>"$LOG" 2>&1; }
  run_loop()     { fetch_raman0 && teach_T && python3 -m rounds.loop --run "$RUNS/rounds" --raman0 "$RUNS/teach_T/raman0_T.pt" --tokens-dir "$R0" \
                   --judge-workers "$(nproc)" $LOOP_ARGS >>"$LOG" 2>&1; }
  # Phase 5: pretrained Qwen2.5-Coder (base/hf.py), own venv; models download on the VM
  HFM="$RAMAN_DATA/hf"; P5="$RUNS/p5"
  fetch_hf()     { mkdir -p "$HFM" "$P5"; python3 - "$HFM" "$P5/models.json" "$@" >>"$LOG" 2>&1 <<'PY'
import json, os, sys
from huggingface_hub import HfApi, snapshot_download
root, rec, names = sys.argv[1], sys.argv[2], sys.argv[3:]
info = json.load(open(rec)) if os.path.exists(rec) else {}
for m in names:  # pinned to the revision seen first, so a resume never mixes versions
    rev = info.get(m) or HfApi().model_info(m).sha
    snapshot_download(m, revision=rev, local_dir=os.path.join(root, m.split("/")[1]),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    info[m] = rev
    print(f"model {m} @ {rev}")
json.dump(info, open(rec, "w"), indent=1)
PY
}
  p5_teach()     { [[ -f "$P5/p0/config.json" ]] || python3 -m rounds.p5 teach --base "$HFM/Qwen2.5-Coder-1.5B-Instruct" --out "$P5/p0" ${P5_TEACH:-} >>"$LOG" 2>&1; }
  p5_eval()      { [[ -f "$P5/$2/eval_${3##*,}.json" ]] || python3 -m rounds.p5 eval --model "$1" --name "$2" --splits "$3" --out "$P5/$2" --run-id "$RUN_ID" --judge-workers "$(nproc)" >>"$LOG" 2>&1; }
  p5_loop()      { python3 -m rounds.loop --backend hf --run "$RUNS/rounds" --raman0 "$P5/p0" --judge-workers "$(nproc)" $LOOP_ARGS >>"$LOG" 2>&1; }
  ALL="validation,heldout,heldout_ops,hard_debugbench,hard_humanevalfix"
  case "$STAGE" in
    p5-smoke) export RAMAN_LEDGER="$RUNS/smoke_ledger.jsonl"  # a smoke test never counts as a held-out look
              fetch_hf Qwen/Qwen2.5-Coder-1.5B-Instruct && P5_TEACH="--epochs 0.1" p5_teach \
              && LOOP_ARGS="--rounds 1 --tasks 40 --k 4 --max-steps 10 --eval-limit 30 --heldout --hard --no-gate" p5_loop ;;
    p5)       fetch_hf Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct && p5_teach \
              && p5_eval "$HFM/Qwen2.5-Coder-1.5B-Instruct" base-1.5b "$ALL" \
              && p5_eval "$HFM/Qwen2.5-Coder-7B-Instruct" ref-7b "$ALL" \
              && LOOP_ARGS="--rounds ${P5_ROUNDS:-3} --max-new 768 --heldout --hard ${LOOP_EXTRA:-}" p5_loop \
              && python3 -m rounds.analyze "$RUNS/rounds" --reference base-1.5b="$P5/base-1.5b" \
                 --reference ref-7b="$P5/ref-7b" --out "$RUNS/rounds/analysis.json" >>"$LOG" 2>&1 ;;
    p6)       # Phase 6: Phase 5 with LoRA (docs/preregistration-phase6.md); references reused from Phase 5
              REF=$(ls -d "$RAMAN_DATA"/runs/*-p5/p5 "$RESULTS"/*-p5/p5 2>/dev/null | head -1)  # this VM, else raman-runs
              [[ -f "$REF/ref-7b/eval_hard_debugbench.json" && -f "$REF/base-1.5b/eval_hard_debugbench.json" ]] \
                || { echo "Phase 5 reference evaluations not found" >>"$LOG"; false; } \
              && fetch_hf Qwen/Qwen2.5-Coder-1.5B-Instruct && P5_TEACH="--lora 16 --lr 2e-4" p5_teach \
              && LOOP_ARGS="--rounds ${P6_ROUNDS:-2} --max-new 768 --heldout --hard --lora 16 --lr 2e-4 ${LOOP_EXTRA:-}" p5_loop \
              && python3 -m rounds.analyze "$RUNS/rounds" --reference base-1.5b="$REF/base-1.5b" \
                 --reference ref-7b="$REF/ref-7b" --phase6 --out "$RUNS/rounds/analysis.json" >>"$LOG" 2>&1 ;;
    rounds-preflight) LOOP_ARGS="--rounds 1 --tasks 200 --k 16 --max-steps 50 ${LOOP_EXTRA:-}" run_loop ;;
    rounds)   LOOP_ARGS="--rounds ${ROUNDS:-5} --heldout ${LOOP_EXTRA:-}" run_loop ;;
    corpus)   run_corpus ;;
    pretrain) run_pretrain ;;
    teach-l1) run_teach ;;
    gate)     run_gate ;;
    base)     { [[ -f "$RAMAN_DATA/tokens/train.bin" ]] || run_corpus; } && run_pretrain && run_teach && run_gate ;;
  esac && status=DONE || status=FAILED
  kill $SYNC 2>/dev/null || true; wait $SYNC 2>/dev/null || true
  date -u +%FT%TZ > "$RUNS/$status"
  if "$HERE/ops/sync.sh" "$RUNS" "$RESULTS" final >>"$LOG" 2>&1; then uploaded=1; else uploaded=0; echo "checkpoint upload failed; instance kept running so nothing is lost" > "$RUNS/UPLOAD_FAILED"; "$HERE/ops/sync.sh" "$RUNS" "$RESULTS" >>"$LOG" 2>&1 || true; fi
  say "$status (uploaded=$uploaded)"
  # stop only when every checkpoint is safely on the release, or nothing was trained
  if [[ "${SELF_STOP:-1}" == 1 && $uploaded == 1 ]]; then "$HERE/ops/selfstop.sh" >>"$LOG" 2>&1 || true; fi
  exit 0
fi

# ---------------------------------------------------------------- preflight
case "$STAGE" in trial|corpus|pretrain|teach-l1|gate|base|rounds-preflight|rounds|p5-smoke|p5|p6) ;; *) echo "unknown stage $STAGE"; exit 2;; esac
[[ -n "${GH_TOKEN:-}" ]] || { echo "GH_TOKEN is not set"; exit 2; }
say "stage=$STAGE run=$RUN_ID"
command -v tmux >/dev/null || sudo apt-get install -y -q tmux >>"$LOG" 2>&1 || fail "tmux missing"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >>"$LOG" 2>&1 || fail "no GPU"
docker info >/dev/null 2>&1 || fail "Docker not running"
NPROC=$(nproc); FREE_GB=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
say "cpus=$NPROC free_disk=${FREE_GB}G"
if [[ "$STAGE" != trial ]]; then
  (( NPROC >= 12 )) || fail "need >= 12 vCPU, have $NPROC"
  MIN_GB=100; [[ "$STAGE" == rounds* ]] && MIN_GB=30   # rounds need Raman-0, tokens and 20 round models
  [[ "$STAGE" == p5* || "$STAGE" == p6 ]] && MIN_GB=40   # 1.5B and 7B models, Raman-P0, two rounds of arm models, vLLM venv
  (( FREE_GB >= MIN_GB )) || fail "need >= $MIN_GB GB free disk, have ${FREE_GB}G"
fi

# results repo (private, written only through the run token)
[[ -d "$RESULTS/.git" ]] || git clone -q --depth 1 https://github.com/deeppaz/raman-runs "$RESULTS" \
  || fail "cannot clone deeppaz/raman-runs (does it exist, does the token allow it?)"
# a resumed rounds run whose state lives only in raman-runs (another machine): rebuild it here
if [[ -n "$RESUME" && "$STAGE" == rounds* && ! -f "$RUNS/rounds/loop_config.json" && -d "$RESULTS/$RUN_ID/rounds" ]]; then
  say "restoring $RUN_ID from raman-runs"
  python3 "$HERE/ops/restore_run.py" "$RESULTS/$RUN_ID" "$RUNS" "$RUN_ID" >>"$LOG" 2>&1 || fail "restore $RUN_ID"
  tail -3 "$LOG"
fi

# python 3.13 in its own venv (the VM's system Python is too old for the pins)
VENV="$HOME/raman-venv"; REQ="$HERE/requirements.txt"
[[ "$STAGE" == p5* || "$STAGE" == p6 ]] && { VENV="$HOME/raman-venv-p5"; REQ="$HERE/requirements-p5.txt"; }  # vLLM pins its own torch
if [[ ! -x "$VENV/bin/python3" ]]; then
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >>"$LOG" 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || fail "uv install"
  uv venv -q --python 3.13 "$VENV" >>"$LOG" 2>&1 || fail "python 3.13 venv"
fi
export PATH="$VENV/bin:$HOME/.local/bin:$PATH"
uv pip install -q --python "$VENV/bin/python3" -r "$REQ" >>"$LOG" 2>&1 || fail "pip install"
python3 -c "import torch; assert torch.cuda.is_available()" || fail "torch sees no GPU"

# sandbox image: base pinned by digest, trust on first use, recorded in raman-runs
PIN="$RESULTS/sandbox_base_digest.txt"
if [[ -f "$PIN" ]]; then BASE="python@$(cat "$PIN")"; docker pull -q "$BASE" >>"$LOG" 2>&1 || fail "pull $BASE"
else docker pull -q python:3.13-slim >>"$LOG" 2>&1 || fail "pull python:3.13-slim"
     docker image inspect python:3.13-slim -f '{{index .RepoDigests 0}}' | cut -d@ -f2 > "$PIN"
     BASE="python@$(cat "$PIN")"; fi
sed "s|^FROM python:3.13-slim\$|FROM $BASE|" "$HERE/sandbox/Dockerfile" > "$RUNS/Dockerfile"
docker build -q -t raman-sandbox:local -f "$RUNS/Dockerfile" "$HERE/sandbox" >>"$LOG" 2>&1 || fail "sandbox build"
docker run --rm --network none raman-sandbox:local python -c "print('sandbox ok')" >>"$LOG" 2>&1 || fail "sandbox run"

# host facts and run record
python3 - "$RUNS/RUN.json" "$STAGE" "$RUN_ID" "$BASE" "$RESUME" <<'PY'
import json, os, subprocess, sys, time
out, stage, run_id, base, resume = sys.argv[1:6]
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
json.dump({"stage": stage, "run_id": run_id, "resume": bool(resume), "start": time.strftime("%FT%TZ", time.gmtime()),
           "commit": sh("git rev-parse HEAD"), "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
           "cpus": os.cpu_count(), "ram": sh("free -g | awk '/Mem/{print $2\"G\"}'"), "disk_free": sh("df -h ~ | tail -1"),
           "python": sys.version.split()[0], "torch": sh("python3 -c 'import torch;print(torch.__version__, torch.version.cuda)'"),
           "sandbox_base": base}, open(out, "w"), indent=1)
PY

if [[ "$STAGE" == trial ]]; then
  say "trial: checkpoint upload to raman-runs releases"
  python3 "$HERE/ops/upload.py" "$RUN_ID" "$RUNS/RUN.json" >>"$LOG" 2>&1 || fail "cannot upload release assets to raman-runs"
  say "trial: referee check on 40 frozen tasks"
  python3 - >>"$LOG" 2>&1 <<'PY' || fail "referee trial"
import glob, json, time
from referee.verdict import judge_many
ts = [json.load(open(p)) for p in sorted(glob.glob("tasks/frozen/validation/*.json"))[:40]]
t = time.time(); v = judge_many([(x, x["canonical"]) for x in ts])
assert all(r["verdict"] == "pass" for r in v), v
print(f"referee ok: 40 canonical fixes pass, {time.time()-t:.1f}s")
PY
  python3 -c "import torch;x=torch.randn(4096,4096,device='cuda',dtype=torch.bfloat16);import time;torch.cuda.synchronize();t=time.time();[x@x for _ in range(50)];torch.cuda.synchronize();print(f'matmul {50*2*4096**3/(time.time()-t)/1e12:.0f} TFLOPS')" >>"$LOG" 2>&1
  date -u +%FT%TZ > "$RUNS/DONE"; "$HERE/ops/sync.sh" "$RUNS" "$RESULTS" final || true
  tail -5 "$LOG"; say "trial done; results pushed to raman-runs/$RUN_ID. Destroy the instance now."
  exit 0
fi

say "checking checkpoint upload to raman-runs releases"
python3 "$HERE/ops/upload.py" "$RUN_ID" "$RUNS/RUN.json" >>"$LOG" 2>&1 || fail "cannot upload release assets to raman-runs (see the upload: line above in run.log)"

say "referee validation (hashes, 3 reruns, cheat suite)"
python3 -m referee.run_validation > "$RUNS/referee_validation.json" 2>>"$LOG" || fail "referee validation"

[[ "$STAGE" == p5-smoke ]] && SELF_STOP=${SELF_STOP:-0}  # the full p5 run follows on the same machine
tmux new-session -d -s raman "PATH=$PATH ROUNDS=${ROUNDS:-5} P5_ROUNDS=${P5_ROUNDS:-3} LOOP_EXTRA='${LOOP_EXTRA:-}' SELF_STOP=${SELF_STOP:-1} PRETRAIN_TOKENS=${PRETRAIN_TOKENS:-6e9} RUN_STAGE=$STAGE RUN_ID=$RUN_ID RESUME=$RESUME $HERE/ops/run.sh _run"
say "started in tmux session 'raman'. You can close SSH now."
echo "  watch:  tail -f $LOG        attach: tmux attach -t raman"
