#!/usr/bin/env bash
# Copy small run files to raman-runs/<run-id>/ and push; upload new checkpoints as
# release assets. Usage: sync.sh RUN_DIR RESULTS_CLONE [final]
set -uo pipefail
RUNS="$1"; RESULTS="$2"; FINAL="${3:-}"
exec 9>"$RUNS/.sync.lock"; flock 9  # one sync at a time (the periodic one can overlap the final one)
ID="$(basename "$RUNS")"; DEST="$RESULTS/$ID"
mkdir -p "$DEST"
shopt -s nullglob
for f in "$RUNS"/*.json "$RUNS"/*.jsonl "$RUNS"/DONE "$RUNS"/FAILED "$RUNS"/pretrain/*.json "$RUNS"/pretrain/*.jsonl; do
  [[ -f "$f" && $(stat -c %s "$f") -lt 50000000 ]] && cp "$f" "$DEST/"
done
if [[ -d "$RUNS/rounds" || -d "$RUNS/teach_T" || -d "$RUNS/p5" ]]; then  # reports, logs, per-task evals (no model files)
  (cd "$RUNS" && find rounds teach_T p5 \( -name '*.json' -o -name '*.jsonl' -o -name '*.jsonl.gz' \) \
     -not -path '*/model/*' -not -path '*/p0/*' -not -name 'train_data.jsonl' -size -50M 2>/dev/null | tar cf - -T - 2>/dev/null) | (cd "$DEST" && tar xf -)
fi
tail -c 200000 "$RUNS/run.log" > "$DEST/run.log.tail" 2>/dev/null || true
cp "$RESULTS/sandbox_base_digest.txt" "$DEST/" 2>/dev/null || true
cp "$(dirname "$0")/../runs/heldout_ledger.jsonl" "$DEST/" 2>/dev/null || true  # every held-out look
# a sync killed mid-commit (machine stopped) leaves index.lock behind; flock above means no other sync runs
[[ -f "$RESULTS/.git/index.lock" ]] && ! pgrep -x git >/dev/null && rm -f "$RESULTS/.git/index.lock"
git -C "$RESULTS" add -A >/dev/null
git -C "$RESULTS" -c user.name=raman-run -c user.email=run@raman.invalid commit -q -m "$ID sync $(date -u +%FT%TZ)" >/dev/null 2>&1 || true
for k in 1 2 3; do git -C "$RESULTS" pull -q --rebase >/dev/null 2>&1; git -C "$RESULTS" push -q >/dev/null 2>&1 && break; sleep 10; done

# checkpoints and the tokenizer -> release assets (ops/upload.py verifies each one)
CK=()
for m in "$RUNS"/rounds/round_*/*/model.pt; do  # unique names: all round models are model.pt
  r=$(basename "$(dirname "$(dirname "$m")")"); a=$(basename "$(dirname "$m")"); CK+=( "$m::${r}_${a}_model.pt" )
done
CK+=( "$RUNS"/teach_T/raman0_T.pt "$RUNS"/pretrain/ckpt/milestone_*.pt "$RUNS"/pretrain/*.pt "${RAMAN_DATA:-$HOME/raman-data}"/tokens/tokenizer.json )
if [[ -n "$FINAL" ]]; then LAST=$(ls -t "$RUNS"/pretrain/ckpt/step_*.pt 2>/dev/null | head -1); [[ -n "$LAST" ]] && CK+=( "$LAST" ); fi
(( ${#CK[@]} )) || exit 0
python3 "$(dirname "$0")/upload.py" "$ID" "${CK[@]}"
