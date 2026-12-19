#!/usr/bin/env bash
# Copy small run files to raman-runs/<run-id>/ and push; upload new checkpoints as
# release assets. Usage: sync.sh RUN_DIR RESULTS_CLONE [final]
set -uo pipefail
RUNS="$1"; RESULTS="$2"; FINAL="${3:-}"
ID="$(basename "$RUNS")"; DEST="$RESULTS/$ID"
mkdir -p "$DEST"
shopt -s nullglob
for f in "$RUNS"/*.json "$RUNS"/*.jsonl "$RUNS"/DONE "$RUNS"/FAILED "$RUNS"/pretrain/*.json "$RUNS"/pretrain/*.jsonl; do
  [[ -f "$f" && $(stat -c %s "$f") -lt 50000000 ]] && cp "$f" "$DEST/"
done
tail -c 200000 "$RUNS/run.log" > "$DEST/run.log.tail" 2>/dev/null || true
cp "$RESULTS/sandbox_base_digest.txt" "$DEST/" 2>/dev/null || true
git -C "$RESULTS" add -A >/dev/null
git -C "$RESULTS" -c user.name=raman-run -c user.email=run@raman.invalid commit -q -m "$ID sync $(date -u +%FT%TZ)" >/dev/null 2>&1 || true
for k in 1 2 3; do git -C "$RESULTS" pull -q --rebase >/dev/null 2>&1; git -C "$RESULTS" push -q >/dev/null 2>&1 && break; sleep 10; done

# checkpoints -> one release per run; skip files already uploaded
API=https://api.github.com/repos/deeppaz/raman-runs
H=(-H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json")
CK=( "$RUNS"/pretrain/ckpt/milestone_*.pt "$RUNS"/pretrain/*.pt )
if [[ -n "$FINAL" ]]; then LAST=$(ls -t "$RUNS"/pretrain/ckpt/step_*.pt 2>/dev/null | head -1); [[ -n "$LAST" ]] && CK+=( "$LAST" ); fi
(( ${#CK[@]} )) || exit 0
REL=$(curl -sf "${H[@]}" "$API/releases/tags/$ID" | python3 -c "import json,sys;print(json.load(sys.stdin)['id'])" 2>/dev/null) || \
REL=$(curl -sf "${H[@]}" -X POST "$API/releases" -d "{\"tag_name\":\"$ID\",\"name\":\"$ID\",\"target_commitish\":\"main\"}" \
      | python3 -c "import json,sys;print(json.load(sys.stdin)['id'])" 2>/dev/null) || { echo "release upload skipped"; exit 0; }
HAVE=$(curl -sf "${H[@]}" "$API/releases/$REL/assets?per_page=100" | python3 -c "import json,sys;print(' '.join(a['name'] for a in json.load(sys.stdin)))" 2>/dev/null)
for f in "${CK[@]}"; do
  n="$(basename "$f")"; [[ " $HAVE " == *" $n "* ]] && continue
  curl -sf "${H[@]}" -H "Content-Type: application/octet-stream" --data-binary @"$f" \
    "https://uploads.github.com/repos/deeppaz/raman-runs/releases/$REL/assets?name=$n" >/dev/null && echo "uploaded $n"
done
