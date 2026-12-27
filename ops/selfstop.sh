#!/usr/bin/env bash
# Stop this instance so the GPU stops billing (disk is kept). Called only after
# every checkpoint is verified on the release. Tries Vast's per-instance key
# first; otherwise powers the VM off. Unverified on Vast VMs until a trial run.
set -u
echo "[$(date -u +%H:%M:%S)] self-stop"
if [[ -n "${CONTAINER_API_KEY:-}" && -n "${CONTAINER_ID:-}" ]]; then
  curl -sf -X PUT -H "Authorization: Bearer $CONTAINER_API_KEY" -H "Content-Type: application/json" \
    -d '{"state":"stopped"}' "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" && exit 0
fi
sync; sudo -n shutdown -h +1 "raman run finished" || shutdown -h +1
