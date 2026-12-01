#!/bin/sh
# Full Phase 0 sweep; prints one JSON line per measurement (or FAILED).
r="$(dirname "$0")/run.sh"
go() { out=$(sh "$r" "$@" 2>/dev/null | grep '^RESULT') && echo "${out#RESULT }" || echo "FAILED $*"; }
for s in 50M 100M 150M; do
  go check --size $s
  for b in 8 16 32 64; do go train --size $s --bs $b; done
  go train --size $s --bs 16 --opt adamw
  for b in 64 128 256 512; do go gen --size $s --bs $b; done
done
