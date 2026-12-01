#!/bin/sh
# One container per measurement. Usage: run.sh <bench_scratch.py args>
here=$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))
MSYS_NO_PATHCONV=1 docker run --rm --pull never --network none --gpus all \
  -v "$here:/w:ro" -w /w -e PYTHONDONTWRITEBYTECODE=1 \
  pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime python bench_scratch.py "$@"
