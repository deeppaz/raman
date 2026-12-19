#!/usr/bin/env bash
# Session-only: assemble the sandbox image from the host's Python, because the
# Claude session cannot pull from Docker Hub. On the instance, sandbox/Dockerfile
# is used instead (python:3.13-slim pinned by digest). Same Python minor version.
set -euo pipefail
ROOT=$(mktemp -d)
PY=$(readlink -f "$(command -v python3)")
VER=$(python3 -c 'import sys;print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
mkdir -p "$ROOT"/usr/local/bin "$ROOT"/usr/local/lib "$ROOT"/tmp "$ROOT"/sandbox
cp "$PY" "$ROOT/usr/local/bin/python3"
cp -a "/usr/local/lib/python$VER" "$ROOT/usr/local/lib/"
rm -rf "$ROOT/usr/local/lib/python$VER/site-packages" "$ROOT/usr/local/lib/python$VER/test"
find "$ROOT" -name '__pycache__' -prune -exec rm -rf {} +
for lib in $(ldd "$PY" | awk '/=>/ {print $3} /ld-linux/ {print $1}'); do
  mkdir -p "$ROOT$(dirname "$lib")"; cp -L "$lib" "$ROOT$lib"
done
for so in "$ROOT"/usr/local/lib/python$VER/lib-dynload/*.so; do
  for lib in $(ldd "$so" 2>/dev/null | awk '/=>/ {print $3}'); do
    [ -e "$ROOT$lib" ] || { mkdir -p "$ROOT$(dirname "$lib")"; cp -L "$lib" "$ROOT$lib"; }
  done
done
ln -s python3 "$ROOT/usr/local/bin/python"
cp "$(dirname "$0")/runner.py" "$(dirname "$0")/typed.py" "$ROOT/sandbox/"
tar -C "$ROOT" -c . | docker import \
  -c 'ENV PATH=/usr/local/bin PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1' \
  -c 'USER 65534:65534' -c 'WORKDIR /tmp' - raman-sandbox:local >/dev/null
rm -rf "$ROOT"
echo "built raman-sandbox:local ($(docker image inspect raman-sandbox:local -f '{{.Size}}') bytes)"
