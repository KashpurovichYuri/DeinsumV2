#!/usr/bin/env sh
# Run the capture inside the pinned environment, from any directory.
# Usage: ./run.sh [--solver open|upstream|cache=PATH] [--example 2mm|chain|ritk|gemm|fusion|mttkrp|all]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
name=$(sed -n 's/^name: *//p' "$here/environment.yml")
# Upstream iterates sets, whose order follows Python's per-process hash seed. A fixed seed makes
# two captures of one commit agree but for when they ran and where they wrote; the record names it.
export PYTHONHASHSEED=0
exec conda run -n "$name" --no-capture-output python "$here/capture.py" "$@"
