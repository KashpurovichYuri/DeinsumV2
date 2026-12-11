#!/usr/bin/env sh
# Run the capture inside the pinned environment, from any directory.
# Usage: ./run.sh [--solver open|upstream|cache=PATH] [--example gemm|fusion|mttkrp|all]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
name=$(sed -n 's/^name: *//p' "$here/environment.yml")
exec conda run -n "$name" --no-capture-output python "$here/capture.py" "$@"
