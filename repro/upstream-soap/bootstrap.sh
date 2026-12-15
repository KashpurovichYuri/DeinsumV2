#!/usr/bin/env sh
# Create the pinned environment and fetch the pinned DaCe source. Run once, from any directory.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
pin=$(cat "$here/PIN")
name=$(sed -n 's/^name: *//p' "$here/environment.yml")
source="$here/build/dace"

if ! conda env list | grep -q "^$name "; then
  conda env create -f "$here/environment.yml"
fi

# Git runs inside the pinned environment, which has it so that a host without Git of its own can
# bootstrap too. Should the environment lack it, the host's Git is found on the path conda run keeps.
git() { conda run -n "$name" --no-capture-output git "$@"; }

# The pinned commit belongs to no release tag, so fetch it by its full SHA from the
# upstream repository. The submodules are not needed to import and analyze SDFGs.
mkdir -p "$here/build"
if [ ! -d "$source/.git" ]; then
  git init -q "$source"
  git -C "$source" remote add origin https://github.com/spcl/dace.git
fi
git -C "$source" fetch -q --depth 1 origin "$pin" 2>/dev/null \
  || git -C "$source" fetch -q --depth 1 origin soap-merge-master
git -C "$source" checkout -q --detach FETCH_HEAD
actual=$(git -C "$source" rev-parse HEAD)
if [ "$actual" != "$pin" ]; then
  echo "fetched DaCe commit $actual, but the pin is $pin" >&2
  exit 1
fi
echo "DaCe source at $actual under $source"
echo "environment: $name (run with: conda activate $name)"
