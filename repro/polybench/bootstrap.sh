#!/usr/bin/env sh
# Fetch the pinned PolyBench/C source. Run once, from any directory; nothing but Git is needed.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
pin=$(cat "$here/PIN")
source="$here/build/PolyBenchC-4.2.1"
remote=https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1.git

# The host's Git serves; a host without it finds the pinned environment's, as upstream-soap's bootstrap does.
if ! command -v git >/dev/null 2>&1; then
  git() { conda run -n deinsum-upstream-soap --no-capture-output git "$@"; }
fi

# The mirror's one branch holds the pin, fetched by its full SHA; the checkout stays outside the repository's tree.
mkdir -p "$here/build"
if [ ! -d "$source/.git" ]; then
  git init -q "$source"
  git -C "$source" remote add origin "$remote"
fi
git -C "$source" fetch -q --depth 1 origin "$pin"
git -C "$source" checkout -q --detach FETCH_HEAD
actual=$(git -C "$source" rev-parse HEAD)
if [ "$actual" != "$pin" ]; then
  echo "fetched PolyBench/C commit $actual, but the pin is $pin" >&2
  exit 1
fi
if [ -n "$(git -C "$source" status --porcelain)" ]; then
  echo "the checkout under $source differs from the pin; a record read from it is not complete" >&2
  exit 1
fi
echo "PolyBench/C source at $actual under $source"
