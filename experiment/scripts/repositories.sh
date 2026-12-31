#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external
fetch_pinned_source() {
  local dir="external/$1" repo="$2" revision="$3"
  if [[ ! -d "$dir/.git" ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "https://github.com/$repo.git"
    git -C "$dir" fetch --depth=1 origin "$revision"
    git -C "$dir" checkout --detach FETCH_HEAD
  fi
  test "$(git -C "$dir" rev-parse HEAD)" = "$revision" || { echo "Unexpected revision in $dir"; exit 1; }
  git -C "$dir" diff --exit-code HEAD
}
fetch_pinned_source fgcs mgarralda/spark-self-tuning-framework 811b780a385db793d622ddaaed4e87769154f3fd
fetch_pinned_source HiBench Intel-bigdata/HiBench 53ac935f7a6f995176119835435cd58770cd6fec
