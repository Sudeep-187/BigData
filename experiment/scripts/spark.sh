#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache .runtime/spark
if [[ ! -x .runtime/spark/bin/spark-shell ]]; then
  archive=spark-3.5.10-bin-hadoop3.tgz
  for host in dlcdn.apache.org downloads.apache.org archive.apache.org/dist; do
    curl -fsSL --max-time 1200 --retry 2 -C - -o ".cache/$archive" "https://$host/spark/spark-3.5.10/$archive" && break
  done
  echo "45b47b81e28e78ec9604f42615e9dd751f5bfad83cce7e5400d11409bd5425a86748e996496981284312c5f75697606c85c75bca7c7aa09a692b6d4594353e88  .cache/$archive" | sha512sum -c -
  tar -xzf ".cache/$archive" --strip-components=1 -C .runtime/spark
fi
