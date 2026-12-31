#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache .runtime/jdk17
if [[ ! -x .runtime/jdk17/bin/javac ]]; then
  curl -fsSL --retry 3 --max-time 1200 -C - -o .cache/jdk17.tar.gz 'https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.21.1%2B2/OpenJDK17U-jdk_x64_linux_hotspot_17.0.21.1_2.tar.gz'
  echo '0b0ac5eab6db6abaec68c9913bcddb31321e5da411c45073d520d9c125e6f7b4  .cache/jdk17.tar.gz' | sha256sum -c -
  tar -xzf .cache/jdk17.tar.gz --strip-components=1 -C .runtime/jdk17
fi
.runtime/jdk17/bin/java -version
.runtime/jdk17/bin/javac -version
