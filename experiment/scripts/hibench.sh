#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project=$PWD
source_root="$project/external/HiBench/autogen/src/main"
bin="$project/.runtime/jdk17/bin"
jars="$project/.runtime/spark/jars/*"
mkdir -p work/hibench/classes
src="$source_root/java/HiBench"
# Compile upstream's entry point with its unrelated Pagerank/Bayes/Nutch branches removed.
sed '/case PAGERANK:/,/default:/c\        default:' "$src/DataGen.java" > work/hibench/DataGen.java
# Local Hadoop reports file: URIs. FileReader expects an ordinary local path.
sed 's/cachePath.toString()/cachePath.toUri().getPath()/g' "$src/Visit.java" > work/hibench/Visit.java
"$bin/javac" -encoding UTF-8 --release 8 -cp "$jars" -d work/hibench/classes \
  "$src"/{Counters,DataOptions,Dummy,HiveData,HtmlCore,IndexedMapFile,JoinBytesInt,RawData,References,Utils,ZipfCore,Zipfian}.java \
  work/hibench/DataGen.java work/hibench/Visit.java
cp "$source_root/resources/words" work/hibench/classes/
target=$(mktemp -d "$project/work/hibench/run.XXXXXX")
cd "$target"
# Relative paths avoid legacy Hadoop URI parsing of spaces in the checkout.
"$bin/java" -Xmx1300m -XX:ActiveProcessorCount=3 -cp "$project/work/hibench/classes:$jars" HiBench.DataGen \
  -t hive -b output -n hive -m 1 -r 1 -p "$1" -v "$2"
test -e output/hive/uservisits/_SUCCESS
test -e output/hive/rankings/_SUCCESS
printf '%s\n' "$target/output/hive" > "$project/work/hibench/latest"
