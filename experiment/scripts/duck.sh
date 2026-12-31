#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
base="https://extensions.duckdb.org/v1.4.4/linux_amd64"
mkdir -p .runtime/duck
for ext in tpch tpcds; do
  target=.runtime/duck/$ext.duckdb_extension
  if [[ ! -f "$target" ]]; then
    curl --retry 3 -fsSL "$base/$ext.duckdb_extension.gz" | gzip -dc > "$target.part"
    mv "$target.part" "$target"
  fi
  sha256sum "$target"
done
echo "4d9af8c9efc0cab6c8bbbdd7d7b1631e420d37a5aa99604e2552dd99818720f5  .runtime/duck/tpch.duckdb_extension" | sha256sum -c -
echo "94254582b446df798520e91c1616bf6071fb82c68ed2aa474f6c7a4e2b664161  .runtime/duck/tpcds.duckdb_extension" | sha256sum -c -
.venv/bin/python - <<'PY'
import duckdb
for ext in ('tpch','tpcds'):
    duckdb.sql(f"LOAD './.runtime/duck/{ext}.duckdb_extension'")
    print(ext, duckdb.sql(f"select count(*) from {ext}_queries()").fetchone()[0], "templates")
PY
