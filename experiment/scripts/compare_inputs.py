"""One-time forensics for the Parquet writer change. Kept out of Spark tuning."""
from pathlib import Path
import math
import json
import duckdb
from tuner.common import save, ROOT, DATA, read, WORK

old = ROOT/"data/pilot"
before = read(old/"manifest.json")
after = read(DATA/"manifest.json")
assert before["split_id"] == after["split_id"]
results = []
conn = duckdb.connect(config={"memory_limit":"2GB", "threads":2,"temp_directory":str(WORK/"check-scratch")})
conn.execute("set preserve_insertion_order=false")
for family,source in after["sources"].items():
    for table,record in source["tables"].items():
        prior=before["sources"][family]["tables"][table]
        assert record["schema"]==prior["schema"]
        for alias,location in [("original",old),("reencoded",DATA)]:
            conn.read_parquet(str(location / record["file"])).create_view(alias,replace=True)
        a,b=conn.sql("select (select count(*) from original),(select count(*) from reencoded)").fetchone()
        if a!=b:
            raise SystemExit(f"Row count changed for {family}/{table}")
        # Partition both relations on the same column, then compare every column, including multiplicities.
        n = max(1, math.ceil(a / 1200000))
        column = conn.sql("describe original").fetchone()[0]
        diff=0
        for i in range(n):
            predicate=f"where hash({column}) % {n} = {i}" if n>1 else ""
            diff += conn.sql(f"select count(*) from (select * from original {predicate} except all select * from reencoded {predicate})").fetchone()[0]
        results.append(dict(family=family,table=table,rows=a,differences=diff))
        print(family,table,a,diff,flush=True)
save(ROOT/"evidence/m3/row_equivalence.json",dict(old=before["version"],new=after["version"],tables=results))
if any(r["differences"] for r in results):
    raise SystemExit("See differing tables in evidence")
