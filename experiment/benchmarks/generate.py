"""Generate real data with DuckDB dbgen/dsdgen and upstream HiBench HiveData."""
import csv
import json
import re
import shutil
import subprocess
import zlib
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from tuner.common import ROOT, CFG, DATA, WORK, digest, save, read, key, utc, CAPACITY, CAPACITY_JOBS

SPLITS = ROOT / "config/splits.json"
HB_REV = "53ac935f7a6f995176119835435cd58770cd6fec"
HB_ROOT = ROOT / "external/HiBench"
HB_SQL = HB_ROOT / "bin/functions/workload_functions.sh"
FAMILIES = ("tpch", "tpcds", "hibench")


def split_map(splits):
    result = {}
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test")
    for group, ids in splits.items():
        if not ids:
            raise ValueError(f"Empty {group}")
        for name in ids:
            if name in result or not re.fullmatch(r"(?:tpch|tpcds)-\d{2}|hibench-(?:aggregation|scan|join)", name):
                raise ValueError(f"Duplicate or invalid template: {name}")
            result[name] = group
    return result


def connection():
    conn = duckdb.connect(config={"threads": 3, "memory_limit": "2300MB",
                                  "temp_directory": str(WORK / "duck-temp")})
    conn.execute("SET preserve_insertion_order = true")
    return conn


def generate_tpc(family):
    scale = CFG["inputs"][family + "_scale"]
    gen = {"tpch": "dbgen", "tpcds": "dsdgen"}[family]
    extension = ROOT / f".runtime/duck/{family}.duckdb_extension"
    folder = DATA / family
    folder.mkdir(parents=True, exist_ok=True)
    with connection() as conn:
        conn.execute("LOAD './.runtime/duck/" + family + ".duckdb_extension'")
        print("Generating", family, scale, flush=True)
        conn.execute(f"CALL {gen}(sf={float(scale)})")
        tables = [r[0] for r in conn.execute("show tables").fetchall()]
        records = {}
        for table in tables:
            records[table] = export(conn, family, table)
        queries = dict(conn.sql(f"SELECT * FROM {family}_queries()").fetchall())
    return dict(name=family, source=f"https://duckdb.org/docs/stable/core_extensions/{family}",
                generator=f"DuckDB {duckdb.__version__} {gen}", extension_sha256=digest(extension),
                scale=scale, flags={"sf": scale, "threads": 3}, tables=records,
                license="DuckDB MIT, TPC-derived data and templates subject to respective TPC terms. Non-compliant research workload."), queries


def export(conn, family, table, *, folder=None):
    path = (folder or DATA / family) / (table + ".parquet")
    if not re.fullmatch("[a-z_0-9]+", table):
        raise ValueError(table)
    # Spark 3.5.10 rejected a bit-packed page produced by DuckDB 1.4.4 for nation.
    # Use one Parquet writer across all controls, queries and families.
    stream = conn.sql(f"SELECT * FROM {table}").fetch_record_batch(122880)
    with pq.ParquetWriter(path, stream.schema, compression="zstd", version="1.0") as writer:
        for batch in stream:
            writer.write_batch(batch)
    if conn.sql(f"select count(*) from {table}").fetchone()[0] != pq.read_metadata(path).num_rows:
        raise ValueError(f"Row count mismatch in {table}")
    count = conn.sql(f"select count(*) from {table}").fetchone()[0]
    fields = conn.sql(f"describe {table}").fetchall()
    print(f"{family}/{table}: {count} rows, {path.stat().st_size} bytes", flush=True)
    return dict(file=str(path.relative_to(DATA)), rows=count, bytes=path.stat().st_size, sha256=digest(path),
                writer=f'PyArrow {pa.__version__} Parquet v1.0 ZSTD', schema={name: typ for name, typ, *_ in fields})


def generate_hibench():
    pages, visits = (CFG["inputs"]["hibench_" + k] for k in ("pages", "visits"))
    revision = subprocess.check_output(["git", "-C", HB_ROOT, "rev-parse", "HEAD"], text=True).strip()
    if revision != HB_REV:
        raise ValueError("Unexpected HiBench revision")
    subprocess.run(["git", "-C", HB_ROOT, "diff", "--exit-code", "HEAD"], check=True)
    subprocess.run(["bash", "scripts/hibench.sh", str(pages), str(visits)], check=True)
    directory = Path((WORK / "hibench/latest").read_text().strip())
    folder = DATA / "hibench"
    folder.mkdir(parents=True, exist_ok=True)
    schemas = {
        "rankings": "pageURL VARCHAR, pageRank INTEGER, avgDuration INTEGER",
        "uservisits": ("sourceIP VARCHAR, destURL VARCHAR, visitDate VARCHAR, adRevenue DOUBLE, userAgent VARCHAR, "
                       "countryCode VARCHAR, languageCode VARCHAR, searchWord VARCHAR, duration INTEGER"),
    }
    raw = {}
    records = {}
    with connection() as conn:
        for table, schema in schemas.items():
            raw[table] = []
            plain = directory.parent / (table + ".csv")
            with plain.open("wb") as fh:
                for source in sorted((directory / table).glob("part-*")):
                    raw[table].append({"name": source.name, "sha256": digest(source)})
                    data = source.read_bytes()
                    if source.suffix == ".deflate":
                        data = zlib.decompress(data)
                    for line in data.splitlines():
                        index, record = line.split(b"\t", 1)
                        if not index.isdigit() or len(record.split(b",")) != len(schema.split(",")):
                            raise ValueError("Malformed HiBench row")
                        fh.write(record + b"\n")
            conn.execute(f"CREATE TABLE {table} ({schema})")
            conn.execute(f"COPY {table} FROM '{str(plain).replace(chr(39),chr(39)*2)}' (FORMAT CSV, HEADER false)")
            records[table] = export(conn, "hibench", table)
            expected = pages if table == "rankings" else visits
            if records[table]["rows"] != expected:
                raise ValueError(f"Unexpected row count in {table}")
    statements = {k: re.search(f"INSERT OVERWRITE TABLE {t} (SELECT [^;]+);", HB_SQL.read_text()).group(1)
                  for k, t in {"aggregation": "uservisits_aggre", "scan": "uservisits_copy",
                               "join": "rankings_uservisits_join"}.items()}
    return dict(name="hibench", source="https://github.com/Intel-bigdata/HiBench/tree/" + HB_REV,
                license="Apache-2.0, see upstream LICENSE.txt and individual source headers", scale="custom",
                generator="HiBench.DataGen -t hive", flags={"-m": 1, "-r": 1, "-p": pages, "-v": visits},
                revision=revision, raw_files=raw, tables=records, template_source_sha256=digest(HB_SQL)), statements


def generate():
    if shutil.disk_usage(ROOT).free < 10 * (1024**3):
        raise RuntimeError("Need space for tables, scratch and logs")
    DATA.mkdir(parents=True, exist_ok=True)
    config = read(SPLITS)
    chosen = split_map(config)
    split_id = key(config)
    if (DATA / "manifest.json").exists():
        return verify()
    sources, workloads = {}, {}
    sql_dir = DATA / "sql"
    sql_dir.mkdir(exist_ok=True)
    for family in FAMILIES:
        partial = DATA / (family + ".json")
        if partial.exists():
            entry = read(partial)
            if entry["settings"] != CFG["inputs"] or entry["split_id"] != split_id:
                raise ValueError("Input settings changed. Use a separate versioned input directory.")
            sources[family] = entry["source"]
            workloads.update(entry["workloads"])
            continue
        source, queries = generate_hibench() if family == "hibench" else generate_tpc(family)
        sources[family] = source
        for name, split in chosen.items():
            fam, index = name.split("-")
            if fam != family:
                continue
            original = queries[int(index) if family != "hibench" else index].strip().rstrip(";")
            common = original.replace("uservisits_copy UV", "uservisits UV")
            spark = common.replace('"', chr(96)) if name == "tpcds-62" else common
            oracle = common
            if name == "hibench-join":
                oracle = re.sub(r"datediff\(UV.visitDate, '([^']+)'\)", r"(CAST(UV.visitDate AS DATE) - DATE '\1')", common)
            tables = sorted(t for t in source["tables"] if re.search(r"\b" + re.escape(t) + r"\b", spark, re.I))
            if not tables:
                raise ValueError(f"No tables in {name}")
            checksums = {}
            for label, sql in [("source", original), ("spark", spark), ("reference", oracle)]:
                path = sql_dir / f"{name}.{label}.sql"
                path.write_text(sql + "\n")
                checksums[label] = digest(path)
            workloads[name] = dict(family=family, query=index, split=split, group=name, tables=tables,
                                   sql_sha256=checksums, input_bytes=sum(source["tables"][t]["bytes"] for t in tables))
        save(partial, dict(settings=CFG["inputs"], split_id=split_id, source=source,
                           workloads={k:v for k,v in workloads.items() if v["family"] == family}), exclusive=True)
    data = dict(settings=CFG["inputs"], split_id=split_id, sources=sources, workloads=workloads)
    save(DATA / "manifest.json", dict(**data, version=key(data), created=utc()), exclusive=True)
    verify()


def manifest():
    m = read(DATA / "manifest.json")
    if key({k:v for k,v in m.items() if k not in {"version","created"}}) != m["version"]:
        raise ValueError("Manifest content changed")
    splits = read(SPLITS)
    if m["split_id"] != key(splits) or m["settings"] != CFG["inputs"]:
        raise ValueError("Frozen split or input settings changed")
    groups = {}
    expected = split_map(splits)
    if CAPACITY:
        expected = {name: expected[name] for name in CAPACITY_JOBS}
        if set(expected.values()) != {"train"}:
            raise ValueError("The capacity check cannot use validation or test data")
    if set(m["workloads"]) != set(expected):
        raise ValueError("Changed workload set")
    for name, split in expected.items():
        w = m["workloads"][name]
        for group in (w["group"], w["sql_sha256"]["spark"]):
            if w["split"] != split or groups.setdefault(group, split) != split:
                raise ValueError("Template leakage or manifest mismatch")
    return m


def verify():
    m = manifest()
    total = 0
    for source in m["sources"].values():
        for row in source["tables"].values():
            if digest(DATA / row["file"]) != row["sha256"]:
                raise ValueError(f"Changed input {row['file']}")
            total += row["bytes"]
    for name, spec in m["workloads"].items():
        for label, expected in spec["sql_sha256"].items():
            if digest(DATA / "sql" / f"{name}.{label}.sql") != expected:
                raise ValueError("SQL changed: " + name)
    print("Verified", len(m["workloads"]), "templates,", total, "input bytes,", m["version"])
    return m


if __name__ == "__main__":
    generate()
