"""Bounded SF16 development check. Never use these jobs for model fitting or evaluation."""
import os
import shutil
import tempfile
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from benchmarks.generate import SPLITS, connection, export, split_map, verify
from tuner.common import (CAPACITY, CAPACITY_JOBS, CFG, CONFIG_PATH, DATA, RESULTS, ROOT,
                          digest, key, read, save, utc)
from tuner.ledger import Halt, Ledger, serial_lock
from tuner.resources import Config
from tuner.thermal import wait_for_headroom

PARTS = 16
TABLES = ("customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier")


def guard():
    """Fail closed before creating files, even if invoked directly from Python."""
    if (not CAPACITY or RESULTS != ROOT / "results/capacity" or DATA != ROOT / "data/capacity-sf16"
            or CFG["inputs"]["tpch_scale"] != 16 or DATA.is_symlink() or RESULTS.is_symlink()):
        raise Halt("Use ./bd08 capacity with the isolated SF16 profile")
    splits = read(SPLITS)
    mapping = split_map(splits)
    if any(mapping.get(name) != "train" for name in CAPACITY_JOBS):
        raise Halt("Capacity jobs must be training templates")
    return key(splits)


def space(required):
    if shutil.disk_usage(ROOT).free < (CFG["cluster"]["disk_reserve_gib"] + required) * 2**30:
        raise Halt("Insufficient space for SF16 generation and the disk reserve")


def generate_part(i, signature):
    """Checkpoint each dbgen step independently so an interrupted build can resume."""
    base = DATA / ".parts" / f"{i:02d}"
    record = base / "complete.json"
    if record.exists():
        prior = read(record)
        if prior["signature"] != signature or prior["step"] != i or set(prior["tables"]) != set(TABLES):
            raise Halt("Generator settings changed in a saved SF16 part")
        for table, info in prior["tables"].items():
            if DATA / info["file"] != base / (table + ".parquet") or digest(DATA / info["file"]) != info["sha256"]:
                raise Halt(f"Corrupt SF16 part {i} {table}")
        print("Reusing dbgen step", i, flush=True)
        return prior["tables"]
    space(6)
    wait_for_headroom(4.5, cooldown=2)
    base.mkdir(parents=True, exist_ok=True)
    records = {}
    with connection() as conn:
        conn.execute("LOAD './.runtime/duck/tpch.duckdb_extension'")
        conn.execute(f"CALL dbgen(sf=16, children={PARTS}, step={i})")
        if {row[0] for row in conn.execute("SHOW TABLES").fetchall()} != set(TABLES):
            raise Halt("Unexpected TPC-H table set")
        for name in TABLES:
            records[name] = export(conn, "tpch", name, folder=base)
    save(record, dict(signature=signature, step=i, tables=records), exclusive=True)
    print(f"Saved dbgen step {i+1}/{PARTS}", flush=True)
    return records


def merge(name, parts, signature):
    """Read one Arrow batch at a time. Publish a completed table only after checking its footer."""
    dest = DATA / "tpch" / (name + ".parquet")
    record = dest.with_suffix(".json")
    files = [DATA / part[name]["file"] for part in parts]
    count = sum(part[name]["rows"] for part in parts)
    prototype = parts[0][name]
    if not all(part[name]["schema"] == prototype["schema"] for part in parts):
        raise Halt(f"Schema drift in {name}")
    if record.exists():
        prior = read(record)
        info = prior["table"]
        if (prior["signature"] != signature or info["rows"] != count or digest(dest) != info["sha256"]
                or DATA / info["file"] != dest):
            raise Halt(f"Changed SF16 table {name}")
        return info
    space(4)
    wait_for_headroom(3., cooldown=1)
    dest.parent.mkdir(exist_ok=True)
    schema = pq.read_schema(files[0])
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".partial") as tmp:
        with pq.ParquetWriter(tmp.name, schema, version="1.0", compression="zstd") as writer:
            for f in files:
                with pq.ParquetFile(f) as source:
                    if source.schema_arrow != schema:
                        raise Halt(f"Inconsistent Parquet schema in {name}")
                    for batch in source.iter_batches(batch_size=122880, use_threads=False):
                        writer.write_batch(batch)
        if pq.read_metadata(tmp.name).num_rows != count:
            raise Halt(f"Row count changed for {name}")
        if dest.exists():  # publication succeeded immediately before an earlier interruption
            if digest(dest) != digest(tmp.name):
                raise Halt(f"Refusing to replace an unexpected SF16 table {name}")
        else:
            os.link(tmp.name, dest)
    info = {**prototype, "file": str(dest.relative_to(DATA)), "rows": count,
            "bytes": dest.stat().st_size, "sha256": digest(dest)}
    save(record, dict(signature=signature, table=info), exclusive=True)
    print("Verified", name, count, "rows", info["bytes"], "bytes", flush=True)
    return info


def check_counts(tables, scale):
    expected = {"nation": 25, "region": 5, "orders": 1500000 * scale,
                "customer": 150000 * scale, "part": 200000 * scale,
                "partsupp": 800000 * scale, "supplier": 10000 * scale}
    if set(tables) != set(TABLES) or any(tables[k]["rows"] != n for k, n in expected.items()):
        raise Halt("Unexpected generator cardinalities")
    if not expected["orders"] <= tables["lineitem"]["rows"] <= 7 * expected["orders"]:
        raise Halt("Invalid lineitem cardinality")


def inputs():
    split_id = guard()
    if (DATA / "manifest.json").exists():
        result = verify()
        check_counts(result["sources"]["tpch"]["tables"], 16)
        return result
    scale = CFG["inputs"]["tpch_scale"]
    main_data = ROOT / read(CONFIG_PATH)["inputs"]["data_dir"]
    pilot = read(main_data / "manifest.json")
    src = pilot["sources"]["tpch"]
    if (key({k: v for k, v in pilot.items() if k not in {"created", "version"}}) != pilot["version"]
            or pilot["split_id"] != split_id
            or digest(ROOT / ".runtime/duck/tpch.duckdb_extension") != src["extension_sha256"]
            or src["generator"] != f"DuckDB {duckdb.__version__} dbgen"):
        raise Halt("Expected the original verified split and TPC-H source")
    flags = dict(sf=scale, children=PARTS, steps=list(range(PARTS)), threads=3)
    signature = key([flags, split_id, pilot["version"], pa.__version__, src["extension_sha256"]])
    if not (DATA / ".parts").exists():
        space(11)
    (DATA / "sql").mkdir(parents=True, exist_ok=True)
    jobs = {}
    for name in CAPACITY_JOBS:
        job = pilot["workloads"][name]
        if job["split"] != "train" or job["family"] != "tpch" or job["group"] != name:
            raise Halt("Unexpected capacity template")
        jobs[name] = dict(job)
        for label, checksum in job["sql_sha256"].items():
            file = Path("sql") / f"{name}.{label}.sql"
            if digest(main_data / file) != checksum:
                raise Halt("Pilot SQL differs from its manifest")
            if not (DATA / file).exists():
                shutil.copyfile(main_data / file, DATA / file)
            if digest(DATA / file) != checksum:
                raise Halt("Capacity SQL mismatch")
    parts = [generate_part(i, signature) for i in range(PARTS)]
    tables = {name: merge(name, parts, signature) for name in TABLES}
    check_counts(tables, scale)
    for info in jobs.values():
        info["input_bytes"] = sum(tables[t]["bytes"] for t in info["tables"])
    source = {**src, "scale": scale, "tables": tables, "flags": flags, "sql_source_version": pilot["version"]}
    data = dict(settings=CFG["inputs"], split_id=split_id, sources={"tpch": source}, workloads=jobs)
    save(DATA / "manifest.json", dict(**data, version=key(data), created=utc()), exclusive=True)
    result = verify()
    # Retain the per-part checksums. Reclaim only the redundant temporary fragments we wrote.
    for part in parts:
        for info in part.values():
            (DATA / info["file"]).unlink()
    return result


def run():
    """One attempt per template. All outcomes, including failures, are final for this check."""
    guard()
    from tuner import cluster
    from tuner.audit import audit
    from tuner.planning import prepare_plans
    from tuner.reporting import export as export_tables
    from tuner.runner import submit

    with serial_lock():
        cluster.start()
        cluster.ready(idle=True)
        m = inputs()
        wait_for_headroom(4.5, cooldown=4)
        prepare_plans(verified=m)
        store = Ledger()
        if any(r["status"] == "pending" for r in store.rows()):
            cluster.ready(idle=True)
            store.recover()
        specs = {name: Config(2, 2, 1, 32, True) if name == "tpch-03" else Config(*CFG["reference"])
                 for name in CAPACITY_JOBS}
        report = []
        for name, c in specs.items():
            if m["workloads"][name]["split"] != "train":
                raise Halt("Unexpected capacity split")
            spec = dict(split="train", version=m["version"], limits=CFG["limits"], protocol=key([CFG, specs]))
            sid = store.session("pilot", name, "capacity-sf16", CFG["seed"], spec, cap=1)
            past = store.rows(sid)
            if not past:
                wait = wait_for_headroom(c.required_gib(), cooldown=8)
                submit(store, sid, c, m, dict(reason="SF16 capacity, fixed pilot controls", headroom=wait),
                       required=False)
            row = store.rows(sid)[0]
            report.append({k: row.get(k) for k in ("template", "run_id", "config", "status", "runtime_s",
                           "energy_j", "cost_usd", "rows", "input_bytes", "output_ok", "reason", "violations")})
        export_tables()
        audit()
        result = dict(version=m["version"], bytes=sum(t["bytes"] for t in m["sources"]["tpch"]["tables"].values()),
                      templates=report, split="train", purpose="Separate development capacity check")
        save(RESULTS / "summary.json", result)
        print(result)
        if any(row["status"] != "ok" for row in report):
            raise Halt("Review the SF16 outcomes. Each attempted job has consumed its single slot.")
