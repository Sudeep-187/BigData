"""Trusted results are confined to validation, never passed to the recommender."""
import datetime
import gzip
import json
import math
from decimal import Decimal
from pathlib import Path

from .common import DATA, CFG, RESULTS, digest, save, read, utc


def scalar(v):
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError("Nonfinite result")
    return v


def ordered(rows):
    rows = [[scalar(x) for x in row] for row in rows]
    return sorted(rows, key=lambda r: tuple((v is not None, v) for v in r))


def archive(path, rows):
    with gzip.open(path, "xt", compresslevel=1) as f:
        json.dump(ordered(rows), f, allow_nan=False, separators=(",", ":"))


def load_rows(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def compare(actual, expected):
    if len(actual) != len(expected):
        return False, f"row count {len(actual)} vs {len(expected)}"
    for i, (r, s) in enumerate(zip(actual, expected)):
        if len(r) != len(s):
            return False, "column count"
        for j, (x, y) in enumerate(zip(r, s)):
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                if type(x) is int and type(y) is int:
                    match = x == y
                else:
                    match = math.isclose(x, y, rel_tol=CFG["evaluation"]["output_rtol"],
                                         abs_tol=CFG["evaluation"]["output_atol"])
            else:
                match = x == y
            if not match:
                return False, f"row {i}, column {j}: {x!r} vs {y!r}"
    return True, None


def reference(m, name):
    """Independent, untimed DuckDB computation over the same Parquet files."""
    from benchmarks.generate import connection
    import duckdb
    import time
    path = RESULTS / "oracle" / m["version"]
    path.mkdir(parents=True, exist_ok=True)
    output = path / (name + ".json.gz")
    info = path / (name + ".meta.json")
    if info.is_file():
        if read(info)["sha256"] != digest(output):
            raise ValueError("Corrupt independent reference")
        return output
    spec = m["workloads"][name]
    sql = DATA / "sql" / (name + ".reference.sql")
    if spec["sql_sha256"]["reference"] != digest(sql):
        raise ValueError("Reference SQL changed")
    start = time.monotonic()
    with connection() as conn:
        tables = m["sources"][spec["family"]]["tables"]
        for table in spec["tables"]:
            file = DATA / tables[table]["file"]
            conn.read_parquet(str(file)).create_view(table)
        rows = conn.sql(sql.read_text()).fetchall()
    tmp = path / (name + ".partial")
    tmp.unlink(missing_ok=True)
    archive(tmp, rows)
    tmp.rename(output)
    save(info, dict(sha256=digest(output), rows=len(rows), time=utc(), seconds=time.monotonic()-start,
                    engine="DuckDB " + duckdb.__version__, template=name, version=m["version"]), exclusive=True)
    return output


def verify_output(m, name, run_dir):
    observed = run_dir / "rows.json.gz"
    expected = reference(m, name)
    actual = load_rows(observed)
    ok, issue = compare(actual, load_rows(expected))
    return {"output_ok": ok, "output_issue": issue, "observed_sha256": digest(observed),
            "reference_sha256": digest(expected), "rows": len(actual)}
