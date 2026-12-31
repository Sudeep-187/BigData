"""Use tiny temporary tables only. Never schedule a Spark job in these tests."""
import os
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchmarks import capacity
from tuner.common import ROOT, CFG, RESULTS, DATA, key, read
from tuner.ledger import Halt, serial_lock


def test_isolated_profile():
    with pytest.raises(Halt, match="isolated"):
        capacity.guard()
    assert CFG["inputs"]["tpch_scale"] == 2
    assert RESULTS == ROOT / "results"
    assert DATA == ROOT / "data/pilot-v2"
    code = """
from benchmarks.capacity import guard, DATA, RESULTS, CFG, ROOT
from tuner.common import CAPACITY_JOBS
guard()
assert RESULTS == ROOT / 'results/capacity' and DATA == ROOT / 'data/capacity-sf16'
assert CFG['inputs']['tpch_scale'] == 16
assert set(CAPACITY_JOBS) == {'tpch-01','tpch-03','tpch-06'}
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT,
                   env={**os.environ, "BD08_CAPACITY_CHECK": "1"}, timeout=30)


def test_runner_lock_shared_across_profiles(tmp_path, monkeypatch):
    from tuner import ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    with serial_lock():
        monkeypatch.setattr(ledger, "RESULTS", tmp_path / "results/capacity")
        with pytest.raises(Halt, match="already active"), serial_lock():
            pytest.fail("Should have been blocked by the main study")


def test_capacity_cannot_select_held_out(monkeypatch, tmp_path):
    monkeypatch.setattr(capacity, "CAPACITY", True)
    monkeypatch.setattr(capacity, "ROOT", tmp_path)
    monkeypatch.setattr(capacity, "DATA", tmp_path / "data/capacity-sf16")
    monkeypatch.setattr(capacity, "RESULTS", tmp_path / "results/capacity")
    monkeypatch.setattr(capacity, "CFG", {"inputs": {"tpch_scale": 16}})
    assert capacity.guard() == key(read(capacity.SPLITS))
    for job in ("tpch-05", "tpch-09"):
        monkeypatch.setattr(capacity, "CAPACITY_JOBS", (job,))
        with pytest.raises(Halt, match="training"):
            capacity.guard()
    assert not list(tmp_path.iterdir())


def test_merged_parquet_preserves_rows_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(capacity, "DATA", tmp_path)
    monkeypatch.setattr(capacity, "space", lambda *args: None)
    monkeypatch.setattr(capacity, "wait_for_headroom", lambda *args, **kwargs: None)
    parts = []
    for i, rows in enumerate(([1, 2, 2], [], [3, 3])):
        name = str(i) + ".parquet"
        pq.write_table(pa.table({"id": pa.array(rows, type=pa.int64())}), tmp_path / name)
        parts.append({"orders": {"file": name, "schema": {"id": "BIGINT"}, "rows": len(rows)}})
    meta = capacity.merge("orders", parts, "test")
    dest = tmp_path / meta["file"]
    assert meta["rows"] == 5
    assert pq.read_table(dest).column("id").to_pylist() == [1, 2, 2, 3, 3]
    stat = dest.stat()
    assert meta == capacity.merge("orders", parts, "test")
    assert dest.stat().st_mtime_ns == stat.st_mtime_ns
    with pytest.raises(Halt, match="Changed"):
        capacity.merge("orders", parts, "unrelated")
    dest.write_bytes(b"corrupt fixture")
    with pytest.raises(Halt, match="Changed"):
        capacity.merge("orders", parts, "test")


def test_cardinality_checks_small_dimensions():
    tables = {k: {"rows": v} for k, v in zip(capacity.TABLES,
              [150000, 6001215, 25, 1500000, 200000, 800000, 5, 10000], strict=True)}
    capacity.check_counts(tables, 1)
    tables["region"]["rows"] += 1
    with pytest.raises(Halt):
        capacity.check_counts(tables, 1)
