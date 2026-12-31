"""Derived report checks. Fixture rows stay in memory. Real integration checks are read-only."""
import csv
import json
import math
import pytest

from tuner.common import RESULTS, ROOT, digest, read
from tuner.findings import validation_breakdown
from tuner.resources import feasible


def test_validation_prediction_error_is_distinct_from_selection_gap():
    observations = [
        dict(template="example",run_id="A",config=[1],actual=[8.,220.],
             predicted=[9.,220.],operator_counts=[5.,225.]),
        dict(template="example",run_id="B",config=[2],actual=[10.,200.],
             predicted=[8.9,200.],operator_counts=[15.,225.]),
    ]
    timing, count, joules, energy_copy = list(validation_breakdown(observations, ["runtime_s","energy_j"]))
    assert timing["mae"] == pytest.approx(1.05)
    assert timing["rmse"] == pytest.approx(math.sqrt(2.21/2))
    assert timing["bias"] == pytest.approx(-0.05)
    assert timing["selected_run"] == "B" and timing["gap_pct"] == 25.
    assert count["mae"] > timing["mae"] and count["gap_pct"] == 0.
    assert joules["gap_pct"] == 0.
    assert energy_copy["selected_run"] == "A" and energy_copy["gap_pct"] == pytest.approx(10.)


def test_report_data_are_a_consistent_export():
    parent = RESULTS / "tables"
    if not (parent / "study.json").is_file():
        pytest.skip("requires ./bd08 export")
    import pyarrow.parquet as pq
    index, summary = read(parent/"index.json"), read(parent/"study.json")
    assert index["version"] == summary["version"]
    assert index["study_sha256"] == digest(parent/"study.json")
    for name, count in index["table_rows"].items():
        parquet = parent/(name+".parquet")
        table = parent/(name+".csv")
        assert pq.ParquetFile(parquet).metadata.num_rows == count
        assert digest(parquet) == index["files"][parquet.name]
        assert digest(table) == index["csv"][table.name]
        with table.open(newline="") as f:
            assert sum(1 for _ in csv.DictReader(f)) == count
    counts = summary["counts"]
    assert counts["closed"] + counts["pending"] == index["table_rows"]["runs"]
    assert counts["measured"] >= index["three_objective_runs"]
    if not counts["tests"] and not counts["pending"]:
        assert all(not index["table_rows"][k] for k in ("curves","comparisons","fronts"))
    if not counts["measured"]:
        assert all(p["total_energy_j"] is None for p in summary["phase"].values())
    for model in summary["models"].values():
        predictions = model["validation"]
        assert len(predictions) == model["metrics"]["validation_rows"]
        assert model["breakdown"] == list(validation_breakdown(predictions, model["metrics"]["labels"]))


def test_fractional_seconds_survive_original_optimizer_replay():
    base = ROOT/"evidence/m4/replay-check/q6-replayed"
    if not (base/"replay.jsonl").is_file() or not (RESULTS/"runs.sqlite").is_file():
        pytest.skip("requires the offline Q6 adapter replay and its saved real observations")
    from dashboard.views import load
    rows = {r["run_id"]:r for r in load()[0]}
    inp = read(base/"inputs.json")
    if not all(r["_id"] in rows for r in inp["observed"] + inp["source"]):
        pytest.skip("adapter replay belongs to a different collection")
    replay, = [json.loads(line) for line in (base/"replay.jsonl").read_text().splitlines()]
    initial, observed = [rows[d["_id"]] for d in inp["observed"]]
    assert all(rows[x["_id"]]["split"]=="train" and rows[x["_id"]]["template"]!="tpch-06"
               for x in inp["source"])
    assert replay["target_workload"]["execution_time"] == initial["runtime_s"]
    assert replay["execution_time"] == observed["runtime_s"] and replay["id"] == observed["run_id"]
    assert observed["config"] == read(base.parent/"q6-minimum/suggestion.json")["controls"]
    assert len(inp["candidates"][0]) == 8
    decision = read(base/"suggestion.json")["controls"]
    assert decision in inp["candidates"][-1] and tuple(decision) in feasible() and not decision[-1]
    assert decision not in (initial["config"],observed["config"])
